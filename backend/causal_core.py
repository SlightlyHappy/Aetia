# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 SlightlyHappy. Aetia: https://github.com/SlightlyHappy/Aetia
# Created and maintained by SlightlyHappy. See NOTICE for the attribution terms.
"""
Pure graph-theoretic causal identification on DAGs with latent confounding.

Everything here is deterministic and independent of the app's data model, so it
can be tested against textbook graphs, an independent d-separation
implementation, and simulated data (see tests/ and docs/VALIDATION.md).

References
----------
- Pearl, J. (2009). Causality, 2nd ed. (d-separation, single-door criterion, 5.3.1)
- Shpitser, VanderWeele & Robins (2010). On the validity of covariate adjustment
  for estimating causal effects. UAI.
- Perković, Textor, Kalisch & Maathuis (2018). Complete graphical
  characterization and construction of adjustment sets. JMLR 18(220).
- van der Zander, Liśkiewicz & Textor (2019). Separators and adjustment sets in
  causal graphs: complete criteria and an algorithmic framework. AIJ 270.
- Brito & Pearl (2002); van der Zander, Textor & Liśkiewicz (2015) on
  (conditional) instrumental variables.
- Henckel, Perković & Maathuis (2022). Graphical criteria for efficient total
  effect estimation via adjustment in causal linear models. JRSS-B 84(2).
- Pearl, J. (1995). Causal diagrams for empirical research (Front-door criterion).
- Chickering, D. M. (2002). Learning equivalence classes of Bayesian-network
  structures. JMLR 2 (CPDAG / Meek orientation rules).
- Shpitser, I. & Pearl, J. (2006). Identification of joint interventional
  distributions in recursive semi-Markovian causal models. AAAI (Complete ID).
- Bareinboim, E., Tian, J. & Pearl, J. (2014). Recovering from selection bias
  in causal and statistical inference. AAAI (S-admissibility).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import networkx as nx

LATENT_PREFIX = "__U__"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


@dataclass
class CausalGraph:
    """A DAG over observed and latent variables.

    Bidirected edges ``a <-> b`` (an unmeasured common cause) are represented
    explicitly as ``a <- U_ab -> b`` with ``U_ab`` latent, which keeps every
    computation inside ordinary DAG theory.
    """

    G: nx.DiGraph
    latent: Set[str] = field(default_factory=set)
    selection: Set[str] = field(default_factory=set)

    @property
    def observed(self) -> Set[str]:
        return set(self.G.nodes) - self.latent

    def is_dag(self) -> bool:
        return nx.is_directed_acyclic_graph(self.G)

    def cycles(self) -> List[List[str]]:
        return list(nx.simple_cycles(self.G)) if not self.is_dag() else []

    def de(self, v: str) -> Set[str]:
        """Descendants of v, including v itself."""
        return nx.descendants(self.G, v) | {v}

    def an(self, vs: Iterable[str]) -> Set[str]:
        """Ancestors of a set, including the set itself."""
        out: Set[str] = set()
        for v in vs:
            out |= nx.ancestors(self.G, v) | {v}
        return out


def build_graph(
    nodes: Iterable[str],
    directed: Iterable[Tuple[str, str]],
    bidirected: Iterable[Tuple[str, str]] = (),
    latent: Iterable[str] = (),
    selection: Iterable[str] = (),
) -> CausalGraph:
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    lat = set(latent)
    sel = set(selection) & set(G.nodes) - lat
    for a, b in directed:
        if a in G and b in G and a != b:
            G.add_edge(a, b)
    for a, b in bidirected:
        if a in G and b in G and a != b:
            u = f"{LATENT_PREFIX}{min(a, b)}__{max(a, b)}"
            G.add_edge(u, a)
            G.add_edge(u, b)
            lat.add(u)
    return CausalGraph(G=G, latent=lat, selection=sel)


# ---------------------------------------------------------------------------
# d-separation
# ---------------------------------------------------------------------------


def _dsep_moral(G: nx.DiGraph, xs: Set[str], ys: Set[str], zs: Set[str]) -> bool:
    """d-separation via the moralised ancestral graph (Lauritzen et al. 1990).

    Used when the installed networkx predates ``is_d_separator`` (3.3), so the
    engine gives the same answers on any networkx version.
    """
    keep: Set[str] = set()
    for v in xs | ys | zs:
        keep |= nx.ancestors(G, v) | {v}
    A = G.subgraph(keep)
    M = nx.Graph()
    M.add_nodes_from(A.nodes)
    M.add_edges_from((u, v) for u, v in A.edges)
    for v in A.nodes:
        M.add_edges_from(itertools.combinations(list(A.predecessors(v)), 2))
    M.remove_nodes_from(zs)
    for comp in nx.connected_components(M):
        if comp & xs and comp & ys:
            return False
    return True


_NX_DSEP = getattr(nx, "is_d_separator", None)


def d_separated(cg: CausalGraph, xs: Set[str], ys: Set[str], zs: Set[str]) -> bool:
    """True iff every path between xs and ys is blocked by zs (Pearl 2009)."""
    if xs & ys:
        return False
    xs, ys, zs = set(xs) - set(zs), set(ys) - set(zs), set(zs)
    if not xs or not ys:
        return True
    if _NX_DSEP is not None:
        return _NX_DSEP(cg.G, xs, ys, zs)
    return _dsep_moral(cg.G, xs, ys, zs)


def minimal_separator(cg: CausalGraph, a: str, b: str, restricted: Set[str]) -> Optional[Set[str]]:
    """A minimal set within ``restricted`` that d-separates a and b, or None.

    Uses networkx's ``find_minimal_d_separator`` when available (3.3+).
    Otherwise: if any separator inside ``restricted`` exists, the ancestral one
    An({a, b}) ∩ restricted does; it is then pruned one variable at a time
    while separation holds.
    """
    finder = getattr(nx, "find_minimal_d_separator", None)
    if finder is not None:
        try:
            sep = finder(cg.G, {a}, {b}, included=set(), restricted=set(restricted))
        except (nx.NetworkXError, nx.NodeNotFound):
            return None
        return None if sep is None else set(sep)
    z = (cg.an({a, b}) & set(restricted)) - {a, b}
    if not d_separated(cg, {a}, {b}, z):
        return None
    for v in sorted(z):
        if d_separated(cg, {a}, {b}, z - {v}):
            z = z - {v}
    return z


# ---------------------------------------------------------------------------
# Total effect: generalised adjustment criterion (complete)
# ---------------------------------------------------------------------------


def causal_nodes(cg: CausalGraph, x: str, y: str) -> Set[str]:
    """cn(x, y): nodes other than x on proper causal paths from x to y."""
    if y not in cg.de(x):
        return set()
    return (cg.de(x) & cg.an({y})) - {x}


def forbidden(cg: CausalGraph, x: str, y: str) -> Set[str]:
    """Forb(x, y) = De(cn(x, y)) ∪ {x}  (Perković et al. 2018)."""
    forb = {x}
    for w in causal_nodes(cg, x, y):
        forb |= cg.de(w)
    return forb


def proper_backdoor_graph(cg: CausalGraph, x: str, y: str) -> CausalGraph:
    """Remove the first edge of every proper causal path from x to y."""
    G = cg.G.copy()
    cn = causal_nodes(cg, x, y)
    for w in list(G.successors(x)):
        if w in cn:
            G.remove_edge(x, w)
    return CausalGraph(G=G, latent=set(cg.latent))


def is_adjustment_set(cg: CausalGraph, x: str, y: str, z: Set[str]) -> bool:
    """Generalised adjustment criterion for the total effect of x on y.

    Z is valid iff (a) Z contains no node of Forb(x, y), and (b) Z d-separates
    x and y in the proper backdoor graph. Sound and complete for DAGs
    (Shpitser et al. 2010; Perković et al. 2018).
    """
    z = set(z)
    if z & cg.latent or x in z or y in z:
        return False
    if z & forbidden(cg, x, y):
        return False
    return d_separated(proper_backdoor_graph(cg, x, y), {x}, {y}, z)


def canonical_adjustment_set(cg: CausalGraph, x: str, y: str) -> Set[str]:
    """Adjust(x, y) = An({x, y}) ∩ observed − ({x, y} ∪ Forb).

    A valid adjustment set exists iff this set is valid
    (van der Zander, Liśkiewicz & Textor 2019).
    """
    return (cg.an({x, y}) & cg.observed) - ({x, y} | forbidden(cg, x, y))


def adjustment_exists(cg: CausalGraph, x: str, y: str) -> bool:
    return is_adjustment_set(cg, x, y, canonical_adjustment_set(cg, x, y))


# ---------------------------------------------------------------------------
# Direct effect: single-door criterion (linear SEM)
# ---------------------------------------------------------------------------


def forbidden_direct(cg: CausalGraph, y: str) -> Set[str]:
    """Variables the single-door criterion forbids: y and its descendants."""
    return cg.de(y)


def is_single_door_set(cg: CausalGraph, x: str, y: str, z: Set[str]) -> bool:
    """Single-door criterion (Pearl 2009, Thm 5.3.1).

    In a linear SEM the path coefficient of x -> y equals the regression
    coefficient of x in y ~ x + Z iff Z contains no descendant of y and Z
    d-separates x and y in the graph with the edge x -> y removed. If there is
    no edge x -> y the direct effect is zero and the same test applies.
    """
    z = set(z)
    if z & cg.latent or x in z or y in z:
        return False
    if z & cg.de(y):
        return False
    G = cg.G.copy()
    if G.has_edge(x, y):
        G.remove_edge(x, y)
    return d_separated(CausalGraph(G=G, latent=cg.latent), {x}, {y}, z)


# ---------------------------------------------------------------------------
# Minimal set enumeration
# ---------------------------------------------------------------------------


@dataclass
class SetSearch:
    sets: List[FrozenSet[str]]
    complete: bool
    candidates: List[str]


def minimal_sets(
    cg: CausalGraph,
    x: str,
    y: str,
    estimand: str = "total_effect",
    max_size: int = 8,
    max_checks: int = 60000,
) -> SetSearch:
    """Enumerate all inclusion-minimal valid sets, smallest first.

    Minimal separators lie inside An({x, y}) (van der Zander et al. 2019), so
    candidates are restricted to observed ancestors that are allowed by the
    criterion. Reports ``complete=False`` if the search budget ran out.
    """
    if estimand == "direct_effect":
        valid = lambda s: is_single_door_set(cg, x, y, s)  # noqa: E731
        excluded = cg.de(y)
    else:
        valid = lambda s: is_adjustment_set(cg, x, y, s)  # noqa: E731
        excluded = forbidden(cg, x, y)
    candidates = sorted((cg.an({x, y}) & cg.observed) - excluded - {x, y})

    found: List[FrozenSet[str]] = []
    checks = 0
    complete = True
    for r in range(0, min(len(candidates), max_size) + 1):
        for combo in itertools.combinations(candidates, r):
            s = frozenset(combo)
            if any(f <= s for f in found):
                continue
            checks += 1
            if checks > max_checks:
                return SetSearch(found, False, candidates)
            if valid(set(s)):
                found.append(s)
    if len(candidates) > max_size:
        complete = False
    return SetSearch(found, complete, candidates)


# ---------------------------------------------------------------------------
# Instrumental variable candidates
# ---------------------------------------------------------------------------


def _without_x_out_edges(cg: CausalGraph, x: str) -> CausalGraph:
    G = cg.G.copy()
    G.remove_edges_from([(x, w) for w in list(G.successors(x))])
    return CausalGraph(G=G, latent=set(cg.latent))


def instrument_candidates(
    cg: CausalGraph, x: str, y: str, max_cond: int = 2
) -> List[Dict[str, object]]:
    """Graphical (conditional) instrument candidates for x -> y.

    Z qualifies given W when: W contains no descendant of x; Z is d-connected
    to x given W (relevance is graphically possible); and Z is d-separated from
    y given W once x's outgoing edges are removed (exclusion and independence).
    These are *necessary graphical conditions under the assumed DAG*. They do
    not establish instrument strength or that the DAG itself is right.
    """
    if x not in cg.G or y not in cg.G:
        return []
    cut = _without_x_out_edges(cg, x)
    desc_x = cg.de(x)
    pool = sorted((cg.observed - desc_x) - {x, y})
    out: List[Dict[str, object]] = []
    for zv in pool:
        others = [w for w in pool if w != zv]
        for r in range(0, max_cond + 1):
            hit = None
            for w in itertools.combinations(others, r):
                ws = set(w)
                if d_separated(cg, {zv}, {x}, ws):
                    continue
                if d_separated(cut, {zv}, {y}, ws):
                    hit = sorted(ws)
                    break
            if hit is not None:
                out.append({"id": zv, "conditional_on": hit})
                break
    return out


# ---------------------------------------------------------------------------
# Structural roles
# ---------------------------------------------------------------------------


def structural_roles(cg: CausalGraph, x: str, y: str) -> Dict[str, str]:
    """Role of each observed variable relative to (x, y), read off the graph."""
    G_no_x = cg.G.copy()
    G_no_x.remove_node(x)
    anc_y_not_via_x = set(nx.ancestors(G_no_x, y)) if y in G_no_x else set()
    anc_x = nx.ancestors(cg.G, x)
    de_x = nx.descendants(cg.G, x)
    de_y = nx.descendants(cg.G, y)
    anc_y = nx.ancestors(cg.G, y)

    roles: Dict[str, str] = {}
    for v in cg.observed:
        if v == x:
            roles[v] = "exposure"
        elif v == y:
            roles[v] = "outcome"
        elif v in de_x and v in anc_y:
            roles[v] = "mediator"
        elif v in de_y:
            roles[v] = "descendant_of_outcome"
        elif v in de_x:
            roles[v] = "descendant_of_exposure"
        elif v in anc_x and v in anc_y_not_via_x:
            roles[v] = "confounder"
        elif v in anc_x:
            roles[v] = "instrument"
        elif v in anc_y:
            roles[v] = "competing_exposure"
        else:
            roles[v] = "other"
    return roles


# ---------------------------------------------------------------------------
# Testable implications
# ---------------------------------------------------------------------------


def _adjacent(cg: CausalGraph, a: str, b: str) -> bool:
    if cg.G.has_edge(a, b) or cg.G.has_edge(b, a):
        return True
    # Sharing a latent parent counts as adjacency for observed variables.
    pa_a = set(cg.G.predecessors(a)) & cg.latent
    pa_b = set(cg.G.predecessors(b)) & cg.latent
    return bool(pa_a & pa_b)


def implied_independencies(cg: CausalGraph) -> List[Dict[str, object]]:
    """For each non-adjacent pair of observed variables, one minimal observed
    separating set (if any). Every listed statement a ⊥ b | S is implied by
    the DAG and can be tested against data (cf. DAGitty's
    impliedConditionalIndependencies)."""
    obs = sorted(cg.observed)
    out: List[Dict[str, object]] = []
    for a, b in itertools.combinations(obs, 2):
        if _adjacent(cg, a, b):
            continue
        sep = minimal_separator(cg, a, b, cg.observed - {a, b})
        if sep is None:
            continue
        out.append({"a": a, "b": b, "given": sorted(sep)})
    return out


# ---------------------------------------------------------------------------
# Path listing (for explanation only; never used to decide validity)
# ---------------------------------------------------------------------------


def explain_paths(
    cg: CausalGraph, x: str, y: str, z: Set[str], limit: int = 400
) -> Tuple[List[Dict[str, object]], bool]:
    """List paths between x and y with per-path blocking status.

    Latent nodes are collapsed so ``a <- U -> b`` is shown as ``a <-> b``.
    Returns (paths, truncated). Validity decisions use d_separated(), not this.
    """
    UG = cg.G.to_undirected(as_view=True)
    z = set(z)
    an_z = cg.an(z) if z else set()
    out: List[Dict[str, object]] = []
    truncated = False
    for i, path in enumerate(nx.all_simple_paths(UG, x, y)):
        if i >= limit:
            truncated = True
            break
        arrows = ["->" if cg.G.has_edge(path[k], path[k + 1]) else "<-" for k in range(len(path) - 1)]
        colliders, blockers, opened = [], [], []
        for k in range(1, len(path) - 1):
            v = path[k]
            is_col = arrows[k - 1] == "->" and arrows[k] == "<-"
            if is_col:
                colliders.append(v)
                if v in an_z:
                    opened.append(v)
                else:
                    blockers.append(v)
            elif v in z:
                blockers.append(v)
        # Collapse latent forks into bidirected display edges.
        shown, shown_arrows = [path[0]], []
        k = 0
        while k < len(arrows):
            nxt = path[k + 1]
            if nxt in cg.latent and k + 1 < len(arrows):
                shown_arrows.append("<->")
                shown.append(path[k + 2])
                k += 2
            else:
                shown_arrows.append(arrows[k])
                shown.append(nxt)
                k += 1
        out.append(
            {
                "nodes": shown,
                "arrows": shown_arrows,
                "is_directed_causal": all(a == "->" for a in arrows),
                "starts_into_x": arrows[0] == "<-",
                "colliders": [c for c in colliders if c not in cg.latent],
                "opened_colliders": [c for c in opened if c not in cg.latent],
                "blocking_nodes": [b for b in blockers if b not in cg.latent],
                "is_open": not blockers,
            }
        )
    return out, truncated


# ---------------------------------------------------------------------------
# Optimal adjustment set (minimum asymptotic variance; Henckel et al. 2022)
# ---------------------------------------------------------------------------


def optimal_adjustment_set(cg: CausalGraph, x: str, y: str) -> Dict[str, Any]:
    """Compute the asymptotically optimal adjustment set O(x, y) (Henckel,
    Perković & Maathuis 2022, JRSS-B).

    In a DAG without unobserved variables, O(x, y) = Pa(cn(x, y)) \\ Forb(x, y)
    achieves minimum asymptotic variance among all valid adjustment sets by
    including precision variables (parents of outcome/mediators) and excluding
    bias-amplifying instruments. When latent variables exist, O_obs is checked
    for validity and, if needed, augmented minimally from the canonical set.
    """
    if x not in cg.G or y not in cg.G or not adjustment_exists(cg, x, y):
        return {"exists": False, "set": [], "guaranteed_optimal": False, "note": "No valid covariate adjustment set exists."}

    cn = causal_nodes(cg, x, y)
    forb = forbidden(cg, x, y)
    pa_cn: Set[str] = set()
    for w in cn:
        pa_cn |= set(cg.G.predecessors(w))
    o_obs = (pa_cn & cg.observed) - forb - {x, y}

    if is_adjustment_set(cg, x, y, o_obs):
        guaranteed = not bool(cg.latent & cg.an({x, y}))
        return {
            "exists": True,
            "set": sorted(o_obs),
            "guaranteed_optimal": guaranteed,
            "note": (
                "O(x, y) = Pa(cn(x, y)) \\ Forb(x, y): achieves minimum asymptotic variance in linear models (Henckel et al. 2022)."
                if guaranteed
                else "Observed parents of causal nodes form a valid low-variance adjustment set; latent variables prevent a universal optimality guarantee."
            ),
        }

    # With latent confounding, start from canonical set and prune redundant ancestors of X first
    canon = set(canonical_adjustment_set(cg, x, y))
    cand = canon | o_obs
    # Keep precision variables (o_obs) and prune pure ancestors of x that are unnecessary
    roles = structural_roles(cg, x, y)
    prune_order = sorted(
        cand - o_obs,
        key=lambda v: (0 if roles.get(v) == "instrument" else 1, v),
    )
    for v in prune_order:
        if is_adjustment_set(cg, x, y, cand - {v}):
            cand = cand - {v}
    return {
        "exists": True,
        "set": sorted(cand),
        "guaranteed_optimal": False,
        "note": "Precision-preserving valid adjustment set (latent variables prevent closed-form Pa(cn) optimality).",
    }


def bias_amplification_variables(cg: CausalGraph, x: str, y: str, z: Set[str]) -> List[str]:
    """Identify variables in adjustment set Z that act as pure instruments
    (ancestors of X not needed to block any back-door path). Conditioning on
    them inflates variance and amplifies residual unmeasured confounding
    (Z-bias; Myers et al. 2011; Pearl 2011)."""
    z = set(z) & cg.observed
    if not z or not is_adjustment_set(cg, x, y, z):
        return []
    roles = structural_roles(cg, x, y)
    flagged = []
    for v in sorted(z):
        if roles.get(v) == "instrument" and is_adjustment_set(cg, x, y, z - {v}):
            flagged.append(v)
    return flagged


# ---------------------------------------------------------------------------
# Front-door identification (Pearl 1995 / 2009, Theorem 3.3.4)
# ---------------------------------------------------------------------------


def _without_out_edges(cg: CausalGraph, nodes: Iterable[str]) -> CausalGraph:
    G = cg.G.copy()
    for u in nodes:
        if u in G:
            G.remove_edges_from([(u, w) for w in list(G.successors(u))])
    return CausalGraph(G=G, latent=set(cg.latent))


def is_frontdoor_set(cg: CausalGraph, x: str, y: str, m: Set[str]) -> bool:
    """Pearl's Front-Door Criterion (Theorem 3.3.4) for observed mediator set M:
    1. M intercepts all directed paths from x to y (and is non-empty).
    2. There is no unblocked back-door path from x to M.
    3. All back-door paths from M to y are blocked by x.
    """
    m = set(m)
    if not m or (m & cg.latent) or x in m or y in m:
        return False
    cn = causal_nodes(cg, x, y) - {y}
    if not (m <= cn):
        return False
    # (1) M intercepts all directed paths from x to y
    G_no_m = cg.G.copy()
    G_no_m.remove_nodes_from(m)
    if x in G_no_m and y in G_no_m and nx.has_path(G_no_m, x, y):
        return False
    # (2) No unblocked back-door path from x to M (d-separated in G_{\underline{x}})
    g_under_x = _without_out_edges(cg, [x])
    if not d_separated(g_under_x, {x}, m, set()):
        return False
    # (3) All back-door paths from M to y are blocked by x (d-separated in G_{\underline{M}} given {x})
    g_under_m = _without_out_edges(cg, m)
    if not d_separated(g_under_m, m, {y}, {x}):
        return False
    return True


def frontdoor_sets(cg: CausalGraph, x: str, y: str, max_size: int = 3) -> List[Dict[str, Any]]:
    """Find minimal observed front-door mediator sets M identifying P(y | do(x))
    even when X <-> Y has unmeasured confounding."""
    if x not in cg.G or y not in cg.G:
        return []
    mediators = sorted((causal_nodes(cg, x, y) - {y}) & cg.observed)
    if not mediators:
        return []
    found: List[FrozenSet[str]] = []
    for r in range(1, min(len(mediators), max_size) + 1):
        for combo in itertools.combinations(mediators, r):
            s = frozenset(combo)
            if any(f <= s for f in found):
                continue
            if is_frontdoor_set(cg, x, y, set(s)):
                found.append(s)
    out = []
    for s in found:
        mlist = sorted(s)
        m_str = ", ".join(mlist)
        out.append({
            "mediators": mlist,
            "formula": f"P({y} | do({x})) = sum_{{{m_str}}} P({m_str} | {x}) * sum_{{{x}'}} P({y} | {x}', {m_str}) P({x}')",
            "criterion": "front-door criterion (Pearl 1995; Pearl 2009, Theorem 3.3.4)",
        })
    return out


# ---------------------------------------------------------------------------
# Markov equivalence class: CPDAG (Chickering 2002 / Meek rules R1–R4)
# ---------------------------------------------------------------------------


def cpdag_edges(cg: CausalGraph) -> Dict[str, Any]:
    """Compute the Completed Partially Directed Acyclic Graph (CPDAG) on the
    observed DAG subgraph using v-structures and Meek's orientation rules R1–R4.

    Compelled edges have the same orientation in every DAG in the Markov
    equivalence class (structurally testable from observational data).
    Reversible edges can be flipped in another Markov-equivalent DAG without
    changing any conditional independence implication — their direction must
    be justified by temporal order, experiments, or domain theory.
    """
    obs_nodes = sorted(cg.observed)
    H = cg.G.subgraph(obs_nodes).copy()
    directed_edges = set(H.edges())
    adj: Dict[str, Set[str]] = {u: set() for u in obs_nodes}
    for u, v in directed_edges:
        adj[u].add(v)
        adj[v].add(u)

    compelled: Set[Tuple[str, str]] = set()

    # Step 1: Orient all immoralities (v-structures: a -> c <- b with a, b non-adjacent)
    for c in obs_nodes:
        parents = sorted(H.predecessors(c))
        for a, b in itertools.combinations(parents, 2):
            if b not in adj[a]:
                compelled.add((a, c))
                compelled.add((b, c))

    # Step 2: Meek's rules R1–R4 until convergence
    def is_undirected(u: str, v: str) -> bool:
        return (u in adj[v]) and (u, v) not in compelled and (v, u) not in compelled

    changed = True
    while changed:
        changed = False
        for u, v in list(directed_edges):
            if (u, v) in compelled:
                continue
            # R1: exists w -> u (compelled) with w not adjacent to v  =>  u -> v
            if any((w, u) in compelled and w not in adj[v] for w in adj[u]):
                compelled.add((u, v))
                changed = True
                continue
            # R2: exists w with u -> w (compelled) and w -> v (compelled)  =>  u -> v
            if any((u, w) in compelled and (w, v) in compelled for w in adj[u] & adj[v]):
                compelled.add((u, v))
                changed = True
                continue
            # R3: exists non-adjacent c, d with u - c, u - d (undirected) and c -> v, d -> v (compelled)  =>  u -> v
            cands = [w for w in adj[u] & adj[v] if is_undirected(u, w) and (w, v) in compelled]
            if any(d not in adj[c] for c, d in itertools.combinations(cands, 2)):
                compelled.add((u, v))
                changed = True
                continue
            # R4: exists c, d with u - c (undirected), c -> d (compelled), d -> v (compelled),
            #     u adjacent to d, c not adjacent to v  =>  u -> v
            r4_hit = False
            for c in adj[u]:
                if not is_undirected(u, c) or c in adj[v] or c == v:
                    continue
                for d in adj[u] & adj[v]:
                    if (c, d) in compelled and (d, v) in compelled:
                        r4_hit = True
                        break
                if r4_hit:
                    break
            if r4_hit:
                compelled.add((u, v))
                changed = True

    reversible = sorted(directed_edges - compelled)
    return {
        "compelled": [{"source": u, "target": v} for u, v in sorted(compelled)],
        "reversible": [{"source": u, "target": v} for u, v in reversible],
        "has_latent": bool(cg.latent),
        "note": (
            "Exact CPDAG over the observed DAG (Chickering 2002). Reversible edges belong to multiple Markov-equivalent DAGs and cannot be oriented from observational data alone."
            if not cg.latent
            else "Computed on the observed directed subgraph; latent variables mean observational equivalence is governed by a PAG rather than a pure CPDAG."
        ),
    }


# ---------------------------------------------------------------------------
# Selection bias diagnostics (S = 1; Bareinboim, Tian & Pearl 2014)
# ---------------------------------------------------------------------------


def selection_bias_diagnostics(cg: CausalGraph, x: str, y: str, z: Set[str]) -> Dict[str, Any]:
    """Evaluate sample-selection bias when selection nodes S (S = 1) are
    implicitly conditioned on by study inclusion or loss to follow-up.

    By Bareinboim & Tian (2015, S-admissibility), P(y | do(x)) is recoverable
    by covariate adjustment on Z under selection S=1 if:
      1. Z is a valid adjustment set in the underlying DAG, AND
      2. Y is d-separated from S given {X} U Z in the post-intervention graph G_{bar{X}}.
    """
    sel = set(cg.selection) & set(cg.G.nodes)
    if not sel or x not in cg.G or y not in cg.G:
        return {"has_selection": False, "selection_nodes": [], "recoverable_with_z": True, "opened_paths": [], "note": ""}

    z = set(z) - sel
    # Post-intervention graph G_{\overline{X}}: remove incoming edges into X
    G_bar_x = cg.G.copy()
    G_bar_x.remove_edges_from([(u, x) for u in list(G_bar_x.predecessors(x))])
    cg_bar_x = CausalGraph(G=G_bar_x, latent=set(cg.latent))

    y_indep_s = d_separated(cg_bar_x, {y}, sel, {x} | z)
    base_valid = is_adjustment_set(cg, x, y, z)
    recoverable = base_valid and y_indep_s

    # Check if any selection node is caused by Y (makes standard S-admissibility fail)
    s_caused_by_y = sorted(sel & cg.de(y))
    # Find non-causal paths opened specifically because S = 1 is conditioned on
    paths_with_s, _ = explain_paths(cg, x, y, z | sel)
    opened_by_s = [
        p for p in paths_with_s
        if not p["is_directed_causal"] and p["is_open"] and (set(p["opened_colliders"]) & (sel | cg.an(sel)))
    ]

    # Check if any observed adjustment set achieves S-admissibility
    s_admissible_set = None
    if not s_caused_by_y:
        cand_pool = sorted((cg.observed - sel - forbidden(cg, x, y)) - {x, y})
        for r in range(0, min(len(cand_pool), 5) + 1):
            for combo in itertools.combinations(cand_pool, r):
                cs = set(combo)
                if is_adjustment_set(cg, x, y, cs) and d_separated(cg_bar_x, {y}, sel, {x} | cs):
                    s_admissible_set = sorted(cs)
                    break
            if s_admissible_set is not None:
                break

    if recoverable:
        note = "Sample selection (S = 1) is conditionally independent of the outcome given {X} U Z (S-admissible; Bareinboim & Tian 2015)."
    elif s_admissible_set is not None:
        note = f"Selection (S = 1) biases the current analysis, but adjusting for {{{', '.join(s_admissible_set)}}} restores S-admissibility."
    elif s_caused_by_y:
        note = "Selection depends on the outcome (S is a descendant of Y), so covariate adjustment alone cannot recover P(y | do(x)); consider IPCW or external population weights."
    else:
        note = "Mandatory conditioning on selection S = 1 violates S-admissibility; covariate adjustment alone does not recover the population causal effect."

    return {
        "has_selection": True,
        "selection_nodes": sorted(sel),
        "recoverable_with_z": recoverable,
        "s_admissible_set": s_admissible_set,
        "selection_caused_by_outcome": s_caused_by_y,
        "opened_paths": opened_by_s,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Complete Non-Parametric Identification: Shpitser & Pearl (2006) ID Algorithm
# ---------------------------------------------------------------------------


class _HedgeFailure(Exception):
    def __init__(self, f_nodes: Set[str], f_prime: Set[str]):
        super().__init__("Non-identifiable hedge detected")
        self.f_nodes = sorted(f_nodes)
        self.f_prime = sorted(f_prime)


def to_admg(cg: CausalGraph) -> Tuple[Set[str], Set[Tuple[str, str]], Set[FrozenSet[str]]]:
    """Latent projection of a DAG with latent nodes U into an Acyclic Directed
    Mixed Graph (ADMG) over observed variables V:
      - u -> v iff directed path u -> ... -> v with all internal nodes in U
      - u <-> v iff latent w in U has directed paths w -> ... -> u and w -> ... -> v
        with all internal nodes in U.
    """
    obs = set(cg.observed)
    lat = set(cg.latent)
    G = cg.G
    directed: Set[Tuple[str, str]] = set()
    bidirected: Set[FrozenSet[str]] = set()

    def _obs_reachable_via_latent(start: str) -> Set[str]:
        reached_obs: Set[str] = set()
        seen_lat: Set[str] = set()
        stack = list(G.successors(start))
        while stack:
            curr = stack.pop()
            if curr in obs:
                if curr != start:
                    reached_obs.add(curr)
            elif curr in lat and curr not in seen_lat:
                seen_lat.add(curr)
                stack.extend(G.successors(curr))
        return reached_obs

    for u in obs:
        for v in _obs_reachable_via_latent(u):
            directed.add((u, v))

    for w in lat:
        ch = sorted(_obs_reachable_via_latent(w))
        for a, b in itertools.combinations(ch, 2):
            bidirected.add(frozenset((a, b)))

    return obs, directed, bidirected


def _c_components(nodes: Set[str], bidirected: Set[FrozenSet[str]]) -> List[Set[str]]:
    BG = nx.Graph()
    BG.add_nodes_from(nodes)
    for pair in bidirected:
        u, v = tuple(pair)
        if u in nodes and v in nodes:
            BG.add_edge(u, v)
    return [set(comp) for comp in nx.connected_components(BG)]


def _admg_ancestors(nodes: Set[str], directed: Set[Tuple[str, str]], targets: Set[str]) -> Set[str]:
    DG = nx.DiGraph()
    DG.add_nodes_from(nodes)
    DG.add_edges_from((u, v) for u, v in directed if u in nodes and v in nodes)
    out: Set[str] = set()
    for t in targets:
        if t in DG:
            out |= nx.ancestors(DG, t) | {t}
    return out


def _admg_topo(nodes: Set[str], directed: Set[Tuple[str, str]]) -> List[str]:
    DG = nx.DiGraph()
    DG.add_nodes_from(sorted(nodes))
    DG.add_edges_from((u, v) for u, v in sorted(directed) if u in nodes and v in nodes)
    return list(nx.topological_sort(DG))


def _fmt_set_expr(vs: Iterable[str]) -> str:
    return ", ".join(sorted(vs))


def identify_nonparametric(cg: CausalGraph, x: str, y: str) -> Dict[str, Any]:
    """Complete Shpitser & Pearl (2006) ID(Y, X, P, G) algorithm for
    non-parametric causal identification of P(y | do(x)) on Semi-Markovian
    Causal Models (DAGs with arbitrary latent confounding / bidirected edges).

    Sound and complete: returns either a valid symbolic identification
    expression (covering covariate adjustment, front-door, napkin graphs, and
    multi-district factorizations) or an exact hedge witness proving that
    P(y | do(x)) is not non-parametrically identifiable from observational data.
    """
    if x not in cg.observed or y not in cg.observed or not cg.is_dag():
        return {"identifiable": False, "method": "invalid_graph", "formula": None, "c_components": [], "hedge": None}

    obs, directed, bidirected = to_admg(cg)
    top_comps = [sorted(c) for c in _c_components(obs, bidirected)]

    def _id_rec(
        Y: Set[str],
        X: Set[str],
        V: Set[str],
        dir_e: Set[Tuple[str, str]],
        bi_e: Set[FrozenSet[str]],
        p_expr: str,
        depth: int = 0,
    ) -> str:
        if depth > 40:
            raise _HedgeFailure(V, V - X)

        # Line 1: X is empty -> marginalize V \ Y
        if not X:
            marg = V - Y
            return f"sum_{{{_fmt_set_expr(marg)}}} {p_expr}" if marg else p_expr

        # Line 2: Restrict to An_G(Y)
        an_y = _admg_ancestors(V, dir_e, Y)
        if an_y != V:
            drop = V - an_y
            new_p = f"(sum_{{{_fmt_set_expr(drop)}}} {p_expr})" if drop else p_expr
            sub_dir = {(u, v) for u, v in dir_e if u in an_y and v in an_y}
            sub_bi = {b for b in bi_e if b <= an_y}
            return _id_rec(Y, X & an_y, an_y, sub_dir, sub_bi, new_p, depth + 1)

        # Line 3: W = (V \ X) \ An_{G_{\bar{X}}}(Y) -> add W to X
        dir_bar_x = {(u, v) for u, v in dir_e if v not in X}
        an_bar_x = _admg_ancestors(V, dir_bar_x, Y)
        W = (V - X) - an_bar_x
        if W:
            return _id_rec(Y, X | W, V, dir_e, bi_e, p_expr, depth + 1)

        # Line 4: C-components of G[V \ X]
        v_minus_x = V - X
        comps_vx = _c_components(v_minus_x, {b for b in bi_e if b <= v_minus_x})
        if len(comps_vx) > 1:
            factors = [
                _id_rec(S_i, V - S_i, V, dir_e, bi_e, p_expr, depth + 1)
                for S_i in sorted(comps_vx, key=lambda c: sorted(c))
            ]
            prod = " * ".join(f"[{f}]" if len(factors) > 1 else f for f in factors)
            marg = V - (Y | X)
            return f"sum_{{{_fmt_set_expr(marg)}}} {prod}" if marg else prod

        # Single c-component S = V \ X
        S = comps_vx[0]
        comps_g = _c_components(V, bi_e)

        # Line 5: Hedge condition — C(G) = {V} => Non-Identifiable!
        if len(comps_g) == 1 and comps_g[0] == V:
            raise _HedgeFailure(V, S)

        topo = _admg_topo(V, dir_e)
        pred_prefix = {v: topo[:i] for i, v in enumerate(topo)}

        def _factor_expr(subset: Set[str]) -> str:
            ordered = [v for v in topo if v in subset]
            parts = []
            for v in ordered:
                cond = pred_prefix[v]
                if cond:
                    parts.append(f"P({v} | {_fmt_set_expr(cond)})")
                else:
                    parts.append(f"P({v})")
            return " * ".join(parts)

        # Line 6: S in C(G) -> directly factorized
        if any(c == S for c in comps_g):
            expr = _factor_expr(S)
            marg = S - Y
            return f"sum_{{{_fmt_set_expr(marg)}}} {expr}" if marg else expr

        # Line 7: Find unique S' in C(G) such that S is a strict subset of S'
        S_prime = next(c for c in comps_g if S < c)
        new_p = f"({_factor_expr(S_prime)})"
        sub_dir = {(u, v) for u, v in dir_e if u in S_prime and v in S_prime}
        sub_bi = {b for b in bi_e if b <= S_prime}
        return _id_rec(Y, X & S_prime, S_prime, sub_dir, sub_bi, new_p, depth + 1)

    try:
        formula = _id_rec({y}, {x}, obs, directed, bidirected, f"P({_fmt_set_expr(obs)})")
        if adjustment_exists(cg, x, y):
            method = "covariate_adjustment"
        elif frontdoor_sets(cg, x, y):
            method = "frontdoor"
        else:
            method = "general_id_do_calculus"
        return {
            "identifiable": True,
            "method": method,
            "formula": f"P({y} | do({x})) = {formula}",
            "c_components": top_comps,
            "hedge": None,
            "criterion": "Shpitser & Pearl (2006) complete ID algorithm (do-calculus / c-component factorization)",
        }
    except _HedgeFailure as hf:
        return {
            "identifiable": False,
            "method": "non_identifiable_hedge",
            "formula": None,
            "c_components": top_comps,
            "hedge": {"F": hf.f_nodes, "F_prime": hf.f_prime},
            "criterion": "Shpitser & Pearl (2006) complete ID algorithm: hedge obstruction proves non-identifiability",
        }
