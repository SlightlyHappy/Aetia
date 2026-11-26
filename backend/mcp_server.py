# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 SlightlyHappy. Aetia: https://github.com/SlightlyHappy/Aetia
# Created and maintained by SlightlyHappy. See NOTICE for the attribution terms.
"""
Model Context Protocol (MCP) server for Aetia's deterministic causal engine.

Exposes formally validated graph-theoretic causal inference tools over JSON-RPC 2.0
on stdio, so external AI agents (Claude Desktop, Cursor, Gemini CLI, automation
pipelines) can formally verify causal graphs instead of hallucinating graph math.

Run:
    python -m backend.mcp_server

Claude Desktop / MCP client config:
    {
      "mcpServers": {
        "aetia": {
          "command": "python",
          "args": ["-m", "backend.mcp_server"]
        }
      }
    }
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from . import __author__, __license__, __url__, __version__
from . import causal_core as cc
from . import dag_eval
from . import data_analysis as da
from .causal_engine import CausalEngine
from .schemas import CausalEdge, CausalNode

PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "identify_effect",
        "description": (
            "Compute complete causal identification for an exposure -> outcome pair on a DAG "
            "(with optional latent variables or bidirected edges): generalized adjustment criterion, "
            "all minimal adjustment sets, Henckel et al. (2022) optimal minimum-variance adjustment set, "
            "Pearl front-door sets, conditional instrument candidates, and bias-amplification (Z-bias) warnings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {"type": "string"}, "description": "All variable names."},
                "directed_edges": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
                    "description": "List of [source, target] directed arrows.",
                },
                "bidirected_edges": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
                    "description": "Optional [u, v] pairs sharing an unmeasured common cause.",
                },
                "latent": {"type": "array", "items": {"type": "string"}, "description": "Optional unobserved node names."},
                "selection": {"type": "array", "items": {"type": "string"}, "description": "Optional sample-selection nodes (S=1, implicitly conditioned on)."},
                "exposure": {"type": "string"},
                "outcome": {"type": "string"},
                "adjusted": {"type": "array", "items": {"type": "string"}, "description": "Optional conditioning set Z to evaluate."},
                "estimand": {"type": "string", "enum": ["total_effect", "direct_effect"], "default": "total_effect"},
            },
            "required": ["nodes", "directed_edges", "exposure", "outcome"],
        },
    },
    {
        "name": "check_d_separation",
        "description": "Exact Pearlian d-separation test: is X d-separated from Y given Z in a DAG?",
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {"type": "string"}},
                "directed_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "bidirected_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "latent": {"type": "array", "items": {"type": "string"}},
                "x": {"type": "array", "items": {"type": "string"}},
                "y": {"type": "array", "items": {"type": "string"}},
                "z": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["nodes", "directed_edges", "x", "y"],
        },
    },
    {
        "name": "cpdag_and_implications",
        "description": (
            "Compute the Markov Equivalence Class (CPDAG via v-structures and Meek rules R1-R4) showing "
            "which edges are compelled vs reversible, plus all testable conditional independencies implied by the DAG."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {"type": "string"}},
                "directed_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "bidirected_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "latent": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["nodes", "directed_edges"],
        },
    },
    {
        "name": "evaluate_dag_against_reference",
        "description": (
            "Evaluate a candidate DAG (e.g. an AI-drafted DAG) against an expert reference DAG using "
            "Skeleton/Oriented F1, Structural Hamming Distance (SHD), Adjustment Identification Distance "
            "(Henckel, Würtzen & Weichwald 2024), and target-effect validity."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate_dagitty": {"type": "string", "description": "Candidate graph in DAGitty syntax."},
                "reference_dagitty": {"type": "string", "description": "Reference graph in DAGitty syntax."},
                "exposure": {"type": "string"},
                "outcome": {"type": "string"},
            },
            "required": ["candidate_dagitty", "reference_dagitty"],
        },
    },
    {
        "name": "audit_csv_causal_effect",
        "description": (
            "Run an end-to-end formally verified causal audit on a local CSV dataset given a DAG: "
            "verifies identification (selecting the Henckel Optimal O(X,Y) or minimal set if not provided), "
            "tests DAG-implied conditional independencies (Holm/BH corrected), and estimates the causal effect "
            "using HC3 OLS, 5-fold cross-fitted Double ML (AIPW/PLM), DR-Learner subgroup CATE, E-values, "
            "Cinelli-Hazlett (2020) sensitivity bounds, or 2SLS IV / Pearl Front-Door when requested."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "csv_path": {"type": "string", "description": "Absolute or workspace path to a local CSV file."},
                "nodes": {"type": "array", "items": {"type": "string"}},
                "directed_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "bidirected_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "latent": {"type": "array", "items": {"type": "string"}},
                "selection": {"type": "array", "items": {"type": "string"}},
                "exposure": {"type": "string"},
                "outcome": {"type": "string"},
                "adjusted": {"type": "array", "items": {"type": "string"}, "description": "Optional adjustment set; auto-selects Optimal O(X,Y) if omitted."},
                "estimator": {"type": "string", "enum": ["adjustment", "iv_2sls", "frontdoor"], "default": "adjustment"},
                "instrument": {"type": "string", "description": "Instrument variable name (for estimator='iv_2sls')."},
                "mediators": {"type": "array", "items": {"type": "string"}, "description": "Front-door mediator names (for estimator='frontdoor')."},
                "run_implications": {"type": "boolean", "default": True},
                "bootstrap": {"type": "integer", "default": 40},
            },
            "required": ["csv_path", "nodes", "directed_edges", "exposure", "outcome"],
        },
    },
    {
        "name": "simulate_dag_cohort",
        "description": (
            "Simulate a synthetic observational cohort directly from a DAG with a known ground-truth "
            "interventional causal effect (hiding latent variables). Optionally writes the CSV to disk "
            "for stress-testing estimators, power calculations, or pre-registration."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {"type": "string"}},
                "directed_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "bidirected_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "latent": {"type": "array", "items": {"type": "string"}},
                "selection": {"type": "array", "items": {"type": "string"}},
                "exposure": {"type": "string"},
                "outcome": {"type": "string"},
                "n": {"type": "integer", "default": 2000},
                "seed": {"type": "integer", "default": 2026},
                "output_csv_path": {"type": "string", "description": "Optional path to save simulated CSV."},
            },
            "required": ["nodes", "directed_edges", "exposure", "outcome"],
        },
    },
]


def _cg_from_args(args: Dict[str, Any]) -> cc.CausalGraph:
    nodes = list(args.get("nodes") or [])
    directed = [(e[0], e[1]) for e in (args.get("directed_edges") or []) if len(e) == 2]
    bidirected = [(e[0], e[1]) for e in (args.get("bidirected_edges") or []) if len(e) == 2]
    latent = list(args.get("latent") or [])
    selection = list(args.get("selection") or [])
    for u, v in directed + bidirected:
        if u not in nodes:
            nodes.append(u)
        if v not in nodes:
            nodes.append(v)
    return cc.build_graph(nodes, directed, bidirected, latent, selection)


def call_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "identify_effect":
        cg = _cg_from_args(args)
        if not cg.is_dag():
            return {"is_dag": False, "cycles": cg.cycles(), "error": "Graph contains directed cycle(s)."}
        x, y = str(args["exposure"]), str(args["outcome"])
        estimand = str(args.get("estimand", "total_effect"))
        z = set(args.get("adjusted") or [])
        search = cc.minimal_sets(cg, x, y, estimand=estimand)
        current_valid = (
            cc.is_single_door_set(cg, x, y, z)
            if estimand == "direct_effect"
            else cc.is_adjustment_set(cg, x, y, z)
        )
        return {
            "is_dag": True,
            "exposure": x,
            "outcome": y,
            "estimand": estimand,
            "identifiable_by_adjustment": cc.adjustment_exists(cg, x, y) if estimand == "total_effect" else bool(search.sets),
            "current_adjusted": sorted(z),
            "current_adjustment_valid": current_valid,
            "minimal_adjustment_sets": [sorted(s) for s in search.sets],
            "optimal_adjustment_set": cc.optimal_adjustment_set(cg, x, y) if estimand == "total_effect" else None,
            "frontdoor_sets": cc.frontdoor_sets(cg, x, y) if estimand == "total_effect" else [],
            "nonparametric_id": cc.identify_nonparametric(cg, x, y) if estimand == "total_effect" else None,
            "selection_bias": cc.selection_bias_diagnostics(cg, x, y, z) if estimand == "total_effect" else None,
            "instrument_candidates": cc.instrument_candidates(cg, x, y),
            "bias_amplification_vars": cc.bias_amplification_variables(cg, x, y, z) if estimand == "total_effect" else [],
            "structural_roles": cc.structural_roles(cg, x, y),
        }

    if name == "check_d_separation":
        cg = _cg_from_args(args)
        if not cg.is_dag():
            return {"is_dag": False, "cycles": cg.cycles()}
        xs = set(args.get("x") or [])
        ys = set(args.get("y") or [])
        zs = set(args.get("z") or [])
        return {
            "is_dag": True,
            "d_separated": cc.d_separated(cg, xs, ys, zs),
            "x": sorted(xs),
            "y": sorted(ys),
            "z": sorted(zs),
        }

    if name == "cpdag_and_implications":
        cg = _cg_from_args(args)
        if not cg.is_dag():
            return {"is_dag": False, "cycles": cg.cycles()}
        return {
            "is_dag": True,
            "cpdag": cc.cpdag_edges(cg),
            "implied_independencies": cc.implied_independencies(cg),
        }

    if name == "evaluate_dag_against_reference":
        c_nodes, c_edges = CausalEngine.parse_dagitty(str(args["candidate_dagitty"]))
        r_nodes, r_edges = CausalEngine.parse_dagitty(str(args["reference_dagitty"]))
        cand = {
            "nodes": [{"id": n.id, "label": n.label, "role": n.role, "observed": n.observed} for n in c_nodes],
            "edges": [{"source": e.source, "target": e.target, "edge_type": e.edge_type} for e in c_edges],
        }
        ref = {
            "nodes": [{"id": n.id, "label": n.label, "role": n.role, "observed": n.observed} for n in r_nodes],
            "edges": [{"source": e.source, "target": e.target, "edge_type": e.edge_type} for e in r_edges],
        }
        return dag_eval.compare(
            cand,
            ref,
            exposure=args.get("exposure"),
            outcome=args.get("outcome"),
        )

    if name == "audit_csv_causal_effect":
        from pathlib import Path
        import pandas as pd

        csv_path = Path(str(args["csv_path"])).expanduser().resolve()
        if not csv_path.exists() or not csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        cg = _cg_from_args(args)
        if not cg.is_dag():
            return {"is_dag": False, "cycles": cg.cycles(), "error": "Graph contains directed cycle(s)."}

        x, y = str(args["exposure"]), str(args["outcome"])
        df = pd.read_csv(csv_path)
        mapping = {v: v for v in cg.observed if v in df.columns}
        if x not in mapping or y not in mapping:
            raise ValueError(f"Exposure '{x}' and outcome '{y}' must match CSV columns. Found: {list(df.columns)[:20]}")

        estimator = str(args.get("estimator", "adjustment"))
        bootstrap = max(0, min(int(args.get("bootstrap", 40)), 500))
        opt = cc.optimal_adjustment_set(cg, x, y)
        min_sets = cc.minimal_sets(cg, x, y).sets
        raw_z = args.get("adjusted")
        if raw_z is not None:
            z_list = [str(v) for v in raw_z]
            z_source = "caller-supplied adjustment set"
        elif opt and opt.get("set") is not None and all(v in mapping for v in opt["set"]):
            z_list = list(opt["set"])
            z_source = "Henckel et al. (2022) optimal minimum-variance set O(X,Y)"
        elif min_sets:
            z_list = sorted(next((s for s in min_sets if all(v in mapping for v in s)), min_sets[0]))
            z_source = "first valid minimal adjustment set"
        else:
            z_list = []
            z_source = "no valid covariate adjustment set"

        implications = None
        if args.get("run_implications", True):
            raw_imps = cc.implied_independencies(cg)
            fmt_imps = [
                {
                    "a": {"id": imp["a"], "label": imp["a"]},
                    "b": {"id": imp["b"], "label": imp["b"]},
                    "given": [{"id": g, "label": g} for g in imp["given"]],
                }
                for imp in raw_imps
            ]
            implications = da.check_implications(df, mapping, fmt_imps, method="auto")

        sel_diag = cc.selection_bias_diagnostics(cg, x, y, set(z_list))
        np_id = cc.identify_nonparametric(cg, x, y)
        z_bias = cc.bias_amplification_variables(cg, x, y, set(z_list))

        if estimator == "iv_2sls":
            inst = str(args.get("instrument") or "")
            if not inst:
                cands = cc.instrument_candidates(cg, x, y)
                if not cands:
                    raise ValueError("No instrument specified and no graph-valid instrument candidate found.")
                inst = cands[0]["id"]
            est_res = da.estimate_iv_2sls(df, mapping, x, y, inst, covariates=z_list)
        elif estimator == "frontdoor":
            meds = list(args.get("mediators") or [])
            if not meds:
                fds = cc.frontdoor_sets(cg, x, y)
                if not fds:
                    raise ValueError("No mediators specified and no Pearl front-door set found in DAG.")
                meds = fds[0]["mediators"]
            est_res = da.estimate_frontdoor(df, mapping, x, y, meds, bootstrap=bootstrap)
        else:
            if not cc.is_adjustment_set(cg, x, y, set(z_list)):
                return {
                    "is_dag": True,
                    "identifiable_by_adjustment": False,
                    "error": f"Adjustment set {z_list} is NOT valid for {x} -> {y}.",
                    "minimal_adjustment_sets": [sorted(s) for s in min_sets],
                    "optimal_adjustment_set": opt,
                    "nonparametric_id": np_id,
                    "selection_bias": sel_diag,
                    "implications": implications,
                }
            est_res = da.estimate_effect(df, mapping, x, y, z_list, bootstrap=bootstrap)

        return {
            "is_dag": True,
            "csv_path": str(csv_path),
            "n_rows": int(len(df)),
            "exposure": x,
            "outcome": y,
            "estimator": estimator,
            "adjustment_used": z_list,
            "adjustment_source": z_source,
            "optimal_adjustment_set": opt,
            "nonparametric_id": np_id,
            "selection_bias": sel_diag,
            "bias_amplification_vars": z_bias,
            "implications": implications,
            "estimation": est_res,
        }

    if name == "simulate_dag_cohort":
        from pathlib import Path

        x, y = str(args["exposure"]), str(args["outcome"])
        lat = set(args.get("latent") or [])
        sel = set(args.get("selection") or [])
        raw_nodes = list(args.get("nodes") or [])
        directed = [(e[0], e[1]) for e in (args.get("directed_edges") or []) if len(e) == 2]
        bidirected = [(e[0], e[1]) for e in (args.get("bidirected_edges") or []) if len(e) == 2]
        for u, v in directed + bidirected:
            if u not in raw_nodes:
                raw_nodes.append(u)
            if v not in raw_nodes:
                raw_nodes.append(v)

        c_nodes: List[CausalNode] = []
        for nid in raw_nodes:
            role = (
                "exposure" if nid == x else
                "outcome" if nid == y else
                "latent" if nid in lat else
                "selection" if nid in sel else
                "other"
            )
            c_nodes.append(CausalNode(id=nid, label=nid, role=role, observed=(nid not in lat)))
        c_edges: List[CausalEdge] = [
            CausalEdge(source=u, target=v, edge_type="directed", approved_by_researcher=True)
            for u, v in directed
        ] + [
            CausalEdge(source=u, target=v, edge_type="bidirected", approved_by_researcher=True)
            for u, v in bidirected
        ]
        seed = int(args.get("seed", 2026))
        sim = da.simulate_dag_dataset(
            c_nodes,
            c_edges,
            n=int(args.get("n", 2000)),
            seed=seed,
        )
        csv_text = sim["df"].to_csv(index=False)
        out_path = args.get("output_csv_path")
        saved_to = None
        if out_path:
            p = Path(str(out_path)).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(csv_text, encoding="utf-8")
            saved_to = str(p)
        return {
            "n_rows": sim["n_rows"],
            "columns": list(sim["df"].columns),
            "true_ate": sim["true_ate"],
            "latent_omitted": sim["latent_omitted"],
            "seed": seed,
            "saved_to": saved_to,
            "preview_csv": "\n".join(csv_text.splitlines()[:6]),
        }

    raise ValueError(f"Unknown tool: {name}")


def handle_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 MCP message and return a response (or None for notifications)."""
    mid = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "aetia-causal-engine",
                    "version": __version__,
                    "author": __author__,
                    "license": __license__,
                    "url": __url__,
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            payload = call_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": mid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Line-delimited JSON-RPC 2.0 MCP server loop over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        resp = handle_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
