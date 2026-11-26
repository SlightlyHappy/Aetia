# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 SlightlyHappy. Aetia: https://github.com/SlightlyHappy/Aetia
# Created and maintained by SlightlyHappy. See NOTICE for the attribution terms.
"""Rigorous mathematical and statistical tests for Aetia's advanced causal engine:
- Henckel et al. (2022) Optimal Adjustment Set O(X, Y) & asymptotic variance proof
- Myers et al. (2011) Bias Amplification (Z-bias) detection
- Pearl (1995) Front-Door criterion & non-parametric/continuous Front-Door estimator
- 2SLS Instrumental Variable estimation, Stock-Yogo First-Stage F & Anderson-Rubin CI
- Cinelli & Hazlett (2020) omitted-variable sensitivity (RV_q, RV_{q,alpha}, benchmarks)
- Chickering (2002) CPDAG Markov Equivalence Class (v-structures + Meek R1-R4)
- Verbatim PDF/abstract quote verification gate
- MCP JSON-RPC 2.0 server tool listing & execution
"""

import math
import numpy as np
import pandas as pd
import pytest

from backend import causal_core as cc
from backend import data_analysis as da
from backend import literature_service as lit
from backend import mcp_server


def g(edges, bidirected=(), latent=()):
    nodes = {v for e in list(edges) + list(bidirected) for v in e} | set(latent)
    return cc.build_graph(nodes, edges, bidirected, latent)


# ---------------------------------------------------------------------------
# 1. Optimal Adjustment Set O(X, Y) & Variance Efficiency (Henckel et al. 2022)
# ---------------------------------------------------------------------------


def test_optimal_adjustment_set_includes_precision_and_excludes_instrument():
    # Z -> X -> Y, C -> X, C -> Y, P -> Y (P is precision variable; Z is instrument)
    cg = g([("Z", "X"), ("C", "X"), ("C", "Y"), ("P", "Y"), ("X", "Y")])
    opt = cc.optimal_adjustment_set(cg, "X", "Y")
    assert opt["exists"] is True
    assert opt["guaranteed_optimal"] is True
    assert set(opt["set"]) == {"C", "P"}
    assert "Z" not in opt["set"]


def test_optimal_set_has_strictly_lower_variance_than_minimal_and_instrument_sets():
    # Empirical check on simulated linear SCM: SE(C, P) < SE(C) < SE(C, Z)
    rng = np.random.default_rng(42)
    n = 3000
    Z = rng.normal(size=n)
    C = rng.normal(size=n)
    P = rng.normal(size=n)
    X = 1.4 * Z + 0.7 * C + rng.normal(scale=0.5, size=n)
    Y = 1.2 * X + 0.8 * C + 2.5 * P + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"Z": Z, "C": C, "P": P, "X": X, "Y": Y})
    m = {c: c for c in df.columns}

    se_opt = da.estimate_effect(df, m, "X", "Y", ["C", "P"], bootstrap=10)["estimators"]["regression"]["se"]
    se_min = da.estimate_effect(df, m, "X", "Y", ["C"], bootstrap=10)["estimators"]["regression"]["se"]
    se_z = da.estimate_effect(df, m, "X", "Y", ["C", "Z"], bootstrap=10)["estimators"]["regression"]["se"]
    assert se_opt < se_min < se_z


def test_bias_amplification_flags_unnecessary_instrument():
    cg = g([("Z", "X"), ("C", "X"), ("C", "Y"), ("X", "Y")])
    assert cc.bias_amplification_variables(cg, "X", "Y", {"C", "Z"}) == ["Z"]
    assert cc.bias_amplification_variables(cg, "X", "Y", {"C"}) == []


# ---------------------------------------------------------------------------
# 2. Front-Door Criterion & Estimator (Pearl 1995 / 2009)
# ---------------------------------------------------------------------------


def test_frontdoor_criterion_identifies_smoking_tar_cancer():
    # X <-> Y (unmeasured genotype), X -> M -> Y
    cg = g([("X", "M"), ("M", "Y")], bidirected=[("X", "Y")])
    assert not cc.adjustment_exists(cg, "X", "Y")
    fds = cc.frontdoor_sets(cg, "X", "Y")
    assert len(fds) == 1
    assert fds[0]["mediators"] == ["M"]
    assert "P(Y | do(X))" in fds[0]["formula"]


def test_frontdoor_fails_when_direct_edge_or_confounded_mediator_exists():
    # Direct edge X -> Y violates condition 1
    cg1 = g([("X", "M"), ("M", "Y"), ("X", "Y")], bidirected=[("X", "Y")])
    assert cc.frontdoor_sets(cg1, "X", "Y") == []
    # Unmeasured confounding X <-> M violates condition 2
    cg2 = g([("X", "M"), ("M", "Y")], bidirected=[("X", "Y"), ("X", "M")])
    assert cc.frontdoor_sets(cg2, "X", "Y") == []


def test_frontdoor_estimator_recovers_true_effect_under_severe_unmeasured_confounding():
    rng = np.random.default_rng(101)
    n = 6000
    U = rng.normal(size=n)  # unmeasured confounder!
    X = 1.5 * U + rng.normal(size=n)
    M = 0.8 * X + rng.normal(scale=0.5, size=n)
    Y = 1.5 * M + 2.0 * U + rng.normal(scale=0.5, size=n)  # true effect = 0.8 * 1.5 = 1.2
    df = pd.DataFrame({"X": X, "M": M, "Y": Y})

    naive_ols = np.polyfit(X, Y, 1)[0]
    assert abs(naive_ols - 1.2) > 0.5  # naive OLS severely biased by U

    fd = da.estimate_frontdoor(df, {"X": "X", "M": "M", "Y": "Y"}, "X", "Y", ["M"], bootstrap=100)
    assert fd["ci_low"] <= 1.2 <= fd["ci_high"]
    assert abs(fd["estimate"] - 1.2) < 0.08


def test_frontdoor_discrete_binary_recovers_true_ate():
    rng = np.random.default_rng(102)
    n = 15000
    U = rng.binomial(1, 0.5, size=n)
    X = rng.binomial(1, np.where(U == 1, 0.8, 0.2))
    M = rng.binomial(1, np.where(X == 1, 0.85, 0.15))
    # True E[Y | M, U] = 0.1 + 0.5*M + 0.35*U  => True ATE = (0.85 - 0.15) * 0.5 = 0.35
    Y = rng.binomial(1, 0.1 + 0.5 * M + 0.35 * U)
    df = pd.DataFrame({"X": X, "M": M, "Y": Y})

    fd = da.estimate_frontdoor(df, {"X": "X", "M": "M", "Y": "Y"}, "X", "Y", ["M"], bootstrap=80)
    assert abs(fd["estimate"] - 0.35) < 0.04


# ---------------------------------------------------------------------------
# 3. 2SLS Instrumental Variable Estimation + Weak-IV F + Anderson-Rubin CI
# ---------------------------------------------------------------------------


def test_iv_2sls_recovers_effect_with_strong_instrument():
    rng = np.random.default_rng(202)
    n = 5000
    U = rng.normal(size=n)
    W = rng.normal(size=n)
    Z = 0.4 * W + rng.normal(size=n)
    X = 0.9 * Z + 0.6 * W + 1.4 * U + rng.normal(scale=0.5, size=n)
    Y = 2.0 * X + 0.5 * W + 1.8 * U + rng.normal(scale=0.5, size=n)  # true effect = 2.0
    df = pd.DataFrame({"Z": Z, "W": W, "X": X, "Y": Y})

    iv = da.estimate_iv_2sls(df, {c: c for c in df.columns}, "X", "Y", "Z", ["W"])
    assert iv["weak_instrument"] is False
    assert iv["first_stage_f"] > 100
    assert iv["ci_low"] <= 2.0 <= iv["ci_high"]
    assert iv["anderson_rubin_ci"]["bounded"] is True
    assert iv["anderson_rubin_ci"]["low"] <= 2.0 <= iv["anderson_rubin_ci"]["high"]


def test_iv_2sls_flags_weak_instrument():
    rng = np.random.default_rng(203)
    n = 500
    U = rng.normal(size=n)
    Z = rng.normal(size=n)
    X = 0.03 * Z + 1.5 * U + rng.normal(size=n)  # very weak instrument
    Y = 1.0 * X + 1.5 * U + rng.normal(size=n)
    df = pd.DataFrame({"Z": Z, "X": X, "Y": Y})

    iv = da.estimate_iv_2sls(df, {c: c for c in df.columns}, "X", "Y", "Z")
    assert iv["weak_instrument"] is True
    assert iv["first_stage_f"] < 10.0


# ---------------------------------------------------------------------------
# 4. Cinelli & Hazlett (2020) Omitted-Variable Sensitivity Analysis
# ---------------------------------------------------------------------------


def test_cinelli_hazlett_rv_formula_and_benchmarking():
    rng = np.random.default_rng(303)
    n = 2000
    C = rng.normal(size=n)
    X = 0.6 * C + rng.normal(size=n)
    Y = 0.8 * X + 0.5 * C + rng.normal(size=n)
    res = da.cinelli_hazlett_sensitivity(Y, X, C.reshape(-1, 1), adjustment_labels=["C"])
    assert 0.0 < res["rv_q1_alpha"] < res["rv_q1"] < 1.0
    assert len(res["benchmarks"]) == 1
    b = res["benchmarks"][0]
    assert b["covariate"] == "C"
    assert b["survives_1x"] is True
    # Analytical check: RV = 0.5 * (sqrt(f^4 + 4 f^2) - f^2)
    r2 = res["partial_r2_yd_x"]
    f = math.sqrt(r2 / (1.0 - r2))
    expected_rv = 0.5 * (math.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    assert res["rv_q1"] == pytest.approx(expected_rv, abs=1e-3)


# ---------------------------------------------------------------------------
# 5. CPDAG Markov Equivalence Class (Chickering 2002 / Meek R1-R4)
# ---------------------------------------------------------------------------


def test_cpdag_distinguishes_v_structure_and_meek_r1_from_reversible_chain():
    # Pure chain A -> B -> C has NO v-structures -> both edges reversible
    chain = g([("A", "B"), ("B", "C")])
    c1 = cc.cpdag_edges(chain)
    assert c1["compelled"] == []
    assert len(c1["reversible"]) == 2

    # Immorality A -> C <- B plus C -> D: A->C and B->C compelled (v-structure),
    # and C->D compelled by Meek R1 (otherwise A->C<-D would create a new v-structure!)
    imm = g([("A", "C"), ("B", "C"), ("C", "D")])
    c2 = cc.cpdag_edges(imm)
    compelled = {(e["source"], e["target"]) for e in c2["compelled"]}
    assert compelled == {("A", "C"), ("B", "C"), ("C", "D")}
    assert c2["reversible"] == []


# ---------------------------------------------------------------------------
# 6. Verbatim Quote Grounding Gate
# ---------------------------------------------------------------------------


def test_verbatim_quote_verification():
    text = "In a prospective cohort of 1,741 shift workers, baseline stress predicted chronic insomnia (HR 1.84)."
    ok = lit.verify_verbatim_quote("baseline stress predicted chronic insomnia (HR 1.84)", text)
    assert ok["verified"] is True and ok["match_type"] == "exact"

    fake = lit.verify_verbatim_quote("randomized trial showed zero effect of shift work on sleep", text)
    assert fake["verified"] is False


# ---------------------------------------------------------------------------
# 7. MCP JSON-RPC 2.0 Server
# ---------------------------------------------------------------------------


def test_mcp_server_initialize_list_and_call():
    init = mcp_server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "aetia-causal-engine"

    listed = mcp_server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"identify_effect", "check_d_separation", "cpdag_and_implications", "evaluate_dag_against_reference"} <= names

    # Call identify_effect on a front-door graph
    res = mcp_server.handle_message({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "identify_effect",
            "arguments": {
                "nodes": ["X", "M", "Y"],
                "directed_edges": [["X", "M"], ["M", "Y"]],
                "bidirected_edges": [["X", "Y"]],
                "exposure": "X",
                "outcome": "Y",
            },
        },
    })
    sc = res["result"]["structuredContent"]
    assert sc["identifiable_by_adjustment"] is False
    assert sc["frontdoor_sets"][0]["mediators"] == ["M"]
    assert sc["nonparametric_id"]["identifiable"] is True


# ---------------------------------------------------------------------------
# 8. Complete Shpitser–Pearl ID Algorithm (Napkin Graph & Bow Hedge Witness)
# ---------------------------------------------------------------------------


def test_complete_id_identifies_napkin_graph_beyond_adjustment_and_frontdoor():
    # Classic Napkin Graph (Pearl & Mackenzie 2018):
    # W -> Z -> X -> Y with W <-> X and W <-> Y
    # Neither covariate adjustment NOR simple front-door applies, yet ID() identifies P(Y|do(X))!
    cg = g([("W", "Z"), ("Z", "X"), ("X", "Y")], bidirected=[("W", "X"), ("W", "Y")])
    assert not cc.adjustment_exists(cg, "X", "Y")
    assert cc.frontdoor_sets(cg, "X", "Y") == []
    res = cc.identify_nonparametric(cg, "X", "Y")
    assert res["identifiable"] is True
    assert res["method"] == "general_id_do_calculus"
    assert res["formula"] is not None and "P(Y | do(X))" in res["formula"]


def test_complete_id_proves_bow_graph_non_identifiable_with_hedge_witness():
    # Classic Bow Graph: X -> Y and X <-> Y => non-identifiable hedge on {X, Y}
    cg = g([("X", "Y")], bidirected=[("X", "Y")])
    res = cc.identify_nonparametric(cg, "X", "Y")
    assert res["identifiable"] is False
    assert res["method"] == "non_identifiable_hedge"
    assert set(res["hedge"]["F"]) == {"X", "Y"}


# ---------------------------------------------------------------------------
# 9. Selection Bias (S = 1) Diagnostics (Bareinboim & Tian 2015)
# ---------------------------------------------------------------------------


def test_selection_bias_detects_outcome_dependent_attrition_and_s_admissibility():
    # Case A: Selection S depends on both X and Y (X -> S <- Y) => NOT recoverable by adjustment
    cg_bad = cc.build_graph(["X", "Y", "S"], [("X", "Y"), ("X", "S"), ("Y", "S")], selection={"S"})
    sb_bad = cc.selection_bias_diagnostics(cg_bad, "X", "Y", set())
    assert sb_bad["has_selection"] is True
    assert sb_bad["recoverable_with_z"] is False
    assert sb_bad["selection_caused_by_outcome"] == ["S"]

    # Case B: Selection depends on baseline covariate C (C -> S, C -> Y, X -> Y) => S-admissible given C!
    cg_ok = cc.build_graph(["C", "X", "Y", "S"], [("C", "S"), ("C", "Y"), ("X", "Y")], selection={"S"})
    assert cc.selection_bias_diagnostics(cg_ok, "X", "Y", set())["recoverable_with_z"] is False
    sb_ok = cc.selection_bias_diagnostics(cg_ok, "X", "Y", {"C"})
    assert sb_ok["recoverable_with_z"] is True


# ---------------------------------------------------------------------------
# 10. Synthetic Cohort Simulator, CATE Heterogeneity, Overlap Hist & CSV Table Import
# ---------------------------------------------------------------------------


def test_simulate_dag_and_cate_detects_subgroup_heterogeneity():
    from backend.seed_data import get_seed_projects

    pa = next(p for p in get_seed_projects() if p.id == "proj_people_analytics_attrition")
    sim = da.simulate_dag_dataset(pa.nodes, pa.edges, n=2500, seed=2026)
    df = sim["df"]
    assert len(df) == 2500
    assert sim["true_ate"] is not None
    mapping = {c: c for c in df.columns}
    res = da.estimate_effect(df, mapping, "manager_coaching", "voluntary_attrition", ["baseline_engagement"], bootstrap=30)
    # Propensity overlap histogram & Cinelli-Hazlett contour curves populated
    assert len(res["estimators"]["dml"]["overlap"]["hist"]["treated"]) == 16
    assert len(res["sensitivity_ovb"]["null_contour"]) > 0
    # CATE subgroups computed across baseline_engagement
    cate = res["cate_subgroups"]
    assert len(cate["groups"]) == 1
    assert len(cate["groups"][0]["strata"]) == 2


def test_csv_edge_table_import():
    from backend.causal_engine import CausalEngine

    csv_text = (
        "source,target,source_role,target_role,edge_type,mechanism,source_group\n"
        "Age,Treatment,confounder,exposure,directed,Indication,Demographics\n"
        "Age,Mortality,confounder,outcome,directed,Baseline risk,Demographics\n"
        "Treatment,Mortality,exposure,outcome,directed,Drug effect,\n"
    )
    nodes, edges = CausalEngine.parse_edge_table(csv_text)
    assert len(nodes) == 3 and len(edges) == 3
    age = next(n for n in nodes if n.id == "age")
    assert age.role == "confounder" and age.group == "Demographics"


def test_mcp_selection_simulate_and_csv_audit(tmp_path):
    # 1. Selection bias in identify_effect
    sel_resp = mcp_server.call_tool(
        "identify_effect",
        {
            "nodes": ["X", "Y", "S"],
            "directed_edges": [["X", "Y"], ["X", "S"], ["Y", "S"]],
            "selection": ["S"],
            "exposure": "X",
            "outcome": "Y",
        },
    )
    assert sel_resp["selection_bias"]["has_selection"] is True
    assert sel_resp["selection_bias"]["recoverable_with_z"] is False

    # 2. simulate_dag_cohort writes CSV + returns true_ate
    csv_file = tmp_path / "sim_mcp.csv"
    sim_resp = mcp_server.call_tool(
        "simulate_dag_cohort",
        {
            "nodes": ["C", "P", "X", "Y"],
            "directed_edges": [["C", "X"], ["C", "Y"], ["P", "Y"], ["X", "Y"]],
            "exposure": "X",
            "outcome": "Y",
            "n": 800,
            "seed": 42,
            "output_csv_path": str(csv_file),
        },
    )
    assert csv_file.exists()
    assert sim_resp["n_rows"] == 800
    assert sim_resp["true_ate"] is not None

    # 3. audit_csv_causal_effect auto-selects Optimal O(X,Y) = {C, P} and estimates effect
    audit = mcp_server.call_tool(
        "audit_csv_causal_effect",
        {
            "csv_path": str(csv_file),
            "nodes": ["C", "P", "X", "Y"],
            "directed_edges": [["C", "X"], ["C", "Y"], ["P", "Y"], ["X", "Y"]],
            "exposure": "X",
            "outcome": "Y",
            "bootstrap": 10,
        },
    )
    assert set(audit["adjustment_used"]) == {"C", "P"}
    assert "dml" in audit["estimation"]["estimators"]
    assert audit["implications"]["tested"] >= 1
