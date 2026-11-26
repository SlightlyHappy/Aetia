# Aetia MCP Tools Reference

All tools are exposed by `aetia-mcp` (`python -m backend.mcp_server`) over standard JSON-RPC 2.0 stdio.

## 1. `identify_effect`
Computes complete graphical identification for `exposure -> outcome`:
- **Inputs:**
  - `nodes`: `string[]` — all variable names
  - `directed_edges`: `[source, target][]` — directed causal arrows
  - `bidirected_edges` *(optional)*: `[u, v][]` — unmeasured common causes ($u \leftrightarrow v$)
  - `latent` *(optional)*: `string[]` — explicitly unobserved variables
  - `selection` *(optional)*: `string[]` — sample-selection indicators ($S = 1$, boxed)
  - `exposure`: `string`
  - `outcome`: `string`
  - `adjusted` *(optional)*: `string[]` — researcher's candidate conditioning set $Z$
  - `estimand` *(optional)*: `"total_effect"` (default) or `"direct_effect"`
- **Key Output Fields:**
  - `identifiable_by_adjustment`: `boolean`
  - `minimal_adjustment_sets`: `string[][]`
  - `optimal_adjustment_set`: `{set, rationale, added_precision_vars}` (Henckel et al. 2022)
  - `frontdoor_sets`: Pearl (1995) front-door mediator sets
  - `nonparametric_id`: Complete Shpitser–Pearl (2006) `ID` result (`covariate_adjustment`, `frontdoor`, `general_id_do_calculus`, or `non_identifiable_hedge` with exact hedge witness)
  - `selection_bias`: Bareinboim & Tian (2015) S-admissibility check (`recoverable_with_z`, `s_admissible_set`, `selection_caused_by_outcome`, `opened_paths`)
  - `bias_amplification_vars`: Myers et al. (2011) Z-bias warning variables
  - `instrument_candidates`: Conditional instrumental variables

### Example: Napkin Graph (Non-Parametric ID Beyond Backdoor & Front-Door)
```json
{
  "nodes": ["W", "Z", "X", "Y"],
  "directed_edges": [["W", "Z"], ["Z", "X"], ["X", "Y"]],
  "bidirected_edges": [["W", "X"], ["W", "Y"]],
  "exposure": "X",
  "outcome": "Y"
}
```
Returns `identifiable_by_adjustment: false`, `nonparametric_id.identifiable: true`, `nonparametric_id.method: "general_id_do_calculus"`.

---

## 2. `check_d_separation`
Exact Pearlian d-separation test (`x ⊥ y | z`) with optional latent nodes and bidirected edges.

## 3. `cpdag_and_implications`
Returns:
- `cpdag`: Compelled (identifiable direction) vs. reversible edges under Chickering (2002) Meek rules R1–R4.
- `implied_independencies`: Every testable conditional independence implied by the DAG.

## 4. `audit_csv_causal_effect`
Runs an end-to-end formally verified causal audit on a local CSV file:
- Verifies DAG identification (auto-selecting Henckel Optimal $O(X,Y)$ if `adjusted` is omitted)
- Tests DAG-implied conditional independencies (Holm & Benjamini–Hochberg corrected; partial correlation or boosted-tree GCM)
- Estimates causal effects via:
  - `estimator: "adjustment"` → HC3 OLS + 5-fold cross-fitted DML (PLM/AIPW) + propensity overlap histogram + DR-Learner subgroup CATE + E-value + Cinelli–Hazlett (2020) $RV_q$ & covariate benchmarks
  - `estimator: "iv_2sls"` → 2SLS with Stock–Yogo First-Stage $F$ + Anderson–Rubin weak-IV-robust 95% CI
  - `estimator: "frontdoor"` → Pearl Front-Door estimator with bootstrap CI

## 5. `simulate_dag_cohort`
Simulates a synthetic observational dataset directly from any acyclic DAG (hiding latent variables) and returns the exact interventional ground-truth `true_ate` (optionally saving to `output_csv_path`).

## 6. `evaluate_dag_against_reference`
Benchmarks a candidate DAG against an expert reference DAG (both in DAGitty syntax) using Skeleton/Oriented F1, Structural Hamming Distance (SHD), and Adjustment Identification Distance (AID; Henckel, Würtzen & Weichwald 2024).
