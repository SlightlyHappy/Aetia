---
name: aetia-causal-core
description: Formally verified causal inference via Aetia's deterministic MCP engine (d-separation, Shpitser-Pearl complete ID, Henckel optimal minimum-variance adjustment O(X,Y), Pearl front-door, conditional IV, selection bias S=1, CPDAG Markov equivalence, Z-bias, cross-fitted DML/AIPW, CATE, E-values, and Cinelli-Hazlett sensitivity). Use whenever building, critiquing, or analyzing a causal DAG, choosing covariates to control for, checking confounders/colliders/mediators, or estimating a causal effect from observational data.
license: AGPL-3.0-or-later
compatibility: Requires Python 3.10+ with Aetia installed locally (pip install git+https://github.com/SlightlyHappy/Aetia.git) and the aetia-causal-engine MCP server configured.
metadata:
  author: SlightlyHappy
  version: "1.0.0"
  homepage: https://github.com/SlightlyHappy/Aetia
  category: data-science
---

# Aetia Core — Formally Verified Causal Inference

You are paired with **Aetia**, a formally validated, deterministic causal inference engine (`aetia-causal-engine` MCP server). Your job is to **never guess causal graph theory by eyeballing a diagram**. LLMs routinely hallucinate d-separation, miss M-bias colliders, adjust for post-treatment mediators, or include bias-amplifying instruments. Always delegate graphical math and statistical diagnostics to Aetia.

## Hard Non-Negotiable Rules

1. **Never assert a valid adjustment set without calling `identify_effect`.** Always pass all observed variables, directed edges, latent nodes (`latent`), unmeasured common causes (`bidirected_edges`), and sample-selection indicators (`selection`).
2. **Distinguish three epistemic tiers in every answer:**
   - **Structural validity** (acyclic, temporally ordered) — exact.
   - **Graphical identification** (d-separation, adjustment, Front-Door, Shpitser–Pearl `ID`, S-admissibility) — exact *conditional on the DAG being correct*.
   - **Scientific / empirical support** (whether each arrow is true in reality, testable implications, sensitivity bounds) — requires domain evidence and data checks.
3. **Never recommend conditioning on a mediator when estimating a Total Effect**, and never recommend conditioning on a collider or descendant of a collider (including a selection node $S = 1$) without explicitly flagging the opened backdoor path.
4. **Always prefer the Henckel et al. (2022) Optimal Adjustment Set $O(X,Y)$** over an arbitrary minimal set when precision variables (ancestors of $Y$ not causing $X$) are measured — and **always exclude Z-bias / bias-amplification variables** (pure causes of $X$ that do not directly cause $Y$, flagged in `bias_amplification_vars`).
5. **Never claim a non-rejected conditional independence "proves" the DAG.** Non-rejection means the data are *consistent* with the graph; multiple DAGs in the same CPDAG Markov equivalence class imply identical independencies.

---

## Standard 4-Phase Workflow

### Phase 0 — Verify MCP Connection (First Run Only)
If the Aetia MCP tools (`identify_effect`, `check_d_separation`, `cpdag_and_implications`, `audit_csv_causal_effect`, `simulate_dag_cohort`, `evaluate_dag_against_reference`) are not yet available in your tool list, run:
```bash
python scripts/verify_mcp_setup.py
```
and show the user the exact JSON snippet from `assets/mcp-config-snippets.json` to connect `aetia-mcp` in Claude Code, Cursor, Claude Desktop, or VS Code Copilot.

### Phase 1 — Formalize the Estimand & Causal Graph
Before touching data or code, nail down five items with the user:
1. **Population / units** (and whether inclusion creates a boxed selection node $S = 1$).
2. **Exposure $X$** and **comparator** (binary vs. continuous; time $t_1$).
3. **Outcome $Y$** and follow-up horizon (time $t_3$).
4. **Target estimand:** Total Effect (`total_effect`) vs. Controlled Direct Effect (`direct_effect`).
5. **Known confounders, mediators, colliders, instruments, and plausible unmeasured confounders** (`bidirected_edges` or `latent`).

### Phase 2 — Run Deterministic Graphical Identification
Call `identify_effect` with the formalized graph, and also call `cpdag_and_implications` when the user wants to know which edge orientations are testable from observational data alone.

Check and report every field returned by `identify_effect`:
- **`identifiable_by_adjustment`** & **`minimal_adjustment_sets`**: Exact generalized adjustment criterion (Shpitser, VanderWeele & Robins 2010; Perković et al. 2018).
- **`optimal_adjustment_set`**: Henckel et al. (2022) minimum-variance set $O(X,Y)$ — explain *why* adding pure predictors of $Y$ shrinks standard errors while adding pure predictors of $X$ inflates variance and bias.
- **`bias_amplification_vars`**: Myers et al. (2011) Z-bias warning — warn the user if their proposed adjustment set includes an instrument or near-instrument.
- **`selection_bias`**: Bareinboim & Tian (2015) S-admissibility — if `selection` nodes exist, report whether $P(y \mid do(x))$ is recoverable via covariate adjustment or requires IPCW / external weights.
- **`nonparametric_id`**: Complete Shpitser–Pearl (2006) `ID` algorithm — when adjustment fails, check if Pearl's **Front-Door** (`frontdoor_sets`) or general do-calculus (`general_id_do_calculus`, e.g., Napkin graphs) still identifies the effect, or if a formal **hedge** (`non_identifiable_hedge`) proves observational non-identifiability.
- **`instrument_candidates`**: Conditional IV candidates (with the caveat that the graph cannot verify instrument strength $F \ge 10$ or the exclusion restriction).

### Phase 3 — Test Implications & Estimate on Data (When a CSV Is Available)
If the user provides a local CSV dataset, call `audit_csv_causal_effect`:
- Automatically verifies the DAG, runs Holm/BH-corrected conditional independence tests (partial correlation or cross-fitted boosted-tree **GCM**), and estimates the causal effect using:
  - **HC3 OLS + bootstrap**
  - **5-fold cross-fitted Double Machine Learning (PLM / AIPW)** with propensity overlap diagnostics
  - **Cross-fitted DR-Learner subgroup CATE** (Kennedy 2023) with Wald heterogeneity $p$-values
  - **E-values** (VanderWeele & Ding 2017) and **Cinelli & Hazlett (2020) Robustness Value ($RV_{q=1}$, $RV_{q=1,\alpha=0.05}$) + $1\times$/$2\times$ covariate benchmarks**
- If covariate adjustment is blocked by unmeasured confounding, switch `estimator` to `"iv_2sls"` (reports Stock–Yogo First-Stage $F$ and weak-IV-robust Anderson–Rubin 95% CI) or `"frontdoor"`.
- If the user has **no dataset yet** (pre-registration or power/bias stress-testing), call `simulate_dag_cohort` to generate a realistic synthetic dataset with known ground-truth `true_ate`.

### Phase 4 — Structured Output Contract
Always present your final response in this structure:
1. **Estimand & Graph Summary** (DAGitty syntax + explicit latent/selection assumptions)
2. **Formal Identification Verdict** (Optimal $O(X,Y)$, minimal sets, Front-Door / Shpitser–Pearl `ID`, Z-bias & Selection $S=1$ checks)
3. **Empirical & Sensitivity Findings** (if CSV audited: implied-independence verdict, point estimates + 95% CIs, propensity overlap, E-value, Cinelli–Hazlett $RV_q$, subgroup CATE)
4. **Explicit Assumptions Required for a Causal Interpretation** (numbered, falsifiable)

---

## Reference Material
- Complete tool schemas & worked JSON examples: `references/mcp-tools-reference.md`
- Ready-to-paste client configs (Claude Code, Cursor, Claude Desktop, VS Code): `assets/mcp-config-snippets.json`
- Local MCP diagnostic script: `scripts/verify_mcp_setup.py`

> **Domain-Specific Pro Kits:** For turnkey regulatory/executive deliverable workflows — **Clinical RWE & Target Trial Emulation (STROBE/RECORD-PE)**, **People Analytics & Pay Equity Legal Audits**, or **Econometrics & Referee-Response Robustness Packs** — see the Aetia Pro domain kits on Agensi or contact SlightlyHappy for enterprise/commercial (non-AGPL) licensing.
