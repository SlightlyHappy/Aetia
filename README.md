<div align="center">

![Aetia](docs/assets/hero-banner.svg)

# Aetia

**An open-source, formally validated workspace for building causal models you can test against data, audit with evidence, and defend.**

*From Greek **αἰτία** (aetia) — "cause, reason, inquiry."*  
Created and maintained by [**SlightlyHappy**](https://github.com/SlightlyHappy).

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-3b82f6.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-10b981.svg)](pyproject.toml)
[![Validated](https://img.shields.io/badge/engine-100%25_validated-0f766e.svg)](docs/VALIDATION.md)
[![MCP Server](https://img.shields.io/badge/MCP-JSON--RPC_2.0-a855f7.svg)](#model-context-protocol-mcp-server)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-34d399.svg)](CONTRIBUTING.md)

[What it does](#what-it-does) ·
[Real-world applications](#real-world-applications) ·
[Live interface](#live-interface) ·
[Three kinds of answer](#three-kinds-of-answer) ·
[Validation & math](#validation) ·
[AI benchmark & governance](#evaluating-ai-drafted-dags) ·
[MCP server](#model-context-protocol-mcp-server) ·
[Quickstart](#quickstart)

</div>

---

## What it does

A directed acyclic graph (DAG) is a researcher's or analyst's causal assumptions written down in formal mathematics. Get the structure wrong and every downstream regression, ML model, or policy decision inherits the error: an unmeasured confounder, a mediator adjusted away, an instrument that amplifies bias, or a selection collider that manufactures a spurious effect.

**Aetia** unifies four traditionally fragmented workflows into one self-hostable system:

1. **A formally validated deterministic causal engine** (`backend/causal_core.py`) implementing complete graphical identification criteria: the **generalised adjustment criterion** (Shpitser et al. 2010; Perković et al. 2018), asymptotically **optimal minimum-variance adjustment sets** $O(X,Y)$ (Henckel, Perković & Maathuis 2022), **bias-amplification (Z-bias)** detection, the **complete Shpitser–Pearl non-parametric `ID` algorithm** (c-component / district decomposition identifying Front-Door, Napkin, and multi-district graphs or proving non-identifiability with an explicit hedge witness), **Selection Bias ($S = 1$)** S-admissibility diagnostics (Bareinboim & Tian 2015), **conditional instrument candidates**, the **single-door criterion**, **CPDAG Markov equivalence** (Chickering 2002 / Meek rules R1–R4), and all testable conditional independencies.
2. **End-to-end statistical testing, estimation, CATE & visual sensitivity diagnostics** (`backend/data_analysis.py`): upload a CSV or click **Simulate synthetic cohort** directly from any DAG (with a known ground-truth causal effect), test every implied independence (partial correlation or cross-fitted boosted-tree **Generalised Covariance Measure**, Holm & BH corrected), then estimate effects with **HC3 OLS + bootstrap**, **cross-fitted Double Machine Learning (PLM / AIPW)** with a live **Propensity Overlap Density plot**, **Heterogeneous Treatment Effects (CATE)** via cross-fitted DR-Learner with Wald heterogeneity tests, **2SLS Instrumental Variables** (Stock–Yogo First-Stage $F$ + Anderson–Rubin weak-IV-robust CIs), **Pearl's Front-Door estimator**, **E-values**, and **Cinelli & Hazlett (2020) 2D sensitivity contour plots & covariate benchmarks**.
3. **A strictly gated AI & literature collaborator** (`backend/agents.py`, `backend/validation.py`, `backend/untrusted.py`): helps frame questions, search OpenAlex/Crossref/PubMed/CORE/Google Scholar/Tavily, parse uploaded PDFs, verify quotes verbatim against source text, and draft competing DAGs. The model **cannot mutate research state**: every suggestion passes a schema, graph, citation, and identification-diff validation gate before human approval, with full prompt-injection isolation.
4. **Enterprise automation & agent interoperability** (`backend/mcp_server.py`, `backend/security.py`, `backend/net.py`): ships an **MCP (Model Context Protocol) server** so external AI agents (Claude Desktop, Cursor, Gemini CLI) can call Aetia's verified math instead of hallucinating graph properties, an **OpenAPI 3.1** specification (`/api/openapi.json`), an enforced **local-only offline boundary**, and a hardened Docker deployment with passphrase auth, rate-limited lockouts, and hosted read-only settings lockdown.

---

## Real-world applications

Causal assumptions look different across industries, yet the underlying identification mathematics, data validation, and auditability requirements are identical:

| Domain | Real-world decision problem | How Aetia solves it |
| :--- | :--- | :--- |
| **Biotech, Pharma & Clinical RWE** | Target-trial emulation on EHR/claims data, confounding by indication, post-treatment biomarker mediators, healthy-user unmeasured confounding | Models latent confounders ($\leftrightarrow$), flags mediator overadjustment and hospital-admission colliders, runs AIPW with overlap checks, computes **E-values** and **Cinelli–Hazlett** bounds, keeps patient CSVs and PDFs 100% local via enforced `OFFLINE_MODE`. |
| **People Analytics, HR & Org Science** | Measuring manager-coaching ROI on voluntary attrition, auditing pay equity (total vs. direct effect across post-hire promotion mediators), optional pulse-survey selection bias | Distinguishes pre-hire confounders from post-hire mediators, flags survey-completion colliders, recommends **minimum-variance optimal adjustment sets** including external labor-market precision variables, and produces auditable dossiers for HR/Legal governance. |
| **Economics, Policy & Experimentation** | Returns to schooling, job-training evaluation, hybrid-work productivity, natural experiments with unmeasured ability/selection | Identifies conditional instruments and runs **2SLS with First-Stage $F$ and Anderson–Rubin CIs**, identifies and estimates **Front-Door** pathways when covariate adjustment fails, and exports reproducible R (`dagitty`/`ggdag`) and Python (`DoWhy`) code. |
| **Applied AI Systems & Automation** | Preventing LLM hallucination in high-stakes scientific and analytical workflows | Enforces a hard architectural boundary between probabilistic LLM proposals and deterministic mathematical truth; benchmarks LLM graph extraction via **Adjustment Identification Distance (AID)**; exposes verified tools over **MCP**. |

---

## Live interface

### 1. Interactive Tri-Pane Workspace: Sources, Identification Engine & Socratic Assistant
Three resizable panes with real-time graphical identification, evidence-graded arrows, Pathway Lenses (*Open backdoor*, *Causal paths*, *Weak evidence*, *CPDAG reversible*), and human-gated AI proposals:

<div align="center">

![Aetia Workspace](docs/assets/screenshot-workspace.png)

</div>

### 2. People Analytics Case Study: Optimal Minimum-Variance Set $O(X,Y)$ & Pathway Lenses
Highlighting causal pathways on the worked **Manager Coaching & Employee Voluntary Attrition** study—showing the distinction between minimal sets (`{Baseline Team Engagement}`), the Henckel et al. (2022) **minimum-variance optimal set** (`{Baseline Team Engagement, Local Labor Market Tightness}`), and the *Optional Pulse Survey Response* collider trap:

<div align="center">

![Aetia People Analytics & Pathway Lens](docs/assets/screenshot-people-analytics.png)

</div>

### 3. Data Validation, Cross-Fitted Double ML, Propensity Overlap, Cinelli–Hazlett Contours & CATE Subgroups
Testing every DAG-implied conditional independence (GCM / partial correlation), estimating causal effects with HC3 regression and 5-fold cross-fitted Double ML (AIPW/PLM), rendering **Propensity Score Overlap** and **Cinelli–Hazlett (2020) 2D Sensitivity Contour** diagnostics, and auditing **Subgroup CATE Heterogeneity** via DR-Learner:

<div align="center">

![Aetia Data Analysis, DML & Sensitivity](docs/assets/screenshot-data-dml.png)

</div>

---

## Three kinds of answer

Aetia keeps three kinds of statement strictly separate because they have fundamentally different epistemic standing:

| Tier | What it answers | How it is established | How far to trust it |
| :--- | :--- | :--- | :--- |
| **1. Structural validity** | Is the graph acyclic? Do directed arrows respect temporal waves? | Graph algorithms | Exact |
| **2. Graphical identification** | Given *this* DAG, which sets identify the effect (minimal & optimal $O(X,Y)$)? Does Pearl's front-door hold? Which variables are instrument candidates? Which edges are observationally reversible (CPDAG)? | Complete graphical criteria (Shpitser et al. 2010; Perković et al. 2018; Henckel et al. 2022; Pearl 1995/2009; Chickering 2002) | Exact, **conditional on the graph being right**. Every result lists the assumptions it rests on. |
| **3. Scientific support** | How well supported is each arrow that identification relies on? | Per-arrow evidence classes and researcher-assessed study links (with verbatim quote verification) | A documented scientific judgement. Weakest links are highlighted directly on the canvas. |

### Evidence classes

Every arrow carries an explicit evidence class, and every linked study records design, population, whether directionality is established, limitations, and researcher assessment (`supports`, `weakly supports`, `contradicts`, `not assessed`). Linking a paper never silently upgrades an arrow's evidence class; cross-sectional designs are automatically marked `"direction not established"`.

| Class | Meaning |
| :--- | :--- |
| **Experimental evidence** | Relationship investigated through a randomized intervention |
| **Quasi-experimental evidence** | Causal inference from an IV, DiD, RDD, or Mendelian Randomization design |
| **Empirical association** | Observed statistical relationship; does not establish causal direction |
| **Mechanistic evidence** | Supports a biological, economic, or behavioral mechanism |
| **Author hypothesis** | Proposed by a paper's authors, not empirically tested there |
| **Researcher hypothesis** | Domain assumption entered by the researcher |
| **AI hypothesis** | Proposed by the assistant, until explicitly reclassified by the researcher |

---

## Validation

Aetia's graph algorithms and statistical estimators are validated against independent implementations and against synthetic structural causal models with known ground-truth effects. The full reproducible study is in [**docs/VALIDATION.md**](docs/VALIDATION.md):

| Verification check | Result |
| :--- | :--- |
| **d-separation** vs. independent ancestral moral-graph implementation (Lauritzen et al. 1990) & `networkx` | **10,000 / 10,000 (100.00% agreement)** |
| **Generalised adjustment criterion** vs. independent path-based definition across all subsets | **5,980 / 5,980 (100.00% agreement)** |
| **Adjustment existence** vs. brute-force search & inclusion-minimality of reported minimal sets | **400 / 400** & **430 / 430 (100.00%)** |
| **Exactness on random linear SCMs** (exact population covariance) | **3,898 certified sets exact to $2.0 \times 10^{-15}$**; 3,904 rejected sets biased in 100% (median bias 0.246) |
| **Finite-sample 95% CI coverage** (1,000 simulated datasets, $n = 2{,}000$) | **95.7% empirical coverage** |
| **Double Machine Learning (PLM)** under non-linear confounding (60 replications, $n = 1{,}500$) | Cuts mean bias from **+0.399** (unadjusted) to **-0.007** (96.7% CI coverage) |
| **Advanced estimators & complete ID** (`docs/VALIDATION.md` §7–8, `tests/test_advanced_causal.py`) | Optimal $O(X,Y)$ SE **0.0071** < Minimal **0.0352** < Z-bias **0.0976**; under severe unmeasured confounding (30 reps, $n=2{,}000$), **Front-Door** MAE **0.026** & **2SLS** MAE **0.047** vs. Naive OLS **0.838**; **Shpitser–Pearl `ID`** identifies Napkin graphs & proves Bow hedges; **Selection Bias ($S=1$)** S-admissibility, **Cinelli–Hazlett** $RV_q$, **DR-Learner CATE**, and **CPDAG** Meek R1–R4 verified |

Reproduce the full test and validation suite locally:

```bash
pip install -r requirements-dev.txt
pytest                                  # 121 tests covering math, estimators, CATE, security, offline guard, MCP
python scripts/validation_report.py     # Full Monte Carlo study -> docs/VALIDATION.md
```

---

## Evaluating AI-drafted DAGs

Language models can draft causal graphs from text or PDFs—but how often do those drafts lead to a **valid statistical analysis**? Aetia evaluates any candidate graph against an expert reference graph both in the UI and via a reproducible 12-case multi-disciplinary benchmark (`benchmarks/cases/` $\to$ [**docs/BENCHMARK.md**](docs/BENCHMARK.md)):

- **12 Reference Benchmark Cases** spanning **Epidemiology & Biotech/RWE** (*Birthweight Paradox*, *Smoking–Tar–Cancer Front-Door*, *Statin–CVD Target Trial*, *Sepsis Alert Fatigue*, *Sleep Deprivation & Cognition*), **Economics & Policy** (*Card Education–Wages IV*, *LaLonde Job Training*, *Remote Work Productivity*), **People Analytics / HR** (*Pay Equity Mediation*, *Manager Coaching & Voluntary Attrition*), and **Causal Foundations** (*Berkeley Admissions Paradox*, *M-Bias Collider Trap*).
- **Dual Metrics:**
  - **Structural agreement:** Skeleton F1, Oriented-Edge F1, and Structural Hamming Distance (SHD).
  - **Inferential agreement:** **Adjustment Identification Distance (AID)** (Henckel, Würtzen & Weichwald 2024) — the share of variable pairs whose causal identification strategy read off the draft would be *wrong* in the reference graph — plus a direct target-effect verdict.

```bash
python scripts/benchmark_extraction.py --repeats 5   # Benchmark your configured LLM provider
```

---

## Architecture & AI governance

```mermaid
flowchart TB
    subgraph AI["AI Reasoning Layer (Untrusted Proposals)"]
        M["Topic · Interview · Critique · Literature · Methods · Deep Research"]
    end
    subgraph Gate["Validation & Approval Gate (backend/validation.py)"]
        V["Schema · References · Acyclicity · Time Order<br/>Citation Resolution · Identification Diff · Human Decision"]
    end
    subgraph State["Authoritative Research State (SQLite WAL)"]
        S["Graph · Evidence Classes & Links · Causal Question<br/>Datasets · Versions · Provenance Audit Log"]
    end
    subgraph Engine["Deterministic Mathematical Core (backend/causal_core.py)"]
        E["d-Separation · Generalised Adjustment · Optimal O(X,Y)<br/>Front-Door · Instruments · CPDAG · Implied Independencies"]
    end
    subgraph Out["Statistical & Integration Outputs"]
        O["GCM / Partial Corr · HC3 OLS · DML / AIPW · 2SLS · Front-Door<br/>E-Values · Cinelli–Hazlett · MCP Server · OpenAPI 3.1 · R/DoWhy/TikZ"]
    end

    Docs["Retrieved Papers, Web Pages, Uploaded PDFs"] -. "untrusted data only (backend/untrusted.py)" .-> AI
    AI -->|structured proposals only| Gate -->|accepted & re-validated| State --> Engine --> Out
    Researcher["Researcher Direct Edits"] --> State
```

- **Hard Separation of Authority:** The assistant can never write to the graph or library directly. Every AI arrow enters as `ai_hypothesis` only after passing `validate_proposal()` (checking acyclicity, references, citation existence, and showing the exact **identification diff** before acceptance) and re-validation on accept.
- **Prompt-Injection Defense in Depth (`backend/untrusted.py`):** Retrieved abstracts, web results, and PDF text are stripped of delimiter look-alikes, wrapped in `<untrusted_document>` data envelopes, scanned for instruction-like patterns, and flagged sources are excluded from automatic proposals.
- **Verbatim Quote Grounding (`verify_verbatim_quote`):** Programmatically checks extracted paper quotes against the actual PDF/abstract text before treating them as verified evidence.
- **Reproducible Provenance:** Every accepted change snapshots a `GraphVersion` and logs provider, model, SHA-256 prompt hash, and source IDs.

---

## Model Context Protocol (MCP) Server

Aetia exposes its formally validated causal engine over standard **JSON-RPC 2.0 stdio MCP** (`backend/mcp_server.py`), allowing external AI coding or research agents (Claude Desktop, Cursor, Gemini CLI) to delegate causal graph verification to deterministic Python math:

```json
{
  "mcpServers": {
    "aetia": {
      "command": "python",
      "args": ["-m", "backend.mcp_server"]
    }
  }
}
```

Exposed MCP tools:
- `identify_effect` — complete adjustment criterion, minimal sets, optimal $O(X,Y)$, complete Shpitser–Pearl `ID`, Selection Bias ($S=1$) S-admissibility, front-door sets, conditional instrument candidates, and Z-bias warnings.
- `check_d_separation` — exact Pearlian $d$-separation check on DAGs with latent/bidirected edges.
- `cpdag_and_implications` — Markov equivalence class (compelled vs. reversible edges) and testable conditional independencies.
- `audit_csv_causal_effect` — end-to-end local CSV causal audit (Optimal $O(X,Y)$ auto-selection, Holm/BH-corrected GCM/partial-corr implications, HC3 OLS, 5-fold DML/AIPW, DR-Learner CATE, E-values, Cinelli–Hazlett sensitivity, 2SLS IV, or Front-Door).
- `simulate_dag_cohort` — simulate synthetic observational cohorts directly from a DAG with known ground-truth interventional `true_ate`.
- `evaluate_dag_against_reference` — Skeleton/Oriented F1, SHD, and Henckel et al. (2024) AID comparison.

### Official Agent Skill (`SKILL.md`)
Aetia ships an open-source `agentskills.io`-compatible skill in [`skills/aetia-causal-core/`](skills/aetia-causal-core/SKILL.md) (for Claude Code, Cursor, VS Code Copilot, Codex, and Antigravity) that teaches coding and research agents when and how to invoke `aetia-mcp` instead of eyeballing causal graphs. Verify your local MCP connection with `python skills/aetia-causal-core/scripts/verify_mcp_setup.py`.

---

## Quickstart

```bash
git clone https://github.com/SlightlyHappy/Aetia.git
cd Aetia
```

| Environment | Command |
| :--- | :--- |
| **Windows** | `start.bat` or `.\start.ps1` |
| **macOS / Linux** | `chmod +x start.sh && ./start.sh` |
| **Docker** | `docker compose up --build -d` |
| **Docker + local Ollama** | `docker compose --profile local-ai up --build -d` |
| **MCP server (stdio)** | `python -m backend.mcp_server` |

The launcher creates an isolated Python environment, initializes a WAL-mode SQLite database in `./data` pre-loaded with three multi-disciplinary worked studies (*Epidemiology*, *Labor Economics*, and *People Analytics*), and opens `http://127.0.0.1:8000`.

### AI providers & search integrations
Open **AI and search settings** (top right) or copy `.env.example` to `.env`. Supported LLM providers: **OpenRouter**, **Ollama** (auto-detected on `localhost:11434`), **Google Gemini**, **OpenAI**, **Anthropic**, and any OpenAI-compatible server (**LM Studio**, **vLLM**). With no model key configured, a deterministic rule-based assistant still operates using the engine's diagnostics.

---

## Privacy, local-only mode & shared deployments

- **Enforced Local-Only Mode (`OFFLINE_MODE=true`):** Every outbound HTTP request from the backend is refused in one choke point ([`backend/net.py`](backend/net.py)) before leaving the process—except `localhost` (Ollama/LM Studio). Uploaded CSVs and PDFs remain in `./data/uploads`.
- **Hardened Shared Deployments ([`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)):** Set `AETIA_PASSWORD`, `AETIA_SECRET`, and `AETIA_HOSTED=1` (legacy `DAGBRAIN_*` variables also supported) to enable signed `HttpOnly` cookie sign-in, per-IP and global lockout rate limiting, strict security headers, 64 MB upload caps, read-only hosted settings lockdown, and an unprivileged read-only Docker container (`deploy/docker-compose.hosted.yml`).

---

## Compared with DAGLive

| Capability | **DAGLive** (ISPOR Europe 2026, MSR298) | **Aetia** |
| :--- | :--- | :--- |
| **Accuracy of AI-drafted DAGs** | Not yet evaluated | Evaluated in-app & in a 12-case benchmark via F1, SHD, **Adjustment Identification Distance (AID)**, and target-analysis validity |
| **Graphical identification** | Colour-coded pathway types | Complete generalised adjustment, **Optimal $O(X,Y)$**, **Complete Shpitser–Pearl `ID`** (Front-Door, Napkin, Hedge proofs), **Selection ($S=1$)** S-admissibility, **Single-Door**, conditional **IV**, **CPDAG**, CSV/TSV table import & node groups |
| **Validation of math** | Not reported | 100% agreement across 15,980 tests; $2 \times 10^{-15}$ linear-SCM exactness; 95.7% finite-sample coverage; verified Front-Door, 2SLS, Napkin ID & Optimal $O(X,Y)$ ([docs/VALIDATION.md](docs/VALIDATION.md)) |
| **Data & estimation** | Not offered | 1-click **Synthetic Cohort Simulator**, GCM & partial-corr tests, HC3 OLS, **Cross-Fitted DML / AIPW** + **Propensity Overlap SVG**, **DR-Learner CATE Subgroups**, **2SLS IV + Anderson–Rubin CI**, **Front-Door estimator**, **E-values**, & **Cinelli–Hazlett 2D Contour Plots** |
| **Agent & API automation** | Web UI only | **MCP Server** (`aetia-mcp`), **OpenAPI 3.1** (`/api/openapi.json`), prompt-injection isolation, provenance audit log |
| **Deployment & privacy** | Cloud-hosted | Open-source & 1-click self-hosted now, with enforced `OFFLINE_MODE` and hardened Docker compose |

---

## Documentation

- [**ARCHITECTURE.md**](ARCHITECTURE.md) — system layers, data model, algorithms, and academic references.
- [**docs/VALIDATION.md**](docs/VALIDATION.md) — full reproducible mathematical and Monte Carlo validation report.
- [**docs/BENCHMARK.md**](docs/BENCHMARK.md) — 12-case multi-disciplinary AI DAG extraction benchmark.
- [**docs/DEPLOYMENT.md**](docs/DEPLOYMENT.md) — hardened shared/lab deployment guide.
- [**CONTRIBUTING.md**](CONTRIBUTING.md) — contribution workflow, PR checklist, and [CLA.md](CLA.md).

---

## License and attribution

**Aetia** is created and maintained by [**SlightlyHappy**](https://github.com/SlightlyHappy). Copyright © 2026 SlightlyHappy.

The code is free software under the [**GNU Affero General Public License v3.0 or later**](LICENSE), with the additional Section 7 attribution and trademark terms in [**NOTICE**](NOTICE) and [**TRADEMARKS.md**](TRADEMARKS.md):

- **Attribution stays:** Copies and modified versions must preserve copyright headers and the attribution *"Aetia, created by SlightlyHappy"* with a link to this repository.
- **Source stays open:** Network/hosted deployments of modified versions must make their complete source code available under AGPL-3.0-or-later.
- **Name & mark:** *"Aetia"* and its logo identify the official project; distributed/hosted forks must use a distinct name and logo.
- **Commercial licensing & domain packs:** For organizations requiring a non-AGPL commercial license, private VPC deployment, or turnkey vertical workflow kits (*Clinical RWE / Target Trial Emulation*, *People Analytics / Pay Equity*, *Applied Econometrics*), contact SlightlyHappy via GitHub.
