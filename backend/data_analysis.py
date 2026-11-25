# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 SlightlyHappy. Aetia: https://github.com/SlightlyHappy/Aetia
# Created and maintained by SlightlyHappy. See NOTICE for the attribution terms.
"""
Data-driven checks of a causal graph and effect estimation.

1. Testable implications. Every conditional independence the DAG implies is
   tested against the data with:
   - partial correlation and Fisher's z (exact under joint normality), and
   - the Generalised Covariance Measure (Shah & Peters 2020): residuals from
     cross-fitted gradient-boosted regressions, so non-linear dependence on
     the conditioning set is handled.
   P-values are corrected with Holm (family-wise) and Benjamini-Hochberg (FDR).
   A non-rejection is consistency with the data, never proof of the graph.

2. Effect estimation, only with an adjustment set the engine has certified:
   - regression adjustment (OLS with HC3 robust errors, or logistic g-computation),
   - double/debiased machine learning (Chernozhukov et al. 2018): the
     partially linear model for a continuous exposure, and the augmented
     inverse-probability-weighted (AIPW) estimator for a binary exposure,
     both with 5-fold cross-fitting.

3. Sensitivity to unmeasured confounding:
   - E-values (VanderWeele & Ding 2017), and
   - Cinelli & Hazlett (2020, JRSS-B) partial-R2 sensitivity analysis:
     Robustness Values (RV_q, RV_{q,alpha}) and observed-covariate benchmarking.

4. Beyond covariate adjustment:
   - Two-Stage Least Squares (2SLS) instrumental variable estimation with
     First-Stage partial F-statistic (Stock & Yogo weak-IV check) and
     Anderson–Rubin (1949) weak-instrument-robust confidence intervals.
   - Pearl's Front-Door estimator for unmeasured X <-> Y confounding mediated
     through an unconfounded mediator set M.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
SEED = 20240613


# ---------------------------------------------------------------------------
# Loading and profiling
# ---------------------------------------------------------------------------


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=None, engine="python")


def column_kind(s: pd.Series) -> str:
    vals = s.dropna().unique()
    if len(vals) <= 2:
        return "binary"
    if pd.api.types.is_numeric_dtype(s):
        return "continuous"
    return "categorical"


def profile(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return [
        {
            "name": c,
            "kind": column_kind(df[c]),
            "missing": int(df[c].isna().sum()),
            "n_unique": int(df[c].nunique(dropna=True)),
        }
        for c in df.columns
    ]


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def auto_map(nodes: Sequence[Any], columns: Sequence[str]) -> Dict[str, str]:
    """Match graph variables to columns by id or label, ignoring case and punctuation."""
    by_norm = {_norm(c): c for c in columns}
    mapping: Dict[str, str] = {}
    for n in nodes:
        for key in (n.id, n.label):
            col = by_norm.get(_norm(key))
            if col:
                mapping[n.id] = col
                break
    return mapping


def _numeric(df: pd.DataFrame, col: str) -> np.ndarray:
    s = df[col]
    if column_kind(s) == "binary" and not pd.api.types.is_numeric_dtype(s):
        levels = sorted(s.dropna().unique().tolist(), key=str)
        return (s == levels[-1]).astype(float).to_numpy()
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def _design(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Design matrix for conditioning variables; categoricals are one-hot encoded."""
    if not cols:
        return np.zeros((len(df), 0))
    parts = []
    for c in cols:
        if column_kind(df[c]) == "categorical":
            parts.append(pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True).to_numpy(dtype=float))
        else:
            parts.append(_numeric(df, c).reshape(-1, 1))
    return np.hstack(parts)


# ---------------------------------------------------------------------------
# Conditional independence tests
# ---------------------------------------------------------------------------


def partial_correlation_test(a: np.ndarray, b: np.ndarray, Z: np.ndarray) -> Dict[str, float]:
    n = len(a)
    D = np.column_stack([np.ones(n), Z]) if Z.size else np.ones((n, 1))
    ra = a - D @ np.linalg.lstsq(D, a, rcond=None)[0]
    rb = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]
    r = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 0.0
    r = max(min(r, 0.999999), -0.999999)
    dof = n - D.shape[1] - 2
    z = math.atanh(r) * math.sqrt(max(dof, 1))
    p = float(2 * stats.norm.sf(abs(z)))
    return {"statistic": z, "p_value": p, "partial_r": r}


def _crossfit_residuals(y: np.ndarray, Z: np.ndarray, folds: int = 5, seed: int = SEED) -> np.ndarray:
    if Z.size == 0:
        return y - y.mean()
    res = np.zeros_like(y, dtype=float)
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(Z):
        model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed)
        model.fit(Z[train], y[train])
        res[test] = y[test] - model.predict(Z[test])
    return res


def gcm_test(a: np.ndarray, b: np.ndarray, Z: np.ndarray) -> Dict[str, float]:
    """Generalised Covariance Measure (Shah & Peters 2020) with cross-fitted boosting."""
    ra = _crossfit_residuals(a, Z)
    rb = _crossfit_residuals(b, Z)
    R = ra * rb
    sd = R.std(ddof=1)
    T = float(math.sqrt(len(R)) * R.mean() / sd) if sd > 0 else 0.0
    p = float(2 * stats.norm.sf(abs(T)))
    r = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 0.0
    return {"statistic": T, "p_value": p, "partial_r": r}


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i], reverse=True)
    adj = [0.0] * m
    running = 1.0
    for rank, i in enumerate(order):
        k = m - rank
        running = min(running, pvals[i] * m / k)
        adj[i] = min(1.0, running)
    return adj


def check_implications(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    implications: List[Dict[str, Any]],
    method: str = "auto",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Test each implied independence a ⊥ b | S whose variables are all mapped."""
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for imp in implications:
        a, b = imp["a"]["id"], imp["b"]["id"]
        given = [g["id"] for g in imp["given"]]
        needed = [a, b, *given]
        missing = [v for v in needed if v not in mapping]
        label = f"{imp['a']['label']} ⊥ {imp['b']['label']}" + (
            f" | {', '.join(g['label'] for g in imp['given'])}" if given else ""
        )
        if missing:
            skipped.append({"implication": label, "reason": "unmapped: " + ", ".join(missing)})
            continue
        cols = [mapping[v] for v in needed]
        sub = df[cols].dropna()
        n = len(sub)
        if n < 30:
            skipped.append({"implication": label, "reason": f"only {n} complete rows"})
            continue
        av, bv = _numeric(sub, mapping[a]), _numeric(sub, mapping[b])
        Z = _design(sub, [mapping[g] for g in given])
        use = method if method != "auto" else ("gcm" if n >= 500 and Z.shape[1] > 0 else "partial_correlation")
        res = gcm_test(av, bv, Z) if use == "gcm" else partial_correlation_test(av, bv, Z)
        rows.append({"implication": label, "a": a, "b": b, "given": given, "n": n, "method": use, **res})

    if rows:
        p = [r["p_value"] for r in rows]
        for r, ph, pb in zip(rows, holm(p), benjamini_hochberg(p)):
            r["p_holm"] = ph
            r["p_bh"] = pb
            r["rejected"] = ph < alpha
    n_rej = sum(1 for r in rows if r["rejected"])
    return {
        "alpha": alpha,
        "tested": len(rows),
        "rejected": n_rej,
        "results": sorted(rows, key=lambda r: r["p_value"]),
        "skipped": skipped,
        "verdict": (
            "no tested implication is contradicted by the data"
            if rows and n_rej == 0
            else (f"{n_rej} implication(s) contradicted by the data: the graph is missing an edge or the tests' assumptions fail" if rows else "nothing could be tested")
        ),
        "interpretation": "A rejected implication shows the data disagree with the graph. A non-rejection does not prove the graph: tests can lack power and different graphs can imply the same independencies.",
    }


# ---------------------------------------------------------------------------
# Effect estimation
# ---------------------------------------------------------------------------


def _ols_hc3(y: np.ndarray, X: np.ndarray) -> Dict[str, float]:
    n = len(y)
    D = np.column_stack([np.ones(n), X])
    XtX_inv = np.linalg.pinv(D.T @ D)
    beta = XtX_inv @ D.T @ y
    resid = y - D @ beta
    h = np.einsum("ij,jk,ik->i", D, XtX_inv, D)
    w = (resid / np.clip(1 - h, 1e-8, None)) ** 2
    cov = XtX_inv @ (D.T * w) @ D @ XtX_inv
    se = float(math.sqrt(max(cov[1, 1], 0)))
    est = float(beta[1])
    return {"estimate": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se}


def _dml_plm(y: np.ndarray, x: np.ndarray, Z: np.ndarray, folds: int = 5) -> Dict[str, float]:
    """Partially linear model θ in y = θ x + g(Z) + e, cross-fitted (Robinson / DML)."""
    ry = _crossfit_residuals(y, Z, folds)
    rx = _crossfit_residuals(x, Z, folds)
    theta = float((rx @ ry) / (rx @ rx))
    psi = (ry - theta * rx) * rx
    J = float(np.mean(rx * rx))
    se = float(math.sqrt(np.mean(psi ** 2) / (J ** 2) / len(y)))
    return {"estimate": theta, "se": se, "ci_low": theta - 1.96 * se, "ci_high": theta + 1.96 * se}


def _aipw(y: np.ndarray, t: np.ndarray, Z: np.ndarray, binary_y: bool, folds: int = 5, trim: float = 0.01) -> Dict[str, Any]:
    """AIPW estimate of E[Y(1)] - E[Y(0)] with cross-fitted nuisances."""
    n = len(y)
    Zm = Z if Z.size else np.zeros((n, 1))
    e_hat = np.zeros(n)
    m1 = np.zeros(n)
    m0 = np.zeros(n)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    for train, test in splitter.split(Zm, t):
        ps = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=SEED)
        ps.fit(Zm[train], t[train])
        e_hat[test] = ps.predict_proba(Zm[test])[:, 1]
        for arm, out in ((1, m1), (0, m0)):
            idx = train[t[train] == arm]
            if binary_y:
                if len(np.unique(y[idx])) < 2:
                    out[test] = y[idx].mean()
                    continue
                mdl = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=SEED)
                mdl.fit(Zm[idx], y[idx])
                out[test] = mdl.predict_proba(Zm[test])[:, 1]
            else:
                mdl = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=SEED)
                mdl.fit(Zm[idx], y[idx])
                out[test] = mdl.predict(Zm[test])
    raw_range = (float(e_hat.min()), float(e_hat.max()))
    trimmed = int(np.sum((e_hat < trim) | (e_hat > 1 - trim)))
    # 16-bin propensity overlap density histogram for treated vs control
    edges = np.linspace(0.0, 1.0, 17)
    h_t, _ = np.histogram(e_hat[t == 1], bins=edges, density=False)
    h_c, _ = np.histogram(e_hat[t == 0], bins=edges, density=False)
    n_t = max(int((t == 1).sum()), 1)
    n_c = max(int((t == 0).sum()), 1)
    hist_data = {
        "bins": [round(float(b), 3) for b in edges],
        "treated": [round(float(v) / n_t, 4) for v in h_t],
        "control": [round(float(v) / n_c, 4) for v in h_c],
        "n_treated": int((t == 1).sum()),
        "n_control": int((t == 0).sum()),
    }
    e = np.clip(e_hat, trim, 1 - trim)
    phi1 = m1 + t * (y - m1) / e
    phi0 = m0 + (1 - t) * (y - m0) / (1 - e)
    mu1, mu0 = float(phi1.mean()), float(phi0.mean())
    psi = phi1 - phi0
    ate = float(psi.mean())
    se = float(psi.std(ddof=1) / math.sqrt(n))
    out: Dict[str, Any] = {
        "estimate": ate, "se": se, "ci_low": ate - 1.96 * se, "ci_high": ate + 1.96 * se,
        "mean_treated_potential": mu1, "mean_control_potential": mu0,
        "overlap": {
            "propensity_min": raw_range[0],
            "propensity_max": raw_range[1],
            "clipped_units": trimmed,
            "clip_at": trim,
            "hist": hist_data,
        },
        "_psi": psi,
    }
    if binary_y and mu0 > 0 and mu1 > 0:
        # Delta-method CI for log risk ratio from the influence functions.
        ifl = (phi1 - mu1) / mu1 - (phi0 - mu0) / mu0
        se_log = float(ifl.std(ddof=1) / math.sqrt(n))
        rr = mu1 / mu0
        out["risk_ratio"] = {"estimate": rr, "ci_low": rr * math.exp(-1.96 * se_log), "ci_high": rr * math.exp(1.96 * se_log)}
    return out


def e_value(rr: float, ci_low: Optional[float] = None, ci_high: Optional[float] = None) -> Dict[str, Optional[float]]:
    """E-value for a risk ratio and its confidence limit closest to the null (VanderWeele & Ding 2017)."""

    def ev(r: float) -> float:
        r = 1 / r if r < 1 else r
        return r + math.sqrt(r * (r - 1))

    point = ev(rr) if rr > 0 else None
    limit = None
    if ci_low is not None and ci_high is not None:
        if ci_low <= 1 <= ci_high:
            limit = 1.0
        else:
            limit = ev(ci_low if rr >= 1 else ci_high)
    return {"point": point, "ci_limit": limit}


def smd_to_rr(d: float) -> float:
    """Approximate risk ratio for a standardised mean difference (VanderWeele 2017: RR ≈ exp(0.91 d))."""
    return math.exp(0.91 * d)


def estimate_effect(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    x: str,
    y: str,
    adjustment: List[str],
    bootstrap: int = 200,
) -> Dict[str, Any]:
    cols = [mapping[v] for v in [x, y, *adjustment]]
    sub = df[cols].dropna()
    n = len(sub)
    if n < 50:
        raise ValueError(f"Only {n} complete rows; at least 50 are needed.")
    xv = _numeric(sub, mapping[x])
    yv = _numeric(sub, mapping[y])
    Z = _design(sub, [mapping[a] for a in adjustment])
    x_kind = column_kind(sub[mapping[x]])
    y_kind = column_kind(sub[mapping[y]])
    binary_x = x_kind == "binary"
    binary_y = y_kind == "binary"
    if binary_x:
        xv = (xv == np.nanmax(xv)).astype(float)
    if binary_y:
        yv = (yv == np.nanmax(yv)).astype(float)

    result: Dict[str, Any] = {
        "n": n,
        "exposure_type": x_kind,
        "outcome_type": y_kind,
        "adjusted_for": adjustment,
        "estimators": {},
    }

    # 1. Regression adjustment.
    reg = _ols_hc3(yv, np.column_stack([xv, Z]) if Z.size else xv.reshape(-1, 1))
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(bootstrap):
        idx = rng.integers(0, n, n)
        Xb = np.column_stack([xv[idx], Z[idx]]) if Z.size else xv[idx].reshape(-1, 1)
        Db = np.column_stack([np.ones(n), Xb])
        boots.append(np.linalg.lstsq(Db, yv[idx], rcond=None)[0][1])
    if boots:
        reg["bootstrap_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    reg["label"] = "Linear regression adjustment (HC3 robust SE, percentile bootstrap)"
    reg["meaning"] = (
        "Difference in mean outcome between exposed and unexposed, holding the adjustment set fixed (assumes a linear outcome model)."
        if binary_x
        else "Change in mean outcome per one-unit increase in the exposure (assumes linearity)."
    )
    result["estimators"]["regression"] = reg

    # 2. Double machine learning.
    psi_vec = None
    if binary_x:
        aipw = _aipw(yv, xv.astype(int), Z, binary_y)
        psi_vec = aipw.pop("_psi", None)
        aipw["label"] = "AIPW with cross-fitted gradient boosting (double machine learning)"
        aipw["meaning"] = "Average treatment effect: mean outcome if everyone were exposed minus if no one were."
        result["estimators"]["dml"] = aipw
    else:
        plm = _dml_plm(yv, xv, Z if Z.size else np.zeros((n, 0)))
        plm["label"] = "Partially linear model, cross-fitted gradient boosting (double machine learning)"
        plm["meaning"] = "Average change in outcome per unit of exposure, with confounders entering flexibly."
        result["estimators"]["dml"] = plm

    # 3. Sensitivity analysis.
    dml = result["estimators"]["dml"]
    if binary_y and "risk_ratio" in dml:
        rr = dml["risk_ratio"]
        result["e_value"] = {**e_value(rr["estimate"], rr["ci_low"], rr["ci_high"]), "scale": "risk ratio"}
    else:
        sd_y = float(np.std(yv, ddof=1)) or 1.0
        scale_x = 1.0 if binary_x else float(np.std(xv, ddof=1)) or 1.0
        d = dml["estimate"] * scale_x / sd_y
        lo = dml["ci_low"] * scale_x / sd_y
        hi = dml["ci_high"] * scale_x / sd_y
        result["e_value"] = {
            **e_value(smd_to_rr(d), smd_to_rr(lo), smd_to_rr(hi)),
            "scale": "approximate risk ratio from the standardised effect" + ("" if binary_x else " per SD of exposure"),
        }
    result["e_value"]["meaning"] = (
        "The minimum strength of association, on the risk-ratio scale, that an unmeasured confounder would need "
        "with both exposure and outcome to fully explain away the estimate (point) or its confidence limit."
    )
    result["assumptions"] = [
        "The adjustment set is valid for this DAG, and the DAG is correct.",
        "No unmeasured confounding beyond what the DAG encodes (probe this with the E-value and Cinelli–Hazlett RV).",
        "Positivity: check the propensity range for binary exposures.",
        "Variables are measured without important error and units do not interfere.",
    ]
    # 4. Cinelli & Hazlett (2020) omitted-variable sensitivity & covariate benchmarking.
    result["sensitivity_ovb"] = cinelli_hazlett_sensitivity(
        yv, xv, Z, adjustment_labels=list(adjustment)
    )
    # 5. Heterogeneous Treatment Effects (CATE) across observed pre-treatment covariates.
    result["cate_subgroups"] = estimate_cate_subgroups(
        sub, mapping, x, y, adjustment, psi_vec=psi_vec, binary_x=binary_x
    )
    return result


# ---------------------------------------------------------------------------
# Cinelli & Hazlett (2020, JRSS-B) omitted-variable sensitivity analysis
# ---------------------------------------------------------------------------


def _rv_from_f(fq: float) -> float:
    if fq <= 0:
        return 0.0
    return float(0.5 * (math.sqrt(fq ** 4 + 4.0 * fq ** 2) - fq ** 2))


def cinelli_hazlett_sensitivity(
    y: np.ndarray,
    x: np.ndarray,
    Z: np.ndarray,
    adjustment_labels: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Cinelli & Hazlett (2020, JRSS-B) sensitivity statistics for linear OLS.

    Computes partial R^2_{Y~D|X}, Robustness Value RV_{q=1} (to reduce the
    estimate to zero), RV_{q=1,alpha} (to bring the estimate to statistical
    insignificance at level alpha), and formal benchmarking against each
    observed covariate in Z (1x and 2x as strong as covariate j).
    """
    n = len(y)
    D = np.column_stack([np.ones(n), x, Z]) if Z.size else np.column_stack([np.ones(n), x])
    p = D.shape[1]
    dof = max(n - p, 1)
    XtX_inv = np.linalg.pinv(D.T @ D)
    beta = XtX_inv @ D.T @ y
    resid = y - D @ beta
    s2 = float((resid @ resid) / dof)
    se_ols = float(math.sqrt(max(s2 * XtX_inv[1, 1], 1e-18)))
    est = float(beta[1])
    t_val = abs(est / se_ols) if se_ols > 0 else 0.0

    r2_yd_x = float((t_val ** 2) / (t_val ** 2 + dof)) if (t_val ** 2 + dof) > 0 else 0.0
    f_val = math.sqrt(r2_yd_x / max(1.0 - r2_yd_x, 1e-12))
    rv_q1 = _rv_from_f(f_val)

    # RV_{q=1, alpha}: threshold t* for significance at level alpha
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(dof - 1, 1)))
    f_crit = t_crit / math.sqrt(max(dof - 1, 1))
    fq_alpha = max(0.0, f_val - f_crit)
    rv_q1_alpha = _rv_from_f(fq_alpha)

    # Benchmark against each observed numeric covariate column (when 1-to-1 with labels)
    benchmarks: List[Dict[str, Any]] = []
    if Z.size and adjustment_labels and Z.shape[1] == len(adjustment_labels):
        for j, name in enumerate(adjustment_labels):
            col_idx = 2 + j
            se_j = float(math.sqrt(max(s2 * XtX_inv[col_idx, col_idx], 1e-18)))
            t_yj = abs(float(beta[col_idx]) / se_j) if se_j > 0 else 0.0
            r2_y_j = float((t_yj ** 2) / (t_yj ** 2 + dof)) if (t_yj ** 2 + dof) > 0 else 0.0

            # Partial R^2 of exposure X with covariate j given other covariates
            Dx = np.column_stack([np.ones(n), Z])
            dof_x = max(n - Dx.shape[1], 1)
            Dx_inv = np.linalg.pinv(Dx.T @ Dx)
            bx = Dx_inv @ Dx.T @ x
            rx = x - Dx @ bx
            sx2 = float((rx @ rx) / dof_x)
            se_xj = float(math.sqrt(max(sx2 * Dx_inv[1 + j, 1 + j], 1e-18)))
            t_xj = abs(float(bx[1 + j]) / se_xj) if se_xj > 0 else 0.0
            r2_x_j = float((t_xj ** 2) / (t_xj ** 2 + dof_x)) if (t_xj ** 2 + dof_x) > 0 else 0.0

            # Adjusted estimate for a confounder U with (k*r2_x_j, k*r2_y_j)
            def _bias(r2_dz: float, r2_yz: float) -> float:
                r2_dz = min(max(r2_dz, 0.0), 0.999)
                r2_yz = min(max(r2_yz, 0.0), 0.999)
                bf = math.sqrt((r2_yz * r2_dz) / max(1.0 - r2_dz, 1e-9))
                return se_ols * math.sqrt(dof) * bf

            sign = 1.0 if est >= 0 else -1.0
            b1 = _bias(r2_x_j, r2_y_j)
            b2 = _bias(min(2.0 * r2_x_j, 0.95), min(2.0 * r2_y_j, 0.95))
            benchmarks.append({
                "covariate": name,
                "r2_treatment_partial": round(r2_x_j, 4),
                "r2_outcome_partial": round(r2_y_j, 4),
                "adjusted_est_1x": round(est - sign * b1, 4),
                "adjusted_est_2x": round(est - sign * b2, 4),
                "survives_1x": (est - sign * b1) * est > 0,
                "survives_2x": (est - sign * b2) * est > 0,
            })

    # Analytical 2D sensitivity contour curves (r2_dz -> r2_yz) for zero effect & significance
    def _contour_points(f_target: float) -> List[List[float]]:
        if f_target <= 0:
            return []
        pts: List[List[float]] = []
        for k in range(1, 50):
            r2_dz = k * 0.015
            if r2_dz >= 0.76:
                break
            # bf = sqrt(r2_yz * r2_dz / (1 - r2_dz)) = f_target => r2_yz = f_target^2 * (1 - r2_dz) / r2_dz
            r2_yz = (f_target ** 2) * (1.0 - r2_dz) / r2_dz
            if 0.0 <= r2_yz <= 0.75:
                pts.append([round(r2_dz, 4), round(r2_yz, 4)])
        return pts

    return {
        "partial_r2_yd_x": round(r2_yd_x, 5),
        "rv_q1": round(rv_q1, 4),
        "rv_q1_alpha": round(rv_q1_alpha, 4),
        "t_value": round(t_val, 3),
        "dof": dof,
        "alpha": alpha,
        "benchmarks": benchmarks,
        "null_contour": _contour_points(f_val),
        "sig_contour": _contour_points(fq_alpha),
        "meaning": (
            f"An unobserved confounder would need to explain at least {rv_q1 * 100:.1f}% of the residual variance "
            f"of both exposure and outcome (RV_q=1) to reduce the point estimate to zero, or {rv_q1_alpha * 100:.1f}% "
            f"(RV_q=1,alpha={alpha}) to render it statistically insignificant (Cinelli & Hazlett 2020)."
        ),
    }


# ---------------------------------------------------------------------------
# Instrumental Variable (2SLS) with First-Stage F & Anderson-Rubin CI
# ---------------------------------------------------------------------------


def estimate_iv_2sls(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    x: str,
    y: str,
    z_id: str,
    w_ids: Sequence[str] = (),
) -> Dict[str, Any]:
    """Two-Stage Least Squares (2SLS) for a single instrument Z (conditional on W),
    with heteroskedasticity-robust SE, Stock-Yogo First-Stage partial F check,
    and Anderson-Rubin (1949) weak-instrument-robust 95% confidence interval."""
    needed = [x, y, z_id, *w_ids]
    cols = [mapping[v] for v in needed]
    sub = df[cols].dropna()
    n = len(sub)
    if n < 50:
        raise ValueError(f"Only {n} complete rows; at least 50 are needed for 2SLS.")

    xv = _numeric(sub, mapping[x])
    yv = _numeric(sub, mapping[y])
    zv = _numeric(sub, mapping[z_id])
    W = _design(sub, [mapping[w] for w in w_ids])

    # Partial out intercept + W from X, Y, Z (Frisch-Waugh-Lovell)
    C = np.column_stack([np.ones(n), W]) if W.size else np.ones((n, 1))
    def _resid(v: np.ndarray) -> np.ndarray:
        return v - C @ np.linalg.lstsq(C, v, rcond=None)[0]

    xr, yr, zr = _resid(xv), _resid(yv), _resid(zv)
    dof1 = max(n - C.shape[1] - 1, 1)

    # First stage: xr ~ zr
    zz = float(zr @ zr)
    if zz <= 1e-12:
        raise ValueError("Instrument has zero residual variation after conditioning on W.")
    gamma = float((zr @ xr) / zz)
    x_hat = gamma * zr
    e1 = xr - x_hat
    s1_sq = float((e1 @ e1) / dof1)
    se_gamma = math.sqrt(max(s1_sq / zz, 1e-18))
    first_stage_f = float((gamma / se_gamma) ** 2)
    first_stage_r2 = float(1.0 - (e1 @ e1) / max(float(xr @ xr), 1e-12))

    # Second stage: 2SLS point estimate = (zr' yr) / (zr' xr)
    zx = float(zr @ xr)
    if abs(zx) <= 1e-12:
        raise ValueError("Instrument is orthogonal to exposure; 2SLS is undefined.")
    beta_iv = float((zr @ yr) / zx)

    # Heteroskedasticity-robust (HC1) standard error on structural residuals
    u = yr - beta_iv * xr
    meat = float(np.sum((zr * u) ** 2))
    scale = n / max(n - C.shape[1] - 1, 1)
    se_iv = math.sqrt(max(scale * meat / (zx ** 2), 1e-18))

    # Anderson-Rubin (1949) weak-IV-robust 95% confidence set (exact quadratic inversion)
    # AR(b0) = dof1 * ((zr'(yr - b0*xr))^2) / (zz * ||yr - b0*xr||^2 - (zr'(yr - b0*xr))^2) <= F_{1, dof1, 0.95}
    f_crit = float(stats.f.ppf(0.95, 1, dof1))
    # Rewrite as a*b0^2 + b*b0 + c <= 0
    zy = float(zr @ yr)
    yy = float(yr @ yr)
    xy = float(xr @ yr)
    xx = float(xr @ xr)
    k = f_crit / (dof1 + f_crit)
    # (zy - b0*zx)^2 <= k * zz * (yy - 2*b0*xy + b0^2*xx)
    a_q = zx ** 2 - k * zz * xx
    b_q = -2.0 * zx * zy + 2.0 * k * zz * xy
    c_q = zy ** 2 - k * zz * yy
    disc = b_q ** 2 - 4.0 * a_q * c_q
    ar_ci: Dict[str, Any]
    if a_q > 0 and disc >= 0:
        r1 = (-b_q - math.sqrt(disc)) / (2.0 * a_q)
        r2 = (-b_q + math.sqrt(disc)) / (2.0 * a_q)
        ar_ci = {"bounded": True, "low": float(min(r1, r2)), "high": float(max(r1, r2))}
    else:
        ar_ci = {
            "bounded": False,
            "low": None,
            "high": None,
            "note": "Unbounded Anderson-Rubin confidence set: instrument is too weak to bound the effect reliably.",
        }

    weak = first_stage_f < 10.0
    return {
        "method": "iv_2sls",
        "label": "Two-Stage Least Squares (2SLS) with HC1 SE & Anderson–Rubin CI",
        "n": n,
        "instrument": z_id,
        "conditional_on": list(w_ids),
        "estimate": beta_iv,
        "se": se_iv,
        "ci_low": beta_iv - 1.96 * se_iv,
        "ci_high": beta_iv + 1.96 * se_iv,
        "first_stage_f": round(first_stage_f, 2),
        "first_stage_partial_r2": round(first_stage_r2, 4),
        "weak_instrument": weak,
        "weak_instrument_warning": (
            f"First-stage F = {first_stage_f:.2f} (< 10): weak instrument! 2SLS may be biased toward OLS; rely on the Anderson–Rubin confidence set."
            if weak
            else f"First-stage F = {first_stage_f:.2f} (>= 10): instrument relevance passes the Stock–Yogo rule of thumb."
        ),
        "anderson_rubin_ci": ar_ci,
        "assumptions": [
            "Relevance: Z strongly affects X (tested via First-Stage F).",
            "Exclusion restriction: Z affects Y only through X (cannot be verified from data alone).",
            "Independence / Exchangeability: Z shares no unmeasured common cause with Y given W.",
            "Monotonicity (for LATE interpretation with heterogeneous effects).",
        ],
    }


# ---------------------------------------------------------------------------
# Front-Door Estimator (Pearl 1995 / 2009)
# ---------------------------------------------------------------------------


def estimate_frontdoor(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    x: str,
    y: str,
    m_ids: Sequence[str],
    bootstrap: int = 200,
) -> Dict[str, Any]:
    """Front-door causal effect estimator for unmeasured X <-> Y confounding
    mediated through an unconfounded mediator set M.

    Uses the linear-SEM front-door product-of-paths estimator for continuous
    variables (exact in linear Gaussian / additive SEMs: beta = sum_j a_j * b_j,
    where M_j = a_j X + e_j and Y = b' M + c X + u) and Pearl's discrete
    plug-in front-door formula when both X and M are binary/discrete, with
    percentile bootstrap 95% confidence intervals.
    """
    m_list = list(m_ids)
    if not m_list:
        raise ValueError("Front-door estimation requires at least one mediator M.")
    cols = [mapping[v] for v in [x, y, *m_list]]
    sub = df[cols].dropna()
    n = len(sub)
    if n < 50:
        raise ValueError(f"Only {n} complete rows; at least 50 are needed for front-door estimation.")

    xv = _numeric(sub, mapping[x])
    yv = _numeric(sub, mapping[y])
    M = np.column_stack([_numeric(sub, mapping[m]) for m in m_list])

    x_bin = column_kind(sub[mapping[x]]) == "binary"
    m_single_bin = len(m_list) == 1 and column_kind(sub[mapping[m_list[0]]]) == "binary"

    def _point_est(x_arr: np.ndarray, y_arr: np.ndarray, m_arr: np.ndarray) -> float:
        if x_bin and m_single_bin:
            xb = (x_arr == np.nanmax(x_arr)).astype(int)
            mb = (m_arr[:, 0] == np.nanmax(m_arr[:, 0])).astype(int)
            px1 = float(xb.mean())
            px0 = 1.0 - px1
            # E[Y | do(x)] = sum_m P(M=m | X=x) * sum_{x'} E[Y | X=x', M=m] P(X=x')
            def _ey_do(x_val: int) -> float:
                mask_x = xb == x_val
                if mask_x.sum() == 0:
                    return float("nan")
                pm1_x = float(mb[mask_x].mean())
                pm0_x = 1.0 - pm1_x
                total = 0.0
                for m_val, pm in ((0, pm0_x), (1, pm1_x)):
                    inner = 0.0
                    for xp, pxp in ((0, px0), (1, px1)):
                        cell = (xb == xp) & (mb == m_val)
                        ey_cell = float(y_arr[cell].mean()) if cell.sum() > 0 else float(y_arr[mb == m_val].mean())
                        inner += ey_cell * pxp
                    total += pm * inner
                return total
            return _ey_do(1) - _ey_do(0)

        # General continuous/multi-mediator front-door via path decomposition:
        # Stage 1: M_j ~ 1 + X  -> slope a_j
        # Stage 2: Y ~ 1 + M + X -> slope vector b on M (controlling for X blocks M <- X <-> Y!)
        nn = len(x_arr)
        Dx = np.column_stack([np.ones(nn), x_arr])
        a_vec = np.linalg.lstsq(Dx, m_arr, rcond=None)[0][1, :]  # shape (k,)
        Dmy = np.column_stack([np.ones(nn), m_arr, x_arr])
        b_vec = np.linalg.lstsq(Dmy, y_arr, rcond=None)[0][1 : 1 + m_arr.shape[1]]
        return float(a_vec @ b_vec)

    est = _point_est(xv, yv, M)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(bootstrap):
        idx = rng.integers(0, n, n)
        b_est = _point_est(xv[idx], yv[idx], M[idx])
        if math.isfinite(b_est):
            boots.append(b_est)
    se = float(np.std(boots, ddof=1)) if len(boots) > 1 else 0.0
    ci_low = float(np.percentile(boots, 2.5)) if boots else est - 1.96 * se
    ci_high = float(np.percentile(boots, 97.5)) if boots else est + 1.96 * se

    return {
        "method": "frontdoor",
        "label": (
            "Non-parametric discrete Front-Door estimator (Pearl 1995, bootstrap CI)"
            if (x_bin and m_single_bin)
            else "Front-Door mediator estimator (Pearl 1995, bootstrap CI)"
        ),
        "n": n,
        "mediators": m_list,
        "estimate": est,
        "se": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "assumptions": [
            "M intercepts every directed causal path from X to Y (no direct X -> Y effect).",
            "No unmeasured confounding between X and M.",
            "Every back-door path from M to Y is blocked by X.",
        ],
    }


# ---------------------------------------------------------------------------
# Heterogeneous Treatment Effects (CATE / Subgroup Analysis via DR-Learner)
# ---------------------------------------------------------------------------


def estimate_cate_subgroups(
    sub_df: pd.DataFrame,
    mapping: Dict[str, str],
    x: str,
    y: str,
    adjustment: Sequence[str],
    psi_vec: Optional[np.ndarray] = None,
    binary_x: bool = False,
) -> Dict[str, Any]:
    """Compute subgroup Conditional Average Treatment Effects (CATE) across each
    observed pre-treatment variable in the adjustment set.

    For binary exposures with cross-fitted AIPW doubly-robust pseudo-outcomes psi_i
    (DR-Learner; Kennedy 2023), the subgroup CATE is E[psi_i | G = g] with exact
    influence-function standard errors and a two-sample Wald heterogeneity test.
    For continuous exposures, stratified HC3 regression within each stratum is used.
    """
    if not adjustment or len(sub_df) < 80:
        return {"groups": [], "method": "none", "note": "Add pre-treatment adjustment covariates to probe effect heterogeneity."}

    xv = _numeric(sub_df, mapping[x])
    yv = _numeric(sub_df, mapping[y])
    Z_all = _design(sub_df, [mapping[a] for a in adjustment])
    groups: List[Dict[str, Any]] = []

    for mod_id in adjustment[:5]:
        col = mapping[mod_id]
        s = sub_df[col]
        kind = column_kind(s)
        strata: List[tuple[str, np.ndarray]] = []
        if kind == "binary":
            vals = sorted(s.dropna().unique().tolist(), key=str)
            if len(vals) == 2:
                strata = [(f"{vals[0]}", (s == vals[0]).to_numpy()), (f"{vals[1]}", (s == vals[1]).to_numpy())]
        elif kind == "continuous":
            num = _numeric(sub_df, col)
            med = float(np.nanmedian(num))
            strata = [(f"Low (≤ {med:.2f})", num <= med), (f"High (> {med:.2f})", num > med)]
        else:
            top_vals = s.value_counts().head(3).index.tolist()
            strata = [(str(v), (s == v).to_numpy()) for v in top_vals]

        stratum_rows = []
        for s_label, mask in strata:
            n_g = int(mask.sum())
            if n_g < 25:
                continue
            if binary_x and psi_vec is not None:
                vals_g = psi_vec[mask]
                est_g = float(vals_g.mean())
                se_g = float(vals_g.std(ddof=1) / math.sqrt(n_g))
            else:
                Xg = np.column_stack([xv[mask], Z_all[mask]]) if Z_all.size else xv[mask].reshape(-1, 1)
                ols_g = _ols_hc3(yv[mask], Xg)
                est_g, se_g = ols_g["estimate"], ols_g["se"]
            stratum_rows.append({
                "stratum": s_label,
                "n": n_g,
                "estimate": est_g,
                "se": se_g,
                "ci_low": est_g - 1.96 * se_g,
                "ci_high": est_g + 1.96 * se_g,
            })

        if len(stratum_rows) >= 2:
            # Wald test of heterogeneity between highest and lowest stratum
            a, b = stratum_rows[0], stratum_rows[-1]
            se_diff = math.sqrt(a["se"] ** 2 + b["se"] ** 2)
            z_het = abs(b["estimate"] - a["estimate"]) / se_diff if se_diff > 1e-12 else 0.0
            p_het = float(2 * stats.norm.sf(z_het))
            groups.append({
                "modifier_id": mod_id,
                "modifier_column": col,
                "strata": stratum_rows,
                "diff": round(b["estimate"] - a["estimate"], 4),
                "p_heterogeneity": p_het,
                "heterogeneous": p_het < 0.05,
            })

    return {
        "method": "dr_learner_aipw" if (binary_x and psi_vec is not None) else "stratified_hc3",
        "label": (
            "Cross-fitted DR-Learner subgroup CATE (Kennedy 2023)"
            if (binary_x and psi_vec is not None)
            else "Stratified HC3 subgroup CATE"
        ),
        "groups": groups,
    }


# ---------------------------------------------------------------------------
# Synthetic Cohort Simulator from Active DAG (Known Ground-Truth SCM)
# ---------------------------------------------------------------------------


def simulate_dag_dataset(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    n: int = 2500,
    seed: int = 2026,
    unmeasured_strength: float = 0.7,
) -> Dict[str, Any]:
    """Simulate a realistic synthetic cohort directly from the active DAG's
    structural equations, keeping latent variables hidden and returning the
    exact ground-truth causal effect for verification and interactive demos."""
    import networkx as nx
    from . import causal_core as cc

    n = max(200, min(int(n), 20000))
    rng = np.random.default_rng(seed)

    node_map = {nd.id: nd for nd in nodes}
    directed, bidirected = [], []
    edge_meta: Dict[tuple[str, str], Any] = {}
    for e in edges:
        if not getattr(e, "approved_by_researcher", True):
            continue
        if e.source not in node_map or e.target not in node_map:
            continue
        if getattr(e, "edge_type", "directed") == "bidirected":
            bidirected.append((e.source, e.target))
        else:
            directed.append((e.source, e.target))
            edge_meta[(e.source, e.target)] = e

    latent = {nd.id for nd in nodes if not nd.observed or nd.role == "latent"}
    cg = cc.build_graph([nd.id for nd in nodes], directed, bidirected, latent)
    if not cg.is_dag():
        raise ValueError("Cannot simulate data from a graph containing a cycle.")

    order = list(nx.topological_sort(cg.G))
    x_id = next((nd.id for nd in nodes if nd.role == "exposure"), None)
    y_id = next((nd.id for nd in nodes if nd.role == "outcome"), None)

    def _is_binary_node(nid: str) -> bool:
        nd = node_map.get(nid)
        if not nd:
            return False
        if nd.measurement_scale == "binary":
            return True
        if nd.role in ("collider", "selection"):
            return True
        lbl = nd.label.lower()
        return any(w in lbl for w in ("attrition", "mortality", "visit", "survey", "coaching", "policy", "initiation", "smoking"))

    binary_flags = {nid: _is_binary_node(nid) for nid in order}
    coefs: Dict[tuple[str, str], float] = {}
    for u, v in cg.G.edges():
        if u in cg.latent:
            coefs[(u, v)] = float(unmeasured_strength)
        else:
            em = edge_meta.get((u, v))
            d_sign = getattr(em, "effect_direction", "unknown") if em else "unknown"
            if d_sign == "negative":
                coefs[(u, v)] = -0.60
            elif d_sign == "positive":
                coefs[(u, v)] = 0.65
            else:
                coefs[(u, v)] = 0.50

    # Pick one pre-treatment confounder/modifier for realistic effect heterogeneity on Y
    mod_id = next(
        (nd.id for nd in nodes if nd.role in ("confounder", "effect_modifier") and nd.observed and nd.id not in (x_id, y_id)),
        None,
    )

    def _forward(intervene_x: Optional[float] = None, noise_map: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
        vals: Dict[str, np.ndarray] = {}
        for nid in order:
            eps = noise_map[nid] if noise_map is not None else rng.normal(0.0, 1.0, size=n)
            if intervene_x is not None and nid == x_id:
                vals[nid] = np.full(n, float(intervene_x), dtype=float)
                continue
            parents = list(cg.G.predecessors(nid))
            eta = np.zeros(n, dtype=float)
            for p in parents:
                w = coefs[(p, nid)]
                em = edge_meta.get((p, nid))
                if em and getattr(em, "effect_direction", "") == "non_linear":
                    eta += w * np.tanh(vals[p]) + 0.2 * (vals[p] ** 2 - 1.0)
                else:
                    eta += w * vals[p]
            # Subtle CATE interaction on outcome Y when both exposure and modifier exist
            if nid == y_id and x_id in vals and mod_id in vals:
                eta += 0.35 * vals[x_id] * (vals[mod_id] > 0).astype(float)
            if binary_flags.get(nid, False):
                prob = 1.0 / (1.0 + np.exp(-np.clip(eta - 0.3, -8.0, 8.0)))
                u_draw = noise_map[f"{nid}__u"] if noise_map is not None else rng.uniform(0.0, 1.0, size=n)
                vals[nid] = (u_draw < prob).astype(float)
            else:
                vals[nid] = eta + 0.8 * eps
        return vals

    # Common random numbers so interventional ground truth has near-zero Monte Carlo noise
    noise_bank: Dict[str, np.ndarray] = {}
    for nid in order:
        noise_bank[nid] = rng.normal(0.0, 1.0, size=n)
        if binary_flags.get(nid, False):
            noise_bank[f"{nid}__u"] = rng.uniform(0.0, 1.0, size=n)

    obs_vals = _forward(intervene_x=None, noise_map=noise_bank)
    true_ate = None
    if x_id and y_id:
        y1 = _forward(intervene_x=1.0, noise_map=noise_bank)[y_id]
        y0 = _forward(intervene_x=0.0, noise_map=noise_bank)[y_id]
        true_ate = float(np.mean(y1 - y0))

    # Keep only observed columns in the generated CSV (latent nodes stay unobserved)
    df = pd.DataFrame({
        nd.id: (obs_vals[nd.id].astype(int) if binary_flags.get(nd.id, False) else np.round(obs_vals[nd.id], 4))
        for nd in nodes
        if nd.observed and nd.role != "latent" and nd.id in obs_vals
    })
    return {
        "df": df,
        "true_ate": true_ate,
        "n_rows": len(df),
        "latent_omitted": sorted(latent),
        "binary_columns": [c for c in df.columns if binary_flags.get(c, False)],
    }
