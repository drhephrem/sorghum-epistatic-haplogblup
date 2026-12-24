#!/usr/bin/env python3
"""Stage-1 spatial/incomplete-block REML and Stage-2 Mohring-Piepho weighted MET synthesis.

Implements Supplementary Note 1:
  1. Stage-1 single-environment fixed-genotype profiled REML (Alpha-Lattice, 2D spatial p-rep, RCBD)
     with Holm-Bonferroni Studentized conditional residual outlier filtering (|r_student| >= 3.5).
  2. Linear Stage-1 kernel-count scale harmonization (converting 1,000-grain weight records in
     E80_2025_VNMKVParbhan onto the 100-grain weight 100GW scale via division by 10).
  3. Stage-2 Mohring & Piepho (2009) inverse-variance weighted Generalized Least Squares (GLS)
     across connected environments within each breeding network, with 5th-95th percentile
     Winsorized precision weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, optimize
from scipy.stats import norm
def _holm_bonferroni_reject(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    thresholds = alpha / (m - np.arange(m))
    fail = np.where(sorted_p > thresholds)[0]
    rej_sorted = np.ones(m, dtype=bool)
    if len(fail) > 0:
        rej_sorted[fail[0]:] = False
    rej = np.zeros(m, dtype=bool)
    rej[order] = rej_sorted
    return rej


@dataclass
class Stage1Result:
    environment: str
    trait: str
    blues: pd.DataFrame
    sigma2_e: float
    repeatability_h2: float
    outliers_removed: int


def harmonize_seed_weight_stage1(
    df_stage1: pd.DataFrame,
    source_trait: str = "1000GW",
    target_trait: str = "100GW",
    scale_factor: float = 0.10,
) -> pd.DataFrame:
    """Linearly harmonizes 1,000-grain weight Stage-1 BLUEs and SEs onto the 100-grain weight basis."""
    out = df_stage1.copy()
    mask = out["Trait"] == source_trait
    if mask.any():
        out.loc[mask, "BLUE"] = out.loc[mask, "BLUE"].astype(float) * scale_factor
        out.loc[mask, "SE"] = out.loc[mask, "SE"].astype(float) * scale_factor
        out.loc[mask, "SE2"] = out.loc[mask, "SE"].astype(float) ** 2
        out.loc[mask, "Trait"] = target_trait
    return out


def _build_design_matrix(series: pd.Series, drop_first: bool = False) -> Tuple[np.ndarray, List[str]]:
    cats = pd.Categorical(series)
    levels = [str(x) for x in cats.categories]
    mat = pd.get_dummies(cats, drop_first=drop_first, dtype=float).to_numpy()
    return mat, (levels[1:] if drop_first else levels)


def fit_stage1_trial_reml(
    df_trial: pd.DataFrame,
    trait_col: str,
    genotype_col: str = "Genotype",
    rep_col: Optional[str] = "Rep",
    block_col: Optional[str] = "Block",
    row_col: Optional[str] = "Row",
    col_col: Optional[str] = "Col",
    environment_id: str = "Env",
    outlier_threshold: float = 3.5,
    fwer_alpha: float = 0.05,
) -> Stage1Result:
    """Fits Stage-1 fixed-genotype linear mixed model with spatial/block random effects via profiled REML."""
    sub = df_trial.dropna(subset=[trait_col, genotype_col]).copy().reset_index(drop=True)

    def _fit_once(dat: pd.DataFrame):
        y = dat[trait_col].to_numpy(dtype=float)
        n = len(y)
        Xg, g_levels = _build_design_matrix(dat[genotype_col], drop_first=False)
        p_g = Xg.shape[1]

        fixed_blocks = [Xg]
        if rep_col and rep_col in dat.columns and dat[rep_col].nunique() > 1:
            Xr, _ = _build_design_matrix(dat[rep_col], drop_first=True)
            fixed_blocks.append(Xr)
        if row_col and row_col in dat.columns and dat[row_col].nunique() > 2:
            r_num = pd.to_numeric(dat[row_col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(r_num).all():
                fixed_blocks.append(((r_num - r_num.mean()) / (r_num.std() + 1e-8))[:, None])
        if col_col and col_col in dat.columns and dat[col_col].nunique() > 2:
            c_num = pd.to_numeric(dat[col_col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(c_num).all():
                fixed_blocks.append(((c_num - c_num.mean()) / (c_num.std() + 1e-8))[:, None])
        X = np.hstack(fixed_blocks)
        if X.shape[1] > p_g:
            q_g, _ = np.linalg.qr(Xg)
            x_extra = X[:, p_g:]
            x_proj = x_extra - q_g @ (q_g.T @ x_extra)
            keep_cols = [j for j in range(x_proj.shape[1]) if np.linalg.norm(x_proj[:, j]) > 1e-7]
            X = np.hstack([Xg, x_extra[:, keep_cols]]) if keep_cols else Xg

        rand_mats = []
        for rc in (block_col, row_col, col_col):
            if rc and rc in dat.columns and dat[rc].nunique() > 1:
                Zr, _ = _build_design_matrix(dat[rc].astype(str), drop_first=False)
                rand_mats.append(Zr @ Zr.T)

        rank_x = np.linalg.matrix_rank(X)
        df_reml = max(n - rank_x, 1)

        if not rand_mats:
            beta, _, _, _ = linalg.lstsq(X, y)
            resid = y - X @ beta
            s2_e = float((resid @ resid) / df_reml)
            xtx_inv = linalg.pinv(X.T @ X)
            cov_g = s2_e * xtx_inv[:p_g, :p_g]
            h_diag = np.clip(np.sum((X @ xtx_inv) * X, axis=1), 0.0, 0.999)
            r_stud = resid / np.sqrt(np.maximum(s2_e * (1.0 - h_diag), 1e-12))
            return g_levels, beta[:p_g], np.sqrt(np.maximum(np.diag(cov_g), 1e-12)), s2_e, r_stud

        def neg_reml_loglik(log_ratios: np.ndarray) -> float:
            ratios = np.exp(np.clip(log_ratios, -10.0, 8.0))
            V = np.eye(n)
            for lam, ZZ in zip(ratios, rand_mats):
                V = V + lam * ZZ
            try:
                L = linalg.cholesky(V, lower=True)
            except linalg.LinAlgError:
                return 1e12
            Vinv_X = linalg.cho_solve((L, True), X)
            Vinv_y = linalg.cho_solve((L, True), y)
            XtVinvX = X.T @ Vinv_X + 1e-9 * np.eye(X.shape[1])
            try:
                Lx = linalg.cholesky(XtVinvX, lower=True)
            except linalg.LinAlgError:
                return 1e12
            beta_hat = linalg.cho_solve((Lx, True), X.T @ Vinv_y)
            r = y - X @ beta_hat
            Vinv_r = linalg.cho_solve((L, True), r)
            quad = max(float(r @ Vinv_r), 1e-12)
            s2 = quad / df_reml
            logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
            logdet_XtVX = 2.0 * float(np.sum(np.log(np.diag(Lx))))
            return 0.5 * (logdet_V + logdet_XtVX + df_reml * np.log(s2))

        x0 = np.full(len(rand_mats), -1.5)
        opt = optimize.minimize(neg_reml_loglik, x0, method="L-BFGS-B", bounds=[(-10.0, 8.0)] * len(rand_mats))
        ratios_hat = np.exp(opt.x)
        V = np.eye(n)
        for lam, ZZ in zip(ratios_hat, rand_mats):
            V = V + lam * ZZ
        L = linalg.cholesky(V, lower=True)
        Vinv_X = linalg.cho_solve((L, True), X)
        Vinv_y = linalg.cho_solve((L, True), y)
        XtVinvX = X.T @ Vinv_X + 1e-9 * np.eye(X.shape[1])
        XtVX_inv = linalg.inv(XtVinvX)
        beta_hat = XtVX_inv @ (X.T @ Vinv_y)
        r = y - X @ beta_hat
        Vinv_r = linalg.cho_solve((L, True), r)
        s2_e = max(float(r @ Vinv_r) / df_reml, 1e-10)
        cov_beta = s2_e * XtVX_inv
        se_g = np.sqrt(np.maximum(np.diag(cov_beta[:p_g, :p_g]), 1e-12))

        Vinv = linalg.cho_solve((L, True), np.eye(n))
        P = Vinv - Vinv_X @ XtVX_inv @ Vinv_X.T
        cond_resid = s2_e * (P @ y)
        var_cond = np.maximum(s2_e * np.diag(P) * s2_e, 1e-12)
        r_stud = cond_resid / np.sqrt(var_cond)
        return g_levels, beta_hat[:p_g], se_g, s2_e, r_stud

    g_levels, blue_g, se_g, s2_e, r_stud = _fit_once(sub)
    pvals = 2.0 * norm.sf(np.abs(r_stud))
    rej = _holm_bonferroni_reject(pvals, alpha=fwer_alpha)
    outliers = rej & (np.abs(r_stud) >= outlier_threshold)
    n_out = int(outliers.sum())
    if n_out > 0 and (len(sub) - n_out) > sub[genotype_col].nunique() + 5:
        sub_clean = sub.loc[~outliers].reset_index(drop=True)
        g_levels, blue_g, se_g, s2_e, _ = _fit_once(sub_clean)

    var_g = max(float(np.var(blue_g, ddof=1) - np.mean(se_g ** 2)), 0.0) if len(blue_g) > 2 else 0.0
    h2_rep = float(var_g / (var_g + np.mean(se_g ** 2))) if (var_g + np.mean(se_g ** 2)) > 0 else 0.0

    df_out = pd.DataFrame({
        "Environment": environment_id,
        "Trait": trait_col,
        "Genotype": g_levels,
        "BLUE": blue_g,
        "SE": se_g,
        "SE2": se_g ** 2,
    })
    return Stage1Result(environment_id, trait_col, df_out, s2_e, h2_rep, n_out)


def fit_stage2_mohring_piepho(
    df_stage1: pd.DataFrame,
    winsor_limits: Tuple[float, float] = (0.05, 0.95),
) -> Tuple[pd.DataFrame, float]:
    """Synthesizes Stage-1 genotype-by-environment BLUEs via Mohring & Piepho (2009) weighted GLS."""
    dat = df_stage1.dropna(subset=["Genotype", "Environment", "BLUE", "SE"]).copy().reset_index(drop=True)
    y = dat["BLUE"].to_numpy(dtype=float)
    se2 = np.maximum(dat["SE"].to_numpy(dtype=float) ** 2, 1e-10)

    Xg, g_levels = _build_design_matrix(dat["Genotype"], drop_first=False)
    n_g = Xg.shape[1]
    if dat["Environment"].nunique() > 1:
        Xe_raw, _ = _build_design_matrix(dat["Environment"], drop_first=False)
        Xe = Xe_raw[:, :-1] - Xe_raw[:, [-1]]
        X = np.hstack([Xg, Xe])
    else:
        X = Xg

    if dat["Environment"].nunique() == 1 or len(y) <= X.shape[1] + 2:
        s2_ge_hat = 0.0
    else:
        def neg_profile_ll(log_s2_ge: np.ndarray) -> float:
            s2_ge = float(np.exp(np.clip(log_s2_ge[0], -14.0, 14.0)))
            w = 1.0 / (s2_ge + se2)
            Xw = X * w[:, None]
            XtWX = X.T @ Xw + 1e-8 * np.eye(X.shape[1])
            try:
                L = linalg.cholesky(XtWX, lower=True)
            except linalg.LinAlgError:
                return 1e12
            beta = linalg.cho_solve((L, True), Xw.T @ y)
            r = y - X @ beta
            quad = float(np.sum(w * (r ** 2)))
            logdet_V = float(np.sum(np.log(s2_ge + se2)))
            logdet_XtWX = 2.0 * float(np.sum(np.log(np.diag(L))))
            return 0.5 * (logdet_V + logdet_XtWX + quad)

        opt = optimize.minimize(
            neg_profile_ll,
            np.array([np.log(np.var(y) * 0.2 + 1e-4)]),
            method="L-BFGS-B",
            bounds=[(-14.0, 14.0)],
        )
        s2_ge_hat = float(np.exp(opt.x[0])) if opt.fun < 1e11 else 0.0

    w = 1.0 / (s2_ge_hat + se2)
    Xw = X * w[:, None]
    XtWX = X.T @ Xw + 1e-8 * np.eye(X.shape[1])
    XtWX_inv = linalg.inv(XtWX)
    beta_hat = XtWX_inv @ (Xw.T @ y)

    g_blue = beta_hat[:n_g]
    g_se = np.sqrt(np.maximum(np.diag(XtWX_inv[:n_g, :n_g]), 1e-12))
    raw_weights = 1.0 / (g_se ** 2)
    q_low, q_high = np.quantile(raw_weights, winsor_limits)
    win_weights = np.clip(raw_weights, q_low, q_high)

    env_counts = dat.groupby("Genotype")["Environment"].nunique().reindex(g_levels).fillna(1).astype(int).to_numpy()
    out = pd.DataFrame({
        "Genotype": g_levels,
        "Stage2_BLUE": g_blue,
        "Stage2_SE": g_se,
        "Precision_Weight_Winsorized": win_weights,
        "Environments_Tested": env_counts,
    })
    return out, s2_ge_hat
