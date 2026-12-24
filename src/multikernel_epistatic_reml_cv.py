#!/usr/bin/env python3
"""Multi-kernel haplotype + singleton + Hadamard epistatic Cholesky REML and cross-validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, optimize
from scipy.stats import chi2, pearsonr


def build_multiallelic_haplotype_kernel(haplotype_dosage_matrix: np.ndarray, ridge_eps: float = 1e-5) -> np.ndarray:
    p = np.mean(haplotype_dosage_matrix, axis=0) / 2.0
    M = haplotype_dosage_matrix - 2.0 * p[None, :]
    denom = max(float(2.0 * np.sum(p * (1.0 - p))), 1e-8)
    return (M @ M.T) / denom + ridge_eps * np.eye(haplotype_dosage_matrix.shape[0])


def build_hadamard_epistatic_kernel(G_hap: np.ndarray, ridge_eps: float = 1e-5) -> np.ndarray:
    H = G_hap * G_hap
    return (H / max(float(np.mean(np.diag(H))), 1e-8)) + ridge_eps * np.eye(G_hap.shape[0])


def boundary_lrt_pvalue(ll_full: float, ll_reduced: float) -> Tuple[float, float]:
    """Self & Liang (1987) 0.5*chi2_0 + 0.5*chi2_1 boundary mixture LRT for H0: sigma2_Epi = 0."""
    lrt = max(2.0 * (ll_full - ll_reduced), 0.0)
    return float(lrt), (1.0 if lrt <= 1e-12 else float(0.5 * chi2.sf(lrt, df=1)))


@dataclass
class MultiKernelREMLFit:
    model_id: str
    loglik_reml: float
    aic: float
    sigma2_kernels: List[float]
    sigma2_e: float
    beta: np.ndarray
    h2_narrow: float
    H2_broad: float
    blup_total_all: np.ndarray
    blup_additive_all: np.ndarray
    reliability_r2_all: np.ndarray


def fit_multikernel_cholesky_reml(
    y_obs: np.ndarray,
    X_obs: np.ndarray,
    obs_idx: np.ndarray,
    kernels_full: Sequence[np.ndarray],
    is_additive_kernel: Sequence[bool],
    stage2_se2_obs: Optional[np.ndarray] = None,
    model_id: str = "M4",
) -> MultiKernelREMLFit:
    y = np.asarray(y_obs, dtype=float)
    X = np.asarray(X_obs, dtype=float)
    n_obs, n_all, k_num = len(y), kernels_full[0].shape[0], len(kernels_full)
    df_reml = max(n_obs - np.linalg.matrix_rank(X), 1)

    if stage2_se2_obs is not None:
        se2 = np.asarray(stage2_se2_obs, dtype=float)
        r_diag = se2 / max(float(np.mean(se2)), 1e-12)
    else:
        r_diag = np.ones(n_obs, dtype=float)
    K_obs = [K[np.ix_(obs_idx, obs_idx)] for K in kernels_full]

    def neg_profile_reml_ll(log_lambdas: np.ndarray) -> float:
        lams = np.exp(np.clip(log_lambdas, -12.0, 8.0))
        V = np.diag(r_diag).copy()
        for lam, Ko in zip(lams, K_obs):
            V += lam * Ko
        try:
            L = linalg.cholesky(V, lower=True)
        except linalg.LinAlgError:
            return 1e12
        Vinv_X = linalg.cho_solve((L, True), X)
        Vinv_y = linalg.cho_solve((L, True), y)
        XtVX = X.T @ Vinv_X + 1e-10 * np.eye(X.shape[1])
        try:
            Lx = linalg.cholesky(XtVX, lower=True)
        except linalg.LinAlgError:
            return 1e12
        beta = linalg.cho_solve((Lx, True), X.T @ Vinv_y)
        r = y - X @ beta
        quad = max(float(r @ linalg.cho_solve((L, True), r)), 1e-12)
        s2_e = quad / df_reml
        return 0.5 * (
            2.0 * float(np.sum(np.log(np.diag(L))))
            + 2.0 * float(np.sum(np.log(np.diag(Lx))))
            + df_reml * np.log(2.0 * np.pi * s2_e)
            + df_reml
        )

    x0 = np.full(k_num, np.log(0.25 / max(k_num, 1)))
    opt1 = optimize.minimize(neg_profile_reml_ll, x0, method="L-BFGS-B", bounds=[(-12.0, 8.0)] * k_num)
    opt2 = optimize.minimize(neg_profile_reml_ll, opt1.x, method="Nelder-Mead", options={"maxiter": 400})
    best_x = np.clip(opt2.x if opt2.fun <= opt1.fun else opt1.x, -12.0, 8.0)
    ll_reml = -float(min(opt1.fun, opt2.fun))
    aic = 2.0 * (k_num + 1) - 2.0 * ll_reml

    lams = np.exp(best_x)
    V = np.diag(r_diag).copy()
    for lam, Ko in zip(lams, K_obs):
        V += lam * Ko
    L = linalg.cholesky(V, lower=True)
    Vinv = linalg.cho_solve((L, True), np.eye(n_obs))
    Vinv_X = Vinv @ X
    XtVX_inv = linalg.inv(X.T @ Vinv_X + 1e-10 * np.eye(X.shape[1]))
    beta_hat = XtVX_inv @ (X.T @ (Vinv @ y))
    r = y - X @ beta_hat
    s2_e = max(float(r @ (Vinv @ r)) / df_reml, 1e-10)
    s2_kernels = [float(lam * s2_e) for lam in lams]

    P_true = (Vinv - Vinv_X @ XtVX_inv @ Vinv_X.T) / s2_e
    py = P_true @ y

    gen_vars = [s2 * float(np.mean(np.diag(Ko))) for s2, Ko in zip(s2_kernels, K_obs)]
    add_var = sum(gv for gv, is_add in zip(gen_vars, is_additive_kernel) if is_add)
    tot_gen_var = sum(gen_vars)
    tot_pheno_var = tot_gen_var + s2_e * float(np.mean(r_diag))
    h2_narrow = float(add_var / max(tot_pheno_var, 1e-12))
    H2_broad = float(tot_gen_var / max(tot_pheno_var, 1e-12))

    Cg_tot_all = np.zeros((n_all, n_all), dtype=float)
    Cg_add_all = np.zeros((n_all, n_all), dtype=float)
    for s2, K_full, is_add in zip(s2_kernels, kernels_full, is_additive_kernel):
        Cg_tot_all += s2 * K_full
        if is_add:
            Cg_add_all += s2 * K_full

    Cg_all_obs = Cg_tot_all[:, obs_idx]
    blup_tot = Cg_all_obs @ py
    blup_add = Cg_add_all[:, obs_idx] @ py
    var_ghat = np.sum(Cg_all_obs * (P_true @ Cg_all_obs.T).T, axis=1)
    r2_rel = np.clip(var_ghat / np.maximum(np.diag(Cg_tot_all), 1e-12), 0.0, 1.0) if tot_gen_var > 1e-11 else np.zeros(n_all)

    return MultiKernelREMLFit(model_id, ll_reml, aic, s2_kernels, s2_e, beta_hat, h2_narrow, H2_broad, blup_tot, blup_add, r2_rel)


def compute_top20_selection_coincidence(y_true: np.ndarray, y_pred: np.ndarray, higher_is_favorable: bool = True, top_fraction: float = 0.20) -> float:
    k = max(int(np.ceil(top_fraction * len(y_true))), 1)
    sign = -1.0 if higher_is_favorable else 1.0
    return 100.0 * len(set(np.argsort(sign * y_true)[:k]).intersection(set(np.argsort(sign * y_pred)[:k]))) / float(k)


def run_stratified_25fold_cv(
    y: np.ndarray,
    X: np.ndarray,
    strata: np.ndarray,
    model_specs: Dict[str, Tuple[Sequence[np.ndarray], Sequence[bool]]],
    stage2_se2: Optional[np.ndarray] = None,
    higher_is_favorable: bool = True,
    n_splits: int = 5,
    n_repeats: int = 5,
    base_seed: int = 202612,
) -> pd.DataFrame:
    obs_positions = np.where(~np.isnan(y))[0]
    strata_valid = pd.Series(strata[obs_positions]).astype(str).to_numpy()
    records = []
    for rep in range(1, n_repeats + 1):
        rng = np.random.default_rng(base_seed + rep * 101)
        fold_assign = np.zeros(len(obs_positions), dtype=int)
        for st_val in np.unique(strata_valid):
            for k_i, ix in enumerate(rng.permutation(np.where(strata_valid == st_val)[0])):
                fold_assign[ix] = k_i % n_splits
        for fold in range(1, n_splits + 1):
            val_g = obs_positions[fold_assign == (fold - 1)]
            trn_g = obs_positions[fold_assign != (fold - 1)]
            for m_id, (kernels, is_add) in model_specs.items():
                fit = fit_multikernel_cholesky_reml(
                    y[trn_g], X[trn_g], trn_g, kernels, is_add, stage2_se2[trn_g] if stage2_se2 is not None else None, m_id
                )
                y_val_adj = y[val_g] - X[val_g] @ fit.beta
                g_hat_val = fit.blup_total_all[val_g]
                if np.std(g_hat_val) > 1e-10 and np.std(y_val_adj) > 1e-10:
                    r_val = float(pearsonr(g_hat_val, y_val_adj)[0])
                    b1 = float(np.cov(y_val_adj, g_hat_val, ddof=1)[0, 1] / np.var(g_hat_val, ddof=1))
                else:
                    r_val, b1 = 0.0, 0.0
                rmspe = float(np.sqrt(np.mean((y[val_g] - (X[val_g] @ fit.beta + g_hat_val)) ** 2)))
                top20 = compute_top20_selection_coincidence(y_val_adj, g_hat_val, higher_is_favorable=higher_is_favorable)
                records.append({
                    "Model_ID": m_id,
                    "Repeat_ID": f"Rep-{rep}",
                    "Fold_ID": f"Fold-{fold}",
                    "Predictive_Ability_r": r_val,
                    "Calibration_Slope_b1": b1,
                    "RMSPE": rmspe,
                    "Top20_Coincidence_Pct": top20,
                })
    return pd.DataFrame(records)
