#!/usr/bin/env python3
"""Kang et al. (2008) exact spectral Q + K MLM multi-allelic haplotype GWAS and GLS contrasts."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, optimize
from scipy.stats import chi2, f as f_dist, t as t_dist
def _benjamini_hochberg_qvalues(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * m / (np.arange(m) + 1.0)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m, dtype=float)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    return q


class SpectralQKModel:
    """Pre-whitened null Q + K Mixed Linear Model for exact multi-allelic block scanning."""

    def __init__(self, y: np.ndarray, Q: np.ndarray, K_snp: np.ndarray):
        self.y = np.asarray(y, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.n = len(self.y)
        self.rank_q = np.linalg.matrix_rank(self.Q)

        eigvals, eigvecs = linalg.eigh(0.5 * (K_snp + K_snp.T))
        self.eigvals = np.maximum(eigvals, 0.0)
        self.UT = eigvecs.T
        self.uy = self.UT @ self.y
        self.uQ = self.UT @ self.Q

        self.delta_hat, self.h2_null = self._estimate_null_delta_reml()
        self.weights_sqrt = 1.0 / np.sqrt(self.eigvals + self.delta_hat)
        self.yw = self.uy * self.weights_sqrt
        self.Qw = self.uQ * self.weights_sqrt[:, None]

        beta0, _, _, _ = linalg.lstsq(self.Qw, self.yw)
        r0 = self.yw - self.Qw @ beta0
        self.rss0 = float(r0 @ r0)

    def _estimate_null_delta_reml(self) -> Tuple[float, float]:
        df_reml = max(self.n - self.rank_q, 1)

        def neg_ll(log_delta: np.ndarray) -> float:
            delta = float(np.exp(np.clip(log_delta[0], -12.0, 12.0)))
            inv_d = 1.0 / (self.eigvals + delta)
            QtDQ = self.uQ.T @ (self.uQ * inv_d[:, None]) + 1e-10 * np.eye(self.uQ.shape[1])
            try:
                L = linalg.cholesky(QtDQ, lower=True)
            except linalg.LinAlgError:
                return 1e12
            beta = linalg.cho_solve((L, True), self.uQ.T @ (self.uy * inv_d))
            r = self.uy - self.uQ @ beta
            rss = max(float(np.sum(inv_d * (r ** 2))), 1e-12)
            return 0.5 * (
                float(np.sum(np.log(self.eigvals + delta)))
                + 2.0 * float(np.sum(np.log(np.diag(L))))
                + df_reml * np.log(rss / df_reml)
            )

        opt = optimize.minimize(neg_ll, np.array([0.0]), method="L-BFGS-B", bounds=[(-12.0, 12.0)])
        delta = float(np.exp(opt.x[0]))
        mean_k_diag = float(np.mean(self.eigvals))
        return delta, float(mean_k_diag / (mean_k_diag + delta))

    def test_design_matrix(self, X_b: np.ndarray) -> Dict[str, object]:
        if X_b.ndim == 1:
            X_b = X_b[:, None]
        Xw = (self.UT @ X_b) * self.weights_sqrt[:, None]
        q_orth, _ = np.linalg.qr(self.Qw)
        Xw_resid = Xw - q_orth @ (q_orth.T @ Xw)
        keep = [j for j in range(Xw_resid.shape[1]) if np.linalg.norm(Xw_resid[:, j]) > 1e-7]
        if not keep:
            return {"F": 0.0, "df1": 0, "df2": self.n - self.rank_q, "pval": 1.0, "pve_pct": 0.0, "effects": [], "ses": [], "pvals_allele": []}

        Xk = Xw[:, keep]
        W_full = np.hstack([self.Qw, Xk])
        df1 = len(keep)
        df2 = max(self.n - self.rank_q - df1, 1)
        beta, _, _, _ = linalg.lstsq(W_full, self.yw)
        r1 = self.yw - W_full @ beta
        rss1 = max(float(r1 @ r1), 1e-12)
        f_stat = max(((self.rss0 - rss1) / df1) / (rss1 / df2), 0.0)
        pval = float(f_dist.sf(f_stat, df1, df2))
        pve = 100.0 * (df1 * f_stat) / (df1 * f_stat + df2)

        cov_w = (rss1 / df2) * linalg.pinv(W_full.T @ W_full)
        eff = beta[-df1:]
        se = np.sqrt(np.maximum(np.diag(cov_w)[-df1:], 1e-12))
        p_all = 2.0 * t_dist.sf(np.abs(eff / se), df2)
        return {
            "F": float(f_stat),
            "df1": int(df1),
            "df2": int(df2),
            "pval": pval,
            "pve_pct": float(pve),
            "effects": eff.tolist(),
            "ses": se.tolist(),
            "pvals_allele": p_all.tolist(),
        }


def compute_genomic_inflation_lambda(pvalues: np.ndarray) -> float:
    p = np.clip(np.asarray(pvalues, dtype=float), 1e-30, 1.0 - 1e-12)
    return float(np.median(chi2.isf(p, df=1)) / chi2.ppf(0.5, df=1))


def run_haplotype_vs_snp_gwas(
    y: np.ndarray,
    Q: np.ndarray,
    K_snp: np.ndarray,
    dosage_anchored: np.ndarray,
    blocks: List[Dict[str, object]],
) -> Tuple[pd.DataFrame, float, float]:
    model = SpectralQKModel(y=y, Q=Q, K_snp=K_snp)
    rows = []
    for blk in blocks:
        idxs = blk["SNP_Indices"]
        sub = np.round(dosage_anchored[:, idxs]).astype(int)
        hap_strs = ["".join("1" if v >= 1 else "0" for v in row) for row in sub]
        common_haps = blk["Common_Haplotypes"]
        X_cols = [np.array([2.0 if s == h else 0.0 for s in hap_strs], dtype=float) for h in common_haps[1:]]
        rare_vec = np.array([2.0 if s not in common_haps else 0.0 for s in hap_strs], dtype=float)
        if np.sum(rare_vec > 0) >= 15:
            X_cols.append(rare_vec)
        if not X_cols:
            continue
        res_hap = model.test_design_matrix(np.column_stack(X_cols))

        best_snp_mlog10 = 0.0
        for s_i in idxs:
            res_s = model.test_design_matrix(dosage_anchored[:, s_i])
            best_snp_mlog10 = max(best_snp_mlog10, float(-np.log10(max(res_s["pval"], 1e-300))))

        hap_mlog10 = float(-np.log10(max(res_hap["pval"], 1e-300)))
        rows.append({
            "Block_ID": blk["Block_ID"],
            "Chr": blk["Chr"],
            "Start_bp": blk["Start_bp"],
            "End_bp": blk["End_bp"],
            "SNPs": blk["SNPs"],
            "Tested_Haplotypes": len(common_haps),
            "df1": res_hap["df1"],
            "df2": res_hap["df2"],
            "Omnibus_F": res_hap["F"],
            "P_Value": res_hap["pval"],
            "Hap_minus_log10P": hap_mlog10,
            "Best_SNP_minus_log10P": best_snp_mlog10,
            "Delta_minus_log10P": hap_mlog10 - best_snp_mlog10,
            "Partial_PVE_Pct": res_hap["pve_pct"],
        })

    df_res = pd.DataFrame(rows)
    if not df_res.empty:
        qvals = _benjamini_hochberg_qvalues(df_res["P_Value"].to_numpy())
        df_res["BH_FDR_q"] = qvals
        lam_gc = compute_genomic_inflation_lambda(df_res["P_Value"].to_numpy())
    else:
        lam_gc = 1.0
    return df_res, lam_gc, model.h2_null
