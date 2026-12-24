#!/usr/bin/env python3
"""Three-panel DArTseq multi-well concordance QC, SVD PCA, VanRaden G_SNP, and Hill-Weir LD decay."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import optimize


def evaluate_multiwell_concordance(
    dosage_wells: np.ndarray,
    well_ids: pd.Series,
    canonical_genotypes: pd.Series,
    concordance_cutoff: float = 90.0,
    consensus_cutoff: float = 95.0,
    max_inbred_het: float = 0.35,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Reconciles multi-well DArTseq profiles across panels and enforces inbred homozygosity filtering."""
    _, n_snps = dosage_wells.shape
    call_rate = np.mean(~np.isnan(dosage_wells), axis=1)
    het_rate = np.nanmean(dosage_wells == 1, axis=1)

    meta = pd.DataFrame({
        "Well_ID": well_ids.astype(str).to_numpy(),
        "Genotype": canonical_genotypes.astype(str).to_numpy(),
        "Call_Rate": call_rate,
        "Het_Rate": het_rate,
    })
    valid_mask = meta["Call_Rate"] >= 0.70
    meta = meta.loc[valid_mask].copy()
    mat = dosage_wells[valid_mask.to_numpy()]

    reconciled_rows, reconciled_meta, replicate_audit = [], [], []
    for geno, grp in meta.groupby("Genotype", sort=False):
        local_pos = [meta.index.get_loc(ix) for ix in grp.index.to_numpy()]
        sub = mat[local_pos]
        if len(local_pos) == 1:
            g_vec = sub[0]
        else:
            pair_conc = []
            for i in range(len(local_pos)):
                for j in range(i + 1, len(local_pos)):
                    both = ~np.isnan(sub[i]) & ~np.isnan(sub[j])
                    conc = 100.0 * float(np.mean(sub[i, both] == sub[j, both])) if both.sum() > 0 else 0.0
                    pair_conc.append(conc)
            min_conc = float(np.min(pair_conc))
            if min_conc >= consensus_cutoff:
                g_vec = np.round(np.nanmedian(sub, axis=0))
                rule = f"Merged concordant wells (min={min_conc:.2f}%)"
            else:
                scores = grp["Het_Rate"].to_numpy() - 0.5 * grp["Call_Rate"].to_numpy()
                best_k = int(np.argmin(scores))
                g_vec = sub[best_k]
                rule = f"Selected pure inbred well ({grp.iloc[best_k]['Well_ID']})"
                if min_conc < concordance_cutoff:
                    rule = "Discordant <90% resolved -> " + rule
            replicate_audit.append({
                "Genotype": geno,
                "Wells": len(local_pos),
                "Min_Concordance_Pct": min_conc,
                "Resolution_Rule": rule,
            })

        g_het = float(np.nanmean(g_vec == 1))
        g_cr = float(np.mean(~np.isnan(g_vec)))
        if g_het <= max_inbred_het:
            reconciled_rows.append(g_vec)
            reconciled_meta.append({"Genotype": geno, "Call_Rate": g_cr, "Het_Rate": g_het})

    geno_mat = np.vstack(reconciled_rows) if reconciled_rows else np.empty((0, n_snps))
    return geno_mat, pd.DataFrame(replicate_audit), pd.DataFrame(reconciled_meta)


def filter_snp_markers(
    dosage: np.ndarray,
    snp_info: pd.DataFrame,
    min_call_rate: float = 0.80,
    min_maf: float = 0.01,
    max_het: float = 0.25,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Filters biallelic SNPs by call rate >= 80%, MAF >= 0.01, and heterozygosity <= 25%."""
    cr = np.mean(~np.isnan(dosage), axis=0)
    p = np.nanmean(dosage, axis=0) / 2.0
    maf = np.minimum(p, 1.0 - p)
    het = np.nanmean(dosage == 1, axis=0)
    keep = (cr >= min_call_rate) & (maf >= min_maf) & (het <= max_het)
    out_info = snp_info.loc[keep].copy().reset_index(drop=True)
    out_info["Call_Rate"] = cr[keep]
    out_info["MAF"] = maf[keep]
    out_info["Het_Rate"] = het[keep]
    return dosage[:, keep], out_info


def compute_vanraden_grm_and_pca(dosage_imputed: np.ndarray, n_pcs: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes VanRaden (2008) Method-1 additive GRM and top SVD principal components."""
    p = np.mean(dosage_imputed, axis=0) / 2.0
    centered = dosage_imputed - 2.0 * p[None, :]
    denom = max(float(2.0 * np.sum(p * (1.0 - p))), 1e-8)
    G_snp = (centered @ centered.T) / denom
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    eigvals = s ** 2
    var_exp = eigvals / np.sum(eigvals)
    pcs = u[:, :n_pcs] * s[:n_pcs][None, :]
    return G_snp, pcs, var_exp[:n_pcs]


def fit_hill_weir_ld_decay(
    distances_bp: np.ndarray,
    r2_values: np.ndarray,
    sample_size_n: int,
    bg95_r2: float = 0.0876,
) -> Dict[str, float]:
    """Fits the finite-sample nonlinear LD expectation of Hill & Weir (1988) across physical distance."""
    d = np.asarray(distances_bp, dtype=float)
    r2 = np.asarray(r2_values, dtype=float)
    n = float(sample_size_n)

    def hw_expected(c_val: np.ndarray) -> np.ndarray:
        t1 = (10.0 + c_val) / ((2.0 + c_val) * (11.0 + c_val))
        t2 = 1.0 + ((3.0 + c_val) * (12.0 + 12.0 * c_val + c_val ** 2)) / (n * (2.0 + c_val) * (11.0 + c_val))
        return t1 * t2

    def loss(log_rho: np.ndarray) -> float:
        rho = float(np.exp(log_rho[0]))
        pred = hw_expected(rho * d)
        return float(np.mean((r2 - pred) ** 2))

    opt = optimize.minimize(loss, np.array([np.log(1e-5)]), method="L-BFGS-B", bounds=[(-22.0, -2.0)])
    rho_hat = float(np.exp(opt.x[0]))
    r2_0 = float(hw_expected(np.array([0.0]))[0])
    half_target = 0.5 * r2_0

    def _solve_dist_kb(target: float) -> float:
        if target >= r2_0:
            return 0.0
        f = lambda x_bp: float(hw_expected(np.array([rho_hat * x_bp]))[0]) - target
        if f(5e7) >= 0:
            return 5e4
        return float(optimize.brentq(f, 0.0, 5e7) / 1000.0)

    return {
        "rho_per_bp": rho_hat,
        "r2_zero": r2_0,
        "half_decay_kb": _solve_dist_kb(half_target),
        "decay_r2_020_kb": _solve_dist_kb(0.20),
        "decay_bg95_kb": _solve_dist_kb(bg95_r2),
    }
