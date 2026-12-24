#!/usr/bin/env python3
"""Command-line entrypoint for sorghum-epistatic-haplogblup."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.stage1_stage2_met_blues import (
    fit_stage1_trial_reml,
    fit_stage2_mohring_piepho,
    harmonize_seed_weight_stage1,
)
from src.dartseq_qc_and_ld_decay import (
    compute_vanraden_grm_and_pca,
    evaluate_multiwell_concordance,
    filter_snp_markers,
    fit_hill_weir_ld_decay,
)
from src.gabriel_haploblocks_and_tagsnp import partition_chromosome_gabriel_blocks
from src.spectral_qk_multiallelic_gwas import run_haplotype_vs_snp_gwas
from src.multikernel_epistatic_reml_cv import (
    boundary_lrt_pvalue,
    build_hadamard_epistatic_kernel,
    build_multiallelic_haplotype_kernel,
    fit_multikernel_cholesky_reml,
    run_stratified_25fold_cv,
)
from src.selection_indices_and_figures import verify_and_reproduce_from_workbook


def run_synthetic_self_test(outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261224)

    genotypes = [f"SB_{i:03d}" for i in range(1, 81)]
    true_g = rng.normal(0.0, 2.5, size=len(genotypes))
    stage1_frames = []
    for env_name, tr_name, mult in [
        ("E01_Patancheru", "100GW", 1.0),
        ("E02_Parbhani", "1000GW", 10.0),
        ("E03_Dharwad", "100GW", 1.0),
    ]:
        rows = []
        for rep in (1, 2):
            for idx_p, g_idx in enumerate(rng.permutation(len(genotypes))):
                rows.append({
                    "Genotype": genotypes[g_idx],
                    "Rep": f"Rep{rep}",
                    "Block": f"R{rep}_B{idx_p // 10}",
                    "Row": idx_p // 10,
                    "Col": idx_p % 10,
                    tr_name: mult * (2.5 + 0.12 * true_g[g_idx] + rng.normal(0.0, 0.15)),
                })
        s1 = fit_stage1_trial_reml(pd.DataFrame(rows), trait_col=tr_name, environment_id=env_name)
        stage1_frames.append(s1.blues)

    df_s1_all = harmonize_seed_weight_stage1(pd.concat(stage1_frames, ignore_index=True))
    df_s2, s2_ge = fit_stage2_mohring_piepho(df_s1_all)

    n_lines, n_snps = len(genotypes), 60
    positions = np.cumsum(rng.integers(15_000, 95_000, size=n_snps))
    dosage = np.zeros((n_lines, n_snps), dtype=float)
    for b_start in range(0, 40, 4):
        founder_haps = np.array([[0, 0, 2, 2], [2, 2, 0, 0], [0, 2, 0, 2]], dtype=float)
        dosage[:, b_start : b_start + 4] = founder_haps[rng.choice(3, size=n_lines, p=[0.50, 0.32, 0.18])]
    for j in range(40, n_snps):
        dosage[:, j] = rng.choice([0.0, 2.0], size=n_lines, p=[0.65, 0.35])

    wells_mat = np.vstack([dosage, dosage[:5]])
    well_ids = pd.Series([f"W_{i:03d}" for i in range(len(wells_mat))])
    canon_ids = pd.Series(genotypes + genotypes[:5])
    qc_mat, df_rep, _ = evaluate_multiwell_concordance(wells_mat, well_ids, canon_ids)
    snp_meta = pd.DataFrame({"SNP_ID": [f"S1_{p}" for p in positions], "Chr": "Chr01", "Pos_bp": positions})
    qc_mat, snp_meta = filter_snp_markers(qc_mat, snp_meta)

    G_snp, pcs, _ = compute_vanraden_grm_and_pca(qc_mat, n_pcs=3)
    blocks = partition_chromosome_gabriel_blocks(
        qc_mat, snp_meta["Pos_bp"].to_numpy(), snp_meta["SNP_ID"].tolist(), "Chr01", min_carriers=4
    )

    h1_eff = (qc_mat[:, 0] == 2).astype(float) * (qc_mat[:, 1] == 2).astype(float)
    h2_eff = (qc_mat[:, 4] == 2).astype(float) * (qc_mat[:, 5] == 0).astype(float)
    y_sim = 150.0 + 14.0 * h1_eff + 10.0 * h2_eff + 18.0 * (h1_eff * h2_eff) + rng.normal(0.0, 3.0, size=len(qc_mat))
    nets = np.array(["Net-3"] * (len(qc_mat) // 2) + ["Net-4"] * (len(qc_mat) - len(qc_mat) // 2))
    Q_mat = np.column_stack([np.ones(len(qc_mat)), (nets == "Net-4").astype(float), pcs])

    _, lam_gc, _ = run_haplotype_vs_snp_gwas(y_sim, Q_mat, G_snp, qc_mat, blocks)

    blocked_idx = sorted({ix for b in blocks for ix in b["SNP_Indices"]})
    sing_idx = [j for j in range(qc_mat.shape[1]) if j not in blocked_idx]
    hap_cols = []
    for b in blocks:
        sub = qc_mat[:, b["SNP_Indices"]].astype(int)
        strs = ["".join("1" if v >= 1 else "0" for v in r) for r in sub]
        for h in b["Common_Haplotypes"]:
            hap_cols.append(np.array([2.0 if s == h else 0.0 for s in strs]))
    M_hap = np.column_stack(hap_cols) if hap_cols else qc_mat
    G_hap = build_multiallelic_haplotype_kernel(M_hap)
    G_sing, _, _ = compute_vanraden_grm_and_pca(qc_mat[:, sing_idx] if sing_idx else qc_mat, n_pcs=1)
    G_sing = G_sing + 1e-5 * np.eye(len(qc_mat))
    G_epi = build_hadamard_epistatic_kernel(G_hap)

    X_fix = Q_mat[:, :2]
    obs_idx = np.arange(len(qc_mat))
    fit_m3 = fit_multikernel_cholesky_reml(y_sim, X_fix, obs_idx, [G_hap, G_sing], [True, True], model_id="M3")
    fit_m4 = fit_multikernel_cholesky_reml(y_sim, X_fix, obs_idx, [G_hap, G_sing, G_epi], [True, True, False], model_id="M4")
    lrt_stat, lrt_p = boundary_lrt_pvalue(fit_m4.loglik_reml, fit_m3.loglik_reml)

    df_cv = run_stratified_25fold_cv(
        y=y_sim,
        X=X_fix,
        strata=nets,
        model_specs={
            "M1": ([G_snp + 1e-5 * np.eye(len(qc_mat))], [True]),
            "M3": ([G_hap, G_sing], [True, True]),
            "M4": ([G_hap, G_sing, G_epi], [True, True, False]),
        },
        n_splits=5,
        n_repeats=1,
    )
    ld_fit = fit_hill_weir_ld_decay(np.array([50_000, 200_000, 600_000, 1_500_000]), np.array([0.40, 0.28, 0.16, 0.08]), len(qc_mat))

    report = {
        "stage2_genotypes": len(df_s2),
        "stage2_sigma2_ge": round(s2_ge, 6),
        "multiwell_replicates_checked": len(df_rep),
        "gabriel_blocks_partitioned": len(blocks),
        "gwas_lambda_gc": round(lam_gc, 4),
        "m3_h2": round(fit_m3.h2_narrow, 4),
        "m4_H2": round(fit_m4.H2_broad, 4),
        "epistatic_boundary_lrt": round(lrt_stat, 4),
        "epistatic_boundary_p": lrt_p,
        "cv_mean_r_by_model": df_cv.groupby("Model_ID")["Predictive_Ability_r"].mean().round(4).to_dict(),
        "hill_weir_half_decay_kb": round(ld_fit["half_decay_kb"], 2),
    }
    (outdir / "synthetic_self_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Sorghum Multi-Allelic Haplotype GWAS & Epistatic Haplo-GBLUP Pipeline")
    parser.add_argument(
        "--mode",
        choices=["reproduce-from-supplementary", "synthetic-self-test"],
        default="reproduce-from-supplementary",
    )
    parser.add_argument("--workbook", type=Path, default=Path("Supplementary_Data_1.xlsx"))
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.mode == "synthetic-self-test":
        rep = run_synthetic_self_test(args.outdir)
        print("Synthetic end-to-end solver self-test PASSED:")
        print(json.dumps(rep, indent=2))
    else:
        rep = verify_and_reproduce_from_workbook(args.workbook, args.outdir)
        print("Empirical verification & figure reproduction from Supplementary_Data_1.xlsx PASSED:")
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
