#!/usr/bin/env python3
"""Dual-Purpose & Seed-Parent Selection Indices and publication figure reproduction from Supplementary Data 1."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import ttest_rel

NAVY, TEAL, SKY, AMBER, CORAL = "#1B365D", "#008080", "#3B8EA5", "#D97706", "#C0392B"


def compute_breeding_selection_indices(df_s11: pd.DataFrame) -> pd.DataFrame:
    """Computes standardized Model M4 Dual-Purpose (Net-3) and Seed-Parent (Net-4) Selection Indices."""
    out = df_s11.copy()
    col_map = {
        "GrainYld": "GrainYld Total GEGV M4",
        "StoverYld": "StoverYld Total GEGV M4",
        "100GW": "100GW Total GEGV M4",
        "SGS": "SGS Total GEGV M4",
        "DTF": "DTF Total GEGV M4",
        "PH": "PH Total GEGV M4",
    }

    def _zscore(s: pd.Series) -> pd.Series:
        vals = pd.to_numeric(s, errors="coerce")
        sd = vals.std(ddof=1)
        return (vals - vals.mean()) / (sd if sd and sd > 0 else 1.0)

    net3 = out["MET Network"] == "Net-3"
    net4 = out["MET Network"] == "Net-4"
    z3 = {k: _zscore(out.loc[net3, col]) for k, col in col_map.items() if col in out.columns}
    z4 = {k: _zscore(out.loc[net4, col]) for k, col in col_map.items() if col in out.columns}

    out["Computed_I_DP"] = np.nan
    out["Computed_I_SP"] = np.nan
    if {"GrainYld", "StoverYld", "100GW", "SGS"}.issubset(z3):
        out.loc[net3, "Computed_I_DP"] = 0.40 * z3["GrainYld"] + 0.35 * z3["StoverYld"] + 0.15 * z3["100GW"] - 0.10 * z3["SGS"]
    if {"GrainYld", "100GW", "DTF", "SGS", "PH"}.issubset(z4):
        out.loc[net4, "Computed_I_SP"] = 0.50 * z4["GrainYld"] + 0.20 * z4["100GW"] - 0.15 * z4["DTF"] - 0.10 * z4["SGS"] - 0.05 * z4["PH"]
    return out


def verify_and_reproduce_from_workbook(workbook_path: Path, outdir: Path) -> Dict[str, object]:
    """Verifies empirical manuscript tables and regenerates 800-DPI figures from Supplementary_Data_1.xlsx."""
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df_s3 = pd.read_excel(workbook_path, sheet_name="S3_Replicate_QC_159", skiprows=3)
    df_s5 = pd.read_excel(workbook_path, sheet_name="S5_Gabriel_Blocks_523", skiprows=3)
    df_s8 = pd.read_excel(workbook_path, sheet_name="S8_MultiKernel_REML_CV", skiprows=3)
    df_s8b = pd.read_excel(workbook_path, sheet_name="S8b_25Fold_Raw_CV_800", skiprows=3)
    df_s11 = pd.read_excel(workbook_path, sheet_name="S11_All_1779_GEBVs_GEGVs", skiprows=3)

    df_s5 = df_s5[df_s5["Block ID"].astype(str).str.startswith("HB_")].copy()
    df_s8b = df_s8b[df_s8b["Repeat ID"].astype(str).str.startswith("Rep-")].copy()
    df_s11 = df_s11[df_s11["MET Network"].isin(["Net-3", "Net-4"])].copy()
    df_s3_rows = df_s3[pd.to_numeric(df_s3["Passing Wells Plated"], errors="coerce").notna()].copy()

    n_blocks = len(df_s5)
    n_blocked_snps = int(pd.to_numeric(df_s5["SNPs"], errors="coerce").sum())
    n_tag_snps = int(pd.to_numeric(df_s5["Tag SNP Count"], errors="coerce").sum())
    compression_pct = 100.0 * (1.0 - n_tag_snps / max(n_blocked_snps, 1))

    cv_audit = []
    for trait, grp in df_s8b.groupby("Trait"):
        piv = grp.pivot(index=["Repeat ID", "Fold ID"], columns="Model ID", values="Fold Predictive Ability (r)")
        m1 = piv["M1_SNP_GBLUP"].to_numpy(dtype=float)
        best_mod, best_mean = "M1_SNP_GBLUP", float(np.mean(m1))
        for col in piv.columns:
            mu = float(np.mean(piv[col].to_numpy(dtype=float)))
            if mu > best_mean + 1e-9:
                best_mean, best_mod = mu, col
        if best_mod != "M1_SNP_GBLUP":
            _, p_pair = ttest_rel(piv[best_mod].to_numpy(dtype=float), m1)
            gain_pct = 100.0 * (best_mean - float(np.mean(m1))) / float(np.mean(m1))
        else:
            p_pair, gain_pct = 1.0, 0.0
        cv_audit.append({
            "Trait": trait,
            "M1_Mean_r": round(float(np.mean(m1)), 4),
            "Best_Model": best_mod,
            "Best_Mean_r": round(best_mean, 4),
            "Relative_Gain_Pct": round(gain_pct, 2),
            "Paired_t_P": float(p_pair),
        })
    df_cv_audit = pd.DataFrame(cv_audit).sort_values("M1_Mean_r", ascending=False)
    df_cv_audit.to_csv(outdir / "verified_25fold_cv_summary.csv", index=False)

    df_indexed = compute_breeding_selection_indices(df_s11)
    df_indexed[["Canonical Genotype", "MET Network", "Computed_I_DP", "Computed_I_SP"]].to_csv(
        outdir / "verified_1779_selection_indices.csv", index=False
    )

    m4_rows = df_s8[df_s8["Model ID"].astype(str).str.startswith("M4")].copy()
    if not m4_rows.empty:
        fig = plt.figure(figsize=(9.2, 4.0))
        gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.35)
        ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

        s_hap = pd.to_numeric(m4_rows["σ²_Haplo (Blocks)"], errors="coerce").fillna(0).to_numpy()
        s_sng = pd.to_numeric(m4_rows["σ²_Singleton"], errors="coerce").fillna(0).to_numpy()
        s_epi = pd.to_numeric(m4_rows["σ²_Epistasis (Hap×Hap)"], errors="coerce").fillna(0).to_numpy()
        H2_col = [c for c in m4_rows.columns if "Broad" in c or "H²" in c][0]
        H2_vals = pd.to_numeric(m4_rows[H2_col], errors="coerce").fillna(0).to_numpy() * 100.0
        tot_g = np.maximum(s_hap + s_sng + s_epi, 1e-12)

        order = np.argsort(H2_vals)
        t_lbls = [str(t).split(" (")[0] for t in m4_rows["Trait"].to_numpy()[order]]
        p_hap = H2_vals[order] * (s_hap[order] / tot_g[order])
        p_sng = H2_vals[order] * (s_sng[order] / tot_g[order])
        p_epi = H2_vals[order] * (s_epi[order] / tot_g[order])
        ypos = np.arange(len(t_lbls))

        ax1.barh(ypos, p_hap, color=NAVY, height=0.58, label="G_Hap (523 blocks)")
        ax1.barh(ypos, p_sng, left=p_hap, color=SKY, height=0.58, label="G_Sing (1,379 SNPs)")
        ax1.barh(ypos, p_epi, left=p_hap + p_sng, color=AMBER, height=0.58, label="G_Epi (Hadamard)")
        ax1.set_yticks(ypos)
        ax1.set_yticklabels(t_lbls, fontweight="bold")
        ax1.set_xlabel("Phenotypic Variance Explained (% of V_P)")
        ax1.set_title("a  Model M4 Variance Decomposition", loc="left", fontweight="bold")
        ax1.legend(loc="lower right", frameon=False, fontsize=7.5)

        lrt_col = [c for c in m4_rows.columns if "LRT" in c and "P" not in c][0]
        lrt_vals = pd.to_numeric(m4_rows[lrt_col], errors="coerce").fillna(0).to_numpy()[order]
        ax2.barh(ypos, np.log10(1.0 + lrt_vals), color=TEAL, height=0.58)
        ax2.axvline(np.log10(1.0 + 2.7055), color=CORAL, ls="--", lw=1.2, label="Boundary P = 0.05")
        ax2.set_yticks(ypos)
        ax2.set_yticklabels(t_lbls, fontweight="bold")
        ax2.set_xlabel("log10(1 + Epistatic Boundary LRT)")
        ax2.set_title("b  M4 vs. M3 Boundary LRT", loc="left", fontweight="bold")
        ax2.legend(loc="lower right", frameon=False, fontsize=7.5)

        png_p = outdir / "Figure_4_reproduced.png"
        jpg_p = outdir / "Figure_4_reproduced_800dpi.jpg"
        fig.savefig(png_p, dpi=800, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        Image.open(png_p).convert("RGB").save(jpg_p, format="JPEG", quality=96, dpi=(800, 800))

    conc = pd.to_numeric(df_s3_rows["Min Pairwise Concordance (%)"], errors="coerce").dropna().to_numpy()
    fig_s1, ax_s1 = plt.subplots(figsize=(5.2, 3.6))
    ax_s1.hist(conc, bins=18, color=TEAL, edgecolor="white", alpha=0.88)
    ax_s1.axvline(90.0, color=CORAL, ls="--", lw=1.2, label="90% QC Threshold")
    ax_s1.axvline(float(np.median(conc)), color=NAVY, ls="-", lw=1.3, label=f"Median ({np.median(conc):.2f}%)")
    ax_s1.set_xlabel("Minimum Pairwise Replicate Concordance (%)")
    ax_s1.set_ylabel(f"Multi-Well Genotypes (n = {len(conc)})")
    ax_s1.set_title("Supplementary Fig. 1a | DArTseq Multi-Well Concordance", loc="left", fontweight="bold")
    ax_s1.legend(frameon=False, fontsize=7.8)
    fig_s1.savefig(outdir / "Supplementary_Fig_1a_reproduced.png", dpi=800, bbox_inches="tight", facecolor="white")
    plt.close(fig_s1)

    return {
        "inbred_lines": len(df_s11),
        "gabriel_blocks": n_blocks,
        "blocked_snps": n_blocked_snps,
        "tag_snps": n_tag_snps,
        "compression_pct": round(compression_pct, 2),
        "cv_fold_runs": len(df_s8b),
        "multiwell_genotypes": len(conc),
        "median_replicate_concordance_pct": round(float(np.median(conc)), 2),
        "traits_improved_in_cv": int((df_cv_audit["Best_Model"] != "M1_SNP_GBLUP").sum()),
    }
