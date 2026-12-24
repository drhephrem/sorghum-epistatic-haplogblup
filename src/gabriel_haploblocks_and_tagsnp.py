#!/usr/bin/env python3
"""Diploid EM Lewontin |D'| likelihood-profile Gabriel haplotype blocks and exact Tag-SNP set cover."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def estimate_two_locus_dprime_ci(
    g1: np.ndarray,
    g2: np.ndarray,
    max_em_iter: int = 60,
    tol: float = 1e-7,
) -> Tuple[float, float, float, float]:
    """Estimates two-locus |D'|, r^2, and 95% likelihood-profile CI (CI_low, CI_high) from diploid dosages."""
    valid = ~np.isnan(g1) & ~np.isnan(g2)
    a, b = g1[valid].astype(int), g2[valid].astype(int)
    n = len(a)
    if n < 20:
        return 0.0, 0.0, 0.0, 1.0

    counts = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            counts[i, j] = float(np.sum((a == i) & (b == j)))

    n_AB_f = 2.0 * counts[2, 2] + counts[2, 1] + counts[1, 2]
    n_Ab_f = 2.0 * counts[2, 0] + counts[2, 1] + counts[1, 0]
    n_aB_f = 2.0 * counts[0, 2] + counts[0, 1] + counts[1, 2]
    n_ab_f = 2.0 * counts[0, 0] + counts[0, 1] + counts[1, 0]
    n_dh = counts[1, 1]
    two_n = 2.0 * n

    p_AB, p_Ab, p_aB, p_ab = 0.25, 0.25, 0.25, 0.25
    for _ in range(max_em_iter):
        cis, trans = p_AB * p_ab, p_Ab * p_aB
        w_cis = cis / max(cis + trans, 1e-15)
        new_AB = (n_AB_f + n_dh * w_cis) / two_n
        new_ab = (n_ab_f + n_dh * w_cis) / two_n
        new_Ab = (n_Ab_f + n_dh * (1.0 - w_cis)) / two_n
        new_aB = (n_aB_f + n_dh * (1.0 - w_cis)) / two_n
        if max(abs(new_AB - p_AB), abs(new_Ab - p_Ab)) < tol:
            p_AB, p_Ab, p_aB, p_ab = new_AB, new_Ab, new_aB, new_ab
            break
        p_AB, p_Ab, p_aB, p_ab = new_AB, new_Ab, new_aB, new_ab

    pA = np.clip(p_AB + p_Ab, 1e-6, 1.0 - 1e-6)
    pB = np.clip(p_AB + p_aB, 1e-6, 1.0 - 1e-6)
    D = p_AB - pA * pB
    D_max_pos = min(pA * (1.0 - pB), (1.0 - pA) * pB)
    D_max_neg = min(pA * pB, (1.0 - pA) * (1.0 - pB))
    D_denom = D_max_pos if D >= 0 else D_max_neg
    d_prime = float(np.clip(abs(D) / max(D_denom, 1e-12), 0.0, 1.0))
    r2 = float(np.clip((D ** 2) / max(pA * (1.0 - pA) * pB * (1.0 - pB), 1e-12), 0.0, 1.0))

    grid = np.linspace(0.0, 1.0, 101)
    sign_d = 1.0 if D >= 0 else -1.0
    d_scale = D_max_pos if sign_d > 0 else D_max_neg
    loglik = np.full_like(grid, -1e12)
    eps = 1e-12
    for idx, dp in enumerate(grid):
        dv = sign_d * dp * d_scale
        f_AB = np.clip(pA * pB + dv, eps, 1.0)
        f_Ab = np.clip(pA * (1.0 - pB) - dv, eps, 1.0)
        f_aB = np.clip((1.0 - pA) * pB - dv, eps, 1.0)
        f_ab = np.clip((1.0 - pA) * (1.0 - pB) + dv, eps, 1.0)
        s = f_AB + f_Ab + f_aB + f_ab
        f_AB, f_Ab, f_aB, f_ab = f_AB / s, f_Ab / s, f_aB / s, f_ab / s
        loglik[idx] = (
            n_AB_f * np.log(f_AB)
            + n_Ab_f * np.log(f_Ab)
            + n_aB_f * np.log(f_aB)
            + n_ab_f * np.log(f_ab)
            + n_dh * np.log(max(2.0 * (f_AB * f_ab + f_Ab * f_aB), eps))
        )

    post = np.exp(loglik - np.max(loglik))
    post /= np.sum(post)
    cdf = np.cumsum(post)
    return d_prime, r2, float(grid[np.searchsorted(cdf, 0.025)]), float(grid[min(np.searchsorted(cdf, 0.975), 100)])


def compute_haplotype_diversity_metrics(freqs: Sequence[float]) -> Dict[str, float]:
    p = np.asarray(freqs, dtype=float)
    p = p[p > 0]
    if len(p) <= 1:
        return {"He": 0.0, "PIC": 0.0, "Shannon_H": 0.0}
    p = p / np.sum(p)
    sum_p2 = float(np.sum(p ** 2))
    p2 = p ** 2
    sum_cross = float(np.sum(p2) ** 2 - np.sum(p2 ** 2))
    return {"He": 1.0 - sum_p2, "PIC": 1.0 - sum_p2 - sum_cross, "Shannon_H": float(-np.sum(p * np.log(p)))}


def solve_exact_minimum_tag_snps(haplotypes: Sequence[str]) -> List[int]:
    """Exact minimum-cardinality set-cover search over m_b constituent SNPs."""
    unique_haps = list(dict.fromkeys(haplotypes))
    k = len(unique_haps)
    if k <= 1:
        return [0]
    m = len(unique_haps[0])
    for r in range(1, m + 1):
        for comb in combinations(range(m), r):
            if len({"".join(h[idx] for idx in comb) for h in unique_haps}) == k:
                return list(comb)
    return list(range(m))


def partition_chromosome_gabriel_blocks(
    chr_dosage: np.ndarray,
    positions_bp: np.ndarray,
    snp_ids: Sequence[str],
    chr_name: str,
    max_window_bp: int = 1_000_000,
    max_snps_per_block: int = 8,
    min_common_freq: float = 0.02,
    min_carriers: int = 15,
) -> List[Dict[str, object]]:
    m = len(positions_bp)
    pair_status: Dict[Tuple[int, int], str] = {}
    for i in range(m):
        for j in range(i + 1, m):
            if positions_bp[j] - positions_bp[i] > max_window_bp:
                break
            _, _, ci_l, ci_h = estimate_two_locus_dprime_ci(chr_dosage[:, i], chr_dosage[:, j])
            if ci_h >= 0.98 and ci_l >= 0.70:
                pair_status[(i, j)] = "strong"
            elif ci_h < 0.90:
                pair_status[(i, j)] = "recomb"
            else:
                pair_status[(i, j)] = "uninformative"

    candidates = []
    for i in range(m):
        for j in range(i + 1, min(i + max_snps_per_block, m)):
            span_bp = int(positions_bp[j] - positions_bp[i])
            if span_bp > max_window_bp:
                break
            if pair_status.get((i, j)) != "strong":
                continue
            n_markers = j - i + 1
            if n_markers == 2 and span_bp > 500_000:
                continue
            strong_cnt, info_cnt = 0, 0
            for a in range(i, j + 1):
                for b in range(a + 1, j + 1):
                    st = pair_status.get((a, b), "uninformative")
                    if st in ("strong", "recomb"):
                        info_cnt += 1
                        if st == "strong":
                            strong_cnt += 1
            req = 1.0 if n_markers == 2 else (0.80 if n_markers == 3 else 0.95)
            if (strong_cnt / max(info_cnt, 1)) >= req:
                candidates.append((n_markers, span_bp, i, j))

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    occupied = np.zeros(m, dtype=bool)
    selected = []
    for _, _, i, j in candidates:
        if not occupied[i : j + 1].any():
            occupied[i : j + 1] = True
            selected.append((i, j))
    selected.sort(key=lambda x: x[0])

    blocks = []
    for b_idx, (i, j) in enumerate(selected, start=1):
        sub = np.round(np.nan_to_num(chr_dosage[:, i : j + 1], nan=0.0)).astype(int)
        hom_mask = np.all((sub == 0) | (sub == 2), axis=1)
        hom_strings = ["".join("1" if v == 2 else "0" for v in row) for row in sub[hom_mask]]
        s_counts = pd.Series(hom_strings).value_counts()
        n_hom = max(len(hom_strings), 1)
        eff_min = min(min_carriers, max(2, int(0.02 * n_hom)))
        common = s_counts[(s_counts / n_hom >= min_common_freq) & (s_counts >= eff_min)]
        if len(common) < 2 and len(s_counts) >= 2:
            common = s_counts.iloc[:2]
        common_haps = list(common.index)
        common_freqs = (common / n_hom).to_numpy(dtype=float)
        div = compute_haplotype_diversity_metrics(common_freqs)
        tag_rel = solve_exact_minimum_tag_snps(common_haps)
        block_snps = [snp_ids[k] for k in range(i, j + 1)]
        blocks.append({
            "Block_ID": f"HB_{chr_name}_{b_idx:03d}",
            "Chr": chr_name,
            "Start_bp": int(positions_bp[i]),
            "End_bp": int(positions_bp[j]),
            "Span_kb": float((positions_bp[j] - positions_bp[i]) / 1000.0),
            "SNP_Indices": list(range(i, j + 1)),
            "SNPs": len(block_snps),
            "Common_Haplotypes": common_haps,
            "Common_Frequencies": common_freqs.tolist(),
            "Tag_SNPs": [block_snps[k] for k in tag_rel],
            "Tag_SNP_Count": len(tag_rel),
            **div,
        })
    return blocks
