# sorghum-epistatic-haplogblup

**Multi-Allelic Haplotype GWAS and Three-Kernel Epistatic Genomic Prediction in South Asian Dryland Sorghum**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-teal.svg)](environment.yml)

Open-source Python 3.11 statistical-genomics and quantitative-genetics software repository accompanying the *Communications Biology* manuscript:

> **Epistatic haplotype prediction informs selection for grain–fodder trade-offs in South Asian dryland sorghum**  
> Ephrem Habyarimana\*, Sai Krishna Polisetty, Shrusti Goud, Sunita Gorthy, Sonal Chavan, and Jieqin Li

## Overview of Implemented Quantitative-Genetics Pipeline

1. **Two-Stage Spatial & Precision-Weighted Multi-Environment Synthesis (`src/stage1_stage2_met_blues.py`)**
   - Stage-1 single-environment fixed-genotype profiled Restricted Maximum Likelihood (REML) supporting resolvable Alpha-Lattice, two-dimensional (2D) spatial partially replicated (*p*-rep), and Randomized Complete Block Design (RCBD) field layouts with Holm–Bonferroni Studentized conditional residual outlier screening ($|r_{\mathrm{student}}| \ge 3.5$, $P < 0.05$).
   - Stage-1 kernel-count scale harmonization converting 1,000-grain weight records (`E80_2025_VNMKVParbhan`) onto the 100-grain weight (`100GW`) basis ($\div 10$) without data loss across 18 environments.
   - Stage-2 Möhring & Piepho (2009) inverse-variance weighted Generalized Least Squares (GLS) synthesis propagating Stage-1 estimation error ($\mathrm{SE}_{ij}^2$) alongside random Genotype-by-Environment ($\sigma_{GE}^2$) variance.
2. **Three-Panel DArTseq Multi-Well Replicate QC & Hill–Weir LD Decay (`src/dartseq_qc_and_ld_decay.py`)**
   - Pairwise dosage concordance verification across multi-well technical and cross-panel (`2024R`, `2024PR`, `2026R_Set1`) replicates, inbred homozygosity filtering ($\le 35\%$ heterozygosity), Singular Value Decomposition (SVD) population structure (`PC1–PC5`), VanRaden Method-1 additive kinship ($\mathbf{G}_{\mathrm{SNP}}$), and finite-sample nonlinear physical Linkage Disequilibrium ($r^2$) decay curve fitting (Hill & Weir, 1988).
3. **Diploid EM Gabriel Haplotype-Block Partitioning & Exact Tag-SNP Set Cover (`src/gabriel_haploblocks_and_tagsnp.py`)**
   - Two-locus diploid Expectation–Maximization (EM) gametic frequency estimation and 101-point likelihood-profile 95% confidence intervals on Lewontin's $|D'|$ (Gabriel et al., 2002).
   - Multi-allelic diversity metrics (Nei's $H_e$, Botstein's $\mathrm{PIC}$, Shannon entropy $H'$) and exact minimum-cardinality subset set-cover optimization compressing 1,342 intra-block SNPs by **18.85%** into **1,089 minimal haplotype-tagging SNPs (Tag SNPs)** with zero entropy loss.
4. **Exact Spectral $Q + K$ Multi-Allelic Haplotype GWAS (`src/spectral_qk_multiallelic_gwas.py`)**
   - Kang et al. (2008) exact spectral REML variance-ratio ($\hat{\delta} = \hat{\sigma}_e^2 / \hat{\sigma}_g^2$) whitening, multi-allelic haplotype omnibus $F$-testing, network- and kinship-adjusted GLS allele substitution contrasts, paired constituent single-SNP significance comparisons ($\Delta[-\log_{10} P]$), and Benjamini–Hochberg False Discovery Rate ($q$) control.
5. **Three-Kernel Epistatic Cholesky REML & Out-of-Sample Cross-Validation (`src/multikernel_epistatic_reml_cv.py`)**
   - Orthogonalized multi-allelic haplotype block ($\mathbf{G}_{\mathrm{Hap}}$), unblocked euchromatic singleton ($\mathbf{G}_{\mathrm{Sing}}$), and trace-normalized Hadamard additive-by-additive epistatic ($\mathbf{G}_{\mathrm{Epi}} = \mathbf{G}_{\mathrm{Hap}} \circ \mathbf{G}_{\mathrm{Hap}}$) relationship matrices across Models `M1–M4`.
   - Exact Cholesky-factorized profiled REML (`L-BFGS-B` + `Nelder–Mead` polishing), non-nested $\Delta\mathrm{AIC}$, Self & Liang (1987) boundary-aware $0.5\chi_0^2 + 0.5\chi_1^2$ Likelihood-Ratio Testing ($H_0: \sigma_{\mathrm{Epi}}^2 = 0$ in `M4` vs. `M3`), individual Prediction Error Variance (PEV) reliabilities ($R_{\mathrm{rel},i}^2$), training-isolated 25-fold stratified cross-validation (800 runs), and forward across-cohort (`2024R/PR` $\rightarrow$ `2026R_Set1`) validation.
6. **Selection Indices & 800-DPI Figure Reproduction (`src/selection_indices_and_figures.py`)**
   - Standardized Model `M4` Dual-Purpose (`Net-3`, $I_{\mathrm{DP}}$) and cytoplasmic-male-sterility (CMS) Seed-Parent (`Net-4`, $I_{\mathrm{SP}}$) selection indices and deterministic verification/800-DPI figure reproduction directly from `Supplementary_Data_1.xlsx`.

## Installation

```bash
conda env create -f environment.yml
conda activate sorghum-haplogblup
# Or via pip in Python 3.11+:
pip install -r requirements.txt
```

## Quick Start & Reproducibility Verification

1. **End-to-end mathematical solver verification (no external files required):**
   ```bash
   python run_pipeline.py --mode synthetic-self-test --outdir results_selftest
   ```
2. **Deterministic empirical verification & 800-DPI figure reproduction from `Supplementary_Data_1.xlsx`:**
   ```bash
   python run_pipeline.py --mode reproduce-from-supplementary --workbook Supplementary_Data_1.xlsx --outdir results
   ```

## Step-by-Step Instructions to Publish on GitHub & Mint a Permanent Zenodo DOI

1. **Create a public GitHub repository** (e.g., `https://github.com/ehabyarimana/sorghum-epistatic-haplogblup`) without initializing an extra README or license.
2. **Link GitHub to Zenodo before creating your release:**
   - Sign in to [https://zenodo.org](https://zenodo.org) (using ORCID `0000-0003-2731-2744` or GitHub), navigate to **Account -> GitHub**, flip the toggle switch to **ON** next to `sorghum-epistatic-haplogblup`, and ensure the repository is public.
3. **Push this directory to GitHub:**
   ```bash
   unzip Sorghum_HaploGBLUP_GitHub_Zenodo_Repository.zip
   cd sorghum-epistatic-haplogblup
   git init -b main
   git add .
   git commit -m "Initial public release v1.0.0 for Communications Biology submission"
   git remote add origin https://github.com/ehabyarimana/sorghum-epistatic-haplogblup.git
   git push -u origin main
   ```
4. **Publish GitHub Release `v1.0.0` to trigger automatic Zenodo archiving:**
   - On GitHub, click **Releases -> Draft a new release**, create tag `v1.0.0`, title it `v1.0.0 — Communications Biology Submission Release`, and click **Publish release**.
   - Zenodo automatically reads `.zenodo.json` (populating all six authors, affiliations, ORCID, MIT license, and abstract) and mints a permanent DOI (`10.5281/zenodo.XXXXXXX`). Paste that minted DOI into the `[XXXXXXX]` placeholder in the manuscript `Code availability` section and `Reporting Summary`.

## License

Released under the open-source [MIT License](LICENSE).
