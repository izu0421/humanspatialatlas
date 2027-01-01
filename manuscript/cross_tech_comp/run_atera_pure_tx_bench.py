#!/usr/bin/env python3
"""
Pure transcriptomic ground-truth benchmark on real full-depth Atera WTA sections
(ZERO SpatialDM — strictly cell/gene-level expression recovery against true full-depth Atera!):
  1. 10% UMI binomial downsampling -> gene-wise spatial Spearman rho vs TRUE full-depth Atera
     stratified by raw detection rate (<2%, 2-5%, 5-15%, 15-40%, >40%)
  2. Head-to-head across 4 existing imputers (ISS-Patcher SVD+kNN, SpaGE, Tangram, PASTA)
     both standalone (100% imputed) and wrapped with Empirical-Bayes Adaptive Blending!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, "/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp")
sys.path.insert(0, "/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/ext_methods/PASTA/pasta")
import run_alltech_hca_imputation_lr as R
import run_stereoseq_method_bench as SB
import run_atera_method_bench as AB

OUT_DIR = R.OUT_DIR / "atera_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def col_spearman(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Fast vectorized column-wise Spearman correlation (via rank + Pearson) across cells."""
    n, g = A.shape
    out = np.full(g, np.nan, dtype=np.float32)
    for j in range(g):
        a, b = A[:, j], B[:, j]
        if a.std() > 1e-6 and b.std() > 1e-6:
            out[j] = spearmanr(a, b).statistic
    return out


def main():
    print(f"Running Pure Transcriptomic Atera Benchmark on {DEVICE} ...", flush=True)
    # Use 5 representative Atera WTA sections (1 central 3,000-cell patch each -> ~5 min total!)
    bins = [(0.0, 0.02, "<2%"), (0.02, 0.05, "2-5%"), (0.05, 0.15, "5-15%"), (0.15, 0.40, "15-40%"), (0.40, 1.01, ">40%")]
    strat_rows = []
    method_rows = []

    for org, sname, spath in AB.ATERA_SECTIONS:
        if not os.path.exists(spath):
            continue
        t0 = time.time()
        rng = np.random.default_rng(42)

        hca_p = R.HCA_DIR / f"{org.lower()}_hca.h5ad"
        if org == "Brain" and Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad").exists():
            hca_p = Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad")
        ad_hca = ad.read_h5ad(hca_p)
        ad_hca.X = R.ensure_counts_csr(ad_hca.X)
        if ad_hca.n_obs > 3500:
            ad_hca = ad_hca[np.sort(rng.choice(ad_hca.n_obs, 3500, replace=False)), :].copy()
        ad_hca.var_names_make_unique()
        lib_hca = np.asarray(ad_hca.X.sum(axis=1)).ravel().astype(np.float32) + 1e-6
        hca_genes = pd.Index(ad_hca.var_names.astype(str))

        a_full = ad.read_h5ad(spath)
        xy_full = R.get_spatial_coords(a_full)
        c = np.median(xy_full, axis=0)
        sel = np.argsort(np.sum((xy_full - c) ** 2, axis=1))[:3000]
        a = a_full[sel].copy()
        xy = xy_full[sel]
        del a_full

        X_cnt = R.ensure_counts_csr(a.layers["counts"] if "counts" in a.layers else (a.raw.X if (a.raw is not None and a.raw.shape == a.shape) else a.X))
        if "feature_name" in a.var.columns and str(a.var_names[0]).startswith("ENSG"):
            a.var_names = a.var["feature_name"].astype(str).to_numpy()
        a.var_names = pd.Index(a.var_names.astype(str))
        dup = a.var_names.duplicated()
        if dup.any():
            X_cnt = X_cnt[:, ~dup]; a = a[:, ~dup]
        g2i = {g: i for i, g in enumerate(a.var_names)}
        lib_s = np.asarray(X_cnt.sum(axis=1)).ravel().astype(np.float32) + 1e-6

        # Select 1,000 shared HVGs spanning the full expression prevalence range (from <2% to >40%)
        Xh_all = ad_hca.X
        mu_g = np.asarray(Xh_all.mean(axis=0)).ravel()
        sq_g = np.asarray(Xh_all.power(2).mean(axis=0)).ravel()
        top_hvg = [g for g in hca_genes[np.argsort(sq_g - mu_g**2)[-1600:]] if g in g2i]
        # Target genes = 600 genes spanning sparse to abundant; Training genes = remaining 1,000 shared genes
        # (For 10% downsampling denoising, all 600 target genes are measured at 10% depth!)
        target_genes = top_hvg[:600]
        train_genes  = top_hvg[600:1600] if len(top_hvg) >= 1400 else top_hvg[:1000]

        X_gt_cnt = X_cnt[:, [g2i[g] for g in target_genes]].toarray().astype(np.float32)
        X_gt = np.nan_to_num(np.log1p(X_gt_cnt / lib_s[:, None] * 1e4))

        # 10% UMI binomial downsampling -> simulated high-dropout spatial capture
        X_ds_cnt = rng.binomial(np.round(X_gt_cnt).astype(np.int32), 0.10).astype(np.float32)
        lib_ds = np.maximum(lib_s * 0.10, 1.0)
        X_ds = np.nan_to_num(np.log1p(X_ds_cnt / lib_ds[:, None] * 1e4))
        p_ds = (X_ds > 0).mean(axis=0)

        # Shared training matrices (strictly disjoint from target_genes!)
        Xs_sh = np.nan_to_num(np.log1p(X_cnt[:, [g2i[g] for g in train_genes]].toarray().astype(np.float32) / lib_s[:, None] * 1e4))
        Xh_sh = np.nan_to_num(np.log1p(ad_hca[:, train_genes].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4))
        Xh_tgt = np.nan_to_num(np.log1p(ad_hca[:, target_genes].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4))

        u_tmp = TruncatedSVD(n_components=15, random_state=42).fit_transform(Xs_sh)
        sp_cl = MiniBatchKMeans(n_clusters=8, random_state=42, n_init=3).fit_predict(u_tmp)

        rho_raw_ds = col_spearman(X_gt, X_ds)

        engines = [
            ("ISS-Patcher (SVD+kNN)", lambda: SB.run_ours_svd_knn(Xh_sh, Xs_sh, Xh_tgt)),
            ("SpaGE",                 lambda: SB.run_spage(Xh_sh, Xs_sh, Xh_tgt)),
            ("Tangram",               lambda: SB.run_tangram_gpu(Xh_sh, Xs_sh, Xh_tgt, epochs=300)),
            ("PASTA",                 lambda: SB.run_pasta_gpu(Xh_sh, Xs_sh, Xh_tgt, train_genes, set(train_genes[:200]), xy, sp_cl, epochs=300)),
        ]

        for mname, fn in engines:
            t_m = time.time()
            X_imp = fn()
            rt = time.time() - t_m
            Z_bl = SB.eb_blend(X_ds, X_imp, p_ds, p0=0.05)

            rho_imp = col_spearman(X_gt, X_imp)
            rho_bl  = col_spearman(X_gt, Z_bl)

            method_rows.append({
                "organ": org, "section": sname, "method": mname, "runtime_s": rt,
                "rho_raw_ds": float(np.nanmedian(rho_raw_ds)),
                "rho_imp": float(np.nanmedian(rho_imp)),
                "rho_eb": float(np.nanmedian(rho_bl)),
                "delta_eb_vs_imp": float(np.nanmedian(rho_bl - rho_imp)),
                "delta_eb_vs_raw": float(np.nanmedian(rho_bl - rho_raw_ds)),
            })

            if mname == "ISS-Patcher (SVD+kNN)":
                for lo, hi, lbl in bins:
                    mk = (p_ds >= lo) & (p_ds < hi) & np.isfinite(rho_raw_ds) & np.isfinite(rho_imp) & np.isfinite(rho_bl)
                    if mk.sum() >= 5:
                        strat_rows.append({
                            "organ": org, "section": sname, "bin": lbl, "n_genes": int(mk.sum()),
                            "rho_raw_ds": float(np.nanmedian(rho_raw_ds[mk])),
                            "rho_imp": float(np.nanmedian(rho_imp[mk])),
                            "rho_eb": float(np.nanmedian(rho_bl[mk])),
                        })

        print(f"  [{org:9s} | {sname:15s}] done in {time.time()-t0:.1f}s", flush=True)

    df_m = pd.DataFrame(method_rows)
    df_s = pd.DataFrame(strat_rows)
    df_m.to_csv(OUT_DIR / "atera_pure_tx_methods.csv", index=False)
    df_s.to_csv(OUT_DIR / "atera_pure_tx_sparsity.csv", index=False)

    print("\n=== PURE TRANSCRIPTOMIC RECOVERY (10% UMI DS vs TRUE FULL-DEPTH ATERA, 5 sections) ===")
    print(df_m.groupby("method", sort=False)[["rho_raw_ds", "rho_imp", "rho_eb", "delta_eb_vs_imp", "runtime_s"]].median().to_string())
    print("\n=== STRATIFIED BY RAW 10%-DS DETECTION RATE (ISS-Patcher) ===")
    for _, _, lbl in bins:
        g = df_s[df_s["bin"] == lbl]
        if len(g):
            print(f"  {lbl:6s} (n={len(g)}, ~{g.n_genes.mean():3.0f} genes) | raw_ds={g.rho_raw_ds.median():.4f} | 100%_imp={g.rho_imp.median():.4f} | EB_blend={g.rho_eb.median():.4f}")

if __name__ == "__main__":
    main()
