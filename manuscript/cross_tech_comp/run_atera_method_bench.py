#!/usr/bin/env python3
"""
Head-to-head Dual Benchmark on Real Human Atera Whole-Transcriptome Single-Cell Sections
(5 HCA-matched sections x 3 disjoint 3,000-cell tissue patches = 15 patches across 4 organs:
Colon/Intestine, Breast [FFPE + FF], Kidney, Brain Hippocampus).

Compares:
  1. Raw measured Atera
  2. Ours Step 1 (HCA shared-gene SVD + cosine 25-NN) & Step 2 (+ EB Adaptive Blend)
  3. SpaGE (Principal Vector Alignment + cosine k-NN) & (+ EB Adaptive Blend)
  4. Tangram (PyTorch optimal cosine mapping on H100) & (+ EB Adaptive Blend)
  5. PASTA (Pathway + spatial neighborhood regularized mapping on H100) & (+ EB Adaptive Blend)

Evaluates BOTH:
  - Benchmark A (Functional Biology): CellPhoneDB v5 SpatialDM AUROC vs decoys
    (overall, <5% sparse pairs, >20% abundant pairs) + wall-clock runtime/patch
  - Benchmark B (Real Full-Depth Atera Ground Truth):
      (i)  20% Held-out LR gene masking -> cell-level Spearman rho & held-out SpatialDM AUROC
      (ii) 10% UMI binomial downsampling -> SpatialDM AUROC + Spearman rho vs TRUE full-depth Atera SpatialDM scores!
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

OUT_DIR = R.OUT_DIR / "atera_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

ATERA_SECTIONS = [
    ("Intestine", "Colon_CRC_FF",
     "/data/yzy21/yy/space_agent/hsa/standardised/10x_Datasets_10xgenomics_com_datasets_atera_wta_ff_human_crc_Atera_v1_WTA_S4B_Colorectal_Cancer_FF_3788809a.h5ad"),
    ("Breast", "Breast_FFPE",
     "/data/yzy21/yy/space_agent/hsa/standardised/10x_Datasets_10xgenomics_com_datasets_atera_wta_ffpe_human_breast_cancer_WTA_Preview_FFPE_Breast_Cancer_ccadc58f.h5ad"),
    ("Breast", "Breast_FF",
     "/data/yzy21/yy/space_agent/hsa/standardised/10x_Datasets_10xgenomics_com_samples_atera_1_1_1_Atera_v1_WTA_S4C_Breast_Cancer_FF_Atera_v1_WTA_S4C_Breast_Can_01f4cfdd.h5ad"),
    ("Kidney", "Kidney_ND_FFPE",
     "/data/yzy21/yy/space_agent/hsa/standardised/10x_Datasets_10xgenomics_com_datasets_atera_wta_ffpe_human_nd_kidney_Atera_v1_WTA_Kidney_non_diseased_FFPE_56a883d8.h5ad"),
    ("Brain", "Brain_Hipp_FF",
     "/data/yzy21/yy/space_agent/hsa/standardised/10x_Datasets_10xgenomics_com_samples_atera_1_1_1_Atera_v1_WTA_S4A_Brain_Hippocampus_ND_FF_Atera_v1_WTA_S4A_Bra_17651748.h5ad"),
]


def pick_disjoint_patches(xy: np.ndarray, n_patches: int = 3, patch_size: int = 3000) -> list[np.ndarray]:
    """Pick 3 spatially distinct contiguous 3,000-cell tissue patches (center, 25th-pct, 75th-pct along x)."""
    qx = np.quantile(xy[:, 0], [0.25, 0.50, 0.75])
    qy = np.quantile(xy[:, 1], [0.40, 0.50, 0.60])
    patches = []
    used = np.zeros(len(xy), dtype=bool)
    for cx, cy in zip(qx, qy):
        avail = np.where(~used)[0]
        if len(avail) < patch_size:
            break
        d2 = (xy[avail, 0] - cx) ** 2 + (xy[avail, 1] - cy) ** 2
        sel = avail[np.argsort(d2)[:patch_size]]
        used[sel] = True
        patches.append(sel)
    return patches


def main():
    print(f"Running Atera WTA Dual Benchmark on {DEVICE} ...", flush=True)
    pu = pd.read_csv(R.LR / "pair_universe.csv")
    pu = pu[pu["token_status"] == "ok"].drop_duplicates(["gene_a", "gene_b"]).reset_index(drop=True)
    lr_genes_all = sorted(set(pu["gene_a"]) | set(pu["gene_b"]))
    lr_gene_set = set(lr_genes_all)

    hca_cache = {}
    rows = []

    for org, sname, spath in ATERA_SECTIONS:
        if not os.path.exists(spath):
            continue
        rng = np.random.default_rng(42)
        if org not in hca_cache:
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
            hca_lr = [g for g in lr_genes_all if g in hca_genes]
            hca_g2i = {g: i for i, g in enumerate(hca_lr)}
            X_hca_lr = np.log1p(ad_hca[:, hca_lr].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4)
            Xh_all = ad_hca.X
            mu_g = np.asarray(Xh_all.mean(axis=0)).ravel()
            sq_g = np.asarray(Xh_all.power(2).mean(axis=0)).ravel()
            top_hvg = set(hca_genes[np.argsort(sq_g - mu_g**2)[-1500:]])
            pu_hca = pu[pu["gene_a"].isin(hca_g2i) & pu["gene_b"].isin(hca_g2i)].reset_index(drop=True)
            ia_all = np.array([hca_g2i[g] for g in pu_hca["gene_a"]], dtype=np.int32)
            ib_all = np.array([hca_g2i[g] for g in pu_hca["gene_b"]], dtype=np.int32)
            y_all = pu_hca["label"].to_numpy().astype(np.int8)
            hca_cache[org] = (ad_hca, lib_hca, hca_genes, hca_lr, hca_g2i, X_hca_lr, top_hvg, ia_all, ib_all, y_all)

        ad_hca, lib_hca, hca_genes, hca_lr, hca_g2i, X_hca_lr, top_hvg, ia_all, ib_all, y_all = hca_cache[org]

        # Read Atera section once, then extract 3 disjoint 3,000-cell patches
        a_full = ad.read_h5ad(spath)
        xy_full = R.get_spatial_coords(a_full)
        if xy_full is None:
            continue
        patches = pick_disjoint_patches(xy_full, n_patches=3, patch_size=3000)

        for p_idx, sel in enumerate(patches):
            t_sec = time.time()
            patch_id = f"{sname}_p{p_idx+1}"
            a = a_full[sel].copy()
            xy = xy_full[sel]
            X_cnt = R.ensure_counts_csr(a.layers["counts"] if "counts" in a.layers else (a.raw.X if (a.raw is not None and a.raw.shape == a.shape) else a.X))
            if "feature_name" in a.var.columns and str(a.var_names[0]).startswith("ENSG"):
                a.var_names = a.var["feature_name"].astype(str).to_numpy()
            a.var_names = pd.Index(a.var_names.astype(str))
            dup = a.var_names.duplicated()
            if dup.any():
                X_cnt = X_cnt[:, ~dup]; a = a[:, ~dup]
            g2i = {g: i for i, g in enumerate(a.var_names)}
            lib_s = np.asarray(X_cnt.sum(axis=1)).ravel().astype(np.float32) + 1e-6

            # Full-depth measured LR matrix (REAL GROUND TRUTH!)
            meas_cols = [i for i, g in enumerate(hca_lr) if g in g2i]
            meas_sp_idx = [g2i[hca_lr[i]] for i in meas_cols]
            X_meas_cnt = np.zeros((a.n_obs, len(hca_lr)), dtype=np.float32)
            X_meas_cnt[:, meas_cols] = X_cnt[:, meas_sp_idx].toarray().astype(np.float32)
            X_meas = np.nan_to_num(np.log1p(X_meas_cnt / lib_s[:, None] * 1e4))
            p_det = (X_meas > 0).mean(axis=0)
            W = R.build_W(xy, k=15)

            # Hold out 20% of expressed LR genes (p_det >= 0.02)
            expr_lr_idx = np.where(p_det >= 0.02)[0]
            if len(expr_lr_idx) < 30:
                expr_lr_idx = np.where(p_det > 0)[0]
            held_idx = set(rng.choice(expr_lr_idx, size=min(len(expr_lr_idx), max(30, int(0.20 * len(expr_lr_idx)))), replace=False).tolist())
            held_genes = {hca_lr[i] for i in held_idx}
            mask_held_pairs = np.array([(ia in held_idx) or (ib in held_idx) for ia, ib in zip(ia_all, ib_all)])
            mask_sparse = np.minimum(p_det[ia_all], p_det[ib_all]) < 0.05
            mask_abund  = np.minimum(p_det[ia_all], p_det[ib_all]) >= 0.20

            # Shared training genes (STRICTLY EXCLUDING held_genes!)
            shared = sorted([g for g in top_hvg if (g in g2i) and (g not in held_genes)])
            lr_train = [g for g in hca_lr if (g in g2i) and (g not in held_genes) and (g not in shared)][:300]
            shared = sorted(set(shared) | set(lr_train))
            sp_sh_idx = [g2i[g] for g in shared]
            Xs_sh = np.nan_to_num(np.log1p(X_cnt[:, sp_sh_idx].toarray().astype(np.float32) / lib_s[:, None] * 1e4))
            Xh_sh = np.nan_to_num(np.log1p(ad_hca[:, shared].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4))

            u_tmp = TruncatedSVD(n_components=15, random_state=42).fit_transform(Xs_sh)
            sp_cl = MiniBatchKMeans(n_clusters=8, random_state=42, n_init=3).fit_predict(u_tmp)

            # 10% UMI binomial downsampling (simulating high-dropout spatial capture; full-depth Atera = ground truth!)
            X_ds_cnt = rng.binomial(np.round(X_meas_cnt).astype(np.int32), 0.10).astype(np.float32)
            lib_ds = np.maximum(lib_s * 0.10, 1.0)
            X_ds = np.nan_to_num(np.log1p(X_ds_cnt / lib_ds[:, None] * 1e4))
            p_ds = (X_ds > 0).mean(axis=0)

            # Also downsample shared genes to 10% for a clean downsampled-input imputation test?
            # Note: using full-depth shared genes tests pure LR dropout rescue; using 10%-ds LR counts tests denoising!
            auc_raw, sc_gt = SB.eval_spatialdm(X_meas, W, ia_all, ib_all, y_all)
            auc_raw_sp, _  = SB.eval_spatialdm(X_meas, W, ia_all, ib_all, y_all, mask_sparse)
            auc_raw_ab, _  = SB.eval_spatialdm(X_meas, W, ia_all, ib_all, y_all, mask_abund)
            auc_raw_hd, _  = SB.eval_spatialdm(X_meas, W, ia_all, ib_all, y_all, mask_held_pairs)
            auc_ds_raw, sc_ds_raw = SB.eval_spatialdm(X_ds, W, ia_all, ib_all, y_all)
            mk_gt = np.isfinite(sc_gt) & np.isfinite(sc_ds_raw)
            ds_gt_rho_raw = float(spearmanr(sc_gt[mk_gt], sc_ds_raw[mk_gt]).statistic) if mk_gt.sum() > 50 else np.nan

            rows.append({
                "organ": org, "patch_id": patch_id, "method": "Raw measured",
                "mode": "raw", "runtime_s": 0.0,
                "auc_all": auc_raw, "auc_sparse": auc_raw_sp, "auc_abund": auc_raw_ab,
                "auc_held": auc_raw_hd, "held_rho": np.nan,
                "auc_ds10": auc_ds_raw, "ds10_gt_rho": ds_gt_rho_raw,
            })

            engines = [
                ("Ours (SVD+kNN)", lambda: SB.run_ours_svd_knn(Xh_sh, Xs_sh, X_hca_lr)),
                ("SpaGE",          lambda: SB.run_spage(Xh_sh, Xs_sh, X_hca_lr)),
                ("Tangram",        lambda: SB.run_tangram_gpu(Xh_sh, Xs_sh, X_hca_lr, epochs=300)),
                ("PASTA",          lambda: SB.run_pasta_gpu(Xh_sh, Xs_sh, X_hca_lr, shared, lr_gene_set, xy, sp_cl, epochs=300)),
            ]

            for mname, fn in engines:
                t0 = time.time()
                try:
                    X_imp = fn()
                except Exception as e:
                    print(f"  ERR {mname} on {patch_id}: {e}", flush=True)
                    continue
                rt = time.time() - t0

                # Held-out gene-wise spatial Spearman rho against real full-depth Atera
                rhos = []
                for hi in held_idx:
                    xm_h, xi_h = X_meas[:, hi], X_imp[:, hi]
                    if xm_h.std() > 1e-6 and xi_h.std() > 1e-6:
                        rhos.append(spearmanr(xm_h, xi_h).statistic)
                med_rho = float(np.nanmedian(rhos)) if rhos else np.nan

                # 1) Pure 100% imputed
                auc_i_all, sc_i = SB.eval_spatialdm(X_imp, W, ia_all, ib_all, y_all)
                auc_i_sp, _     = SB.eval_spatialdm(X_imp, W, ia_all, ib_all, y_all, mask_sparse)
                auc_i_ab, _     = SB.eval_spatialdm(X_imp, W, ia_all, ib_all, y_all, mask_abund)
                auc_i_hd, _     = SB.eval_spatialdm(X_imp, W, ia_all, ib_all, y_all, mask_held_pairs)
                mk_i = np.isfinite(sc_gt) & np.isfinite(sc_i)
                ds_gt_rho_i = float(spearmanr(sc_gt[mk_i], sc_i[mk_i]).statistic) if mk_i.sum() > 50 else np.nan

                rows.append({
                    "organ": org, "patch_id": patch_id, "method": mname,
                    "mode": "100% imputed", "runtime_s": rt,
                    "auc_all": auc_i_all, "auc_sparse": auc_i_sp, "auc_abund": auc_i_ab,
                    "auc_held": auc_i_hd, "held_rho": med_rho,
                    "auc_ds10": auc_i_all, "ds10_gt_rho": ds_gt_rho_i,
                })

                # 2) Empirical-Bayes Adaptive Blended (w_g = p_g / (p_g + 0.05))
                Z_bl = SB.eb_blend(X_meas, X_imp, p_det, p0=0.05)
                auc_b_all, _ = SB.eval_spatialdm(Z_bl, W, ia_all, ib_all, y_all)
                auc_b_sp, _  = SB.eval_spatialdm(Z_bl, W, ia_all, ib_all, y_all, mask_sparse)
                auc_b_ab, _  = SB.eval_spatialdm(Z_bl, W, ia_all, ib_all, y_all, mask_abund)

                Z_bl_ds = SB.eb_blend(X_ds, X_imp, p_ds, p0=0.05)
                auc_b_ds, sc_b_ds = SB.eval_spatialdm(Z_bl_ds, W, ia_all, ib_all, y_all)
                mk_b = np.isfinite(sc_gt) & np.isfinite(sc_b_ds)
                ds_gt_rho_b = float(spearmanr(sc_gt[mk_b], sc_b_ds[mk_b]).statistic) if mk_b.sum() > 50 else np.nan

                rows.append({
                    "organ": org, "patch_id": patch_id, "method": f"{mname} + EB Blend",
                    "mode": "EB blended", "runtime_s": rt,
                    "auc_all": auc_b_all, "auc_sparse": auc_b_sp, "auc_abund": auc_b_ab,
                    "auc_held": auc_i_hd, "held_rho": med_rho,
                    "auc_ds10": auc_b_ds, "ds10_gt_rho": ds_gt_rho_b,
                })

            print(f"  [{org:9s} | {patch_id:16s}] done in {time.time()-t_sec:.1f}s (raw={auc_raw:.4f}, abund_n={int(mask_abund.sum())})", flush=True)

        del a_full

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "atera_method_benchmark.csv", index=False)
    print("\n================ ATERA WTA DUAL BENCHMARK SUMMARY (15 patches, 5 sections, 4 organs) ================")
    summ = res.groupby("method", sort=False).agg(
        n=("auc_all", "count"),
        med_auc_all=("auc_all", "median"),
        med_auc_sparse=("auc_sparse", "median"),
        med_auc_abund=("auc_abund", "median"),
        med_auc_held=("auc_held", "median"),
        med_held_rho=("held_rho", "median"),
        med_auc_ds10=("auc_ds10", "median"),
        med_ds10_gt_rho=("ds10_gt_rho", "median"),
        med_runtime_s=("runtime_s", "median"),
    ).reset_index()
    print(summ.to_string(index=False))
    summ.to_csv(OUT_DIR / "atera_method_summary.csv", index=False)

if __name__ == "__main__":
    main()
