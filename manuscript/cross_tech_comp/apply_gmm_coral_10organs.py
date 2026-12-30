#!/usr/bin/env python3
"""
Apply soft-GMM local mean/std alignment (GMM-CORAL, K=25) in 10-D ZINB scVI space
across all 10 organs, recompute k-NN + UMAP + 15-NN HCA label transfer, and save to
per_organ_zinb_coral/ for downstream Milo edgeR and Extended Data Figs 14 & 15.
"""
from __future__ import annotations

import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

BASE = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp")
IN_DIR = BASE / "per_organ_zinb"
OUT_DIR = BASE / "per_organ_zinb_coral"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORGANS = ["Intestine", "Lung", "Kidney", "Breast", "Skin", "Brain", "Lymphoid", "Bone_marrow", "Ovary", "Pancreas"]

t_all = time.time()
summary = []

for org in ORGANS:
    t0 = time.time()
    ad_b = ad.read_h5ad(IN_DIR / f"{org.lower()}_scvi_latent.h5ad")
    Z_base = ad_b.obsm["X_scVI"].astype(np.float64).copy()
    plats = ad_b.obs["platform"].astype(str).to_numpy()
    is_hca = (ad_b.obs["modality"] != "HSA Spatial").to_numpy()
    hca_plat = str(ad_b.obs.loc[is_hca, "platform"].iloc[0])

    gmm = GaussianMixture(n_components=25, covariance_type="diag", random_state=0, max_iter=150)
    gmm.fit(Z_base)
    resp = gmm.predict_proba(Z_base)

    Z_corr = Z_base.copy()
    eps = 1e-4
    R_r = resp[is_hca]
    for plat in sorted(np.unique(plats)):
        if plat == hca_plat:
            continue
        q_mask = plats == plat
        Z_q = Z_base[q_mask]
        R_q = resp[q_mask]
        Z_q_new = np.zeros_like(Z_q)
        for k in range(resp.shape[1]):
            wr, wq = R_r[:, k], R_q[:, k]
            nr, nq = wr.sum(), wq.sum()
            if nr >= 20.0 and nq >= 20.0:
                mu_r = (wr[:, None] * Z_base[is_hca]).sum(axis=0) / nr
                mu_q = (wq[:, None] * Z_q).sum(axis=0) / nq
                sd_r = np.sqrt(((wr[:, None] * (Z_base[is_hca] - mu_r) ** 2).sum(axis=0) / nr) + eps)
                sd_q = np.sqrt(((wq[:, None] * (Z_q - mu_q) ** 2).sum(axis=0) / nq) + eps)
                scale = np.clip(sd_r / sd_q, 0.5, 2.0)
                Z_q_new += wq[:, None] * ((Z_q - mu_q) * scale + mu_r)
            else:
                Z_q_new += wq[:, None] * Z_q
        Z_corr[q_mask] = Z_q_new

    Z_corr = Z_corr.astype(np.float32)

    # Recompute 15-NN HCA label transfer & HCA mixing fraction in aligned space
    hca_idx = np.where(is_hca)[0]
    hca_labels = ad_b.obs["orig_ct"].astype(str).to_numpy()[hca_idx]
    nn_h = NearestNeighbors(n_neighbors=15, metric="euclidean", n_jobs=8).fit(Z_corr[hca_idx])
    _, idxh = nn_h.kneighbors(Z_corr)
    transferred = []
    conf = np.zeros(len(Z_corr), dtype=np.float32)
    for i in range(len(Z_corr)):
        if is_hca[i]:
            transferred.append(ad_b.obs["orig_ct"].iloc[i])
            conf[i] = 1.0
        else:
            u, c = np.unique(hca_labels[idxh[i]], return_counts=True)
            j = int(np.argmax(c))
            transferred.append(str(u[j]))
            conf[i] = float(c[j]) / 15.0

    nn_all = NearestNeighbors(n_neighbors=31, metric="euclidean", n_jobs=8).fit(Z_corr)
    _, idxa = nn_all.kneighbors(Z_corr)
    hf_before = ad_b.obs["hca_nn_frac"].to_numpy()
    hf_after = is_hca[idxa[:, 1:]].mean(axis=1).astype(np.float32)

    ad_out = ad_b.copy()
    ad_out.obsm["X_scVI"] = Z_corr
    ad_out.obs["cell_type_scvi"] = transferred
    ad_out.obs["transfer_conf"] = conf
    ad_out.obs["hca_nn_frac"] = hf_after

    sc.pp.neighbors(ad_out, use_rep="X_scVI", n_neighbors=30, random_state=0)
    sc.tl.umap(ad_out, min_dist=0.35, random_state=0)

    ad_out.write_h5ad(OUT_DIR / f"{org.lower()}_scvi_latent.h5ad", compression="lzf")
    u_df = ad_out.obs.copy()
    u_df["umap1"] = ad_out.obsm["X_umap"][:, 0].astype(np.float32)
    u_df["umap2"] = ad_out.obsm["X_umap"][:, 1].astype(np.float32)
    u_df.to_parquet(OUT_DIR / f"{org.lower()}_scvi_umap.parquet", index=False)

    m_bef = float((hf_before[~is_hca] >= 0.20).mean() * 100)
    m_aft = float((hf_after[~is_hca] >= 0.20).mean() * 100)
    summary.append({"organ": org, "mix20_before": round(m_bef, 1), "mix20_after": round(m_aft, 1), "med_after": round(float(np.median(hf_after[~is_hca])), 2)})
    print(f"  [{org:11s}] Spatial>=20%HCA: {m_bef:5.1f}% -> {m_aft:5.1f}% (med={np.median(hf_after[~is_hca]):.2f}) | {time.time()-t0:.0f}s", flush=True)

pd.DataFrame(summary).to_csv(OUT_DIR / "gmm_coral_mixing_summary.csv", index=False)
print(f"\nALL 10 ORGANS GMM-CORAL ALIGNED in {time.time()-t_all:.0f}s!", flush=True)
