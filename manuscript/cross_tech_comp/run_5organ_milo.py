#!/usr/bin/env python3
"""
Run Milo differential abundance (pertpy.tl.Milo, solver="edger", design="~ modality")
across all 5 scRNA organs in per_organ_4tech/ (ALL Xenium + Visium HD cells + Atera + HCA).
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc

OUT_DIR = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/per_organ_zinb")
ORGANS = ["Intestine", "Lung", "Skin", "Breast", "Kidney", "Brain", "Pancreas", "Lymphoid", "Bone_marrow", "Ovary"]

summary_rows = []
for org in ORGANS:
    h5_p = OUT_DIR / f"{org.lower()}_scvi_latent.h5ad"
    if not h5_p.exists():
        print(f"[{org}] Missing {h5_p}, skipping.", flush=True)
        continue
    print(f"\n=== Milo (edgeR) on {org} ===", flush=True)
    ad_lat = ad.read_h5ad(h5_p)
    hca_mod = [m for m in ad_lat.obs["modality"].unique() if m != "HSA Spatial"][0]
    ad_lat.obs["modality"] = pd.Categorical(
        ad_lat.obs["modality"].astype(str),
        categories=[hca_mod, "HSA Spatial"],  # ref = HCA droplet -> positive logFC = Spatial enriched!
    )
    ad_lat.obs["donor_id"] = ad_lat.obs["donor_id"].astype(str)

    sc.pp.neighbors(ad_lat, use_rep="X_scVI", n_neighbors=30, random_state=0)
    milo = pt.tl.Milo()
    mdata = milo.load(ad_lat)
    milo.make_nhoods(mdata["rna"], prop=0.03, seed=0)
    mdata = milo.count_nhoods(mdata, sample_col="donor_id")
    milo.da_nhoods(mdata, design="~ modality", solver="edger")
    milo.annotate_nhoods(mdata, anno_col="cell_type_scvi")

    nh_mat = mdata["rna"].obsm["nhoods"].tocsc()
    umap_xy = mdata["rna"].obsm["X_umap"]
    hca_nn = mdata["rna"].obs["hca_nn_frac"].to_numpy()
    is_sp = (mdata["rna"].obs["modality"] == "HSA Spatial").to_numpy()

    nh_obs = mdata["milo"].var.copy()
    if len(nh_obs) != nh_mat.shape[1]:
        nh_obs = mdata["milo"].obs.copy()

    n_nh = nh_mat.shape[1]
    ux = np.zeros(n_nh); uy = np.zeros(n_nh); nsz = np.zeros(n_nh, dtype=int)
    sp_frac = np.zeros(n_nh); mean_hca_nn = np.zeros(n_nh)
    for j in range(n_nh):
        idx = nh_mat.indices[nh_mat.indptr[j]:nh_mat.indptr[j + 1]]
        nsz[j] = len(idx)
        if len(idx):
            ux[j] = float(np.median(umap_xy[idx, 0]))
            uy[j] = float(np.median(umap_xy[idx, 1]))
            sp_frac[j] = float(is_sp[idx].mean())
            mean_hca_nn[j] = float(hca_nn[idx].mean())

    nh_obs["umap1"] = ux
    nh_obs["umap2"] = uy
    nh_obs["nhood_size"] = nsz
    nh_obs["spatial_frac"] = sp_frac
    nh_obs["mean_hca_nn_frac"] = mean_hca_nn
    nh_obs["organ"] = org
    nh_obs.to_csv(OUT_DIR / f"{org.lower()}_milo_nhoods.csv", index=False)

    fdr_col = "SpatialFDR" if "SpatialFDR" in nh_obs.columns else "FDR"
    sig = nh_obs[nh_obs[fdr_col] < 0.05]
    print(f"  {org}: {len(nh_obs)} nhoods, {len(sig)} sig (SpatialFDR<0.05)", flush=True)

    ct_sp = ad_lat.obs[ad_lat.obs["modality"] == "HSA Spatial"]["cell_type_scvi"].value_counts(normalize=True) * 100
    ct_dr = ad_lat.obs[ad_lat.obs["modality"] != "HSA Spatial"]["cell_type_scvi"].value_counts(normalize=True) * 100
    for ct, grp in nh_obs.groupby("nhood_annotation", observed=True):
        if len(grp) < 3:
            continue
        summary_rows.append({
            "organ": org,
            "cell_type": str(ct),
            "n_nhoods": int(len(grp)),
            "n_sig": int((grp[fdr_col] < 0.05).sum()),
            "median_logFC": float(grp["logFC"].median()),
            "pct_spatial": float(ct_sp.get(ct, 0.0)),
            "pct_hca": float(ct_dr.get(ct, 0.0)),
            "mean_spatial_frac": float(grp["spatial_frac"].mean()),
        })

res = pd.DataFrame(summary_rows)
res.to_csv(OUT_DIR / "per_organ_milo_summary.csv", index=False)
print("\n=== TOP SPATIAL vs HCA CELL TYPES PER ORGAN ===")
for org, g in res.groupby("organ"):
    g2 = g[g["cell_type"] != "unknown"]
    top_sp = g2.sort_values("median_logFC", ascending=False).head(4)
    top_dr = g2.sort_values("median_logFC", ascending=True).head(3)
    print(f"\n[{org}]")
    print("  Spatial higher:", [(r.cell_type, round(r.median_logFC, 2), f"{r.pct_spatial:.1f}% vs {r.pct_hca:.1f}%") for r in top_sp.itertuples()])
    print("  HCA higher:    ", [(r.cell_type, round(r.median_logFC, 2), f"{r.pct_spatial:.1f}% vs {r.pct_hca:.1f}%") for r in top_dr.itertuples()])
