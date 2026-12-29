#!/usr/bin/env python3
"""
Run Milo differential abundance (pertpy.tl.Milo, Dann et al. Nat Biotechnol 2022)
directly on the scVI pan-atlas latent k-NN graph comparing HSA Spatial vs Droplet scRNA!
Saves neighbourhood coordinates, sizes, logFC, SpatialFDR, and dominant lineage -> milo_nhoods.csv
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc

OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp")

ad_lat = ad.read_h5ad(OUT / "panatlas_scvi_latent.h5ad")
# Ensure clean categorical columns for Milo design (~ modality)
ad_lat.obs["modality"] = pd.Categorical(
    ad_lat.obs["modality"].astype(str),
    categories=["Droplet scRNA", "HSA Spatial"],  # reference = Droplet scRNA -> positive logFC = Spatial higher!
)
ad_lat.obs["sample_id"] = ad_lat.obs["sample_id"].astype(str)

# Ensure every sample key maps 1-to-1 to a single (modality, organ) pair
base_rep = (
    ad_lat.obs["modality"].astype(str)
    + "__"
    + ad_lat.obs["organ"].astype(str)
    + "__"
    + ad_lat.obs["sample_id"].astype(str)
)
ad_lat.obs["base_rep"] = base_rep

# Pool tiny (<100-cell) replicates into balanced ~300-cell organ-stratified replicates
vc_s = ad_lat.obs["base_rep"].value_counts()
small_s = set(vc_s[vc_s < 100].index)
rep_id = ad_lat.obs["base_rep"].copy()
for (mod, org), grp in ad_lat.obs[ad_lat.obs["base_rep"].isin(small_s)].groupby(["modality", "organ"], observed=True):
    n_bins = max(1, len(grp) // 300)
    uniq_s = sorted(grp["base_rep"].unique())
    s_to_bin = {s: f"{mod[:2]}_{org}_rep{i % n_bins}" for i, s in enumerate(uniq_s)}
    rep_id.loc[grp.index] = grp["base_rep"].map(s_to_bin)
ad_lat.obs["milo_rep"] = rep_id.astype(str)

# Build k-NN graph on scVI latent space (k=30 for crisp Milo neighbourhoods)
print(f"Building scVI k-NN graph on {ad_lat.n_obs:,} cells ({ad_lat.obs['milo_rep'].nunique()} balanced replicates)...")
sc.pp.neighbors(ad_lat, use_rep="X_scVI", n_neighbors=30, random_state=0)

milo = pt.tl.Milo()
mdata = milo.load(ad_lat)
milo.make_nhoods(mdata["rna"], prop=0.02, seed=0)  # ~1,200 overlapping neighbourhoods
mdata = milo.count_nhoods(mdata, sample_col="milo_rep")
milo.da_nhoods(mdata, design="~ organ + modality", solver="edger")
milo.annotate_nhoods(mdata, anno_col="lineage")

# Extract neighbourhood UMAP centroids, sizes, logFC, SpatialFDR, and lineage
nh_mat = mdata["rna"].obsm["nhoods"].tocsc()  # (n_cells, n_nhoods)
umap_xy = mdata["rna"].obsm["X_umap"]
nh_obs = mdata["milo"].var.copy()  # in pertpy Milo, nhoods are stored in mdata['milo'].var!

# Verify orientation: n_nhoods matches nh_mat.shape[1]
if len(nh_obs) != nh_mat.shape[1]:
    nh_obs = mdata["milo"].obs.copy()

n_nh = nh_mat.shape[1]
ux = np.zeros(n_nh, dtype=float)
uy = np.zeros(n_nh, dtype=float)
nsz = np.zeros(n_nh, dtype=int)
for j in range(n_nh):
    idx = nh_mat.indices[nh_mat.indptr[j]:nh_mat.indptr[j + 1]]
    nsz[j] = len(idx)
    if len(idx):
        ux[j] = float(np.median(umap_xy[idx, 0]))
        uy[j] = float(np.median(umap_xy[idx, 1]))

nh_obs["umap1"] = ux
nh_obs["umap2"] = uy
nh_obs["nhood_size"] = nsz
nh_obs.to_csv(OUT / "milo_nhoods.csv", index=False)

fdr_col = "SpatialFDR" if "SpatialFDR" in nh_obs.columns else ("FDR" if "FDR" in nh_obs.columns else "PValue")
sig = nh_obs[nh_obs[fdr_col] < 0.05]
print(f"Saved milo_nhoods.csv ({len(nh_obs)} neighbourhoods; {len(sig)} significant at {fdr_col} < 0.05)")
print("Milo logFC summary by lineage (Spatial vs Droplet scRNA):")
lcol = "nhood_annotation" if "nhood_annotation" in nh_obs.columns else None
if lcol:
    print(nh_obs.groupby(lcol)["logFC"].agg(["count", "median"]).sort_values("median", ascending=False).round(2).to_string())
