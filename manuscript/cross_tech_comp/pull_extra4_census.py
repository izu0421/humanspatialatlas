#!/usr/bin/env python3
"""
Pull uncapped, donor-stratified primary adult droplet scRNA references from CELLxGENE Census
for the 4 additional HSA organs with Xenium 5K + Visium HD cell-segmented coverage:
  Pancreas, Lymphoid (lymph node/tonsil/spleen), Bone_marrow, Ovary.
Zero cell-type capping: up to 25 donors x 1,500 uniformly random cells per donor.
"""
from __future__ import annotations

import time
from pathlib import Path

import cellxgene_census
import numpy as np
import pandas as pd
import scipy.sparse as sp

OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/hca_organs")
OUT.mkdir(parents=True, exist_ok=True)
VER = "2025-11-08"

EXTRA_SPECS = {
    "Pancreas":    "tissue_general == 'pancreas'",
    "Lymphoid":    "tissue_general in ['lymph node', 'spleen', 'tonsil', 'immune system']",
    "Bone_marrow": "tissue_general == 'bone marrow'",
    "Ovary":       "tissue_general == 'ovary'",
}

rng = np.random.default_rng(42)
t0 = time.time()

with cellxgene_census.open_soma(census_version=VER) as census:
    for org, tfilter in EXTRA_SPECS.items():
        out_p = OUT / f"{org.lower()}_hca.h5ad"
        if out_p.exists() and out_p.stat().st_size > 5_000_000:
            print(f"[{org}] Already exists, skipping.", flush=True)
            continue

        obs_df = cellxgene_census.get_obs(
            census,
            organism="Homo sapiens",
            value_filter=f"is_primary_data == True and suspension_type == 'cell' and {tfilter}",
            column_names=[
                "soma_joinid", "cell_type", "disease", "tissue", "tissue_general",
                "donor_id", "dataset_id", "assay", "suspension_type", "raw_sum",
            ],
        )
        # Keep 10x droplet assays and normal/healthy where >= 5,000 normal cells exist
        obs_df = obs_df[obs_df["assay"].astype(str).str.startswith("10x") & (obs_df["raw_sum"] >= 500)].copy()
        norm = obs_df[obs_df["disease"].astype(str).str.lower().isin(["normal", "healthy"])]
        sub = norm if len(norm) >= 5000 else obs_df
        print(f"\n[{org}] Eligible 10x primary cells: {len(sub):,} across {sub['donor_id'].nunique()} donors", flush=True)

        dc = sub.groupby("donor_id").size()
        elig = dc[dc >= 300].index.to_numpy()
        if len(elig) == 0:
            elig = dc[dc >= 100].index.to_numpy()
        chosen = rng.choice(elig, size=min(25, len(elig)), replace=False)

        take_ids = []
        for _, g in sub[sub["donor_id"].isin(chosen)].groupby("donor_id"):
            ids = g["soma_joinid"].to_numpy()
            if len(ids) > 1500:
                ids = rng.choice(ids, size=1500, replace=False)
            take_ids.append(ids)
        take_ids = np.sort(np.concatenate(take_ids))
        print(f"   Sampling {len(take_ids):,} UNIFORMLY RANDOM cells across {len(chosen)} donors...", flush=True)

        adata = cellxgene_census.get_anndata(
            census,
            organism="Homo sapiens",
            obs_coords=take_ids,
            obs_column_names=["cell_type", "disease", "tissue", "tissue_general", "donor_id", "dataset_id", "assay", "suspension_type"],
            var_column_names=["feature_id", "feature_name"],
        )
        adata.var_names = adata.var["feature_name"].astype(str).to_numpy()
        adata = adata[:, ~adata.var_names.duplicated()].copy()
        adata.X = sp.csr_matrix(adata.X)
        adata = adata[:, np.asarray(adata.X.sum(0)).ravel() > 0].copy()
        for col in adata.obs.columns:
            adata.obs[col] = adata.obs[col].astype(str)
        adata.obs_names = [f"{org.lower()}_hca_{i}" for i in range(adata.n_obs)]
        adata.write_h5ad(out_p, compression="lzf")
        print(f"   Saved {out_p.name}: {adata.shape}, {adata.obs['cell_type'].nunique()} types ({time.time()-t0:.0f}s)", flush=True)
        print(f"   Top 6: {adata.obs['cell_type'].value_counts().head(6).to_dict()}", flush=True)

print("DONE pulling 4 extra organ references.", flush=True)
