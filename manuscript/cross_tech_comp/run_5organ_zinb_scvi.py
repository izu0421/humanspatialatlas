#!/usr/bin/env python3
"""
Scale winning Config 2 (scVI ZINB, n_latent=10, LayerNorm, gene-batch, max_kl_weight=2.0,
strict shared genes, zero cell-type capping) across all 5 scRNA organs:
  Intestine, Lung, Skin, Breast, Kidney
Combining canonical HCA organ atlases + Xenium 5K + Visium HD (cell-segmented) + Atera WTA.
Saves {organ}_scvi_latent.h5ad and {organ}_scvi_umap.parquet to per_organ_zinb/.
"""
from __future__ import annotations

import argparse
import glob
import os
import sqlite3
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scvi
import torch
from sklearn.neighbors import NearestNeighbors

torch.set_float32_matmul_precision("high")
scvi.settings.seed = 0

BASE = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp")
HCA_DIR = BASE / "hca_organs"
OUT_DIR = BASE / "per_organ_zinb"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")

ORGAN_RGX = {
    "Intestine":   "colon|intestin|gut|ileum|rectum",
    "Lung":        "lung|airway|bronch",
    "Skin":        "skin|dermis|epidermis",
    "Breast":      "breast|mammary",
    "Kidney":      "kidney|renal",
    "Brain":       "brain|cortex|cerebell|hippocamp|frontal|temporal|spinal",
    "Liver":       "liver|hepat",
    "Pancreas":    "pancrea",
    "Lymphoid":    "lymph|tonsil|spleen|thymus",
    "Bone_marrow": "bone marrow|marrow",
    "Ovary":       "ovar",
}

VHD_KW = {
    "Intestine":   ["colon", "intestin", "rectum", "crc", "gut"],
    "Lung":        ["lung", "bronch", "airway", "nsclc"],
    "Skin":        ["skin", "melanom", "dermis", "epiderm"],
    "Breast":      ["breast", "mammary"],
    "Kidney":      ["kidney", "renal"],
    "Brain":       ["brain", "cortex", "gliom", "gbm"],
    "Liver":       ["liver", "hepat"],
    "Pancreas":    ["pancrea"],
    "Lymphoid":    ["lymph", "tonsil", "spleen"],
    "Bone_marrow": ["marrow"],
    "Ovary":       ["ovar"],
}


def ensure_counts_csr(X) -> sp.csr_matrix:
    X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
    if X.nnz > 0:
        d = X.data
        if np.max(d) < 20.0 and not np.allclose(d[:min(5000, len(d))], np.round(d[:min(5000, len(d))])):
            X = X.copy()
            X.data = np.expm1(np.clip(X.data, 0, 12))
        X = X.copy()
        X.data = np.rint(np.clip(X.data, 0, 1e6)).astype(np.float32)
        X.eliminate_zeros()
    return X


def load_hsa_catalog() -> pd.DataFrame:
    v = pd.concat(
        [pd.read_csv(LR / "visium_samples.csv"), pd.read_csv(LR / "bench" / "FULL.csv")],
        ignore_index=True,
    ).drop_duplicates(["source", "accession", "sample_id"])
    conn = sqlite3.connect("/data/yzy21/yy/space_agent/hsa/hsa_catalogue.sqlite")
    m = pd.read_sql("SELECT accession, sample_id, tissue FROM sample_meta", conn).drop_duplicates(["accession", "sample_id"])
    conn.close()
    df = v[["source", "accession", "sample_id", "path", "n_cells", "n_genes", "technology_resolved"]].merge(
        m, on=["accession", "sample_id"], how="inner"
    )
    df["tl"] = df["tissue"].astype(str).str.lower()
    return df


def run_organ(org: str):
    t0 = time.time()
    rng = np.random.default_rng(42)
    print(f"\n================ {org} (ZINB n_lat=10 LN KL=2, strict shared) ================", flush=True)

    # 1. Canonical HCA organ atlas (uncapped uniform random per donor; 22K cells for balanced 50/50 split)
    hca_p = HCA_DIR / f"{org.lower()}_hca.h5ad"
    if org == "Brain" and Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad").exists():
        hca_p = Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad")
    ad_hca = ad.read_h5ad(hca_p)
    ad_hca.X = ensure_counts_csr(ad_hca.X)
    if ad_hca.n_obs > 22000:
        ad_hca = ad_hca[np.sort(rng.choice(ad_hca.n_obs, 22000, replace=False)), :].copy()
    susp = ad_hca.obs["suspension_type"].mode().iloc[0] if "suspension_type" in ad_hca.obs else "cell"
    hca_lbl = "HCA snRNA" if susp == "nucleus" else "HCA scRNA"
    ad_hca.obs["modality"] = hca_lbl
    ad_hca.obs["platform"] = hca_lbl
    ad_hca.obs["study_id"] = "HCA_" + ad_hca.obs["dataset_id"].astype(str)
    ad_hca.obs["donor_id"] = "HCA_" + ad_hca.obs["donor_id"].astype(str)
    ad_hca.obs["orig_ct"] = ad_hca.obs["cell_type"].astype(str)
    ad_hca.var_names_make_unique()

    # 2. High-plex/WTA spatial sections: Atera WTA + Xenium 5K (>=4000 genes) + Visium HD (cell-segmented)
    df = load_hsa_catalog()
    org_df = df[df["tl"].str.contains(ORGAN_RGX[org], regex=True, na=False)].copy()
    org_df = org_df[org_df["path"].apply(lambda p: os.path.exists(str(p)))]

    picks = []
    # Atera WTA
    for _, r in org_df[org_df["technology_resolved"].astype(str).str.contains("Atera", case=False, na=False)].iterrows():
        picks.append(("Atera", str(r["accession"]), str(r["sample_id"]), str(r["path"]), 3500))

    # Xenium 5K (diverse across all studies, up to 14 sections)
    x_sub = org_df[
        org_df["technology_resolved"].astype(str).str.contains("Xenium", case=False, na=False)
        & (org_df["n_genes"].fillna(0) >= 4000)
        & (org_df["n_cells"].fillna(0) >= 500)
    ].sort_values("n_genes", ascending=False)
    x_sub = x_sub.groupby("accession", group_keys=False).head(3).head(14)
    per_x = max(1000, min(2000, 16000 // max(1, len(x_sub))))
    for _, r in x_sub.iterrows():
        picks.append(("Xenium 5K", str(r["accession"]), str(r["sample_id"]), str(r["path"]), per_x))

    # Visium HD cell-segmented
    vhd_pool = sorted(set(
        glob.glob("/data/yzy21/yy/space_agent/hsa/visium_hd_cells/*.h5ad")
        + glob.glob("/data/yzy21/yy/space_agent/hsa/standardised/*segmented_cell*.h5ad")
    ))
    vhd_match = [p for p in vhd_pool if any(k in os.path.basename(p).lower() for k in VHD_KW[org])][:4]
    for p in vhd_match:
        bn = os.path.basename(p).replace(".h5ad", "")
        picks.append(("Visium HD (cells)", "VisiumHD_cells", bn[:36], p, 2000))

    sp_adatas = []
    seen = set()
    for plat, acc, sid, p, max_c in picks:
        k = f"{plat}_{acc}_{sid}"
        if k in seen: continue
        seen.add(k)
        try:
            a = ad.read_h5ad(p)
            X = ensure_counts_csr(a.layers["counts"] if "counts" in a.layers else (a.raw.X if (a.raw is not None and a.raw.shape == a.shape) else a.X))
            a.X = X
            if "feature_name" in a.var.columns and str(a.var_names[0]).startswith("ENSG"):
                a.var_names = a.var["feature_name"].astype(str).to_numpy()
            a.var_names = pd.Index(a.var_names.astype(str))
            a = a[:, ~a.var_names.duplicated()].copy()
            ng = np.asarray((a.X > 0).sum(axis=1)).ravel()
            valid = np.where(ng >= 80)[0]
            if len(valid) < 200: continue
            if len(valid) > max_c:
                valid = np.sort(rng.choice(valid, size=max_c, replace=False))
            a = a[valid, :].copy()
            a.obs = pd.DataFrame({
                "modality": "HSA Spatial",
                "platform": plat,
                "study_id": acc,
                "donor_id": f"SP_{acc}_{sid}",
                "orig_ct": "Spatial",
            }, index=[f"sp_{len(sp_adatas)}_{i}" for i in range(a.n_obs)])
            sp_adatas.append(a)
        except Exception as e:
            print(f"    Skip {plat} {sid[:24]}: {e}", flush=True)

    # Strict shared gene intersection across ALL loaded sections + HCA (no zero-padding!)
    shared = set(ad_hca.var_names)
    for a in sp_adatas:
        shared &= set(a.var_names)
    shared = sorted(shared)
    if len(shared) < 1000:
        # Soft fallback (>= 90% of spatial sections) only if one weird section has fewer genes
        gc: dict[str, int] = {}
        hca_g = set(ad_hca.var_names)
        for a in sp_adatas:
            for g in (set(a.var_names) & hca_g):
                gc[g] = gc.get(g, 0) + 1
        shared = sorted([g for g, c in gc.items() if c >= int(np.ceil(0.85 * len(sp_adatas)))])

    def align(a: ad.AnnData, genes: list[str]) -> ad.AnnData:
        g_idx = pd.Index(genes)
        sub_a = a[:, a.var_names.isin(g_idx)].copy()
        cmap = {g: i for i, g in enumerate(genes)}
        cols = np.array([cmap[g] for g in sub_a.var_names], dtype=np.int32)
        coo = sub_a.X.tocoo()
        X = sp.csr_matrix((coo.data, (coo.row, cols[coo.col])), shape=(sub_a.n_obs, len(genes)), dtype=np.float32)
        return ad.AnnData(X=X, obs=sub_a.obs[["modality", "platform", "study_id", "donor_id", "orig_ct"]].copy(), var=pd.DataFrame(index=g_idx))

    adata = ad.concat([align(ad_hca, shared)] + [align(a, shared) for a in sp_adatas], join="inner", index_unique=None)
    adata.obs_names_make_unique()
    ng = np.asarray((adata.X > 0).sum(axis=1)).ravel().astype(np.float32)
    adata = adata[ng >= 50].copy()
    ng_log = np.log1p(np.asarray((adata.X > 0).sum(axis=1)).ravel().astype(np.float32))
    adata.obs["n_genes_by_counts"] = ((ng_log - ng_log.mean()) / (ng_log.std() + 1e-6)).astype(np.float32)

    sc.pp.highly_variable_genes(adata, n_top_genes=min(2000, adata.n_vars), flavor="seurat_v3", batch_key="platform", subset=True)
    adata.X = adata.X.tocsr()

    print(f"  Training winning ZINB scVI on {adata.n_obs:,} cells x {adata.n_vars} HVGs (shared={len(shared):,}) | {adata.obs['platform'].value_counts().to_dict()}", flush=True)
    scvi.model.SCVI.setup_anndata(
        adata,
        batch_key="platform",
        categorical_covariate_keys=["donor_id"],
        continuous_covariate_keys=["n_genes_by_counts"],
    )
    m = scvi.model.SCVI(
        adata,
        n_latent=10,
        n_layers=2,
        gene_likelihood="zinb",
        dispersion="gene-batch",
        encode_covariates=True,
        deeply_inject_covariates=True,
        use_layer_norm="both",
        use_batch_norm="none",
    )
    m.train(
        max_epochs=60,
        batch_size=1024,
        plan_kwargs={"max_kl_weight": 2.0},
        accelerator="gpu",
        devices=1,
        enable_progress_bar=False,
    )
    Z = m.get_latent_representation().astype(np.float32)
    adata.obsm["X_scVI"] = Z
    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=30, random_state=0)
    sc.tl.umap(adata, min_dist=0.35, random_state=0)

    # Transfer HCA cell_type via 15-NN in X_scVI + compute HCA neighbour fraction
    is_hca = (adata.obs["modality"] != "HSA Spatial").to_numpy()
    hca_idx = np.where(is_hca)[0]
    hca_labels = adata.obs["orig_ct"].to_numpy()[hca_idx]
    nn_hca = NearestNeighbors(n_neighbors=15, metric="euclidean", n_jobs=8).fit(Z[hca_idx])
    _, idxs_h = nn_hca.kneighbors(Z)
    transferred = []
    conf = np.zeros(adata.n_obs, dtype=np.float32)
    for i in range(adata.n_obs):
        if is_hca[i]:
            transferred.append(adata.obs["orig_ct"].iloc[i])
            conf[i] = 1.0
        else:
            u, c = np.unique(hca_labels[idxs_h[i]], return_counts=True)
            j = int(np.argmax(c))
            transferred.append(str(u[j]))
            conf[i] = float(c[j]) / 15.0
    adata.obs["cell_type_scvi"] = transferred
    adata.obs["transfer_conf"] = conf

    nn_all = NearestNeighbors(n_neighbors=31, metric="euclidean", n_jobs=8).fit(Z)
    _, idxs_all = nn_all.kneighbors(Z)
    hca_nn_frac = is_hca[idxs_all[:, 1:]].mean(axis=1).astype(np.float32)
    adata.obs["hca_nn_frac"] = hca_nn_frac

    for plat in sorted(adata.obs["platform"].unique()):
        if plat.startswith("HCA "): continue
        mp = adata.obs["platform"].to_numpy() == plat
        print(f"    Mixing {plat:18s}: {(hca_nn_frac[mp] >= 0.20).mean()*100:5.1f}% >=20% HCA nn (med={np.median(hca_nn_frac[mp]):.2f})", flush=True)

    ad_lat = ad.AnnData(
        X=sp.csr_matrix((adata.n_obs, 1), dtype=np.float32),
        obs=adata.obs[["modality", "platform", "study_id", "donor_id", "orig_ct", "cell_type_scvi", "transfer_conf", "hca_nn_frac", "n_genes_by_counts"]].copy(),
        obsm={"X_scVI": Z, "X_umap": adata.obsm["X_umap"].astype(np.float32)},
    )
    ad_lat.write_h5ad(OUT_DIR / f"{org.lower()}_scvi_latent.h5ad", compression="lzf")
    u_df = ad_lat.obs.copy()
    u_df["umap1"] = ad_lat.obsm["X_umap"][:, 0]
    u_df["umap2"] = ad_lat.obsm["X_umap"][:, 1]
    u_df.to_parquet(OUT_DIR / f"{org.lower()}_scvi_umap.parquet", index=False)
    print(f"  [{org}] Done in {time.time()-t0:.0f}s.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", required=True, choices=list(ORGAN_RGX.keys()))
    args = ap.parse_args()
    run_organ(args.organ)
