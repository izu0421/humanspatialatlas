#!/usr/bin/env python3
"""
Per-organ scVI integration using the winning recipe:
  HCA canonical organ atlas + ALL Xenium samples (targeted + 5K) + Visium HD (cell-segmented) + Atera WTA
Exact scVI design:
  batch_key="platform" (HCA scRNA, Xenium 5K, Xenium targeted, Visium HD cells, Atera)
  categorical_covariate_keys=["donor_id", "study_id"]
  continuous_covariate_keys=["n_genes_by_counts"] (z-scored log1p)
  dispersion="gene-batch", encode_covariates=True, deeply_inject_covariates=True
Zero cell-type capping: uniformly random cells per HCA donor and per spatial section.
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
OUT_DIR = BASE / "per_organ_4tech"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")

ORGAN_RGX = {
    "Intestine": "colon|intestin|gut|ileum|rectum",
    "Lung":      "lung|airway|bronch",
    "Skin":      "skin|dermis|epidermis",
    "Breast":    "breast|mammary",
    "Kidney":    "kidney|renal",
}

VHD_KW = {
    "Intestine": ["colon", "intestin", "rectum", "crc", "gut"],
    "Lung":      ["lung", "bronch", "airway", "nsclc"],
    "Skin":      ["skin", "melanom", "dermis", "epiderm"],
    "Breast":    ["breast", "mammary"],
    "Kidney":    ["kidney", "renal"],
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
    print(f"\n================ {org} (ALL Xenium + Visium HD cells + Atera + HCA) ================", flush=True)

    # 1. Load canonical HCA organ atlas (uncapped uniform random per donor, cap total to 25K for 50/50 balance)
    ad_hca = ad.read_h5ad(HCA_DIR / f"{org.lower()}_hca.h5ad")
    ad_hca.X = ensure_counts_csr(ad_hca.X)
    if ad_hca.n_obs > 25000:
        take = np.sort(rng.choice(ad_hca.n_obs, size=25000, replace=False))
        ad_hca = ad_hca[take, :].copy()
    ad_hca.obs["modality"] = "HCA scRNA"
    ad_hca.obs["platform"] = "HCA scRNA"
    ad_hca.obs["study_id"] = "HCA_" + ad_hca.obs["dataset_id"].astype(str)
    ad_hca.obs["donor_id"] = "HCA_" + ad_hca.obs["donor_id"].astype(str)
    ad_hca.obs["orig_ct"] = ad_hca.obs["cell_type"].astype(str)
    ad_hca.var_names_make_unique()
    print(f"  HCA: {ad_hca.n_obs:,} cells | {ad_hca.obs['donor_id'].nunique()} donors | {ad_hca.obs['orig_ct'].nunique()} types", flush=True)

    # 2. Gather ALL Xenium samples (targeted + 5K), Atera WTA, and Visium HD (cell-segmented) for this organ
    df = load_hsa_catalog()
    org_df = df[df["tl"].str.contains(ORGAN_RGX[org], regex=True, na=False)].copy()
    org_df = org_df[org_df["path"].apply(lambda p: os.path.exists(str(p)))]

    picks = []
    # A) Atera WTA (all available)
    for _, r in org_df[org_df["technology_resolved"].astype(str).str.contains("Atera", case=False, na=False)].iterrows():
        picks.append(("Atera", str(r["accession"]), str(r["sample_id"]), str(r["path"]), 3500))

    # B) ALL Xenium samples (both targeted 200-500g AND 5K!), stratified across every study
    x_all = org_df[
        org_df["technology_resolved"].astype(str).str.contains("Xenium", case=False, na=False)
        & (org_df["n_cells"].fillna(0) >= 500)
    ].copy()
    # Keep up to 40 diverse Xenium sections covering ALL studies (both targeted and 5K)
    n_x_studies = max(1, x_all["accession"].nunique())
    per_study_cap = max(2, min(6, 40 // n_x_studies + 1))
    x_sel = x_all.groupby("accession", group_keys=False).apply(
        lambda g: g.sample(n=min(len(g), per_study_cap), random_state=42), include_groups=False
    ) if len(x_all) > 40 else x_all
    # Recover accession column if needed
    x_sel = x_all.loc[x_sel.index]
    if len(x_sel) > 40:
        x_sel = x_sel.sample(n=40, random_state=42)
    per_x_cells = max(400, min(1500, 18000 // max(1, len(x_sel))))
    for _, r in x_sel.iterrows():
        ng_sec = float(r["n_genes"]) if pd.notna(r["n_genes"]) else 0.0
        plat_lbl = "Xenium 5K" if ng_sec >= 2000 else "Xenium (targeted)"
        picks.append((plat_lbl, str(r["accession"]), str(r["sample_id"]), str(r["path"]), per_x_cells))

    # C) Visium HD cell-segmented from /visium_hd_cells/ and *_segmented_cell_*.h5ad
    vhd_pool = sorted(set(
        glob.glob("/data/yzy21/yy/space_agent/hsa/visium_hd_cells/*.h5ad")
        + glob.glob("/data/yzy21/yy/space_agent/hsa/standardised/*segmented_cell*.h5ad")
    ))
    vhd_match = [p for p in vhd_pool if any(k in os.path.basename(p).lower() for k in VHD_KW[org])][:6]
    for p in vhd_match:
        bn = os.path.basename(p).replace(".h5ad", "")
        picks.append(("Visium HD (cells)", "VisiumHD_cells", bn[:36], p, 2000))

    print(f"  Loading {len(picks)} spatial sections (Xenium all={len(x_sel)} of {len(x_all)}, VisiumHD cells={len(vhd_match)})...", flush=True)

    sp_adatas = []
    seen_sids = set()
    for plat, acc, sid, p, max_c in picks:
        key = f"{plat}_{acc}_{sid}"
        if key in seen_sids:
            continue
        seen_sids.add(key)
        try:
            a = ad.read_h5ad(p)
            X = ensure_counts_csr(a.layers["counts"] if "counts" in a.layers else (a.raw.X if (a.raw is not None and a.raw.shape == a.shape) else a.X))
            a.X = X
            if "feature_name" in a.var.columns and str(a.var_names[0]).startswith("ENSG"):
                a.var_names = a.var["feature_name"].astype(str).to_numpy()
            a.var_names = pd.Index(a.var_names.astype(str))
            a = a[:, ~a.var_names.duplicated()].copy()
            ng = np.asarray((a.X > 0).sum(axis=1)).ravel()
            min_g = 25 if plat == "Xenium (targeted)" else 60
            valid = np.where(ng >= min_g)[0]
            if len(valid) < 150:
                continue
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

    # Build unified gene set:
    # 1) All genes shared by HCA + high-plex/WTA sections (Xenium 5K / Visium HD / Atera)
    # 2) Guarantee inclusion of all genes measured in targeted Xenium panels (present in HCA)
    hca_g = set(ad_hca.var_names)
    high_plex = [a for a in sp_adatas if a.n_vars >= 2000]
    targ_xen = [a for a in sp_adatas if a.n_vars < 2000]

    targ_genes = set()
    for a in targ_xen:
        targ_genes |= (set(a.var_names) & hca_g)

    if high_plex:
        gc: dict[str, int] = {}
        for a in high_plex:
            for g in (set(a.var_names) & hca_g):
                gc[g] = gc.get(g, 0) + 1
        min_hp = max(1, int(np.ceil(0.70 * len(high_plex))))
        hp_shared = {g for g, c in gc.items() if c >= min_hp}
        gene_universe = sorted(hp_shared | targ_genes)
    else:
        gene_universe = sorted(targ_genes)

    print(f"  Loaded {len(sp_adatas)} spatial sections ({sum(a.n_obs for a in sp_adatas):,} cells) | "
          f"high-plex={len(high_plex)}, targeted_Xenium={len(targ_xen)} | gene_universe={len(gene_universe):,}", flush=True)

    def align(a: ad.AnnData, genes: list[str]) -> ad.AnnData:
        g_idx = pd.Index(genes)
        sub_a = a[:, a.var_names.isin(g_idx)].copy()
        cmap = {g: i for i, g in enumerate(genes)}
        cols = np.array([cmap[g] for g in sub_a.var_names], dtype=np.int32)
        coo = sub_a.X.tocoo()
        X = sp.csr_matrix((coo.data, (coo.row, cols[coo.col])), shape=(sub_a.n_obs, len(genes)), dtype=np.float32)
        return ad.AnnData(
            X=X,
            obs=sub_a.obs[["modality", "platform", "study_id", "donor_id", "orig_ct"]].copy(),
            var=pd.DataFrame(index=g_idx),
        )

    adata = ad.concat([align(ad_hca, gene_universe)] + [align(a, gene_universe) for a in sp_adatas], join="inner", index_unique=None)
    adata.obs_names_make_unique()
    ng_raw = np.asarray((adata.X > 0).sum(axis=1)).ravel().astype(np.float32)
    adata = adata[ng_raw >= 20].copy()
    ng_log = np.log1p(np.asarray((adata.X > 0).sum(axis=1)).ravel().astype(np.float32))
    adata.obs["n_genes_by_counts"] = ((ng_log - ng_log.mean()) / (ng_log.std() + 1e-6)).astype(np.float32)

    # Select up to 2,000 HVGs (ensuring targeted Xenium genes are prioritized in the 2,000 set!)
    if adata.n_vars > 2000:
        sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", batch_key="platform", subset=False)
        hvg_mask = adata.var["highly_variable"].to_numpy()
        # Force-include genes measured in >= 2 targeted Xenium panels so targeted panels never lose signal
        if targ_xen:
            tgc: dict[str, int] = {}
            for a in targ_xen:
                for g in (set(a.var_names) & set(adata.var_names)):
                    tgc[g] = tgc.get(g, 0) + 1
            keep_t = {g for g, c in tgc.items() if c >= min(2, len(targ_xen))}
            for i, g in enumerate(adata.var_names):
                if g in keep_t:
                    hvg_mask[i] = True
        adata = adata[:, hvg_mask].copy()
    adata.X = adata.X.tocsr()

    print(f"  Training scVI on {adata.n_obs:,} cells x {adata.n_vars} genes | {adata.obs['platform'].value_counts().to_dict()}", flush=True)
    scvi.model.SCVI.setup_anndata(
        adata,
        batch_key="platform",
        categorical_covariate_keys=["donor_id", "study_id"],
        continuous_covariate_keys=["n_genes_by_counts"],
    )
    vae = scvi.model.SCVI(
        adata,
        n_latent=20,
        n_layers=2,
        gene_likelihood="nb",
        dispersion="gene-batch",
        encode_covariates=True,
        deeply_inject_covariates=True,
    )
    vae.train(max_epochs=60, batch_size=1024, accelerator="gpu", devices=1, enable_progress_bar=False)
    Z = vae.get_latent_representation().astype(np.float32)
    adata.obsm["X_scVI"] = Z

    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=30, random_state=0)
    sc.tl.umap(adata, min_dist=0.35, random_state=0)

    # Transfer HCA cell_type via k-NN (k=15) in X_scVI + compute HCA neighbour mixing fraction
    is_hca = (adata.obs["modality"] == "HCA scRNA").to_numpy()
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
            labs = hca_labels[idxs_h[i]]
            u, c = np.unique(labs, return_counts=True)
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
        if plat == "HCA scRNA":
            continue
        mp = adata.obs["platform"].to_numpy() == plat
        print(f"    Mixing {plat:18s}: {(hca_nn_frac[mp] >= 0.10).mean()*100:5.1f}% >=10% HCA nn (med={np.median(hca_nn_frac[mp]):.2f})", flush=True)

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
    print(f"  [{org}] Finished in {time.time()-t0:.0f}s.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", required=True, choices=list(ORGAN_RGX.keys()))
    args = ap.parse_args()
    run_organ(args.organ)
