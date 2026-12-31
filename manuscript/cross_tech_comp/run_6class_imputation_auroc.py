#!/usr/bin/env python3
"""
Compute per-section, per-interaction-class (all 6 CellPhoneDB v5 classes)
within-section SpatialDM AUROC comparing:
  - Raw Measured spatial expression
  - 100% HCA k-NN Imputed expression
  - Empirical-Bayes Adaptive Blended expression (w_g = p_g / (p_g + 0.05))
across all 9 spatial technologies and all 10 HCA-matched human organs.
Saves `fig2_6class_imputation_auroc.csv` for Figure 2 Panel f (imputed counterpart of Panel e).
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp")
import run_alltech_hca_imputation_lr as R

OUT_CSV = R.OUT_DIR / "fig2_6class_imputation_auroc.csv"

CLASSES = [
    "Ligand-Receptor",
    "Metabolite-Receptor",
    "Adhesion-Adhesion",
    "Receptor-Receptor",
    "Ligand-Ligand",
    "Gap-Gap",
]

# Balanced multi-platform sample per organ (~40-50 sections/organ -> ~450 sections across all 9 platforms)
PER_ORG_CAP = {
    "Xenium 5K":       10,
    "Xenium targeted": 10,
    "Visium HD":        8,
    "Visium":          10,
    "CosMx":            8,
    "Slide-seq":        8,
    "Stereo-seq":       6,
    "MERFISH":          6,
    "Atera":            6,
}

def norm_all_plat(tech_str: str, n_genes: int) -> str | None:
    if pd.isna(tech_str) or str(tech_str).strip() in ("", "nan", "None"):
        return "Visium"
    s = str(tech_str).lower()
    if "xenium" in s:
        return "Xenium 5K" if n_genes >= 2000 else "Xenium targeted"
    if "visium hd" in s: return "Visium HD"
    if "visium" in s: return "Visium"
    if "cosmx" in s: return "CosMx"
    if "slide-seq" in s or "slideseq" in s: return "Slide-seq"
    if "stereo" in s: return "Stereo-seq"
    if "merfish" in s: return "MERFISH"
    if "atera" in s: return "Atera"
    return None


def process_organ(org: str) -> list[dict]:
    t0 = time.time()
    rng = np.random.default_rng(42)

    pu = pd.read_csv(R.LR / "pair_universe.csv")
    pu = pu[pu["token_status"] == "ok"].drop_duplicates(["gene_a", "gene_b"]).reset_index(drop=True)
    lr_genes_all = sorted(set(pu["gene_a"]) | set(pu["gene_b"]))

    hca_p = R.HCA_DIR / f"{org.lower()}_hca.h5ad"
    if org == "Brain" and Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad").exists():
        hca_p = Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad")
    ad_hca = ad.read_h5ad(hca_p)
    ad_hca.X = R.ensure_counts_csr(ad_hca.X)
    if ad_hca.n_obs > 12000:
        ad_hca = ad_hca[np.sort(rng.choice(ad_hca.n_obs, 12000, replace=False)), :].copy()
    ad_hca.var_names_make_unique()

    lib_hca = np.asarray(ad_hca.X.sum(axis=1)).ravel().astype(np.float32) + 1e-6
    hca_genes = pd.Index(ad_hca.var_names.astype(str))
    hca_lr = [g for g in lr_genes_all if g in hca_genes]
    hca_g_to_i = {g: i for i, g in enumerate(hca_lr)}
    X_hca_lr = np.log1p(ad_hca[:, hca_lr].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4)

    pu_hca = pu[pu["gene_a"].isin(hca_g_to_i) & pu["gene_b"].isin(hca_g_to_i)].reset_index(drop=True)
    ia_all = np.array([hca_g_to_i[g] for g in pu_hca["gene_a"]], dtype=np.int32)
    ib_all = np.array([hca_g_to_i[g] for g in pu_hca["gene_b"]], dtype=np.int32)
    y_all = pu_hca["label"].to_numpy().astype(np.int8)
    ic_all = pu_hca["iclass"].to_numpy()

    # Precompute top-2000 HVGs in HCA for fast projection of WTA sections
    Xh_all = ad_hca.X
    mu_g = np.asarray(Xh_all.mean(axis=0)).ravel()
    sq_g = np.asarray(Xh_all.power(2).mean(axis=0)).ravel()
    top_hvg = set(hca_genes[np.argsort(sq_g - mu_g**2)[-2000:]])

    v = pd.concat([pd.read_csv(R.LR / "visium_samples.csv"), pd.read_csv(R.LR / "bench/FULL.csv")], ignore_index=True).drop_duplicates(["source", "accession", "sample_id"])
    conn = sqlite3.connect("/data/yzy21/yy/space_agent/hsa/hsa_catalogue.sqlite")
    m = pd.read_sql("SELECT accession, sample_id, tissue FROM sample_meta", conn).drop_duplicates(["accession", "sample_id"])
    conn.close()
    df = v[["source", "accession", "sample_id", "path", "n_cells", "n_genes", "technology_resolved"]].merge(m, on=["accession", "sample_id"], how="inner")
    df["plat"] = [norm_all_plat(x, int(ng) if pd.notna(ng) else 0) for x, ng in zip(df["technology_resolved"], df["n_genes"])]
    df = df[
        df["plat"].notna()
        & df["tissue"].astype(str).str.lower().str.contains(R.ORGAN_RGX[org], regex=True, na=False)
        & (df["n_cells"].fillna(0) >= 300)
        & df["path"].apply(lambda p: os.path.exists(str(p)))
    ].copy()

    picks = []
    for plat, cap in PER_ORG_CAP.items():
        sub = df[df["plat"] == plat]
        if len(sub) > cap:
            sub = sub.groupby("accession", group_keys=False).head(2)
            if len(sub) > cap:
                sub = sub.sample(n=cap, random_state=42)
        picks.append(sub)
    df_sel = pd.concat(picks, ignore_index=True) if picks else pd.DataFrame()

    rows = []
    for _, r in df_sel.iterrows():
        try:
            a = ad.read_h5ad(str(r["path"]))
            xy = R.get_spatial_coords(a)
            if xy is None:
                continue
            if a.n_obs > 5000:
                c = np.median(xy, axis=0)
                keep_i = np.argsort(np.sum((xy - c)**2, axis=1))[:5000]
                a = a[keep_i].copy(); xy = xy[keep_i]
            X = R.ensure_counts_csr(a.layers["counts"] if "counts" in a.layers else (a.raw.X if (a.raw is not None and a.raw.shape == a.shape) else a.X))
            if "feature_name" in a.var.columns and str(a.var_names[0]).startswith("ENSG"):
                a.var_names = a.var["feature_name"].astype(str).to_numpy()
            a.var_names = pd.Index(a.var_names.astype(str))
            dup = a.var_names.duplicated()
            if dup.any():
                X = X[:, ~dup]; a = a[:, ~dup]
            g2i = {g: i for i, g in enumerate(a.var_names)}
            shared_all = [g for g in hca_genes if g in g2i]
            if len(shared_all) < 80:
                continue
            shared = [g for g in shared_all if g in top_hvg] if len(shared_all) > 2500 else shared_all
            if len(shared) < 80:
                shared = shared_all[:2000]
            lib_s = np.asarray(X.sum(axis=1)).ravel().astype(np.float32) + 1e-6
            sp_idx = [g2i[g] for g in shared]
            Xs_sh = np.nan_to_num(np.log1p(X[:, sp_idx].toarray().astype(np.float32) / lib_s[:, None] * 1e4))
            Xh_sh = np.nan_to_num(np.log1p(ad_hca[:, shared].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4))
            mu_s, sd_s = Xs_sh.mean(0), Xs_sh.std(0) + 1e-6
            mu_h, sd_h = Xh_sh.mean(0), Xh_sh.std(0) + 1e-6
            keep = (sd_s > 1e-4) & (sd_h > 1e-4)
            if keep.sum() < 40:
                continue
            Xs_z = np.clip((Xs_sh[:, keep] - mu_s[keep]) / sd_s[keep], -5, 5)
            Xh_z = np.clip((Xh_sh[:, keep] - mu_h[keep]) / sd_h[keep], -5, 5)
            n_comp = min(30, keep.sum() - 2)
            svd = TruncatedSVD(n_components=n_comp, random_state=42).fit(Xh_z)
            Uh = svd.transform(Xh_z); Us = svd.transform(Xs_z)
            Uh /= (np.linalg.norm(Uh, axis=1, keepdims=True) + 1e-8)
            Us /= (np.linalg.norm(Us, axis=1, keepdims=True) + 1e-8)
            nn = NearestNeighbors(n_neighbors=25, metric="cosine", n_jobs=2).fit(Uh)
            d, idx = nn.kneighbors(Us)
            w = np.exp(-np.clip(d, 0, 2) / 0.15); w /= (w.sum(1, keepdims=True) + 1e-8)
            X_imp = np.einsum("ij,ijk->ik", w.astype(np.float32), X_hca_lr[idx])

            W = R.build_W(xy, k=15)
            meas_cols = [i for i, g in enumerate(hca_lr) if g in g2i]
            meas_sp_idx = [g2i[hca_lr[i]] for i in meas_cols]
            X_meas = np.zeros((a.n_obs, len(hca_lr)), dtype=np.float32)
            X_meas[:, meas_cols] = np.nan_to_num(np.log1p(X[:, meas_sp_idx].toarray().astype(np.float32) / lib_s[:, None] * 1e4))
            p_det = (X_meas > 0).mean(axis=0)
            Z_meas, v_meas = R.zscore_cols(X_meas)
            Z_imp, v_imp = R.zscore_cols(X_imp)
            w_eb = (p_det / (p_det + 0.05)).astype(np.float32)
            Z_blend = w_eb[None, :] * Z_meas + (1.0 - w_eb[None, :]) * Z_imp

            s_meas = R.spatialdm_scores(Z_meas, v_meas, W, ia_all, ib_all)
            s_imp  = R.spatialdm_scores(Z_imp, v_imp, W, ia_all, ib_all)
            s_bl   = R.spatialdm_scores(Z_blend, v_meas | v_imp, W, ia_all, ib_all)

            for cls in CLASSES:
                if cls == "Gap-Gap":
                    m_pos = (ic_all == "Gap-Gap") & (y_all == 1)
                    m_neg = (ic_all == "Adhesion-Adhesion") & (y_all == 0)
                    m_cls = m_pos | m_neg
                else:
                    m_cls = (ic_all == cls)
                # 1) On measured pairs (strictly paired comparison)
                mk_pair = m_cls & np.isfinite(s_meas) & np.isfinite(s_imp) & np.isfinite(s_bl)
                # 2) On ALL HCA-covered pairs (full imputed coverage)
                mk_all  = m_cls & np.isfinite(s_bl)

                auc_m = np.nan; auc_i = np.nan; auc_b_m = np.nan; auc_b_all = np.nan
                if mk_pair.sum() >= 10 and y_all[mk_pair].sum() >= 3 and (y_all[mk_pair] == 0).sum() >= 5:
                    auc_m   = roc_auc_score(y_all[mk_pair], s_meas[mk_pair])
                    auc_i   = roc_auc_score(y_all[mk_pair], s_imp[mk_pair])
                    auc_b_m = roc_auc_score(y_all[mk_pair], s_bl[mk_pair])
                if mk_all.sum() >= 10 and y_all[mk_all].sum() >= 3 and (y_all[mk_all] == 0).sum() >= 5:
                    auc_b_all = roc_auc_score(y_all[mk_all], s_bl[mk_all])

                if np.isfinite(auc_m) or np.isfinite(auc_b_all):
                    rows.append({
                        "organ": org, "accession": str(r["accession"]), "sample_id": str(r["sample_id"]),
                        "platform": str(r["plat"]), "iclass": cls,
                        "auc_meas": auc_m, "auc_imp": auc_i,
                        "auc_blend_on_meas": auc_b_m, "auc_blend_all": auc_b_all,
                    })
        except Exception:
            pass

    print(f"  [{org:11s}] {len(rows):4d} class-section rows in {time.time()-t0:.0f}s", flush=True)
    return rows


def main():
    organs = list(R.ORGAN_RGX.keys())
    with ProcessPoolExecutor(max_workers=5) as ex:
        all_rows = [r for sub in ex.map(process_organ, organs) for r in sub]
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV} ({len(df)} rows, {df['sample_id'].nunique()} sections, {df['accession'].nunique()} studies)")
    print("\n=== 6-CLASS WITHIN-SECTION AUROC (MEASURED vs ADAPTIVE BLENDED) ===")
    for cls in CLASSES:
        g = df[(df["iclass"] == cls) & df["auc_meas"].notna() & df["auc_blend_on_meas"].notna()]
        if len(g) >= 5:
            # Study-level paired Wilcoxon (matching Fig 2e!)
            sg = g.groupby("accession")[["auc_meas", "auc_blend_on_meas", "auc_blend_all"]].median().dropna()
            p_sec = wilcoxon(g["auc_blend_on_meas"] - g["auc_meas"]).pvalue
            p_stu = wilcoxon(sg["auc_blend_on_meas"] - sg["auc_meas"]).pvalue if len(sg) >= 5 else np.nan
            print(f"  {cls:20s} | n={len(g):3d} sec / {len(sg):3d} studies | meas={g.auc_meas.median():.4f} | imp={g.auc_imp.median():.4f} | blend={g.auc_blend_on_meas.median():.4f} | blend_all={g.auc_blend_all.median():.4f} | p_sec={p_sec:.2e} | p_stu={p_stu:.2e}")

if __name__ == "__main__":
    main()
