#!/usr/bin/env python3
"""
Multi-platform SpatialDM AUROC benchmark of Empirical-Bayes Adaptive Blended HCA imputation
across ALL non-Xenium spatial platforms in the 10 HCA-matched organs:
  - Visium HD (cell-segmented + 8um bins)
  - Visium (55um spots)
  - CosMx
  - Slide-seq
  - Stereo-seq
  - MERFISH
  - Atera WTA
Combined with our already-scored 803 Xenium sections (xenium_806_imputation_sections.csv)
to produce a complete 8-platform Measured vs Imputed vs Adaptive Blended AUROC comparison!
"""
from __future__ import annotations

import glob
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import wilcoxon
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

BASE = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp")
HCA_DIR = BASE / "hca_organs"
OUT_DIR = BASE / "xenium_full_imputation_lr"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")

ORGAN_RGX = {
    "Intestine":   "colon|intestin|gut|ileum|rectum",
    "Lung":        "lung|airway|bronch",
    "Kidney":      "kidney|renal",
    "Breast":      "breast|mammary",
    "Skin":        "skin|dermis|epidermis",
    "Brain":       "brain|cortex|cerebell|hippocamp|frontal|temporal|spinal",
    "Lymphoid":    "lymph|tonsil|spleen|thymus",
    "Bone_marrow": "bone marrow|marrow",
    "Ovary":       "ovar",
    "Pancreas":    "pancrea",
}

# Per-organ caps per non-Xenium platform (all sections for small platforms; up to 10/organ for Visium -> ~350 total sections in ~4 min!)
PER_ORG_CAP = {
    "Visium HD":  10,
    "Visium":     12,
    "CosMx":      12,
    "Slide-seq":  12,
    "Stereo-seq": 12,
    "MERFISH":    12,
    "Atera":      10,
}


def ensure_counts_csr(X) -> sp.csr_matrix:
    X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
    if X.nnz > 0:
        d = X.data
        if np.max(d) < 20.0 and not np.allclose(d[:min(5000, len(d))], np.round(d[:min(5000, len(d))])):
            X = X.copy()
            X.data = np.expm1(np.clip(X.data, 0, 12))
    return X.astype(np.float32)


def get_spatial_coords(a: ad.AnnData) -> np.ndarray | None:
    for k in ("spatial", "X_spatial"):
        if k in a.obsm and a.obsm[k].shape[1] >= 2:
            xy = np.asarray(a.obsm[k][:, :2], dtype=np.float64)
            if np.isfinite(xy).all() and np.std(xy[:, 0]) > 0 and np.std(xy[:, 1]) > 0:
                return xy
    for xc, yc in [("x", "y"), ("x_centroid", "y_centroid"), ("X", "Y"), ("pxl_col_in_fullres", "pxl_row_in_fullres")]:
        if xc in a.obs.columns and yc in a.obs.columns:
            xy = np.column_stack([pd.to_numeric(a.obs[xc], errors="coerce").to_numpy(),
                                  pd.to_numeric(a.obs[yc], errors="coerce").to_numpy()])
            if np.isfinite(xy).all() and np.std(xy[:, 0]) > 0:
                return xy
    return None


def build_W(xy: np.ndarray, k: int = 15) -> sp.csr_matrix:
    n = len(xy)
    nn = NearestNeighbors(n_neighbors=min(k + 1, n), metric="euclidean", n_jobs=2).fit(xy)
    dists, idxs = nn.kneighbors(xy)
    dists, idxs = dists[:, 1:], idxs[:, 1:]
    sigma = float(np.median(dists[:, -1])) + 1e-6
    w = np.exp(-0.5 * (dists / sigma) ** 2)
    w /= (w.sum(axis=1, keepdims=True) + 1e-8)
    rows = np.repeat(np.arange(n), idxs.shape[1])
    return sp.csr_matrix((w.ravel().astype(np.float32), (rows, idxs.ravel())), shape=(n, n))


def zscore_cols(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    valid = sd.ravel() > 1e-6
    Z = np.zeros_like(X, dtype=np.float32)
    Z[:, valid] = (X[:, valid] - mu[:, valid]) / sd[:, valid]
    return Z, valid


def spatialdm_scores(Z: np.ndarray, valid_g: np.ndarray, W: sp.csr_matrix, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    WZ = W @ Z
    sc_ab = 0.5 * (np.mean(Z[:, ia] * WZ[:, ib], axis=0) + np.mean(Z[:, ib] * WZ[:, ia], axis=0))
    bad = (~valid_g[ia]) | (~valid_g[ib])
    sc_ab[bad] = np.nan
    return sc_ab.astype(np.float32)


def norm_platform(tech_str: str) -> str | None:
    if pd.isna(tech_str) or str(tech_str).strip() in ("", "nan", "None"):
        return "Visium"
    s = str(tech_str).lower()
    if "xenium" in s: return None  # already scored all 803 Xenium sections!
    if "visium hd" in s: return "Visium HD"
    if "visium" in s: return "Visium"
    if "cosmx" in s: return "CosMx"
    if "slide-seq" in s or "slideseq" in s: return "Slide-seq"
    if "stereo" in s: return "Stereo-seq"
    if "merfish" in s: return "MERFISH"
    if "atera" in s: return "Atera"
    return None


def process_organ(org: str):
    t0 = time.time()
    rng = np.random.default_rng(42)

    pu = pd.read_csv(LR / "pair_universe.csv")
    pu = pu[pu["token_status"] == "ok"].drop_duplicates(["gene_a", "gene_b"]).reset_index(drop=True)
    lr_genes_all = sorted(set(pu["gene_a"]) | set(pu["gene_b"]))

    hca_p = HCA_DIR / f"{org.lower()}_hca.h5ad"
    if org == "Brain" and Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad").exists():
        hca_p = Path("/data/yzy21/yy/space_agent/pangea/cellxgene/refs/brain_normal.h5ad")
    ad_hca = ad.read_h5ad(hca_p)
    ad_hca.X = ensure_counts_csr(ad_hca.X)
    if ad_hca.n_obs > 15000:
        ad_hca = ad_hca[np.sort(rng.choice(ad_hca.n_obs, 15000, replace=False)), :].copy()
    ad_hca.var_names_make_unique()

    lib_hca = np.asarray(ad_hca.X.sum(axis=1)).ravel().astype(np.float32) + 1e-6
    hca_genes = pd.Index(ad_hca.var_names.astype(str))
    hca_lr = [g for g in lr_genes_all if g in hca_genes]
    hca_g_to_i = {g: i for i, g in enumerate(hca_lr)}
    X_hca_lr = np.log1p(ad_hca[:, hca_lr].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4)

    pu_hca = pu[pu["gene_a"].isin(hca_g_to_i) & pu["gene_b"].isin(hca_g_to_i)].reset_index(drop=True)
    ia_all = np.array([hca_g_to_i[g] for g in pu_hca["gene_a"]], dtype=np.int32)
    ib_all = np.array([hca_g_to_i[g] for g in pu_hca["gene_b"]], dtype=np.int32)
    y_all = pu_hca["label"].to_numpy()

    v = pd.concat([pd.read_csv(LR / "visium_samples.csv"), pd.read_csv(LR / "bench/FULL.csv")], ignore_index=True).drop_duplicates(["source", "accession", "sample_id"])
    conn = sqlite3.connect("/data/yzy21/yy/space_agent/hsa/hsa_catalogue.sqlite")
    m = pd.read_sql("SELECT accession, sample_id, tissue FROM sample_meta", conn).drop_duplicates(["accession", "sample_id"])
    conn.close()
    df = v[["source", "accession", "sample_id", "path", "n_cells", "n_genes", "technology_resolved"]].merge(m, on=["accession", "sample_id"], how="inner")
    df["plat"] = [norm_platform(x) for x in df["technology_resolved"]]
    df = df[
        df["plat"].notna()
        & df["tissue"].astype(str).str.lower().str.contains(ORGAN_RGX[org], regex=True, na=False)
        & (df["n_cells"].fillna(0) >= 300)
        & df["path"].apply(lambda p: os.path.exists(str(p)))
    ].copy()

    # Sample up to PER_ORG_CAP per platform (diversifying across accessions)
    picks = []
    for plat, cap in PER_ORG_CAP.items():
        sub = df[df["plat"] == plat]
        if len(sub) > cap:
            sub = sub.groupby("accession", group_keys=False).head(2)
            if len(sub) > cap:
                sub = sub.sample(n=cap, random_state=42)
        picks.append(sub)
    df_sel = pd.concat(picks, ignore_index=True) if picks else pd.DataFrame()

    panel_cache: dict[tuple, tuple] = {}
    sec_rows = []
    p0 = 0.05

    for _, r in df_sel.iterrows():
        try:
            a = ad.read_h5ad(str(r["path"]))
            xy = get_spatial_coords(a)
            if xy is None: continue
            X = ensure_counts_csr(a.layers["counts"] if "counts" in a.layers else (a.raw.X if (a.raw is not None and a.raw.shape == a.shape) else a.X))
            if "feature_name" in a.var.columns and str(a.var_names[0]).startswith("ENSG"):
                a.var_names = a.var["feature_name"].astype(str).to_numpy()
            a.var_names = pd.Index(a.var_names.astype(str))
            dup = a.var_names.duplicated()
            if dup.any():
                X = X[:, ~dup]; a = a[:, ~dup]
            sp_genes = a.var_names

            ng = np.asarray((X > 0).sum(axis=1)).ravel()
            min_g = 15 if len(sp_genes) < 2000 else 30
            keep = ng >= min_g
            if keep.sum() < 250: continue
            X = X[keep, :]; xy = xy[keep]
            if X.shape[0] > 5000:
                cx, cy = np.median(xy[:, 0]), np.median(xy[:, 1])
                crop = np.sort(np.argsort((xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2)[:5000])
                X = X[crop, :]; xy = xy[crop]

            shared = sorted(set(sp_genes) & set(hca_genes))
            if len(shared) < 80: continue
            pkey = (len(shared), shared[0], shared[-1], shared[len(shared) // 2])
            if pkey not in panel_cache:
                X_h_sh = np.log1p(ad_hca[:, shared].X.toarray().astype(np.float32) / lib_hca[:, None] * 1e4)
                if len(shared) > 1500:
                    top_idx = np.sort(np.argsort(X_h_sh.var(axis=0))[-1500:])
                    shared_use = [shared[j] for j in top_idx]
                    X_h_sh = X_h_sh[:, top_idx]
                else:
                    shared_use = shared
                Z_h_sh, _ = zscore_cols(X_h_sh)
                svd = TruncatedSVD(n_components=min(30, Z_h_sh.shape[1] - 1), random_state=0)
                emb_h = svd.fit_transform(Z_h_sh).astype(np.float32)
                nn_h = NearestNeighbors(n_neighbors=15, metric="cosine", n_jobs=2).fit(emb_h)
                panel_cache[pkey] = (shared_use, svd, nn_h)

            shared_use, svd, nn_h = panel_cache[pkey]
            sp_g_map = {g: i for i, g in enumerate(sp_genes)}
            sh_cols = np.array([sp_g_map[g] for g in shared_use], dtype=np.int32)
            lib_sp = np.asarray(X.sum(axis=1)).ravel().astype(np.float32) + 1e-6
            Z_sp_sh, _ = zscore_cols(np.log1p(X[:, sh_cols].toarray().astype(np.float32) / lib_sp[:, None] * 1e4))
            emb_sp = svd.transform(Z_sp_sh).astype(np.float32)

            dists, idxs = nn_h.kneighbors(emb_sp)
            w_nn = 1.0 / np.clip(dists, 1e-3, None)
            w_nn /= w_nn.sum(axis=1, keepdims=True)
            rows = np.repeat(np.arange(X.shape[0]), 15)
            W_imp = sp.csr_matrix((w_nn.ravel().astype(np.float32), (rows, idxs.ravel())), shape=(X.shape[0], X_hca_lr.shape[0]))
            Z_imp, val_imp = zscore_cols((W_imp @ X_hca_lr).astype(np.float32))

            Z_meas = np.zeros_like(Z_imp)
            val_meas = np.zeros(len(hca_lr), dtype=bool)
            w_g = np.zeros(len(hca_lr), dtype=np.float32)

            meas_in_hca = [(g, sp_g_map[g], hca_g_to_i[g]) for g in hca_lr if g in sp_g_map]
            med_lr_det = np.nan
            if meas_in_hca:
                sp_idx_m = np.array([t[1] for t in meas_in_hca], dtype=np.int32)
                hc_idx_m = np.array([t[2] for t in meas_in_hca], dtype=np.int32)
                Xm_raw = X[:, sp_idx_m].toarray().astype(np.float32)
                p_det = (Xm_raw > 0).mean(axis=0).astype(np.float32)
                med_lr_det = float(np.median(p_det))
                Zm_sub, vm_sub = zscore_cols(np.log1p(Xm_raw / lib_sp[:, None] * 1e4))
                Z_meas[:, hc_idx_m] = Zm_sub
                val_meas[hc_idx_m] = vm_sub
                w_g[hc_idx_m] = np.where(vm_sub, p_det / (p_det + p0), 0.0)

            Z_blend, val_blend = zscore_cols(w_g[None, :] * Z_meas + (1.0 - w_g[None, :]) * Z_imp)
            W_sp = build_W(xy, k=15)
            sc_meas = spatialdm_scores(Z_meas, val_meas, W_sp, ia_all, ib_all)
            sc_imp  = spatialdm_scores(Z_imp,  val_imp,  W_sp, ia_all, ib_all)
            sc_bld  = spatialdm_scores(Z_blend, val_blend, W_sp, ia_all, ib_all)

            ok_m = np.isfinite(sc_meas)
            ok_i = np.isfinite(sc_imp)
            ok_b = np.isfinite(sc_bld)
            if (y_all[ok_m] == 1).sum() < 15 or (y_all[ok_m] == 0).sum() < 15:
                continue
            auc_m = float(roc_auc_score(y_all[ok_m], sc_meas[ok_m]))
            auc_i = float(roc_auc_score(y_all[ok_m & ok_i], sc_imp[ok_m & ok_i]))
            auc_b = float(roc_auc_score(y_all[ok_m & ok_b], sc_bld[ok_m & ok_b]))
            auc_ball = float(roc_auc_score(y_all[ok_b], sc_bld[ok_b]))

            sec_rows.append({
                "organ": org, "platform": str(r["plat"]), "accession": str(r["accession"]), "sample_id": str(r["sample_id"]),
                "n_panel_genes": len(sp_genes), "med_lr_det_rate": round(med_lr_det, 4),
                "n_meas_pairs": int(ok_m.sum()), "n_all_pairs": int(ok_b.sum()),
                "auc_meas": auc_m, "auc_imp_on_meas": auc_i, "auc_blend_on_meas": auc_b, "auc_blend_all": auc_ball,
            })
        except Exception:
            continue

    print(f"  [{org:11s}] Scored {len(sec_rows):>3} non-Xenium sections in {time.time()-t0:.0f}s", flush=True)
    return sec_rows


if __name__ == "__main__":
    t_start = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for rows in ex.map(process_organ, list(ORGAN_RGX.keys())):
            all_rows.extend(rows)

    df_other = pd.DataFrame(all_rows)
    df_other.to_csv(OUT_DIR / "all_nonxenium_imputation_sections.csv", index=False)

    # Combine with our 803 Xenium sections for a complete 9-platform comparison!
    df_x = pd.read_csv(OUT_DIR / "xenium_806_imputation_sections.csv")
    df_x = df_x.rename(columns={"panel_type": "platform"})
    df_all = pd.concat([
        df_x[["organ", "platform", "n_meas_pairs", "n_all_pairs", "auc_meas", "auc_imp_on_meas", "auc_blend_on_meas", "auc_blend_all"]],
        df_other[["organ", "platform", "n_meas_pairs", "n_all_pairs", "auc_meas", "auc_imp_on_meas", "auc_blend_on_meas", "auc_blend_all"]],
    ], ignore_index=True)
    df_all.to_csv(OUT_DIR / "all_platforms_imputation_sections.csv", index=False)

    print(f"\n================ ALL-PLATFORM HCA IMPUTATION BENCHMARK ({len(df_all)} sections, {time.time()-t_start:.0f}s) ================")
    summ = []
    for plat, g in df_all.groupby("platform"):
        ok = g.dropna(subset=["auc_meas", "auc_blend_on_meas"])
        if len(ok) < 3: continue
        pv = wilcoxon(ok["auc_blend_on_meas"], ok["auc_meas"]).pvalue if len(ok) >= 5 else np.nan
        delta = float((ok["auc_blend_on_meas"] - ok["auc_meas"]).median())
        pct_win = float((ok["auc_blend_on_meas"] > ok["auc_meas"]).mean() * 100)
        summ.append({
            "platform": plat, "n_sec": len(ok),
            "med_meas": round(float(ok["auc_meas"].median()), 4),
            "med_imp": round(float(ok["auc_imp_on_meas"].median()), 4),
            "med_blend": round(float(ok["auc_blend_on_meas"].median()), 4),
            "delta_blend": round(delta, 4),
            "pct_improved": round(pct_win, 1),
            "wilcoxon_p": pv,
        })
    sdf = pd.DataFrame(summ).sort_values("delta_blend", ascending=False)
    sdf.to_csv(OUT_DIR / "all_platforms_imputation_summary.csv", index=False)
    print(sdf.to_string(index=False))

    # Plot clean all-platform comparison!
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=250, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.30})
    INK, C_M, C_I, C_B = "#1E222B", "#3B6FA0", "#C4454D", "#2A8C82"

    plats_ord = sdf["platform"].tolist()
    x = np.arange(len(plats_ord))
    w = 0.26
    ax1.bar(x - w, sdf["med_meas"],  width=w, color=C_M, alpha=0.9, label="Measured (raw spatial)")
    ax1.bar(x,     sdf["med_imp"],   width=w, color=C_I, alpha=0.9, label="HCA Imputed (100%)")
    ax1.bar(x + w, sdf["med_blend"], width=w, color=C_B, alpha=0.9, label="Adaptive Blended")
    ax1.axhline(0.5, color="#9AA2B2", ls="--", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r.platform}\n(n={r.n_sec})" for r in sdf.itertuples()], fontsize=7.0, fontweight="bold", rotation=18, ha="right")
    ax1.set_ylim(0.48, max(sdf["med_blend"].max(), sdf["med_meas"].max()) + 0.045)
    ax1.set_ylabel("Median within-section SpatialDM AUROC", fontsize=8.2, fontweight="bold", color=INK)
    ax1.set_title(f"a  Measured vs HCA-Imputed vs Adaptive Blended ({len(df_all)} sections)", fontsize=8.6, fontweight="bold", loc="left", pad=8, color=INK)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel b: ΔAUROC (Adaptive Blended − Measured) per platform with % sections improved
    y = np.arange(len(sdf))
    cols_d = [C_B if v > 0 else "#C4454D" for v in sdf["delta_blend"]]
    ax2.barh(y, sdf["delta_blend"], color=cols_d, height=0.62, alpha=0.9)
    ax2.axvline(0, color=INK, lw=0.9)
    for yi, r in zip(y, sdf.itertuples()):
        st = "***" if pd.notna(r.wilcoxon_p) and r.wilcoxon_p < 1e-3 else ("**" if pd.notna(r.wilcoxon_p) and r.wilcoxon_p < 1e-2 else ("*" if pd.notna(r.wilcoxon_p) and r.wilcoxon_p < 0.05 else ""))
        off = 0.0012 if r.delta_blend >= 0 else -0.0012
        ha = "left" if r.delta_blend >= 0 else "right"
        ax2.text(r.delta_blend + off, yi, f"{r.delta_blend:+.3f} ({r.pct_improved:.0f}% up) {st}",
                 va="center", ha=ha, fontsize=6.6, fontweight="bold" if st else "normal", color=INK)
    ax2.set_yticks(y); ax2.set_yticklabels(sdf["platform"].tolist(), fontsize=7.4, fontweight="bold", color=INK)
    ax2.set_xlim(min(-0.015, sdf["delta_blend"].min() - 0.018), sdf["delta_blend"].max() + 0.025)
    ax2.set_xlabel("Median ΔAUROC (Adaptive Blended − Measured)", fontsize=8.2, fontweight="bold", color=INK)
    ax2.set_title("b  AUROC lift from Empirical-Bayes Adaptive Blending", fontsize=8.6, fontweight="bold", loc="left", pad=8, color=INK)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "all_platforms_imputation_auroc.png", dpi=250)
    plt.close(fig)
    print(f"Saved {OUT_DIR}/all_platforms_imputation_auroc.png", flush=True)
