#!/usr/bin/env python3
"""
Build 10-organ Cross-Technology Cell-Type Composition figure
(EDF_CROSS_TECH_COMPOSITION.{png,pdf}):
  a, b. Per-organ ZINB scVI integration (top of each pair) and Milo edgeR differential
        abundance (bottom of each pair) across ALL 10 human organs with high-plex segmented
        single-cell spatial coverage (Xenium 5K, Visium HD cells, Atera WTA) + canonical
        HCA / CELLxGENE droplet atlases:
          Block 1: Intestine, Lung, Kidney, Breast, Skin
          Block 2: Brain, Lymphoid, Bone marrow, Ovary, Pancreas
  c. Pan-organ Cell-type Lineage x Organ capture bias heatmap (9 organs x 9 lineages,
     3,439 samples: 1,176 spatial + 2,263 droplet; ΔCLR = Spatial − Droplet scRNA).
  d. Every fine cell type forest plot (all 27 harmonised PANGEA Level 1 cell types across
     136 spatial studies vs 81 droplet studies; median ΔCLR + 95% bootstrap CI).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp")
P4 = BASE / "per_organ_zinb_coral"
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1E222B"
MUT = "#5A6070"
GRID = "#ECEEF2"
C_SP = "#B23A48"
C_DR = "#3B6FA0"

ORGANS_TOP = [
    ("Intestine",   "Intestine",   "HCA Gut Atlas"),
    ("Lung",        "Lung",        "HLCA (Sikkema)"),
    ("Kidney",      "Kidney",      "KPMP Kidney"),
    ("Breast",      "Breast",      "HBCA (Reed/Kumar)"),
    ("Skin",        "Skin",        "HCA Skin Atlas"),
]
ORGANS_BOT = [
    ("Brain",       "Brain",       "Brain snRNA Atlas"),
    ("Lymphoid",    "Lymphoid",    "CXG Lymphoid"),
    ("Bone_marrow", "Bone marrow", "CXG Bone Marrow"),
    ("Ovary",       "Ovary",       "CXG Ovary"),
    ("Pancreas",    "Pancreas",    "CXG Pancreas"),
]

PLAT_PAL = {
    "HCA scRNA":         "#3B6FA0",
    "HCA snRNA":         "#204E78",
    "Xenium 5K":         "#2A8C82",
    "Visium HD (cells)": "#6B4E9B",
    "Atera":             "#B23A48",
}

df_dc = pd.read_csv(BASE / "panorgan_dclr_summary.csv")
df_raw = pd.read_csv(BASE / "panorgan_cross_tech_samples.csv")
df_cxg = pd.read_csv(BASE / "cross_tech_harmonised_samples.csv")
kid_d = df_cxg[(df_cxg["organ"] == "Kidney normal") & (df_cxg["modality"].str.startswith("Droplet"))].copy()
kid_d["organ"] = "Kidney"
df_raw = df_raw[~((df_raw["organ"] == "Kidney") & (df_raw["modality"].str.startswith("Droplet")))]
df_raw = pd.concat([df_raw, kid_d], ignore_index=True)

df_for = pd.read_csv(BASE / "panorgan_fine_celltypes_forest.csv")
df_for = df_for.sort_values("delta_clr", ascending=True).reset_index(drop=True)

ORG_ORD = ["Lung", "Brain", "Intestine", "Kidney", "Skin", "Breast", "Liver", "Pancreas", "Bone marrow"]
ALL_LINS = ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme", "Neuron", "Glia"]


def pstars(p):
    if pd.isna(p): return ""
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return ""


fig = plt.figure(figsize=(18.4, 19.6), dpi=300)
outer = gridspec.GridSpec(
    3, 1, height_ratios=[1.18, 1.18, 1.24], hspace=0.22, figure=fig,
    left=0.055, right=0.955, top=0.958, bottom=0.038,
)

rng = np.random.default_rng(0)
sc_milo_last = None


def draw_organ_block(spec, organs, panel_top_lbl, panel_bot_lbl):
    global sc_milo_last
    blk = gridspec.GridSpecFromSubplotSpec(2, 5, hspace=0.22, wspace=0.10, subplot_spec=spec)
    for ci, (key, disp, hca_lbl) in enumerate(organs):
        u = pd.read_parquet(P4 / f"{key.lower()}_scvi_umap.parquet")
        m = pd.read_csv(P4 / f"{key.lower()}_milo_nhoods.csv")
        fdr_col = "SpatialFDR" if "SpatialFDR" in m.columns else "FDR"
        sig = m[m[fdr_col] < 0.05].copy()
        ns = m[m[fdr_col] >= 0.05]
        sig = sig.reindex(sig["logFC"].abs().sort_values().index)
        u_sh = u.iloc[rng.permutation(len(u))]

        ax_t = fig.add_subplot(blk[0, ci])
        for plat, col in PLAT_PAL.items():
            mask = u_sh["platform"] == plat
            if mask.any():
                ax_t.scatter(u_sh.loc[mask, "umap1"], u_sh.loc[mask, "umap2"],
                             s=0.30, color=col, alpha=0.45, lw=0, rasterized=True)
        ax_t.set_xticks([]); ax_t.set_yticks([])
        n_sp_sec = int(u[u["modality"] == "HSA Spatial"]["donor_id"].nunique())
        ax_t.set_title(f"{disp} — {hca_lbl}\n({len(u)/1000:.1f}K cells · {n_sp_sec} spatial sec.)",
                       fontsize=7.0, fontweight="bold", color=INK, pad=4)
        for sp in ax_t.spines.values():
            sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
        if ci == 0:
            ax_t.set_ylabel("ZINB scVI UMAP\n(by platform)", fontsize=6.4, fontweight="bold", color=INK)
            if panel_top_lbl:
                ax_t.text(-0.18, 1.14, panel_top_lbl, transform=ax_t.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

        ax_b = fig.add_subplot(blk[1, ci])
        ax_b.scatter(u_sh["umap1"], u_sh["umap2"], s=0.18, color="#E4E7EE", alpha=0.42, lw=0, rasterized=True, zorder=1)
        sz = lambda s: np.clip(s * 0.13, 4.0, 24.0)
        ax_b.scatter(ns["umap1"], ns["umap2"], s=sz(ns["nhood_size"]),
                     facecolor="#D8DCE4", edgecolor="#9AA2B2", lw=0.22, alpha=0.42, zorder=2)
        sc_m = ax_b.scatter(sig["umap1"], sig["umap2"], s=sz(sig["nhood_size"]),
                            c=np.clip(sig["logFC"], -5.0, 5.0), cmap=plt.cm.RdBu_r, vmin=-5.0, vmax=5.0,
                            edgecolor="#222630", lw=0.20, alpha=0.88, zorder=3)
        sc_milo_last = sc_m
        ax_b.set_xticks([]); ax_b.set_yticks([])
        ax_b.set_title(f"Milo DA: {len(sig)}/{len(m)} (FDR<0.05)", fontsize=6.3, color=MUT, pad=3)
        for sp in ax_b.spines.values():
            sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
        if ci == 0:
            ax_b.set_ylabel("Milo DA (edgeR)\nRed=Spatial, Blue=HCA", fontsize=6.4, fontweight="bold", color=INK)
            if panel_bot_lbl:
                ax_b.text(-0.18, 1.09, panel_bot_lbl, transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)


draw_organ_block(outer[0], ORGANS_TOP, "a", "b")
draw_organ_block(outer[1], ORGANS_BOT, "", "")

# Shared platform legend at very top
leg_handles = [Line2D([], [], ls="", marker="o", color=c, ms=4.8, label=p) for p, c in PLAT_PAL.items()]
fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.505, 0.992), ncol=5,
           frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=7.5, handletextpad=0.28, columnspacing=1.3)

# Shared Milo colorbar on right spanning the two organ blocks
cax_m = fig.add_axes([0.962, 0.44, 0.0095, 0.28])
cb_m = fig.colorbar(sc_milo_last, cax=cax_m)
cb_m.set_label("Milo logFC (Red=Spatial, Blue=HCA/CXG)", fontsize=6.6, color=INK)
cb_m.ax.tick_params(labelsize=5.8)

# ── ROW 3: Panel c (Lineage x Organ Heatmap) + Panel d (27 Cell Types Forest Plot) ──
row3 = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[0.16, 1.18, 1.14], wspace=0.34, subplot_spec=outer[2])
ax_c = fig.add_subplot(row3[1])
ax_d = fig.add_subplot(row3[2])

sc_dc = df_dc[df_dc["dplat"] == "Droplet scRNA"]
mat_c = np.full((len(ORG_ORD) + 1, len(ALL_LINS)), np.nan)
pmat_c = np.full((len(ORG_ORD) + 1, len(ALL_LINS)), np.nan)
row_lbls_c = []
for ri, org in enumerate(ORG_ORD):
    sub = sc_dc[sc_dc["organ"] == org].set_index("lineage")
    n_sp = int(df_raw[(df_raw["organ"] == org) & (df_raw["modality"] == "Spatial")].shape[0])
    n_dr = int(df_raw[(df_raw["organ"] == org) & (df_raw["platform"] == "Droplet scRNA")].shape[0])
    row_lbls_c.append(f"{org} ({n_sp} sp / {n_dr} dr)")
    for ci, l in enumerate(ALL_LINS):
        if l in sub.index:
            mat_c[ri, ci] = float(sub.loc[l, "delta_clr"])
            pmat_c[ri, ci] = float(sub.loc[l, "pval"])

row_lbls_c.append("Pan-organ median")
for ci in range(len(ALL_LINS)):
    cv = mat_c[:len(ORG_ORD), ci]
    cv = cv[np.isfinite(cv)]
    if len(cv):
        mat_c[len(ORG_ORD), ci] = float(np.median(cv))

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F1F3F7")
im_c = ax_c.imshow(np.clip(mat_c, -3.2, 3.2), cmap=cmap, vmin=-3.2, vmax=3.2, aspect="auto")
for ri in range(len(ORG_ORD) + 1):
    for ci in range(len(ALL_LINS)):
        v, pv = mat_c[ri, ci], pmat_c[ri, ci]
        if pd.notna(v):
            st = pstars(pv) if ri < len(ORG_ORD) else ""
            tc = "white" if abs(v) >= 1.8 else INK
            txt = f"{v:+.1f}\n{st}" if st else f"{v:+.1f}"
            ax_c.text(ci, ri, txt, ha="center", va="center", fontsize=5.8,
                      fontweight="bold" if (st or ri == len(ORG_ORD) or abs(v) >= 1.2) else "normal",
                      color=tc, linespacing=0.84)

ax_c.axhline(len(ORG_ORD) - 0.5, color=INK, lw=1.3, zorder=5)
ax_c.set_xticks(np.arange(len(ALL_LINS)))
ax_c.set_xticklabels(ALL_LINS, fontsize=6.6, fontweight="bold", rotation=26, ha="right", color=INK)
ax_c.set_yticks(np.arange(len(row_lbls_c)))
ax_c.set_yticklabels(row_lbls_c, fontsize=6.5, color=INK)
ax_c.get_yticklabels()[-1].set_fontweight("bold")
ax_c.set_title("Lineage × Organ capture bias (ΔCLR = Spatial − Droplet scRNA; 3,439 samples)",
               fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_c.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)

cb_c = plt.colorbar(im_c, ax=ax_c, fraction=0.028, pad=0.02)
cb_c.set_label("ΔCLR (Red = Spatial higher, Blue = Droplet higher)", fontsize=6.1, color=INK)
cb_c.ax.tick_params(labelsize=5.8)
ax_c.text(-0.28, 1.05, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

ax_d.axvline(0, color=INK, lw=0.95, ls="--", zorder=2)
ax_d.axvspan(0, 3.6, color="#FDF6F6", alpha=0.65, zorder=0)
ax_d.axvspan(-3.6, 0, color="#F4F8FD", alpha=0.65, zorder=0)

yf = np.arange(len(df_for))
for yi, (_, r) in zip(yf, df_for.iterrows()):
    est, lo, hi, pv = float(r["delta_clr"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pval"])
    sig = pv < 0.05
    col = (C_SP if sig else "#D48891") if est > 0 else (C_DR if sig else "#8AA7C7")
    ax_d.plot([lo, hi], [yi, yi], color=col, lw=1.45, zorder=3)
    ax_d.scatter([est], [yi], s=32 if sig else 20, color=col, edgecolor="white", lw=0.5, zorder=4)
    st = pstars(pv)
    if est >= 0:
        ax_d.text(hi + 0.08, yi, f"{est:+.2f} {st}", ha="left", va="center", fontsize=5.3,
                  fontweight="bold" if sig else "normal", color=C_SP if sig else MUT)
    else:
        ax_d.text(lo - 0.08, yi, f"{est:+.2f} {st}", ha="right", va="center", fontsize=5.3,
                  fontweight="bold" if sig else "normal", color=C_DR if sig else MUT)

ax_d.set_yticks(yf)
ax_d.set_yticklabels(df_for["fine_type"].tolist(), fontsize=6.2, color=INK)
ax_d.set_xlim(-3.85, 3.35)
ax_d.set_ylim(-0.9, len(df_for) + 0.6)
ax_d.text(-3.70, len(df_for) + 0.15, "← Captured more by Droplet scRNA", ha="left", va="center", fontsize=6.2, fontweight="bold", color=C_DR)
ax_d.text(3.20,  len(df_for) + 0.15, "Captured more by Spatial →", ha="right", va="center", fontsize=6.2, fontweight="bold", color=C_SP)
ax_d.set_xlabel("Pan-dataset ΔCLR (Spatial − Droplet scRNA; median & 95% bootstrap CI)", fontsize=7.0, color=INK)
ax_d.set_title("Every cell type: Spatial vs Droplet capture across 9 organs (27 cell types)",
               fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=8)
ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)
ax_d.grid(axis="x", color=GRID, lw=0.5); ax_d.set_axisbelow(True)
ax_d.text(-0.26, 1.05, "d", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"EDF_CROSS_TECH_COMPOSITION.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved 10-organ EDF 14 -> {OUT}/EDF_CROSS_TECH_COMPOSITION.{{png,pdf}}")
