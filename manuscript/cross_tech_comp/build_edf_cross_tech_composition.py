#!/usr/bin/env python3
"""
Build redesigned 4-panel Cross-Technology Cell-Type Composition figure
(EDF_CROSS_TECH_COMPOSITION.{png,pdf}):
  a. Real 2D cross-technology integration UMAP (Intestine: Droplet scRNA + Spatial Atera,
     Xenium, CosMx on 3,897 shared genes) colored by Technology (left) & Lineage (right).
  b. Harmonisation workflow schematic (Per-dataset z-scaling -> Shared Reference PCA ->
     CellHint bidirectional matching -> Study-level Compositional CLR).
  c. Cell-type Lineage x Organ heatmap (9 organs x 9 lineages, 3,439 samples: 1,176 spatial
     + 2,263 droplet; ΔCLR = Spatial − Droplet scRNA + Pan-organ median).
  d. Every fine cell type forest plot (all 27 harmonised PANGEA Level 1 cell types across
     136 spatial studies vs 81 droplet studies; median ΔCLR + 95% bootstrap CI).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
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
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1E222B"
MUT = "#5A6070"
GRID = "#ECEEF2"
C_SP = "#B23A48"   # Crimson = Spatial higher
C_DR = "#3B6FA0"   # Cobalt = Droplet higher
C_TEAL = "#2A8C82"
C_PURP = "#6B4E9B"
C_GOLD = "#C98A2E"

# Load all precomputed tables
u_df = pd.read_parquet(BASE / "panatlas_integration_umap.parquet")
milo_df = pd.read_csv(BASE / "milo_nhoods.csv")
df_dc = pd.read_csv(BASE / "panorgan_dclr_summary.csv")
df_raw = pd.read_csv(BASE / "panorgan_cross_tech_samples.csv")
df_cxg = pd.read_csv(BASE / "cross_tech_harmonised_samples.csv")
kid_d = df_cxg[(df_cxg["organ"] == "Kidney normal") & (df_cxg["modality"].str.startswith("Droplet"))].copy()
kid_d["organ"] = "Kidney"
df_raw = df_raw[~((df_raw["organ"] == "Kidney") & (df_raw["modality"].str.startswith("Droplet")))]
df_raw = pd.concat([df_raw, kid_d], ignore_index=True)

df_for = pd.read_csv(BASE / "panorgan_fine_celltypes_forest.csv")
df_for = df_for.sort_values("delta_clr", ascending=True).reset_index(drop=True)  # bottom=Droplet, top=Spatial

ORG_ORD = ["Lung", "Brain", "Intestine", "Kidney", "Skin", "Breast", "Liver", "Pancreas", "Bone marrow"]
ALL_LINS = ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme", "Neuron", "Glia"]

LIN_PAL = {
    "Epithelial":   "#E8B84B",
    "Fibroblast":   "#59A14F",
    "Mural/Muscle": "#9C755F",
    "Endothelial":  "#76B7B2",
    "T/NK":         "#E15759",
    "B/Plasma":     "#F28E2B",
    "Myeloid":      "#4E79A7",
    "Neuron":       "#B07AA1",
    "Glia":         "#BAB0AC",
    "Other":        "#CBD0DA",
}

TECH_PAL = {
    "Droplet scRNA": "#3B6FA0",
    "Xenium":        "#2A8C82",
    "CosMx":         "#E08E2B",
    "Stereo-seq":    "#6B4E9B",
    "Atera":         "#B23A48",
    "Slide-seq":     "#59A14F",
}


def pstars(p):
    if pd.isna(p): return ""
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return ""


# ── Build Figure (2 rows x 2 columns: Top = a, b; Bottom = c, d) ───────────
fig = plt.figure(figsize=(18.0, 12.8), dpi=300)
outer = gridspec.GridSpec(2, 1, height_ratios=[0.84, 1.38], hspace=0.28, figure=fig,
                          left=0.055, right=0.985, top=0.955, bottom=0.055)

# ── ROW 1: Panel a (scVI Integration + Milo DA) + Panel b (CellHint Workflow) ─
row1 = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.44, 0.94], wspace=0.14, subplot_spec=outer[0])

# Panel a: 3 side-by-side UMAPs (Technology | Harmonised Lineage | Milo DA)
a_gs = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[1.0, 1.0, 1.08], wspace=0.07, subplot_spec=row1[0])
ax_a1 = fig.add_subplot(a_gs[0])
ax_a2 = fig.add_subplot(a_gs[1])
ax_a3 = fig.add_subplot(a_gs[2])

rng_u = np.random.default_rng(0)
perm = rng_u.permutation(len(u_df))
u_shuf = u_df.iloc[perm].reset_index(drop=True)

for tech, col in TECH_PAL.items():
    m = u_shuf["platform"] == tech
    if m.any():
        ax_a1.scatter(u_shuf.loc[m, "umap1"], u_shuf.loc[m, "umap2"], s=0.38, color=col, alpha=0.45, linewidths=0, rasterized=True, label=tech)
ax_a1.set_xticks([]); ax_a1.set_yticks([])
ax_a1.set_xlabel("UMAP 1", fontsize=6.2, color=MUT); ax_a1.set_ylabel("UMAP 2", fontsize=6.2, color=MUT)
ax_a1.set_title(f"scVI integration ({len(u_df)/1000:.1f}K cells)", fontsize=7.0, fontweight="bold", color=INK, loc="left", pad=5)
leg_a1 = [Line2D([], [], ls="", marker="o", color=c, ms=3.4, label=t) for t, c in TECH_PAL.items()]
ax_a1.legend(handles=leg_a1, loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#D8DCE4",
             fontsize=4.7, handletextpad=0.12, columnspacing=0.42, borderpad=0.24)
for sp in ax_a1.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
ax_a1.text(-0.14, 1.07, "a", transform=ax_a1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

show_lins_u = ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid", "Neuron", "Glia"]
for lin in show_lins_u:
    m = u_shuf["lineage"] == lin
    if m.any():
        ax_a2.scatter(u_shuf.loc[m, "umap1"], u_shuf.loc[m, "umap2"], s=0.38, color=LIN_PAL[lin], alpha=0.52, linewidths=0, rasterized=True)
ax_a2.set_xticks([]); ax_a2.set_yticks([])
ax_a2.set_xlabel("UMAP 1", fontsize=6.2, color=MUT)
ax_a2.set_title("Harmonised lineages (9 organs)", fontsize=7.0, fontweight="bold", color=INK, loc="left", pad=5)
leg_a2 = [Line2D([], [], ls="", marker="o", color=LIN_PAL[l], ms=3.4, label=l) for l in show_lins_u]
ax_a2.legend(handles=leg_a2, loc="lower left", ncol=3, frameon=True, facecolor="white", edgecolor="#D8DCE4",
             fontsize=4.5, handletextpad=0.10, columnspacing=0.36, borderpad=0.22)
for sp in ax_a2.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)

# Panel a3: Milo differential abundance (edgeR, ~ organ + modality) on scVI UMAP
ax_a3.scatter(u_shuf["umap1"], u_shuf["umap2"], s=0.25, color="#E4E7EE", alpha=0.45, linewidths=0, rasterized=True, zorder=1)
fdr_col = "SpatialFDR" if "SpatialFDR" in milo_df.columns else "FDR"
ns_m = milo_df[milo_df[fdr_col] >= 0.05]
sig_m = milo_df[milo_df[fdr_col] < 0.05].copy()
sig_m = sig_m.reindex(sig_m["logFC"].abs().sort_values().index)  # draw strongest logFC on top

sz_scale = lambda s: np.clip(s * 0.14, 5.0, 32.0)
ax_a3.scatter(ns_m["umap1"], ns_m["umap2"], s=sz_scale(ns_m["nhood_size"]),
              facecolor="#D8DCE4", edgecolor="#9AA2B2", lw=0.3, alpha=0.45, zorder=2)
sc_milo = ax_a3.scatter(sig_m["umap1"], sig_m["umap2"], s=sz_scale(sig_m["nhood_size"]),
                        c=np.clip(sig_m["logFC"], -3.5, 3.5), cmap=plt.cm.RdBu_r, vmin=-3.5, vmax=3.5,
                        edgecolor="#222630", lw=0.28, alpha=0.90, zorder=3)
ax_a3.set_xticks([]); ax_a3.set_yticks([])
ax_a3.set_xlabel("UMAP 1", fontsize=6.2, color=MUT)
ax_a3.set_title(f"Milo DA ({len(sig_m)}/{len(milo_df)} nhoods, FDR<0.05)", fontsize=6.9, fontweight="bold", color=INK, loc="left", pad=5)
for sp in ax_a3.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
cb_m = plt.colorbar(sc_milo, ax=ax_a3, fraction=0.046, pad=0.025)
cb_m.set_label("Milo logFC (Red=Spatial, Blue=Droplet)", fontsize=5.3, color=INK)
cb_m.ax.tick_params(labelsize=5.0)
ax_a3.text(0.03, 0.03, "Grey = NS · size = nhood N", transform=ax_a3.transAxes,
           fontsize=4.7, color=MUT, ha="left", va="bottom",
           bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#D8DCE4", lw=0.5, alpha=0.9))

# Panel b: Clean CellHint & Cross-Technology Harmonisation Workflow schematic
ax_b = fig.add_subplot(row1[1])
ax_b.set_xlim(0, 10.15); ax_b.set_ylim(-0.05, 6.2)
ax_b.axis("off")
ax_b.set_title("CellHint & shared-PCA harmonisation workflow (zero label-taxonomy bias)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=5)
ax_b.text(-0.04, 1.07, "b", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

def _box(ax, x, y, w, h, title, body, fc, ec, title_col=INK):
    p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.14,rounding_size=0.18",
                                facecolor=fc, edgecolor=ec, lw=1.15, zorder=2)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 0.34, title, ha="center", va="top", fontsize=6.7, fontweight="bold", color=title_col, zorder=3)
    ax.text(x + w/2, y + h/2 - 0.24, body, ha="center", va="center", fontsize=5.8, color=INK, linespacing=1.28, zorder=3)

# Step 1 (two stacked input boxes on left)
_box(ax_b, 0.15, 3.55, 2.25, 2.15, "HSA Spatial (in situ)",
     "1,182 single-cell sections\n149 studies, 9 organs\nXenium · CosMx · MERFISH\nSlide-seq · Stereo-seq · Atera",
     "#FDF4F5", C_SP, C_SP)
_box(ax_b, 0.15, 0.65, 2.25, 2.15, "Droplet Atlases",
     "2,263 primary adult samples\n21.6M cells (scBaseCount,\nPANGEA & CELLxGENE)\nscRNA-seq & snRNA-seq",
     "#F2F6FB", C_DR, C_DR)

# Step 2 (Scale + Shared PCA)
_box(ax_b, 2.95, 1.55, 2.05, 3.20, "1. Platform Alignment",
     "Shared gene intersection\n\nIndependent per-dataset\nz-scaling (removes\nplatform count shift)\n\nProjection onto matched\nreference PCA (25 PCs)",
     "#F7F8FA", "#7C8698", INK)

# Step 3 (CellHint Bidirectional Harmonisation)
_box(ax_b, 5.55, 1.55, 2.05, 3.20, "2. CellHint Matching",
     "Bidirectional cell-to-type\ncosine distances:\n• '=' 1-to-1 match\n• '∈' fine-to-coarse subset\n• '∩' flag misannotations\n\nUnified 27 fine types\n& 9 major lineages",
     "#F2FAF8", C_TEAL, C_TEAL)

# Step 4 (Compositional CLR Test)
_box(ax_b, 8.10, 1.55, 1.78, 3.20, "3. Compositional CLR",
     "Study-level proportions\n(no cell-pooling bias)\n\nCLR transform removes\nsum-to-1 distortion\n\nΔCLR = Spatial − Droplet\n+ 95% bootstrap CI",
     "#F8F5FC", C_PURP, C_PURP)

# Arrows connecting workflow boxes
arr_kw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#5A6070", lw=1.1, zorder=4)
ax_b.annotate("", xy=(2.90, 3.85), xytext=(2.45, 4.45), arrowprops=arr_kw)
ax_b.annotate("", xy=(2.90, 2.45), xytext=(2.45, 1.75), arrowprops=arr_kw)
ax_b.annotate("", xy=(5.50, 3.15), xytext=(5.05, 3.15), arrowprops=arr_kw)
ax_b.annotate("", xy=(8.05, 3.15), xytext=(7.65, 3.15), arrowprops=arr_kw)

# Bottom validation strip inside Panel b (2-line wrapped, zero clipping)
ax_b.text(5.05, 0.22,
          "Validated on 11 benchmark sections (Atera & Xenium 5K): CellHint per-dataset scaled PCA lifts\ncross-platform lineage accuracy from 18–74% to 70–86% (76–96% at conf ≥ 0.8) & flags CellTypist errors.",
          ha="center", va="center", fontsize=5.55, style="italic", color=MUT, linespacing=1.22,
          bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8F9FB", edgecolor="#D8DCE4", lw=0.7))

# ── ROW 2: Panel c (Lineage x Organ Heatmap) + Panel d (Every Cell Type Forest Plot) ──
row2 = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[0.18, 1.18, 1.12], wspace=0.34, subplot_spec=outer[1])
ax_c = fig.add_subplot(row2[1])
ax_d = fig.add_subplot(row2[2])

# Panel c: Lineage x Organ ΔCLR heatmap (9 organs x 9 lineages + Pan-organ median)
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
ax_c.set_title("Lineage × Organ capture bias (ΔCLR = Spatial − Droplet scRNA; 3,439 samples)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_c.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)

cb_c = plt.colorbar(im_c, ax=ax_c, fraction=0.028, pad=0.02)
cb_c.set_label("ΔCLR (Red = Spatial higher, Blue = Droplet higher)", fontsize=6.1, color=INK)
cb_c.ax.tick_params(labelsize=5.8)
ax_c.text(-0.28, 1.05, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel d: Every fine cell type forest plot (all 27 cell types, median ΔCLR + 95% bootstrap CI)
ax_d.axvline(0, color=INK, lw=0.95, ls="--", zorder=2)
ax_d.axvspan(0, 3.6, color="#FDF6F6", alpha=0.65, zorder=0)
ax_d.axvspan(-3.6, 0, color="#F4F8FD", alpha=0.65, zorder=0)

yf = np.arange(len(df_for))
for yi, (_, r) in zip(yf, df_for.iterrows()):
    est, lo, hi, pv = float(r["delta_clr"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["pval"])
    sig = pv < 0.05
    if est > 0:
        col = C_SP if sig else "#D48891"
    else:
        col = C_DR if sig else "#8AA7C7"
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
ax_d.set_title("Every cell type: Spatial vs Droplet capture across 9 organs (27 cell types)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=8)
ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)
ax_d.grid(axis="x", color=GRID, lw=0.5); ax_d.set_axisbelow(True)
ax_d.text(-0.26, 1.05, "d", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"EDF_CROSS_TECH_COMPOSITION.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved redesigned 4-panel {OUT}/EDF_CROSS_TECH_COMPOSITION.{{png,pdf}}")
