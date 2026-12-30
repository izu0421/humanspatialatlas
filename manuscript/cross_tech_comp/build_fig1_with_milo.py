#!/usr/bin/env python3
"""
Compose updated Main Figure 1 preview (FIG1_with_milo.png):
  Top (a-d): Existing high-res FIG1.png (cycle, alluvial flow, funnel, human anatomogram)
  Bottom (e-f):
    e. Cross-technology ZINB scVI + GMM-CORAL integrated UMAP (representative 4-platform
       Intestine: HCA Gut + Xenium 5K + Visium HD cells + Atera; 72% mixed) colored by
       Platform (left) and Broad Cell-Type Lineage (right).
    f. Pan-atlas Milo DA beeswarm across all 10 organs (10,735 neighbourhoods · 387K cells)
       grouped into 10 universal broad lineages.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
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
CORAL = BASE / "per_organ_zinb_coral"
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")

# Load latest FIG1.png (8,439 samples) and trim outer whitespace cleanly
fig1_raw = mpimg.imread("/data/yzy21/yy/space_agent/hsa/manuscript/figures/FIG1_latest_8439.png")
if fig1_raw.ndim == 3:
    nonwhite = np.any(fig1_raw[:, :, :3] < 0.985, axis=2)
else:
    nonwhite = fig1_raw < 0.985
ys = np.where(nonwhite.any(axis=1))[0]
xs = np.where(nonwhite.any(axis=0))[0]
pad_px = 12
fig1_top = fig1_raw[max(0, ys[0]-pad_px):min(fig1_raw.shape[0], ys[-1]+pad_px),
                    max(0, xs[0]-pad_px):min(fig1_raw.shape[1], xs[-1]+pad_px)]
h_top, w_top = fig1_top.shape[:2]
aspect_top = h_top / w_top

# Load representative 4-platform Intestine GMM-CORAL UMAP + pan-atlas Milo summary
u_int = pd.read_parquet(CORAL / "intestine_scvi_umap.parquet")
import sys
sys.path.insert(0, str(BASE))
from build_panatlas_broad_milo import to_universal_lineage, ORGANS

u_int["lineage"] = [to_universal_lineage(c) for c in u_int["cell_type_scvi"]]

dfs = []
for org in ORGANS:
    d = pd.read_csv(CORAL / f"{org.lower()}_milo_nhoods.csv")
    d["organ"] = org
    d["lineage"] = [to_universal_lineage(c) for c in d["nhood_annotation"]]
    dfs.append(d)
all_m = pd.concat(dfs, ignore_index=True)
all_m = all_m[all_m["lineage"] != "EXCLUDE"].copy()
fdr_col = "SpatialFDR" if "SpatialFDR" in all_m.columns else "FDR"

INK, MUT, C_SP, C_DR, C_NS = "#1E222B", "#5A6070", "#C4454D", "#4A78B0", "#9CA3AF"
PLAT_PAL = {"HCA scRNA": "#3B6FA0", "Xenium 5K": "#2A8C82", "Visium HD (cells)": "#6B4E9B", "Atera": "#B23A48"}
LIN_PAL = {
    "Epithelial": "#E8B84B", "Fibroblast / Stroma": "#59A14F", "Mural / Smooth muscle": "#9C755F",
    "Endothelial": "#76B7B2", "T / NK / ILC": "#E15759", "B cell": "#F28E2B",
    "Plasma cell": "#D97706", "Myeloid / Heme": "#4E79A7", "Glia": "#8C6BB1",
}

fig_w = 14.2
top_h = fig_w * aspect_top * 0.88  # gentle vertical tightening while keeping crisp legibility
bot_h = 3.15
fig = plt.figure(figsize=(fig_w, top_h + bot_h + 0.25), dpi=300)
outer = gridspec.GridSpec(2, 1, height_ratios=[top_h, bot_h], hspace=0.032, figure=fig,
                          left=0.032, right=0.988, top=0.994, bottom=0.028)

# Top: existing Panels a-d (exact aspect preserved inside tight box)
ax_top = fig.add_subplot(outer[0])
ax_top.imshow(fig1_top, aspect="equal")
ax_top.axis("off")

# Bottom: Panel e (2 tight UMAPs) + clean gap + Panel f (Pan-atlas Milo beeswarm)
bot_outer = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.08, 1.04], wspace=0.25, subplot_spec=outer[1])
e_gs = gridspec.GridSpecFromSubplotSpec(1, 2, wspace=0.07, subplot_spec=bot_outer[0])
ax_e1 = fig.add_subplot(e_gs[0])
ax_e2 = fig.add_subplot(e_gs[1])
ax_f  = fig.add_subplot(bot_outer[1])

rng = np.random.default_rng(0)
perm = rng.permutation(len(u_int))
u_sh = u_int.iloc[perm]

for p, c in PLAT_PAL.items():
    m = u_sh["platform"] == p
    if m.any():
        ax_e1.scatter(u_sh.loc[m, "umap1"], u_sh.loc[m, "umap2"], s=0.35, color=c, alpha=0.45, lw=0, rasterized=True)
ax_e1.set_xticks([]); ax_e1.set_yticks([])
ax_e1.set_xlabel("UMAP 1", fontsize=6.8, color=MUT); ax_e1.set_ylabel("UMAP 2", fontsize=6.8, color=MUT)
ax_e1.set_title("Cross-technology integration (by platform)\nIntestine · 42.2K cells · 72% mixed", fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=4)
ax_e1.legend(handles=[Line2D([], [], ls="", marker="o", color=c, ms=4, label=p) for p, c in PLAT_PAL.items()],
             loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#D8DCE4", handletextpad=0.2)
for sp in ax_e1.spines.values(): sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
ax_e1.text(-0.08, 1.08, "e", transform=ax_e1.transAxes, fontsize=14, fontweight="bold", color=INK)

for l, c in LIN_PAL.items():
    m = u_sh["lineage"] == l
    if m.any():
        ax_e2.scatter(u_sh.loc[m, "umap1"], u_sh.loc[m, "umap2"], s=0.35, color=c, alpha=0.50, lw=0, rasterized=True)
ax_e2.set_xticks([]); ax_e2.set_yticks([])
ax_e2.set_xlabel("UMAP 1", fontsize=6.8, color=MUT)
ax_e2.set_title("Harmonised broad lineages\nZINB scVI + GMM-CORAL", fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=4)
ax_e2.legend(handles=[Line2D([], [], ls="", marker="o", color=c, ms=3.8, label=l.replace(" / Smooth muscle", "/SMC").replace(" / Stroma", "")) for l, c in LIN_PAL.items()],
             loc="lower right", ncol=2, fontsize=5.2, frameon=True, facecolor="white", edgecolor="#D8DCE4", handletextpad=0.15, columnspacing=0.4)
for sp in ax_e2.spines.values(): sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)

# Panel f: Pan-atlas broad Milo beeswarm (10 organs, 10,735 neighbourhoods)
meds = all_m.groupby("lineage")["logFC"].median().sort_values(ascending=True)
order = meds.index.tolist()
n_orgs = all_m.groupby("lineage")["organ"].nunique()

for xv, lw, col in [(-5, 0.55, "#D0D5DD"), (0, 0.85, "#4B5563"), (5, 0.55, "#D0D5DD")]:
    ax_f.axvline(xv, color=col, lw=lw, zorder=1)

for yi, lin in enumerate(order):
    g = all_m[all_m["lineage"] == lin]
    vals = np.clip(g["logFC"].to_numpy(), -7.5, 7.5)
    fdrs = g[fdr_col].to_numpy()
    vp = ax_f.violinplot([vals], positions=[yi], orientation="horizontal", widths=0.74,
                         showmeans=False, showmedians=False, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor("#B8BEC8"); b.set_edgecolor("#8C93A0"); b.set_linewidth(0.45); b.set_alpha(0.45); b.set_zorder(2)
    if len(vals) > 400:
        pick = rng.choice(len(vals), size=400, replace=False)
        v_p, f_p = vals[pick], fdrs[pick]
    else:
        v_p, f_p = vals, fdrs
    yj = np.clip(yi + rng.normal(0.0, 0.12, size=len(v_p)), yi - 0.28, yi + 0.28)
    is_sig = f_p < 0.05
    ax_f.scatter(v_p[~is_sig], yj[~is_sig], s=6.5, color=C_NS, alpha=0.45, zorder=3, rasterized=True)
    ax_f.scatter(v_p[is_sig & (v_p < 0)], yj[is_sig & (v_p < 0)], s=8.5, color=C_DR, edgecolor="white", lw=0.15, alpha=0.82, zorder=4, rasterized=True)
    ax_f.scatter(v_p[is_sig & (v_p > 0)], yj[is_sig & (v_p > 0)], s=8.5, color=C_SP, edgecolor="white", lw=0.15, alpha=0.82, zorder=4, rasterized=True)
    med = float(meds[lin])
    ax_f.scatter([med], [yi], s=22, color=INK, edgecolor="white", lw=0.5, zorder=6)
    ax_f.text(7.9, yi, f"{med:+.2f} ({int(n_orgs[lin])} org.)", ha="left", va="center",
              fontsize=6.2, fontweight="bold" if abs(med) >= 0.5 else "normal",
              color=C_SP if med > 0.3 else (C_DR if med < -0.3 else MUT))

ax_f.set_yticks(np.arange(len(order)))
ax_f.set_yticklabels(order, fontsize=7.0, fontweight="bold", color=INK)
ax_f.set_xlim(-7.8, 11.4); ax_f.set_xticks([-5, 0, 5]); ax_f.set_ylim(-0.7, len(order) - 0.3)
ax_f.set_xlabel("Milo log [FC in DA]  (← HCA Droplet  |  HSA Spatial →)", fontsize=7.4, fontweight="bold", color=INK)
ax_f.set_title(f"Pan-atlas Milo DA across 10 organs ({len(all_m):,} nhoods · 387K cells)", fontsize=7.8, fontweight="bold", color=INK, loc="left", pad=20)
ax_f.spines["top"].set_visible(False); ax_f.spines["right"].set_visible(False)
ax_f.legend(handles=[
    Line2D([], [], ls="", marker="o", color=C_DR, ms=4, label="HCA Droplet (FDR<0.05)"),
    Line2D([], [], ls="", marker="o", color=C_NS, ms=4, label="NS"),
    Line2D([], [], ls="", marker="o", color=C_SP, ms=4, label="HSA Spatial (FDR<0.05)"),
    Line2D([], [], ls="", marker="o", color=INK, ms=4, label="Median"),
], loc="upper left", bbox_to_anchor=(0.0, 1.06), ncol=4, frameon=False, fontsize=5.6, handletextpad=0.15, columnspacing=0.55)
ax_f.text(-0.34, 1.09, "f", transform=ax_f.transAxes, fontsize=14, fontweight="bold", color=INK)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FIG1_with_milo.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved {OUT}/FIG1_with_milo.{{png,pdf}} ({fig_w:.1f} x {top_h + bot_h + 0.25:.1f} in, aspect={(top_h+bot_h+0.25)/fig_w:.2f})")
