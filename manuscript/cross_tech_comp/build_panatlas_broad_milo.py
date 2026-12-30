#!/usr/bin/env python3
"""
Build the compact pan-atlas broad-lineage Milo DA beeswarm + violin summary
(ready for Main Figure 1 Panel e) by aggregating all 10,926 within-organ Milo edgeR
neighbourhoods across all 10 ZINB scVI-integrated human organs (386,795 cells) into
10 universal broad cell-type lineages.
Saves panatlas_broad_milo_beeswarm.{png,pdf} and panatlas_broad_milo_summary.csv.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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

DIR = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/per_organ_zinb_coral")
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1E222B"
MUT = "#5A6070"
C_SP = "#C4454D"
C_DR = "#4A78B0"
C_NS = "#9CA3AF"

ORGANS = ["Intestine", "Lung", "Kidney", "Breast", "Skin", "Brain", "Lymphoid", "Bone_marrow", "Ovary", "Pancreas"]


def to_universal_lineage(ct: str) -> str:
    s = str(ct).lower().strip()
    if s in ("unknown", "nan", ""):
        return "EXCLUDE"
    if any(k in s for k in ["neuron", "pyramidal", "granule", "purkinje", "interneuron", "gabaergic", "glutamatergic"]):
        return "Neuron"
    if any(k in s for k in ["astrocyte", "oligodendrocyte", "glia", "microglia", "opc", "schwann", "bergmann", "ependymal"]):
        return "Glia"
    if "plasma" in s:
        return "Plasma cell"
    if any(k in s for k in ["b cell", "pre-b", "pro-b", "centrocyte", "centroblast"]):
        return "B cell"
    if any(k in s for k in ["t cell", "nk", "natural killer", "ilc", "innate lymphoid", "thymocyte"]):
        return "T / NK / ILC"
    if any(k in s for k in ["macrophage", "monocyte", "dendritic", "mast", "neutrophil", "myeloid", "megakaryocyte", "erythroid", "hematopoietic", "langerhans", "phagocyte", "granulocyte", "basophil", "eosinophil", "polychromatophilic", "progenitor", "multipotent"]):
        return "Myeloid / Heme"
    if any(k in s for k in ["endothelial", "lymphatic", "capillary"]):
        return "Endothelial"
    if any(k in s for k in ["smooth muscle", "pericyte", "mural", "myoepithelial", "perivascular"]):
        return "Mural / Smooth muscle"
    if any(k in s for k in ["fibroblast", "stromal", "myofibroblast", "mesenchymal", "stellate", "interstitial", "leptomeningeal", "theca", "mesodermal", "chondrocyte"]):
        return "Fibroblast / Stroma"
    if any(k in s for k in ["epithelial", "colonocyte", "enterocyte", "goblet", "tuft", "paneth", "stem", "transit", "secretory", "keratinocyte", "basal", "luminal", "alveolar", "club", "ciliated", "tubule", "podocyte", "collecting duct", "loop of henle", "acinar", "ductal", "pancreatic", "granulosa", "melanocyte", "sebocyte", "hillock", "squamous", "mucous", "choroid"]):
        return "Epithelial"
    return "EXCLUDE"


dfs = []
for org in ORGANS:
    d = pd.read_csv(DIR / f"{org.lower()}_milo_nhoods.csv")
    d["organ"] = org
    d["lineage"] = [to_universal_lineage(c) for c in d["nhood_annotation"]]
    dfs.append(d)

all_m = pd.concat(dfs, ignore_index=True)
all_m = all_m[all_m["lineage"] != "EXCLUDE"].copy()
fdr_col = "SpatialFDR" if "SpatialFDR" in all_m.columns else "FDR"

# Compute clean summary stats per universal lineage
summ = []
for lin, g in all_m.groupby("lineage"):
    sig = g[g[fdr_col] < 0.05]
    n_sp = int((sig["logFC"] > 0).sum())
    n_dr = int((sig["logFC"] < 0).sum())
    summ.append({
        "lineage": lin,
        "n_nhoods": len(g),
        "n_organs": g["organ"].nunique(),
        "median_logFC": round(float(g["logFC"].median()), 2),
        "pct_sig_spatial": round(n_sp / len(g) * 100, 1),
        "pct_sig_droplet": round(n_dr / len(g) * 100, 1),
    })
sdf = pd.DataFrame(summ).sort_values("median_logFC", ascending=False)
sdf.to_csv(DIR / "panatlas_broad_milo_summary.csv", index=False)
print(f"Total pan-atlas neighbourhoods: {len(all_m):,} across {all_m['organ'].nunique()} organs")
print(sdf.to_string(index=False))

# Plot compact publication-grade pan-atlas Milo DA beeswarm (ready for Main Fig. 1!)
order = sdf.sort_values("median_logFC", ascending=True)["lineage"].tolist()
rng = np.random.default_rng(42)

fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=300)
for xv, lw, col in [(-5, 0.55, "#D0D5DD"), (0, 0.90, "#4B5563"), (5, 0.55, "#D0D5DD")]:
    ax.axvline(xv, color=col, lw=lw, zorder=1)

for yi, lin in enumerate(order):
    g = all_m[all_m["lineage"] == lin]
    vals = np.clip(g["logFC"].to_numpy(), -7.6, 7.6)
    fdrs = g[fdr_col].to_numpy()

    vp = ax.violinplot([vals], positions=[yi], orientation="horizontal", widths=0.74,
                       showmeans=False, showmedians=False, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor("#B8BEC8")
        b.set_edgecolor("#8C93A0")
        b.set_linewidth(0.5)
        b.set_alpha(0.45)
        b.set_zorder(2)

    # Subsample up to 450 dots per lineage for crisp rendering without overplotting solid blocks
    if len(vals) > 450:
        pick = rng.choice(len(vals), size=450, replace=False)
        v_p, f_p = vals[pick], fdrs[pick]
    else:
        v_p, f_p = vals, fdrs

    yj = np.clip(yi + rng.normal(0.0, 0.12, size=len(v_p)), yi - 0.28, yi + 0.28)
    is_sig = f_p < 0.05
    is_sp = is_sig & (v_p > 0)
    is_dr = is_sig & (v_p < 0)
    is_ns = ~is_sig

    if is_ns.any():
        ax.scatter(v_p[is_ns], yj[is_ns], s=7.5, color=C_NS, edgecolor="none", alpha=0.45, zorder=3, rasterized=True)
    if is_dr.any():
        ax.scatter(v_p[is_dr], yj[is_dr], s=9.5, color=C_DR, edgecolor="white", lw=0.15, alpha=0.82, zorder=4, rasterized=True)
    if is_sp.any():
        ax.scatter(v_p[is_sp], yj[is_sp], s=9.5, color=C_SP, edgecolor="white", lw=0.15, alpha=0.82, zorder=4, rasterized=True)

    # Compact median marker + annotation on far right
    med = float(np.median(vals))
    row_s = sdf[sdf["lineage"] == lin].iloc[0]
    ax.scatter([med], [yi], s=26, color=INK, edgecolor="white", lw=0.6, zorder=6)
    ax.text(8.15, yi, f"{med:+.2f} ({row_s['n_organs']} org.)", ha="left", va="center",
            fontsize=6.5, fontweight="bold" if abs(med) >= 0.5 else "normal",
            color=C_SP if med > 0.3 else (C_DR if med < -0.3 else MUT))

ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels(order, fontsize=7.8, fontweight="bold", color=INK)
ax.set_xlim(-8.0, 11.4)
ax.set_xticks([-5, 0, 5])
ax.set_ylim(-0.7, len(order) - 0.3)
ax.set_xlabel("Milo log [FC in DA]  (← HCA Droplet   |   HSA Spatial →)", fontsize=8.0, fontweight="bold", color=INK)
ax.set_title(f"Pan-atlas Milo DA across 10 organs ({len(all_m):,} nhoods · 387K cells)", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=16)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#9AA2B2")
ax.spines["bottom"].set_color("#9AA2B2")

leg = [
    Line2D([], [], ls="", marker="o", color=C_DR, ms=4.5, label="HCA Droplet (FDR<0.05)"),
    Line2D([], [], ls="", marker="o", color=C_NS, ms=4.5, label="NS"),
    Line2D([], [], ls="", marker="o", color=C_SP, ms=4.5, label="HSA Spatial (FDR<0.05)"),
    Line2D([], [], ls="", marker="o", color=INK, ms=4.5, label="Median"),
]
ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.0, 1.075), ncol=4,
          frameon=False, fontsize=6.2, handletextpad=0.15, columnspacing=0.7)

plt.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"panatlas_broad_milo_beeswarm.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved {OUT}/panatlas_broad_milo_beeswarm.{{png,pdf}}")
