#!/usr/bin/env python3
"""
Build 100% comprehensive, broad HCA cell-type level Milo DA beeswarm + violin plots
(matching the user's attached Nature reference Panel b) across all 10 ZINB scVI organs.
Rolls up granular Cell Ontology sub-states (e.g. 108 Gut subtypes -> ~14 broad HCA cell types)
so EVERY organ's full cellular taxonomy (~10-16 broad types, ~100% of neighbourhoods) is shown
with zero truncation and crisp, non-truncated labels.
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

DIR = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/per_organ_zinb_coral")
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1E222B"
MUT = "#5A6070"
C_SP = "#C4454D"   # Crimson = Spatial enriched
C_DR = "#4A78B0"   # Cobalt = Droplet enriched
C_NS = "#9CA3AF"   # Muted grey = NS

ORGANS = [
    ("Intestine",   "Intestine (HCA Gut)"),
    ("Lung",        "Lung (HLCA)"),
    ("Kidney",      "Kidney (KPMP)"),
    ("Breast",      "Breast (HBCA)"),
    ("Skin",        "Skin (HCA Skin)"),
    ("Brain",       "Brain (snRNA Atlas)"),
    ("Lymphoid",    "Lymphoid (CXG)"),
    ("Bone_marrow", "Bone marrow (CXG)"),
    ("Ovary",       "Ovary (CXG)"),
    ("Pancreas",    "Pancreas (CXG)"),
]


def map_broad_hca(org: str, ct: str) -> str:
    s = str(ct).lower().strip()
    if s in ("unknown", "nan", ""):
        return "EXCLUDE"

    # Organ-specific parenchymal / structural types first (most informative HCA broad level)
    if org == "Intestine":
        if any(k in s for k in ["colonocyte", "enterocyte", "colon epithelial", "absorptive"]): return "Colonocyte / Enterocyte"
        if "goblet" in s or "mucous" in s or "paneth" in s: return "Goblet / Secretory"
        if "transit amplifying" in s: return "Transit amplifying"
        if "stem" in s: return "Crypt stem cell"
        if "tuft" in s or "enteroendocrine" in s or "epithelial" in s: return "Other epithelial"
        if "smooth muscle" in s: return "Enteric smooth muscle"
        if "glia" in s or "neuron" in s: return "Enteric glia / neuron"
    elif org == "Lung":
        if "alveolar type 1 fibroblast" in s: return "Alveolar fibroblast"
        if "alveolar type 2 fibroblast" in s: return "Alveolar fibroblast"
        if "alveolar type 1" in s: return "Alveolar AT1"
        if "alveolar type 2" in s: return "Alveolar AT2"
        if "ciliated" in s: return "Ciliated epithelial"
        if "basal" in s: return "Basal epithelial"
        if "club" in s or "goblet" in s or "secretory" in s or "mucous" in s or "acinar" in s: return "Club / Goblet / Sec."
        if "hillock" in s or "ionocyte" in s or "neuroendocrine" in s or "brush" in s: return "Hillock / Rare epi."
        if "alveolar macrophage" in s: return "Alveolar macrophage"
    elif org == "Kidney":
        if "podocyte" in s: return "Podocyte"
        if "proximal tubule" in s: return "Proximal tubule"
        if "loop of henle" in s or "ascending limb" in s or "descending limb" in s: return "Loop of Henle"
        if "distal convoluted" in s or "connecting tubule" in s: return "Distal / Connecting tub."
        if "collecting duct" in s: return "Collecting duct"
        if "interstitial" in s and "macrophage" not in s: return "Renal interstitial"
        if "parietal" in s or "epithelial" in s: return "Other renal epi."
    elif org == "Breast":
        if "luminal" in s and ("secretory" in s or "precursor" in s or "progenitor" in s): return "Luminal secretory"
        if "luminal" in s and "hormone" in s: return "Luminal hormone-sens."
        if "luminal" in s or "mammary" in s and "epithelial" in s: return "Luminal epithelial"
        if "basal" in s or "myoepithelial" in s: return "Basal / Myoepithelial"
        if "adipocyte" in s: return "Adipocyte"
    elif org == "Skin":
        if "melanocyte" in s: return "Melanocyte"
        if "hair" in s and "keratinocyte" in s: return "Hair foll. keratinocyte"
        if "keratinocyte" in s or "epidermis" in s or "sebocyte" in s or "sweat" in s or "epithelial" in s: return "Keratinocyte / Epiderm."
        if "langerhans" in s: return "Langerhans cell"
        if "schwann" in s: return "Schwann cell"
    elif org == "Brain":
        if "pyramidal" in s or "glutamatergic" in s or "excitatory" in s: return "Excitatory neuron"
        if "gabaergic" in s or "interneuron" in s or "inhibitory" in s: return "Inhibitory neuron"
        if "granule" in s: return "Granule neuron"
        if "neuron" in s: return "Other neuron"
        if "oligodendrocyte precursor" in s or "opc" in s: return "OPC"
        if "oligodendrocyte" in s: return "Oligodendrocyte"
        if "astrocyte" in s or "bergmann" in s: return "Astrocyte"
        if "microglia" in s or "central nervous system macrophage" in s: return "Microglia"
        if "leptomeningeal" in s or "fibroblast" in s: return "Vasc. leptomeningeal"
        if "choroid" in s or "ependymal" in s: return "Choroid / Ependymal"
    elif org == "Lymphoid":
        if "lymphatic" in s and "endothelial" in s: return "Lymphatic endothelial"
        if "germinal" in s or "centrocyte" in s or "centroblast" in s or "follicular" in s and "b cell" in s: return "GC B cell"
        if "epithelial" in s: return "Epithelial"
    elif org == "Bone_marrow":
        if "megakaryocyte" in s: return "Megakaryocyte"
        if "erythroid" in s or "erythroblast" in s or "reticulocyte" in s or "polychromatophilic" in s or "orthochromatic" in s or "proerythroblast" in s: return "Erythroid"
        if "hematopoietic" in s or "progenitor" in s or "multipotent" in s or "stem" in s or "granulocyte monocyte" in s: return "HSPC / Myeloid prog."
        if "neutrophil" in s or "granulocyte" in s or "myelocyte" in s or "promyelocyte" in s or "basophil" in s or "eosinophil" in s: return "Granulocyte / Neutro."
        if "pre-b" in s or "pro-b" in s: return "B progenitor (Pre/Pro)"
        if "stromal" in s or "fibroblast" in s or "mesenchymal" in s: return "BM stromal / Fibro."
    elif org == "Ovary":
        if "granulosa" in s: return "Granulosa cell"
        if "theca" in s: return "Theca cell"
        if "stromal" in s: return "Ovarian stromal"
        if "epithelial" in s or "oocyte" in s: return "Ovarian epithelial"
    elif org == "Pancreas":
        if "stellate" in s: return "Pancreatic stellate"
        if "acinar" in s: return "Acinar cell"
        if "ductal" in s: return "Ductal cell"
        if "type b" in s or "beta" in s: return "Islet beta cell"
        if "pancreatic a" in s or "alpha" in s: return "Islet alpha cell"
        if "pancreatic d" in s or "pp cell" in s or "epsilon" in s or "delta" in s or "endocrine" in s: return "Islet delta / PP / eps."
        if "epithelial" in s or "pancreas" in s: return "Other pancreatic epi."

    # Shared universal HCA broad cell types across all organs
    if "plasma" in s: return "Plasma cell"
    if "b cell" in s: return "B cell"
    if "natural killer" in s or "nk cell" in s or "nk t" in s: return "NK cell"
    if "innate lymphoid" in s or "ilc" in s: return "ILC"
    if "regulatory t" in s: return "Treg"
    if "cd8" in s or "cytotoxic t" in s: return "CD8 T cell"
    if "cd4" in s or "helper t" in s: return "CD4 T cell"
    if "t cell" in s or "thymocyte" in s: return "T cell"
    if "macrophage" in s or "phagocyte" in s: return "Macrophage"
    if "monocyte" in s: return "Monocyte"
    if "plasmacytoid dendritic" in s: return "pDC"
    if "dendritic" in s: return "Dendritic cell"
    if "mast" in s: return "Mast cell"
    if "neutrophil" in s: return "Neutrophil"
    if "lymphatic" in s and "endothelial" in s: return "Lymphatic endothelial"
    if "endothelial" in s: return "Endothelial"
    if "smooth muscle" in s: return "Smooth muscle"
    if "pericyte" in s or "perivascular" in s or "mural" in s: return "Pericyte / Mural"
    if "fibroblast" in s or "stromal" in s or "mesenchymal" in s or "mesodermal" in s or "chondrocyte" in s: return "Fibroblast / Stroma"
    if "epithelial" in s: return "Epithelial"
    if "leukocyte" in s or "myeloid" in s or "lymphocyte" in s: return "Other immune"
    return "Other"


def draw_broad_panel(ax, org_key: str, m_df: pd.DataFrame, title: str, rng: np.random.Generator):
    fdr_col = "SpatialFDR" if "SpatialFDR" in m_df.columns else "FDR"
    df = m_df.copy()
    df["broad_ct"] = [map_broad_hca(org_key, c) for c in df["nhood_annotation"]]
    df = df[df["broad_ct"] != "EXCLUDE"].copy()

    # Keep ALL broad cell types with >= 3 neighbourhoods (100% comprehensive, NO 15-type cap!)
    vc = df["broad_ct"].value_counts()
    keep = vc[vc >= 3].index.tolist()
    sub = df[df["broad_ct"].isin(keep)].copy()
    cov_pct = len(sub) / max(1, len(df)) * 100

    order = sub.groupby("broad_ct")["logFC"].median().sort_values(ascending=True).index.tolist()

    for xv, lw, col in [(-5, 0.55, "#D0D5DD"), (0, 0.85, "#6B7280"), (5, 0.55, "#D0D5DD")]:
        ax.axvline(xv, color=col, lw=lw, zorder=1)

    for yi, ct in enumerate(order):
        g = sub[sub["broad_ct"] == ct]
        vals = np.clip(g["logFC"].to_numpy(), -7.8, 7.8)
        fdrs = g[fdr_col].to_numpy()

        if len(vals) >= 4 and np.std(vals) > 1e-3:
            vp = ax.violinplot([vals], positions=[yi], orientation="horizontal", widths=0.72,
                               showmeans=False, showmedians=False, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor("#B8BEC8")
                b.set_edgecolor("#8C93A0")
                b.set_linewidth(0.45)
                b.set_alpha(0.42)
                b.set_zorder(2)

        yj = yi + rng.normal(0.0, 0.11, size=len(vals))
        yj = np.clip(yj, yi - 0.28, yi + 0.28)

        is_sig = fdrs < 0.05
        is_sp = is_sig & (vals > 0)
        is_dr = is_sig & (vals < 0)
        is_ns = ~is_sig

        if is_ns.any():
            ax.scatter(vals[is_ns], yj[is_ns], s=9, color=C_NS, edgecolor="none", alpha=0.52, zorder=3, rasterized=True)
        if is_dr.any():
            ax.scatter(vals[is_dr], yj[is_dr], s=12, color=C_DR, edgecolor="white", lw=0.2, alpha=0.88, zorder=4, rasterized=True)
        if is_sp.any():
            ax.scatter(vals[is_sp], yj[is_sp], s=12, color=C_SP, edgecolor="white", lw=0.2, alpha=0.88, zorder=4, rasterized=True)

    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order, fontsize=6.4, color=INK)
    ax.set_xlim(-8.2, 8.2)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xticks([-5, 0, 5])
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_title(f"{title}\n({len(order)} broad HCA types · {cov_pct:.0f}% of nhoods)",
                 fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9AA2B2")
    ax.spines["bottom"].set_color("#9AA2B2")
    return len(order), cov_pct


fig = plt.figure(figsize=(19.2, 11.4), dpi=300)
gs = gridspec.GridSpec(2, 5, hspace=0.28, wspace=0.62, figure=fig,
                       left=0.105, right=0.985, top=0.895, bottom=0.070)
rng = np.random.default_rng(42)

for idx, (key, title) in enumerate(ORGANS):
    ax = fig.add_subplot(gs[idx // 5, idx % 5])
    m_df = pd.read_csv(DIR / f"{key.lower()}_milo_nhoods.csv")
    n_t, cov = draw_broad_panel(ax, key, m_df, title, rng)
    print(f"  {key:12s}: {n_t:>2} broad HCA types covering {cov:.1f}% of neighbourhoods")
    if idx >= 5:
        ax.set_xlabel("log [FC in DA]\n← HCA Droplet    HSA Spatial →", fontsize=6.8, color=INK, labelpad=3)

leg = [
    Line2D([], [], ls="", marker="o", color=C_DR, ms=5.0, label="HCA Droplet enriched (SpatialFDR < 0.05)"),
    Line2D([], [], ls="", marker="o", color=C_NS, ms=5.0, label="Not significant (SpatialFDR ≥ 0.05)"),
    Line2D([], [], ls="", marker="o", color=C_SP, ms=5.0, label="HSA Spatial enriched (SpatialFDR < 0.05)"),
]
fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.54, 0.985), ncol=3,
           frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=8.0, handletextpad=0.3, columnspacing=1.5)
fig.suptitle("Comprehensive broad HCA cell-type Milo differential abundance across all 10 ZINB scVI-integrated organs",
             fontsize=11.0, fontweight="bold", y=0.945, x=0.54, color=INK)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"10organ_milo_beeswarm.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved {OUT}/10organ_milo_beeswarm.{{png,pdf}}")
