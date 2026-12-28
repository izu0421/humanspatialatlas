#!/usr/bin/env python3
"""
Build publication-grade Extended Data Figure: Cross-technology cell-type composition
benchmark (Spatial platforms Atera/Xenium/CosMx/MERFISH vs Droplet snRNA vs Droplet scRNA,
harmonised via per-dataset z-scaled reference PCA onto the shared CELLxGENE taxonomy).
Outputs:
  /data/yzy21/yy/space_agent/hsa/manuscript/figures/EDF_CROSS_TECH_COMPOSITION.{png,pdf}
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

IN_CSV = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/cross_tech_harmonised_samples.csv")
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1E222B"
MUT = "#5A6070"
GRID = "#ECEEF2"
C_SP = "#2A8C82"
C_SN = "#3B6FA0"
C_SC = "#B23A48"

df = pd.read_csv(IN_CSV)

ORGAN_LINS = {
    "Brain normal":  ["Neuron", "Glia", "Myeloid", "Endothelial", "Mural/Muscle", "Fibroblast"],
    "Kidney normal": ["Epithelial", "Endothelial", "Fibroblast", "Mural/Muscle", "Myeloid", "T/NK", "B/Plasma"],
    "Breast cancer": ["Epithelial", "Fibroblast", "Endothelial", "Mural/Muscle", "T/NK", "B/Plasma", "Myeloid"],
    "Colorectal ca.": ["Epithelial", "Fibroblast", "Endothelial", "Mural/Muscle", "T/NK", "B/Plasma", "Myeloid"],
}
ORG_ORD = ["Brain normal", "Kidney normal", "Breast cancer", "Colorectal ca."]
ALL_LINS = ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid", "Neuron", "Glia"]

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
}


def clr_df(prop_df: pd.DataFrame, eps: float = 1e-3) -> pd.DataFrame:
    arr = prop_df.values + eps
    arr = arr / arr.sum(axis=1, keepdims=True)
    la = np.log(arr)
    return pd.DataFrame(la - la.mean(axis=1, keepdims=True), index=prop_df.index, columns=prop_df.columns)


def pstars(p):
    if pd.isna(p): return ""
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return ""


# Compute per-organ metrics
aitch_rows = []
dclr_rows = []
for org in ORG_ORD:
    lins = ORGAN_LINS[org]
    sub = df[df["organ"] == org]

    # Spatial study-level medians & per-platform medians
    sp_st = sub[sub["modality"] == "Spatial"].groupby("study_id")[lins].median()
    sp_clr = clr_df(sp_st)
    sp_med = sp_clr.median()

    # Cross-platform within-spatial Aitchison distance (median over all pairs of spatial platforms)
    sp_plats = sorted(sub.loc[sub["modality"] == "Spatial", "platform"].unique())
    plat_clrs = {}
    for pl in sp_plats:
        pst = sub[sub["platform"] == pl].groupby("study_id")[lins].median()
        plat_clrs[pl] = clr_df(pst).median()
    pw_dists = [float(np.linalg.norm(plat_clrs[p1].values - plat_clrs[p2].values)) for p1, p2 in combinations(sp_plats, 2)]
    within_sp = float(np.median(pw_dists)) if pw_dists else np.nan

    for dplat in ["Droplet snRNA", "Droplet scRNA"]:
        d_sub = sub[sub["platform"] == dplat]
        if d_sub["study_id"].nunique() < 2:
            continue
        d_st = d_sub.groupby("study_id")[lins].median()
        d_clr = clr_df(d_st)
        d_med = d_clr.median()
        aitch = float(np.linalg.norm(sp_med.values - d_med.values))
        aitch_rows.append({"organ": org, "dplat": dplat, "aitch": aitch, "within_sp": within_sp, "n_sp_st": len(sp_st), "n_d_st": len(d_st)})

        for l in lins:
            pv = mannwhitneyu(sp_clr[l], d_clr[l]).pvalue if (len(sp_clr) >= 3 and len(d_clr) >= 3) else np.nan
            dclr_rows.append({
                "organ": org, "dplat": dplat, "n_d_st": len(d_st), "lineage": l,
                "delta_clr": float(sp_med[l] - d_med[l]), "pval": pv,
            })

df_ai = pd.DataFrame(aitch_rows)
df_dc = pd.DataFrame(dclr_rows)

# ── Assemble 4-panel figure (a-d) ──────────────────────────────────────────
fig = plt.figure(figsize=(16.4, 12.2), dpi=300)
outer = gridspec.GridSpec(3, 1, height_ratios=[1.00, 0.96, 0.78], hspace=0.38, figure=fig,
                          left=0.075, right=0.955, top=0.95, bottom=0.065)

# ROW 1: a (Aitchison distance) + b (Per-lineage ΔCLR heatmap)
row1 = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[0.90, 1.45], wspace=0.30, subplot_spec=outer[0])
ax_a = fig.add_subplot(row1[0])
ax_b = fig.add_subplot(row1[1])

xo = np.arange(len(ORG_ORD))
w = 0.25
for oi, org in enumerate(ORG_ORD):
    sub = df_ai[df_ai["organ"] == org]
    ws = sub["within_sp"].iloc[0] if len(sub) else np.nan
    sn = sub.loc[sub["dplat"] == "Droplet snRNA", "aitch"].values
    sc = sub.loc[sub["dplat"] == "Droplet scRNA", "aitch"].values
    if pd.notna(ws):
        ax_a.bar(oi - w, ws, width=w, color=C_SP, edgecolor=INK, lw=0.6, label="Between spatial platforms" if oi == 0 else "")
        ax_a.text(oi - w, ws + 0.12, f"{ws:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_SP)
    if len(sn):
        ax_a.bar(oi, sn[0], width=w, color=C_SN, edgecolor=INK, lw=0.6, label="Spatial vs Droplet snRNA" if oi == 0 else "")
        ax_a.text(oi, sn[0] + 0.12, f"{sn[0]:.1f}", ha="center", va="bottom", fontsize=6.0, color=C_SN)
    if len(sc):
        ax_a.bar(oi + w, sc[0], width=w, color=C_SC, edgecolor=INK, lw=0.6, label="Spatial vs Droplet scRNA" if oi == 0 else "")
        ax_a.text(oi + w, sc[0] + 0.12, f"{sc[0]:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_SC)

ax_a.set_xticks(xo)
ax_a.set_xticklabels(ORG_ORD, fontsize=7.0, color=INK)
ax_a.set_ylabel("Aitchison distance (CLR Euclidean)", fontsize=7.6, color=INK)
ax_a.set_ylim(0, 7.1)
ax_a.set_title("Cross-platform vs Spatial–Droplet compositional distance", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=8)
ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=6.2)
ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)
ax_a.grid(axis="y", color=GRID, lw=0.5); ax_a.set_axisbelow(True)
ax_a.text(-0.14, 1.07, "a", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel b: ΔCLR heatmap with study-level Mann-Whitney stars
row_specs_b = []
for org in ORG_ORD:
    for dplat in ["Droplet scRNA", "Droplet snRNA"]:
        sub = df_dc[(df_dc["organ"] == org) & (df_dc["dplat"] == dplat)]
        if len(sub):
            nst = int(sub["n_d_st"].iloc[0])
            short_d = "scRNA" if "scRNA" in dplat else "snRNA"
            row_specs_b.append((org, dplat, f"{org} vs {short_d} ({nst}st)"))

mat_b = np.full((len(row_specs_b), len(ALL_LINS)), np.nan)
pmat_b = np.full((len(row_specs_b), len(ALL_LINS)), np.nan)
for ri, (org, dplat, _) in enumerate(row_specs_b):
    sub = df_dc[(df_dc["organ"] == org) & (df_dc["dplat"] == dplat)].set_index("lineage")
    for ci, l in enumerate(ALL_LINS):
        if l in sub.index:
            mat_b[ri, ci] = float(sub.loc[l, "delta_clr"])
            pmat_b[ri, ci] = float(sub.loc[l, "pval"])

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F1F3F7")
im_b = ax_b.imshow(np.clip(mat_b, -3.5, 3.5), cmap=cmap, vmin=-3.5, vmax=3.5, aspect="auto")
for ri in range(len(row_specs_b)):
    for ci in range(len(ALL_LINS)):
        v, pv = mat_b[ri, ci], pmat_b[ri, ci]
        if pd.notna(v):
            st = pstars(pv)
            tc = "white" if abs(v) >= 2.0 else INK
            txt = f"{v:+.1f}\n{st}" if st else f"{v:+.1f}"
            ax_b.text(ci, ri, txt, ha="center", va="center", fontsize=5.8,
                      fontweight="bold" if (st or abs(v) >= 1.5) else "normal", color=tc, linespacing=0.85)

ax_b.set_xticks(np.arange(len(ALL_LINS)))
ax_b.set_xticklabels(ALL_LINS, fontsize=6.7, fontweight="bold", rotation=22, ha="right", color=INK)
ax_b.set_yticks(np.arange(len(row_specs_b)))
ax_b.set_yticklabels([r[2] for r in row_specs_b], fontsize=6.6, color=INK)
ax_b.set_title("Per-lineage dissociation bias (ΔCLR = Spatial − Droplet; * P<0.05, ** <0.01, *** <1e-3)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_b.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
cb_b = plt.colorbar(im_b, ax=ax_b, fraction=0.025, pad=0.018)
cb_b.set_label("ΔCLR (Spatial − Droplet)", fontsize=6.3, color=INK)
cb_b.ax.tick_params(labelsize=5.8)
ax_b.text(-0.22, 1.07, "b", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ROW 2: c — Platform-resolved stacked compositions across all 4 organs
row2 = gridspec.GridSpecFromSubplotSpec(1, 4, wspace=0.22, subplot_spec=outer[1])
PLAT_ORD = ["Atera", "Xenium", "CosMx", "MERFISH", "Droplet snRNA", "Droplet scRNA"]
for oi, org in enumerate(ORG_ORD):
    ax_c = fig.add_subplot(row2[oi])
    lins = ORGAN_LINS[org]
    sub = df[df["organ"] == org]
    plats_here = [p for p in PLAT_ORD if p in sub["platform"].values and (sub.loc[sub["platform"] == p, "study_id"].nunique() >= 1)]
    # Drop single-study snRNA if <2 studies in Breast
    plats_here = [p for p in plats_here if not (p.startswith("Droplet") and sub.loc[sub["platform"] == p, "study_id"].nunique() < 2)]

    xp = np.arange(len(plats_here))
    bottoms = np.zeros(len(plats_here))
    bar_lbls = []
    for pl in plats_here:
        psub = sub[sub["platform"] == pl]
        nst = psub["study_id"].nunique()
        short_p = pl.replace("Droplet ", "Drop.\n")
        bar_lbls.append(f"{short_p}\n({nst}st)")

    # Compute study-median normalised proportions per platform
    plat_props = {}
    for pl in plats_here:
        st_m = sub[sub["platform"] == pl].groupby("study_id")[lins].median().median()
        tot = st_m.sum()
        plat_props[pl] = (st_m / tot * 100.0) if tot > 0 else st_m * 0.0

    for l in lins:
        vals = np.array([plat_props[pl][l] for pl in plats_here])
        ax_c.bar(xp, vals, bottom=bottoms, width=0.64, color=LIN_PAL[l], edgecolor="white", lw=0.4)
        bottoms += vals

    # Subtle vertical divider between Spatial platforms and Droplet platforms
    n_sp_p = sum(1 for p in plats_here if not p.startswith("Droplet"))
    if 0 < n_sp_p < len(plats_here):
        ax_c.axvline(n_sp_p - 0.5, color=INK, ls="--", lw=0.85, zorder=5)

    ax_c.set_xticks(xp)
    ax_c.set_xticklabels(bar_lbls, fontsize=5.8, color=INK)
    ax_c.set_ylim(0, 104)
    if oi == 0:
        ax_c.set_ylabel("Harmonised composition (%)", fontsize=7.5, color=INK)
        ax_c.text(-0.22, 1.07, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)
    ax_c.set_title(org, fontsize=8.2, fontweight="bold", color=INK, loc="left", pad=6)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

# Lineage legend cleanly between Row 2 and Row 3
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=LIN_PAL[l], edgecolor="white", lw=0.4, label=l) for l in ALL_LINS]
fig.legend(handles=handles, loc="lower center", ncol=9, frameon=False, fontsize=6.8, bbox_to_anchor=(0.515, 0.305))

# ROW 3: d — Study-level reproducibility of the two headline dissociation biases
row3 = gridspec.GridSpecFromSubplotSpec(1, 2, wspace=0.26, subplot_spec=outer[2])
ax_d1 = fig.add_subplot(row3[0])
ax_d2 = fig.add_subplot(row3[1])

rng = np.random.default_rng(11)

# d1: Compositional T/NK CLR enrichment in Droplet scRNA across Kidney, Breast, CRC (study-level CLR)
d1_orgs = ["Kidney normal", "Breast cancer", "Colorectal ca."]
for oi, org in enumerate(d1_orgs):
    lins = ORGAN_LINS[org]
    sub = df[df["organ"] == org]
    sp_st = sub[sub["modality"] == "Spatial"].groupby("study_id")[lins].median()
    sc_st = sub[sub["platform"] == "Droplet scRNA"].groupby("study_id")[lins].median()
    sp_v = clr_df(sp_st)["T/NK"].values
    sc_v = clr_df(sc_st)["T/NK"].values
    for off, arr, col, lbl in [(-0.18, sp_v, C_SP, "Spatial (HSA)"), (0.18, sc_v, C_SC, "Droplet scRNA")]:
        ax_d1.boxplot([arr], positions=[oi + off], widths=0.30, patch_artist=True, showfliers=False,
                      medianprops=dict(color=INK, lw=1.2),
                      boxprops=dict(facecolor=col, edgecolor=INK, lw=0.7, alpha=0.80),
                      whiskerprops=dict(color=INK, lw=0.7), capprops=dict(color=INK, lw=0.7), zorder=3)
        jx = oi + off + rng.uniform(-0.07, 0.07, size=len(arr))
        ax_d1.scatter(jx, arr, s=16, color=col, edgecolor="white", lw=0.4, alpha=0.92, zorder=4,
                      label=lbl if oi == 0 else "")
    pv = mannwhitneyu(sp_v, sc_v).pvalue if (len(sp_v) >= 3 and len(sc_v) >= 3) else np.nan
    ymax = max(np.max(sp_v), np.max(sc_v))
    ax_d1.text(oi, ymax + 0.35, f"P = {pv:.2g} {pstars(pv)}" if pd.notna(pv) else "", ha="center", va="bottom",
               fontsize=6.1, fontweight="bold" if (pd.notna(pv) and pv < 0.05) else "normal", color=INK)

ax_d1.axhline(0, color=MUT, ls="--", lw=0.75, zorder=1)
ax_d1.set_xticks(np.arange(len(d1_orgs)))
ax_d1.set_xticklabels(d1_orgs, fontsize=7.0, color=INK)
ax_d1.set_ylabel("Study-median CLR(T/NK)", fontsize=7.4, color=INK)
ax_d1.set_ylim(-3.2, 4.6)
ax_d1.set_title("Droplet scRNA over-enriches T/NK compositionally (each dot = 1 study)", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=6)
ax_d1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=6.2)
ax_d1.spines["top"].set_visible(False); ax_d1.spines["right"].set_visible(False)
ax_d1.grid(axis="y", color=GRID, lw=0.5); ax_d1.set_axisbelow(True)
ax_d1.text(-0.11, 1.08, "d", transform=ax_d1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# d2: Brain neurovascular capture (Endothelial + Mural/Muscle %) in Spatial vs snRNA vs scRNA
b_sub = df[df["organ"] == "Brain normal"].copy()
b_sub["vasc"] = (b_sub["Endothelial"] + b_sub["Mural/Muscle"]) * 100.0
b_groups = [
    ("Spatial\n(Atera/5K/CosMx/MERFISH)", b_sub[b_sub["modality"] == "Spatial"].groupby("study_id")["vasc"].median().values, C_SP),
    ("Droplet snRNA\n(adult, 146 st)",     b_sub[b_sub["platform"] == "Droplet snRNA"].groupby("study_id")["vasc"].median().values, C_SN),
    ("Droplet scRNA\n(adult, 22 st)",      b_sub[b_sub["platform"] == "Droplet scRNA"].groupby("study_id")["vasc"].median().values, C_SC),
]
for xi, (lbl, arr, col) in enumerate(b_groups):
    ax_d2.boxplot([arr], positions=[xi], widths=0.42, patch_artist=True, showfliers=False,
                  medianprops=dict(color=INK, lw=1.3),
                  boxprops=dict(facecolor=col, edgecolor=INK, lw=0.75, alpha=0.82),
                  whiskerprops=dict(color=INK, lw=0.75), capprops=dict(color=INK, lw=0.75), zorder=3)
    pts = rng.choice(arr, size=min(80, len(arr)), replace=False) if len(arr) > 80 else arr
    jx = xi + rng.uniform(-0.14, 0.14, size=len(pts))
    ax_d2.scatter(jx, np.clip(pts, 0, 26), s=13, color=col, edgecolor="white", lw=0.35, alpha=0.75, zorder=4)
    ax_d2.text(xi, np.median(arr) + 1.15, f"{np.median(arr):.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=INK, zorder=5)

p_sp_sn = mannwhitneyu(b_groups[0][1], b_groups[1][1]).pvalue
p_sp_sc = mannwhitneyu(b_groups[0][1], b_groups[2][1]).pvalue
ax_d2.plot([0, 0, 1, 1], [19.5, 20.3, 20.3, 19.5], color=INK, lw=0.75)
ax_d2.text(0.5, 20.6, f"P = {p_sp_sn:.1e} {pstars(p_sp_sn)}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK)
ax_d2.plot([0, 0, 2, 2], [23.2, 24.0, 24.0, 23.2], color=INK, lw=0.75)
ax_d2.text(1.0, 24.3, f"P = {p_sp_sc:.1e} {pstars(p_sp_sc)}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK)

ax_d2.set_xticks([0, 1, 2])
ax_d2.set_xticklabels([g[0] for g in b_groups], fontsize=6.6, color=INK)
ax_d2.set_ylabel("Study-median neurovascular\n(Endothelial + Mural, %)", fontsize=7.2, color=INK)
ax_d2.set_ylim(-0.8, 27.5)
ax_d2.set_title("Spatial preserves adult brain neurovascular unit lost in droplet", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=6)
ax_d2.spines["top"].set_visible(False); ax_d2.spines["right"].set_visible(False)
ax_d2.grid(axis="y", color=GRID, lw=0.5); ax_d2.set_axisbelow(True)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"EDF_CROSS_TECH_COMPOSITION.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved {OUT}/EDF_CROSS_TECH_COMPOSITION.{{png,pdf}}")
