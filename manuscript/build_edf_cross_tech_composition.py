#!/usr/bin/env python3
"""
Build publication-grade pan-organ Extended Data Figure (EDF_CROSS_TECH_COMPOSITION.{png,pdf}):
  3,441 harmonised samples across 9 human organs:
    - 1,176 HSA single-cell spatial sections across 149 studies & 6 platforms
      (Xenium, CosMx, Slide-seq, MERFISH, Stereo-seq, Atera) harmonised onto PANGEA Level1
    - 2,265 primary adult droplet scRNA-seq & snRNA-seq samples (21.6M cells from scBaseCount
      + CELLxGENE Kidney scRNA/snRNA)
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
from scipy.stats import mannwhitneyu, wilcoxon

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
C_SP = "#2A8C82"
C_SN = "#3B6FA0"
C_SC = "#B23A48"

# Load pan-organ 3,278 samples + supplement Kidney droplet from CELLxGENE (117 scRNA + 46 snRNA)
df = pd.read_csv(BASE / "panorgan_cross_tech_samples.csv")
df_cxg = pd.read_csv(BASE / "cross_tech_harmonised_samples.csv")
kid_d = df_cxg[(df_cxg["organ"] == "Kidney normal") & (df_cxg["modality"].str.startswith("Droplet"))].copy()
kid_d["organ"] = "Kidney"
kid_d = kid_d.rename(columns={"Myeloid": "Myeloid/Heme"})
df = df[~((df["organ"] == "Kidney") & (df["modality"].str.startswith("Droplet")))]
df = pd.concat([df, kid_d], ignore_index=True)

ORGAN_LINS = {
    "Lung":        ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme"],
    "Brain":       ["Neuron", "Glia", "Myeloid/Heme", "Endothelial", "Mural/Muscle", "Fibroblast"],
    "Intestine":   ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme"],
    "Kidney":      ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme"],
    "Skin":        ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme"],
    "Breast":      ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme"],
    "Liver":       ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme"],
    "Pancreas":    ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme"],
    "Bone marrow": ["T/NK", "B/Plasma", "Myeloid/Heme", "Fibroblast", "Endothelial"],
}
ORG_ORD = ["Lung", "Brain", "Intestine", "Kidney", "Skin", "Breast", "Liver", "Pancreas", "Bone marrow"]
ALL_LINS = ["Epithelial", "Fibroblast", "Mural/Muscle", "Endothelial", "T/NK", "B/Plasma", "Myeloid/Heme", "Neuron", "Glia"]

LIN_PAL = {
    "Epithelial":   "#E8B84B",
    "Fibroblast":   "#59A14F",
    "Mural/Muscle": "#9C755F",
    "Endothelial":  "#76B7B2",
    "T/NK":         "#E15759",
    "B/Plasma":     "#F28E2B",
    "Myeloid/Heme": "#4E79A7",
    "Neuron":       "#B07AA1",
    "Glia":         "#BAB0AC",
}


def clr_df(prop_df: pd.DataFrame, eps: float = 1e-3) -> pd.DataFrame:
    arr = prop_df.fillna(0.0).values + eps
    arr = arr / arr.sum(axis=1, keepdims=True)
    la = np.log(arr)
    return pd.DataFrame(la - la.mean(axis=1, keepdims=True), index=prop_df.index, columns=prop_df.columns)


def pstars(p):
    if pd.isna(p): return ""
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return ""


# Compute study-level metrics across all 9 organs
aitch_rows = []
dclr_rows = []
for org in ORG_ORD:
    lins = ORGAN_LINS[org]
    sub = df[df["organ"] == org]

    sp_sub = sub[sub["modality"] == "Spatial"]
    sp_st = sp_sub.groupby("study_id")[lins].median()
    sp_clr = clr_df(sp_st)
    sp_med = sp_clr.median()

    # Cross-platform within-spatial Aitchison distance (median over spatial platforms with >=3 sections)
    sp_plats = [p for p, g in sp_sub.groupby("platform") if len(g) >= 2]
    plat_clrs = {}
    for pl in sp_plats:
        pst = sp_sub[sp_sub["platform"] == pl].groupby("study_id")[lins].median()
        plat_clrs[pl] = clr_df(pst).median()
    pw_dists = [float(np.linalg.norm(plat_clrs[p1].values - plat_clrs[p2].values)) for p1, p2 in combinations(sp_plats, 2)]
    within_sp = float(np.median(pw_dists)) if pw_dists else np.nan

    for dplat in ["Droplet snRNA", "Droplet scRNA"]:
        d_sub = sub[sub["platform"] == dplat]
        if d_sub["study_id"].nunique() < 3:
            continue
        d_st = d_sub.groupby("study_id")[lins].median()
        d_clr = clr_df(d_st)
        d_med = d_clr.median()
        aitch = float(np.linalg.norm(sp_med.values - d_med.values))
        aitch_rows.append({
            "organ": org, "dplat": dplat, "aitch": aitch, "within_sp": within_sp,
            "n_sp_sec": len(sp_sub), "n_sp_st": len(sp_st),
            "n_d_sec": len(d_sub), "n_d_st": len(d_st),
        })
        for l in lins:
            pv = mannwhitneyu(sp_clr[l], d_clr[l]).pvalue
            dclr_rows.append({
                "organ": org, "dplat": dplat, "n_sp_sec": len(sp_sub), "n_d_sec": len(d_sub),
                "lineage": l, "delta_clr": float(sp_med[l] - d_med[l]), "pval": pv,
            })

df_ai = pd.DataFrame(aitch_rows)
df_dc = pd.DataFrame(dclr_rows)
df_ai.to_csv(BASE / "panorgan_aitchison_summary.csv", index=False)
df_dc.to_csv(BASE / "panorgan_dclr_summary.csv", index=False)

print(f"Total samples plotted: {len(df):,} ({(df['modality']=='Spatial').sum():,} spatial + {(df['modality']!='Spatial').sum():,} droplet)")
print("\n=== Pan-Organ Aitchison Distance ===")
print(df_ai.round(2).to_string(index=False))
print("\n=== Pan-Organ ΔCLR (Spatial − Droplet scRNA) ===")
print(df_dc[df_dc["dplat"] == "Droplet scRNA"].pivot(index="organ", columns="lineage", values="delta_clr").reindex(ORG_ORD).round(2).to_string())

# ── Assemble 4-panel figure (a-d) ──────────────────────────────────────────
fig = plt.figure(figsize=(16.8, 12.6), dpi=300)
outer = gridspec.GridSpec(3, 1, height_ratios=[1.08, 0.95, 0.72], hspace=0.40, figure=fig,
                          left=0.072, right=0.955, top=0.945, bottom=0.06)

# ROW 1: a (9-organ Aitchison distance) + b (9-organ ΔCLR heatmap vs Droplet scRNA)
row1 = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.05, 1.30], wspace=0.28, subplot_spec=outer[0])
ax_a = fig.add_subplot(row1[0])
ax_b = fig.add_subplot(row1[1])

xo = np.arange(len(ORG_ORD))
w = 0.26
for oi, org in enumerate(ORG_ORD):
    sub = df_ai[df_ai["organ"] == org]
    ws = sub["within_sp"].iloc[0] if len(sub) else np.nan
    sn = sub.loc[sub["dplat"] == "Droplet snRNA", "aitch"].values
    sc = sub.loc[sub["dplat"] == "Droplet scRNA", "aitch"].values
    if pd.notna(ws):
        ax_a.bar(oi - w, ws, width=w, color=C_SP, edgecolor=INK, lw=0.55, label="Between spatial platforms" if oi == 0 else "")
        ax_a.text(oi - w, ws + 0.10, f"{ws:.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_SP)
    if len(sn):
        ax_a.bar(oi, sn[0], width=w, color=C_SN, edgecolor=INK, lw=0.55, label="Spatial vs Droplet snRNA" if oi == 0 else "")
        ax_a.text(oi, sn[0] + 0.10, f"{sn[0]:.1f}", ha="center", va="bottom", fontsize=5.2, color=C_SN)
    if len(sc):
        ax_a.bar(oi + w, sc[0], width=w, color=C_SC, edgecolor=INK, lw=0.55, label="Spatial vs Droplet scRNA" if oi == 0 else "")
        ax_a.text(oi + w, sc[0] + 0.10, f"{sc[0]:.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_SC)

ax_a.set_xticks(xo)
ax_a.set_xticklabels(ORG_ORD, fontsize=6.6, rotation=24, ha="right", color=INK)
ax_a.set_ylabel("Aitchison distance (CLR Euclidean)", fontsize=7.5, color=INK)
ax_a.set_ylim(0, max(df_ai["aitch"].max(), 5.5) + 1.1)
ax_a.set_title(f"Cross-platform vs Spatial–Droplet distance ({len(df):,} samples, 9 organs)", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=8)
ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=6.0)
ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)
ax_a.grid(axis="y", color=GRID, lw=0.5); ax_a.set_axisbelow(True)
ax_a.text(-0.12, 1.07, "a", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel b: 9-organ ΔCLR heatmap (Spatial − Droplet scRNA) + Pan-organ median row
sc_dc = df_dc[df_dc["dplat"] == "Droplet scRNA"]
mat_b = np.full((len(ORG_ORD) + 1, len(ALL_LINS)), np.nan)
pmat_b = np.full((len(ORG_ORD) + 1, len(ALL_LINS)), np.nan)
row_lbls_b = []
for ri, org in enumerate(ORG_ORD):
    sub = sc_dc[sc_dc["organ"] == org].set_index("lineage")
    n_sp = int(df[(df["organ"] == org) & (df["modality"] == "Spatial")].shape[0])
    n_dr = int(df[(df["organ"] == org) & (df["platform"] == "Droplet scRNA")].shape[0])
    row_lbls_b.append(f"{org} ({n_sp} sp / {n_dr} dr)")
    for ci, l in enumerate(ALL_LINS):
        if l in sub.index:
            mat_b[ri, ci] = float(sub.loc[l, "delta_clr"])
            pmat_b[ri, ci] = float(sub.loc[l, "pval"])
# Bottom summary row: Pan-organ median ΔCLR
row_lbls_b.append("Pan-organ median")
for ci in range(len(ALL_LINS)):
    col_vals = mat_b[:len(ORG_ORD), ci]
    col_vals = col_vals[np.isfinite(col_vals)]
    if len(col_vals):
        mat_b[len(ORG_ORD), ci] = float(np.median(col_vals))

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F1F3F7")
im_b = ax_b.imshow(np.clip(mat_b, -3.2, 3.2), cmap=cmap, vmin=-3.2, vmax=3.2, aspect="auto")
for ri in range(len(ORG_ORD) + 1):
    for ci in range(len(ALL_LINS)):
        v = mat_b[ri, ci]
        pv = pmat_b[ri, ci]
        if pd.notna(v):
            st = pstars(pv) if ri < len(ORG_ORD) else ""
            tc = "white" if abs(v) >= 1.8 else INK
            txt = f"{v:+.1f}\n{st}" if st else f"{v:+.1f}"
            ax_b.text(ci, ri, txt, ha="center", va="center", fontsize=5.5,
                      fontweight="bold" if (st or ri == len(ORG_ORD) or abs(v) >= 1.2) else "normal",
                      color=tc, linespacing=0.82)

ax_b.axhline(len(ORG_ORD) - 0.5, color=INK, lw=1.2, zorder=5)
ax_b.set_xticks(np.arange(len(ALL_LINS)))
ax_b.set_xticklabels(ALL_LINS, fontsize=6.5, fontweight="bold", rotation=22, ha="right", color=INK)
ax_b.set_yticks(np.arange(len(row_lbls_b)))
ax_b.set_yticklabels(row_lbls_b, fontsize=6.2, color=INK)
ax_b.get_yticklabels()[-1].set_fontweight("bold")
ax_b.set_title("Per-lineage dissociation bias (ΔCLR = Spatial − Droplet scRNA; * P<0.05, ** <0.01, *** <1e-3)", fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_b.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
cb_b = plt.colorbar(im_b, ax=ax_b, fraction=0.024, pad=0.018)
cb_b.set_label("ΔCLR (Spatial − scRNA)", fontsize=6.2, color=INK)
cb_b.ax.tick_params(labelsize=5.6)
ax_b.text(-0.26, 1.07, "b", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ROW 2: c — Platform-resolved compositions across 6 multi-platform organs
row2 = gridspec.GridSpecFromSubplotSpec(1, 6, wspace=0.22, subplot_spec=outer[1])
SHOW_ORGS = ["Lung", "Brain", "Intestine", "Kidney", "Breast", "Liver"]
PLAT_ORD = ["Xenium", "CosMx", "MERFISH", "Slide-seq", "Stereo-seq", "Atera", "Droplet snRNA", "Droplet scRNA"]
SHORT_P = {
    "Xenium": "Xen", "CosMx": "Cos", "MERFISH": "MER", "Slide-seq": "Sld",
    "Stereo-seq": "Ste", "Atera": "Ate", "Droplet snRNA": "snRNA", "Droplet scRNA": "scRNA",
}
for oi, org in enumerate(SHOW_ORGS):
    ax_c = fig.add_subplot(row2[oi])
    lins = ORGAN_LINS[org]
    sub = df[df["organ"] == org]
    plats_here = [p for p in PLAT_ORD if (sub["platform"] == p).sum() >= (3 if p.startswith("Droplet") else 2)]
    xp = np.arange(len(plats_here))
    bottoms = np.zeros(len(plats_here))
    bar_lbls = []
    plat_props = {}
    for pl in plats_here:
        psub = sub[sub["platform"] == pl]
        n_s = len(psub)
        bar_lbls.append(f"{SHORT_P[pl]}\n({n_s})")
        st_m = psub.groupby("study_id")[lins].median().median()
        tot = st_m.sum()
        plat_props[pl] = (st_m / tot * 100.0) if tot > 0 else st_m * 0.0

    for l in lins:
        vals = np.array([plat_props[pl][l] for pl in plats_here])
        ax_c.bar(xp, vals, bottom=bottoms, width=0.68, color=LIN_PAL[l], edgecolor="white", lw=0.35)
        bottoms += vals

    n_sp_p = sum(1 for p in plats_here if not p.startswith("Droplet"))
    if 0 < n_sp_p < len(plats_here):
        ax_c.axvline(n_sp_p - 0.5, color=INK, ls="--", lw=0.85, zorder=5)

    ax_c.set_xticks(xp)
    ax_c.set_xticklabels(bar_lbls, fontsize=5.3, color=INK)
    ax_c.set_ylim(0, 104)
    if oi == 0:
        ax_c.set_ylabel("Harmonised composition (%)", fontsize=7.4, color=INK)
        ax_c.text(-0.30, 1.07, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)
    ax_c.set_title(org, fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=5)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

handles = [plt.Rectangle((0, 0), 1, 1, facecolor=LIN_PAL[l], edgecolor="white", lw=0.4, label=l) for l in ALL_LINS]
fig.legend(handles=handles, loc="lower center", ncol=9, frameon=False, fontsize=6.8, bbox_to_anchor=(0.515, 0.285))

# ROW 3: d — Paired organ-level proof: Spatial platforms vs snRNA vs scRNA + Pan-organ lineage bias forest
row3 = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[0.95, 1.25], wspace=0.28, subplot_spec=outer[2])
ax_d1 = fig.add_subplot(row3[0])
ax_d2 = fig.add_subplot(row3[1])

# d1: Paired organ-level Aitchison distance (Between-Spatial vs Spatial-snRNA vs Spatial-scRNA across all 8 multi-platform organs)
piv_ai = df_ai.pivot(index="organ", columns="dplat", values="aitch")
ws_s = df_ai.groupby("organ")["within_sp"].first()
piv_ai["Between spatial"] = ws_s
piv_ai = piv_ai.dropna(subset=["Between spatial", "Droplet scRNA"])
cols_d1 = [("Between spatial", C_SP, "Between spatial\nplatforms"),
           ("Droplet snRNA",   C_SN, "Spatial vs\nDroplet snRNA"),
           ("Droplet scRNA",   C_SC, "Spatial vs\nDroplet scRNA")]
for xi, (ck, col, lbl) in enumerate(cols_d1):
    vals = piv_ai[ck].dropna().values
    ax_d1.boxplot([vals], positions=[xi], widths=0.40, patch_artist=True, showfliers=False,
                  medianprops=dict(color=INK, lw=1.3),
                  boxprops=dict(facecolor=col, edgecolor=INK, lw=0.75, alpha=0.80),
                  whiskerprops=dict(color=INK, lw=0.75), capprops=dict(color=INK, lw=0.75), zorder=3)
    ax_d1.scatter(np.full(len(vals), xi), vals, s=22, color=col, edgecolor="white", lw=0.5, zorder=5)
    ax_d1.text(xi, np.median(vals) + 0.14, f"{np.median(vals):.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=INK, zorder=6)

# Connect each organ across the 3 groups with faint grey lines
for org_k, r in piv_ai.iterrows():
    xs, ys = [], []
    for xi, (ck, _, _) in enumerate(cols_d1):
        if pd.notna(r[ck]):
            xs.append(xi); ys.append(r[ck])
    ax_d1.plot(xs, ys, color="#B8BFC9", lw=0.75, alpha=0.7, zorder=2)

p_sp_sc = wilcoxon(piv_ai["Between spatial"], piv_ai["Droplet scRNA"], alternative="less").pvalue
both_sn = piv_ai.dropna(subset=["Droplet snRNA", "Droplet scRNA"])
p_sn_sc = wilcoxon(both_sn["Droplet snRNA"], both_sn["Droplet scRNA"], alternative="less").pvalue if len(both_sn) >= 5 else np.nan
ax_d1.plot([0, 0, 2, 2], [6.2, 6.45, 6.45, 6.2], color=INK, lw=0.8)
ax_d1.text(1.0, 6.52, f"Paired Wilcoxon P = {p_sp_sc:.3g} {pstars(p_sp_sc)}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INK)
ax_d1.set_xticks([0, 1, 2])
ax_d1.set_xticklabels([c[2] for c in cols_d1], fontsize=6.6, color=INK)
ax_d1.set_ylabel("Organ Aitchison distance", fontsize=7.3, color=INK)
ax_d1.set_ylim(0, 7.3)
ax_d1.set_title("Paired across organs: spatial platforms agree best (n=8 organs)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=6)
ax_d1.spines["top"].set_visible(False); ax_d1.spines["right"].set_visible(False)
ax_d1.grid(axis="y", color=GRID, lw=0.5); ax_d1.set_axisbelow(True)
ax_d1.text(-0.13, 1.09, "d", transform=ax_d1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# d2: Pan-organ per-lineage ΔCLR summary comparing scRNA bias vs snRNA bias
shared_lins = ["Fibroblast", "Mural/Muscle", "Endothelial", "Epithelial", "B/Plasma", "Myeloid/Heme", "T/NK"]
yl = np.arange(len(shared_lins))[::-1]
ax_d2.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
for yi, lin in zip(yl, shared_lins):
    v_sc = df_dc[(df_dc["dplat"] == "Droplet scRNA") & (df_dc["lineage"] == lin)]["delta_clr"].values
    v_sn = df_dc[(df_dc["dplat"] == "Droplet snRNA") & (df_dc["lineage"] == lin)]["delta_clr"].values
    if len(v_sc):
        ax_d2.barh(yi + 0.17, np.median(v_sc), height=0.30, color=C_SC, edgecolor=INK, lw=0.5, alpha=0.85,
                   label="Spatial − Droplet scRNA (median across organs)" if yi == yl[0] else "", zorder=3)
        ax_d2.scatter(v_sc, np.full(len(v_sc), yi + 0.17), s=14, color=C_SC, edgecolor="white", lw=0.35, zorder=5)
    if len(v_sn):
        ax_d2.barh(yi - 0.17, np.median(v_sn), height=0.30, color=C_SN, edgecolor=INK, lw=0.5, alpha=0.85,
                   label="Spatial − Droplet snRNA (median across organs)" if yi == yl[0] else "", zorder=3)
        ax_d2.scatter(v_sn, np.full(len(v_sn), yi - 0.17), s=14, color=C_SN, edgecolor="white", lw=0.35, zorder=5)

ax_d2.set_yticks(yl)
ax_d2.set_yticklabels(shared_lins, fontsize=6.6, fontweight="bold", color=INK)
ax_d2.set_xlabel("Pan-organ ΔCLR (Spatial − Droplet; >0 spatial higher, <0 droplet higher)", fontsize=7.0, color=INK)
ax_d2.set_title("Universal pan-organ dissociation shifts (each dot = 1 organ)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=6)
ax_d2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=5.8)
ax_d2.spines["top"].set_visible(False); ax_d2.spines["right"].set_visible(False)
ax_d2.grid(axis="x", color=GRID, lw=0.5); ax_d2.set_axisbelow(True)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"EDF_CROSS_TECH_COMPOSITION.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved pan-organ {OUT}/EDF_CROSS_TECH_COMPOSITION.{{png,pdf}}")
