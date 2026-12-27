#!/usr/bin/env python3
"""
Build Extended Data Figure: In situ microenvironment remodelling and anatomically annotated
spatial niches across five human organs (EDF_FIG3_MICROENV.{png,pdf}):
  a. Bystander cell-type lineage enrichment around active L+/R+ hubs vs distant R+ regions
     across 12 flagship genetically anchored disease circuits (multi-study median Cohen's d).
  b. Secondary secreted paracrine feedback modules (Chemokines, Cytokines, ECM remodelling,
     Complement, Angiogenesis; excluding each circuit's own L & R genes) + top effectors.
  c-h. Six anatomically annotated spatial microenvironment maps across 5 organs (Xenium 5K
       Dermatitis x2, Xenium 5K CRC, Xenium 5K IBD, Xenium Prime 5K Breast cancer, Visium AD)
       with data-driven anatomical landmark labels and exact physical scale bars.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

LR = Path("/data/yzy21/yy/space_agent/lr_atlas")
GDIR = LR / "bench" / "gwas_ccc"
STD = Path("/data/yzy21/yy/space_agent/hsa/standardised")
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1E222B"
MUT = "#5A6070"
C_UP = "#B23A48"
C_DN = "#3B6FA0"
C_GOLD = "#C98A2E"
C_PURP = "#6B4E9B"

# Load quantitative microenvironment tables
df_lin = pd.read_csv(GDIR / "microenv_bystander_summary.csv")
df_par = pd.read_csv(GDIR / "microenv_paracrine_summary.csv")

CIRCUITS = [
    ("Dermatitis",         "CCL19|CCR7",        "Derm: CCL19→CCR7"),
    ("Dermatitis",         "IL15|IL2RB",        "Derm: IL15→IL2RB"),
    ("IBD",                "TNFSF11|TNFRSF11A", "IBD: TNFSF11→TNFRSF11A"),
    ("IBD",                "RSPO3|LGR4",        "IBD: RSPO3→LGR4"),
    ("Breast_cancer",      "TGFB1|TGFBR2",      "Breast: TGFB1→TGFBR2"),
    ("Colorectal_cancer",  "COL10A1|ITGA1",     "CRC: COL10A1→ITGA1"),
    ("IBD",                "LAMC1|ITGAV",       "IBD: LAMC1→ITGAV"),
    ("Colorectal_cancer",  "CDH1|ITGA2",        "CRC: CDH1→ITGA2"),
    ("Colorectal_cancer",  "NTN4|UNC5B",        "CRC: NTN4→UNC5B"),
    ("Breast_cancer",      "NTN4|NTRK2",        "Breast: NTN4→NTRK2"),
    ("Alzheimers_disease", "APP|TREM2",         "AD: APP→TREM2"),
    ("Alzheimers_disease", "APOE|TREM2",        "AD: APOE→TREM2"),
]

LIN_COLS = [
    ("L_T_NK",        "T / NK"),
    ("L_Myeloid_Mac", "Myeloid /\nMicroglia"),
    ("L_B_Plasma",    "B / Plasma"),
    ("L_CAF_Fibro",   "CAF /\nFibroblast"),
    ("L_Endothelial", "Endothelial"),
    ("L_Epithelial",  "Epithelial"),
    ("L_Neuron",      "Neuron"),
    ("L_Astro_Oligo", "Astro /\nOligo"),
]

PAR_COLS = [
    ("M_Chemokines",   "Chemokines"),
    ("M_Cytokines",    "Cytokines"),
    ("M_ECM_Remodel",  "ECM /\nProteases"),
    ("M_Complement",   "Complement"),
    ("M_Angiogenesis", "Angiogenesis"),
]

# Helper: find peak spatial density point (x, y) of a boolean mask on 2D coordinates
def _peak_point(xy: np.ndarray, mask: np.ndarray, nbins: int = 24, avoid: list[tuple[float, float]] | None = None, min_sep: float = 0.0):
    pts = xy[mask]
    if len(pts) < 10:
        return None
    x0, x1 = xy[:, 0].min(), xy[:, 0].max()
    y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=nbins, range=[[x0, x1], [y0, y1]])
    # Rank bins by density descending, pick first far enough from existing landmarks
    order = np.argsort(H.ravel())[::-1]
    for flat_i in order:
        if H.ravel()[flat_i] <= 0:
            break
        ix, iy = np.unravel_index(flat_i, H.shape)
        cx = 0.5 * (xe[ix] + xe[ix + 1])
        cy = 0.5 * (ye[iy] + ye[iy + 1])
        if avoid and min_sep > 0:
            if any(np.hypot(cx - ax, cy - ay) < min_sep for ax, ay in avoid):
                continue
        return (float(cx), float(cy))
    return (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])))


def _load_section_for_map(path: Path, ga: str, gb: str, extra_genes: list[str], max_bg: int = 45000):
    adata = ad.read_h5ad(path)
    xy = np.asarray(adata.obsm["spatial"][:, :2], dtype=float)
    vnames = pd.Index(adata.var_names.astype(str))
    if not vnames.is_unique:
        keep_v = ~vnames.duplicated()
        adata = adata[:, keep_v]
        vnames = pd.Index(adata.var_names.astype(str))

    if adata.n_obs > max_bg:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(adata.n_obs, size=max_bg, replace=False))
        adata = adata[idx]
        xy = xy[idx]

    X = adata.X
    gdict = {}
    for g in [ga, gb] + extra_genes:
        if g in vnames:
            v = X[:, vnames.get_loc(g)]
            gdict[g] = v.toarray().ravel().astype(float) if sparse.issparse(v) else np.asarray(v, dtype=float).ravel()
        else:
            gdict[g] = np.zeros(len(xy), dtype=float)
    cts = adata.obs["cell_type"].astype(str).values if "cell_type" in adata.obs.columns else None
    return xy, gdict, cts


def _add_landmark_pill(ax, xy_pt, xy_txt, label, col=INK):
    ax.annotate(
        label, xy=xy_pt, xytext=xy_txt, textcoords="data",
        ha="center", va="center", fontsize=5.6, fontweight="bold", color=col,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, lw=0.75, alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.75, mutation_scale=6, shrinkA=1, shrinkB=2),
        zorder=10,
    )


def _draw_scalebar(ax, x_min, x_max, y_min, y_max, sb_um: float, sb_lbl: str):
    xr = x_max - x_min
    yr = y_max - y_min
    bx1 = x_max - 0.04 * xr
    bx0 = bx1 - sb_um
    by = y_max - 0.04 * yr  # bottom-right (after invert_yaxis, y_max is bottom!)
    ax.plot([bx0, bx1], [by, by], color=INK, lw=2.2, solid_capstyle="butt", zorder=11)
    ax.text(0.5 * (bx0 + bx1), by - 0.025 * yr, sb_lbl, ha="center", va="bottom",
            fontsize=5.8, fontweight="bold", color=INK,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.75), zorder=11)


# ── Build Figure ───────────────────────────────────────────────────────────
fig = plt.figure(figsize=(17.2, 16.8), dpi=300)
outer = gridspec.GridSpec(3, 1, height_ratios=[0.92, 1.05, 1.05], hspace=0.28, figure=fig,
                          left=0.08, right=0.985, top=0.96, bottom=0.03)

# ── ROW 1: Panels a (Bystander lineages) + b (Secondary paracrine feedback) ──
row1 = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[0.16, 1.20, 1.08], wspace=0.34, subplot_spec=outer[0])
ax_a = fig.add_subplot(row1[1])
ax_b = fig.add_subplot(row1[2])

mat_a = np.zeros((len(CIRCUITS), len(LIN_COLS)), dtype=float)
pmat_a = np.ones((len(CIRCUITS), len(LIN_COLS)), dtype=float)
row_lbls = []
for ri, (coh, pr, lbl) in enumerate(CIRCUITS):
    sub = df_lin[(df_lin["cohort"] == coh) & (df_lin["pair"] == pr)]
    if len(sub):
        r0 = sub.iloc[0]
        row_lbls.append(f"{lbl} ({int(r0['n_st'])}st)")
        for ci, (lc, _) in enumerate(LIN_COLS):
            mat_a[ri, ci] = float(r0[lc]) if pd.notna(r0[lc]) else 0.0
            pv = r0.get(f"p_{lc}", np.nan)
            pmat_a[ri, ci] = float(pv) if pd.notna(pv) else 1.0
    else:
        row_lbls.append(lbl)

im_a = ax_a.imshow(np.clip(mat_a, -0.85, 0.85), cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
for ri in range(len(CIRCUITS)):
    for ci in range(len(LIN_COLS)):
        val, pv = mat_a[ri, ci], pmat_a[ri, ci]
        st = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
        txt_c = "white" if abs(val) >= 0.48 else INK
        if st:
            ax_a.text(ci, ri, f"{val:+.2f}\n{st}", ha="center", va="center", fontsize=5.0, fontweight="bold", color=txt_c, linespacing=0.85)
        elif abs(val) >= 0.20:
            ax_a.text(ci, ri, f"{val:+.2f}", ha="center", va="center", fontsize=4.9, color=txt_c)

for sep_r in [3.5, 6.5, 9.5]:
    ax_a.axhline(sep_r, color="white", lw=1.6, zorder=4)
    ax_a.axhline(sep_r, color=MUT, lw=0.5, ls="--", zorder=5)

ax_a.set_xticks(np.arange(len(LIN_COLS)))
ax_a.set_xticklabels([x[1] for x in LIN_COLS], fontsize=6.3, fontweight="bold", color=INK)
ax_a.set_yticks(np.arange(len(CIRCUITS)))
ax_a.set_yticklabels(row_lbls, fontsize=6.1, color=INK)
ax_a.set_title("Bystander microenvironment lineage enrichment (active hub vs distant R+)", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_a.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)

cax_a = inset_axes(ax_a, width="2.8%", height="68%", loc="center left", bbox_to_anchor=(1.02, 0.0, 1.0, 1.0), bbox_transform=ax_a.transAxes, borderpad=0)
cb_a = plt.colorbar(im_a, cax=cax_a, orientation="vertical")
cb_a.set_ticks([-0.8, -0.4, 0, 0.4, 0.8])
cb_a.ax.tick_params(labelsize=5.4, length=2, pad=1.5)
cb_a.set_label("Median Cohen's d", fontsize=5.6, color=INK, labelpad=2)
ax_a.text(-0.34, 1.06, "a", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel b: Secondary secreted paracrine feedback modules + top 3 induced effectors on right!
mat_b = np.zeros((len(CIRCUITS), len(PAR_COLS)), dtype=float)
pmat_b = np.ones((len(CIRCUITS), len(PAR_COLS)), dtype=float)
gcols_par = [c for c in df_par.columns if c.startswith("G_")]
top_eff_strs = []
for ri, (coh, pr, lbl) in enumerate(CIRCUITS):
    sub = df_par[(df_par["cohort"] == coh) & (df_par["pair"] == pr)]
    if len(sub):
        r0 = sub.iloc[0]
        for ci, (mc, _) in enumerate(PAR_COLS):
            mat_b[ri, ci] = float(r0[mc]) if pd.notna(r0[mc]) else 0.0
            pv = r0.get(f"p_{mc}", np.nan)
            pmat_b[ri, ci] = float(pv) if pd.notna(pv) else 1.0
        # Top 3 induced secondary secreted effectors (excluding L & R)
        ga, gb = pr.split("|")
        gvals = [(c[2:], float(r0[c])) for c in gcols_par if pd.notna(r0[c]) and c[2:] not in (ga, gb)]
        gvals.sort(key=lambda x: -x[1])
        pos_g = [g for g, v in gvals[:3] if v > 0.12]
        top_eff_strs.append(", ".join(pos_g) if pos_g else "— (homeostatic)")
    else:
        top_eff_strs.append("")

im_b = ax_b.imshow(np.clip(mat_b, -0.85, 0.85), cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
for ri in range(len(CIRCUITS)):
    for ci in range(len(PAR_COLS)):
        val, pv = mat_b[ri, ci], pmat_b[ri, ci]
        st = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
        txt_c = "white" if abs(val) >= 0.48 else INK
        if st:
            ax_b.text(ci, ri, f"{val:+.2f}\n{st}", ha="center", va="center", fontsize=5.1, fontweight="bold", color=txt_c, linespacing=0.85)
        elif abs(val) >= 0.18:
            ax_b.text(ci, ri, f"{val:+.2f}", ha="center", va="center", fontsize=5.0, color=txt_c)
    # Right-side top induced secreted effectors text
    ax_b.text(len(PAR_COLS) - 0.38, ri, f"  {top_eff_strs[ri]}", ha="left", va="center", fontsize=5.5,
              fontweight="bold" if not top_eff_strs[ri].startswith("—") else "normal",
              color=INK if not top_eff_strs[ri].startswith("—") else MUT)

for sep_r in [3.5, 6.5, 9.5]:
    ax_b.axhline(sep_r, color="white", lw=1.6, zorder=4)
    ax_b.axhline(sep_r, color=MUT, lw=0.5, ls="--", zorder=5)

ax_b.set_xlim(-0.5, len(PAR_COLS) + 2.35)
ax_b.set_xticks(np.arange(len(PAR_COLS)))
ax_b.set_xticklabels([x[1] for x in PAR_COLS], fontsize=6.3, fontweight="bold", color=INK)
ax_b.set_yticks(np.arange(len(CIRCUITS)))
ax_b.set_yticklabels([""] * len(CIRCUITS))
ax_b.tick_params(axis="y", length=0)
ax_b.text(len(PAR_COLS) - 0.32, -0.62, "Top induced effectors", ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=MUT)
ax_b.set_title("Secondary paracrine feedback (excl. L & R)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=12)
for sp in ("top", "right"):
    ax_b.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax_b.spines[sp].set_edgecolor("#D0D4DD"); ax_b.spines[sp].set_linewidth(0.7)
ax_b.text(-0.08, 1.06, "b", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── ROWS 2 & 3: Six Anatomically Annotated Spatial Microenvironment Maps (c–h) ──
row2 = gridspec.GridSpecFromSubplotSpec(1, 3, wspace=0.16, subplot_spec=outer[1])
row3 = gridspec.GridSpecFromSubplotSpec(1, 3, wspace=0.16, subplot_spec=outer[2])
map_axes = [fig.add_subplot(row2[0]), fig.add_subplot(row2[1]), fig.add_subplot(row2[2]),
            fig.add_subplot(row3[0]), fig.add_subplot(row3[1]), fig.add_subplot(row3[2])]

# Pastel tissue compartment palette
COMP_COL = {
    "epi":   "#EFE2BE",  # Epidermis / Crypts / Tumour epithelium / Grey matter
    "stroma":"#D4E6D9",  # Dermis / Fibrotic stroma / CAF
    "muscle":"#DFD6EC",  # Muscularis / White matter
    "immune":"#C7DDF4",  # Immune / T / Mac / Plasma infiltrate
    "other": "#E6E8EE",
}

def _plot_annotated_tissue(ax, letter, title_s, sub_s, path, ga, gb, comp_fn, landmarks_fn, sb_um=1000.0, sb_lbl="1 mm", extra_genes=None, pt_bg=1.0, pt_fg=3.0, q_a=0.0, q_b=0.0):
    xy, gdict, cts = _load_section_for_map(path, ga, gb, extra_genes or [])
    comps = comp_fn(xy, gdict, cts)
    # Draw soft anatomical compartments
    for k in ("other", "epi", "stroma", "muscle", "immune"):
        m = comps == k
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=pt_bg, color=COMP_COL[k], alpha=0.65, linewidths=0, rasterized=True, zorder=1)

    va, vb = gdict[ga], gdict[gb]
    thr_a = np.quantile(va[va > 0], q_a) if (q_a > 0 and (va > 0).any()) else 0.0
    thr_b = np.quantile(vb[vb > 0], q_b) if (q_b > 0 and (vb > 0).any()) else 0.0
    ma = va > thr_a
    mb = vb > thr_b

    # Active hub = R+ within 50 um (or 150 um for Visium) of L+
    hub_mask = np.zeros(len(xy), dtype=bool)
    if ma.sum() >= 5 and mb.sum() >= 5:
        nn_r = 160.0 if len(xy) < 8000 else 55.0
        d_rl, _ = cKDTree(xy[ma]).query(xy[mb], k=1)
        mb_idx = np.where(mb)[0]
        hub_mask[mb_idx[d_rl <= nn_r]] = True
        # Also include direct co-expression
        hub_mask |= (ma & mb)

    ax.scatter(xy[ma & ~hub_mask, 0], xy[ma & ~hub_mask, 1], s=pt_fg * 0.75, color=C_DN, alpha=0.72, linewidths=0, rasterized=True, zorder=3)
    ax.scatter(xy[mb & ~hub_mask, 0], xy[mb & ~hub_mask, 1], s=pt_fg * 0.75, color=C_GOLD, alpha=0.72, linewidths=0, rasterized=True, zorder=4)
    if hub_mask.any():
        ax.scatter(xy[hub_mask, 0], xy[hub_mask, 1], s=pt_fg * 1.35, color=C_UP, alpha=0.92, linewidths=0, rasterized=True, zorder=5)

    x0, x1 = xy[:, 0].min(), xy[:, 0].max()
    y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    pad_x = 0.07 * (x1 - x0)
    pad_y = 0.08 * (y1 - y0)
    ax.set_xlim(x0 - pad_x, x1 + pad_x)
    ax.set_ylim(y1 + pad_y, y0 - pad_y)  # inverted y
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#C9CED8"); sp.set_linewidth(0.75)

    # Data-driven anatomical landmarks
    landmarks_fn(ax, xy, gdict, cts, comps, hub_mask, x0, x1, y0, y1)

    _draw_scalebar(ax, x0 - pad_x, x1 + pad_x, y0 - pad_y, y1 + pad_y, sb_um, sb_lbl)

    # Compact legend in top-right
    leg_h = [
        Line2D([], [], ls="", marker="o", color=C_DN, ms=3.8, label=f"{ga}+"),
        Line2D([], [], ls="", marker="o", color=C_GOLD, ms=3.8, label=f"{gb}+"),
        Line2D([], [], ls="", marker="o", color=C_UP, ms=4.2, label="Active hub"),
    ]
    ax.legend(handles=leg_h, loc="upper right", frameon=True, facecolor="white", edgecolor="#D8DCE4",
              fontsize=5.3, handletextpad=0.15, borderpad=0.25, labelspacing=0.2)
    ax.set_title(title_s, fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=4)
    ax.text(0.02, 0.025, sub_s, transform=ax.transAxes, fontsize=5.3, color=MUT,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#E0E3EA", alpha=0.88), zorder=11)
    ax.text(-0.04, 1.03, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)


# Helper to place pill neatly toward outer edge away from tissue center
def _place_pill_near(ax, pt, x0, x1, y0, y1, dx_frac, dy_frac, label, col=INK):
    if pt is None:
        return
    xr, yr = x1 - x0, y1 - y0
    tx = np.clip(pt[0] + dx_frac * xr, x0 + 0.14 * xr, x1 - 0.14 * xr)
    ty = np.clip(pt[1] + dy_frac * yr, y0 + 0.11 * yr, y1 - 0.13 * yr)
    _add_landmark_pill(ax, pt, (tx, ty), label, col=col)


# c: Dermatitis Xenium 5K — CCL19 -> CCR7 (patient_DM21)
def _comp_skin(xy, gd, cts):
    out = np.full(len(xy), "other", dtype=object)
    if cts is not None:
        out[np.isin(cts, ["keratinocyte", "epithelial cell"])] = "epi"
        out[np.isin(cts, ["fibroblast", "perivascular cell", "smooth muscle"])] = "stroma"
        out[np.isin(cts, ["T cell", "macrophage", "B cell", "leukocyte", "plasma cell"])] = "immune"
    return out

def _lm_derm_ccl19(ax, xy, gd, cts, comps, hub, x0, x1, y0, y1):
    used = []
    sep = 0.16 * (x1 - x0)
    # Pick distinct high-density epidermis point in upper half, hub in middle, dermis in lower
    m_epi_top = (comps == "epi") & (xy[:, 1] < 0.5 * (y0 + y1))
    p_epi = _peak_point(xy, m_epi_top if m_epi_top.sum() >= 20 else (comps == "epi"), avoid=used, min_sep=sep)
    if p_epi: used.append(p_epi); _place_pill_near(ax, p_epi, x0, x1, y0, y1, -0.28, -0.10, "Epidermis\n(KRT14+)", "#7A5C1E")
    p_hub = _peak_point(xy, hub, avoid=used, min_sep=sep)
    if p_hub: used.append(p_hub); _place_pill_near(ax, p_hub, x0, x1, y0, y1, -0.34, 0.04, "Perivascular lymphoid\nhub (CCL19→CCR7)", C_UP)
    m_der_lo = (comps == "stroma") & (xy[:, 1] > 0.55 * (y0 + y1))
    p_der = _peak_point(xy, m_der_lo if m_der_lo.sum() >= 20 else (comps == "stroma"), avoid=used, min_sep=sep)
    if p_der: used.append(p_der); _place_pill_near(ax, p_der, x0, x1, y0, y1, -0.24, 0.16, "Reticular dermis\n(Fibroblast)", "#2D6A4F")

_plot_annotated_tissue(
    map_axes[0], "c",
    "Dermatitis (Xenium 5K): CCL19→CCR7",
    "zenodo:20388042 patient_DM21 | Sand: Epidermis, Sage: Dermis, Sky: Immune",
    STD / "Zenodo_zenodo_20388042_patient_DM21_47c4940c.h5ad",
    "CCL19", "CCR7", _comp_skin, _lm_derm_ccl19, sb_um=1000.0, sb_lbl="1 mm", pt_bg=1.3, pt_fg=3.2
)

# d: Dermatitis Xenium 5K — IL15 -> IL2RB (patient_DM9)
def _lm_derm_il15(ax, xy, gd, cts, comps, hub, x0, x1, y0, y1):
    used = []
    sep = 0.16 * (x1 - x0)
    p_epi = _peak_point(xy, comps == "epi", avoid=used, min_sep=sep)
    if p_epi: used.append(p_epi); _place_pill_near(ax, p_epi, x0, x1, y0, y1, -0.14, -0.16, "Epidermis\n(Keratinocyte)", "#7A5C1E")
    p_hub = _peak_point(xy, hub, avoid=used, min_sep=sep)
    if p_hub: used.append(p_hub); _place_pill_near(ax, p_hub, x0, x1, y0, y1, 0.04, -0.20, "Dermal–epidermal\nIL15→IL2RB infiltrate", C_UP)
    p_der = _peak_point(xy, comps == "stroma", avoid=used, min_sep=sep)
    if p_der: used.append(p_der); _place_pill_near(ax, p_der, x0, x1, y0, y1, 0.04, 0.18, "Dermis\n(Fibroblast)", "#2D6A4F")

_plot_annotated_tissue(
    map_axes[1], "d",
    "Dermatitis (Xenium 5K): IL15→IL2RB",
    "zenodo:20388042 patient_DM9 | Interface cytotoxic T/NK infiltrate",
    STD / "Zenodo_zenodo_20388042_patient_DM9_b0584d9e.h5ad",
    "IL15", "IL2RB", _comp_skin, _lm_derm_il15, sb_um=1000.0, sb_lbl="1 mm", pt_bg=1.1, pt_fg=2.8
)

# e: Colorectal cancer Xenium 5K — COL10A1 -> ITGA1 (zenodo:18000255)
def _comp_crc(xy, gd, cts):
    out = np.full(len(xy), "other", dtype=object)
    if cts is not None:
        out[np.isin(cts, ["epithelial cell", "progenitor"])] = "epi"
        out[np.isin(cts, ["fibroblast", "perivascular cell"])] = "stroma"
        out[np.isin(cts, ["smooth muscle"])] = "muscle"
        out[np.isin(cts, ["T cell", "macrophage", "B cell", "plasma cell"])] = "immune"
    return out

def _lm_crc(ax, xy, gd, cts, comps, hub, x0, x1, y0, y1):
    used = []
    sep = 0.20 * (x1 - x0)
    p_hub = _peak_point(xy, hub, avoid=used, min_sep=sep)
    if p_hub: used.append(p_hub); _place_pill_near(ax, p_hub, x0, x1, y0, y1, -0.22, -0.14, "Desmoplastic invasive\nfront (COL10A1→ITGA1)", C_UP)
    p_epi = _peak_point(xy, comps == "epi", avoid=used, min_sep=sep)
    if p_epi: used.append(p_epi); _place_pill_near(ax, p_epi, x0, x1, y0, y1, 0.20, 0.12, "Tumour epithelial\ncore (EPCAM+)", "#7A5C1E")
    p_imm = _peak_point(xy, comps == "immune", avoid=used, min_sep=sep)
    if p_imm: used.append(p_imm); _place_pill_near(ax, p_imm, x0, x1, y0, y1, -0.18, 0.16, "Immune / stromal\nmargin (T/Mac)", C_DN)

_plot_annotated_tissue(
    map_axes[2], "e",
    "Colorectal ca. (Xenium 5K): COL10A1→ITGA1",
    "zenodo:18000255 | Sand: Tumour epi., Sage: CAF stroma, Sky: Immune",
    STD / "Zenodo_zenodo_18000255_xenium5K_Colorectal_xenium5K_Colorectal_e7082aea.h5ad",
    "COL10A1", "ITGA1", _comp_crc, _lm_crc, sb_um=2000.0, sb_lbl="2 mm", pt_bg=0.9, pt_fg=2.5
)

# f: IBD Xenium 5K — RSPO3 -> LGR4 (GSE339323 GSM9893496)
def _lm_ibd(ax, xy, gd, cts, comps, hub, x0, x1, y0, y1):
    used = []
    sep = 0.20 * (x1 - x0)
    p_hub = _peak_point(xy, hub, avoid=used, min_sep=sep)
    if p_hub: used.append(p_hub); _place_pill_near(ax, p_hub, x0, x1, y0, y1, -0.22, -0.15, "Crypt-base myofibro.\nniche (RSPO3→LGR4)", C_UP)
    p_mus = _peak_point(xy, comps == "muscle", avoid=used, min_sep=sep)
    if p_mus: used.append(p_mus); _place_pill_near(ax, p_mus, x0, x1, y0, y1, 0.18, 0.16, "Muscularis /\nsubmucosa", C_PURP)
    p_imm = _peak_point(xy, comps == "immune", avoid=used, min_sep=sep)
    if p_imm: used.append(p_imm); _place_pill_near(ax, p_imm, x0, x1, y0, y1, 0.20, -0.12, "Lamina propria\ninfiltrate (T/Plasma)", C_DN)

_plot_annotated_tissue(
    map_axes[3], "f",
    "IBD colon (Xenium 5K): RSPO3→LGR4",
    "GSE339323 GSM9893496 | Sand: Crypts, Lavender: Muscularis, Sky: Immune",
    STD / "GEO_GSE339323_GSM9893496_1515c4ed.h5ad",
    "RSPO3", "LGR4", _comp_crc, _lm_ibd, sb_um=2000.0, sb_lbl="2 mm", pt_bg=0.9, pt_fg=2.5
)

# g: Breast cancer Xenium Prime 5K — TGFB1 -> TGFBR2 (10x FFPE)
def _lm_breast(ax, xy, gd, cts, comps, hub, x0, x1, y0, y1):
    used = []
    sep = 0.15 * (x1 - x0)
    p_hub = _peak_point(xy, hub, avoid=used, min_sep=sep)
    if p_hub: used.append(p_hub); _place_pill_near(ax, p_hub, x0, x1, y0, y1, -0.22, 0.14, "Fibrotic / myeloid\nTGFB1→TGFBR2 hub", C_UP)
    p_epi = _peak_point(xy, comps == "epi", avoid=used, min_sep=sep)
    if p_epi: used.append(p_epi); _place_pill_near(ax, p_epi, x0, x1, y0, y1, 0.18, -0.12, "Ductal carcinoma\nnests (KRT19+)", "#7A5C1E")
    p_str = _peak_point(xy, comps == "stroma", avoid=used, min_sep=sep)
    if p_str: used.append(p_str); _place_pill_near(ax, p_str, x0, x1, y0, y1, 0.18, 0.14, "Desmoplastic\nCAF stroma", "#2D6A4F")

_plot_annotated_tissue(
    map_axes[4], "g",
    "Breast ca. (Xenium Prime 5K): TGFB1→TGFBR2",
    "10x Xenium Prime FFPE | Sand: Carcinoma nests, Sage: Stroma, Sky: Immune",
    STD / "10x_Datasets_10xgenomics_com_datasets_xenium_prime_ffpe_human_breast_cancer_Xenium_Prime_Human_Breast_Cancer_F_c7648c7f.h5ad",
    "TGFB1", "TGFBR2", _comp_crc, _lm_breast, sb_um=2000.0, sb_lbl="2 mm", pt_bg=0.85, pt_fg=2.6, q_a=0.40, q_b=0.40
)

# h: Alzheimer's Visium frontal cortex — APP -> TREM2 (GSE263034 GSM8184314)
def _comp_ad(xy, gd, cts):
    def _z(v):
        s = float(np.std(v))
        return (v - float(np.mean(v))) / (s if s > 1e-9 else 1.0)
    z_gm = _z(gd["SNAP25"] + gd["SLC17A7"])
    z_wm = _z(gd["MBP"] + gd["PLP1"])
    z_mg = _z(gd["C1QA"] + gd["AIF1"])
    out = np.full(len(xy), "other", dtype=object)
    out[(z_gm > 0.2) & (z_gm >= z_wm)] = "epi"     # Cortical grey matter (sand)
    out[(z_wm > 0.5) & (z_wm > z_gm)]  = "muscle"  # Subcortical white matter (lavender)
    out[z_mg > 1.2] = "immune"                     # Complement/microglial niches (sky)
    return out

def _lm_ad(ax, xy, gd, cts, comps, hub, x0, x1, y0, y1):
    used = []
    sep = 0.15 * (x1 - x0)
    p_hub = _peak_point(xy, hub, nbins=14, avoid=used, min_sep=sep)
    if p_hub: used.append(p_hub); _place_pill_near(ax, p_hub, x0, x1, y0, y1, -0.18, -0.16, "Plaque-adjacent\nAPP→TREM2 / C1QA+ hub", C_UP)
    p_gm = _peak_point(xy, comps == "epi", nbins=14, avoid=used, min_sep=sep)
    if p_gm: used.append(p_gm); _place_pill_near(ax, p_gm, x0, x1, y0, y1, 0.18, -0.14, "Cortical grey matter\n(SNAP25+ L2–L6)", "#7A5C1E")
    p_wm = _peak_point(xy, comps == "muscle", nbins=14, avoid=used, min_sep=sep)
    if p_wm: used.append(p_wm); _place_pill_near(ax, p_wm, x0, x1, y0, y1, 0.16, 0.16, "Subcortical white\nmatter (MBP/PLP1+)", C_PURP)

_plot_annotated_tissue(
    map_axes[5], "h",
    "Alzheimer's cortex (Visium): APP→TREM2",
    "GSE263034 GSM8184314 (nAD) | Sand: Grey matter, Lavender: White matter",
    STD / "GEO_GSE263034_GSM8184314_9fd63e74.h5ad",
    "APP", "TREM2", _comp_ad, _lm_ad, sb_um=1000.0, sb_lbl="1 mm",
    extra_genes=["SNAP25", "SLC17A7", "MBP", "PLP1", "C1QA", "AIF1"],
    pt_bg=6.5, pt_fg=10.0, q_a=0.75, q_b=0.0
)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"EDF_FIG3_MICROENV.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved EDF_FIG3_MICROENV.{{png,pdf}} -> {OUT}")
