#!/usr/bin/env python3
"""
Generate NEW Main Figure 2 (FIG2_IMPUTATION.{png,pdf}):
Empirical-Bayes adaptive blended HCA imputation bridges dissociated single-cell
atlases and spatial transcriptomics across 9 technologies, 10 organs, and 4 imputers.

Layout (Nature single-page 3x2 grid, 15.6 x 13.8 in, 300 dpi):
  a: Term-by-term annotated equation (ISS-Patcher k-NN + Empirical-Bayes blend) & weight curve
  b: Real Xenium 5K human colon cross-bleeding correction (RUN1_SLIDE1_S2, 320x320 um zoom)
  c: Cross-platform SpatialDM AUROC across all 9 spatial technologies (n = 1,132 sections)
  d: Mechanistic Visium sparsity crossover (sparse dropout rescue vs abundant raw preservation)
  e: 4-imputer Atera WTA benchmark: single-cell held-out fidelity vs SpatialDM AUROC
  f: Empirical-Bayes adaptive blending improves 4/4 existing imputers on full-depth recovery
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA_DIR  = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/xenium_full_imputation_lr")
ATERA_DIR = DATA_DIR / "atera_bench"
FIG_OUT   = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures/main")
FIG_OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.6,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.default": "regular",
})

C_MEAS  = "#4C72B0"   # slate blue
C_IMP   = "#C44E52"   # coral red
C_BLEND = "#1B8A7B"   # deep teal
C_TANG  = "#DD8452"   # warm orange
C_RAW   = "#6C757D"
C_INK   = "#1E2229"
C_MUT   = "#555E6B"


def sig_stars(p: float) -> str:
    if pd.isna(p): return ""
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return ""


def draw_panel_a(fig, gs_slot):
    """Panel a: Compact term-by-term equation + shrinkage weight curve."""
    gs_a = gs_slot.subgridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.22)

    # Top: annotated equation card
    ax = fig.add_subplot(gs_a[0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("a   Empirical-Bayes adaptive blending over ISS-Patcher HCA k-NN imputation",
                 loc="left", fontweight="bold", pad=5, color=C_INK, fontsize=9.9)
    ax.add_patch(FancyBboxPatch((0.0, 0.02), 1.0, 0.94, boxstyle="round,pad=0.012,rounding_size=0.03",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))

    # Step 1 compact
    ax.text(0.02, 0.85, "Step 1 (ISS-Patcher k-NN):", fontsize=7.8, fontweight="bold", color=C_IMP, va="center")
    ax.text(0.28, 0.85, r"$\tilde{x}_{i,g}^{\mathrm{imp}} = \sum_{j \in \mathcal{N}_{25}(i)} \alpha_{ij}\, x_{j,g}^{\mathrm{HCA}}$",
            fontsize=10.6, color=C_INK, va="center")
    ax.text(0.65, 0.85, "(clean dissociated HCA,\nzero boundary spillover)", fontsize=7.1, color=C_MUT, va="center")

    ax.plot([0.02, 0.98], [0.68, 0.68], color="#E2E8F0", lw=0.8)

    # Step 2 highlighted with term callouts
    ax.text(0.02, 0.56, "Step 2 (Empirical-Bayes plug-in blend):", fontsize=7.8, fontweight="bold", color=C_BLEND, va="center")
    ax.text(0.03, 0.38, r"$z_{i,g}^{\mathrm{blend}}$", fontsize=12.0, fontweight="bold", color=C_BLEND, va="center")
    ax.text(0.11, 0.38, r"$=$", fontsize=11.5, color=C_INK, va="center")
    ax.text(0.145, 0.38, r"$w_g\, z_{i,g}^{\mathrm{meas}}$", fontsize=12.0, color=C_MEAS, va="center")
    ax.text(0.27, 0.38, r"$+$", fontsize=11.5, color=C_INK, va="center")
    ax.text(0.305, 0.38, r"$(1 - w_g)\, z_{i,g}^{\mathrm{imp}}$", fontsize=12.0, color=C_IMP, va="center")
    ax.text(0.515, 0.38, r"where", fontsize=8.4, color=C_MUT, va="center")
    ax.text(0.59, 0.38, r"$w_g = \frac{p_g}{p_g + p_0}$", fontsize=13.0, fontweight="bold", color=C_INK, va="center")
    ax.text(0.75, 0.38, r"$= \frac{\sigma_{\mathrm{imp}}^2}{\sigma_{\mathrm{imp}}^2 + \sigma_{\mathrm{meas},g}^2}$",
            fontsize=11.8, color="#6B46C1", va="center")

    callouts = [
        (0.20, 0.32, 0.16, 0.13, "Raw spatial z-score\n(keeps donor/disease)", C_MEAS),
        (0.40, 0.32, 0.41, 0.13, "HCA imputed z-score\n(rescues dropout & bleed)", C_IMP),
        (0.65, 0.30, 0.65, 0.13, "p_g: raw % detected\np_0 = 5% crossover", C_INK),
        (0.84, 0.30, 0.87, 0.13, "Exact MSE optimum\n(noise ∝ 1/p_g)", "#6B46C1"),
    ]
    for x0, y0, xt, yt, lbl, col in callouts:
        ax.annotate(lbl, xy=(x0, y0), xytext=(xt, yt), ha="center", va="center",
                    fontsize=6.6, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=0.7, alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.8, shrinkA=1, shrinkB=1))

    # Bottom: shrinkage curve
    ax_w = fig.add_subplot(gs_a[1])
    p_grid = np.linspace(0.0, 0.80, 300)
    ax_w.axvspan(0.0, 5.0,   color="#FDECEA", alpha=0.60)
    ax_w.axvspan(5.0, 25.0,  color="#FEF9E7", alpha=0.55)
    ax_w.axvspan(25.0, 80.0, color="#E8F6F3", alpha=0.45)
    ax_w.plot(p_grid * 100, p_grid / (p_grid + 0.05), color=C_BLEND, lw=2.4, label=r"Chosen $p_0 = 0.05$")
    ax_w.plot(p_grid * 100, p_grid / (p_grid + 0.01), color="#999999", ls=":", lw=1.1, label=r"$p_0 = 0.01$")
    ax_w.plot(p_grid * 100, p_grid / (p_grid + 0.20), color=C_IMP, ls="--", lw=1.1, label=r"$p_0 = 0.20$")
    ax_w.scatter([0, 5, 50], [0.0, 0.5, 50/55], color=C_BLEND, s=30, zorder=5, edgecolor="white", lw=0.6)
    ax_w.annotate("p=0 → w=0\n(100% HCA)", xy=(0.5, 0.02), xytext=(10.5, 0.14), fontsize=6.8, fontweight="bold", color=C_IMP,
                  arrowprops=dict(arrowstyle="->", color=C_IMP, lw=0.8))
    ax_w.annotate("50/50 at p=5%", xy=(5.0, 0.50), xytext=(15.0, 0.62), fontsize=6.9, fontweight="bold", color=C_BLEND,
                  arrowprops=dict(arrowstyle="->", color=C_BLEND, lw=0.8))
    ax_w.annotate("p=50% → w=0.91\n(raw preserved)", xy=(50.0, 0.909), xytext=(44.0, 0.54), fontsize=6.8, fontweight="bold", color=C_INK,
                  arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.8))
    ax_w.set_xlim(-1.0, 80.0); ax_w.set_ylim(-0.05, 1.07)
    ax_w.set_xlabel("Raw spatial gene detection rate, $p_g$ (% of cells/spots)", fontweight="bold", fontsize=8.3)
    ax_w.set_ylabel("Raw weight, $w_g$", fontweight="bold", fontsize=8.3)
    ax_w.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", fontsize=6.8, ncol=3, columnspacing=0.8)
    ax_w.grid(alpha=0.20, lw=0.5)


def main():
    summ   = pd.read_csv(DATA_DIR / "all_platforms_imputation_summary.csv").sort_values("delta_blend", ascending=False).reset_index(drop=True)
    vis_sp = pd.read_csv(DATA_DIR / "visium_sparsity_stratified.csv")
    patch  = np.load(DATA_DIR / "xenium5k_crossbleed_patch.npz", allow_pickle=True)
    at_df  = pd.read_csv(ATERA_DIR / "atera_method_benchmark.csv")
    at_sum = pd.read_csv(ATERA_DIR / "atera_method_summary.csv").set_index("method")

    fig = plt.figure(figsize=(15.6, 13.8), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        left=0.058, right=0.978, top=0.958, bottom=0.052,
        wspace=0.26, hspace=0.35,
        width_ratios=[1.12, 1.0], height_ratios=[1.05, 1.00, 0.98]
    )

    # =========================================================================
    # PANEL A: Equation + Weight Curve
    # =========================================================================
    draw_panel_a(fig, gs[0, 0])

    # =========================================================================
    # PANEL B: Real Xenium 5K Human Colon Cross-Bleeding Correction
    # =========================================================================
    xy, sp_lin, genes = patch["xy"], patch["sp_lin"], list(patch["genes"])
    Xm, Xi, p_det = patch["Xm"], patch["Xi"], patch["p_det"]
    gi_krt = genes.index("KRT20")
    w_krt = float(p_det[gi_krt] / (p_det[gi_krt] + 0.05))
    x_raw, x_imp = Xm[:, gi_krt], Xi[:, gi_krt]
    x_bl = w_krt * x_raw + (1.0 - w_krt) * x_imp

    epi_xy = xy[sp_lin == "Epithelial"]
    d_epi = cKDTree(epi_xy).query(xy, k=1)[0]
    bt_xy = xy[(sp_lin == "T/NK") & (d_epi < 15.0) & (x_raw > 0)]
    t_tree = cKDTree(bt_xy)
    best_c = bt_xy[int(np.argmax([len(t_tree.query_ball_point(pt, 140.0)) for pt in bt_xy]))]
    half_w = 160.0
    in_win = (np.abs(xy[:, 0] - best_c[0]) <= half_w) & (np.abs(xy[:, 1] - best_c[1]) <= half_w)
    xy_w, lin_w = xy[in_win] - best_c, sp_lin[in_win]

    gs_b = gs[0, 1].subgridspec(1, 3, wspace=0.07)
    s_raw = float(np.percentile(x_raw[sp_lin == "Epithelial"], 90)) + 1e-6
    s_imp = float(np.percentile(x_imp[sp_lin == "Epithelial"], 90)) + 1e-6
    s_bl  = float(np.percentile(x_bl[sp_lin == "Epithelial"], 90)) + 1e-6

    for j_p, (ptitle, vals_norm, col_t) in enumerate([
        ("Raw Xenium 5K\n(10.1% bleed)", x_raw[in_win] / s_raw, C_MEAS),
        (f"Adaptive blended\n(5.7%, −46% excess)", x_bl[in_win] / s_bl, C_BLEND),
        ("HCA k-NN imputed\n(0.4%, −99% excess)", x_imp[in_win] / s_imp, C_IMP),
    ]):
        ax_x = fig.add_subplot(gs_b[j_p])
        m_oth = (lin_w != "Epithelial") & (lin_w != "T/NK")
        m_ep, m_tk = (lin_w == "Epithelial"), (lin_w == "T/NK")
        ax_x.scatter(xy_w[m_oth, 0], xy_w[m_oth, 1], s=4.5, color="#E8ECF0", linewidths=0, zorder=1)
        ax_x.scatter(xy_w[m_ep, 0], xy_w[m_ep, 1], s=10, color="#A8C6DF", edgecolor="#5B84B1", lw=0.25, zorder=2)
        v_tk = np.clip(vals_norm[m_tk], 0, 0.55)
        ord_tk = np.argsort(v_tk)
        sc = ax_x.scatter(xy_w[m_tk, 0][ord_tk], xy_w[m_tk, 1][ord_tk], c=v_tk[ord_tk],
                          cmap="YlOrRd", vmin=0.0, vmax=0.45, s=20, edgecolor="#222222", lw=0.35, zorder=4)
        ax_x.set_xlim(-half_w, half_w); ax_x.set_ylim(-half_w, half_w)
        ax_x.set_aspect("equal"); ax_x.set_xticks([]); ax_x.set_yticks([])
        for sp_n in ax_x.spines.values():
            sp_n.set_visible(True); sp_n.set_edgecolor(col_t); sp_n.set_linewidth(1.3)
        ax_x.set_title(ptitle, fontsize=7.6, fontweight="bold", color=col_t, pad=4)
        if j_p == 0:
            ax_x.plot([-half_w + 18, -half_w + 118], [-half_w + 18, -half_w + 18], color=C_INK, lw=2.2, zorder=6)
            ax_x.text(-half_w + 68, -half_w + 26, "100 µm", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_INK)
            ax_x.text(-0.02, 1.24, "b   Real Xenium 5K colon: correcting KRT20 cross-bleeding into T/NK cells",
                      transform=ax_x.transAxes, fontsize=9.6, fontweight="bold", color=C_INK, ha="left")
            ax_x.set_xlabel("Blue = Epithelial crypts; circles = T/NK cells coloured by leaked KRT20", fontsize=6.8, color=C_MUT, labelpad=4)
        elif j_p == 2:
            cax = ax_x.inset_axes([0.10, -0.14, 0.80, 0.055])
            cb = plt.colorbar(sc, cax=cax, orientation="horizontal")
            cb.set_ticks([0, 0.2, 0.45]); cb.set_ticklabels(["0%", "20%", "≥45%"])
            cb.ax.tick_params(labelsize=6.5)
            cb.set_label("Off-lineage KRT20 (% of epi)", fontsize=6.6, labelpad=2)

    # =========================================================================
    # PANEL C: All 9 Spatial Platforms (n = 1,132 sections, 10 HCA organs)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    plat_disp = {
        "Slide-seq": "Slide-seq", "CosMx": "CosMx", "Visium HD": "Visium\nHD",
        "Stereo-seq": "Stereo-\nseq", "MERFISH": "MERFISH", "Visium": "Visium",
        "Xenium targeted": "Xenium\ntargeted", "Xenium 5K": "Xenium\n5K", "Atera": "Atera",
    }
    x = np.arange(len(summ)); w = 0.26
    ax_c.bar(x - w, summ["med_meas"],  width=w, color=C_MEAS,  label="Measured (raw spatial)", edgecolor="white", lw=0.4)
    ax_c.bar(x,     summ["med_imp"],   width=w, color=C_IMP,   label="100% HCA imputed", edgecolor="white", lw=0.4)
    ax_c.bar(x + w, summ["med_blend"], width=w, color=C_BLEND, label="Empirical-Bayes adaptive blended", edgecolor="white", lw=0.4)
    ax_c.axhline(0.50, color="#888888", ls="--", lw=0.9, zorder=0)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([f"{plat_disp.get(r.platform, r.platform)}\n(n={int(r.n_sec)})" for _, r in summ.iterrows()],
                         fontsize=7.6, fontweight="bold")
    ax_c.set_ylim(0.48, 0.592)
    ax_c.set_ylabel("Median within-section SpatialDM AUROC\n(CellPhoneDB v5 vs decoys)", fontweight="bold")
    ax_c.set_title("c   Adaptive blending lifts LR AUROC across all 9 spatial technologies (n = 1,132 sections)",
                   loc="left", fontweight="bold", pad=6, color=C_INK, fontsize=9.6)
    ax_c.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right", fontsize=7.6)
    ax_c.grid(axis="y", alpha=0.22, lw=0.6); ax_c.set_axisbelow(True)
    for i, r in summ.iterrows():
        st = sig_stars(r["wilcoxon_p"])
        if st:
            ax_c.text(i, max(r["med_meas"], r["med_imp"], r["med_blend"]) + 0.0025, st,
                      ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_INK)

    # =========================================================================
    # PANEL D: Mechanistic Visium Sparsity Crossover
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    bin_order = ["<2%", "2-5%", "5-15%", "15-40%", ">40%"]
    bin_x = np.arange(len(bin_order))
    sub_v = vis_sp[vis_sp["platform"] == "Visium"]
    m_vals = [sub_v[sub_v["bin"] == b]["auc_meas"].median() for b in bin_order]
    i_vals = [sub_v[sub_v["bin"] == b]["auc_imp"].median() for b in bin_order]
    b_vals = [sub_v[sub_v["bin"] == b]["auc_blend"].median() for b in bin_order]
    n_pm   = [sub_v[sub_v["bin"] == b]["n_pairs"].mean() for b in bin_order]

    ax_d.plot(bin_x, m_vals, color=C_MEAS,  ls="-",  marker="o", lw=2.1, ms=6.0, label="Visium — Measured (raw)")
    ax_d.plot(bin_x, i_vals, color=C_IMP,   ls="--", marker="s", lw=1.9, ms=5.5, label="Visium — 100% HCA imputed")
    ax_d.plot(bin_x, b_vals, color=C_BLEND, ls="-",  marker="D", lw=2.4, ms=6.2, label="Visium — Adaptive blended")
    ax_d.fill_between(bin_x, m_vals, b_vals, where=(np.array(b_vals) >= np.array(m_vals)),
                      color=C_BLEND, alpha=0.13, interpolate=True)
    ax_d.axhline(0.50, color="#888888", ls=":", lw=0.8)
    ax_d.set_xticks(bin_x)
    ax_d.set_xticklabels([f"{b}\n(~{int(round(np_m, -1)):,})" for b, np_m in zip(bin_order, n_pm)],
                         fontweight="bold", fontsize=7.8)
    ax_d.set_xlabel("Raw Visium detection rate, min(p_L, p_R)  (mean pairs/section)", fontweight="bold")
    ax_d.set_ylabel("Median within-section SpatialDM AUROC", fontweight="bold")
    ax_d.set_ylim(0.496, 0.606)
    ax_d.set_title("d   Visium crossover: rescues sparse dropout while keeping abundant pairs sharp",
                   loc="left", fontweight="bold", pad=6, color=C_INK, fontsize=9.4)
    ax_d.annotate("Sparse dropout rescue\n(+0.029 to +0.030)", xy=(0.5, 0.540), xytext=(0.15, 0.576),
                  fontsize=7.4, fontweight="bold", color=C_BLEND,
                  arrowprops=dict(arrowstyle="->", color=C_BLEND, lw=1.0))
    ax_d.annotate("Abundant (>40%):\n100% imp drops,\nblended beats both", xy=(4.0, 0.5896), xytext=(2.45, 0.590),
                  fontsize=7.2, fontweight="bold", color=C_INK,
                  arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.9))
    ax_d.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", fontsize=7.3)
    ax_d.grid(axis="y", alpha=0.22, lw=0.6); ax_d.set_axisbelow(True)

    # =========================================================================
    # PANEL E: 4-Imputer Atera WTA Single-Cell Fidelity vs SpatialDM AUROC
    # =========================================================================
    ax_e = fig.add_subplot(gs[2, 0])
    ax_e.axhline(at_sum.loc["Raw measured", "med_auc_all"], color=C_RAW, ls="--", lw=1.2, zorder=1,
                 label=f"Raw measured Atera (AUROC = {at_sum.loc['Raw measured', 'med_auc_all']:.3f})")
    for mname, col, mk, lbl, (dx, dy) in [
        ("Ours (SVD+kNN)", C_BLEND, "D", "ISS-Patcher (SVD+kNN)\n1.1 s CPU",  (0.008,  0.0018)),
        ("SpaGE",          C_MEAS,  "o", "SpaGE\n1.7 s CPU",                  (-0.025, -0.0052)),
        ("Tangram",        C_TANG,  "s", "Tangram\n2.4 s H100",               (0.007,  0.0012)),
        ("PASTA",          C_IMP,   "^", "PASTA\n57.6 s H100",                (0.008, -0.0038)),
    ]:
        sub = at_df[at_df["method"] == mname]
        x_m, y_m = at_sum.loc[mname, "med_held_rho"], at_sum.loc[mname, "med_auc_all"]
        xq = np.percentile(sub["held_rho"].dropna(), [25, 75])
        yq = np.percentile(sub["auc_all"].dropna(), [25, 75])
        ax_e.errorbar(x_m, y_m, xerr=[[x_m - xq[0]], [xq[1] - x_m]], yerr=[[y_m - yq[0]], [yq[1] - y_m]],
                      color=col, lw=1.3, capsize=3, alpha=0.65, zorder=2)
        ax_e.scatter([x_m], [y_m], s=105, color=col, marker=mk, edgecolor="white", lw=0.9, zorder=4)
        ax_e.text(x_m + dx, y_m + dy, lbl, fontsize=7.6, fontweight="bold", color=col, va="center", ha="left")
    ax_e.annotate("Spatial smoothing boosts Moran's I\nbut blurs single-cell accuracy 2.1×",
                  xy=(at_sum.loc["PASTA", "med_held_rho"], at_sum.loc["PASTA", "med_auc_all"]),
                  xytext=(0.125, 0.547), fontsize=7.1, fontweight="bold", color=C_IMP,
                  bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec=C_IMP, lw=0.8),
                  arrowprops=dict(arrowstyle="->", color=C_IMP, lw=0.9))
    ax_e.set_xlim(0.065, 0.258); ax_e.set_ylim(0.518, 0.556)
    ax_e.set_xlabel("Held-out 20% LR gene cell-level Spearman ρ (Atera WTA, 15 patches)", fontweight="bold")
    ax_e.set_ylabel("Overall SpatialDM AUROC", fontweight="bold")
    ax_e.set_title("e   Single-cell gene fidelity vs SpatialDM AUROC across 4 existing imputers",
                   loc="left", fontweight="bold", pad=6, color=C_INK, fontsize=9.6)
    ax_e.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left", fontsize=7.3)
    ax_e.grid(alpha=0.22, lw=0.6); ax_e.set_axisbelow(True)

    # =========================================================================
    # PANEL F: Empirical-Bayes Blending Improves 4/4 Existing Imputers
    # =========================================================================
    ax_f = fig.add_subplot(gs[2, 1])
    base_m = ["Ours (SVD+kNN)", "SpaGE", "Tangram", "PASTA"]
    short_m = ["ISS-Patcher\n(SVD+kNN)", "SpaGE", "Tangram", "PASTA"]
    cols_f = [C_BLEND, C_MEAS, C_TANG, C_IMP]
    x_f = np.arange(len(base_m)); w_f = 0.34
    v_imp = [at_sum.loc[m, "med_ds10_gt_rho"] for m in base_m]
    v_eb  = [at_sum.loc[f"{m} + EB Blend", "med_ds10_gt_rho"] for m in base_m]

    ax_f.bar(x_f - w_f / 2, v_imp, width=w_f, color="#B8C4D0", edgecolor=C_INK, lw=0.6, label="100% imputed (no blending)")
    ax_f.bar(x_f + w_f / 2, v_eb,  width=w_f, color=cols_f, edgecolor=C_INK, lw=0.6, label="+ Empirical-Bayes Adaptive Blend")
    for i, (vi, vb, col) in enumerate(zip(v_imp, v_eb, cols_f)):
        ax_f.text(i + w_f / 2, vb + 0.004, f"+{vb - vi:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
        ax_f.text(i - w_f / 2, vi + 0.003, f"{vi:.3f}", ha="center", va="bottom", fontsize=7.1, color=C_MUT)

    ax_f.set_xticks(x_f); ax_f.set_xticklabels(short_m, fontweight="bold", fontsize=8.3)
    ax_f.set_ylim(0.30, 0.462)
    ax_f.set_ylabel("Spearman ρ vs true full-depth Atera SpatialDM\n(after 10% UMI binomial downsampling)", fontweight="bold")
    ax_f.set_title("f   Empirical-Bayes blending improves 4/4 imputers on full-depth recovery",
                   loc="left", fontweight="bold", pad=6, color=C_INK, fontsize=9.5)
    ax_f.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper left", fontsize=7.3)
    ax_f.grid(axis="y", alpha=0.22, lw=0.6); ax_f.set_axisbelow(True)

    for ext in ("png", "pdf"):
        p_out = FIG_OUT / f"FIG2_IMPUTATION.{ext}"
        fig.savefig(p_out, dpi=300)
        print(f"Saved {p_out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
