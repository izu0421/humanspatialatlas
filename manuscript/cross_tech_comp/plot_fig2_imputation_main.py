#!/usr/bin/env python3
"""
Generate REWORKED Main Figure 2 (FIG2_IMPUTATION.{png,pdf}) — 100% self-contained
transcriptomic figure (ZERO SpatialDM, which is introduced in Figure 3!):

  a: Step 1 (The Unmet Need: why raw spatial & 100% scRNA replacement both fail) ->
     Step 2 (Empirical-Bayes Adaptive Blending equation + 3-regime shrinkage curve)
  b: Unmistakable 2-row visual illustration showing why Adaptive Blending beats BOTH
     raw measured (sparse dropout rescue) and 100% HCA imputed (abundant focus preservation)
  c: Visual schematic of the leak-free Atera WTA benchmarking pipeline
     (10% UMI binomial downsampling -> 4 imputers on disjoint genes -> true full-depth Spearman rho)
  d: Pure transcriptomic Atera WTA benchmark results:
     (left)  4-imputer upgrade from Empirical-Bayes blending (ISS-Patcher, SpaGE, Tangram, PASTA)
     (right) Sparsity-stratified real Atera recovery (<2% to >40%) showing 100% imp crash at >40%
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ATERA_DIR = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/xenium_full_imputation_lr/atera_bench")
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


def zscore_1d(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return ((x - x.mean()) / sd).astype(np.float32) if sd > 1e-7 else np.zeros_like(x, dtype=np.float32)


def make_2row_illustration(seed: int = 42):
    """Create crisp 40x40 2D tissue showing sparse dropout rescue (row 1) + abundant focus preservation (row 2)."""
    rng = np.random.default_rng(seed)
    side = 40
    fields = np.stack([gaussian_filter(rng.standard_normal((side, side)), sigma=5.5) for _ in range(4)], axis=0)
    cell_type = np.argmax(fields, axis=0)
    xx, yy = np.meshgrid(np.arange(side), np.arange(side))
    hs_sp = np.exp(-((xx - 12) ** 2 + (yy - 13) ** 2) / (2.0 * 4.5 ** 2))
    hs_ab = np.exp(-((xx - 27) ** 2 + (yy - 26) ** 2) / (2.0 * 4.5 ** 2))

    # Row 1: Sparse gene (p ~ 2.5%) -> raw loses spatial pattern, 100% imp & EB rescue it!
    ct_sp = (cell_type == 0).astype(np.float32) * 1.1 + 0.15
    true_sp = ct_sp + 0.9 * hs_sp
    lam_sp = true_sp / true_sp.mean() * 0.025 + 0.008
    raw_sp = np.log1p(rng.poisson(lam_sp).astype(np.float32))
    p_sp = float((raw_sp > 0).mean())
    w_sp = p_sp / (p_sp + 0.05)
    imp_sp = ct_sp + rng.normal(0, 0.25, size=(side, side)).astype(np.float32)
    bl_sp = (w_sp * zscore_1d(raw_sp.ravel()) + (1.0 - w_sp) * zscore_1d(imp_sp.ravel())).reshape(side, side)

    # Row 2: Abundant focal gene (p ~ 52%) -> raw preserves sharp hotspot, 100% imp ERASES hotspot, EB preserves it!
    ct_ab = (cell_type == 2).astype(np.float32) * 0.9 + 0.25
    true_ab = ct_ab + 1.85 * hs_ab
    lam_ab = true_ab / true_ab.mean() * 0.85
    raw_ab = np.log1p(rng.poisson(lam_ab).astype(np.float32))
    p_ab = float((raw_ab > 0).mean())
    w_ab = p_ab / (p_ab + 0.05)
    imp_ab = ct_ab + rng.normal(0, 0.25, size=(side, side)).astype(np.float32)
    bl_ab = (w_ab * zscore_1d(raw_ab.ravel()) + (1.0 - w_ab) * zscore_1d(imp_ab.ravel())).reshape(side, side)

    return (true_sp, raw_sp, imp_sp, bl_sp, p_sp, w_sp), (true_ab, raw_ab, imp_ab, bl_ab, p_ab, w_ab)


def draw_panel_a(fig, gs_slot):
    """Panel a: Step 1 (Unmet Need / Problem) -> Step 2 (Empirical-Bayes Adaptive Blending + weight curve)."""
    gs_a = gs_slot.subgridspec(2, 1, height_ratios=[1.22, 1.0], hspace=0.20)

    # Top: Step 1 (Unmet Need) + Step 2 (Adaptive Blending Equation)
    ax = fig.add_subplot(gs_a[0])
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.axis("off")
    ax.set_title("a   Step 1: The unmet need  →  Step 2: Empirical-Bayes adaptive blending",
                 loc="left", fontweight="bold", pad=6, color=C_INK, fontsize=10.0)

    # Step 1 — TWO problem cards side by side
    ax.add_patch(FancyBboxPatch((0.0, 0.56), 0.485, 0.41, boxstyle="round,pad=0.012,rounding_size=0.025",
                                facecolor="#FFF5F5", edgecolor="#E5A3A5", lw=1.0))
    ax.text(0.02, 0.90, "Problem 1: Raw spatial fails on sparse genes", fontsize=7.2, fontweight="bold", color=C_IMP, va="center")
    ax.text(0.02, 0.72, "• Severe capture dropout (~1–10% mRNA on WTA)\n• Missing genes on targeted ISH panels\n• Segmentation cross-bleeding at cell borders",
            fontsize=6.9, color=C_INK, va="center", linespacing=1.35)

    ax.add_patch(FancyBboxPatch((0.515, 0.56), 0.485, 0.41, boxstyle="round,pad=0.012,rounding_size=0.025",
                                facecolor="#FFF8EE", edgecolor="#E6BE8A", lw=1.0))
    ax.text(0.535, 0.90, "Problem 2: 100% replacement fails on real tissue", fontsize=7.2, fontweight="bold", color="#A85A14", va="center")
    ax.text(0.535, 0.72, "• Not the same physical cells (donor / disease mismatch)\n• Dissociation biases & missing fragile states (Fig. 1e–f)\n• Erases high-SNR local spatial gradients on abundant genes",
            fontsize=6.9, color=C_INK, va="center", linespacing=1.35)

    # Down arrow from Step 1 to Step 2
    ax.annotate("", xy=(0.50, 0.46), xytext=(0.50, 0.555),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color=C_BLEND, lw=1.6))

    # Step 2 — Empirical-Bayes Adaptive Blending box
    ax.add_patch(FancyBboxPatch((0.0, 0.01), 1.0, 0.45, boxstyle="round,pad=0.012,rounding_size=0.025",
                                facecolor="#F0FAF8", edgecolor=C_BLEND, lw=1.2))
    ax.text(0.02, 0.39, "Step 2 — Empirical-Bayes adaptive blending (plug-in layer over any scRNA→spatial imputer):",
            fontsize=7.8, fontweight="bold", color=C_BLEND, va="center")
    ax.text(0.03, 0.24, r"$z_{i,g}^{\mathrm{blend}}$", fontsize=11.8, fontweight="bold", color=C_BLEND, va="center")
    ax.text(0.11, 0.24, r"$=$", fontsize=11.2, color=C_INK, va="center")
    ax.text(0.145, 0.24, r"$w_g\, z_{i,g}^{\mathrm{meas}}$", fontsize=11.6, color=C_MEAS, va="center")
    ax.text(0.268, 0.24, r"$+$", fontsize=11.2, color=C_INK, va="center")
    ax.text(0.30, 0.24, r"$(1 - w_g)\, z_{i,g}^{\mathrm{imp}}$", fontsize=11.6, color=C_IMP, va="center")
    ax.text(0.505, 0.24, r"with", fontsize=8.3, color=C_MUT, va="center")
    ax.text(0.565, 0.24, r"$w_g = \frac{p_g}{p_g + p_0}$", fontsize=12.6, fontweight="bold", color=C_INK, va="center")
    ax.text(0.73, 0.24, r"$(p_0 = 0.05)$", fontsize=9.2, fontweight="bold", color=C_BLEND, va="center")

    ax.text(0.03, 0.08,
            r"$p_g$: raw % cells detecting gene $g$   |   $p_g=0 \Rightarrow w_g=0$ (100% imputed)   |   $p_g \gg p_0 \Rightarrow w_g \to 1$ (raw preserved)",
            fontsize=7.1, color=C_INK, va="center")

    # Bottom: shrinkage curve
    ax_w = fig.add_subplot(gs_a[1])
    p_grid = np.linspace(0.0, 0.80, 300)
    ax_w.axvspan(0.0, 5.0,   color="#FDECEA", alpha=0.60)
    ax_w.axvspan(5.0, 25.0,  color="#FEF9E7", alpha=0.55)
    ax_w.axvspan(25.0, 80.0, color="#E8F6F3", alpha=0.45)
    ax_w.plot(p_grid * 100, p_grid / (p_grid + 0.05), color=C_BLEND, lw=2.4, label=r"Chosen $p_0 = 0.05$ (inverse-variance MSE optimum)")
    ax_w.plot(p_grid * 100, p_grid / (p_grid + 0.01), color="#999999", ls=":", lw=1.1, label=r"$p_0 = 0.01$")
    ax_w.plot(p_grid * 100, p_grid / (p_grid + 0.20), color=C_IMP, ls="--", lw=1.1, label=r"$p_0 = 0.20$")
    ax_w.scatter([0, 5, 50], [0.0, 0.5, 50/55], color=C_BLEND, s=30, zorder=5, edgecolor="white", lw=0.6)
    ax_w.annotate("Unmeasured / sparse\n(w → 0, trusts HCA)", xy=(0.6, 0.03), xytext=(11.0, 0.14),
                  fontsize=6.9, fontweight="bold", color=C_IMP, arrowprops=dict(arrowstyle="->", color=C_IMP, lw=0.8))
    ax_w.annotate("50/50 at p = 5%", xy=(5.0, 0.50), xytext=(15.5, 0.62),
                  fontsize=7.0, fontweight="bold", color=C_BLEND, arrowprops=dict(arrowstyle="->", color=C_BLEND, lw=0.8))
    ax_w.annotate("Abundant (p = 50%)\nw = 0.91 (keeps raw)", xy=(50.0, 0.909), xytext=(46.0, 0.54),
                  fontsize=6.9, fontweight="bold", color=C_INK, arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.8))
    ax_w.set_xlim(-1.0, 80.0); ax_w.set_ylim(-0.05, 1.07)
    ax_w.set_xlabel("Raw spatial gene detection rate, $p_g$ (% of cells/spots)", fontweight="bold", fontsize=8.4)
    ax_w.set_ylabel("Raw measured weight, $w_g$", fontweight="bold", fontsize=8.4)
    ax_w.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", fontsize=6.9)
    ax_w.grid(alpha=0.20, lw=0.5)


def draw_panel_c_schematic(ax):
    """Panel c: Clean schematic of our leak-free Atera WTA benchmarking pipeline."""
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.axis("off")
    ax.set_title("c   Leak-free transcriptomic benchmarking pipeline on full-depth human Atera WTA",
                 loc="left", fontweight="bold", pad=6, color=C_INK, fontsize=10.0)

    def box(x, y, w, h, title, body, fc, ec, tc=C_INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                                    facecolor=fc, edgecolor=ec, lw=1.15))
        ax.text(x + w / 2, y + h - 0.055, title, ha="center", va="top", fontsize=7.9, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.40, body, ha="center", va="center", fontsize=7.0, color=C_INK, linespacing=1.32)

    def arr(x1, y1, x2, y2, col=C_INK):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.40", color=col, lw=1.4))

    # Row 1: Inputs (Full-depth Atera + Matched HCA reference)
    box(0.01, 0.66, 0.27, 0.28, "1. Real Full-Depth Atera WTA",
        "5 human sections (4 organs)\nColon, Breast (FF/FFPE),\nKidney, Brain • 18,049 genes\n= Known Ground Truth",
        "#EEF4FB", C_MEAS, C_MEAS)

    box(0.01, 0.14, 0.27, 0.28, "Matched HCA scRNA-seq",
        "Uncapped organ atlases\n(3,500 donor-stratified cells)\nStrictly disjoint 1,000\ntraining vs 600 target genes",
        "#FFF5F5", C_IMP, C_IMP)

    # Middle-top: 10% Binomial Downsampling
    box(0.35, 0.66, 0.27, 0.28, "2. 10% UMI Downsampling",
        "Binomial(count, p = 0.10)\nSimulates real capture dropout\nacross all expression tiers\n(<2% sparse to >40% abundant)",
        "#FEF9E7", "#B7791F", "#975A16")
    arr(0.285, 0.80, 0.345, 0.80, C_MEAS)

    # Middle-bottom: 4 Existing Imputers
    box(0.35, 0.14, 0.27, 0.32, "3. Four Existing Imputers",
        "• ISS-Patcher (SVD+kNN, CPU)\n• SpaGE (PRECISE+kNN, CPU)\n• Tangram (OT map, H100)\n• PASTA (Pathway+smooth, H100)",
        "#F8FAFC", "#64748B", C_INK)
    arr(0.285, 0.28, 0.345, 0.28, C_IMP)
    arr(0.485, 0.655, 0.485, 0.47, "#64748B")

    # Right-top: Empirical-Bayes Blending Layer
    box(0.69, 0.54, 0.30, 0.40, "4. Compare 3 Outputs",
        "① Raw 10%-downsampled\n② 100% imputed (4 engines)\n③ + Empirical-Bayes Blend\n    w_g = p_g / (p_g + 0.05)\n    applied to all 4 engines",
        "#EBF8F5", C_BLEND, C_BLEND)
    arr(0.625, 0.78, 0.685, 0.78, "#B7791F")
    arr(0.625, 0.30, 0.685, 0.62, C_BLEND)

    # Right-bottom: Ground-Truth Evaluation
    box(0.69, 0.10, 0.30, 0.34, "5. Ground-Truth Scoring",
        "Gene-by-gene spatial Spearman ρ\nacross 3,000 single cells vs\nTRUE full-depth Atera counts\n(overall + stratified by p_g)",
        "#F3EEFA", "#6B46C1", "#6B46C1")
    arr(0.84, 0.535, 0.84, 0.445, "#6B46C1")

    # Dashed ground-truth arrow from Box 1 directly to Box 5
    ax.annotate("True full-depth reference", xy=(0.685, 0.16), xytext=(0.30, 0.035),
                fontsize=7.0, fontweight="bold", color="#6B46C1", va="center",
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.38", color="#6B46C1",
                                ls="--", lw=1.2, connectionstyle="arc3,rad=0.06"))


def main():
    df_m = pd.read_csv(ATERA_DIR / "atera_pure_tx_methods.csv")
    df_s = pd.read_csv(ATERA_DIR / "atera_pure_tx_sparsity.csv")
    ex_sparse, ex_abund = make_2row_illustration(seed=42)

    fig = plt.figure(figsize=(15.6, 11.4), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.052, right=0.978, top=0.950, bottom=0.065,
        wspace=0.22, hspace=0.32,
        width_ratios=[1.05, 1.15], height_ratios=[1.06, 1.00]
    )

    # =========================================================================
    # PANEL A: Step 1 (Unmet Need) -> Step 2 (Empirical-Bayes Adaptive Blending)
    # =========================================================================
    draw_panel_a(fig, gs[0, 0])

    # =========================================================================
    # PANEL B: Clear 2-Row Illustration — Why Adaptive Blending Beats BOTH!
    # =========================================================================
    gs_b = gs[0, 1].subgridspec(2, 4, wspace=0.08, hspace=0.34)
    col_titles = ["Ground truth\n(true tissue)", "Measured raw\n(capture dropout)",
                  "100% HCA imputed\n(scRNA replacement)", "Adaptive blended\n(w_g = p_g/(p_g+0.05))"]

    for row_i, (ex_data, row_lbl, cmap_n, notes, verdicts) in enumerate([
        (ex_sparse, f"Sparse gene\n(p={ex_sparse[4]*100:.1f}%, w={ex_sparse[5]:.2f})", "magma",
         ["True niche", "✗ 97% zeros (lost)", "✓ Niche rescued", "✓ Rescued (HCA)"],
         [C_MUT, C_IMP, C_BLEND, C_BLEND]),
        (ex_abund,  f"Abundant gene\n(p={ex_abund[4]*100:.1f}%, w={ex_abund[5]:.2f})", "viridis",
         ["True local focus", "✓ Focus sharp", "✗ Focus ERASED!", "✓ Focus kept (raw)"],
         [C_MUT, C_BLEND, C_IMP, C_BLEND]),
    ]):
        for col_i, mat in enumerate(ex_data[:4]):
            ax_im = fig.add_subplot(gs_b[row_i, col_i])
            vmin, vmax = np.percentile(mat, [2, 98])
            if vmax <= vmin: vmax = vmin + 1.0
            ax_im.imshow(mat, cmap=cmap_n, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax_im.set_xticks([]); ax_im.set_yticks([])
            for sp_n in ax_im.spines.values():
                sp_n.set_visible(True)
                if col_i == 3:
                    sp_n.set_edgecolor(C_BLEND); sp_n.set_linewidth(2.0)
                elif (row_i == 0 and col_i == 1) or (row_i == 1 and col_i == 2):
                    sp_n.set_edgecolor(C_IMP); sp_n.set_linewidth(1.8)
                else:
                    sp_n.set_edgecolor("#CCCCCC"); sp_n.set_linewidth(0.7)
            if row_i == 0:
                ax_im.set_title(col_titles[col_i], fontsize=7.6, fontweight="bold",
                                color=C_BLEND if col_i == 3 else C_INK, pad=5)
            if col_i == 0:
                ax_im.set_ylabel(row_lbl, fontsize=7.6, fontweight="bold", color=C_INK, labelpad=4)
            ax_im.set_xlabel(notes[col_i], fontsize=7.0, fontweight="bold", color=verdicts[col_i], labelpad=3)
            if row_i == 0 and col_i == 0:
                ax_im.text(-0.24, 1.30, "b   Why adaptive blending beats BOTH raw measured and 100% imputed",
                           transform=ax_im.transAxes, fontsize=9.9, fontweight="bold", color=C_INK, ha="left")

    # =========================================================================
    # PANEL C: Benchmarking Workflow Schematic
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    draw_panel_c_schematic(ax_c)

    # =========================================================================
    # PANEL D: Pure Transcriptomic Atera Benchmark (4 Imputers + Sparsity Curve)
    # =========================================================================
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.28)

    # d-left: 4 existing imputers (100% imputed vs + Empirical-Bayes Adaptive Blend)
    ax_d1 = fig.add_subplot(gs_d[0])
    m_order = ["ISS-Patcher (SVD+kNN)", "SpaGE", "Tangram", "PASTA"]
    m_short = ["ISS-Patcher\n(0.9 s CPU)", "SpaGE\n(1.3 s CPU)", "Tangram\n(1.9 s H100)", "PASTA\n(74 s H100)"]
    m_cols  = [C_BLEND, C_MEAS, C_TANG, C_IMP]
    med_m   = df_m.groupby("method")[["rho_raw_ds", "rho_imp", "rho_eb"]].median()
    raw_ref = float(med_m["rho_raw_ds"].median())

    x_d = np.arange(len(m_order)); w_d = 0.35
    v_imp = [med_m.loc[m, "rho_imp"] for m in m_order]
    v_eb  = [med_m.loc[m, "rho_eb"]  for m in m_order]

    ax_d1.axhline(raw_ref, color=C_RAW, ls="--", lw=1.2, zorder=1, label=f"Raw 10%-DS ({raw_ref:.3f})")
    ax_d1.bar(x_d - w_d / 2, v_imp, width=w_d, color="#BCC6D1", edgecolor=C_INK, lw=0.6, label="100% imputed")
    ax_d1.bar(x_d + w_d / 2, v_eb,  width=w_d, color=m_cols, edgecolor=C_INK, lw=0.6, label="+ Adaptive Blend")

    for i, (vi, vb, col) in enumerate(zip(v_imp, v_eb, m_cols)):
        ax_d1.text(i + w_d / 2, vb + 0.006, f"+{vb - vi:.3f}", ha="center", va="bottom",
                   fontsize=7.3, fontweight="bold", color=col)
        ax_d1.text(i - w_d / 2, vi + 0.004, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.8, color=C_MUT)

    ax_d1.set_xticks(x_d); ax_d1.set_xticklabels(m_short, fontweight="bold", fontsize=7.2)
    ax_d1.set_ylim(0.20, 0.535)
    ax_d1.set_ylabel("Gene-wise spatial Spearman ρ\nvs TRUE full-depth Atera (10% UMI DS)", fontweight="bold", fontsize=8.3)
    ax_d1.set_title("d   Atera WTA: blending upgrades 4/4 imputers",
                    loc="left", fontweight="bold", pad=8, color=C_INK, fontsize=9.4)
    ax_d1.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper left", fontsize=6.9)
    ax_d1.grid(axis="y", alpha=0.22, lw=0.6); ax_d1.set_axisbelow(True)

    # d-right: Sparsity-stratified real Atera recovery (<2% to >40%)
    ax_d2 = fig.add_subplot(gs_d[1])
    bin_order = ["<2%", "2-5%", "5-15%", "15-40%", ">40%"]
    bx = np.arange(len(bin_order))
    r_raw = [df_s[df_s["bin"] == b]["rho_raw_ds"].median() for b in bin_order]
    r_imp = [df_s[df_s["bin"] == b]["rho_imp"].median()    for b in bin_order]
    r_eb  = [df_s[df_s["bin"] == b]["rho_eb"].median()     for b in bin_order]

    ax_d2.plot(bx, r_raw, color=C_MEAS,  ls="-",  marker="o", lw=2.0, ms=5.5, label="Raw 10%-DS")
    ax_d2.plot(bx, r_imp, color=C_IMP,   ls="--", marker="s", lw=1.9, ms=5.2, label="100% HCA imputed")
    ax_d2.plot(bx, r_eb,  color=C_BLEND, ls="-",  marker="D", lw=2.4, ms=6.0, label="Adaptive blended")
    ax_d2.fill_between(bx, np.maximum(r_raw, r_imp), r_eb,
                       where=(np.array(r_eb) >= np.maximum(r_raw, r_imp)),
                       color=C_BLEND, alpha=0.14, interpolate=True)
    ax_d2.annotate("100% imp crashes\non abundant genes;\nblended wins (+0.28)",
                   xy=(4.0, r_imp[4]), xytext=(1.55, 0.245),
                   fontsize=6.9, fontweight="bold", color=C_IMP,
                   bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec=C_IMP, lw=0.7),
                   arrowprops=dict(arrowstyle="->", color=C_IMP, lw=0.9))
    ax_d2.set_xticks(bx); ax_d2.set_xticklabels(bin_order, fontweight="bold", fontsize=7.8)
    ax_d2.set_xlabel("Raw 10%-DS gene detection rate, $p_g$", fontweight="bold", fontsize=8.3)
    ax_d2.set_ylabel("Median gene Spearman ρ vs full-depth Atera", fontweight="bold", fontsize=8.1)
    ax_d2.set_ylim(0.18, 0.63)
    ax_d2.set_title("Recovery across gene prevalence", loc="left", fontweight="bold", pad=8, color=C_INK, fontsize=8.8)
    ax_d2.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper left", fontsize=6.9)
    ax_d2.grid(axis="y", alpha=0.22, lw=0.6); ax_d2.set_axisbelow(True)

    for ext in ("png", "pdf"):
        p_out = FIG_OUT / f"FIG2_IMPUTATION.{ext}"
        fig.savefig(p_out, dpi=300)
        print(f"Saved {p_out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
