#!/usr/bin/env python3
"""
Generate MINIMALIST, Nature-grade Main Figure 2 (FIG2_IMPUTATION.{png,pdf}):
Strict 3-colour palette (Slate Blue = Raw, Muted Coral = 100% Imputed, Deep Teal = Blended;
neutral grey/white schematics, minimal text, real human colon Atera tissue in Panel b).

  a: Problem -> Empirical-Bayes adaptive blending equation + single clean weight curve
  b: Real human colon Atera WTA (PDGFRA sparse 4.5% & ETS2 abundant 45.8%) on clean white background
  c: Ultra-clean 4-node monochrome benchmarking schematic
  d: Pure transcriptomic Atera WTA benchmark (4 imputers + prevalence curve)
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
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.default": "regular",
})

# Strict 3-colour Nature palette + neutral greys
C_RAW   = "#3B6EA5"   # slate blue
C_IMP   = "#C44E52"   # muted coral
C_BLEND = "#1B8A7B"   # deep teal
C_INK   = "#1E2229"
C_MUT   = "#64748B"
C_BG    = "#F5F6F8"
C_LINE  = "#CBD5E1"


def main():
    df_m = pd.read_csv(ATERA_DIR / "atera_pure_tx_methods.csv")
    df_s = pd.read_csv(ATERA_DIR / "atera_pure_tx_sparsity.csv")
    ex   = np.load(ATERA_DIR / "atera_colon_panelb_examples.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.8, 10.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.055, right=0.978, top=0.945, bottom=0.068,
        wspace=0.22, hspace=0.34,
        width_ratios=[0.95, 1.25], height_ratios=[1.12, 1.00]
    )

    # =========================================================================
    # PANEL A: Minimalist Problem -> Equation + Single Clean Weight Curve
    # =========================================================================
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[0.88, 1.0], hspace=0.24)

    ax_eq = fig.add_subplot(gs_a[0])
    ax_eq.set_xlim(-0.02, 1.02); ax_eq.set_ylim(-0.02, 1.02); ax_eq.axis("off")
    ax_eq.set_title("a   Empirical-Bayes adaptive blending", loc="left", fontweight="bold", pad=6, color=C_INK)

    # Two restrained neutral problem pills
    ax_eq.add_patch(FancyBboxPatch((0.0, 0.62), 0.47, 0.34, boxstyle="round,pad=0.012,rounding_size=0.03",
                                   facecolor=C_BG, edgecolor=C_LINE, lw=0.9))
    ax_eq.text(0.235, 0.85, "Raw spatial", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_RAW)
    ax_eq.text(0.235, 0.70, "Dropout & missing genes", ha="center", va="center", fontsize=7.2, color=C_MUT)

    ax_eq.add_patch(FancyBboxPatch((0.53, 0.62), 0.47, 0.34, boxstyle="round,pad=0.012,rounding_size=0.03",
                                   facecolor=C_BG, edgecolor=C_LINE, lw=0.9))
    ax_eq.text(0.765, 0.85, "100% scRNA replacement", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_IMP)
    ax_eq.text(0.765, 0.70, "Different cells & dissociation bias", ha="center", va="center", fontsize=7.2, color=C_MUT)

    ax_eq.annotate("", xy=(0.50, 0.48), xytext=(0.50, 0.60),
                   arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.36", color=C_INK, lw=1.2))

    # Clean single equation card
    ax_eq.add_patch(FancyBboxPatch((0.0, 0.02), 1.0, 0.44, boxstyle="round,pad=0.012,rounding_size=0.03",
                                   facecolor="white", edgecolor=C_BLEND, lw=1.2))
    ax_eq.text(0.50, 0.29,
               r"$z_{i,g}^{\mathrm{blend}} = w_g\, z_{i,g}^{\mathrm{meas}} + (1 - w_g)\, z_{i,g}^{\mathrm{imp}}, \quad w_g = \frac{p_g}{p_g + 0.05}$",
               ha="center", va="center", fontsize=11.0, color=C_INK)
    ax_eq.text(0.50, 0.09, r"$p_g$: raw fraction of cells expressing gene $g$",
               ha="center", va="center", fontsize=7.4, color=C_MUT)

    # Single clean weight curve
    ax_w = fig.add_subplot(gs_a[1])
    p_grid = np.linspace(0.0, 0.80, 300)
    ax_w.plot(p_grid * 100, p_grid / (p_grid + 0.05), color=C_BLEND, lw=2.3)
    ax_w.scatter([0, 5, 50], [0.0, 0.5, 50/55], color=C_BLEND, s=30, zorder=5, edgecolor="white", lw=0.7)
    ax_w.axhline(0.5, color=C_LINE, ls=":", lw=0.9, zorder=0)
    ax_w.axvline(5.0, color=C_LINE, ls=":", lw=0.9, zorder=0)
    ax_w.text(8.5, 0.14, "Sparse / unmeasured → HCA", fontsize=7.6, fontweight="bold", color=C_IMP)
    ax_w.text(28.0, 0.72, "Abundant → Raw spatial", fontsize=7.6, fontweight="bold", color=C_RAW)
    ax_w.text(7.5, 0.48, "50/50 at 5%", fontsize=7.2, color=C_MUT, va="top")
    ax_w.set_xlim(-1.0, 80.0); ax_w.set_ylim(-0.05, 1.06)
    ax_w.set_xlabel("Raw gene detection rate, $p_g$ (%)", fontweight="bold")
    ax_w.set_ylabel("Raw weight, $w_g$", fontweight="bold")
    ax_w.grid(alpha=0.18, lw=0.5)

    # =========================================================================
    # PANEL B: REAL Human Colon Atera WTA (PDGFRA sparse & ETS2 abundant)
    # =========================================================================
    xy = ex["xy"]
    xy = xy - xy.min(axis=0)
    gs_b = gs[0, 1].subgridspec(2, 4, wspace=0.06, hspace=0.28)
    col_titles = ["Full-depth (truth)", "10% depth (raw)", "100% imputed", "Blended"]
    title_cols = [C_INK, C_RAW, C_IMP, C_BLEND]

    rows_b = [
        (str(ex["sp_name"]), float(ex["sp_p"]),
         [ex["sp_gt"], ex["sp_raw"], ex["sp_imp"], ex["sp_bl"]],
         ["", f"ρ = {ex['sp_r'][0]:.2f}", f"ρ = {ex['sp_r'][1]:.2f}", f"ρ = {ex['sp_r'][2]:.2f}"],
         "Sparse"),
        (str(ex["ab_name"]), float(ex["ab_p"]),
         [ex["ab_gt"], ex["ab_raw"], ex["ab_imp"], ex["ab_bl"]],
         ["", f"ρ = {ex['ab_r'][0]:.2f}", f"ρ = {ex['ab_r'][1]:.2f}", f"ρ = {ex['ab_r'][2]:.2f}"],
         "Abundant"),
    ]

    for row_i, (gname, p_val, arrs, r_txts, tag) in enumerate(rows_b):
        for col_i, vals in enumerate(arrs):
            ax_t = fig.add_subplot(gs_b[row_i, col_i])
            # Clean white background: sort so expressing cells sit on top; single-hue YlGnBu / OrRd
            v = np.asarray(vals, dtype=np.float32)
            # Clip at 5th-98th pct for crisp clean contrast
            lo, hi = np.percentile(v, [5, 98])
            if hi <= lo: hi = lo + 1.0
            vn = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
            ord_i = np.argsort(vn)
            # Background cells pale grey, expressing cells in clean teal/crimson
            cmap_use = "PuBu" if row_i == 0 else "YlOrRd"
            ax_t.scatter(xy[ord_i, 0], xy[ord_i, 1], c=vn[ord_i], cmap=cmap_use,
                         vmin=-0.12, vmax=1.0, s=2.6, linewidths=0, rasterized=True)
            ax_t.set_aspect("equal")
            ax_t.set_xticks([]); ax_t.set_yticks([])
            for sp_n in ax_t.spines.values():
                sp_n.set_visible(True)
                sp_n.set_edgecolor(C_BLEND if col_i == 3 else "#E2E8F0")
                sp_n.set_linewidth(1.5 if col_i == 3 else 0.7)
            if row_i == 0:
                ax_t.set_title(col_titles[col_i], fontsize=8.0, fontweight="bold", color=title_cols[col_i], pad=4)
            if col_i == 0:
                ax_t.set_ylabel(f"{gname}\n({tag}, {p_val*100:.0f}%)", fontsize=8.0, fontweight="bold", color=C_INK, labelpad=4)
            if r_txts[col_i]:
                col_r = C_BLEND if col_i == 3 else (C_IMP if (row_i == 1 and col_i == 2) or (row_i == 0 and col_i == 1) else C_MUT)
                ax_t.set_xlabel(r_txts[col_i], fontsize=7.8, fontweight="bold" if col_i == 3 or (row_i == 1 and col_i == 2) else "normal",
                                color=col_r, labelpad=3)
            if row_i == 0 and col_i == 0:
                ax_t.text(-0.22, 1.24, "b   Real human colon Atera WTA: blending wins on both sparse and abundant genes",
                          transform=ax_t.transAxes, fontsize=9.8, fontweight="bold", color=C_INK, ha="left")
                # Minimal 200 um scale bar
                xr = xy[:, 0].max()
                ax_t.plot([xr * 0.06, xr * 0.06 + 200.0], [xr * 0.06, xr * 0.06], color=C_INK, lw=1.8)
                ax_t.text(xr * 0.06 + 100.0, xr * 0.085, "200 µm", ha="center", va="bottom", fontsize=6.2, color=C_INK)

    # =========================================================================
    # PANEL C: Ultra-Clean 4-Node Monochrome Benchmarking Schematic
    # =========================================================================
    gs_bot = gs[1, :].subgridspec(2, 1, height_ratios=[0.30, 1.0], hspace=0.38)

    ax_c = fig.add_subplot(gs_bot[0])
    ax_c.set_xlim(-0.01, 1.01); ax_c.set_ylim(0, 1); ax_c.axis("off")
    ax_c.set_title("c   Atera WTA ground-truth benchmark", loc="left", fontweight="bold", pad=4, color=C_INK)

    nodes = [
        (0.00, 0.21, "Full-depth Atera WTA", "5 sections, 4 organs (truth)"),
        (0.26, 0.21, "10% UMI downsample", "Simulates spatial dropout"),
        (0.52, 0.22, "4 imputers (± Blend)", "ISS-Patcher, SpaGE, Tangram, PASTA"),
        (0.79, 0.21, "Score vs full-depth", "Gene-wise spatial Spearman ρ"),
    ]
    for i_n, (nx, nw, ntitle, nsub) in enumerate(nodes):
        ec = C_BLEND if i_n == 2 else C_LINE
        ax_c.add_patch(FancyBboxPatch((nx, 0.14), nw, 0.72, boxstyle="round,pad=0.012,rounding_size=0.05",
                                      facecolor=C_BG if i_n != 2 else "white", edgecolor=ec, lw=1.1))
        ax_c.text(nx + nw / 2, 0.62, ntitle, ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK)
        ax_c.text(nx + nw / 2, 0.34, nsub, ha="center", va="center", fontsize=7.0, color=C_MUT)
        if i_n < 3:
            ax_c.annotate("", xy=(nodes[i_n + 1][0] - 0.006, 0.50), xytext=(nx + nw + 0.006, 0.50),
                          arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color=C_INK, lw=1.2))

    # =========================================================================
    # PANEL D: Clean 2-Panel Atera Benchmark (Strict 3-Colour Palette)
    # =========================================================================
    gs_d = gs_bot[1].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.24)

    # d-left: 4 imputers (neutral grey = 100% imputed, deep teal = + Blended)
    ax_d1 = fig.add_subplot(gs_d[0])
    m_order = ["ISS-Patcher (SVD+kNN)", "SpaGE", "Tangram", "PASTA"]
    m_short = ["ISS-Patcher\n(0.9 s CPU)", "SpaGE\n(1.3 s CPU)", "Tangram\n(1.9 s H100)", "PASTA\n(74 s H100)"]
    med_m   = df_m.groupby("method")[["rho_raw_ds", "rho_imp", "rho_eb"]].median()
    raw_ref = float(med_m["rho_raw_ds"].median())

    x_d = np.arange(len(m_order)); w_d = 0.34
    v_imp = [med_m.loc[m, "rho_imp"] for m in m_order]
    v_eb  = [med_m.loc[m, "rho_eb"]  for m in m_order]

    ax_d1.axhline(raw_ref, color=C_RAW, ls="--", lw=1.2, zorder=1, label=f"Raw 10% depth ({raw_ref:.2f})")
    ax_d1.bar(x_d - w_d / 2, v_imp, width=w_d, color="#CBD5E1", edgecolor="white", lw=0.6, label="100% imputed")
    ax_d1.bar(x_d + w_d / 2, v_eb,  width=w_d, color=C_BLEND, edgecolor="white", lw=0.6, label="+ Blended")

    for i, (vi, vb) in enumerate(zip(v_imp, v_eb)):
        ax_d1.text(i + w_d / 2, vb + 0.006, f"+{vb - vi:.2f}", ha="center", va="bottom",
                   fontsize=7.6, fontweight="bold", color=C_BLEND)

    ax_d1.set_xticks(x_d); ax_d1.set_xticklabels(m_short, fontweight="bold", fontsize=7.8)
    ax_d1.set_ylim(0.20, 0.53)
    ax_d1.set_ylabel("Gene Spearman ρ vs full-depth Atera", fontweight="bold")
    ax_d1.set_title("d   Blending improves 4/4 imputers", loc="left", fontweight="bold", pad=6, color=C_INK)
    ax_d1.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax_d1.grid(axis="y", alpha=0.18, lw=0.5); ax_d1.set_axisbelow(True)

    # d-right: Sparsity curve (exact same 3 colours, zero cluttered callout boxes!)
    ax_d2 = fig.add_subplot(gs_d[1])
    bin_order = ["<2%", "2-5%", "5-15%", "15-40%", ">40%"]
    bx = np.arange(len(bin_order))
    r_raw = [df_s[df_s["bin"] == b]["rho_raw_ds"].median() for b in bin_order]
    r_imp = [df_s[df_s["bin"] == b]["rho_imp"].median()    for b in bin_order]
    r_eb  = [df_s[df_s["bin"] == b]["rho_eb"].median()     for b in bin_order]

    ax_d2.plot(bx, r_raw, color=C_RAW,   ls="-",  marker="o", lw=1.9, ms=5.2, label="Raw 10% depth")
    ax_d2.plot(bx, r_imp, color=C_IMP,   ls="--", marker="s", lw=1.9, ms=5.0, label="100% imputed")
    ax_d2.plot(bx, r_eb,  color=C_BLEND, ls="-",  marker="D", lw=2.4, ms=5.8, label="Blended")
    ax_d2.set_xticks(bx); ax_d2.set_xticklabels(bin_order, fontweight="bold", fontsize=8.0)
    ax_d2.set_xlabel("Raw 10%-depth detection rate, $p_g$", fontweight="bold")
    ax_d2.set_ylabel("Gene Spearman ρ vs full-depth Atera", fontweight="bold")
    ax_d2.set_ylim(0.18, 0.62)
    ax_d2.set_title("Recovery across gene prevalence", loc="left", fontweight="bold", pad=6, color=C_INK)
    ax_d2.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax_d2.grid(axis="y", alpha=0.18, lw=0.5); ax_d2.set_axisbelow(True)

    for ext in ("png", "pdf"):
        p_out = FIG_OUT / f"FIG2_IMPUTATION.{ext}"
        fig.savefig(p_out, dpi=300)
        print(f"Saved {p_out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
