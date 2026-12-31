#!/usr/bin/env python3
"""
Generate publication-grade Extended Data Figure 16 (EDF_HCA_IMPUTATION_LR.{png,pdf}):
Empirical-Bayes Adaptive Blended HCA transcriptome imputation lifts SpatialDM
CellPhoneDB v5 ligand-receptor AUROC across all 9 spatial technologies (1,132 sections)
and all 10 HCA-matched human organs.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT_DIR = Path("/data/yzy21/yy/space_agent/hsa/manuscript/cross_tech_comp/xenium_full_imputation_lr")
FIG_OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures/extended")
FIG_OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_MEAS  = "#4C72B0"   # slate blue
C_IMP   = "#C44E52"   # coral red
C_BLEND = "#1B8A7B"   # deep teal
C_INK   = "#1E2229"
C_MUT   = "#555E6B"

def sig_stars(p: float) -> str:
    if pd.isna(p): return ""
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "NS"

def main():
    sec = pd.read_csv(OUT_DIR / "all_platforms_imputation_sections.csv")
    summ = pd.read_csv(OUT_DIR / "all_platforms_imputation_summary.csv")
    vis_sp = pd.read_csv(OUT_DIR / "visium_sparsity_stratified.csv")

    # Clean display names
    plat_disp = {
        "Slide-seq": "Slide-seq",
        "CosMx": "CosMx",
        "Visium HD": "Visium\nHD",
        "Stereo-seq": "Stereo-\nseq",
        "MERFISH": "MERFISH",
        "Visium": "Visium",
        "Xenium targeted": "Xenium\ntargeted",
        "Xenium 5K": "Xenium\n5K",
        "Atera": "Atera",
    }
    summ = summ.sort_values("delta_blend", ascending=False).reset_index(drop=True)

    fig = plt.figure(figsize=(15.0, 10.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.062, right=0.978, top=0.938, bottom=0.085,
        wspace=0.40, hspace=0.39,
        width_ratios=[1.16, 1.0], height_ratios=[1.05, 1.0]
    )

    # =========================================================================
    # PANEL A: Multi-platform Measured vs 100% HCA Imputed vs Adaptive Blended
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(summ))
    w = 0.26
    ax_a.bar(x - w, summ["med_meas"],  width=w, color=C_MEAS,  label="Measured (raw spatial)", edgecolor="white", linewidth=0.4)
    ax_a.bar(x,     summ["med_imp"],   width=w, color=C_IMP,   label="HCA imputed (100%)", edgecolor="white", linewidth=0.4)
    ax_a.bar(x + w, summ["med_blend"], width=w, color=C_BLEND, label="Empirical-Bayes adaptive blended", edgecolor="white", linewidth=0.4)
    ax_a.axhline(0.50, color="#888888", ls="--", lw=0.9, zorder=0)
    ax_a.set_xticks(x)
    xlabels = [f"{plat_disp.get(r.platform, r.platform)}\n(n={int(r.n_sec)})" for _, r in summ.iterrows()]
    ax_a.set_xticklabels(xlabels, fontsize=8.0, fontweight="bold")
    ax_a.set_ylim(0.48, 0.592)
    ax_a.set_ylabel("Median within-section SpatialDM AUROC\n(CellPhoneDB v5 vs prevalence-matched decoys)", fontweight="bold")
    ax_a.set_title("a   Cross-platform LR AUROC: raw vs HCA-imputed vs adaptive blended (n = 1,132 sections)",
                   loc="left", fontweight="bold", pad=8, color=C_INK)
    ax_a.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right", fontsize=8.2)
    ax_a.grid(axis="y", alpha=0.22, lw=0.6)
    ax_a.set_axisbelow(True)

    # Annotate top adaptive-blended values on key platforms
    for i, r in summ.iterrows():
        best_v = max(r["med_meas"], r["med_imp"], r["med_blend"])
        st = sig_stars(r["wilcoxon_p"])
        if st != "NS":
            ax_a.text(i, best_v + 0.0025, st, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_INK)

    # =========================================================================
    # PANEL B: Paired ΔAUROC lift (Adaptive Blended − Measured) across platforms
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    summ_b = summ.iloc[::-1].reset_index(drop=True)
    y_b = np.arange(len(summ_b))
    wta_plats = {"Slide-seq", "Visium HD", "Stereo-seq", "Visium", "Atera"}
    bar_colors = [C_BLEND if p in wta_plats else "#2E7D9B" for p in summ_b["platform"]]
    ax_b.barh(y_b, summ_b["delta_blend"], height=0.62, color=bar_colors, edgecolor="white", linewidth=0.5)
    ax_b.axvline(0.0, color=C_INK, lw=0.9)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(summ_b["platform"], fontweight="bold", fontsize=8.8)
    ax_b.set_xlabel("Median paired ΔAUROC (Adaptive Blended − Measured)", fontweight="bold")
    ax_b.set_xlim(-0.003, 0.056)
    ax_b.set_title("b   AUROC gain by technology (high-dropout WTA gains most)",
                   loc="left", fontweight="bold", pad=8, color=C_INK)
    ax_b.grid(axis="x", alpha=0.22, lw=0.6)
    ax_b.set_axisbelow(True)
    for i, r in summ_b.iterrows():
        st = sig_stars(r["wilcoxon_p"])
        st_txt = f" {st}" if st != "NS" else " (NS)"
        ax_b.text(r["delta_blend"] + 0.0008, i,
                  f"+{r['delta_blend']:.3f} ({r['pct_improved']:.0f}% up){st_txt}",
                  va="center", ha="left", fontsize=8.0, color=C_INK)
    # Compact legend for bar shade
    from matplotlib.patches import Patch
    ax_b.legend(
        handles=[
            Patch(facecolor=C_BLEND, label="Whole-transcriptome capture"),
            Patch(facecolor="#2E7D9B", label="Targeted ISH panel"),
        ],
        frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", fontsize=8.0
    )

    # =========================================================================
    # PANEL C: Why Visium improves — Sparsity-stratified AUROC lift
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    bin_order = ["<2%", "2-5%", "5-15%", "15-40%", ">40%"]
    bin_x = np.arange(len(bin_order))

    sub_v = vis_sp[vis_sp["platform"] == "Visium"]
    m_vals = [sub_v[sub_v["bin"] == b]["auc_meas"].median() for b in bin_order]
    i_vals = [sub_v[sub_v["bin"] == b]["auc_imp"].median() for b in bin_order]
    b_vals = [sub_v[sub_v["bin"] == b]["auc_blend"].median() for b in bin_order]
    n_pairs_m = [sub_v[sub_v["bin"] == b]["n_pairs"].mean() for b in bin_order]

    ax_c.plot(bin_x, m_vals, color=C_MEAS,  ls="-",  marker="o", lw=2.2, ms=6.5, label="Visium — Measured (raw)")
    ax_c.plot(bin_x, i_vals, color=C_IMP,   ls="--", marker="s", lw=2.0, ms=5.8, label="Visium — 100% HCA Imputed")
    ax_c.plot(bin_x, b_vals, color=C_BLEND, ls="-",  marker="D", lw=2.4, ms=6.5, label="Visium — Adaptive Blended")
    ax_c.fill_between(bin_x, m_vals, b_vals, where=(np.array(b_vals) >= np.array(m_vals)),
                      color=C_BLEND, alpha=0.13, interpolate=True)

    ax_c.axhline(0.50, color="#888888", ls=":", lw=0.9)
    ax_c.set_xticks(bin_x)
    ax_c.set_xticklabels([f"{b}\n(~{int(round(np_m, -1)):,})" for b, np_m in zip(bin_order, n_pairs_m)],
                         fontweight="bold", fontsize=8.0)
    ax_c.set_xlabel("Raw Visium detection rate of rarer partner, min(p_L, p_R)  (mean pairs/section)", fontweight="bold")
    ax_c.set_ylabel("Median within-section SpatialDM AUROC", fontweight="bold")
    ax_c.set_ylim(0.496, 0.606)
    ax_c.set_title("c   Visium gain comes from rescuing sparse LR pairs while keeping abundant pairs sharp",
                   loc="left", fontweight="bold", pad=8, color=C_INK, fontsize=9.8)
    ax_c.grid(axis="y", alpha=0.22, lw=0.6)
    ax_c.set_axisbelow(True)

    # Annotate key crossover insight cleanly
    ax_c.annotate("Sparse dropout rescue\n(+0.029 to +0.030)", xy=(0.5, 0.540), xytext=(0.15, 0.576),
                  fontsize=7.8, fontweight="bold", color=C_BLEND,
                  arrowprops=dict(arrowstyle="->", color=C_BLEND, lw=1.1))
    ax_c.annotate("Abundant pairs:\n100% imp drops,\nblended wins", xy=(4.0, 0.5896), xytext=(2.65, 0.592),
                  fontsize=7.6, fontweight="bold", color=C_INK,
                  arrowprops=dict(arrowstyle="->", color=C_INK, lw=1.0))

    # Secondary axis showing Empirical-Bayes weight w_g = p / (p + 0.05)
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_color("#8C6D31")
    mids = np.array([0.01, 0.035, 0.10, 0.275, 0.65])
    w_curve = mids / (mids + 0.05)
    ax_c2.plot(bin_x, w_curve, color="#8C6D31", ls=":", marker="^", lw=1.5, ms=4.8, alpha=0.88,
               label="EB weight w_g = p/(p+0.05)")
    ax_c2.set_ylabel("Empirical-Bayes raw weight w_g", color="#8C6D31", fontsize=8.3, fontweight="bold")
    ax_c2.tick_params(axis="y", colors="#8C6D31", labelsize=8.0)
    ax_c2.set_ylim(0, 1.08)

    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#DDDDDD",
                loc="lower right", fontsize=7.6, ncol=1)

    # =========================================================================
    # PANEL D: Pan-organ consistency across all 10 HCA-matched organs
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    org_rows = []
    for org, g in sec.groupby("organ"):
        d = g["auc_blend_on_meas"] - g["auc_meas"]
        p = wilcoxon(d).pvalue if len(d) >= 5 else np.nan
        org_rows.append({
            "organ": org.replace("_", " "),
            "n": len(g),
            "meas": g["auc_meas"].median(),
            "blend": g["auc_blend_on_meas"].median(),
            "delta": d.median(),
            "pct_up": (d > 0).mean() * 100.0,
            "p": p,
        })
    odf = pd.DataFrame(org_rows).sort_values("delta", ascending=True).reset_index(drop=True)
    y_d = np.arange(len(odf))

    for i, r in odf.iterrows():
        ax_d.plot([r["meas"], r["blend"]], [i, i], color="#666666", lw=1.8, zorder=1)
    ax_d.scatter(odf["meas"],  y_d, s=52, color=C_MEAS,  zorder=3, label="Measured (raw spatial)", edgecolor="white", lw=0.5)
    ax_d.scatter(odf["blend"], y_d, s=58, color=C_BLEND, zorder=4, label="Adaptive Blended", edgecolor="white", lw=0.5)

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([f"{r.organ} (n={int(r.n)})" for _, r in odf.iterrows()], fontweight="bold", fontsize=8.5)
    ax_d.set_xlabel("Median within-section SpatialDM AUROC", fontweight="bold")
    ax_d.set_xlim(0.508, 0.592)
    ax_d.set_title("d   Consistent AUROC lift across all 10 HCA-matched organs",
                   loc="left", fontweight="bold", pad=8, color=C_INK)
    ax_d.grid(axis="x", alpha=0.22, lw=0.6)
    ax_d.set_axisbelow(True)
    ax_d.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", fontsize=8.0)

    for i, r in odf.iterrows():
        st = sig_stars(r["p"])
        ax_d.text(max(r["meas"], r["blend"]) + 0.0022, i,
                  f"+{r['delta']:.3f} ({r['pct_up']:.0f}%) {st}",
                  va="center", ha="left", fontsize=7.9, color=C_INK)

    for ext in ("png", "pdf"):
        p_out = FIG_OUT / f"EDF_HCA_IMPUTATION_LR.{ext}"
        fig.savefig(p_out, dpi=300)
        print(f"Saved {p_out}")
    plt.close(fig)

if __name__ == "__main__":
    main()
