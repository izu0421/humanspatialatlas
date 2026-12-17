#!/usr/bin/env python3
"""Build Main Figure 3 (FIG3): Genetically Driven Disease Cell-Cell Communication.

Panels:
  a. Well-covered HSA disease cohorts (disease vs matched healthy sections/studies)
     and GWAS -> eQTL coloc -> AlphaGenome AVI CCC gene funnel.
  b. AlphaGenome AVI prioritisation enriches for spatially rewired disease CCC
     (monotonic enrichment ladder for any rewiring & UP-rewiring in matched disease).
  c. Flagship genetically implicated, multi-study spatially rewired CCC circuits across
     7 human diseases (SpatialDM delta-z, AlphaGenome AVI Phred, L2G & eQTL/pQTL H4).
  d. Spatial tissue resolution of a genetically implicated receptor switch (ITGA1,
     rs830888, AVI Phred 12.6, eQTL H4 = 0.97) in matched Visium HD healthy colon vs
     colorectal cancer (GSE280313): COL15A1->ITGA1 loss vs COL10A1->ITGA1 emergence.
"""
from __future__ import annotations

import sys
from pathlib import Path
import anndata as ad
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

MANU = Path("/data/yzy21/yy/space_agent/hsa/manuscript")
LR = Path("/data/yzy21/yy/space_agent/lr_atlas")
BENCH = LR / "bench"
GDIR = BENCH / "gwas_ccc"
OUT_DIR = MANU / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(MANU))
import figstyle as fs

fs.use_house_style("print")
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# House palette (consistent with FIG1, FIG2, FIG4, FIG5)
C_UP = "#C0392B"       # Crimson (UP in disease / high risk)
C_DN = "#1A5E9E"       # Cobalt blue (DOWN in disease / healthy homeostatic)
C_PURP = "#7B52AB"     # Purple (AlphaGenome AVI / genetics)
C_TEAL = "#2B8C83"     # Teal (eQTL / healthy)
C_AMB = "#D9822B"      # Amber (ligand / highlight)
C_BG = "#DCE0E8"       # Solid light grey (background / control)
INK = "#1A1A1F"
MUT = "#5E6472"
GRID = "#ECEEF2"

DIS_META = {
    "Breast_cancer":        ("Breast cancer",     "#C0392B"),
    "Lung_cancer":          ("Lung cancer",       "#D9822B"),
    "Colorectal_cancer":    ("Colorectal cancer", "#8C564B"),
    "IBD":                  ("IBD (Crohn/UC)",    "#1A5E9E"),
    "IPF_ILD":              ("IPF / ILD",         "#2B8C83"),
    "Alzheimers_disease":   ("Alzheimer's",       "#7B52AB"),
    "Dermatitis":           ("Dermatitis",        "#E07A5F"),
    "Rheumatoid_arthritis": ("Rheumatoid arth.",  "#4D7C8A"),
}

# ── Load data ─────────────────────────────────────────────────────────────
summary = pd.read_csv(BENCH / "gwas_disease_ccc_summary.csv")
g_targets = pd.read_csv(GDIR / "disease_ccc_gwas_targets.csv")
gv = pd.read_csv(GDIR / "disease_ccc_gwas_avi_merged.csv")
rew = pd.read_parquet(BENCH / "gwas_disease_ccc_rewiring.parquet")
hits = pd.read_csv(GDIR / "genetic_driver_ccc_rewired_hits.csv")

# Merge counts per disease for panel a
g_cnt = g_targets.groupby("disease")["gene"].nunique().rename("n_gwas_genes")
c_cnt = gv[gv["n_coloc_qtl"] > 0].groupby("disease")["gene"].nunique().rename("n_coloc_genes")
a_cnt = gv[gv["avi_phred"] >= 10.0].groupby("disease")["gene"].nunique().rename("n_avi10_genes")
summary = summary.set_index("disease").join([g_cnt, c_cnt, a_cnt]).fillna(0).reset_index()
summary["n_gwas_genes"] = summary["n_gwas_genes"].astype(int)
summary["n_coloc_genes"] = summary["n_coloc_genes"].astype(int)
summary["n_avi10_genes"] = summary["n_avi10_genes"].astype(int)
summary["label"] = summary["disease"].map(lambda d: DIS_META[d][0])
summary = summary.sort_values("n_gwas_genes", ascending=True).reset_index(drop=True)

# Enrichment ladder for panel b
all_gwas_map = set(zip(g_targets["disease"], g_targets["gene"]))
coloc_map = set(zip(gv[gv["n_coloc_qtl"] > 0]["disease"], gv[gv["n_coloc_qtl"] > 0]["gene"]))
avi10_map = set(zip(gv[gv["avi_phred"] >= 10.0]["disease"], gv[gv["avi_phred"] >= 10.0]["gene"]))
avi15_map = set(zip(gv[gv["avi_phred"] >= 15.0]["disease"], gv[gv["avi_phred"] >= 15.0]["gene"]))

def _has(df, lut):
    return np.array([(d, a) in lut or (d, b) in lut for d, a, b in zip(df["disease"], df["gene_a"], df["gene_b"])])

rew["is_gwas"] = _has(rew, all_gwas_map)
rew["is_coloc"] = _has(rew, coloc_map)
rew["is_avi10"] = _has(rew, avi10_map)
rew["is_avi15"] = _has(rew, avi15_map)
rew["sig_any"] = rew["fdr"] < 0.05
rew["sig_up"] = (rew["fdr"] < 0.05) & (rew["delta_z"] > 0)

def _enrich(mask, target_col):
    g1 = rew[mask]
    g0 = rew[~mask]
    a = int(g1[target_col].sum()); b = len(g1) - a
    c = int(g0[target_col].sum()); d = len(g0) - c
    or_, p = fisher_exact([[a, b], [c, d]])
    return 100.0 * a / max(1, len(g1)), or_, p, len(g1)

bg_any = 100.0 * rew.loc[~rew["is_gwas"], "sig_any"].mean()
bg_up = 100.0 * rew.loc[~rew["is_gwas"], "sig_up"].mean()

tiers_any = [
    ("Non-GWAS\nbackground", bg_any, 1.0, 1.0, int((~rew["is_gwas"]).sum()), C_BG),
    ("GWAS\nCCC genes", *_enrich(rew["is_gwas"], "sig_any"), "#9AA6C0"),
    ("GWAS +\neQTL coloc", *_enrich(rew["is_coloc"], "sig_any"), C_TEAL),
    ("GWAS +\nAVI ≥ 10", *_enrich(rew["is_avi10"], "sig_any"), C_PURP),
]
tiers_up = [
    ("Non-GWAS\nbackground", bg_up, 1.0, 1.0, int((~rew["is_gwas"]).sum()), C_BG),
    ("GWAS\nCCC genes", *_enrich(rew["is_gwas"], "sig_up"), "#9AA6C0"),
    ("GWAS +\nAVI ≥ 10", *_enrich(rew["is_avi10"], "sig_up"), C_PURP),
    ("GWAS +\nAVI ≥ 15", *_enrich(rew["is_avi15"], "sig_up"), C_UP),
]

# Curated flagship circuits for panel c (all exact FDR < 0.05, >=2 studies each side)
CURATED = [
    ("Alzheimers_disease", "APOE",    "TREM2",  "APOE"),
    ("Alzheimers_disease", "APP",     "TREM2",  "TREM2"),
    ("Alzheimers_disease", "APP",     "SORL1",  "SORL1"),
    ("Alzheimers_disease", "CLSTN2",  "NRXN1",  "NRXN1"),
    ("IBD",                "CD248",   "IL6R",   "IL6R"),
    ("IBD",                "RSPO3",   "LGR4",   "RSPO3"),
    ("IBD",                "CXCL8",   "CXCR2",  "CXCR2"),
    ("IBD",                "PDGFB",   "PDGFRB", "PDGFB"),
    ("IBD",                "CCL21",   "CCR7",   "CCL21"),
    ("Colorectal_cancer",  "COL10A1", "ITGA1",  "ITGA1"),
    ("Colorectal_cancer",  "BMP7",    "ACVR2B", "BMP7"),
    ("Colorectal_cancer",  "PTGES2",  "PTGER4", "PTGER4"),
    ("Colorectal_cancer",  "COL15A1", "ITGA1",  "ITGA1"),
    ("Breast_cancer",      "FGF1",    "FGFR2",  "FGFR2"),
    ("Breast_cancer",      "NTN4",    "NTRK2",  "NTN4"),
    ("Lung_cancer",        "GDF10",   "ACVR1B", "ACVR1B"),
    ("Lung_cancer",        "SLC18A3", "CHRNA3", "CHRNA3"),
    ("IPF_ILD",            "WNT5A",   "SFRP1",  "SFRP1"),
    ("Dermatitis",         "CCL19",   "CCR7",   "CCR7"),
    ("Dermatitis",         "IL15",    "IL2RB",  "IL15"),
]
c_rows = []
for dis, ga, gb, drv in CURATED:
    sub = hits[(hits["disease"] == dis) & (hits["gene_a"] == ga) & (hits["gene_b"] == gb) & (hits["drv_gene"] == drv)]
    if len(sub):
        c_rows.append(sub.iloc[0])
cdf = pd.DataFrame(c_rows).reset_index(drop=True)
print(f"Matched {len(cdf)}/{len(CURATED)} curated flagship circuits for panel c.")

# ── Load Visium HD spatial sections for Panel d (GSE280313: Healthy Colon vs CRC) ──
H_PATH = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE280313_GSM8594562_2c9fa0fc.h5ad")
D_PATH = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE280313_GSM8594561_5789adfa.h5ad")

def _load_spatial_genes(path: Path, genes: list[str], max_pts: int = 35000):
    adata = ad.read_h5ad(path, backed="r")
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=float)
    vnames = pd.Index(adata.var_names.astype(str))
    out = {}
    for g in genes:
        if g in vnames:
            idx = vnames.get_loc(g)
            vec = adata.X[:, idx]
            if hasattr(vec, "toarray"):
                vec = vec.toarray().ravel()
            else:
                vec = np.asarray(vec).ravel()
            out[g] = vec
        else:
            out[g] = np.zeros(len(coords), dtype=float)
    adata.file.close()
    # Downsample background if huge, always keeping all positive spots
    pos = (out["COL10A1"] > 0) | (out["COL15A1"] > 0) | (out["ITGA1"] > 0)
    rng = np.random.default_rng(42)
    bg_idx = np.where(~pos)[0]
    if len(bg_idx) > max_pts:
        bg_idx = rng.choice(bg_idx, size=max_pts, replace=False)
    keep = np.concatenate([bg_idx, np.where(pos)[0]])
    return coords[keep], {k: v[keep] for k, v in out.items()}

h_xy, h_g = _load_spatial_genes(H_PATH, ["COL15A1", "COL10A1", "ITGA1"])
d_xy, d_g = _load_spatial_genes(D_PATH, ["COL15A1", "COL10A1", "ITGA1"])

# Load per-section z for CRC COL10A1|ITGA1 and COL15A1|ITGA1 for mini-boxplot
import sqlite3
sys.path.insert(0, str(LR))
from run_scoring import tag
import pyarrow.dataset as pads, pyarrow.compute as pc

v_df = pd.concat([pd.read_csv(f"{LR}/visium_samples.csv"), pd.read_csv(f"{LR}/bench/FULL.csv")],
                 ignore_index=True).drop_duplicates(subset=["source", "accession", "sample_id"])
v_df["sample"] = [tag(r) for _, r in v_df.iterrows()]
v_df = v_df.drop_duplicates("sample")[["sample", "accession", "sample_id"]]
conn = sqlite3.connect("/data/yzy21/yy/space_agent/hsa/hsa_catalogue.sqlite")
m_df = pd.read_sql("SELECT accession, sample_id, disease_level1, disease_level2, tissue FROM sample_meta", conn).drop_duplicates(["accession", "sample_id"])
s_df = v_df.merge(m_df, on=["accession", "sample_id"], how="inner")
s_df["d1"] = s_df["disease_level1"].astype(str).str.lower()
s_df["d2"] = s_df["disease_level2"].astype(str).str.lower()
s_df["tl"] = s_df["tissue"].astype(str).str.lower()
is_crc = s_df["d2"].eq("colorectal_cancer")
is_hcol = (s_df["d1"].isin(["healthy", "normal", "control"]) | s_df["d2"].eq("healthy")) & s_df["tl"].str.contains("colon|rectum|colorect|intestin|cecum")
sub_s = pd.concat([s_df[is_crc].assign(grp="CRC"), s_df[is_hcol].assign(grp="Healthy")], ignore_index=True)

itg_tbl = pads.dataset(f"{LR}/pair_sample_long_v2.parquet").to_table(
    columns=["gene_a", "gene_b", "z", "sample"],
    filter=(
        (((pc.field("gene_a") == "COL15A1") & (pc.field("gene_b") == "ITGA1"))
         | ((pc.field("gene_a") == "COL10A1") & (pc.field("gene_b") == "ITGA1")))
        & pc.field("sample").isin(sub_s["sample"].tolist())
    ),
).to_pandas()
itg_tbl["pair"] = itg_tbl["gene_a"] + "–" + itg_tbl["gene_b"]
itg_tbl = itg_tbl.merge(sub_s[["sample", "grp"]], on="sample", how="inner")
itg_tbl = itg_tbl[np.isfinite(itg_tbl["z"])]

# ── Build Figure 3 ────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15.5, 11.8), dpi=300)
outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.40], hspace=0.30, figure=fig,
                          left=0.095, right=0.985, top=0.95, bottom=0.05)

# Top row: Panel a (left) + Panel b (right)
top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28, subplot_spec=outer[0])

# ── Panel a: Well-covered HSA disease cohorts + GWAS/eQTL/AVI CCC counts ──
a_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.0, 1.05], wspace=0.08, subplot_spec=top_gs[0])
ax_a1 = fig.add_subplot(a_gs[0])
ax_a2 = fig.add_subplot(a_gs[1], sharey=ax_a1)

y = np.arange(len(summary))
h = 0.36
ax_a1.barh(y + h / 2, summary["d_sec"], height=h, color=C_UP, alpha=0.88, label="Disease sections")
ax_a1.barh(y - h / 2, summary["h_sec"], height=h, color=C_DN, alpha=0.82, label="Matched healthy organ")
for i, r in summary.iterrows():
    ax_a1.text(r["d_sec"] + 6, i + h / 2, f"{int(r['d_sec'])} ({int(r['d_studies'])} st)", va="center", ha="left", fontsize=6.2, color=INK)
    ax_a1.text(r["h_sec"] + 6, i - h / 2, f"{int(r['h_sec'])} ({int(r['h_studies'])} st)", va="center", ha="left", fontsize=6.2, color=MUT)
ax_a1.set_yticks(y)
ax_a1.set_yticklabels(summary["label"], fontsize=7.6, fontweight="bold", color=INK)
ax_a1.set_xlim(0, 540)
ax_a1.set_xlabel("LR-scored HSA sections (studies)", fontsize=7.6, color=INK)
ax_a1.set_title("HSA disease vs healthy coverage", fontsize=8.4, fontweight="bold", color=INK, loc="left", pad=6)
ax_a1.legend(loc="lower right", frameon=False, fontsize=6.6)
ax_a1.spines["top"].set_visible(False); ax_a1.spines["right"].set_visible(False)
ax_a1.grid(axis="x", color=GRID, lw=0.6); ax_a1.set_axisbelow(True)

# Right side of Panel a: GWAS -> eQTL coloc -> AVI >= 10 CCC genes
ax_a2.barh(y, summary["n_gwas_genes"], height=0.62, color="#D5DCE8", label="GWAS CCC genes")
ax_a2.barh(y, summary["n_coloc_genes"], height=0.62, color=C_TEAL, alpha=0.88, label="eQTL/pQTL coloc (H4 ≥ 0.5)")
ax_a2.barh(y, summary["n_avi10_genes"], height=0.62, color=C_PURP, alpha=0.95, label="AlphaGenome AVI ≥ 10")
for i, r in summary.iterrows():
    ax_a2.text(r["n_gwas_genes"] + 4, i, f"{int(r['n_gwas_genes'])} / {int(r['n_coloc_genes'])} / {int(r['n_avi10_genes'])}",
               va="center", ha="left", fontsize=6.3, color=INK)
ax_a2.tick_params(axis="y", left=False, labelleft=False)
ax_a2.set_xlim(0, 270)
ax_a2.set_xlabel("CellPhoneDB CCC genes (GWAS / coloc / AVI ≥ 10)", fontsize=7.6, color=INK)
ax_a2.set_title("Genetic driver funnel (Open Targets + AlphaGenome)", fontsize=8.4, fontweight="bold", color=INK, loc="left", pad=6)
ax_a2.legend(loc="lower right", frameon=False, fontsize=6.5)
ax_a2.spines["top"].set_visible(False); ax_a2.spines["right"].set_visible(False)
ax_a2.grid(axis="x", color=GRID, lw=0.6); ax_a2.set_axisbelow(True)

ax_a1.text(-0.42, 1.07, "a", transform=ax_a1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Panel b: Monotonic Enrichment of Spatially Rewired CCC by AlphaGenome AVI ──
b_gs = gridspec.GridSpecFromSubplotSpec(1, 2, wspace=0.30, subplot_spec=top_gs[1])
ax_b1 = fig.add_subplot(b_gs[0])
ax_b2 = fig.add_subplot(b_gs[1])

def _pstars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "NS"

for ax, tiers, ylabel, title_str, ymax in [
    (ax_b1, tiers_any, "Spatially rewired pairs (%)\n(FDR < 0.05, any direction)", "Any spatial rewiring", 46),
    (ax_b2, tiers_up,  "UP-rewired pairs (%)\n(FDR < 0.05, Δz > 0)",          "Disease UP-rewiring", 20),
]:
    xs = np.arange(len(tiers))
    vals = [t[1] for t in tiers]
    cols = [t[5] for t in tiers]
    bars = ax.bar(xs, vals, width=0.62, color=cols, edgecolor=INK, linewidth=0.55)
    ax.axhline(vals[0], color=MUT, ls="--", lw=0.8, zorder=0)
    for xi, (lab, pct, or_, p, n, _) in enumerate(tiers):
        if xi == 0:
            ax.text(xi, pct + ymax * 0.025, f"{pct:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=6.3, color=MUT)
        else:
            st = _pstars(p)
            col_txt = INK if p < 0.05 else MUT
            ax.text(xi, pct + ymax * 0.025, f"{pct:.1f}%\nOR={or_:.2f} {st}\n(n={n:,})",
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold" if p < 0.05 else "normal", color=col_txt)
    ax.set_xticks(xs)
    ax.set_xticklabels([t[0] for t in tiers], fontsize=6.7, color=INK)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel, fontsize=7.5, color=INK)
    ax.set_title(title_str, fontsize=8.4, fontweight="bold", color=INK, loc="left", pad=6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)

ax_b1.text(-0.28, 1.07, "b", transform=ax_b1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Bottom row: Panel c (left, flagship circuits) + Panel d (right, ITGA1 spatial switch) ──
bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22, subplot_spec=outer[1])

# ── Panel c: Flagship Genetically Driven, Spatially Rewired CCC Circuits ──
ax_c = fig.add_subplot(bot_gs[0])
n_c = len(cdf)
yc = np.arange(n_c)[::-1]

# Normalize delta_z onto x in [-42, +32] with visual clipping so all bars read cleanly
dz_vals = cdf["delta_z"].values
dz_clip = np.clip(dz_vals, -40, 30)

ax_c.axvline(0, color=INK, lw=0.85, zorder=2)
for i, (_, r) in enumerate(cdf.iterrows()):
    yi = yc[i]
    dz = float(r["delta_z"])
    dzc = float(dz_clip[i])
    col = C_UP if dz > 0 else C_DN
    ax_c.axhline(yi, color="#F3F4F7", lw=0.65, zorder=0)
    ax_c.plot([0, dzc], [yi, yi], color=col, lw=2.4, alpha=0.88, zorder=3)
    ax_c.scatter([dzc], [yi], s=36, color=col, edgecolor="white", linewidth=0.5, zorder=4)

    # Disease pill & Pair label on left
    d_lab, d_col = DIS_META[r["disease"]]
    ga, gb, drv = r["gene_a"], r["gene_b"], r["drv_gene"]
    pair_str = f"{ga}→{gb}"
    ax_c.text(-43.0, yi, pair_str, ha="right", va="center", fontsize=6.6, fontweight="bold", color=INK)
    ax_c.text(-72.0, yi, d_lab, ha="right", va="center", fontsize=6.3, fontweight="bold", color=d_col)

    # Right side columns: Driver gene, AVI Phred bar/dot, eQTL H4, studies
    avi_v = float(r["avi_phred_fill"])
    ax_c.text(32.0, yi, f"{drv}", ha="left", va="center", fontsize=6.5, fontweight="bold", color=C_PURP)

    # Mini AVI bar from x=45 to 45 + avi_v * 0.68
    avi_bar_col = C_PURP if avi_v >= 10 else "#B8AEC9"
    ax_c.barh(yi, avi_v * 0.68, left=45.5, height=0.52, color=avi_bar_col, alpha=0.9, zorder=3)
    ax_c.text(45.5 + avi_v * 0.68 + 1.0, yi, f"{avi_v:.1f}", ha="left", va="center", fontsize=6.0,
              fontweight="bold" if avi_v >= 10 else "normal", color=INK if avi_v >= 10 else MUT)

    # eQTL / pQTL coloc badge
    h4 = r["drv_top_coloc_h4"]
    qtype = str(r["drv_top_coloc_type"]) if pd.notna(r["drv_top_coloc_type"]) else ""
    if pd.notna(h4) and str(h4) != "":
        qshort = {"eqtl": "eQTL", "pqtl": "pQTL", "sqtl": "sQTL", "sceqtl": "sc-eQTL"}.get(qtype, qtype)
        ax_c.text(65.5, yi, f"{qshort} ({float(h4):.2f})", ha="left", va="center", fontsize=6.0, color=C_TEAL, fontweight="bold")
    else:
        ax_c.text(65.5, yi, "GWAS L2G", ha="left", va="center", fontsize=5.9, color=MUT)

    # Study counts
    ax_c.text(85.0, yi, f"{int(r['n_studies_D'])}/{int(r['n_studies_H'])}", ha="left", va="center", fontsize=6.0, color=MUT)

# Column headers
hy = n_c - 0.1
ax_c.text(-72.0, hy, "Disease", ha="right", va="bottom", fontsize=6.7, fontweight="bold", color=MUT)
ax_c.text(-43.0, hy, "CCC pair", ha="right", va="bottom", fontsize=6.7, fontweight="bold", color=MUT)
ax_c.text(-5.0,  hy, "SpatialDM Δz (D − H)", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=MUT)
ax_c.text(32.0,  hy, "Driver", ha="left", va="bottom", fontsize=6.7, fontweight="bold", color=C_PURP)
ax_c.text(45.5,  hy, "AVI Phred", ha="left", va="bottom", fontsize=6.7, fontweight="bold", color=C_PURP)
ax_c.text(65.5,  hy, "QTL coloc (H4)", ha="left", va="bottom", fontsize=6.7, fontweight="bold", color=C_TEAL)
ax_c.text(85.0,  hy, "Studies", ha="left", va="bottom", fontsize=6.7, fontweight="bold", color=MUT)

ax_c.set_xlim(-98, 95)
ax_c.set_ylim(-0.8, n_c + 0.35)
ax_c.set_xticks([-40, -20, 0, 20, 30])
ax_c.set_xticklabels(["−40", "−20", "0", "+20", "+30"], fontsize=6.8)
ax_c.set_yticks([])
ax_c.set_xlabel("Median SpatialDM Δz (Disease − Matched Healthy; all FDR < 0.05)", fontsize=7.4, color=INK)
ax_c.set_title("Flagship genetically implicated, spatially rewired CCC circuits across 7 diseases",
               fontsize=8.6, fontweight="bold", color=INK, loc="left", pad=10)
ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False); ax_c.spines["left"].set_visible(False)
ax_c.text(-0.08, 1.04, "c", transform=ax_c.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Panel d: Spatial Tissue Switch on Genetic Driver ITGA1 (GSE280313 Visium HD) ──
d_gs = gridspec.GridSpecFromSubplotSpec(2, 2, height_ratios=[1.15, 0.85], width_ratios=[1.0, 1.0],
                                        hspace=0.34, wspace=0.14, subplot_spec=bot_gs[1])
ax_d1 = fig.add_subplot(d_gs[0, 0])
ax_d2 = fig.add_subplot(d_gs[0, 1])
ax_d3 = fig.add_subplot(d_gs[1, :])

def _plot_switch_map(ax, xy, gdict, title_str, subtitle_str):
    # Background tissue bins
    ax.scatter(xy[:, 0], xy[:, 1], s=0.35, color="#E4E7EE", alpha=0.55, rasterized=True, linewidths=0)
    # ITGA1+ receptor bins
    m_itg = gdict["ITGA1"] > 0
    ax.scatter(xy[m_itg, 0], xy[m_itg, 1], s=1.2, color=C_PURP, alpha=0.35, rasterized=True, linewidths=0)
    # Homeostatic COL15A1+
    m_15 = gdict["COL15A1"] > 0
    ax.scatter(xy[m_15, 0], xy[m_15, 1], s=2.2, color=C_DN, alpha=0.72, rasterized=True, linewidths=0)
    # Tumour-stroma COL10A1+
    m_10 = gdict["COL10A1"] > 0
    ax.scatter(xy[m_10, 0], xy[m_10, 1], s=2.6, color=C_UP, alpha=0.82, rasterized=True, linewidths=0)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
    ax.set_title(title_str, fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=4)
    ax.text(0.02, 0.03, subtitle_str, transform=ax.transAxes, fontsize=6.2, color=INK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D0D4DD", alpha=0.9))

_plot_switch_map(ax_d1, h_xy, h_g, "Healthy colon (Visium HD)", "GSE280313 GSM8594562\nCOL15A1→ITGA1 dominant")
_plot_switch_map(ax_d2, d_xy, d_g, "Colorectal cancer (Visium HD)", "GSE280313 GSM8594561\nCOL10A1→ITGA1 z = +150.3")

# Legend for spatial maps above ax_d1/ax_d2
leg_d = [
    Line2D([], [], ls="", marker="o", color=C_DN, markersize=4.5, label="COL15A1 (homeostatic)"),
    Line2D([], [], ls="", marker="o", color=C_UP, markersize=4.5, label="COL10A1 (tumour stroma)"),
    Line2D([], [], ls="", marker="o", color=C_PURP, markersize=4.5, label="ITGA1 (GWAS driver)"),
]
ax_d1.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(-0.06, 1.13), ncol=3,
             frameon=False, fontsize=6.4, handletextpad=0.3, columnspacing=0.9)
ax_d1.text(-0.14, 1.24, "d", transform=ax_d1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# Bottom of Panel d: Multi-study SpatialDM z boxplot for ITGA1 partner switch (ZERO STRIPES!)
pairs_ord = ["COL15A1–ITGA1", "COL10A1–ITGA1"]
positions = [0.0, 0.72, 1.9, 2.62]
box_data = [
    itg_tbl[(itg_tbl["pair"] == "COL15A1–ITGA1") & (itg_tbl["grp"] == "Healthy")]["z"].values,
    itg_tbl[(itg_tbl["pair"] == "COL15A1–ITGA1") & (itg_tbl["grp"] == "CRC")]["z"].values,
    itg_tbl[(itg_tbl["pair"] == "COL10A1–ITGA1") & (itg_tbl["grp"] == "Healthy")]["z"].values,
    itg_tbl[(itg_tbl["pair"] == "COL10A1–ITGA1") & (itg_tbl["grp"] == "CRC")]["z"].values,
]
box_cols = [C_DN, "#8FB4D8", C_BG, C_UP]

bp = ax_d3.boxplot(
    box_data, positions=positions, widths=0.46, patch_artist=True, showfliers=False,
    medianprops=dict(color=INK, linewidth=1.3),
    whiskerprops=dict(color=INK, linewidth=0.8),
    capprops=dict(color=INK, linewidth=0.8),
)
for patch, col in zip(bp["boxes"], box_cols):
    patch.set_facecolor(col)
    patch.set_edgecolor(INK)
    patch.set_linewidth(0.75)
    patch.set_alpha(0.88)

# Overlay jittered section points
rng = np.random.default_rng(7)
for pos, vals, col in zip(positions, box_data, box_cols):
    vclip = np.clip(vals, -25, 180)
    jx = pos + rng.uniform(-0.14, 0.14, size=len(vclip))
    ax_d3.scatter(jx, vclip, s=7, color=INK, alpha=0.28, linewidths=0, zorder=4)

ax_d3.axhline(0, color=MUT, ls="--", lw=0.75)
ax_d3.set_xticks([0.36, 2.26])
ax_d3.set_xticklabels([
    "COL15A1 → ITGA1\n" + r"($\Delta z = -35.8$, FDR = 0.037, 26/14 st)",
    "COL10A1 → ITGA1\n" + r"($\Delta z = +20.2$, FDR = $3.9\times 10^{-6}$, 25/8 st)",
], fontsize=6.9, fontweight="bold", color=INK)
ax_d3.set_ylim(-25, 185)
ax_d3.set_ylabel("Section SpatialDM z", fontsize=7.4, color=INK)
ax_d3.set_title("ITGA1 (rs830888, AVI 12.6, eQTL H4 = 0.97) partner switch across HSA colon cohorts",
                fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=5)
ax_d3.legend(
    handles=[
        Patch(facecolor=C_DN, edgecolor=INK, lw=0.6, label="Healthy colon"),
        Patch(facecolor=C_UP, edgecolor=INK, lw=0.6, label="CRC (UP)"),
        Patch(facecolor="#8FB4D8", edgecolor=INK, lw=0.6, label="CRC (DOWN)"),
    ],
    loc="upper right", frameon=False, fontsize=6.2, ncol=3,
)
ax_d3.spines["top"].set_visible(False); ax_d3.spines["right"].set_visible(False)
ax_d3.grid(axis="y", color=GRID, lw=0.6); ax_d3.set_axisbelow(True)

for ext in ("png", "pdf", "svg"):
    out = OUT_DIR / f"FIG3.{ext}"
    fig.savefig(out, dpi=300 if ext == "png" else None)
print(f"Saved FIG3.{{png,pdf,svg}} -> {OUT_DIR}")
