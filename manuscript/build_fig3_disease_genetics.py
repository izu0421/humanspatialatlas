#!/usr/bin/env python3
"""Build Main Figure 3 (FIG3): AlphaGenome 2 + Human Genetics Driven Disease CCC.

Panels:
  a. Well-covered HSA disease cohorts (disease vs matched healthy sections/studies)
     and GWAS -> eQTL/pQTL coloc -> AlphaGenome 2 (v2) regulatory driver funnel.
  b. Left: Monotonic enrichment of spatially rewired disease CCC across genetic
     and AlphaGenome 2 organ-conditioned regulatory tiers (up to OR = 1.90, P = 2.7e-4).
     Right: AlphaGenome 2 organ-conditioned chromatin (DNASE/scATAC) vs single-cell/bulk
     expression LFC across all 300 fine-mapped GWAS CCC variants (SNVs + indels).
  c. Twenty flagship AlphaGenome 2-prioritised, multi-study spatially rewired CCC
     circuits across 7 human diseases (SpatialDM delta-z, AG2 expr/chromatin, QTL H4).
  d. Spatial tissue resolution of the genetically implicated ITGA1 (rs830888, AG2
     colon DNASE = 0.20, eQTL H4 = 0.97) ligand switch in matched Visium HD healthy
     colon vs colorectal cancer (GSE280313): COL15A1->ITGA1 vs COL10A1->ITGA1.
"""
from __future__ import annotations

import sqlite3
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
import pyarrow.compute as pc
import pyarrow.dataset as pads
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

# House palette (consistent across FIG1-FIG5)
C_UP = "#C0392B"
C_DN = "#1A5E9E"
C_PURP = "#7B52AB"
C_TEAL = "#2B8C83"
C_AMB = "#D9822B"
C_BG = "#DCE0E8"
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
ag2 = pd.read_csv(GDIR / "disease_ccc_gwas_ag2_scored.csv")
rew = pd.read_parquet(BENCH / "gwas_disease_ccc_rewiring.parquet")
hits = pd.read_csv(GDIR / "ag2_driver_ccc_rewired_hits.csv")

for col in ["ag2_rna_lfc_max", "ag2_sc_rna_lfc_max", "ag2_splice_max", "ag2_dnase_max", "ag2_scatac_max", "ag2_expr_abs_max"]:
    ag2[col] = pd.to_numeric(ag2[col], errors="coerce")
ag2["ag2_chrom_max"] = np.nanmax(np.vstack([ag2["ag2_dnase_max"].fillna(0), ag2["ag2_scatac_max"].fillna(0)]), axis=0)
ag2["ag2_reg_driver"] = (ag2["ag2_expr_abs_max"] >= 0.01) | (ag2["ag2_chrom_max"] >= 0.10) | (ag2["ag2_splice_max"].fillna(0) >= 0.05)

# Panel a counts
g_cnt = g_targets.groupby("disease")["gene"].nunique().rename("n_gwas_genes")
c_cnt = ag2[ag2["n_coloc_qtl"] > 0].groupby("disease")["gene"].nunique().rename("n_coloc_genes")
a_cnt = ag2[ag2["ag2_reg_driver"]].groupby("disease")["gene"].nunique().rename("n_ag2_genes")
summary = summary.set_index("disease").join([g_cnt, c_cnt, a_cnt]).fillna(0).reset_index()
for col in ["n_gwas_genes", "n_coloc_genes", "n_ag2_genes"]:
    summary[col] = summary[col].astype(int)
summary["label"] = summary["disease"].map(lambda d: DIS_META[d][0])
summary = summary.sort_values("n_gwas_genes", ascending=True).reset_index(drop=True)

# Panel b enrichment ladder
all_gwas_set = set(zip(g_targets["disease"], g_targets["gene"]))
coloc_set = set(zip(ag2[ag2["n_coloc_qtl"] > 0]["disease"], ag2[ag2["n_coloc_qtl"] > 0]["gene"]))
ag2_reg_set = set(zip(ag2[ag2["ag2_reg_driver"]]["disease"], ag2[ag2["ag2_reg_driver"]]["gene"]))
ag2_chr_set = set(zip(ag2[ag2["ag2_chrom_max"] >= 0.10]["disease"], ag2[ag2["ag2_chrom_max"] >= 0.10]["gene"]))

def _has(df, lut):
    return np.array([(d, a) in lut or (d, b) in lut for d, a, b in zip(df["disease"], df["gene_a"], df["gene_b"])])

rew["is_gwas"] = _has(rew, all_gwas_set)
rew["is_coloc"] = _has(rew, coloc_set)
rew["is_ag2_reg"] = _has(rew, ag2_reg_set)
rew["is_ag2_chr"] = _has(rew, ag2_chr_set)
rew["sig_any"] = rew["fdr"] < 0.05

def _enrich(mask):
    g1 = rew[mask]; g0 = rew[~mask]
    a = int(g1["sig_any"].sum()); b = len(g1) - a
    c = int(g0["sig_any"].sum()); d = len(g0) - c
    or_, p = fisher_exact([[a, b], [c, d]])
    return 100.0 * a / max(1, len(g1)), or_, p, len(g1)

bg_any = 100.0 * rew.loc[~rew["is_gwas"], "sig_any"].mean()
tiers_any = [
    ("Non-GWAS\nbackground", bg_any, 1.0, 1.0, int((~rew["is_gwas"]).sum()), C_BG),
    ("GWAS\nCCC genes", *_enrich(rew["is_gwas"]), "#9AA6C0"),
    ("GWAS +\nQTL coloc", *_enrich(rew["is_coloc"]), C_TEAL),
    ("GWAS +\nAG2 reg.", *_enrich(rew["is_ag2_reg"]), "#9A74C4"),
    ("GWAS +\nAG2 chrom.", *_enrich(rew["is_ag2_chr"]), C_PURP),
]

# Mark which AG2 variants are in a spatially rewired pair in their matched disease
sig_gene_set = set(zip(hits["disease"], hits["drv_gene"]))
ag2["is_rewired"] = [(d, g) in sig_gene_set for d, g in zip(ag2["disease"], ag2["gene"])]
ag2["is_indel"] = ag2["avi_variant"].apply(lambda s: len(str(s).split(":")[2].split(">")[0]) != 1 or len(str(s).split(":")[2].split(">")[1]) != 1)

# Curated 20 flagship AlphaGenome 2-prioritised circuits for panel c
CURATED = [
    ("Alzheimers_disease", "OMD",      "ITGB3",     "ITGB3"),
    ("Alzheimers_disease", "APP",      "SORL1",     "SORL1"),
    ("Alzheimers_disease", "APOE",     "TREM2",     "APOE"),
    ("Alzheimers_disease", "CCL8",     "ACKR2",     "ACKR2"),
    ("Alzheimers_disease", "SLC6A1",   "GABBR1",    "SLC6A1"),
    ("IBD",                "TNFSF11",  "TNFRSF11A", "TNFSF11"),
    ("IBD",                "CCL21",    "CCR7",      "CCL21"),
    ("IBD",                "CCL23",    "CCR1",      "CCR1"),
    ("IBD",                "TNFSF15",  "TNFRSF25",  "TNFSF15"),
    ("IBD",                "ICAM1",    "ITGAL",     "ITGAL"),
    ("Colorectal_cancer",  "COL10A1",  "ITGA1",     "ITGA1"),
    ("Colorectal_cancer",  "COL15A1",  "ITGA1",     "ITGA1"),
    ("Colorectal_cancer",  "EDN1",     "EDNRB",     "EDN1"),
    ("Colorectal_cancer",  "LAMC1",    "ITGA7",     "LAMC1"),
    ("Breast_cancer",      "TNFSF10",  "TNFRSF10B", "TNFSF10"),
    ("Breast_cancer",      "NTN4",     "NTRK2",     "NTN4"),
    ("Breast_cancer",      "DLL1",     "NOTCH3",    "DLL1"),
    ("Lung_cancer",        "NRG1",     "ERBB3",     "NRG1"),
    ("IPF_ILD",            "WNT5A",    "SFRP1",     "SFRP1"),
    ("Dermatitis",         "CCL19",    "CCR7",      "CCR7"),
]
c_rows = []
for dis, ga, gb, drv in CURATED:
    sub = hits[(hits["disease"] == dis) & (hits["gene_a"] == ga) & (hits["gene_b"] == gb) & (hits["drv_gene"] == drv)]
    if len(sub):
        c_rows.append(sub.iloc[0])
cdf = pd.DataFrame(c_rows).reset_index(drop=True)
print(f"Matched {len(cdf)}/{len(CURATED)} AlphaGenome 2 flagship circuits for panel c.")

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
            vec = vec.toarray().ravel() if hasattr(vec, "toarray") else np.asarray(vec).ravel()
            out[g] = vec
        else:
            out[g] = np.zeros(len(coords), dtype=float)
    adata.file.close()
    pos = (out["COL10A1"] > 0) | (out["COL15A1"] > 0) | (out["ITGA1"] > 0)
    rng = np.random.default_rng(42)
    bg_idx = np.where(~pos)[0]
    if len(bg_idx) > max_pts:
        bg_idx = rng.choice(bg_idx, size=max_pts, replace=False)
    keep = np.concatenate([bg_idx, np.where(pos)[0]])
    return coords[keep], {k: v[keep] for k, v in out.items()}

h_xy, h_g = _load_spatial_genes(H_PATH, ["COL15A1", "COL10A1", "ITGA1"])
d_xy, d_g = _load_spatial_genes(D_PATH, ["COL15A1", "COL10A1", "ITGA1"])

# Per-section z for CRC ITGA1 partner switch
sys.path.insert(0, str(LR))
from run_scoring import tag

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
fig = plt.figure(figsize=(15.8, 12.0), dpi=300)
outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.42], hspace=0.30, figure=fig,
                          left=0.095, right=0.985, top=0.95, bottom=0.05)

# Top row: Panel a (left) + Panel b (right)
top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.12, 1.06], wspace=0.26, subplot_spec=outer[0])

# ── Panel a: Well-covered HSA cohorts + Open Targets / AlphaGenome 2 funnel ──
a_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.0, 1.05], wspace=0.08, subplot_spec=top_gs[0])
ax_a1 = fig.add_subplot(a_gs[0])
ax_a2 = fig.add_subplot(a_gs[1], sharey=ax_a1)

y = np.arange(len(summary))
h = 0.36
ax_a1.barh(y + h / 2, summary["d_sec"], height=h, color=C_UP, alpha=0.88, label="Disease sections")
ax_a1.barh(y - h / 2, summary["h_sec"], height=h, color=C_DN, alpha=0.82, label="Matched healthy organ")
for i, r in summary.iterrows():
    ax_a1.text(r["d_sec"] + 6, i + h / 2, f"{int(r['d_sec'])} ({int(r['d_studies'])} st)", va="center", ha="left", fontsize=6.1, color=INK)
    ax_a1.text(r["h_sec"] + 6, i - h / 2, f"{int(r['h_sec'])} ({int(r['h_studies'])} st)", va="center", ha="left", fontsize=6.1, color=MUT)
ax_a1.set_yticks(y)
ax_a1.set_yticklabels(summary["label"], fontsize=7.5, fontweight="bold", color=INK)
ax_a1.set_xlim(0, 540)
ax_a1.set_xlabel("LR-scored HSA sections (studies)", fontsize=7.5, color=INK)
ax_a1.set_title("HSA disease vs healthy coverage", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=6)
ax_a1.legend(loc="lower right", frameon=False, fontsize=6.5)
ax_a1.spines["top"].set_visible(False); ax_a1.spines["right"].set_visible(False)
ax_a1.grid(axis="x", color=GRID, lw=0.6); ax_a1.set_axisbelow(True)

ax_a2.barh(y, summary["n_gwas_genes"], height=0.62, color="#D5DCE8", label="GWAS CCC genes")
ax_a2.barh(y, summary["n_coloc_genes"], height=0.62, color=C_TEAL, alpha=0.88, label="QTL coloc (H4 ≥ 0.5)")
ax_a2.barh(y, summary["n_ag2_genes"], height=0.62, color=C_PURP, alpha=0.95, label="AlphaGenome 2 reg. driver")
for i, r in summary.iterrows():
    ax_a2.text(r["n_gwas_genes"] + 4, i, f"{int(r['n_gwas_genes'])} / {int(r['n_coloc_genes'])} / {int(r['n_ag2_genes'])}",
               va="center", ha="left", fontsize=6.2, color=INK)
ax_a2.tick_params(axis="y", left=False, labelleft=False)
ax_a2.set_xlim(0, 275)
ax_a2.set_xlabel("CellPhoneDB CCC genes (GWAS / coloc / AG2)", fontsize=7.5, color=INK)
ax_a2.set_title("Genetic driver funnel (Open Targets + AlphaGenome 2)", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=6)
ax_a2.legend(loc="lower right", frameon=False, fontsize=6.4)
ax_a2.spines["top"].set_visible(False); ax_a2.spines["right"].set_visible(False)
ax_a2.grid(axis="x", color=GRID, lw=0.6); ax_a2.set_axisbelow(True)
ax_a1.text(-0.42, 1.07, "a", transform=ax_a1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Panel b: AG2 Enrichment Ladder (left) + AG2 Chromatin vs scRNA/RNA LFC (right) ──
b_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.28, subplot_spec=top_gs[1])
ax_b1 = fig.add_subplot(b_gs[0])
ax_b2 = fig.add_subplot(b_gs[1])

def _pstars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "NS"

xs = np.arange(len(tiers_any))
vals = [t[1] for t in tiers_any]
cols = [t[5] for t in tiers_any]
ax_b1.bar(xs, vals, width=0.62, color=cols, edgecolor=INK, linewidth=0.55)
ax_b1.axhline(vals[0], color=MUT, ls="--", lw=0.8, zorder=0)
for xi, (lab, pct, or_, p, n, _) in enumerate(tiers_any):
    if xi == 0:
        ax_b1.text(xi, pct + 1.0, f"{pct:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=5.9, color=MUT)
    else:
        st = _pstars(p)
        ax_b1.text(xi, pct + 1.0, f"{pct:.1f}%\nOR={or_:.2f}{st}\n(n={n:,})",
                   ha="center", va="bottom", fontsize=5.8, fontweight="bold" if p < 0.05 else "normal", color=INK)
ax_b1.set_xticks(xs)
ax_b1.set_xticklabels([t[0] for t in tiers_any], fontsize=6.2, color=INK)
ax_b1.set_ylim(0, 48)
ax_b1.set_ylabel("Spatially rewired pairs (%)\n(FDR < 0.05, matched disease)", fontsize=7.4, color=INK)
ax_b1.set_title("AlphaGenome 2 enrichment for rewiring", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=6)
ax_b1.spines["top"].set_visible(False); ax_b1.spines["right"].set_visible(False)
ax_b1.grid(axis="y", color=GRID, lw=0.6); ax_b1.set_axisbelow(True)

# Right of Panel b: AG2 chromatin vs |AG2 scRNA/RNA LFC| scatter across all 300 variants (SNVs + indels)
bg_v = ag2[~ag2["is_rewired"]]
rw_v = ag2[ag2["is_rewired"]]
ax_b2.scatter(bg_v["ag2_chrom_max"], bg_v["ag2_expr_abs_max"], s=14, color="#C8CDD8", alpha=0.65, linewidths=0, label="Not rewired")
rw_snv = rw_v[~rw_v["is_indel"]]
rw_ind = rw_v[rw_v["is_indel"]]
ax_b2.scatter(rw_snv["ag2_chrom_max"], rw_snv["ag2_expr_abs_max"], s=28, color=C_PURP, alpha=0.88, edgecolor="white", lw=0.4, label="Rewired (SNV)")
ax_b2.scatter(rw_ind["ag2_chrom_max"], rw_ind["ag2_expr_abs_max"], s=42, marker="D", color=C_UP, alpha=0.92, edgecolor="white", lw=0.4, label="Rewired (Indel)")

ax_b2.axvline(0.10, color=MUT, ls="--", lw=0.75)
ax_b2.axhline(0.015, color=MUT, ls="--", lw=0.75)

# Clean non-overlapping callouts for top AG2 rewired drivers
ANNOTS = [
    ("IBD",                "TNFSF11", (0.39, 0.136), (-36, -6)),
    ("IBD",                "CCL21",   (0.203, 0.077), (6, 4)),
    ("Breast_cancer",      "TNFSF10", (0.072, 0.083), (6, 3)),
    ("IBD",                "CCR1",    (0.052, 0.073), (6, -6)),
    ("Alzheimers_disease", "ITGB3",   (0.134, 0.067), (6, -3)),
    ("IBD",                "TNFSF15", (0.130, 0.034), (6, 3)),
    ("Breast_cancer",      "NTN4",    (0.300, 0.013), (-16, 8)),
    ("Breast_cancer",      "DLL1",    (0.280, 0.002), (-18, 9)),
    ("Colorectal_cancer",  "ITGA1",   (0.200, 0.002), (-6, 10)),
    ("Colorectal_cancer",  "EDN1",    (0.070, 0.030), (6, -2)),
]
for dis, gene, _, (dx, dy) in ANNOTS:
    sub = rw_v[(rw_v["disease"] == dis) & (rw_v["gene"] == gene)]
    if len(sub):
        r0 = sub.iloc[0]
        lbl = f"{gene}*" if r0["is_indel"] else gene
        ax_b2.annotate(
            lbl, xy=(r0["ag2_chrom_max"], r0["ag2_expr_abs_max"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=6.0, fontweight="bold", color=C_UP if r0["is_indel"] else INK,
            arrowprops=dict(arrowstyle="-", color="#999", lw=0.45) if abs(dx) > 10 or abs(dy) > 7 else None,
        )

ax_b2.set_xlim(-0.015, 0.43)
ax_b2.set_ylim(-0.008, 0.155)
ax_b2.set_xlabel("AlphaGenome 2 organ chromatin (max DNASE / scATAC)", fontsize=7.2, color=INK)
ax_b2.set_ylabel("AlphaGenome 2 target gene |LFC|\n(scRNA-seq / bulk RNA-seq)", fontsize=7.2, color=INK)
ax_b2.set_title("AG2 organ-conditioned effects (300 variants)", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=6)
ax_b2.legend(loc="upper right", frameon=False, fontsize=6.0, handletextpad=0.3)
ax_b2.spines["top"].set_visible(False); ax_b2.spines["right"].set_visible(False)
ax_b2.grid(color=GRID, lw=0.5); ax_b2.set_axisbelow(True)
ax_b1.text(-0.28, 1.07, "b", transform=ax_b1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Bottom row: Panel c (left, flagship AG2 circuits) + Panel d (right, ITGA1 spatial switch) ──
bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.28, 1.0], wspace=0.20, subplot_spec=outer[1])

# ── Panel c: Flagship AlphaGenome 2-Prioritised Spatially Rewired CCC Circuits ──
ax_c = fig.add_subplot(bot_gs[0])
n_c = len(cdf)
yc = np.arange(n_c)[::-1]
dz_clip = np.clip(cdf["delta_z"].values, -40, 30)

ax_c.axvline(0, color=INK, lw=0.85, zorder=2)
for i, (_, r) in enumerate(cdf.iterrows()):
    yi = yc[i]
    dz = float(r["delta_z"])
    dzc = float(dz_clip[i])
    col = C_UP if dz > 0 else C_DN
    ax_c.axhline(yi, color="#F3F4F7", lw=0.65, zorder=0)
    ax_c.plot([0, dzc], [yi, yi], color=col, lw=2.4, alpha=0.88, zorder=3)
    ax_c.scatter([dzc], [yi], s=34, color=col, edgecolor="white", linewidth=0.5, zorder=4)

    d_lab, d_col = DIS_META[r["disease"]]
    ga, gb, drv = r["gene_a"], r["gene_b"], r["drv_gene"]
    vstr = str(r["drv_avi_variant"])
    ref_a, alt_a = vstr.split(":")[2].split(">")
    is_ind = (len(ref_a) != 1 or len(alt_a) != 1)

    ax_c.text(-43.0, yi, f"{ga}→{gb}", ha="right", va="center", fontsize=6.4, fontweight="bold", color=INK)
    ax_c.text(-77.5, yi, d_lab, ha="right", va="center", fontsize=6.1, fontweight="bold", color=d_col)

    drv_lbl = f"{drv}*" if is_ind else drv
    ax_c.text(31.5, yi, drv_lbl, ha="left", va="center", fontsize=6.3, fontweight="bold",
              color=C_UP if is_ind else C_PURP)

    # AG2 Organ Chromatin bar (x=45..58, scale 0..0.40 -> 0..12)
    chrom_v = float(r["drv_ag2_chrom_max"]) if pd.notna(r["drv_ag2_chrom_max"]) else 0.0
    expr_v = float(r["drv_ag2_expr_abs_max"]) if pd.notna(r["drv_ag2_expr_abs_max"]) else 0.0
    ax_c.barh(yi, min(chrom_v, 0.40) * 30.0, left=45.0, height=0.48,
              color=C_PURP if chrom_v >= 0.10 else "#C4BCD4", alpha=0.92, zorder=3)
    ax_c.text(45.0 + min(chrom_v, 0.40) * 30.0 + 0.9, yi, f"{chrom_v:.2f}", ha="left", va="center",
              fontsize=5.8, fontweight="bold" if chrom_v >= 0.10 else "normal", color=INK if chrom_v >= 0.10 else MUT)

    # AG2 |scRNA/RNA LFC| text badge
    e_col = C_UP if expr_v >= 0.02 else (INK if expr_v >= 0.01 else MUT)
    ax_c.text(65.5, yi, f"{expr_v:.3f}", ha="left", va="center", fontsize=5.9,
              fontweight="bold" if expr_v >= 0.01 else "normal", color=e_col)

    # QTL coloc H4 badge
    h4 = r["drv_top_coloc_h4"]
    qtype = str(r["drv_top_coloc_type"]) if pd.notna(r["drv_top_coloc_type"]) else ""
    if pd.notna(h4) and str(h4) != "":
        qshort = {"eqtl": "eQTL", "pqtl": "pQTL", "sqtl": "sQTL", "sceqtl": "sc-eQTL"}.get(qtype, qtype)
        ax_c.text(76.5, yi, f"{qshort} ({float(h4):.2f})", ha="left", va="center", fontsize=5.8, color=C_TEAL, fontweight="bold")
    else:
        ax_c.text(76.5, yi, "GWAS L2G", ha="left", va="center", fontsize=5.7, color=MUT)

    ax_c.text(97.0, yi, f"{int(r['n_studies_D'])}/{int(r['n_studies_H'])}", ha="left", va="center", fontsize=5.8, color=MUT)

hy = n_c - 0.1
ax_c.text(-77.5, hy, "Disease", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)
ax_c.text(-43.0, hy, "CCC pair", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)
ax_c.text(-5.0,  hy, "SpatialDM Δz (D − H)", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)
ax_c.text(31.5,  hy, "Driver", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_PURP)
ax_c.text(45.0,  hy, "AG2 Chrom.", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_PURP)
ax_c.text(65.5,  hy, "|LFC|", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_UP)
ax_c.text(76.5,  hy, "QTL coloc (H4)", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_TEAL)
ax_c.text(97.0,  hy, "Studies", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)

ax_c.set_xlim(-106, 108)
ax_c.set_ylim(-0.8, n_c + 0.35)
ax_c.set_xticks([-40, -20, 0, 20, 30])
ax_c.set_xticklabels(["−40", "−20", "0", "+20", "+30"], fontsize=6.8)
ax_c.set_yticks([])
ax_c.set_xlabel("Median SpatialDM Δz (Disease − Matched Healthy; all FDR < 0.05; * = indel scored by AlphaGenome 2)", fontsize=7.1, color=INK)
ax_c.set_title("Flagship AlphaGenome 2-prioritised, spatially rewired CCC circuits across 7 diseases",
               fontsize=8.5, fontweight="bold", color=INK, loc="left", pad=10)
ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False); ax_c.spines["left"].set_visible(False)
ax_c.text(-0.08, 1.04, "c", transform=ax_c.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Panel d: Spatial Tissue Switch on Genetic Driver ITGA1 (GSE280313 Visium HD) ──
d_gs = gridspec.GridSpecFromSubplotSpec(2, 2, height_ratios=[1.15, 0.85], width_ratios=[1.0, 1.0],
                                        hspace=0.34, wspace=0.14, subplot_spec=bot_gs[1])
ax_d1 = fig.add_subplot(d_gs[0, 0])
ax_d2 = fig.add_subplot(d_gs[0, 1])
ax_d3 = fig.add_subplot(d_gs[1, :])

def _plot_switch_map(ax, xy, gdict, title_str, subtitle_str):
    ax.scatter(xy[:, 0], xy[:, 1], s=0.35, color="#E4E7EE", alpha=0.55, rasterized=True, linewidths=0)
    m_itg = gdict["ITGA1"] > 0
    ax.scatter(xy[m_itg, 0], xy[m_itg, 1], s=1.2, color=C_PURP, alpha=0.35, rasterized=True, linewidths=0)
    m_15 = gdict["COL15A1"] > 0
    ax.scatter(xy[m_15, 0], xy[m_15, 1], s=2.2, color=C_DN, alpha=0.72, rasterized=True, linewidths=0)
    m_10 = gdict["COL10A1"] > 0
    ax.scatter(xy[m_10, 0], xy[m_10, 1], s=2.6, color=C_UP, alpha=0.82, rasterized=True, linewidths=0)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
    ax.set_title(title_str, fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=4)
    ax.text(0.02, 0.03, subtitle_str, transform=ax.transAxes, fontsize=6.1, color=INK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D0D4DD", alpha=0.9))

_plot_switch_map(ax_d1, h_xy, h_g, "Healthy colon (Visium HD)", "GSE280313 GSM8594562\nCOL15A1→ITGA1 dominant")
_plot_switch_map(ax_d2, d_xy, d_g, "Colorectal cancer (Visium HD)", "GSE280313 GSM8594561\nCOL10A1→ITGA1 z = +150.3")

leg_d = [
    Line2D([], [], ls="", marker="o", color=C_DN, markersize=4.5, label="COL15A1 (homeostatic)"),
    Line2D([], [], ls="", marker="o", color=C_UP, markersize=4.5, label="COL10A1 (tumour stroma)"),
    Line2D([], [], ls="", marker="o", color=C_PURP, markersize=4.5, label="ITGA1 (AG2 colon driver)"),
]
ax_d1.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(-0.06, 1.13), ncol=3,
             frameon=False, fontsize=6.3, handletextpad=0.3, columnspacing=0.8)
ax_d1.text(-0.14, 1.24, "d", transform=ax_d1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

# Bottom of Panel d: Multi-study SpatialDM z boxplot (ZERO STRIPES!)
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
    patch.set_facecolor(col); patch.set_edgecolor(INK); patch.set_linewidth(0.75); patch.set_alpha(0.88)

rng = np.random.default_rng(7)
for pos, vals in zip(positions, box_data):
    vclip = np.clip(vals, -25, 180)
    ax_d3.scatter(pos + rng.uniform(-0.14, 0.14, size=len(vclip)), vclip, s=7, color=INK, alpha=0.28, linewidths=0, zorder=4)

ax_d3.axhline(0, color=MUT, ls="--", lw=0.75)
ax_d3.set_xticks([0.36, 2.26])
ax_d3.set_xticklabels([
    "COL15A1 → ITGA1\n" + r"($\Delta z = -35.8$, FDR = 0.037, 26/14 st)",
    "COL10A1 → ITGA1\n" + r"($\Delta z = +20.2$, FDR = $3.9\times 10^{-6}$, 25/8 st)",
], fontsize=6.8, fontweight="bold", color=INK)
ax_d3.set_ylim(-25, 185)
ax_d3.set_ylabel("Section SpatialDM z", fontsize=7.4, color=INK)
ax_d3.set_title("ITGA1 (rs830888, AG2 colon DNASE = 0.20, eQTL H4 = 0.97) ligand switch",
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
print(f"Saved AlphaGenome 2 FIG3.{{png,pdf,svg}} -> {OUT_DIR}")
