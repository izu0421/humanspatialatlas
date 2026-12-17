#!/usr/bin/env python3
"""Build Main Figure 3 (FIG3) and Extended Data Figure (EDF_DISEASE_COVERAGE)
for HSA-cell-contextualised AlphaGenome 2 + Human Genetics Disease CCC.

Main Figure 3 (FIG3):
  a. Genetic & AlphaGenome 2 regulatory evidence enriches for spatially rewired disease CCC.
  b. Contextualising AlphaGenome 2 on Disease vs Healthy HSA cells reveals disease-state-
     amplified genetic drivers (chromatin & expression shift in actual HSA cells).
  c. Flagship HSA-contextualised AlphaGenome 2 disease-driver CCC circuits across 7 diseases
     (SpatialDM delta-z, Disease vs Healthy AG2 context dumbbell, QTL coloc H4, studies).
  d. Spatial tissue switch on genetic driver ITGA1 (rs830888, eQTL H4 = 0.97) in matched
     Visium HD healthy colon vs colorectal cancer (GSE280313).

Extended Data Figure (EDF_DISEASE_COVERAGE):
  a. HSA disease vs matched healthy organ coverage across the 8 GWAS-rich cohorts.
  b. Genetic driver funnel (Open Targets GWAS -> QTL coloc -> HSA-contextualised AG2).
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
ctx = pd.read_csv(GDIR / "disease_ccc_gwas_ag2_hsa_contextualised.csv")
ag2_org = pd.read_csv(GDIR / "disease_ccc_gwas_ag2_scored.csv")
rew = pd.read_parquet(BENCH / "gwas_disease_ccc_rewiring.parquet")
hits = pd.read_csv(GDIR / "ag2_ctx_driver_ccc_rewired_hits.csv")

for c in ["ag2_dis_expr_abs", "ag2_hlth_expr_abs", "ag2_dis_chrom_abs", "ag2_hlth_chrom_abs",
          "ag2_delta_expr_abs", "ag2_delta_chrom_abs", "ag2_dis_splice"]:
    ctx[c] = pd.to_numeric(ctx[c], errors="coerce")
for c in ["ag2_dnase_max", "ag2_scatac_max"]:
    ag2_org[c] = pd.to_numeric(ag2_org[c], errors="coerce")
ag2_org["ag2_org_chrom"] = np.nanmax(np.vstack([ag2_org["ag2_dnase_max"].fillna(0), ag2_org["ag2_scatac_max"].fillna(0)]), axis=0)

ctx["ctx_reg"] = (ctx["ag2_dis_expr_abs"] >= 0.015) | (ctx["ag2_dis_chrom_abs"] >= 0.10) | (ctx["ag2_dis_splice"].fillna(0) >= 0.05)
ctx["is_indel"] = ctx["avi_variant"].apply(lambda s: len(str(s).split(":")[2].split(">")[0]) != 1 or len(str(s).split(":")[2].split(">")[1]) != 1)
sig_gene_set = set(zip(hits["disease"], hits["drv_gene"]))
ctx["is_rewired"] = [(d, g) in sig_gene_set for d, g in zip(ctx["disease"], ctx["gene"])]

# ── 1. Build Extended Data Figure: EDF_DISEASE_COVERAGE (moved old Panel a) ──
g_cnt = g_targets.groupby("disease")["gene"].nunique().rename("n_gwas_genes")
c_cnt = ctx[ctx["n_coloc_qtl"] > 0].groupby("disease")["gene"].nunique().rename("n_coloc_genes")
a_cnt = ctx[ctx["ctx_reg"]].groupby("disease")["gene"].nunique().rename("n_ag2_genes")
sum_df = summary.set_index("disease").join([g_cnt, c_cnt, a_cnt]).fillna(0).reset_index()
for col in ["n_gwas_genes", "n_coloc_genes", "n_ag2_genes"]:
    sum_df[col] = sum_df[col].astype(int)
sum_df["label"] = sum_df["disease"].map(lambda d: DIS_META[d][0])
sum_df = sum_df.sort_values("n_gwas_genes", ascending=True).reset_index(drop=True)

fig_edf = plt.figure(figsize=(11.8, 4.8), dpi=300)
gs_e = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.05], wspace=0.14, left=0.14, right=0.97, top=0.86, bottom=0.14)
ax_e1 = fig_edf.add_subplot(gs_e[0])
ax_e2 = fig_edf.add_subplot(gs_e[1], sharey=ax_e1)

y = np.arange(len(sum_df))
h = 0.36
ax_e1.barh(y + h / 2, sum_df["d_sec"], height=h, color=C_UP, alpha=0.88, label="Disease sections")
ax_e1.barh(y - h / 2, sum_df["h_sec"], height=h, color=C_DN, alpha=0.82, label="Matched healthy organ")
for i, r in sum_df.iterrows():
    ax_e1.text(r["d_sec"] + 6, i + h / 2, f"{int(r['d_sec'])} ({int(r['d_studies'])} st)", va="center", ha="left", fontsize=6.6, color=INK)
    ax_e1.text(r["h_sec"] + 6, i - h / 2, f"{int(r['h_sec'])} ({int(r['h_studies'])} st)", va="center", ha="left", fontsize=6.6, color=MUT)
ax_e1.set_yticks(y)
ax_e1.set_yticklabels(sum_df["label"], fontsize=8.0, fontweight="bold", color=INK)
ax_e1.set_xlim(0, 540)
ax_e1.set_xlabel("LR-scored HSA sections (independent studies)", fontsize=8.0, color=INK)
ax_e1.set_title("HSA disease vs matched healthy organ coverage", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=8)
ax_e1.legend(loc="lower right", frameon=False, fontsize=7.0)
ax_e1.spines["top"].set_visible(False); ax_e1.spines["right"].set_visible(False)
ax_e1.grid(axis="x", color=GRID, lw=0.6); ax_e1.set_axisbelow(True)
ax_e1.text(-0.28, 1.07, "a", transform=ax_e1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

ax_e2.barh(y, sum_df["n_gwas_genes"], height=0.62, color="#D5DCE8", label="GWAS CCC genes")
ax_e2.barh(y, sum_df["n_coloc_genes"], height=0.62, color=C_TEAL, alpha=0.88, label="QTL coloc (H4 ≥ 0.5)")
ax_e2.barh(y, sum_df["n_ag2_genes"], height=0.62, color=C_PURP, alpha=0.95, label="HSA-contextualised AG2 driver")
for i, r in sum_df.iterrows():
    ax_e2.text(r["n_gwas_genes"] + 4, i, f"{int(r['n_gwas_genes'])} / {int(r['n_coloc_genes'])} / {int(r['n_ag2_genes'])}",
               va="center", ha="left", fontsize=6.7, color=INK)
ax_e2.tick_params(axis="y", left=False, labelleft=False)
ax_e2.set_xlim(0, 275)
ax_e2.set_xlabel("CellPhoneDB CCC genes (GWAS / QTL coloc / HSA-AG2)", fontsize=8.0, color=INK)
ax_e2.set_title("Genetic driver funnel (Open Targets + HSA-contextualised AG2)", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=8)
ax_e2.legend(loc="lower right", frameon=False, fontsize=6.8)
ax_e2.spines["top"].set_visible(False); ax_e2.spines["right"].set_visible(False)
ax_e2.grid(axis="x", color=GRID, lw=0.6); ax_e2.set_axisbelow(True)
ax_e2.text(-0.06, 1.07, "b", transform=ax_e2.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left", color=INK)

for ext in ("png", "pdf", "svg"):
    fig_edf.savefig(OUT_DIR / f"EDF_DISEASE_COVERAGE.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig_edf)
print(f"Saved EDF_DISEASE_COVERAGE.{{png,pdf,svg}} -> {OUT_DIR}")

# ── 2. Build Main Figure 3 (4 crisp, spacious, clearly labelled panels a–d) ──
def _has(df, lut):
    return np.array([(d, a) in lut or (d, b) in lut for d, a, b in zip(df["disease"], df["gene_a"], df["gene_b"])])

all_gwas_set = set(zip(g_targets["disease"], g_targets["gene"]))
coloc_set = set(zip(ctx[ctx["n_coloc_qtl"] > 0]["disease"], ctx[ctx["n_coloc_qtl"] > 0]["gene"]))
ctx_chr_set = set(zip(ctx[ctx["ag2_dis_chrom_abs"] >= 0.10]["disease"], ctx[ctx["ag2_dis_chrom_abs"] >= 0.10]["gene"]))
org_chr_set = set(zip(ag2_org[ag2_org["ag2_org_chrom"] >= 0.10]["disease"], ag2_org[ag2_org["ag2_org_chrom"] >= 0.10]["gene"]))

rew["is_gwas"] = _has(rew, all_gwas_set)
rew["is_coloc"] = _has(rew, coloc_set)
rew["is_ctx_chr"] = _has(rew, ctx_chr_set)
rew["is_org_chr"] = _has(rew, org_chr_set)
rew["sig_any"] = rew["fdr"] < 0.05

def _enrich(mask):
    g1 = rew[mask]; g0 = rew[~mask]
    a = int(g1["sig_any"].sum()); b = len(g1) - a
    c = int(g0["sig_any"].sum()); d = len(g0) - c
    or_, p = fisher_exact([[a, b], [c, d]])
    return 100.0 * a / max(1, len(g1)), or_, p, len(g1)

bg_any = 100.0 * rew.loc[~rew["is_gwas"], "sig_any"].mean()
tiers = [
    ("Non-GWAS\nbackground", bg_any, 1.0, 1.0, int((~rew["is_gwas"]).sum()), C_BG),
    ("GWAS\nCCC genes", *_enrich(rew["is_gwas"]), "#9AA6C0"),
    ("GWAS +\nQTL coloc", *_enrich(rew["is_coloc"]), C_TEAL),
    ("GWAS +\nHSA-AG2 cell", *_enrich(rew["is_ctx_chr"]), "#9A74C4"),
    ("GWAS +\nAG2 organ", *_enrich(rew["is_org_chr"]), C_PURP),
]

# Curated 19 flagship HSA-contextualised AG2 circuits for panel c (with matched HSA organ for Sender->Receiver)
CURATED = [
    ("Alzheimers_disease", "brain",           "ITGB3",    "ADGRA2",    "ITGB3"),
    ("Alzheimers_disease", "brain",           "APP",      "SORL1",     "SORL1"),
    ("Alzheimers_disease", "brain",           "APOE",     "TREM2",     "APOE"),
    ("Alzheimers_disease", "brain",           "EREG",     "EGFR",      "EGFR"),
    ("IBD",                "large_intestine", "TNFSF11",  "TNFRSF11A", "TNFSF11"),
    ("IBD",                "large_intestine", "PDGFB",    "PDGFRA",    "PDGFB"),
    ("IBD",                "large_intestine", "CCL21",    "ACKR4",     "CCL21"),
    ("IBD",                "large_intestine", "CCL14",    "CCR1",      "CCR1"),
    ("IBD",                "large_intestine", "F11R",     "ITGAL",     "ITGAL"),
    ("Colorectal_cancer",  "large_intestine", "COL10A1",  "ITGA1",     "ITGA1"),
    ("Colorectal_cancer",  "large_intestine", "COL15A1",  "ITGA1",     "ITGA1"),
    ("Colorectal_cancer",  "large_intestine", "PTGES2",   "PTGER4",    "PTGER4"),
    ("Breast_cancer",      "breast",          "PTHLH",    "PTH1R",     "PTHLH"),
    ("Breast_cancer",      "breast",          "CD34",     "SELP",      "CD34"),
    ("Breast_cancer",      "breast",          "TNFSF10",  "TNFRSF10B", "TNFSF10"),
    ("Breast_cancer",      "breast",          "NTN4",     "NTRK2",     "NTN4"),
    ("Lung_cancer",        "lung",            "NRG1",     "ERBB3",     "NRG1"),
    ("IPF_ILD",            "lung",            "NRXN3",    "ADGRL1",    "NRXN3"),
    ("Dermatitis",         "skin",            "CCL19",    "CCR7",      "CCR7"),
]

# Load organ-specific Sender -> Receiver cell types from lr_catalogue/tables/by_organ/
BDIR = Path("/data/yzy21/yy/space_agent/hsa/lr_catalogue/tables/by_organ")
_org_ct_cache = {}
def _short_ct(s: str, organ: str) -> str:
    t = str(s).strip().lower()
    if organ == "brain" and t == "macrophage":
        return "Microglia"
    return {
        "epithelial cell": "Epithelial",
        "endothelial cell": "Endothelial",
        "fibroblast": "Fibroblast",
        "macrophage": "Macrophage",
        "t cell": "T cell",
        "b cell": "B cell",
        "neuron": "Neuron",
        "astrocyte": "Astrocyte",
        "progenitor": "Progenitor",
        "nk/ilc": "NK/ILC",
    }.get(t, str(s).strip().capitalize())

c_rows = []
for dis, org, ga, gb, drv in CURATED:
    sub = hits[(hits["disease"] == dis) & (hits["gene_a"] == ga) & (hits["gene_b"] == gb) & (hits["drv_gene"] == drv)]
    if len(sub):
        row = sub.iloc[0].copy()
        if org not in _org_ct_cache:
            odf = pd.read_csv(BDIR / f"{org}.csv.gz")
            odf["pair"] = odf["hsa_gene_a"] + "|" + odf["hsa_gene_b"]
            _org_ct_cache[org] = odf.drop_duplicates("pair").set_index("pair")
        odf = _org_ct_cache[org]
        pr = f"{ga}|{gb}"
        if pr in odf.index:
            row["ct_sender"] = _short_ct(odf.loc[pr, "hsa_ct_a_mode"], org)
            row["ct_receiver"] = _short_ct(odf.loc[pr, "hsa_ct_b_mode"], org)
        else:
            row["ct_sender"] = _short_ct(row.get("hsa_ct_a_mode", ""), org)
            row["ct_receiver"] = _short_ct(row.get("hsa_ct_b_mode", ""), org)
        c_rows.append(row)
cdf = pd.DataFrame(c_rows).reset_index(drop=True)
print(f"Matched {len(cdf)}/{len(CURATED)} HSA-contextualised AG2 flagship circuits for panel c.")

# Load Visium HD spatial sections for Panel d
H_PATH = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE280313_GSM8594562_2c9fa0fc.h5ad")
D_PATH = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE280313_GSM8594561_5789adfa.h5ad")

def _load_spatial_genes(path: Path, genes: list[str], max_pts: int = 35000):
    adata = ad.read_h5ad(path, backed="r")
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=float)
    vnames = pd.Index(adata.var_names.astype(str))
    out = {}
    for g in genes:
        if g in vnames:
            vec = adata.X[:, vnames.get_loc(g)]
            out[g] = vec.toarray().ravel() if hasattr(vec, "toarray") else np.asarray(vec).ravel()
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

# ── Assemble clean 2x2 Main Figure 3 ──────────────────────────────────────
fig = plt.figure(figsize=(15.4, 12.2), dpi=300)
outer = gridspec.GridSpec(2, 1, height_ratios=[0.96, 1.44], hspace=0.30, figure=fig,
                          left=0.06, right=0.985, top=0.94, bottom=0.05)

# Top row: Panel a (left, Enrichment) + Panel b (right, HSA-Contextualised AG2 Disease vs Healthy)
top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.0, 1.15], wspace=0.25, subplot_spec=outer[0])

# ── Panel a: Genetic & AlphaGenome 2 Enrichment Ladder ────────────────────
ax_a = fig.add_subplot(top_gs[0])
def _pstars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "NS"

xs = np.arange(len(tiers))
vals = [t[1] for t in tiers]
cols = [t[5] for t in tiers]
ax_a.bar(xs, vals, width=0.58, color=cols, edgecolor=INK, linewidth=0.6)
ax_a.axhline(vals[0], color=MUT, ls="--", lw=0.85, zorder=0)
for xi, (lab, pct, or_, p, n, _) in enumerate(tiers):
    if xi == 0:
        ax_a.text(xi, pct + 1.0, f"{pct:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=6.6, color=MUT)
    else:
        st = _pstars(p)
        ax_a.text(xi, pct + 1.0, f"{pct:.1f}%\nOR = {or_:.2f} {st}\n(n={n:,})",
                  ha="center", va="bottom", fontsize=6.4, fontweight="bold" if p < 0.05 else "normal", color=INK)
ax_a.set_xticks(xs)
ax_a.set_xticklabels([t[0] for t in tiers], fontsize=7.2, color=INK)
ax_a.set_ylim(0, 48)
ax_a.set_ylabel("Pairs with significant SpatialDM Δz (%)\n(disease vs healthy, FDR < 0.05)", fontsize=8.0, color=INK)
ax_a.set_title("Genetics + AlphaGenome 2 enrich for disease SpatialDM z differences",
               fontsize=9.0, fontweight="bold", color=INK, loc="left", pad=8)
ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)
ax_a.grid(axis="y", color=GRID, lw=0.6); ax_a.set_axisbelow(True)
ax_a.text(-0.12, 1.07, "a", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Panel b: HSA-Cell-Contextualised AlphaGenome 2 (Disease vs Healthy HSA cells) ──
ax_b = fig.add_subplot(top_gs[1])
ax_b.plot([0, 0.46], [0, 0.46], color=MUT, ls="--", lw=0.9, zorder=1)
ax_b.fill_between([0, 0.46], [0, 0.46], [0.46, 0.46], color="#FBF3F2", alpha=0.55, zorder=0)
ax_b.fill_between([0, 0.46], [0, 0], [0, 0.46], color="#F2F6FB", alpha=0.45, zorder=0)

bg_c = ctx[~ctx["is_rewired"]]
rw_c = ctx[ctx["is_rewired"]]
rw_snv = rw_c[~rw_c["is_indel"]]
rw_ind = rw_c[rw_c["is_indel"]]

ax_b.scatter(bg_c["ag2_hlth_chrom_abs"], bg_c["ag2_dis_chrom_abs"], s=16, color="#C5CBD6", alpha=0.65, linewidths=0, label="No SpatialDM Δz (NS)")
ax_b.scatter(rw_snv["ag2_hlth_chrom_abs"], rw_snv["ag2_dis_chrom_abs"], s=34, color=C_PURP, alpha=0.9, edgecolor="white", lw=0.45, label="Significant SpatialDM Δz (SNV)")
ax_b.scatter(rw_ind["ag2_hlth_chrom_abs"], rw_ind["ag2_dis_chrom_abs"], s=48, marker="D", color=C_UP, alpha=0.95, edgecolor="white", lw=0.45, label="Significant SpatialDM Δz (Indel *)")

# Annotate standout disease-context-amplified (and healthy-dominant) rewired drivers
CALLOUTS = [
    ("Breast_cancer",     "CD34",    (-38, 6)),
    ("Breast_cancer",     "PTHLH",   (-46, 8)),
    ("Lung_cancer",       "NRG1",    (-38, 12)),
    ("IBD",               "PDGFB",   (-36, 12)),
    ("IBD",               "TNFSF11", (-50, -10)),
    ("IBD",               "CCL21",   (8, 6)),
    ("IBD",               "CCR1",    (-36, -12)),
    ("Colorectal_cancer", "PTGER4",  (-42, 6)),
    ("Colorectal_cancer", "ITGA1",   (8, -10)),
    ("Breast_cancer",     "NTN4",    (-32, -16)),
]
for dis, gene, (dx, dy) in CALLOUTS:
    sub = rw_c[(rw_c["disease"] == dis) & (rw_c["gene"] == gene)]
    if len(sub):
        r0 = sub.iloc[0]
        lbl = f"{gene}*" if r0["is_indel"] else gene
        ax_b.annotate(
            lbl, xy=(r0["ag2_hlth_chrom_abs"], r0["ag2_dis_chrom_abs"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=6.8, fontweight="bold", color=C_UP if r0["is_indel"] else INK,
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.55),
        )

ax_b.text(0.02, 0.43, "Amplified in Disease HSA cells\n(58.5% of SpatialDM Δz drivers)", fontsize=7.0, fontweight="bold", color=C_UP, va="top")
ax_b.text(0.44, 0.03, "Stronger in Healthy HSA cells\n(homeostatic loss in disease)", fontsize=7.0, fontweight="bold", color=C_DN, ha="right", va="bottom")
ax_b.set_xlim(-0.01, 0.46)
ax_b.set_ylim(-0.01, 0.46)
ax_b.set_xlabel("AlphaGenome 2 chromatin impact in Matched Healthy HSA cells", fontsize=7.9, color=INK)
ax_b.set_ylabel("AlphaGenome 2 chromatin impact in\nDisease HSA cells (cell_conditioning)", fontsize=7.9, color=INK)
ax_b.set_title("Contextualising AlphaGenome 2 on Disease vs Healthy HSA cells",
               fontsize=9.0, fontweight="bold", color=INK, loc="left", pad=8)
ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=6.6)
ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
ax_b.grid(color=GRID, lw=0.5); ax_b.set_axisbelow(True)
ax_b.text(-0.11, 1.07, "b", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Bottom row: Panel c (left, flagship circuits with Sender->Receiver + D vs H dumbbell) + Panel d (ITGA1 switch) ──
bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.42, 0.94], wspace=0.18, subplot_spec=outer[1])

# ── Panel c: Flagship HSA-Contextualised AG2 Circuits ─────────────────────
ax_c = fig.add_subplot(bot_gs[0])
n_c = len(cdf)
yc = np.arange(n_c)[::-1]
dz_clip = np.clip(cdf["delta_z"].values, -40, 26)

ax_c.axvline(0, color=INK, lw=0.85, zorder=2)
# Baseline for AG2 D vs H dumbbell at x = 42..68 (mapping chrom 0..0.45 -> 42..67)
X_AG0, X_AG_SCALE = 42.0, 54.0
ax_c.axvline(X_AG0, color="#D0D4DD", lw=0.75, zorder=1)

for i, (_, r) in enumerate(cdf.iterrows()):
    yi = yc[i]
    dz = float(r["delta_z"])
    dzc = float(dz_clip[i])
    col = C_UP if dz > 0 else C_DN
    ax_c.axhline(yi, color="#F3F4F7", lw=0.65, zorder=0)
    ax_c.plot([0, dzc], [yi, yi], color=col, lw=2.3, alpha=0.88, zorder=3)
    ax_c.scatter([dzc], [yi], s=34, color=col, edgecolor="white", linewidth=0.5, zorder=4)

    d_lab, d_col = DIS_META[r["disease"]]
    ga, gb, drv = r["gene_a"], r["gene_b"], r["drv_gene"]
    vstr = str(r["drv_avi_variant"])
    ref_a, alt_a = vstr.split(":")[2].split(">")
    is_ind = (len(ref_a) != 1 or len(alt_a) != 1)
    ct_route = f"{r['ct_sender']} → {r['ct_receiver']}"

    ax_c.text(-42.5, yi, ct_route, ha="right", va="center", fontsize=6.0, color=MUT)
    ax_c.text(-84.5, yi, f"{ga}→{gb}", ha="right", va="center", fontsize=6.4, fontweight="bold", color=INK)
    ax_c.text(-123.5, yi, d_lab, ha="right", va="center", fontsize=6.1, fontweight="bold", color=d_col)
    ax_c.text(28.5, yi, f"{drv}*" if is_ind else drv, ha="left", va="center", fontsize=6.2, fontweight="bold",
              color=C_UP if is_ind else C_PURP)

    # Disease vs Healthy HSA-AG2 chromatin dumbbell
    ch_h = float(r["drv_ag2_hlth_chrom_abs"]) if pd.notna(r["drv_ag2_hlth_chrom_abs"]) else 0.0
    ch_d = float(r["drv_ag2_dis_chrom_abs"]) if pd.notna(r["drv_ag2_dis_chrom_abs"]) else 0.0
    xh = X_AG0 + min(ch_h, 0.45) * X_AG_SCALE
    xd = X_AG0 + min(ch_d, 0.45) * X_AG_SCALE
    seg_col = C_UP if ch_d >= ch_h else C_DN
    ax_c.plot([xh, xd], [yi, yi], color=seg_col, lw=1.7, alpha=0.85, zorder=3)
    ax_c.scatter([xh], [yi], s=20, color=C_DN, edgecolor="white", lw=0.4, zorder=4)
    ax_c.scatter([xd], [yi], s=28, color=C_UP, edgecolor="white", lw=0.4, zorder=5)

    # QTL coloc H4
    h4 = r["drv_top_coloc_h4"]
    qtype = str(r["drv_top_coloc_type"]) if pd.notna(r["drv_top_coloc_type"]) else ""
    if pd.notna(h4) and str(h4) != "":
        qshort = {"eqtl": "eQTL", "pqtl": "pQTL", "sqtl": "sQTL", "sceqtl": "sc-eQTL"}.get(qtype, qtype)
        ax_c.text(70.0, yi, f"{qshort} ({float(h4):.2f})", ha="left", va="center", fontsize=5.9, color=C_TEAL, fontweight="bold")
    else:
        ax_c.text(70.0, yi, "GWAS L2G", ha="left", va="center", fontsize=5.8, color=MUT)

    ax_c.text(94.5, yi, f"{int(r['n_studies_D'])}/{int(r['n_studies_H'])}", ha="left", va="center", fontsize=5.9, color=MUT)

hy = n_c - 0.1
ax_c.text(-123.5, hy, "Disease", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)
ax_c.text(-84.5,  hy, "CCC pair", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)
ax_c.text(-42.5,  hy, "Sender → Receiver", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)
ax_c.text(-6.0,   hy, "SpatialDM Δz", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)
ax_c.text(28.5,   hy, "Driver", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_PURP)
ax_c.text(54.0,   hy, "HSA-AG2 (H→D)", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK)
ax_c.text(70.0,   hy, "QTL coloc", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_TEAL)
ax_c.text(94.5,   hy, "Studies", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=MUT)

leg_c = [
    Line2D([], [], ls="", marker="o", color=C_DN, markersize=4.5, label="Healthy HSA cells"),
    Line2D([], [], ls="", marker="o", color=C_UP, markersize=5.0, label="Disease HSA cells"),
]
ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(0.66, -0.095), ncol=2, frameon=False, fontsize=6.2, handletextpad=0.3)

ax_c.set_xlim(-154, 107)
ax_c.set_ylim(-0.8, n_c + 0.35)
ax_c.set_xticks([-40, -20, 0, 20])
ax_c.set_xticklabels(["−40", "−20", "0", "+20"], fontsize=6.8)
ax_c.set_yticks([])
ax_c.set_xlabel("Median SpatialDM Δz (Disease − Healthy; all FDR < 0.05; * = indel)", fontsize=7.4, color=INK)
ax_c.set_title("Flagship HSA-contextualised AlphaGenome 2 circuits with significant SpatialDM Δz",
               fontsize=9.0, fontweight="bold", color=INK, loc="left", pad=10)
ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False); ax_c.spines["left"].set_visible(False)
ax_c.text(-0.04, 1.04, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── Panel d: Spatial Tissue Switch on Genetic Driver ITGA1 (GSE280313 Visium HD) ──
d_gs = gridspec.GridSpecFromSubplotSpec(2, 2, height_ratios=[1.15, 0.85], width_ratios=[1.0, 1.0],
                                        hspace=0.36, wspace=0.14, subplot_spec=bot_gs[1])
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
    Line2D([], [], ls="", marker="o", color=C_PURP, markersize=4.5, label="ITGA1 (GWAS driver)"),
]
ax_d1.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(-0.04, 1.13), ncol=3,
             frameon=False, fontsize=6.4, handletextpad=0.3, columnspacing=0.8)
ax_d1.text(-0.10, 1.27, "d", transform=ax_d1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)
ax_d1.text(0.02, 1.27, "Spatial ligand switch on genetic driver ITGA1 in colorectal cancer",
           transform=ax_d1.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left", color=INK)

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
], fontsize=6.9, fontweight="bold", color=INK)
ax_d3.set_ylim(-25, 185)
ax_d3.set_ylabel("Section SpatialDM z", fontsize=7.5, color=INK)
ax_d3.set_title("ITGA1 (rs830888, HSA-AG2 D = 0.12 vs H = 0.09, eQTL H4 = 0.97) across colon cohorts",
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
    fig.savefig(OUT_DIR / f"FIG3.{ext}", dpi=300 if ext == "png" else None)
print(f"Saved HSA-contextualised AG2 FIG3.{{png,pdf,svg}} -> {OUT_DIR}")
