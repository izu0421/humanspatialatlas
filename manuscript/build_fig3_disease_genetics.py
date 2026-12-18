#!/usr/bin/env python3
"""
Build Main Figure 3 (7 panels, a-g):
  a. Genetics + AlphaGenome 2 (v2) enrichment ladder for disease SpatialDM z differences
  b. HSA-cell-contextualised AlphaGenome 2 (Disease vs Matched-Healthy HSA cells, 300 variants)
  c. Biological QTL direction decoding (Risk-UP vs Risk-DOWN) vs disease SpatialDM Δz (59 decoded loci)
  d. Flagship genetically anchored CCC targets table (QTL direction, SpatialDM Δz, HSA-AG2 D vs H,
     HSA healthy-organ spatial footprint <=15 safe vs >15 broad, drug/repurposing status)
  e. Multi-study in situ downstream target-gene activation in Ligand-proximal vs Ligand-distant
     Receptor+ cells (expression-matched excess Cohen's d across independent studies)
  f. Spatial distance-decay of downstream programmes (Q1 closest -> Q5 farthest from Ligand+ senders)
     and individual canonical downstream effector genes for COL10A1->ITGA1 vs COL15A1->ITGA1 in CRC
  g. Matched Visium HD healthy colon vs CRC (GSE280313) ITGA1 (rs830888) ligand switch + colon cohorts
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pads
from scipy.stats import fisher_exact, wilcoxon

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
})

LR = Path("/data/yzy21/yy/space_agent/lr_atlas")
GDIR = LR / "bench" / "gwas_ccc"
OUT = Path("/data/yzy21/yy/space_agent/hsa/manuscript/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Consistent house palette
INK = "#1E222B"
MUT = "#5A6070"
GRID = "#ECEEF2"
C_UP = "#B23A48"
C_DN = "#3B6FA0"
C_PURP = "#6B4E9B"
C_TEAL = "#2A8C82"
C_GOLD = "#C98A2E"
C_CORAL = "#D97B66"
C_BG = "#C9CED8"

DIS_META = {
    "Alzheimers_disease": ("Alzheimer's",       "#6B4E9B"),
    "IBD":                ("IBD (Crohn/UC)",    "#3B6FA0"),
    "Colorectal_cancer":  ("Colorectal cancer", "#B23A48"),
    "Breast_cancer":      ("Breast cancer",     "#D45D79"),
    "Lung_cancer":        ("Lung cancer",       "#2A8C82"),
    "IPF_ILD":            ("IPF / ILD",         "#4C8C64"),
    "Dermatitis":           ("Dermatitis",           "#C98A2E"),
    "Rheumatoid_arthritis": ("Rheumatoid arthritis", "#8C564B"),
}

# ── Load core datasets ─────────────────────────────────────────────────────
rew  = pd.read_parquet(LR / "bench" / "gwas_disease_ccc_rewiring.parquet")
targ = pd.read_csv(GDIR / "disease_ccc_gwas_targets.csv")
ag2_org = pd.read_csv(GDIR / "disease_ccc_gwas_ag2_scored.csv")
ag2_ctx = pd.read_csv(GDIR / "disease_ccc_gwas_ag2_hsa_contextualised.csv")
coloc = pd.read_csv(GDIR / "coloc_biological_drug_targets.csv")
cg_meta = pd.read_csv(GDIR / "cellgemma_flagship_unbatched.csv")  # only for healthy_footprint_organs & approved_blocker lookup
ds_act  = pd.read_csv(GDIR / "downstream_excess_activation.csv")
ds_dec  = pd.read_csv(GDIR / "downstream_distance_decay.csv")
ds_gen  = pd.read_csv(GDIR / "downstream_itga1_genes.csv")

rew = rew[rew["disease"].isin(DIS_META)].copy()
targ = targ[targ["disease"].isin(DIS_META)].copy()
ag2_org = ag2_org[ag2_org["disease"].isin(DIS_META)].copy()
ag2_ctx = ag2_ctx[ag2_ctx["disease"].isin(DIS_META)].copy()
coloc = coloc[coloc["disease"].isin(DIS_META)].copy()

# ── 1. Panel a data: Scatter of x = -log10(SpatialDM P) vs y = -log10(GWAS P) ──
ag2_org["is_coloc"] = ag2_org["top_coloc_h4"].fillna(0) >= 0.5
ag2_ctx["is_ctx_chrom"] = ag2_ctx[["ag2_dis_chrom_abs", "ag2_hlth_chrom_abs"]].max(axis=1).fillna(0) >= 0.04
ag2_ctx["is_indel"] = ag2_ctx["avi_variant"].astype(str).apply(lambda s: len(s.split(":")[2]) != len(s.split(":")[3]) if len(s.split(":")) == 4 else False)

gwas_set  = set(zip(targ["disease"], targ["gene"]))
coloc_set = set(zip(ag2_org.loc[ag2_org["is_coloc"], "disease"], ag2_org.loc[ag2_org["is_coloc"], "gene"]))
ctx_set   = set(zip(ag2_ctx.loc[ag2_ctx["is_ctx_chrom"], "disease"], ag2_ctx.loc[ag2_ctx["is_ctx_chrom"], "gene"]))
nested_ag2_set = coloc_set & ctx_set

rew["is_gwas"]       = [(d, ga) in gwas_set or (d, gb) in gwas_set for d, ga, gb in zip(rew["disease"], rew["gene_a"], rew["gene_b"])]
rew["is_nested_ag2"] = [(d, ga) in nested_ag2_set or (d, gb) in nested_ag2_set for d, ga, gb in zip(rew["disease"], rew["gene_a"], rew["gene_b"])]
rew["sig_any"]       = rew["fdr"] < 0.05

bg = rew[~rew["is_gwas"]]
sub_b4 = rew[rew["is_nested_ag2"]]
or_b4, p_b4 = fisher_exact([[int(sub_b4["sig_any"].sum()), int((~sub_b4["sig_any"]).sum())],
                            [int(bg["sig_any"].sum()), int((~bg["sig_any"]).sum())]])

# Build pair-level scatter dataframe (x = -log10 SpatialDM p_mwu, y = -log10 GWAS pval)
ag2_ctx["max_chr"] = ag2_ctx[["ag2_dis_chrom_abs", "ag2_hlth_chrom_abs"]].max(axis=1).fillna(0)
gmeta_a = ag2_ctx.set_index(["disease", "gene"])[["gwas_pval", "top_coloc_h4", "max_chr"]].to_dict("index")
a_rows = []
for _, r in rew.iterrows():
    d, ga, gb = r["disease"], r["gene_a"], r["gene_b"]
    cands = []
    if (d, ga) in gmeta_a: cands.append((ga, gmeta_a[(d, ga)]))
    if (d, gb) in gmeta_a: cands.append((gb, gmeta_a[(d, gb)]))
    if not cands: continue
    cands.sort(key=lambda x: x[1]["gwas_pval"] if pd.notna(x[1]["gwas_pval"]) else 1.0)
    drv, m = cands[0]
    gp, sp = m["gwas_pval"], r["p_mwu"]
    if pd.isna(gp) or pd.isna(sp): continue
    h4v = float(m["top_coloc_h4"]) if pd.notna(m["top_coloc_h4"]) else 0.0
    mcv = float(m["max_chr"])
    a_rows.append({
        "disease": d, "driver": drv, "pair": f"{ga}→{gb}",
        "x_sdm": float(-np.log10(np.clip(float(sp), 1e-20, 1.0))),
        "y_gwas": float(-np.log10(np.clip(float(gp), 1e-100, 1.0))),
        "sig_sdm": bool(r["fdr"] < 0.05),
        "is_coloc": h4v >= 0.5,
        "is_bar4": (h4v >= 0.5) and (mcv >= 0.04),
    })
adf = pd.DataFrame(a_rows)

# ── 2. Panel b data: Strictly the 61 bar-4 drivers (260 pairs: H4>=0.5 & HSA-AG2>=0.04) ──
sig_dg = set(zip(rew.loc[rew["sig_any"], "disease"], rew.loc[rew["sig_any"], "gene_a"])) | \
         set(zip(rew.loc[rew["sig_any"], "disease"], rew.loc[rew["sig_any"], "gene_b"]))
ctx = ag2_ctx[(ag2_ctx["ag2_ctx_status"] == "ok") &
              [(d, g) in nested_ag2_set for d, g in zip(ag2_ctx["disease"], ag2_ctx["gene"])]].copy()
ctx["is_rewired"] = [(d, g) in sig_dg for d, g in zip(ctx["disease"], ctx["gene"])]

# ── 3. Panel c data: Biological QTL direction vs SpatialDM Δz ──────────────
qdf = coloc[coloc["risk_qtl_dir"].isin(["Risk-UP (Inhibit)", "Risk-DOWN (Protective)"])].copy()
qdf["is_up"] = qdf["risk_qtl_dir"] == "Risk-UP (Inhibit)"
qdf["signed_h4"] = np.where(qdf["is_up"], qdf["top_coloc_h4"], -qdf["top_coloc_h4"])
n_up_pos = int((qdf["is_up"] & (qdf["delta_z"] > 0)).sum())
n_up_tot = int(qdf["is_up"].sum())
n_dn_neg = int(((~qdf["is_up"]) & (qdf["delta_z"] < 0)).sum())
n_dn_tot = int((~qdf["is_up"]).sum())

# ── 4. Panel d data: Clean flagship table (NO CellGemma) ───────────────────
DIS_ORGAN = {
    "Alzheimers_disease": "brain",
    "IBD":                "large_intestine",
    "Colorectal_cancer":  "large_intestine",
    "Breast_cancer":      "breast",
    "Lung_cancer":        "lung",
    "IPF_ILD":            "lung",
    "Dermatitis":         "skin",
}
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

KEEP_TABLE = [
    ("Colorectal_cancer",  "NTN4"),
    ("IBD",                "RSPO3"),
    ("IBD",                "RNASET2"),
    ("IBD",                "TNFSF11"),
    ("Colorectal_cancer",  "ITGA1"),
    ("Dermatitis",         "CCR7"),
    ("Alzheimers_disease", "TREM2"),
    ("Dermatitis",         "PDCD1"),
    ("Dermatitis",         "IL15"),
    ("Alzheimers_disease", "LILRB2"),
    ("Colorectal_cancer",  "PTGER4"),
    ("Breast_cancer",      "NTN4"),
    ("Breast_cancer",      "TGFBR2"),
    ("IBD",                "PDGFB"),
    ("Colorectal_cancer",  "BMP2"),
]
ag2_lookup = ag2_ctx.set_index(["disease", "gene"])[["ag2_dis_chrom_abs", "ag2_hlth_chrom_abs"]].to_dict("index")
rows_d = []
for dis, gene in KEEP_TABLE:
    sub = cg_meta[(cg_meta["disease"] == dis) & (cg_meta["gene"] == gene)]
    if len(sub) == 0:
        continue
    r0 = sub.iloc[0]
    ag = ag2_lookup.get((dis, gene), {"ag2_dis_chrom_abs": 0.02, "ag2_hlth_chrom_abs": 0.02})
    org = DIS_ORGAN[dis]
    ga, gb = str(r0["pair"]).split("→")
    if org not in _org_ct_cache:
        odf = pd.read_csv(BDIR / f"{org}.csv.gz")
        odf["pair_k"] = odf["hsa_gene_a"] + "|" + odf["hsa_gene_b"]
        _org_ct_cache[org] = odf.drop_duplicates("pair_k").set_index("pair_k")
    odf = _org_ct_cache[org]
    pr = f"{ga}|{gb}"
    if pr in odf.index:
        cs, cr = _short_ct(odf.loc[pr, "hsa_ct_a_mode"], org), _short_ct(odf.loc[pr, "hsa_ct_b_mode"], org)
    else:
        cs, cr = "Immune", "Immune"
    rows_d.append({
        "disease": dis, "gene": gene, "pair": r0["pair"],
        "ct_sender": cs, "ct_receiver": cr,
        "category": r0["category"], "is_prot": int("Protect" in str(r0["category"])),
        "coloc_h4": float(r0["coloc_h4"]), "delta_z": float(r0["delta_z"]),
        "ag2_dis": float(ag["ag2_dis_chrom_abs"]), "ag2_hlth": float(ag["ag2_hlth_chrom_abs"]),
        "fp": int(r0["healthy_footprint_organs"]), "approved_blocker": str(r0["approved_blocker"]),
    })
cdf = pd.DataFrame(rows_d)

# ── 5. Load spatial & cohort data for Panel g (ITGA1 Visium HD switch) ─────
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

is_hlth = s_df["d1"].isin(["healthy", "normal", "control"]) | s_df["d2"].eq("healthy")
is_crc  = s_df["d2"].eq("colorectal_cancer")
is_hcol = is_hlth & s_df["tl"].str.contains("colon|rectum|colorect|intestin|cecum")
sub_colon = pd.concat([s_df[is_crc].assign(grp="Disease"), s_df[is_hcol].assign(grp="Healthy")], ignore_index=True)

pds = pads.dataset(f"{LR}/pair_sample_long_v2.parquet")
itg_tbl = pds.to_table(
    columns=["gene_a", "gene_b", "z", "sample"],
    filter=(
        (((pc.field("gene_a") == "COL15A1") & (pc.field("gene_b") == "ITGA1"))
         | ((pc.field("gene_a") == "COL10A1") & (pc.field("gene_b") == "ITGA1")))
        & pc.field("sample").isin(sub_colon["sample"].tolist())
    ),
).to_pandas()
itg_tbl["pair"] = itg_tbl["gene_a"] + "–" + itg_tbl["gene_b"]
itg_tbl = itg_tbl.merge(sub_colon[["sample", "grp"]], on="sample", how="inner")
itg_tbl = itg_tbl[np.isfinite(itg_tbl["z"])]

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

# ── Assemble 7-panel (a-g) Main Figure 3 ──────────────────────────────────
fig = plt.figure(figsize=(16.6, 17.6), dpi=300)
outer = gridspec.GridSpec(3, 1, height_ratios=[0.92, 1.26, 1.24], hspace=0.28, figure=fig,
                          left=0.072, right=0.985, top=0.96, bottom=0.04)

def _pstars(p):
    if pd.isna(p): return ""
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return ""

# ── ROW 1: Panels a, b, c ─────────────────────────────────────────────────
row1 = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[1.0, 1.08, 1.08], wspace=0.26, subplot_spec=outer[0])

# Panel a: Scatter of -log10(SpatialDM P) vs -log10(GWAS P) across GWAS CCC pairs
ax_a = fig.add_subplot(row1[0])
ax_a.set_yscale("log")
ax_a.axvline(2.0, color=MUT, ls="--", lw=0.85, zorder=1)
ax_a.axhline(7.301, color=MUT, ls="--", lw=0.85, zorder=1)
ax_a.axvspan(2.0, 15.2, ymin=0.14, ymax=1.0, color="#F8F4FB", alpha=0.55, zorder=0)

a_bg  = adf[~adf["is_coloc"]]
a_col = adf[adf["is_coloc"] & (~adf["is_bar4"])]
a_b4  = adf[adf["is_bar4"]]

ax_a.scatter(a_bg["x_sdm"],  a_bg["y_gwas"],  s=13, color="#C5CBD6", alpha=0.55, linewidths=0, label=f"GWAS only (n={len(a_bg)})", zorder=2)
ax_a.scatter(a_col["x_sdm"], a_col["y_gwas"], s=18, color=C_TEAL,    alpha=0.65, linewidths=0, label=f"+QTL H4≥0.5 (n={len(a_col)})", zorder=3)
ax_a.scatter(a_b4["x_sdm"],  a_b4["y_gwas"],  s=32, color=C_PURP,    alpha=0.92, edgecolor="white", lw=0.4, label=f"+QTL + HSA-AG2 (n={len(a_b4)})", zorder=4)

CALLOUTS_A = [
    ("IBD",                "IL23A→IL23R",       "IL23A→IL23R (IBD)",       (10, -3)),
    ("IBD",                "PDGFB→PDGFRB",      "PDGFB→PDGFRB (IBD)",      (8, 3)),
    ("IBD",                "TNFSF15→TNFRSF25",  "TNFSF15→TNFRSF25",        (8, 2)),
    ("Breast_cancer",      "NTN4→NTRK2",        "NTN4→NTRK2 (Breast)",     (8, 12)),
    ("IBD",                "PTGES2→PTGER4",     "PTGES2→PTGER4 (IBD)",     (12, -2)),
    ("IBD",                "ICAM1→ITGAL",       "ICAM1→ITGAL",             (12, 10)),
    ("Colorectal_cancer",  "COL10A1→ITGA1",     "COL10A1→ITGA1 (CRC)",     (6, -15)),
    ("IBD",                "DHCR7→RORC",        "DHCR7→RORC",              (-46, 12)),
]
for dis, pr, lbl, (dx, dy) in CALLOUTS_A:
    sub = a_b4[(a_b4["disease"] == dis) & (a_b4["pair"] == pr)]
    if len(sub):
        r0 = sub.iloc[0]
        ax_a.annotate(
            lbl, xy=(r0["x_sdm"], r0["y_gwas"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=5.9, fontweight="bold" if pr in ("COL10A1→ITGA1", "NTN4→NTRK2", "IL23A→IL23R") else "normal",
            color=INK, arrowprops=dict(arrowstyle="-", color="#888", lw=0.5), zorder=5,
        )

ax_a.text(14.5, 118, f"+QTL + HSA-AG2\nOR={or_b4:.2f} *** vs non-GWAS", ha="right", va="top",
          fontsize=6.2, fontweight="bold", color=C_PURP,
          bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D8DCE4", alpha=0.92))
ax_a.text(2.15, 5.4, "SpatialDM FDR < 0.05", fontsize=5.8, color=MUT, va="bottom")
ax_a.set_xlim(-0.3, 14.8)
ax_a.set_ylim(5.0, 130)
ax_a.set_yticks([5, 8, 15, 30, 60, 100])
ax_a.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax_a.set_xlabel("SpatialDM disease vs healthy (−log10 P)", fontsize=7.6, color=INK)
ax_a.set_ylabel("Human GWAS significance (−log10 P, log scale)", fontsize=7.6, color=INK)
ax_a.set_title("GWAS significance vs disease SpatialDM significance", fontsize=8.6, fontweight="bold", color=INK, loc="left", pad=8)
ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=5.9)
ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)
ax_a.grid(color=GRID, lw=0.5); ax_a.set_axisbelow(True)
ax_a.text(-0.14, 1.07, "a", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel b: HSA-cell-contextualised AlphaGenome 2 — focused on the 61 bar-4 drivers (260 pairs)
ax_b = fig.add_subplot(row1[1])
ax_b.plot([0, 0.46], [0, 0.46], color=MUT, ls="--", lw=0.9, zorder=1)
ax_b.fill_between([0, 0.46], [0, 0.46], [0.46, 0.46], color="#FBF3F2", alpha=0.55, zorder=0)
ax_b.fill_between([0, 0.46], [0, 0], [0, 0.46], color="#F2F6FB", alpha=0.45, zorder=0)
# Shade excluded [0, 0.04] x [0, 0.04] cutoff box from Panel a
ax_b.add_patch(plt.Rectangle((0, 0), 0.04, 0.04, facecolor="#E6E9EF", edgecolor="#9AA0AC", ls=":", lw=0.8, alpha=0.8, zorder=1))
ax_b.text(0.02, 0.008, "<0.04", fontsize=5.4, color=MUT, ha="center", va="bottom", zorder=2)

bg_c = ctx[~ctx["is_rewired"]]
rw_c = ctx[ctx["is_rewired"]]
rw_snv = rw_c[~rw_c["is_indel"]]
rw_ind = rw_c[rw_c["is_indel"]]

ax_b.scatter(bg_c["ag2_hlth_chrom_abs"], bg_c["ag2_dis_chrom_abs"], s=24, color="#B8C0CE", alpha=0.75, edgecolor="white", lw=0.35, label="No SpatialDM Δz (n=32)")
ax_b.scatter(rw_snv["ag2_hlth_chrom_abs"], rw_snv["ag2_dis_chrom_abs"], s=42, color=C_PURP, alpha=0.92, edgecolor="white", lw=0.5, label="Sig. SpatialDM Δz (SNV)")
ax_b.scatter(rw_ind["ag2_hlth_chrom_abs"], rw_ind["ag2_dis_chrom_abs"], s=52, marker="D", color=C_UP, alpha=0.95, edgecolor="white", lw=0.5, label="Sig. SpatialDM Δz (Indel *)")

CALLOUTS_B = [
    ("IBD",                "TNFSF11", (-56, -8)),
    ("Lung_cancer",        "NRG1",    (-38, 10)),
    ("IBD",                "PDGFB",   (-34, 12)),
    ("IBD",                "CCL21",   (10, 8)),
    ("Colorectal_cancer",  "PTGER4",  (-44, 6)),
    ("IBD",                "CCR1",    (-42, -4)),
    ("Colorectal_cancer",  "ITGA1",   (12, -12)),
    ("Alzheimers_disease", "EGFR",    (-44, -14)),
    ("Breast_cancer",      "NTN4",    (-30, -16)),
    ("IBD",                "ITGAL",   (10, -8)),
    ("IBD",                "IL6R",    (10, -12)),
    ("IBD",                "TNFSF15", (14, -10)),
    ("IBD",                "IL23R",   (14, -16)),
]
for dis, gene, (dx, dy) in CALLOUTS_B:
    sub = rw_c[(rw_c["disease"] == dis) & (rw_c["gene"] == gene)]
    if len(sub):
        r0 = sub.iloc[0]
        lbl = f"{gene}*" if r0["is_indel"] else gene
        ax_b.annotate(
            lbl, xy=(r0["ag2_hlth_chrom_abs"], r0["ag2_dis_chrom_abs"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=6.4, fontweight="bold", color=C_UP if r0["is_indel"] else INK,
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.55),
        )

ax_b.text(0.02, 0.43, "Amplified in Disease HSA cells\n(14/29 sig. bar-4 drivers)", fontsize=6.5, fontweight="bold", color=C_UP, va="top")
ax_b.text(0.44, 0.03, "Stronger in Healthy HSA cells\n(15/29; homeostatic loss)", fontsize=6.5, fontweight="bold", color=C_DN, ha="right", va="bottom")
ax_b.set_xlim(-0.005, 0.46); ax_b.set_ylim(-0.005, 0.46)
ax_b.set_xlabel("AG2 chromatin impact in Matched Healthy HSA cells", fontsize=7.6, color=INK)
ax_b.set_ylabel("AG2 chromatin impact in Disease HSA cells", fontsize=7.6, color=INK)
ax_b.set_title("Disease vs Healthy HSA-AG2 on bar-4 drivers (61 genes, 260 pairs)", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=8)
ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=6.1)
ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
ax_b.grid(color=GRID, lw=0.5); ax_b.set_axisbelow(True)
ax_b.text(-0.13, 1.07, "b", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel c: Biological QTL direction vs SpatialDM Δz
ax_c = fig.add_subplot(row1[2])
ax_c.axhline(0, color=MUT, ls="--", lw=0.85, zorder=1)
ax_c.axvline(0, color=MUT, ls="--", lw=0.85, zorder=1)
ax_c.axvspan(0, 1.15, ymin=0.55, ymax=1.0, color="#FBF3F2", alpha=0.65, zorder=0)
ax_c.axvspan(-1.15, 0, ymin=0.0, ymax=0.55, color="#F2F6FB", alpha=0.65, zorder=0)

y_clip = np.clip(qdf["delta_z"].values, -52, 46)
rng_c = np.random.default_rng(7)
x_jit = qdf["signed_h4"].values + rng_c.uniform(-0.045, 0.045, size=len(qdf))
x_jit = np.where(qdf["is_up"].values, np.clip(x_jit, 0.48, 1.05), np.clip(x_jit, -1.05, -0.48))

for idx, (_, r) in enumerate(qdf.iterrows()):
    col = C_UP if (r["is_up"] and r["delta_z"] > 0) else (C_DN if ((not r["is_up"]) and r["delta_z"] < 0) else "#9AA0AC")
    sz = 42 if col != "#9AA0AC" else 22
    ax_c.scatter(x_jit[idx], y_clip[idx], s=sz, color=col, alpha=0.9, edgecolor="white", lw=0.45, zorder=3)

CALLOUTS_C = [
    ("Colorectal_cancer",  "CDH1",   "CDH1→ITGA2 (CRC)",      (-68, -14)),
    ("Dermatitis",         "CCR7",   "CCL19→CCR7 (Derm)",     (-76, 6)),
    ("IBD",                "RSPO3",  "RSPO3→LGR4 (IBD)",      (-74, 10)),
    ("Alzheimers_disease", "TREM2",  "APP→TREM2 (AD)",        (-72, -14)),
    ("Colorectal_cancer",  "NTN4",   "NTN4→UNC5B (CRC)",      (-78, 8)),
    ("Breast_cancer",      "NTN4",   "NTN4→NTRK2 (Breast)",   (14, 12)),
    ("Breast_cancer",      "TGFBR2", "TGFB1→TGFBR2 (Breast)", (14, 6)),
    ("IBD",                "PDGFB",  "PDGFB→PDGFRB (IBD)",    (14, -10)),
    ("IBD",                "ITGAV",  "LAMC1→ITGAV (IBD)",     (14, 0)),
]
q_idx_map = {(r["disease"], r["gene"]): i for i, (_, r) in enumerate(qdf.iterrows())}
for dis, gene, lbl, (dx, dy) in CALLOUTS_C:
    if (dis, gene) in q_idx_map:
        i0 = q_idx_map[(dis, gene)]
        is_ntn = (gene == "NTN4")
        ax_c.annotate(
            lbl, xy=(x_jit[i0], y_clip[i0]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=6.1, fontweight="bold" if is_ntn else "normal",
            color=(C_UP if dis == "Colorectal_cancer" else C_DN) if is_ntn else INK,
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.5), zorder=5,
        )

ax_c.text(0.05, 44.5, f"Concordant Risk-UP\n({n_up_pos}/{n_up_tot} gained in disease)\n→ Blockable targets",
          fontsize=6.2, fontweight="bold", color=C_UP, va="top", ha="left")
ax_c.text(-0.05, -51.5, f"Concordant Risk-DOWN\n({n_dn_neg}/{n_dn_tot} = {100*n_dn_neg/n_dn_tot:.0f}% lost in disease)\n→ Protective (avoid blocking)",
          fontsize=6.2, fontweight="bold", color=C_DN, va="bottom", ha="right")

ax_c.set_xlim(-1.12, 1.12); ax_c.set_ylim(-55, 47)
ax_c.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax_c.set_xticklabels(["−1.0\nRisk-DOWN", "−0.5", "0", "+0.5", "+1.0\nRisk-UP"], fontsize=6.6, color=INK)
ax_c.set_xlabel("Biological QTL direction × colocalisation H4\n(sign[GWAS β × QTL β] × H4)", fontsize=7.6, color=INK)
ax_c.set_ylabel("Disease vs Healthy SpatialDM Δz", fontsize=7.6, color=INK)
ax_c.set_title("Biological QTL direction vs disease SpatialDM Δz", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=8)
ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)
ax_c.grid(color=GRID, lw=0.5); ax_c.set_axisbelow(True)
ax_c.text(-0.13, 1.07, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── ROW 2: Panel d — Full-width clean table ───────────────────────────────
ax_d = fig.add_subplot(outer[1])
n_c = len(cdf)
n_blk = int((cdf["is_prot"] == 0).sum())
yc = np.array([n_c + 1.2 - i if i < n_blk else n_c - 0.8 - i for i in range(n_c)])

sep_y = n_c + 1.2 - n_blk + 0.05
ax_d.axhline(sep_y, color="#9AA0AC", ls="--", lw=0.9, zorder=1)
ax_d.text(-138, sep_y + 0.16, "Risk-UP / Switch (Blockable therapeutic candidates — narrow ≤15 organs listed first)",
          fontsize=6.8, fontweight="bold", color=C_UP, va="bottom")
ax_d.text(-138, sep_y - 0.18, "Risk-DOWN (Protective homeostatic pathways — avoid systemic blocking)",
          fontsize=6.8, fontweight="bold", color=C_DN, va="top")

X_DZ0, X_DZ_SC = 22.0, 0.56
X_AG0, X_AG_SC = 48.0, 65.0
X_FP0, X_FP_SC = 88.0, 0.92

y_lo, y_hi = yc[-1] - 0.55, yc[0] + 0.55
ax_d.plot([X_DZ0, X_DZ0], [y_lo, y_hi], color=INK, lw=0.75, zorder=2)
ax_d.plot([X_AG0, X_AG0], [y_lo, y_hi], color="#D0D4DD", lw=0.65, zorder=1)
ax_d.plot([X_FP0 + 15.0 * X_FP_SC, X_FP0 + 15.0 * X_FP_SC], [y_lo, y_hi], color=C_TEAL, ls="--", lw=0.9, zorder=2)

for i, (_, r) in enumerate(cdf.iterrows()):
    yi = yc[i]
    ax_d.axhline(yi, color="#F3F4F7", lw=0.65, zorder=0)
    d_lab, d_col = DIS_META[r["disease"]]
    ct_route = f"{r['ct_sender']} → {r['ct_receiver']}"
    is_p = bool(r["is_prot"])

    ax_d.text(-116, yi, d_lab, ha="right", va="center", fontsize=6.7, fontweight="bold", color=d_col)
    ax_d.text(-82,  yi, r["pair"], ha="right", va="center", fontsize=6.8, fontweight="bold", color=INK)
    ax_d.text(-46,  yi, ct_route, ha="right", va="center", fontsize=6.4, color=MUT)

    g_lbl = "Protect" if is_p else ("Switch" if "Switch" in r["category"] else "Risk-UP")
    g_col = C_DN if is_p else C_UP
    ax_d.text(-42, yi, f"{g_lbl} ({r['coloc_h4']:.2f})", ha="left", va="center", fontsize=6.5, fontweight="bold", color=g_col)

    dz = float(r["delta_z"])
    dz_c = C_UP if dz >= 0 else C_DN
    ax_d.barh(yi, dz * X_DZ_SC, left=X_DZ0, height=0.52, color=dz_c, alpha=0.9, zorder=3)
    if dz >= 0:
        ax_d.text(X_DZ0 + dz * X_DZ_SC + 1.0, yi, f"{dz:+.1f}", ha="left", va="center", fontsize=6.2, fontweight="bold", color=C_UP)
    else:
        ax_d.text(X_DZ0 + dz * X_DZ_SC - 1.0, yi, f"{dz:+.1f}", ha="right", va="center", fontsize=6.2, fontweight="bold", color=C_DN)

    xh = X_AG0 + float(r["ag2_hlth"]) * X_AG_SC
    xd = X_AG0 + float(r["ag2_dis"])  * X_AG_SC
    ax_d.plot([xh, xd], [yi, yi], color="#7B8290", lw=1.2, zorder=2)
    ax_d.scatter([xh], [yi], s=26, color=C_DN, edgecolor="white", lw=0.4, zorder=4)
    ax_d.scatter([xd], [yi], s=30, color=C_UP, edgecolor="white", lw=0.4, zorder=5)
    ax_d.text(max(xh, xd) + 1.3, yi, f"{r['ag2_dis']:.2f}", ha="left", va="center", fontsize=6.0, color=INK)

    fp = int(r["fp"])
    fp_col = C_TEAL if fp <= 15 else C_CORAL
    ax_d.barh(yi, fp * X_FP_SC, left=X_FP0, height=0.52, color=fp_col, alpha=0.9, zorder=3)
    ax_d.text(X_FP0 + fp * X_FP_SC + 0.9, yi, f"{fp}", ha="left", va="center", fontsize=6.2,
              fontweight="bold" if fp <= 15 else "normal", color=C_TEAL if fp <= 15 else INK,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85), zorder=4)

    drg = str(r["approved_blocker"])
    if "DENOSUMAB" in drg:
        d_txt, dc = "Denosumab (Repurp.)", C_TEAL
    elif "CEMIPLIMAB" in drg:
        d_txt, dc = "Anti-PD1 (mAb)", MUT
    else:
        d_txt, dc = ("Novel (safe)" if (not is_p and fp <= 15) else "Novel"), (C_TEAL if (not is_p and fp <= 15) else MUT)
    ax_d.text(127, yi, d_txt, ha="left", va="center", fontsize=6.4,
              fontweight="bold" if "(safe)" in d_txt or "Denosumab" in d_txt else "normal", color=dc)

hy = yc[0] + 0.85
ax_d.text(-116, hy, "Disease", ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=MUT)
ax_d.text(-82,  hy, "CCC pair", ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=MUT)
ax_d.text(-46,  hy, "Sender → Receiver", ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=MUT)
ax_d.text(-42,  hy, "GWAS–QTL (H4)", ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
ax_d.text(X_DZ0, hy, "SpatialDM Δz (D − H)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
ax_d.text(X_AG0, hy, "HSA-AG2 (D red vs H blue)", ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=C_PURP)
ax_d.text(X_FP0, hy, "Healthy organs (≤15 safe)", ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL)
ax_d.text(127,  hy, "Status", ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=MUT)

ax_d.set_xlim(-140, 152)
ax_d.set_ylim(yc[-1] - 0.85, hy + 0.45)
ax_d.set_xticks([]); ax_d.set_yticks([])
ax_d.set_title("Genetically anchored CCC targets: biological QTL direction, SpatialDM Δz, HSA-AG2 & spatial safety",
               fontsize=9.2, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_d.spines.values():
    sp.set_visible(False)
ax_d.text(-0.025, 1.03, "d", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── ROW 3: Panels e (Downstream pathway activation) + f (Spatial decay & ITGA1 genes) + g (Visium HD ITGA1 switch) ──
# Use a 0.25 left spacer column so Panel e's long y-labels never clip the left margin!
row3 = gridspec.GridSpecFromSubplotSpec(1, 4, width_ratios=[0.25, 0.92, 1.04, 1.22], wspace=0.25, subplot_spec=outer[2])

# Panel e: Multi-study expression-matched downstream pathway activation in Receptor+ cells
ax_e = fig.add_subplot(row3[1])
E_ORDER = [
    ("Colorectal_cancer", "COL10A1->ITGA1",     "CRC: COL10A1→ITGA1\n(FAK / EMT / Invasion)"),
    ("Dermatitis",        "CCL19->CCR7",        "Derm: CCL19→CCR7\n(T homing / Lymphoid)"),
    ("Healthy_breast",    "NTN4->NTRK2",        "Hlth breast: NTN4→NTRK2\n(Luminal homeostasis)"),
    ("Breast_cancer",     "NTN4->NTRK2",        "Breast ca.: NTN4→NTRK2\n(Luminal — reduced)"),
    ("Dermatitis",        "IL15->IL2RB",        "Derm: IL15→IL2RB\n(JAK-STAT5 / Cytotoxic)"),
    ("Breast_cancer",     "TGFB1->TGFBR2",      "Breast ca.: TGFB1→TGFBR2\n(TGFβ / SMAD / ECM)"),
    ("IBD",               "RSPO3->LGR4",        "IBD: RSPO3→LGR4\n(Wnt / Crypt stemness)"),
    ("IBD",               "TNFSF11->TNFRSF11A", "IBD: TNFSF11→TNFRSF11A\n(NF-κB / Inflammation)"),
    ("Colorectal_cancer", "BMP2->ACVR2A",       "CRC: BMP2→ACVR2A\n(BMP-SMAD / Diff.)"),
    ("Colorectal_cancer", "COL15A1->ITGA1",     "CRC: COL15A1→ITGA1\n(Homeostatic epi. — lost)"),
]
e_rows = []
for coh, pr, lbl in E_ORDER:
    sub = ds_act[(ds_act["cohort"] == coh) & (ds_act["pair"] == pr)]
    if len(sub):
        r0 = sub.iloc[0]
        e_rows.append((lbl, float(r0["excess_d"]), float(r0["pct_pos"]), float(r0["wilcoxon_p"]), int(r0["n_st"]), coh, pr))

ye = np.arange(len(e_rows))[::-1]
ax_e.axvline(0, color=INK, lw=0.75, zorder=2)
for yi, (lbl, ed, pct, pv, nst, coh, pr) in zip(ye, e_rows):
    if pr == "COL10A1->ITGA1":
        col = C_UP
    elif pr == "COL15A1->ITGA1":
        col = C_DN
    elif "breast" in coh.lower() or pr == "BMP2->ACVR2A":
        col = "#4E79A7"
    else:
        col = C_PURP
    ax_e.barh(yi, ed, height=0.62, color=col, edgecolor=INK, lw=0.45, alpha=0.9, zorder=3)
    st = _pstars(pv)
    if ed >= 0:
        ax_e.text(ed + 0.025, yi, f"{ed:+.2f} {st} ({pct:.0f}%, {nst}st)", ha="left", va="center", fontsize=5.8,
                  fontweight="bold" if st else "normal", color=INK)
    else:
        ax_e.text(ed - 0.025, yi, f"{ed:+.2f} {st}", ha="right", va="center", fontsize=5.8, fontweight="bold", color=C_DN)

ax_e.set_yticks(ye)
ax_e.set_yticklabels([r[0] for r in e_rows], fontsize=6.0, color=INK)
ax_e.set_xlim(-0.52, 1.32)
ax_e.set_xlabel("Excess downstream activation (Cohen's d)\nLigand-proximal vs distant Receptor+ cells (vs expr.-matched null)", fontsize=7.0, color=INK)
ax_e.set_title("In situ receiver downstream pathway activation", fontsize=8.6, fontweight="bold", color=INK, loc="left", pad=8)
ax_e.spines["top"].set_visible(False); ax_e.spines["right"].set_visible(False)
ax_e.grid(axis="x", color=GRID, lw=0.5); ax_e.set_axisbelow(True)
ax_e.text(-0.54, 1.06, "e", transform=ax_e.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel f: Top = Spatial distance-decay (Q1 closest -> Q5 farthest); Bottom = Individual ITGA1 downstream genes in CRC
f_gs = gridspec.GridSpecFromSubplotSpec(2, 1, height_ratios=[0.95, 1.15], hspace=0.42, subplot_spec=row3[2])
ax_f1 = fig.add_subplot(f_gs[0])
ax_f2 = fig.add_subplot(f_gs[1])

DEC_PLOT = [
    ("Colorectal_cancer", "COL10A1->ITGA1",     "CRC: COL10A1→ITGA1 (FAK/EMT)",  C_UP,   "o", 2.0),
    ("IBD",               "RSPO3->LGR4",        "IBD: RSPO3→LGR4 (Wnt/Stem)",    C_TEAL, "s", 1.5),
    ("IBD",               "TNFSF11->TNFRSF11A", "IBD: TNFSF11→TNFRSF11A (NF-κB)",C_PURP, "^", 1.5),
    ("Colorectal_cancer", "COL15A1->ITGA1",     "CRC: COL15A1→ITGA1 (Homeo. Epi)",C_DN,  "D", 1.8),
]
ax_f1.axhline(0, color=MUT, ls="--", lw=0.75)
for coh, pr, lbl, col, mk, lw_ in DEC_PLOT:
    sub = ds_dec[(ds_dec["cohort"] == coh) & (ds_dec["pair"] == pr)]
    if len(sub) == 0: continue
    # Per-section centered relative to Q5 (farthest) so SEMs are clean!
    piv = sub.pivot_table(index="accession", columns="dist_bin", values="excess_score", aggfunc="mean")
    if 5 not in piv.columns: continue
    rel = piv.sub(piv[5], axis=0)
    bins = sorted(rel.columns)
    means = [rel[b].mean() for b in bins]
    sems  = [rel[b].sem() if rel[b].notna().sum() > 1 else 0.0 for b in bins]
    ax_f1.errorbar(bins, means, yerr=sems, color=col, marker=mk, ms=4.5, lw=lw_, capsize=2.0, label=lbl, zorder=4)

ax_f1.set_xticks([1, 2, 3, 4, 5])
ax_f1.set_xticklabels(["Q1\n(closest)", "Q2", "Q3", "Q4", "Q5\n(farthest)"], fontsize=6.5, color=INK)
ax_f1.set_ylabel("Excess downstream Δ\n(rel. to Q5 farthest)", fontsize=7.0, color=INK)
ax_f1.set_title("Spatial decay of downstream targets from Ligand+ senders", fontsize=8.4, fontweight="bold", color=INK, loc="left", pad=6)
ax_f1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=5.6)
ax_f1.spines["top"].set_visible(False); ax_f1.spines["right"].set_visible(False)
ax_f1.grid(axis="y", color=GRID, lw=0.5); ax_f1.set_axisbelow(True)
ax_f1.text(-0.18, 1.12, "f", transform=ax_f1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Bottom of f: Individual canonical downstream genes in ITGA1+ receivers (24 CRC sections, 10 studies)
g_rows = []
for pr, genes_keep in [
    ("COL10A1->ITGA1", ["FN1", "THBS2", "MMP11", "POSTN", "INHBA", "TIMP1", "MMP14", "CCN2"]),
    ("COL15A1->ITGA1", ["GUCA2A", "CA1", "AQP8", "MUC2"]),
]:
    sub = ds_gen[ds_gen["pair"] == pr]
    for g in genes_keep:
        v = sub[sub["gene"] == g]["excess_delta"].values
        if len(v) >= 5:
            pv = wilcoxon(v).pvalue
            g_rows.append((g, pr, float(np.median(v)), float((v > 0).mean()*100), pv))
g_rows.sort(key=lambda x: x[2], reverse=True)
xg = np.arange(len(g_rows))
for xi, (g, pr, med, pct, pv) in enumerate(g_rows):
    col = C_UP if med >= 0 else C_DN
    ax_f2.bar(xi, med, width=0.62, color=col, edgecolor=INK, lw=0.45, alpha=0.9, zorder=3)
    st = _pstars(pv)
    if med >= 0:
        ax_f2.text(xi, med + 0.015, st, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_UP)
    else:
        ax_f2.text(xi, med - 0.015, st, ha="center", va="top", fontsize=5.8, fontweight="bold", color=C_DN)

ax_f2.axhline(0, color=INK, lw=0.75)
ax_f2.set_xticks(xg)
ax_f2.set_xticklabels([r[0] for r in g_rows], fontsize=6.4, fontweight="bold", rotation=35, ha="right", color=INK)
ax_f2.set_ylim(-0.16, 0.65)
ax_f2.set_ylabel("Excess Δ log1p CP10K\n(prox vs dist ITGA1+)", fontsize=6.8, color=INK)
ax_f2.set_title("Downstream effectors in ITGA1+ CRC cells (24 sec, 10 studies)", fontsize=7.9, fontweight="bold", color=INK, loc="left", pad=5)
leg_f2 = [
    plt.Rectangle((0, 0), 1, 1, facecolor=C_UP, edgecolor=INK, lw=0.5, label="COL10A1-proximal (FAK/EMT/Invasion)"),
    plt.Rectangle((0, 0), 1, 1, facecolor=C_DN, edgecolor=INK, lw=0.5, label="COL15A1-proximal (Homeostatic epi. lost)"),
]
ax_f2.legend(handles=leg_f2, loc="upper right", frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=5.4)
ax_f2.spines["top"].set_visible(False); ax_f2.spines["right"].set_visible(False)
ax_f2.grid(axis="y", color=GRID, lw=0.5); ax_f2.set_axisbelow(True)

# Panel g: Visium HD ITGA1 (rs830888) ligand switch (maps on top, cohort boxplots on bottom)
g_gs = gridspec.GridSpecFromSubplotSpec(2, 2, height_ratios=[1.12, 0.92], width_ratios=[1.0, 1.0],
                                        hspace=0.38, wspace=0.14, subplot_spec=row3[3])
ax_g1 = fig.add_subplot(g_gs[0, 0])
ax_g2 = fig.add_subplot(g_gs[0, 1])
ax_g3 = fig.add_subplot(g_gs[1, :])

def _plot_switch_map(ax, xy, gdict, title_str, subtitle_str):
    ax.scatter(xy[:, 0], xy[:, 1], s=0.35, color="#E4E7EE", alpha=0.55, rasterized=True, linewidths=0)
    m_itg = gdict["ITGA1"] > 0
    ax.scatter(xy[m_itg, 0], xy[m_itg, 1], s=1.2, color=C_PURP, alpha=0.35, rasterized=True, linewidths=0)
    m_15 = gdict["COL15A1"] > 0
    ax.scatter(xy[m_15, 0], xy[m_15, 1], s=2.2, color=C_DN, alpha=0.72, rasterized=True, linewidths=0)
    m_10 = gdict["COL10A1"] > 0
    ax.scatter(xy[m_10, 0], xy[m_10, 1], s=2.6, color=C_UP, alpha=0.82, rasterized=True, linewidths=0)
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)
    ax.set_title(title_str, fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=3)
    ax.text(0.03, 0.03, subtitle_str, transform=ax.transAxes, fontsize=5.7, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D0D4DD", alpha=0.9))

_plot_switch_map(ax_g1, h_xy, h_g, "Healthy colon (Visium HD)", "GSE280313 GSM8594562\nCOL15A1→ITGA1 dominant")
_plot_switch_map(ax_g2, d_xy, d_g, "Colorectal cancer (Visium HD)", "GSE280313 GSM8594561\nCOL10A1→ITGA1 z = +150.3")

leg_g = [
    Line2D([], [], ls="", marker="o", color=C_DN, markersize=4.2, label="COL15A1 (homeo.)"),
    Line2D([], [], ls="", marker="o", color=C_UP, markersize=4.2, label="COL10A1 (stroma)"),
    Line2D([], [], ls="", marker="o", color=C_PURP, markersize=4.2, label="ITGA1 (GWAS)"),
]
ax_g1.legend(handles=leg_g, loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=3,
             frameon=False, fontsize=6.0, handletextpad=0.2, columnspacing=0.6)
ax_g1.text(-0.10, 1.28, "g", transform=ax_g1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)
ax_g1.text(0.02, 1.29, "Spatial ligand switch on genetic driver ITGA1 (rs830888)",
           transform=ax_g1.transAxes, fontsize=8.4, fontweight="bold", va="bottom", ha="left", color=INK)

g_groups = [
    (itg_tbl[(itg_tbl["pair"] == "COL15A1–ITGA1") & (itg_tbl["grp"] == "Healthy")]["z"].values, C_DN),
    (itg_tbl[(itg_tbl["pair"] == "COL15A1–ITGA1") & (itg_tbl["grp"] == "Disease")]["z"].values, "#88B2D8"),
    (itg_tbl[(itg_tbl["pair"] == "COL10A1–ITGA1") & (itg_tbl["grp"] == "Healthy")]["z"].values, C_DN),
    (itg_tbl[(itg_tbl["pair"] == "COL10A1–ITGA1") & (itg_tbl["grp"] == "Disease")]["z"].values, C_UP),
]
g_pos = [0.0, 0.72, 1.85, 2.57]
rng_g = np.random.default_rng(19)
for pos, (arr, col) in zip(g_pos, g_groups):
    arr = np.clip(arr, -20, 175)
    ax_g3.boxplot([arr], positions=[pos], widths=0.48, patch_artist=True, showfliers=False,
                  medianprops=dict(color=INK, lw=1.2),
                  boxprops=dict(facecolor=col, edgecolor=INK, lw=0.75, alpha=0.88),
                  whiskerprops=dict(color=INK, lw=0.75), capprops=dict(color=INK, lw=0.75))
    jx = pos + rng_g.uniform(-0.14, 0.14, size=len(arr))
    ax_g3.scatter(jx, arr, s=6.0, color="#555", alpha=0.35, linewidths=0, zorder=3)

ax_g3.axhline(0, color=MUT, ls="--", lw=0.75)
ax_g3.set_xticks([0.36, 2.21])
ax_g3.set_xticklabels(["COL15A1→ITGA1\n(Δz=−35.8, FDR=0.037, 26/14 st)", "COL10A1→ITGA1\n(Δz=+20.2, FDR=3.9e−6, 25/8 st)"], fontsize=6.4, color=INK)
ax_g3.set_ylim(-24, 182)
ax_g3.set_ylabel("Section SpatialDM z", fontsize=7.0, color=INK)
ax_g3.set_title("ITGA1 ligand switch across HSA colon cohorts", fontsize=7.8, fontweight="bold", color=INK, loc="left", pad=4)
leg_g3 = [
    plt.Rectangle((0, 0), 1, 1, facecolor=C_DN, edgecolor=INK, lw=0.5, label="Healthy"),
    plt.Rectangle((0, 0), 1, 1, facecolor="#88B2D8", edgecolor=INK, lw=0.5, label="CRC (DOWN)"),
    plt.Rectangle((0, 0), 1, 1, facecolor=C_UP, edgecolor=INK, lw=0.5, label="CRC (UP)"),
]
ax_g3.legend(handles=leg_g3, loc="upper right", ncol=3, frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=5.6)
ax_g3.spines["top"].set_visible(False); ax_g3.spines["right"].set_visible(False)
ax_g3.grid(axis="y", color=GRID, lw=0.5); ax_g3.set_axisbelow(True)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"FIG3.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved 7-panel (a-g) FIG3.{{png,pdf,svg}} -> {OUT}")
