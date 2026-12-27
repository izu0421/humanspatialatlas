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
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon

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
ot_drugs = pd.read_csv(GDIR / "opentargets_indication_drugs.csv")
prog_sum = pd.read_csv(GDIR / "unbiased_progeny_pair_summary.csv")
tf_bench = pd.read_csv(GDIR / "unbiased_omnipath_cognate_tf_bench.csv")
sc_dec   = pd.read_csv(GDIR / "singlecell_within_ct_distance_decay.csv")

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

# ── 3. Panel c data: ALL 176 FDR < 0.05 GWAS+QTL pairs mapped to biological QTL direction ──
c_dir_map = coloc.set_index(["disease", "gene"])[["risk_qtl_dir", "top_coloc_h4", "top_coloc_beta"]].to_dict("index")
rew["is_coloc"] = [(d, ga) in coloc_set or (d, gb) in coloc_set for d, ga, gb in zip(rew["disease"], rew["gene_a"], rew["gene_b"])]
sig_coloc_pairs = rew[rew["is_coloc"] & rew["sig_any"]].copy()
q_rows = []
for _, r in sig_coloc_pairs.iterrows():
    d, ga, gb = r["disease"], r["gene_a"], r["gene_b"]
    cands = []
    if (d, ga) in c_dir_map: cands.append((ga, c_dir_map[(d, ga)]))
    if (d, gb) in c_dir_map: cands.append((gb, c_dir_map[(d, gb)]))
    if not cands:
        continue
    cands.sort(key=lambda x: (x[1]["risk_qtl_dir"] != "Unknown", x[1]["top_coloc_h4"]), reverse=True)
    drv_g, meta_g = cands[0]
    rdir = meta_g["risk_qtl_dir"]
    h4v = float(meta_g["top_coloc_h4"])
    sh4 = h4v if rdir == "Risk-UP (Inhibit)" else (-h4v if rdir == "Risk-DOWN (Protective)" else 0.0)
    qb = abs(float(meta_g["top_coloc_beta"])) if pd.notna(meta_g["top_coloc_beta"]) else np.nan
    sqb = qb if rdir == "Risk-UP (Inhibit)" else (-qb if rdir == "Risk-DOWN (Protective)" else np.nan)
    q_rows.append({
        "disease": d, "gene": drv_g, "pair": r["pair"], "delta_z": float(r["delta_z"]),
        "risk_qtl_dir": rdir, "top_coloc_h4": h4v, "signed_h4": sh4, "signed_qtl_beta": sqb,
        "is_up": rdir == "Risk-UP (Inhibit)", "is_dn": rdir == "Risk-DOWN (Protective)",
    })
qdf = pd.DataFrame(q_rows)
qdf_s = qdf.dropna(subset=["signed_qtl_beta"]).reset_index(drop=True)
rho_c, p_rho_c = spearmanr(qdf_s["signed_qtl_beta"], qdf_s["delta_z"])
n_up_pos = int((qdf["is_up"] & (qdf["delta_z"] > 0)).sum())
n_up_tot = int(qdf["is_up"].sum())
n_dn_neg = int((qdf["is_dn"] & (qdf["delta_z"] < 0)).sum())
n_dn_tot = int(qdf["is_dn"].sum())
n_unk_tot = int((~qdf["is_up"] & ~qdf["is_dn"]).sum())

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

# ── 5b. Load spatial sections for Top-Right Risk-UP showcase (Panel d) ─────
def _load_pair_spatial(path: Path, g_a: str, g_b: str, max_bg: int = 18000):
    adata = ad.read_h5ad(path, backed="r")
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=float)
    vnames = pd.Index(adata.var_names.astype(str))
    out = {}
    for g in (g_a, g_b):
        if g in vnames:
            vec = adata.X[:, vnames.get_loc(g)]
            out[g] = vec.toarray().ravel() if hasattr(vec, "toarray") else np.asarray(vec).ravel()
        else:
            out[g] = np.zeros(len(coords), dtype=float)
    adata.file.close()
    pos = (out[g_a] > 0) | (out[g_b] > 0)
    rng = np.random.default_rng(42)
    bg_idx = np.where(~pos)[0]
    if len(bg_idx) > max_bg:
        bg_idx = rng.choice(bg_idx, size=max_bg, replace=False)
    pos_idx = np.where(pos)[0]
    if len(pos_idx) > 25000:
        pos_idx = rng.choice(pos_idx, size=25000, replace=False)
    keep = np.concatenate([bg_idx, pos_idx])
    return coords[keep], out[g_a][keep], out[g_b][keep]

DERM_H_P = Path("/data/yzy21/yy/space_agent/hsa/standardised/Zenodo_zenodo_20388042_patient_H8_abc0d234.h5ad")
DERM_D_P = Path("/data/yzy21/yy/space_agent/hsa/standardised/Zenodo_zenodo_20388042_patient_DM21_47c4940c.h5ad")
AD_H_P   = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE263034_GSM8184321_56c9bd45.h5ad")
AD_D_P   = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE263034_GSM8184314_9fd63e74.h5ad")
CRC_H_P  = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE280315_GSM8594571_7298aa7f.h5ad")
CRC_D_P  = Path("/data/yzy21/yy/space_agent/hsa/standardised/GEO_GSE280315_GSM8594568_c769c851.h5ad")

derm_h_xy, derm_h_a, derm_h_b = _load_pair_spatial(DERM_H_P, "CCL19", "CCR7")
# Keep strictly one single punch biopsy from patient_H8 (two separate biopsies sit side-by-side on the slide)
from scipy.spatial import cKDTree as _cKDTree
from scipy.sparse.csgraph import connected_components as _cc
_adj = _cKDTree(derm_h_xy).sparse_distance_matrix(_cKDTree(derm_h_xy), max_distance=180.0, output_type="coo_matrix")
_, _lbls = _cc(_adj, directed=False)
_vals, _cnts = np.unique(_lbls, return_counts=True)
_keep_biopsy = _lbls == _vals[np.argmax(_cnts)]
derm_h_xy, derm_h_a, derm_h_b = derm_h_xy[_keep_biopsy], derm_h_a[_keep_biopsy], derm_h_b[_keep_biopsy]
derm_d_xy, derm_d_a, derm_d_b = _load_pair_spatial(DERM_D_P, "CCL19", "CCR7")
ad_h_xy,   ad_h_a,   ad_h_b   = _load_pair_spatial(AD_H_P,   "APP",   "TREM2")
ad_d_xy,   ad_d_a,   ad_d_b   = _load_pair_spatial(AD_D_P,   "APP",   "TREM2")
crc_h_xy,  crc_h_a,  crc_h_b  = _load_pair_spatial(CRC_H_P,  "CDH1",  "ITGA2")
crc_d_xy,  crc_d_a,  crc_d_b  = _load_pair_spatial(CRC_D_P,  "CDH1",  "ITGA2")

# ── Assemble 6-panel (a-f) Main Figure 3 ──────────────────────────────────
fig = plt.figure(figsize=(16.6, 15.2), dpi=300)
outer = gridspec.GridSpec(3, 1, height_ratios=[0.98, 0.86, 0.96], hspace=0.30, figure=fig,
                          left=0.072, right=0.985, top=0.96, bottom=0.045)

def _pstars(p):
    if pd.isna(p): return ""
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return ""

# ── ROW 1: Panels a, b, c ─────────────────────────────────────────────────
row1 = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[0.88, 1.06, 1.32], wspace=0.25, subplot_spec=outer[0])

# Panel a: 2 clean unstriped boxplots + jittered scatter — x = No genetic support vs GWAS + QTL (H4 >= 0.5), y = SpatialDM -log10(P)
ax_a = fig.add_subplot(row1[0])
rew["x_sdm"] = -np.log10(np.clip(rew["p_mwu"].astype(float), 1e-20, 1.0))
rew["is_coloc"] = [(d, ga) in coloc_set or (d, gb) in coloc_set for d, ga, gb in zip(rew["disease"], rew["gene_a"], rew["gene_b"])]

v_bg  = rew[~rew["is_gwas"]]["x_sdm"].dropna().values
v_sup = rew[rew["is_coloc"]]["x_sdm"].dropna().values
p_sup = mannwhitneyu(v_sup, v_bg, alternative="greater").pvalue

rng_a = np.random.default_rng(17)
a_groups = [
    (v_bg,  C_BG,   f"No genetic\nsupport\n(n={len(v_bg):,})",     1000, 5.5, 0.24),
    (v_sup, C_TEAL, f"GWAS + QTL\n(H4 ≥ 0.5)\n(n={len(v_sup)})",   len(v_sup), 7.5, 0.40),
]
ax_a.axhline(2.0, color=MUT, ls="--", lw=0.8, zorder=1)
ax_a.text(-0.48, 2.18, "FDR < 0.05", fontsize=5.6, color=MUT, ha="left", va="bottom")
n_sig_a = int(len(sig_coloc_pairs))
ax_a.text(1.48, 2.22, f"{n_sig_a} pairs\nFDR < 0.05", fontsize=5.8, fontweight="bold", color=C_TEAL, ha="right", va="bottom",
          bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.82), zorder=5)

for xi, (arr, col, lbl, n_pts, sz, alp) in enumerate(a_groups):
    pts = rng_a.choice(arr, size=min(n_pts, len(arr)), replace=False) if len(arr) > n_pts else arr
    pts_c = np.clip(pts, 0, 11.2)
    jx = xi + rng_a.uniform(-0.20, 0.20, size=len(pts_c))
    ax_a.scatter(jx, pts_c, s=sz, color=col, alpha=alp, linewidths=0, rasterized=True, zorder=2)
    ax_a.boxplot([np.clip(arr, 0, 11.2)], positions=[xi], widths=0.44, patch_artist=True, showfliers=False,
                 medianprops=dict(color=INK, lw=1.4),
                 boxprops=dict(facecolor=col, edgecolor=INK, lw=0.8, alpha=0.88),
                 whiskerprops=dict(color=INK, lw=0.8), capprops=dict(color=INK, lw=0.8), zorder=3)
    ax_a.text(xi, np.median(arr) + 0.14, f"{np.median(arr):.2f}", ha="center", va="bottom",
              fontsize=6.3, fontweight="bold", color=INK, zorder=5)

ax_a.plot([0, 0, 1, 1], [11.6, 11.95, 11.95, 11.6], color=INK, lw=0.85, zorder=4)
ax_a.text(0.5, 12.10, f"P = {p_sup:.1e} {_pstars(p_sup)}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK)

ax_a.set_xlim(-0.55, 1.55)
ax_a.set_ylim(-0.2, 13.3)
ax_a.set_yticks([0, 2, 4, 6, 8, 10])
ax_a.set_xticks([0, 1])
ax_a.set_xticklabels([g[2] for g in a_groups], fontsize=6.5, color=INK)
ax_a.set_ylabel("SpatialDM disease vs healthy (−log10 P)", fontsize=7.6, color=INK)
ax_a.set_title("Genetic support enriches rewired CCC", fontsize=7.8, fontweight="bold", color=INK, loc="left", pad=8)
ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)
ax_a.grid(axis="y", color=GRID, lw=0.5); ax_a.set_axisbelow(True)
ax_a.text(-0.18, 1.07, "a", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel b (NEW): Same y-axis — Indication-matched FDA-approved drugs (No FDA drug vs FDA small mol. vs FDA mAb/ADC)
ax_drug = fig.add_subplot(row1[1])
def _split_g(s):
    return [g.strip().upper() for g in str(s).replace("+", "_").split("_") if g.strip()]

app_ot = ot_drugs[ot_drugs["stage_rank"] >= 4].copy()
def _drug_mask(sub_df):
    d2g = sub_df.groupby("disease")["gene"].apply(set).to_dict()
    ha = np.array([any(g in d2g.get(dis, set()) for g in _split_g(ga)) for dis, ga in zip(rew["disease"], rew["gene_a"])])
    hb = np.array([any(g in d2g.get(dis, set()) for g in _split_g(gb)) for dis, gb in zip(rew["disease"], rew["gene_b"])])
    return ha | hb

m_fda_all = _drug_mask(app_ot)
m_fda_mab = _drug_mask(app_ot[app_ot["drug_type"].isin(["Antibody", "Antibody drug conjugate"])])
m_fda_bio = _drug_mask(app_ot[app_ot["drug_type"].isin(["Antibody", "Antibody drug conjugate", "Protein"])])
m_fda_sm  = _drug_mask(app_ot[app_ot["drug_type"] == "Small molecule"]) & (~m_fda_bio)

mab_sub = rew.loc[m_fda_mab, ["disease", "pair", "x_sdm"]].dropna().reset_index(drop=True)
v_nodrug = rew.loc[~m_fda_all, "x_sdm"].dropna().values
v_sm     = rew.loc[m_fda_sm,   "x_sdm"].dropna().values
v_mab    = mab_sub["x_sdm"].values

p_sm  = mannwhitneyu(v_sm,  v_nodrug, alternative="two-sided").pvalue
p_mab = mannwhitneyu(v_mab, v_nodrug, alternative="two-sided").pvalue

rng_d = np.random.default_rng(23)
d_groups = [
    (v_nodrug, C_BG,      f"No FDA\ndrug\n(n={len(v_nodrug):,})",  1000, 5.5, 0.24),
    (v_sm,     "#8FA8BE", f"FDA small\nmol.\n(n={len(v_sm)})",      len(v_sm), 7.0, 0.35),
    (v_mab,    C_UP,      f"FDA mAb /\nADC\n(n={len(v_mab)})",      len(v_mab), 8.5, 0.45),
]
ax_drug.axhline(2.0, color=MUT, ls="--", lw=0.8, zorder=1)

mab_jx, mab_yc = None, None
for xi, (arr, col, lbl, n_pts, sz, alp) in enumerate(d_groups):
    pts = rng_d.choice(arr, size=min(n_pts, len(arr)), replace=False) if len(arr) > n_pts else arr
    pts_c = np.clip(pts, 0, 11.2)
    jx = xi + rng_d.uniform(-0.20, 0.20, size=len(pts_c))
    if xi == 2:
        mab_jx, mab_yc = jx, pts_c
    ax_drug.scatter(jx, pts_c, s=sz, color=col, alpha=alp, linewidths=0, rasterized=True, zorder=2)
    ax_drug.boxplot([np.clip(arr, 0, 11.2)], positions=[xi], widths=0.46, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.4),
                    boxprops=dict(facecolor=col, edgecolor=INK, lw=0.8, alpha=0.88),
                    whiskerprops=dict(color=INK, lw=0.8), capprops=dict(color=INK, lw=0.8), zorder=3)
    ax_drug.text(xi, np.median(arr) + 0.14, f"{np.median(arr):.2f}", ha="center", va="bottom",
                 fontsize=6.3, fontweight="bold", color=INK, zorder=5)

# Label top 2 FDA mAb pairs cleanly to the left of column 2
top2_specs = [
    ("IBD",         "CDH1|ITGB7", "Vedolizumab\n(ITGB7, IBD)",     (1.52, 11.15)),
    ("Lung_cancer", "CD80|CTLA4", "Ipilimumab\n(CTLA4, Lung)",     (1.52, 9.75)),
]
for dis_k, pr_k, txt_lbl, (tx, ty) in top2_specs:
    hit_idx = mab_sub.index[(mab_sub["disease"] == dis_k) & (mab_sub["pair"] == pr_k)]
    if len(hit_idx):
        hi = int(hit_idx[0])
        px, py = float(mab_jx[hi]), float(mab_yc[hi])
        ax_drug.scatter([px], [py], s=22, color=C_UP, edgecolor=INK, lw=0.75, zorder=6)
        ax_drug.annotate(
            txt_lbl, xy=(px, py), xytext=(tx, ty), textcoords="data",
            ha="right", va="center", fontsize=5.8, fontweight="bold", color=INK,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=2.5),
            zorder=7,
        )

# Brackets: 0 vs 1 (NS, placed neatly below top-2 callouts) and 0 vs 2 (****)
ax_drug.plot([0, 0, 1, 1], [8.55, 8.85, 8.85, 8.55], color=MUT, lw=0.75, zorder=4)
ax_drug.text(0.5, 8.95, "NS", ha="center", va="bottom", fontsize=6.0, color=MUT)
ax_drug.plot([0, 0, 2, 2], [11.75, 12.10, 12.10, 11.75], color=INK, lw=0.85, zorder=4)
ax_drug.text(1.0, 12.22, f"P = {p_mab:.1e} {_pstars(p_mab)}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK)

ax_drug.set_xlim(-0.55, 2.55)
ax_drug.set_ylim(-0.2, 13.3)
ax_drug.set_yticks([0, 2, 4, 6, 8, 10])
ax_drug.set_xticks([0, 1, 2])
ax_drug.set_xticklabels([g[2] for g in d_groups], fontsize=6.5, color=INK)
ax_drug.set_ylabel("SpatialDM disease vs healthy (−log10 P)", fontsize=7.6, color=INK)
ax_drug.set_title("FDA-approved biologics hit rewired CCC", fontsize=7.8, fontweight="bold", color=INK, loc="left", pad=8)
ax_drug.spines["top"].set_visible(False); ax_drug.spines["right"].set_visible(False)
ax_drug.grid(axis="y", color=GRID, lw=0.5); ax_drug.set_axisbelow(True)
ax_drug.text(-0.16, 1.07, "b", transform=ax_drug.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel c: Continuous signed cis-QTL effect size vs SpatialDM Δz (127 signed FDR < 0.05 pairs)
ax_c = fig.add_subplot(row1[2])
ax_c.axhline(0, color=MUT, ls="--", lw=0.85, zorder=1)
ax_c.axvline(0, color=MUT, ls="--", lw=0.85, zorder=1)
ax_c.axvspan(0.0, 1.40, ymin=55.0/102.0, ymax=1.0, color="#FBF3F2", alpha=0.65, zorder=0)
ax_c.axvspan(-1.08, 0.0, ymin=0.0, ymax=55.0/102.0, color="#F2F6FB", alpha=0.65, zorder=0)

y_clip = np.clip(qdf_s["delta_z"].values, -52, 46)
rng_c = np.random.default_rng(7)
x_jit = qdf_s["signed_qtl_beta"].values + rng_c.uniform(-0.008, 0.008, size=len(qdf_s))

for idx, (_, r) in enumerate(qdf_s.iterrows()):
    if r["is_up"] and r["delta_z"] > 0:
        col, sz, alp = C_UP, 34, 0.90
    elif r["is_dn"] and r["delta_z"] < 0:
        col, sz, alp = C_DN, 34, 0.88
    else:
        col, sz, alp = "#9AA0AC", 20, 0.72
    ax_c.scatter(x_jit[idx], y_clip[idx], s=sz, color=col, alpha=alp, edgecolor="white", lw=0.4, zorder=3)

CALLOUTS_C = [
    ("Colorectal_cancer",  "CDH1|ITGA2",    "CDH1→ITGA2\n(CRC; Tumour→Tumour)",       (10, -4),  "left"),
    ("Dermatitis",         "CCL19|CCR7",    "CCL19→CCR7\n(Derm; Fibro/DC→T cell)",     (16, 18),  "left"),
    ("IBD",                "RSPO3|LGR4",    "RSPO3→LGR4\n(IBD; Fibro→Crypt epi.)",     (-4, 30),  "right"),
    ("Alzheimers_disease", "APP|TREM2",     "APP→TREM2\n(AD; Neuron→Microglia)",       (-18, 12), "right"),
    ("Colorectal_cancer",  "NTN4|UNC5B",    "NTN4→UNC5B\n(CRC; Stroma→Tumour)",        (44, 6),   "left"),
    ("Breast_cancer",      "NTN4|NTRK2",    "NTN4→NTRK2 (Breast)",                     (12, -2),  "left"),
    ("Breast_cancer",      "TGFB1|TGFBR2",  "TGFB1→TGFBR2 (Breast)",                   (14, -14), "left"),
    ("IBD",                "PDGFB|PDGFRB",  "PDGFB→PDGFRB (IBD)",                      (-6, -16), "center"),
    ("IBD",                "LAMC1|ITGAV",   "LAMC1→ITGAV (IBD)",                       (-10, -2), "right"),
]
q_idx_map = {(r["disease"], r["pair"]): i for i, (_, r) in enumerate(qdf_s.iterrows())}
for dis, pr, lbl, (dx, dy), ha_s in CALLOUTS_C:
    if (dis, pr) in q_idx_map:
        i0 = q_idx_map[(dis, pr)]
        is_ntn = pr.startswith("NTN4|")
        ax_c.annotate(
            lbl, xy=(x_jit[i0], y_clip[i0]),
            xytext=(dx, dy), textcoords="offset points", ha=ha_s, va="center",
            fontsize=5.3, fontweight="bold" if (pr in ("CDH1|ITGA2","CCL19|CCR7","APP|TREM2") or is_ntn) else "normal",
            color=(C_UP if dis == "Colorectal_cancer" else C_DN) if is_ntn else INK,
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.48), zorder=5,
        )

ax_c.text(0.05, 44.5, f"Concordant Risk-UP\n({n_up_pos}/{n_up_tot} gained in disease)\n→ Blockable targets",
          fontsize=5.9, fontweight="bold", color=C_UP, va="top", ha="left")
ax_c.text(-1.02, -52.5, f"Concordant Risk-DOWN\n({n_dn_neg}/{n_dn_tot} = {100*n_dn_neg/n_dn_tot:.0f}% lost in disease)\n→ Protective (avoid blocking)",
          fontsize=5.9, fontweight="bold", color=C_DN, va="bottom", ha="left")
ax_c.text(-1.02, 44.5, f"Spearman ρ = {rho_c:+.2f}, P = {p_rho_c:.1e}\n({len(qdf_s)} signed; {n_unk_tot} unsigned omitted)",
          fontsize=5.7, color=MUT, va="top", ha="left")

ax_c.set_xlim(-1.06, 1.38); ax_c.set_ylim(-55, 47)
ax_c.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax_c.set_xticklabels(["−1.0", f"−0.5\n← Risk-DOWN (n={n_dn_tot})", "0", f"+0.5\nRisk-UP (n={n_up_tot}) →", "+1.0"], fontsize=6.1, color=INK)
ax_c.set_xlabel("Risk-allele cis-QTL effect size (sign[GWAS β] × QTL β, SD)", fontsize=7.2, color=INK)
ax_c.set_ylabel("Disease vs Healthy SpatialDM Δz", fontsize=7.6, color=INK)
ax_c.set_title(f"Signed cis-QTL effect vs SpatialDM Δz (n={len(qdf_s)} signed pairs)", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=8)
ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)
ax_c.grid(color=GRID, lw=0.5); ax_c.set_axisbelow(True)
ax_c.text(-0.11, 1.07, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── ROW 2: Panel d — Spatial showcase of Top-Right Concordant Risk-UP niches (3 organs × Healthy vs Disease) ──
from matplotlib.lines import Line2D
row2_sp = gridspec.GridSpecFromSubplotSpec(1, 3, wspace=0.14, subplot_spec=outer[1])

def _plot_lr_spatial(ax, xy, va, vb, title_s, sub_s, thr_a=0.0, thr_b=0.0, pt_s=1.8, shared_span=None, sb_len=None, sb_lbl=None):
    ma = va > thr_a
    mb = vb > thr_b
    mboth = ma & mb
    bg = (~ma) & (~mb)
    ax.scatter(xy[bg, 0], xy[bg, 1], s=max(0.7, pt_s * 0.5), color="#E5E8EE", alpha=0.55, linewidths=0, rasterized=True, zorder=1)
    ax.scatter(xy[ma & ~mb, 0], xy[ma & ~mb, 1], s=pt_s, color="#3B6FA0", alpha=0.72, linewidths=0, rasterized=True, zorder=2)
    ax.scatter(xy[mb & ~ma, 0], xy[mb & ~ma, 1], s=pt_s * 1.15, color="#C98A2E", alpha=0.82, linewidths=0, rasterized=True, zorder=3)
    ax.scatter(xy[mboth, 0], xy[mboth, 1], s=pt_s * 1.65, color="#B23A48", alpha=0.95, linewidths=0, rasterized=True, zorder=4)
    cx = 0.5 * (xy[:, 0].min() + xy[:, 0].max())
    cy = 0.5 * (xy[:, 1].min() + xy[:, 1].max())
    span = shared_span if shared_span is not None else 0.54 * max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])))
    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy + span, cy - span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#D8DCE4"); sp.set_linewidth(0.6)
    ax.set_title(title_s, fontsize=7.0, fontweight="bold", color=INK, pad=3)
    ax.text(0.03, 0.03, sub_s, transform=ax.transAxes, fontsize=5.3, color=INK, ha="left", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.86))
    if sb_len is not None and sb_lbl is not None:
        x1 = cx + span * 0.90
        x0 = x1 - sb_len
        y_bar = cy + span * 0.87
        ax.plot([x0, x1], [y_bar, y_bar], color=INK, lw=1.8, solid_capstyle="butt", zorder=8)
        ax.text(0.5 * (x0 + x1), y_bar - span * 0.03, sb_lbl, ha="center", va="bottom",
                fontsize=5.2, fontweight="bold", color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.82), zorder=8)

SP_SPECS = [
    ("Dermatitis (Xenium 5K, zenodo:20388042): CCL19→CCR7 [Fibro/DC → T cell]",
     (derm_h_xy, derm_h_a, derm_h_b, "Healthy skin", "patient_H8 (z = −1.7)"),
     (derm_d_xy, derm_d_a, derm_d_b, "Dermatitis",   "patient_DM21 (z = +216.6)"),
     "CCL19+", "CCR7+", 0.0, 0.0, 1.8, 1000.0, "1 mm"),
    ("Alzheimer's (Visium, GSE263034 frontal cortex): APP→TREM2 [Neuron → Microglia]",
     (ad_h_xy,   ad_h_a,   ad_h_b,   "Healthy frontal cortex", "GSM8184321 (z = −2.6)"),
     (ad_d_xy,   ad_d_a,   ad_d_b,   "Alzheimer's (nAD)",      "GSM8184314 (z = +11.5)"),
     "APP hi", "TREM2+", 0.65, 0.0, 2.8, 806.2, "1 mm"),
    ("Colorectal ca. (Visium HD, GSE280315): CDH1→ITGA2 [Tumour → Tumour]",
     (crc_h_xy,  crc_h_a,  crc_h_b,  "Healthy colon",  "GSM8594571 (z = −1.1)"),
     (crc_d_xy,  crc_d_a,  crc_d_b,  "Colorectal ca.", "GSM8594568 (z = +32.8)"),
     "CDH1+", "ITGA2+", 0.0, 0.0, 1.0, 3768.0, "1 mm"),
]

ax_d_first = None
for gi, (grp_title, h_tup, d_tup, la, lb, qa, qb, pts, sb_len, sb_lbl) in enumerate(SP_SPECS):
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, wspace=0.05, subplot_spec=row2_sp[gi])
    ax_h = fig.add_subplot(sub_gs[0])
    ax_d2 = fig.add_subplot(sub_gs[1])
    if gi == 0:
        ax_d_first = ax_h
    sh_span = 0.54 * max(
        float(np.ptp(h_tup[0][:, 0])), float(np.ptp(h_tup[0][:, 1])),
        float(np.ptp(d_tup[0][:, 0])), float(np.ptp(d_tup[0][:, 1])),
    )
    pooled_a = np.concatenate([h_tup[1], d_tup[1]])
    pooled_b = np.concatenate([h_tup[2], d_tup[2]])
    sh_ta = float(np.quantile(pooled_a[pooled_a > 0], qa)) if (qa > 0 and (pooled_a > 0).any()) else 0.0
    sh_tb = float(np.quantile(pooled_b[pooled_b > 0], qb)) if (qb > 0 and (pooled_b > 0).any()) else 0.0
    _plot_lr_spatial(ax_h,  h_tup[0], h_tup[1], h_tup[2], h_tup[3], h_tup[4], thr_a=sh_ta, thr_b=sh_tb, pt_s=pts, shared_span=sh_span, sb_len=sb_len, sb_lbl=sb_lbl)
    _plot_lr_spatial(ax_d2, d_tup[0], d_tup[1], d_tup[2], d_tup[3], d_tup[4], thr_a=sh_ta, thr_b=sh_tb, pt_s=pts, shared_span=sh_span, sb_len=sb_len, sb_lbl=sb_lbl)
    ax_h.text(1.025, 1.13, grp_title, transform=ax_h.transAxes, ha="center", va="bottom",
              fontsize=7.3, fontweight="bold", color=INK)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3B6FA0", markersize=4.5, label=la),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#C98A2E", markersize=4.5, label=lb),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#B23A48", markersize=5.0, label="Both"),
    ]
    ax_d2.legend(handles=handles, loc="upper right", ncol=3, frameon=True, facecolor="white",
                 edgecolor="#D8DCE4", fontsize=5.0, handletextpad=0.15, columnspacing=0.45, borderpad=0.25)

ax_d_first.text(-0.18, 1.15, "d", transform=ax_d_first.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# ── ROW 3: Panels e (Unbiased PROGENy matrix) + f (OmniPath TF validation & Single-cell um decay side-by-side) ──
# Use a 0.22 left spacer column so Panel e's circuit labels never clip the left margin!
row3 = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[0.22, 1.24, 1.54], wspace=0.34, subplot_spec=outer[2])

# Panel e: Unbiased PROGENy perturbation-derived pathway activation across genetically anchored disease circuits
ax_e = fig.add_subplot(row3[1])
PROGENY_COLS = ["NFkB", "TNFa", "JAK-STAT", "TGFb", "MAPK", "EGFR", "Hypoxia", "WNT", "p53", "Trail"]
E_CIRCUITS = [
    # Inflammatory / Immune
    ("Dermatitis",         "CCL19|CCR7",        "Derm: CCL19→CCR7"),
    ("Dermatitis",         "IL15|IL2RB",        "Derm: IL15→IL2RB"),
    ("IBD",                "TNFSF11|TNFRSF11A", "IBD: TNFSF11→TNFRSF11A"),
    # Fibrotic / ECM / TGFb
    ("Breast_cancer",      "TGFB1|TGFBR2",      "Breast: TGFB1→TGFBR2"),
    ("Colorectal_cancer",  "COL10A1|ITGA1",     "CRC: COL10A1→ITGA1"),
    ("IBD",                "LAMC1|ITGAV",       "IBD: LAMC1→ITGAV"),
    # Pro-survival / Tumour MAPK vs Trail/p53
    ("Colorectal_cancer",  "CDH1|ITGA2",        "CRC: CDH1→ITGA2"),
    ("Colorectal_cancer",  "NTN4|UNC5B",        "CRC: NTN4→UNC5B"),
    ("Colorectal_cancer",  "BMP2|ACVR2A",       "CRC: BMP2→ACVR2A"),
    ("Breast_cancer",      "NTN4|NTRK2",        "Breast: NTN4→NTRK2"),
    # Neuro-immune TREM2 (AD)
    ("Alzheimers_disease", "APP|TREM2",         "AD: APP→TREM2"),
    ("Alzheimers_disease", "APOE|TREM2",        "AD: APOE→TREM2"),
]
prog_dis = prog_sum[prog_sum["state"] == "Disease"].copy()
mat_e = np.zeros((len(E_CIRCUITS), len(PROGENY_COLS)), dtype=float)
pmat_e = np.ones((len(E_CIRCUITS), len(PROGENY_COLS)), dtype=float)
row_lbls_e = []
for ri, (coh, pr, lbl) in enumerate(E_CIRCUITS):
    sub = prog_dis[(prog_dis["cohort"] == coh) & (prog_dis["pair"] == pr)]
    if len(sub):
        r0 = sub.iloc[0]
        row_lbls_e.append(f"{lbl} ({int(r0['n_st'])}st)")
        for ci, pw in enumerate(PROGENY_COLS):
            mat_e[ri, ci] = float(r0[f"P_{pw}"])
            pv = r0.get(f"pval_P_{pw}", np.nan)
            pmat_e[ri, ci] = float(pv) if pd.notna(pv) else 1.0
    else:
        row_lbls_e.append(lbl)

im_e = ax_e.imshow(np.clip(mat_e, -6.0, 6.0), cmap="RdBu_r", vmin=-6.0, vmax=6.0, aspect="auto", interpolation="nearest")
for ri in range(len(E_CIRCUITS)):
    for ci in range(len(PROGENY_COLS)):
        val = mat_e[ri, ci]
        pv = pmat_e[ri, ci]
        st = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
        if st:
            txt_c = "white" if abs(val) >= 3.2 else INK
            ax_e.text(ci, ri, st, ha="center", va="center", fontsize=6.2, fontweight="bold", color=txt_c)

# Thin horizontal module separators
for sep_r in [2.5, 5.5, 9.5]:
    ax_e.axhline(sep_r, color="white", lw=1.6, zorder=4)
    ax_e.axhline(sep_r, color=MUT, lw=0.5, ls="--", zorder=5)

ax_e.set_xticks(np.arange(len(PROGENY_COLS)))
ax_e.set_xticklabels(PROGENY_COLS, fontsize=6.4, fontweight="bold", rotation=38, ha="right", color=INK)
ax_e.set_yticks(np.arange(len(E_CIRCUITS)))
ax_e.set_yticklabels(row_lbls_e, fontsize=6.0, color=INK)
ax_e.set_title("Unbiased PROGENy activation (prox. vs dist.; * P<0.05, ** <0.01, *** <1e-3)", fontsize=7.2, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_e.spines.values():
    sp.set_edgecolor("#D0D4DD"); sp.set_linewidth(0.7)

# Sleek vertical colorbar on the right edge of Panel e (zero bottom clipping)
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
cax_e = inset_axes(ax_e, width="3.5%", height="68%", loc="center left", bbox_to_anchor=(1.025, 0.0, 1.0, 1.0), bbox_transform=ax_e.transAxes, borderpad=0)
cb_e = plt.colorbar(im_e, cax=cax_e, orientation="vertical")
cb_e.set_ticks([-6, -3, 0, 3, 6])
cb_e.ax.tick_params(labelsize=5.5, length=2, pad=1.5)
cb_e.set_label("Median PROGENy ULM t-stat", fontsize=5.6, color=INK, labelpad=2)
ax_e.text(-0.46, 1.06, "e", transform=ax_e.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Panel f: Left = Independent OmniPath Receptor -> CollecTRI TF Cognate Validation (39 unique cohort-receptors);
#          Right = Single-cell within-cell-type physical distance decay in um (Xenium 5K Dermatitis, CCR7+ T cells)
f_gs = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.05, 1.00], wspace=0.30, subplot_spec=row3[2])
ax_f1 = fig.add_subplot(f_gs[0])
ax_f2 = fig.add_subplot(f_gs[1])

rec_b = tf_bench.groupby(["cohort", "receptor"])[["cog_abs_t", "non_abs_t"]].mean().reset_index()
p_tf_b = wilcoxon(rec_b["cog_abs_t"], rec_b["non_abs_t"], alternative="greater").pvalue
pct_tf_gt = 100.0 * (rec_b["cog_abs_t"] > rec_b["non_abs_t"]).mean()

lim_lo = 0.28
lim_hi = max(rec_b["cog_abs_t"].max(), rec_b["non_abs_t"].max()) + 0.14
ax_f1.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=MUT, ls="--", lw=0.85, zorder=1)
ax_f1.fill_between([lim_lo, lim_hi], [lim_lo, lim_hi], [lim_hi, lim_hi], color="#FBF3F2", alpha=0.55, zorder=0)

above = rec_b["cog_abs_t"] > rec_b["non_abs_t"]
ax_f1.scatter(rec_b.loc[~above, "non_abs_t"], rec_b.loc[~above, "cog_abs_t"], s=20, color="#9AA0AC", alpha=0.72, edgecolor="white", lw=0.4, zorder=3)
ax_f1.scatter(rec_b.loc[above, "non_abs_t"], rec_b.loc[above, "cog_abs_t"], s=28, color=C_UP, alpha=0.88, edgecolor="white", lw=0.4, zorder=4)

TF_CALLOUTS = [
    ("Breast_cancer",     "FZD4",   "FZD4 (Breast)",   (8, 2),    "left"),
    ("Colorectal_cancer", "ACVR2A", "ACVR2A (CRC)",    (-10, 12), "right"),
    ("Colorectal_cancer", "ITGA6",  "ITGA6 (CRC)",     (10, -2),  "left"),
    ("Breast_cancer",     "TGFBR2", "TGFBR2 (Breast)", (16, -24), "left"),
    ("Breast_cancer",     "NOTCH2", "NOTCH2 (Breast)", (-12, -2), "right"),
    ("Dermatitis",        "IL2RB",  "IL2RB (Derm)",    (-8, 10),  "right"),
    ("Colorectal_cancer", "ITGA2",  "ITGA2 (CRC)",     (12, 6),   "left"),
]
for coh_k, rec_k, lbl_k, (dx, dy), ha_k in TF_CALLOUTS:
    sub_r = rec_b[(rec_b["cohort"] == coh_k) & (rec_b["receptor"] == rec_k)]
    if len(sub_r):
        rx, ry = float(sub_r["non_abs_t"].iloc[0]), float(sub_r["cog_abs_t"].iloc[0])
        ax_f1.annotate(lbl_k, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                       ha=ha_k, va="center", fontsize=5.2, color=INK,
                       arrowprops=dict(arrowstyle="-", color="#888", lw=0.45), zorder=6)

ax_f1.text(0.04, 0.94, f"{int(above.sum())}/{len(rec_b)} ({pct_tf_gt:.0f}%) cognate > non-cognate\nPaired Wilcoxon P = {p_tf_b:.1e} {_pstars(p_tf_b)}",
           transform=ax_f1.transAxes, fontsize=5.7, fontweight="bold", color=C_UP, va="top", ha="left")
ax_f1.set_xlim(lim_lo, lim_hi); ax_f1.set_ylim(lim_lo, lim_hi)
ax_f1.set_xlabel("Non-cognate CollecTRI TFs (mean |t|)", fontsize=6.6, color=INK)
ax_f1.set_ylabel("OmniPath cognate TFs (mean |t|)", fontsize=6.6, color=INK)
ax_f1.set_title("OmniPath Receptor→TF validation (39 unique receptors)", fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=6)
ax_f1.spines["top"].set_visible(False); ax_f1.spines["right"].set_visible(False)
ax_f1.grid(color=GRID, lw=0.5); ax_f1.set_axisbelow(True)
ax_f1.text(-0.20, 1.07, "f", transform=ax_f1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

# Bottom of f: Single-cell strictly within-cell-type (CCR7+ T cells) physical distance decay in um (Xenium 5K Dermatitis)
BIN_ORD = ["0–25", "25–50", "50–100", ">100"]
xb = np.arange(len(BIN_ORD))
ax_f2.axhline(0, color=MUT, ls="--", lw=0.75, zorder=1)
SC_CURVES = [
    ("Cognate CCL19+ senders",     "P_NFkB", "Cognate CCL19+ → PROGENy NF-κB", C_UP,     "-",  "o", 1.9),
    ("Cognate CCL19+ senders",     "P_TNFa", "Cognate CCL19+ → PROGENy TNFα",  C_PURP,   "-",  "s", 1.7),
    ("Control CCL19- fibroblasts", "P_NFkB", "Control CCL19− fibro → NF-κB",   "#7A8291","--", "^", 1.4),
]
for cond_s, col_s, lbl_s, color_s, ls_s, mk_s, lw_s in SC_CURVES:
    sub_c = sc_dec[sc_dec["condition"] == cond_s]
    means, sems = [], []
    for bl in BIN_ORD:
        vals = sub_c.loc[sub_c["bin"] == bl, col_s].dropna().values
        means.append(float(np.mean(vals)) if len(vals) else np.nan)
        sems.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
    ax_f2.errorbar(xb, means, yerr=sems, color=color_s, ls=ls_s, marker=mk_s, ms=4.2, lw=lw_s, capsize=2.0, label=lbl_s, zorder=4)

ax_f2.set_xticks(xb)
ax_f2.set_xticklabels([f"{b} µm" for b in BIN_ORD], fontsize=6.3, color=INK)
ax_f2.set_xlabel("Physical distance from sender to CCR7+ T cell (µm)", fontsize=6.6, color=INK)
ax_f2.set_ylabel("PROGENy score Δ\n(within CCR7+ T cells)", fontsize=6.6, color=INK)
ax_f2.set_title("Single-cell within-T-cell decay (Xenium 5K Derm, n=8)", fontsize=7.5, fontweight="bold", color=INK, loc="left", pad=5)
ax_f2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=5.3)
ax_f2.spines["top"].set_visible(False); ax_f2.spines["right"].set_visible(False)
ax_f2.grid(axis="y", color=GRID, lw=0.5); ax_f2.set_axisbelow(True)
ax_f2.text(-0.20, 1.07, "g", transform=ax_f2.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left", color=INK)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"FIG3.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print(f"Saved 6-panel (a-f) FIG3.{{png,pdf,svg}} -> {OUT}")

# ── Standalone Extended Data panel: Visium HD ITGA1 (rs830888) ligand switch ──
fig_g = plt.figure(figsize=(8.6, 6.4), dpi=300)
g_gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 0.92], width_ratios=[1.0, 1.0],
                         hspace=0.38, wspace=0.14, figure=fig_g, left=0.09, right=0.98, top=0.88, bottom=0.10)
ax_g1 = fig_g.add_subplot(g_gs[0, 0])
ax_g2 = fig_g.add_subplot(g_gs[0, 1])
ax_g3 = fig_g.add_subplot(g_gs[1, :])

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
    ax.set_title(title_str, fontsize=7.8, fontweight="bold", color=INK, loc="left", pad=3)
    ax.text(0.03, 0.03, subtitle_str, transform=ax.transAxes, fontsize=5.8, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D0D4DD", alpha=0.9))

_plot_switch_map(ax_g1, h_xy, h_g, "Healthy colon (Visium HD)", "GSE280313 GSM8594562\nCOL15A1→ITGA1 dominant")
_plot_switch_map(ax_g2, d_xy, d_g, "Colorectal cancer (Visium HD)", "GSE280313 GSM8594561\nCOL10A1→ITGA1 z = +150.3")

leg_g = [
    Line2D([], [], ls="", marker="o", color=C_DN, markersize=4.4, label="COL15A1 (homeo.)"),
    Line2D([], [], ls="", marker="o", color=C_UP, markersize=4.4, label="COL10A1 (stroma)"),
    Line2D([], [], ls="", marker="o", color=C_PURP, markersize=4.4, label="ITGA1 (GWAS)"),
]
ax_g1.legend(handles=leg_g, loc="upper left", bbox_to_anchor=(-0.03, 1.24), ncol=3,
             frameon=False, fontsize=6.4, handletextpad=0.2, columnspacing=0.8)
fig_g.suptitle("Spatial ligand switch on genetic driver ITGA1 (rs830888) in colorectal cancer",
               fontsize=9.2, fontweight="bold", color=INK, x=0.04, ha="left", y=0.97)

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
    ax_g3.scatter(jx, arr, s=6.5, color="#555", alpha=0.35, linewidths=0, zorder=3)

ax_g3.axhline(0, color=MUT, ls="--", lw=0.75)
ax_g3.set_xticks([0.36, 2.21])
ax_g3.set_xticklabels(["COL15A1→ITGA1\n(Δz=−35.8, FDR=0.037, 26/14 st)", "COL10A1→ITGA1\n(Δz=+20.2, FDR=3.9e−6, 25/8 st)"], fontsize=6.6, color=INK)
ax_g3.set_ylim(-24, 182)
ax_g3.set_ylabel("Section SpatialDM z", fontsize=7.2, color=INK)
ax_g3.set_title("ITGA1 ligand switch across HSA colon cohorts", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=4)
leg_g3 = [
    plt.Rectangle((0, 0), 1, 1, facecolor=C_DN, edgecolor=INK, lw=0.5, label="Healthy"),
    plt.Rectangle((0, 0), 1, 1, facecolor="#88B2D8", edgecolor=INK, lw=0.5, label="CRC (DOWN)"),
    plt.Rectangle((0, 0), 1, 1, facecolor=C_UP, edgecolor=INK, lw=0.5, label="CRC (UP)"),
]
ax_g3.legend(handles=leg_g3, loc="upper right", ncol=3, frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=5.8)
ax_g3.spines["top"].set_visible(False); ax_g3.spines["right"].set_visible(False)
ax_g3.grid(axis="y", color=GRID, lw=0.5); ax_g3.set_axisbelow(True)
for ext in ("png", "pdf"):
    fig_g.savefig(OUT / f"EDF_FIG3_ITGA1_SWITCH.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig_g)
print(f"Saved Extended Data panel EDF_FIG3_ITGA1_SWITCH.{{png,pdf}} -> {OUT}")

# ── Standalone Supplementary/EDF panel: Genetically anchored targets table (no misleading coarse cell-type column) ──
fig_tb, ax_tb = plt.subplots(figsize=(14.0, 6.2), dpi=300)
n_c = len(cdf)
n_blk = int((cdf["is_prot"] == 0).sum())
yc = np.array([n_c + 1.2 - i if i < n_blk else n_c - 0.8 - i for i in range(n_c)])
sep_y = n_c + 1.2 - n_blk + 0.05
ax_tb.axhline(sep_y, color="#9AA0AC", ls="--", lw=0.9, zorder=1)
ax_tb.text(-110, sep_y + 0.16, "Risk-UP / Switch (Blockable therapeutic candidates — narrow ≤15 organs listed first)",
           fontsize=7.2, fontweight="bold", color=C_UP, va="bottom")
ax_tb.text(-110, sep_y - 0.18, "Risk-DOWN (Protective homeostatic pathways — avoid systemic blocking)",
           fontsize=7.2, fontweight="bold", color=C_DN, va="top")

X_DZ0, X_DZ_SC = 22.0, 0.56
X_AG0, X_AG_SC = 48.0, 65.0
X_FP0, X_FP_SC = 88.0, 0.92
y_lo, y_hi = yc[-1] - 0.55, yc[0] + 0.55
ax_tb.plot([X_DZ0, X_DZ0], [y_lo, y_hi], color=INK, lw=0.75, zorder=2)
ax_tb.plot([X_AG0, X_AG0], [y_lo, y_hi], color="#D0D4DD", lw=0.65, zorder=1)
ax_tb.plot([X_FP0 + 15.0 * X_FP_SC, X_FP0 + 15.0 * X_FP_SC], [y_lo, y_hi], color=C_TEAL, ls="--", lw=0.9, zorder=2)

for i, (_, r) in enumerate(cdf.iterrows()):
    yi = yc[i]
    ax_tb.axhline(yi, color="#F3F4F7", lw=0.65, zorder=0)
    d_lab, d_col = DIS_META[r["disease"]]
    is_p = bool(r["is_prot"])
    ax_tb.text(-84, yi, d_lab, ha="right", va="center", fontsize=7.0, fontweight="bold", color=d_col)
    ax_tb.text(-46, yi, r["pair"], ha="right", va="center", fontsize=7.1, fontweight="bold", color=INK)
    g_lbl = "Protect" if is_p else ("Switch" if "Switch" in r["category"] else "Risk-UP")
    g_col = C_DN if is_p else C_UP
    ax_tb.text(-42, yi, f"{g_lbl} ({r['coloc_h4']:.2f})", ha="left", va="center", fontsize=6.8, fontweight="bold", color=g_col)
    dz = float(r["delta_z"])
    dz_c = C_UP if dz >= 0 else C_DN
    ax_tb.barh(yi, dz * X_DZ_SC, left=X_DZ0, height=0.52, color=dz_c, alpha=0.9, zorder=3)
    if dz >= 0:
        ax_tb.text(X_DZ0 + dz * X_DZ_SC + 1.0, yi, f"{dz:+.1f}", ha="left", va="center", fontsize=6.5, fontweight="bold", color=C_UP)
    else:
        ax_tb.text(X_DZ0 + dz * X_DZ_SC - 1.0, yi, f"{dz:+.1f}", ha="right", va="center", fontsize=6.5, fontweight="bold", color=C_DN)
    xh = X_AG0 + float(r["ag2_hlth"]) * X_AG_SC
    xd = X_AG0 + float(r["ag2_dis"])  * X_AG_SC
    ax_tb.plot([xh, xd], [yi, yi], color="#7B8290", lw=1.2, zorder=2)
    ax_tb.scatter([xh], [yi], s=28, color=C_DN, edgecolor="white", lw=0.4, zorder=4)
    ax_tb.scatter([xd], [yi], s=32, color=C_UP, edgecolor="white", lw=0.4, zorder=5)
    ax_tb.text(max(xh, xd) + 1.3, yi, f"{r['ag2_dis']:.2f}", ha="left", va="center", fontsize=6.3, color=INK)
    fp = int(r["fp"])
    fp_col = C_TEAL if fp <= 15 else C_CORAL
    ax_tb.barh(yi, fp * X_FP_SC, left=X_FP0, height=0.52, color=fp_col, alpha=0.9, zorder=3)
    ax_tb.text(X_FP0 + fp * X_FP_SC + 0.9, yi, f"{fp}", ha="left", va="center", fontsize=6.5,
               fontweight="bold" if fp <= 15 else "normal", color=C_TEAL if fp <= 15 else INK,
               bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85), zorder=4)
    drg = str(r["approved_blocker"])
    if "DENOSUMAB" in drg:
        d_txt, dc = "Denosumab (Repurp.)", C_TEAL
    elif "CEMIPLIMAB" in drg:
        d_txt, dc = "Anti-PD1 (mAb)", MUT
    else:
        d_txt, dc = ("Novel (safe)" if (not is_p and fp <= 15) else "Novel"), (C_TEAL if (not is_p and fp <= 15) else MUT)
    ax_tb.text(127, yi, d_txt, ha="left", va="center", fontsize=6.7,
               fontweight="bold" if "(safe)" in d_txt or "Denosumab" in d_txt else "normal", color=dc)

hy = yc[0] + 0.85
ax_tb.text(-84, hy, "Disease", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=MUT)
ax_tb.text(-46, hy, "CCC pair", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=MUT)
ax_tb.text(-42, hy, "GWAS–QTL (H4)", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
ax_tb.text(X_DZ0, hy, "SpatialDM Δz (D − H)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
ax_tb.text(X_AG0, hy, "HSA-AG2 (D red vs H blue)", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=C_PURP)
ax_tb.text(X_FP0, hy, "Healthy organs (≤15 safe)", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL)
ax_tb.text(127, hy, "Status", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=MUT)
ax_tb.set_xlim(-112, 152)
ax_tb.set_ylim(yc[-1] - 0.85, hy + 0.45)
ax_tb.set_xticks([]); ax_tb.set_yticks([])
ax_tb.set_title("Genetically anchored CCC targets: biological QTL direction, SpatialDM Δz, HSA-AG2 & spatial safety",
                fontsize=9.6, fontweight="bold", color=INK, loc="left", pad=8)
for sp in ax_tb.spines.values():
    sp.set_visible(False)
plt.tight_layout()
for ext in ("png", "pdf"):
    fig_tb.savefig(OUT / f"EDF_FIG3_TARGETS_TABLE.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig_tb)
print(f"Saved Supplementary/EDF table EDF_FIG3_TARGETS_TABLE.{{png,pdf}} -> {OUT}")

# ── Standalone Extended Data panel: Disease vs Healthy HSA-AG2 chromatin ──
fig_ed, ax_ed = plt.subplots(figsize=(5.8, 5.4), dpi=300)
ax_ed.plot([0, 0.46], [0, 0.46], color=MUT, ls="--", lw=0.9, zorder=1)
ax_ed.fill_between([0, 0.46], [0, 0.46], [0.46, 0.46], color="#FBF3F2", alpha=0.55, zorder=0)
ax_ed.fill_between([0, 0.46], [0, 0], [0, 0.46], color="#F2F6FB", alpha=0.45, zorder=0)
ax_ed.add_patch(plt.Rectangle((0, 0), 0.04, 0.04, facecolor="#E6E9EF", edgecolor="#9AA0AC", ls=":", lw=0.8, alpha=0.8, zorder=1))
ax_ed.text(0.02, 0.008, "<0.04", fontsize=5.8, color=MUT, ha="center", va="bottom", zorder=2)

bg_c = ctx[~ctx["is_rewired"]]
rw_c = ctx[ctx["is_rewired"]]
rw_snv = rw_c[~rw_c["is_indel"]]
rw_ind = rw_c[rw_c["is_indel"]]
ax_ed.scatter(bg_c["ag2_hlth_chrom_abs"], bg_c["ag2_dis_chrom_abs"], s=28, color="#B8C0CE", alpha=0.75, edgecolor="white", lw=0.35, label="No SpatialDM Δz (n=32)")
ax_ed.scatter(rw_snv["ag2_hlth_chrom_abs"], rw_snv["ag2_dis_chrom_abs"], s=46, color=C_PURP, alpha=0.92, edgecolor="white", lw=0.5, label="Sig. SpatialDM Δz (SNV)")
ax_ed.scatter(rw_ind["ag2_hlth_chrom_abs"], rw_ind["ag2_dis_chrom_abs"], s=56, marker="D", color=C_UP, alpha=0.95, edgecolor="white", lw=0.5, label="Sig. SpatialDM Δz (Indel *)")

for dis, gene, (dx, dy) in [
    ("IBD", "TNFSF11", (-56, -8)), ("Lung_cancer", "NRG1", (-38, 10)),
    ("IBD", "PDGFB", (8, 10)), ("IBD", "CCL21", (10, 8)),
    ("Colorectal_cancer", "PTGER4", (-44, 6)), ("IBD", "CCR1", (-42, -4)),
    ("Colorectal_cancer", "ITGA1", (12, -12)), ("Alzheimers_disease", "EGFR", (10, -6)),
    ("Breast_cancer", "NTN4", (-30, -16)), ("IBD", "ITGAL", (10, -8)),
    ("IBD", "IL6R", (10, -12)), ("IBD", "TNFSF15", (14, -10)), ("IBD", "IL23R", (14, -16)),
]:
    sub = rw_c[(rw_c["disease"] == dis) & (rw_c["gene"] == gene)]
    if len(sub):
        r0 = sub.iloc[0]
        lbl = f"{gene}*" if r0["is_indel"] else gene
        ax_ed.annotate(lbl, xy=(r0["ag2_hlth_chrom_abs"], r0["ag2_dis_chrom_abs"]), xytext=(dx, dy),
                       textcoords="offset points", fontsize=7.0, fontweight="bold",
                       color=C_UP if r0["is_indel"] else INK, arrowprops=dict(arrowstyle="-", color="#888", lw=0.55))

ax_ed.text(0.02, 0.43, "Amplified in Disease HSA cells\n(14/29 sig. QTL+AG2 drivers)", fontsize=7.0, fontweight="bold", color=C_UP, va="top")
ax_ed.text(0.44, 0.03, "Stronger in Healthy HSA cells\n(15/29; homeostatic loss)", fontsize=7.0, fontweight="bold", color=C_DN, ha="right", va="bottom")
ax_ed.set_xlim(-0.005, 0.46); ax_ed.set_ylim(-0.005, 0.46)
ax_ed.set_xlabel("AG2 chromatin impact in Matched Healthy HSA cells", fontsize=8.2, color=INK)
ax_ed.set_ylabel("AG2 chromatin impact in Disease HSA cells", fontsize=8.2, color=INK)
ax_ed.set_title("Disease vs Healthy HSA-AG2 (61 drivers, 260 pairs)", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=8)
ax_ed.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), frameon=True, facecolor="white", edgecolor="#D8DCE4", fontsize=6.8)
ax_ed.spines["top"].set_visible(False); ax_ed.spines["right"].set_visible(False)
ax_ed.grid(color=GRID, lw=0.5); ax_ed.set_axisbelow(True)
plt.tight_layout()
for ext in ("png", "pdf"):
    fig_ed.savefig(OUT / f"EDF_FIG3_AG2_chromatin.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig_ed)
print(f"Saved Extended Data panel EDF_FIG3_AG2_chromatin.{{png,pdf}} -> {OUT}")
