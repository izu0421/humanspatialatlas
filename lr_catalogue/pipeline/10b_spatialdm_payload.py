"""Add SpatialDM z to the public LR catalogue tables (run AFTER 10_web_payload.py).

The distance catalogue (stages 01-10) measures cell-resolution sections only. SpatialDM z is
scored on every atlas section, spots included, so it is joined here as its own block of columns
and never mixed into the distance statistics.

Inputs
  lr_atlas/pair_sample_long_v2.parquet   z per (gene_a, gene_b, section), decoys included; already
                                         restricted to the deduplicated ledger (lr_sections_v3)
  lr_atlas/lr_sections_v3.csv            section -> (source, accession, sample_id)
  hsa/runs/sample_manifest.csv           -> tissue_ontology_term_id
  cpdb/02_organ_rollup.csv               uberon -> organ, the catalogue's own hand-reviewed table
  hsa/runs/split_by_organ.py             the atlas rule, for terms the roll-up leaves unresolved

Statistics
  z        SpatialDM global z, as scored.
  z_norm   z standardised against the SAME section's decoy pairs (label 0): (z - mean) / sd.
           Identical to bench/paper_figs.normalise, which Fig. 2b uses. Raw z grows with the
           number of cells in a section; z_norm removes that section-level offset.
  frac_sig fraction of sections with z_norm > 2.576 (paper_figs.Z_SIG).

Outputs (in place, under hsa/lr_catalogue/tables)
  pairs.csv              + hsa_sdm_* columns, one value per pair row
  organs.csv             + hsa_sdm_n_sections, hsa_sdm_z_median, hsa_sdm_znorm_median, hsa_sdm_frac_sig
  by_organ/*.csv.gz      + the same four columns on every row
  spatialdm_organs.csv   every (pair, organ) with a z, including organs the distance
                         catalogue has no cell section for
  spatialdm_organ_index.csv  organ, pairs and sections scored, whether the organ has a distance
Re-running is safe: existing hsa_sdm_* columns are dropped before the join.
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LR = Path(__file__).resolve().parents[1]
HSA = LR.parent / "hsa"
Z_SIG = 2.576
SDM_ORGAN_COLS = ["hsa_sdm_n_sections", "hsa_sdm_z_median", "hsa_sdm_znorm_median", "hsa_sdm_frac_sig"]


def section_organs() -> pd.Series:
    sys.path.insert(0, str(HSA / "runs"))
    sys.path.insert(0, str(HSA))
    import split_by_organ  # noqa: E402

    led = pd.read_csv(LR / "lr_sections_v3.csv", low_memory=False)
    led = led[led.include.astype(bool)]
    man = pd.read_csv(HSA / "runs" / "sample_manifest.csv", low_memory=False)
    j = led[["stem", "source", "accession", "sample_id"]].merge(
        man, on=["source", "accession", "sample_id"], how="left", validate="one_to_one")
    roll = pd.read_csv(LR / "cpdb" / "02_organ_rollup.csv").set_index("uberon").organ
    cat = j.tissue_ontology_term_id.map(roll)
    atlas = pd.Series(split_by_organ.assign_organ_column(j).values, index=j.index)
    organ = cat.where(cat.notna() & cat.ne("unresolved"), atlas)
    organ = organ.replace({"unassigned": "unresolved"}).fillna("unresolved")
    return pd.Series(organ.values, index=j.stem.values, name="organ")


def load_long() -> pd.DataFrame:
    cols = ["gene_a", "gene_b", "label", "z", "sample", "accession"]
    t = pq.read_table(LR / "pair_sample_long_v2.parquet", columns=cols)
    d = t.to_pandas(categories=["gene_a", "gene_b", "sample", "accession"])
    d["z"] = d.z.astype("float32")
    d = d[np.isfinite(d.z)]
    base = d[d.label == 0].groupby("sample", observed=True).z.agg(["mean", "std"])
    m = d["sample"].map(base["mean"]).astype("float32")
    s = d["sample"].map(base["std"]).astype("float32").replace(0, np.nan)
    d["z_norm"] = (d.z - m) / s
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(HSA / "lr_catalogue" / "tables"))
    a = ap.parse_args()
    T = Path(a.tables)

    pairs = pd.read_csv(T / "pairs.csv", low_memory=False)
    pairs = pairs.drop(columns=[c for c in pairs.columns if c.startswith("hsa_sdm_")])
    keys = pairs[["hsa_gene_a", "hsa_gene_b"]].drop_duplicates()
    keys.columns = ["gene_a", "gene_b"]

    d = load_long()
    org = section_organs()
    missing = set(d["sample"].cat.categories) - set(org.index)
    assert not missing, f"{len(missing)} long-table sections have no ledger row"
    d["organ"] = d["sample"].map(org).astype("category")
    print(f"long table: {len(d):,} finite z rows, {d['sample'].nunique():,} sections, "
          f"{d.organ.nunique()} organs")

    d = d.merge(keys, on=["gene_a", "gene_b"], how="inner")
    d["gene_a"] = d.gene_a.astype(str)
    d["gene_b"] = d.gene_b.astype(str)
    d["sig"] = d.z_norm > Z_SIG

    g = d.groupby(["gene_a", "gene_b"])
    per_pair = pd.DataFrame({
        "hsa_sdm_n_sections": g["sample"].nunique(),
        "hsa_sdm_n_studies": g.accession.nunique(),
        "hsa_sdm_n_organs": g.organ.nunique(),
        "hsa_sdm_z_median": g.z.median(),
        "hsa_sdm_z_q1": g.z.quantile(0.25),
        "hsa_sdm_z_q3": g.z.quantile(0.75),
        "hsa_sdm_znorm_median": g.z_norm.median(),
        "hsa_sdm_frac_sig": g.sig.mean(),
    }).reset_index()
    # a pair may be scored twice in one section only if the long table repeats it; guard it
    rows_per = g.size()
    assert (rows_per.values == per_pair.hsa_sdm_n_sections.values).all(), \
        "a (pair, section) appears more than once in the long table"

    go = d.groupby(["gene_a", "gene_b", "organ"], observed=True)
    per_organ = pd.DataFrame({
        "hsa_sdm_n_sections": go["sample"].nunique(),
        "hsa_sdm_n_studies": go.accession.nunique(),
        "hsa_sdm_z_median": go.z.median(),
        "hsa_sdm_znorm_median": go.z_norm.median(),
        "hsa_sdm_frac_sig": go.sig.mean(),
    }).reset_index()

    rnd = {c: 3 for c in per_pair.columns if c.startswith("hsa_sdm_") and "n_" not in c}
    per_pair = per_pair.round(rnd)
    per_organ = per_organ.round({c: 3 for c in per_organ.columns if c.endswith(("median", "sig"))})

    # ---- pairs.csv ----------------------------------------------------------------------
    n0 = len(pairs)
    out = pairs.merge(per_pair, left_on=["hsa_gene_a", "hsa_gene_b"],
                      right_on=["gene_a", "gene_b"], how="left").drop(columns=["gene_a", "gene_b"])
    assert len(out) == n0
    _write(out, T / "pairs.csv")
    print(f"pairs.csv: {out.hsa_sdm_n_sections.notna().sum():,} of {n0:,} rows carry a SpatialDM z")

    # ---- organs.csv (distance-measured cells only; SDM joined onto them) ------------------
    pid = pairs[["pair_id", "hsa_gene_a", "hsa_gene_b"]]
    po = per_organ.merge(pid, left_on=["gene_a", "gene_b"], right_on=["hsa_gene_a", "hsa_gene_b"])
    po_small = po[["pair_id", "organ"] + SDM_ORGAN_COLS]
    orgs = pd.read_csv(T / "organs.csv", low_memory=False)
    orgs = orgs.drop(columns=[c for c in orgs.columns if c.startswith("hsa_sdm_")])
    n1 = len(orgs)
    orgs = orgs.merge(po_small, on=["pair_id", "organ"], how="left")
    assert len(orgs) == n1
    _write(orgs, T / "organs.csv")
    print(f"organs.csv: {orgs.hsa_sdm_n_sections.notna().sum():,} of {n1:,} measured cells carry a z")

    # ---- by_organ files -------------------------------------------------------------------
    k = per_organ[["gene_a", "gene_b", "organ"] + SDM_ORGAN_COLS]
    for p in sorted((T / "by_organ").glob("*.csv.gz")):
        t = pd.read_csv(p, low_memory=False)
        t = t.drop(columns=[c for c in t.columns if c.startswith("hsa_sdm_")])
        n2 = len(t)
        t = t.merge(k, left_on=["hsa_gene_a", "hsa_gene_b", "organ"],
                    right_on=["gene_a", "gene_b", "organ"], how="left").drop(columns=["gene_a", "gene_b"])
        assert len(t) == n2, p.name
        tmp = p.with_suffix(".tmp")
        with gzip.GzipFile(tmp, "wb", compresslevel=9, mtime=0) as fo:
            fo.write(t.to_csv(index=False).encode())
        os.replace(tmp, p)
    print(f"by_organ: {len(list((T / 'by_organ').glob('*.csv.gz')))} files updated")

    # ---- full per-organ SpatialDM table ---------------------------------------------------
    full = po[["pair_id", "organ", "hsa_gene_a", "hsa_gene_b", "hsa_sdm_n_sections", "hsa_sdm_n_studies",
               "hsa_sdm_z_median", "hsa_sdm_znorm_median", "hsa_sdm_frac_sig"]].sort_values(["pair_id", "organ"])
    _write(full, T / "spatialdm_organs.csv")
    cat_organs = set(pd.read_csv(T / "by_organ_index.csv").organ)
    # a small index so the page can list spot-only organs without loading the 12 MB table
    sidx = pd.DataFrame({
        "n_pairs": full.groupby("organ").pair_id.nunique(),
        "n_sections": d.groupby("organ", observed=True)["sample"].nunique(),
    }).dropna().astype(int).reset_index().rename(columns={"index": "organ"})
    sidx["has_distance"] = sidx.organ.isin(cat_organs).astype(int)
    sidx.sort_values("organ").to_csv(T / "spatialdm_organ_index.csv", index=False)
    print(f"spatialdm_organ_index.csv: {len(sidx)} organs, {int((sidx.has_distance == 0).sum())} spot-only")
    extra = sorted(set(full.organ) - cat_organs)
    print(f"spatialdm_organs.csv: {len(full):,} rows, {full.organ.nunique()} organs "
          f"({len(extra)} with no cell section in the distance catalogue: {', '.join(extra)})")


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
