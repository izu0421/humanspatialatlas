"""Add univariate Moran's I for gene A and gene B to the public LR catalogue (run AFTER 10b).

Moran's I asks whether ONE gene's expression is spatially clustered in a section (patches,
layers, compartments). It is scored per (gene, section) by score_moran.moran_one, on every
section in the deduplicated ledger, spots and cells alike, so like SpatialDM it is its own
block of columns and is never mixed into the distance statistics.

Raw I is close to a monotone function of detection rate within a section (rho ~ +0.8 in the
pilot): a gene detected in 60% of spots forms visible structure almost by construction, one
detected in 0.2% cannot. So two numbers are kept:

  I        Moran's I as scored, median over the sections where the gene was detected
           (I is undefined when det_rate == 0; those sections are skipped, not counted as 0).
  I_resid  I minus the running median of I among genes with a similar detection rate in the
           SAME section (window over genes sorted by log10 det_rate). Positive = more clustered
           than other genes detected equally often there. Computed only in sections with
           >= MIN_GENES finite genes; the reference set is every CellPhoneDB gene scored there.

Inputs
  lr_atlas/moran_v1/<stem>.parquet   gene, moran_I, det_rate, ... per section
  lr_atlas/lr_sections_v3.csv        the ledger; only include == True sections are used
  10b_spatialdm_payload.section_organs   section -> organ (same rule as the SpatialDM block)

Outputs (in place, under hsa/lr_catalogue/tables)
  pairs.csv            + hsa_moran_{a,b}_{n_sections,I_median,I_q1,I_q3,resid_median}
  organs.csv           + hsa_moran_{a,b}_{I_median,resid_median}
  by_organ/*.csv.gz    + the same four per-organ columns
  moran_genes.csv      one row per gene: sections, organs, I and I_resid medians, det rate
  moran_gene_organs.csv one row per (gene, organ)
  cpdb_annotation.csv.gz + pair_id first, and the hsa_sdm_* and hsa_moran_* columns of pairs.csv
Re-running is safe: existing hsa_moran_* columns are dropped before the join.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

LR = Path(__file__).resolve().parents[1]
HSA = LR.parent / "hsa"
MORAN = LR / "moran_v1"
MIN_GENES = 30
ORGAN_COLS = ["hsa_moran_a_I_median", "hsa_moran_a_resid_median",
              "hsa_moran_b_I_median", "hsa_moran_b_resid_median"]


def _section_organs() -> pd.Series:
    spec = importlib.util.spec_from_file_location("sdm10b", Path(__file__).with_name("10b_spatialdm_payload.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.section_organs()


def _resid(d: pd.DataFrame) -> np.ndarray:
    """I minus the running median of I over genes of similar detection rate, within one section."""
    ok = np.isfinite(d.moran_I.values) & (d.det_rate.values > 0)
    out = np.full(len(d), np.nan)
    n = int(ok.sum())
    if n < MIN_GENES:
        return out
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(np.log10(d.det_rate.values[idx]), kind="stable")]
    w = int(max(15, min(101, n // 10)))
    w += (w + 1) % 2  # odd, so the window is centred
    ref = pd.Series(d.moran_I.values[order]).rolling(w, center=True, min_periods=w // 2 + 1).median().values
    out[order] = d.moran_I.values[order] - ref
    return out


def _read(stem: str) -> pd.DataFrame:
    d = pd.read_parquet(MORAN / f"{stem}.parquet", columns=["gene", "moran_I", "det_rate"])
    d["resid"] = _resid(d)
    d = d[np.isfinite(d.moran_I) & (d.det_rate > 0)]
    d["stem"] = stem
    return d


def load(stems: list[str]) -> pd.DataFrame:
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(_read, stems))
    d = pd.concat(parts, ignore_index=True)
    d["gene"] = d.gene.astype("category")
    d["stem"] = d.stem.astype("category")
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(HSA / "lr_catalogue" / "tables"))
    a = ap.parse_args()
    T = Path(a.tables)

    led = pd.read_csv(LR / "lr_sections_v3.csv", low_memory=False)
    stems = led.loc[led.include.astype(bool), "stem"].tolist()
    missing = [s for s in stems if not (MORAN / f"{s}.parquet").exists()]
    assert not missing, f"{len(missing)} included sections have no Moran file, e.g. {missing[:3]}"

    d = load(stems)
    org = _section_organs()
    d["organ"] = d.stem.map(org).astype("category")
    assert d.organ.notna().all()
    fin = d.resid.notna()
    rho_raw = d[["moran_I", "det_rate"]].corr("spearman").iloc[0, 1]
    rho_res = d.loc[fin, ["resid", "det_rate"]].corr("spearman").iloc[0, 1]
    print(f"moran: {len(d):,} (gene, section) rows with finite I, {d.stem.nunique():,} sections, "
          f"{d.gene.nunique():,} genes, {d.organ.nunique()} organs; I_resid on {fin.mean():.1%}")
    print(f"spearman with det_rate: raw I {rho_raw:+.3f}, I_resid {rho_res:+.3f}")

    g = d.groupby("gene", observed=True)
    genes = pd.DataFrame({
        "n_sections": g.stem.nunique(), "n_organs": g.organ.nunique(),
        "I_median": g.moran_I.median(), "I_q1": g.moran_I.quantile(.25), "I_q3": g.moran_I.quantile(.75),
        "resid_median": g.resid.median(), "det_rate_median": g.det_rate.median(),
    })
    assert (g.size() == genes.n_sections).all(), "a gene appears twice in one section"
    go = d.groupby(["gene", "organ"], observed=True)
    gorg = pd.DataFrame({
        "n_sections": go.stem.nunique(), "I_median": go.moran_I.median(),
        "resid_median": go.resid.median(), "det_rate_median": go.det_rate.median(),
    })
    genes = genes.round({c: 4 for c in genes.columns if c != "n_sections" and c != "n_organs"}) + 0.0
    gorg = gorg.round({"I_median": 4, "resid_median": 4, "det_rate_median": 4}) + 0.0  # no "-0.0"
    genes[["n_sections", "n_organs"]] = genes[["n_sections", "n_organs"]].astype(int)
    gorg["n_sections"] = gorg.n_sections.astype(int)

    # ---- pairs.csv ----------------------------------------------------------------------
    pairs = pd.read_csv(T / "pairs.csv", low_memory=False)
    pairs = pairs.drop(columns=[c for c in pairs.columns if c.startswith("hsa_moran_")])
    n0 = len(pairs)
    for side in ("a", "b"):
        gs = genes[["n_sections", "I_median", "I_q1", "I_q3", "resid_median"]].add_prefix(f"hsa_moran_{side}_")
        pairs = pairs.merge(gs, left_on=f"hsa_gene_{side}", right_index=True, how="left")
    assert len(pairs) == n0
    _write(pairs, T / "pairs.csv")
    both = pairs.hsa_moran_a_I_median.notna() & pairs.hsa_moran_b_I_median.notna()
    print(f"pairs.csv: {both.sum():,} of {n0:,} rows have Moran's I for both genes "
          f"(A only {(pairs.hsa_moran_a_I_median.notna() & ~both).sum()}, "
          f"B only {(pairs.hsa_moran_b_I_median.notna() & ~both).sum()})")

    # ---- per-organ ------------------------------------------------------------------------
    go_small = gorg[["I_median", "resid_median"]].reset_index()

    def add_organ(t: pd.DataFrame) -> pd.DataFrame:
        t = t.drop(columns=[c for c in t.columns if c.startswith("hsa_moran_")])
        n = len(t)
        for side in ("a", "b"):
            k = go_small.rename(columns={"gene": f"hsa_gene_{side}",
                                         "I_median": f"hsa_moran_{side}_I_median",
                                         "resid_median": f"hsa_moran_{side}_resid_median"})
            k[f"hsa_gene_{side}"] = k[f"hsa_gene_{side}"].astype(str)
            k["organ"] = k.organ.astype(str)
            t = t.merge(k, on=[f"hsa_gene_{side}", "organ"], how="left")
        assert len(t) == n
        return t

    gene_of = pairs.set_index("pair_id")[["hsa_gene_a", "hsa_gene_b"]]
    orgs = pd.read_csv(T / "organs.csv", low_memory=False)
    had = [c for c in ("hsa_gene_a", "hsa_gene_b") if c in orgs.columns]
    if not had:
        orgs = orgs.join(gene_of, on="pair_id")
    orgs = add_organ(orgs)
    if not had:
        orgs = orgs.drop(columns=["hsa_gene_a", "hsa_gene_b"])
    _write(orgs, T / "organs.csv")
    print(f"organs.csv: {orgs.hsa_moran_a_I_median.notna().sum():,} / "
          f"{orgs.hsa_moran_b_I_median.notna().sum():,} of {len(orgs):,} cells carry I for A / B")

    nf = 0
    for p in sorted((T / "by_organ").glob("*.csv.gz")):
        t = add_organ(pd.read_csv(p, low_memory=False))
        tmp = p.with_suffix(".tmp")
        with gzip.GzipFile(tmp, "wb", compresslevel=9, mtime=0) as fo:
            fo.write(t.to_csv(index=False).encode())
        os.replace(tmp, p)
        nf += 1
    print(f"by_organ: {nf} files updated")

    # ---- the full archive carries the same SpatialDM and Moran columns as pairs.csv -------
    arc = T / "cpdb_annotation.csv.gz"
    if arc.exists():
        full = pd.read_csv(arc, low_memory=False)
        full = full.drop(columns=[c for c in full.columns
                                  if c == "pair_id" or c.startswith(("hsa_sdm_", "hsa_moran_"))])
        assert len(full) == len(pairs) and \
            full.hsa_gene_a.fillna("_").eq(pairs.hsa_gene_a.fillna("_")).all() and \
            full.hsa_gene_b.fillna("_").eq(pairs.hsa_gene_b.fillna("_")).all(), \
            "cpdb_annotation.csv.gz is not row-aligned with pairs.csv"
        full.insert(0, "pair_id", pairs.pair_id.to_numpy())
        extra = [c for c in pairs.columns if c.startswith(("hsa_sdm_", "hsa_moran_"))]
        full = pd.concat([full, pairs[extra].reset_index(drop=True)], axis=1)
        tmp = arc.with_suffix(".tmp")
        with gzip.GzipFile(tmp, "wb", compresslevel=9, mtime=0) as fo:
            fo.write(full.to_csv(index=False).encode())
        os.replace(tmp, arc)
        print(f"cpdb_annotation.csv.gz: {len(full):,} rows x {full.shape[1]} columns")

    _write(genes.reset_index(), T / "moran_genes.csv")
    _write(gorg.reset_index(), T / "moran_gene_organs.csv")
    print(f"moran_genes.csv: {len(genes):,} genes; moran_gene_organs.csv: {len(gorg):,} rows")


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
