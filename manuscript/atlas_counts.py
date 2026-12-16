"""Counts behind the pipeline panels: one fate per candidate dataset and per sample.

Figure 1a and Figure 1b both read these functions, so the stage strip and the full
accounting cannot disagree. Nothing here is typed in: every number is read from
the catalogue, the sample manifest, or a file that one of the stages wrote.
"""
from __future__ import annotations

import glob
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

HSA = Path("/data/yzy21/yy/space_agent/hsa")
CATALOGUE = HSA / "hsa_catalogue.sqlite"

# the six verdicts of the curation agent, most favourable first
VERDICTS = ["ready", "bundle_only", "no_processed_data", "restricted", "not_spatial", "not_human"]
DATASET_FATE = {"not_spatial": "out of scope", "not_human": "out of scope",
                "restricted": "restricted access", "no_processed_data": "raw data only",
                "ready": "awaiting processing", "bundle_only": "awaiting processing"}


def _query(sql: str) -> pd.DataFrame:
    with sqlite3.connect(f"file:{CATALOGUE}?mode=ro", uri=True) as con:
        return pd.read_sql(sql, con)


def atlas_mask(man: pd.DataFrame) -> pd.Series:
    """The rows that ARE the atlas, by the rule `hsa.export.headline` counts with.

    `h5ad_path.notna() & verdict != "quarantined"` is NOT that rule, and the difference is
    not small. It keeps 101 sections that are byte-identical copies of another row, since
    Zenodo mints a record id per version and authors mirror GEO series elsewhere, and one
    mouse sample sitting inside an otherwise human dataset. Counting those put the figures
    at 7,722 sections where the headline, the dashboard and every per-platform table said
    7,620, so a figure disagreed with its own page by 102 samples while both were read
    "from the data".

    Redundant copies are confirmed by hashing X, not by matching shapes; see `hsa/dedupe.py`.
    """
    import sys

    sys.path.insert(0, str(HSA.parent / "hsa"))
    from hsa import dedupe

    key = ["source", "accession", "sample_id"]
    k = man[key].astype(str)
    keep = man.h5ad_path.notna() & ~man.verdict.isin(["quarantined", "duplicate"])

    red = dedupe.redundant_keys()
    if red:
        keep &= pd.Series([t not in red for t in map(tuple, k.values)], index=man.index)

    sm = _query("select source, accession, sample_id, species from sample_meta")
    sm[key] = sm[key].astype(str)
    species = (k.merge(sm, on=key, how="left")
                .set_axis(man.index).species)
    keep &= species.isin(["homo_sapiens", "human_in_mouse_xenograft"])
    return keep


def _apply_hd_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """For bin2cell-segmented Visium HD sections, replace raw 2um bin counts with
    segmented cell counts and mark unit='cell' so segmented captures are counted as
    cells rather than double-counted or inflated by 2um bins."""
    if "hd_cells_path" not in df.columns:
        return df
    mask = df["hd_cells_path"].notna() & df["hd_cells_path"].astype(str).str.len().gt(0)
    if not mask.any():
        return df
    import h5py
    out = df.copy()
    for idx, p in out.loc[mask, "hd_cells_path"].items():
        fp = Path(str(p))
        if not fp.is_absolute():
            fp = HSA / fp
        if fp.exists():
            try:
                with h5py.File(fp, "r") as h:
                    g = h["obs"]
                    k = g[str(g.attrs.get("_index", "_index"))]
                    v = k["values"] if isinstance(k, h5py.Group) else k
                    out.at[idx, "n_cells"] = float(v.shape[0])
                    out.at[idx, "unit"] = "cell"
            except Exception:
                pass
    return out


def load_manifest():
    """The sample manifest, and the part of it that is the atlas (with segmented Visium HD counted as cells)."""
    man = pd.read_csv(HSA / "runs/sample_manifest.csv", low_memory=False)
    mask = atlas_mask(man)
    from hsa import dedupe, platform_fix          # importable once atlas_mask has run
    man = platform_fix.apply(man)
    atlas = _apply_hd_segmentation(man[mask]).copy()
    rep = dedupe.repeated_units()   # merged files that repeat other sections only in part
    key = atlas[["source", "accession", "sample_id"]].astype(str)
    atlas["n_cells"] -= [rep.get(t, 0) for t in map(tuple, key.values)]
    return man, atlas


def dataset_fates(man: pd.DataFrame) -> pd.Series:
    """One fate per candidate dataset.

    An accession reached through two archives is one dataset and takes its most
    favourable verdict. A dataset whose samples were inspected is `processed`,
    whatever became of those samples afterwards.
    """
    cat = _query("select source, accession, verdict from datasets")
    cat["rank"] = cat.verdict.map({v: i for i, v in enumerate(VERDICTS)})
    cat = cat.sort_values("rank").drop_duplicates("accession")
    fate = np.where(cat.accession.isin(set(man.accession)), "processed",
                    cat.verdict.map(DATASET_FATE))
    out = pd.Series(fate).value_counts()
    assert out["processed"] == man.accession.nunique()
    return out


def sample_fates(man: pd.DataFrame) -> pd.Series:
    """One fate per sample of the processed datasets."""
    status = man.status.astype(str)
    fate = pd.Series("failed to materialise", index=man.index)
    fate[status.str.startswith("no_recognised_matrix")] = "format not recognised"
    fate[status.str.contains("no_coords|no coordinates")] = "no coordinates"
    fate[man.verdict.eq("quarantined")] = "quarantined"
    # A sample that materialised is not yet in the atlas: the two strata below leave the
    # flow after materialisation, and were previously counted as atlas members, which is
    # how the accounting came to 102 samples more than the headline it accounts for.
    materialised = man.h5ad_path.notna() & ~man.verdict.isin(["quarantined", "duplicate"])
    fate[materialised] = "re-deposited or not human"
    fate[atlas_mask(man)] = "in the atlas"
    out = fate.value_counts()
    assert out.sum() == len(man)
    return out


def stage_outputs(man: pd.DataFrame, atlas: pd.DataFrame) -> dict:
    """What each of the seven stages wrote, as the numbers the two figures quote."""
    review = pd.read_csv(HSA / "runs/review_samples.csv", usecols=["n_errors"])
    labelled = pd.read_csv(HSA / "runs/celltype_counts.csv", usecols=["path", "cell_type"])
    tissue = atlas.tissue.astype(str)
    held = {Path(str(p)).name for c in ("h5ad_path", "hd_cells_path") for p in atlas[c].dropna()}
    labelled_held = {Path(p).name for p in labelled.path.unique()} & held
    return {
        "search lanes": len(glob.glob(str(HSA / "runs/scout_*.jsonl"))),
        "files retrieved": int(_query("select count(*) n from files where dl_status = 'done'").n[0]),
        "source formats": int(atlas.loader.nunique()),
        "samples materialised": int(man.h5ad_path.notna().sum()),
        "tissue terms": int(tissue[~tissue.isin(["unknown", "nan", ""])].nunique()),
        "samples labelled": len(labelled_held),
        "cell types": int(labelled.cell_type.nunique()),
        "files reviewed": int(len(review)),
        "files with errors": int((review.n_errors > 0).sum()),
    }
