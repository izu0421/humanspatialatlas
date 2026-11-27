"""Counts behind the pipeline panels: one fate per candidate dataset and per sample.

Figure 1a and Extended Data Figure 10 both read these functions, so the stage strip and
the full accounting cannot disagree. Nothing here is typed in: every number is read from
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


def load_manifest():
    """The sample manifest, and the part of it that is the atlas."""
    man = pd.read_csv(HSA / "runs/sample_manifest.csv", low_memory=False)
    atlas = man[man.h5ad_path.notna() & man.verdict.ne("quarantined")]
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
    fate[man.h5ad_path.notna() & man.verdict.ne("quarantined")] = "in the atlas"
    out = fate.value_counts()
    assert out.sum() == len(man)
    return out


def stage_outputs(man: pd.DataFrame, atlas: pd.DataFrame) -> dict:
    """What each of the seven stages wrote, as the numbers the two figures quote."""
    review = pd.read_csv(HSA / "runs/review_samples.csv", usecols=["n_errors"])
    labelled = pd.read_csv(HSA / "runs/celltype_counts.csv", usecols=["path", "cell_type"])
    tissue = atlas.tissue.astype(str)
    return {
        "search lanes": len(glob.glob(str(HSA / "runs/scout_*.jsonl"))),
        "files retrieved": int(_query("select count(*) n from files where dl_status = 'done'").n[0]),
        "source formats": int(atlas.loader.nunique()),
        "samples materialised": int(man.h5ad_path.notna().sum()),
        "tissue terms": int(tissue[~tissue.isin(["unknown", "nan", ""])].nunique()),
        "samples labelled": int(labelled.path.nunique()),
        "cell types": int(labelled.cell_type.nunique()),
        "files reviewed": int(len(review)),
        "files with errors": int((review.n_errors > 0).sum()),
    }
