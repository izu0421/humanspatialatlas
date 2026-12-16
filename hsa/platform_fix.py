"""Platform and unit of files whose stated platform is contradicted by the file itself.

The platform a section carries comes from the deposit's label, checked against the bin grid for
Visium HD only. On 2026-12-16 the spot, bin or cell names of every section were read and compared
with the platform on record. A Visium spot is named by a 16-letter barcode, a Visium HD bin
`s_008um_00547_00611-1`, a Xenium cell by eight letters a to p, a CosMx cell by slide, field and
cell number. Files that disagreed, and files whose ids belong to no platform, were then looked at
one by one. The result is `platform_fix.csv`: the platform and unit to use, what was on record,
and what was seen. Studies that ran two platforms are the usual cause, because the study's label
was given to every file in it.

`merged_files.csv` lists files in which the deposit joined several sections. They count as one
section each, because the sections cannot be separated for all of them, and are left out wherever
one value has to stand for one section.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

KEY = ["source", "accession", "sample_id"]
TABLE = Path(__file__).with_name("platform_fix.csv")
MERGED = Path(__file__).with_name("merged_files.csv")


def table() -> pd.DataFrame:
    return pd.read_csv(TABLE, dtype={k: str for k in KEY})


def merged_files() -> pd.DataFrame:
    return pd.read_csv(MERGED, dtype={k: str for k in KEY})


def is_merged(df: pd.DataFrame) -> pd.Series:
    """Which rows of `df` are files holding several sections."""
    keys = set(map(tuple, merged_files()[KEY].values))
    return pd.Series([k in keys for k in map(tuple, df[KEY].astype(str).values)], index=df.index)


def apply(df: pd.DataFrame, platform: str = "technology_resolved",
          unit: str | None = "unit") -> pd.DataFrame:
    """`df` with the platform and unit columns corrected. Rows not in the table are untouched."""
    fix = {tuple(r[k] for k in KEY): (r.platform, r.unit) for _, r in table().iterrows()}
    hit = [fix.get(k) for k in map(tuple, df[KEY].astype(str).values)]
    out = df.copy()
    rows = pd.Series([h is not None for h in hit], index=df.index)
    out.loc[rows, platform] = [h[0] for h in hit if h is not None]
    if unit is not None and unit in out.columns:
        out.loc[rows, unit] = [h[1] for h in hit if h is not None]
    return out
