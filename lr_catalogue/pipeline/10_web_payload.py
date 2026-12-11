"""The browser payload for lr_catalogue.html, plus the archive copies people download.

WHY THIS IS A PIPELINE STEP AND NOT A SHELL SNIPPET. The page makes claims -- 6,003
interactions, 35 organs, a distance and a null beside it -- and every one of them has to come
out of catalogue_pairs.parquet by code someone can rerun. A hand-built payload is a copy that
drifts from the catalogue the moment the catalogue is rebuilt.

TWO PAYLOADS, TWO FORMATS, FOR TWO DIFFERENT REASONS.

  tables/pairs.csv    6,003 rows, one per (CellPhoneDB interaction, gene pair). Plain CSV, not
                      .gz: GitHub Pages gzips text/* on the wire, so a 1.3 MB file arrives as
                      ~350 KB without the page needing DecompressionStream (absent in Safari
                      before 16.4). Plain also means the file diffs in git.
  tables/organs.csv   the MEASURED (pair, organ) cells only -- 62,021 of the 210,105 the organ
                      files hold. The page needs no unmeasured row: it already has the four
                      measurability counts per pair, and shipping 210k rows to a browser to
                      display 62k of them is three times the bytes for nothing.
  tables/*.csv.gz     the archive: the full 60-column annotation and all 35 per-organ files,
                      every row including the unmeasured ones. gzipped because that set is
                      68 MB plain and nobody reads it in a browser.

THE DISTANCE NEVER TRAVELS ALONE. obs_um_median goes into the payload with null_um_median,
prev_b_median, diam_um_median and n_b beside it, because a distance without its null is not
interpretable and a reader who sorts on obs_um alone is sorting on prevalence (the
within-section Spearman(prev_b, obs_um) is -0.94). hsa_distance_variant travels with them so a
homodimer's substituted statistic is never read as the standard one.

Run:  /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/10_web_payload.py
"""
from __future__ import annotations

import gzip
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ANN = HERE / "annotation"
SITE = HERE.parent.parent / "hsa" / "lr_catalogue"
TABLES = SITE / "tables"

# the pair-level columns the page shows or filters on. Order is the order the detail panel
# lists them in, so it is grouped by what a reader is asking, not alphabetically.
PAIR_WEB = [
    "id_cp_interaction", "interactors", "classification", "directionality",
    "annotation_strategy", "is_ppi", "source",
    "hsa_gene_a", "hsa_gene_b", "hsa_measurability", "hsa_distance_variant",
    "hsa_n_sections_on_panel", "hsa_n_studies_on_panel", "hsa_n_organs_on_panel",
    "hsa_n_sections_measured", "hsa_n_studies_measured", "hsa_n_organs_measured",
    "hsa_n_sections_below_floor", "hsa_n_sections_zero_detected", "hsa_n_ratio_zero",
    "hsa_obs_um_median", "hsa_obs_um_q1", "hsa_obs_um_q3", "hsa_null_um_median",
    "hsa_ratio_median", "hsa_ratio_q1", "hsa_ratio_q3", "hsa_vs_decoy_median",
    "hsa_prev_b_median", "hsa_diam_um_median", "hsa_coex_median",
    "hsa_ct_a_mode", "hsa_ct_b_mode", "hsa_ct_status", "hsa_n_studies_ct_available",
    "hsa_het_status", "hsa_het_p_perm", "hsa_het_excess", "hsa_organs_in_test",
    "hsa_technologies", "hsa_bead_n_sections_measured", "hsa_bead_obs_um_median",
]
ORGAN_WEB = ["organ", "hsa_status", "hsa_n_sections_in_organ", "hsa_n_sections_on_panel",
             "hsa_n_sections_measured", "hsa_n_studies_measured",
             "hsa_obs_um_median", "hsa_null_um_median", "hsa_ratio_median",
             "hsa_vs_decoy_median", "hsa_prev_b_median", "hsa_ct_link_top"]
# 3 decimals is 1 nm on a micron distance and 0.001 on a ratio: below any resolution the
# measurement has, and it cuts the payload by a third against pandas' default 17 digits
ROUND = 3


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "by_organ").mkdir(exist_ok=True)

    ann = pd.read_csv(ANN / "cpdb_annotation.csv", low_memory=False)
    missing = [c for c in PAIR_WEB if c not in ann.columns]
    if missing:
        sys.exit("FATAL: the annotation is missing %s -- rerun 09_annotation.py" % missing)

    pairs = ann[PAIR_WEB].copy()
    # pair_id is the join key the organ payload uses instead of repeating two gene symbols on
    # 62,021 rows. It is the ROW POSITION in this file, so the two payloads can only be read
    # together, which is correct: an organ row means nothing without its pair.
    pairs.insert(0, "pair_id", range(len(pairs)))
    for c in pairs.columns:
        if pd.api.types.is_float_dtype(pairs[c]):
            pairs[c] = pairs[c].round(ROUND)
    pairs.to_csv(TABLES / "pairs.csv", index=False)

    # The organ files are POSITIONAL copies of the annotation: 09_annotation.py builds each one
    # from the same `base` frame and reindexes into it, so row i of breast.csv is row i of
    # cpdb_annotation.csv. pair_id is therefore the row position and needs no join.
    #
    # Joining on (gene_a, gene_b) instead was my first attempt and it was WRONG, by a factor of
    # 11: 3,287 of the 6,003 rows share a gene pair with another row, because a complex expands
    # to one row per pair and the same pair recurs across interactions. An inner merge on that
    # key is many-to-many, and 62,021 measured cells came out as 690,857. The assert below is
    # the check that would have caught it -- positional identity, verified per organ, not assumed.
    longs = []
    idx = pd.read_csv(ANN / "by_organ_index.csv")
    ga, gb = pairs.hsa_gene_a.fillna("_"), pairs.hsa_gene_b.fillna("_")
    for r in idx.itertuples():
        t = pd.read_csv(ANN / "by_organ" / r.file, low_memory=False)
        if len(t) != len(pairs) or not (t.hsa_gene_a.fillna("_").eq(ga).all()
                                        and t.hsa_gene_b.fillna("_").eq(gb).all()):
            sys.exit("FATAL: %s is not row-aligned with cpdb_annotation.csv; 09_annotation.py "
                     "changed its row order and pair_id would point at the wrong pair" % r.file)
        t.insert(0, "pair_id", pairs.pair_id.to_numpy())
        keep = t[t.hsa_status.eq("measured")]
        if not len(keep):
            continue
        cols = [c for c in ORGAN_WEB if c in keep.columns]
        longs.append(keep[["pair_id"] + cols])
    org = pd.concat(longs, ignore_index=True)
    want = int(idx.measured.sum())
    if len(org) != want:
        sys.exit("FATAL: %d measured organ cells assembled, by_organ_index.csv says %d"
                 % (len(org), want))
    for c in org.columns:
        if pd.api.types.is_float_dtype(org[c]):
            org[c] = org[c].round(ROUND)
    # the variant as a FLAG, not as its sentence. 271 of the 62,021 measured organ cells carry
    # the substituted distance; repeating the 118-character explanation on every row cost 2 MB of
    # payload to say "no" 61,750 times. The page holds the sentence once and reads this column.
    org["noself"] = org.pair_id.isin(
        pairs.pair_id[pairs.hsa_gene_a.notna() & pairs.hsa_gene_a.str.upper().eq(
            pairs.hsa_gene_b.str.upper())]).astype(int)
    org = org.sort_values(["pair_id", "organ"])
    org.to_csv(TABLES / "organs.csv", index=False)
    print("  per-organ cells on the substituted (noself) distance: %d of %d"
          % (int(org.noself.sum()), len(org)))

    # ---- the archive: every row, every column, gzipped ----------------------------------
    with open(ANN / "cpdb_annotation.csv", "rb") as fi, \
            gzip.open(TABLES / "cpdb_annotation.csv.gz", "wb", compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)
    # the published index names the files as published: gzipped, under by_organ/
    pidx = pd.read_csv(ANN / "by_organ_index.csv")
    pidx["file"] = "by_organ/" + pidx.file.astype(str) + ".gz"
    pidx.to_csv(TABLES / "by_organ_index.csv", index=False)
    shutil.copy(ANN / "README.md", SITE / "README.md")
    n_gz = 0
    for p in sorted((ANN / "by_organ").glob("*.csv")):
        # pair_id first, so a per-organ row joins pairs.csv without relying on row position
        _t = pd.read_csv(p, low_memory=False)
        _t.insert(0, "pair_id", pairs.pair_id.to_numpy())
        _t.to_csv(p.with_suffix(".pid.tmp"), index=False)
        with open(p.with_suffix(".pid.tmp"), "rb") as fi, gzip.open(
                TABLES / "by_organ" / (p.name + ".gz"), "wb", compresslevel=9) as fo:
            shutil.copyfileobj(fi, fo)
        p.with_suffix(".pid.tmp").unlink()
        n_gz += 1

    def mb(p):
        return p.stat().st_size / 1048576

    print("pairs.csv   %6d rows x %2d cols  %5.2f MB" % (len(pairs), pairs.shape[1],
                                                         mb(TABLES / "pairs.csv")))
    print("organs.csv  %6d rows x %2d cols  %5.2f MB  (%d organs, measured cells only)"
          % (len(org), org.shape[1], mb(TABLES / "organs.csv"), org.organ.nunique()))
    print("archive     cpdb_annotation.csv.gz %5.2f MB + %d per-organ .csv.gz %5.2f MB"
          % (mb(TABLES / "cpdb_annotation.csv.gz"), n_gz,
             sum(mb(p) for p in (TABLES / "by_organ").glob("*.gz"))))
    # the page prints these; if they ever disagree with the payload the page is lying
    # id_cp_interaction is EMPTY in CellPhoneDB's distributed interaction_input.csv -- the
    # column exists and every one of its 2,911 values is blank -- so it cannot be the count or
    # the row identifier. The source row count comes from the file itself; a row's identity on
    # the page is its interactors string plus its gene pair.
    ref = pd.read_csv(HERE.parent / "ref" / "cpdb_interaction_input.csv", low_memory=False)
    print("\nfor the page banner:")
    print("  CellPhoneDB interactions %d -> gene pairs %d | measured %d | organs %d | "
          "measured organ cells %d"
          % (len(ref), len(ann), int(ann.hsa_measurability.eq("measured").sum()),
             org.organ.nunique(), len(org)))
    if ann.id_cp_interaction.notna().any():
        print("  NOTE: id_cp_interaction now carries values; the page may use it as a key")


if __name__ == "__main__":
    main()
