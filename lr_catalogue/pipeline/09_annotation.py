"""The annotation: CellPhoneDB's own table, with our measurements beside it.

One row per (CellPhoneDB interaction, gene pair). CellPhoneDB's 19 columns are carried
VERBATIM and every one of ours is prefixed `hsa_`, so a reader can always tell curation from
measurement. A complex interaction expands to one row per gene pair -- CDH1-ITGA2+ITGB1 is two
rows, both carrying id_cp_interaction -- because that is the unit our pipeline measures, and
collapsing them would average two different pairs into one distance.

The expansion reuses resolve() from 00_repair_universe.py rather than re-splitting the
`interactors` string here: splitting on the first hyphen destroys every symbol that contains
one, which is the bug that put 23 artefacts in the universe. One implementation, imported.

Every CellPhoneDB row reaches the output. A row whose interactors string we cannot expand, or
whose pair is not in the universe, carries hsa_measurability saying so -- a dropped row would
read as an interaction nobody looked at.

THE STRATUM. The cell-resolution columns are unprefixed within the `hsa_` set; the bead
(Slide-seq) stratum appears only as hsa_bead_n_sections_measured and hsa_bead_obs_um_median.
It is not merged in: the median annotated pair has 91 measured sections at cell resolution and
2 on beads, and one pooled number over both would be an average of cell diameters and bead
pitches.

PER ORGAN. One file per organ under annotation/by_organ/, same CellPhoneDB columns, that
organ's measurement, and hsa_status carrying the four measurability states. An organ file
holds every CellPhoneDB interaction, including the ones not measurable there, for the same
reason: absence of a row would read as absence of the interaction.

Run:  /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/09_annotation.py
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "annotation"
BY_ORGAN = OUT / "by_organ"
REF = ROOT / "lr_atlas" / "ref" / "cpdb_interaction_input.csv"
UNIVERSE = ROOT / "lr_atlas" / "pair_universe.csv"

# ours, in this order, after CellPhoneDB's own columns
PAIR_COLS = [
    "measurability", "n_sections_on_panel", "n_studies_on_panel", "n_organs_on_panel",
    "n_sections_measured", "n_studies_measured", "n_organs_measured",
    "obs_um_median", "obs_um_q1", "obs_um_q3", "null_um_median",
    "obs_um_noself_median", "null_um_noself_median", "ratio_noself_median",
    "ratio_median", "ratio_q1", "ratio_q3", "vs_decoy_median",
    "diam_um_median", "prev_b_median", "coex_median",
    "n_sections_below_floor", "n_sections_zero_detected", "n_ratio_zero",
    "ct_a_mode", "ct_b_mode", "ct_status", "n_studies_ct_available",
    "het_status", "het_p_perm", "het_excess", "n_organs_in_test", "organs_in_test",
    "sign_frac_ratio_lt1", "sign_p_ratio", "technologies",
]
ORGAN_COLS = [
    "status", "n_sections_in_organ", "n_sections_on_panel", "n_studies_on_panel",
    "n_sections_measured", "n_studies_measured",
    "obs_um_median", "null_um_median", "ratio_median", "vs_decoy_median",
    "obs_um_noself_median", "null_um_noself_median", "ratio_noself_median",
    "diam_um_median", "prev_b_median",
    "ct_a_mode", "ct_b_mode", "ct_link_top", "ct_status",
]


def load_repair_module():
    spec = importlib.util.spec_from_file_location("repair", HERE / "00_repair_universe.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def expand(ref: pd.DataFrame, ok_up: set, resolve, canon: dict) -> pd.DataFrame:
    """CellPhoneDB rows -> one row per (interaction, gene pair), with a reason when it fails."""
    rows, failed = [], {}
    for i, s in enumerate(ref.interactors.astype("string")):
        if pd.isna(s) or "-" not in str(s):
            rows.append({"_i": i, "gene_a": pd.NA, "gene_b": pd.NA,
                         "_fail": "interactors string carries no hyphen to split"})
            failed["no hyphen"] = failed.get("no hyphen", 0) + 1
            continue
        hits = resolve(str(s), ok_up)
        if len(hits) != 1:
            why = ("ambiguous: splits at %d hyphens" % len(hits)) if hits else \
                  "unresolved: a token is in no vocabulary"
            rows.append({"_i": i, "gene_a": pd.NA, "gene_b": pd.NA, "_fail": why})
            failed[why.split(":")[0]] = failed.get(why.split(":")[0], 0) + 1
            continue
        lt, rt = hits[0]
        for a in lt:
            for b in rt:
                # the universe keeps CellPhoneDB's own casing (C10orf99 is stored mixed-case
                # with token_status=case_variant), so upper-casing the token here silently
                # missed the join and printed two measured pairs as absent. Resolve the
                # canonical spelling case-insensitively and fall back to the raw token.
                ga, gb = canon.get((a.upper(), b.upper()), (a, b))
                rows.append({"_i": i, "gene_a": ga, "gene_b": gb, "_fail": pd.NA})
    print("expansion: %d CellPhoneDB rows -> %d (interaction, pair) rows%s"
          % (len(ref), len(rows), ("  [%s]" % failed) if failed else ""))
    return pd.DataFrame(rows)


def slug(organ: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(organ).lower()).strip("_")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    BY_ORGAN.mkdir(exist_ok=True)
    rep = load_repair_module()
    vocab, wl = rep.load_ok_tokens()
    ok_up = {t.upper() for t in vocab} | {t.upper() for t in wl}

    ref = pd.read_csv(REF, low_memory=False)
    cpdb_cols = list(ref.columns)
    uni = pd.read_csv(UNIVERSE)
    canon = {(a.upper(), b.upper()): (a, b) for a, b in zip(uni.gene_a, uni.gene_b)}
    ex = expand(ref, ok_up, rep.resolve, canon)
    base = ex.merge(ref.reset_index(names="_i"), on="_i", how="left")

    ann = set(zip(uni.gene_a[uni.label == 1], uni.gene_b[uni.label == 1]))
    have = base.gene_a.notna()
    in_uni = pd.Series(
        [(a, b) in ann for a, b in zip(base.gene_a, base.gene_b)], index=base.index) & have
    print("expanded pairs in the annotated universe: %d of %d (%d not in it)"
          % (int(in_uni.sum()), int(have.sum()), int((have & ~in_uni).sum())))

    cat = pd.read_parquet(HERE / "catalogue_pairs.parquet")
    cell = cat[cat.stratum == "cell"].set_index(["gene_a", "gene_b"])
    bead = cat[cat.stratum == "bead"].set_index(["gene_a", "gene_b"])

    out = base[cpdb_cols + ["gene_a", "gene_b", "_fail"]].rename(
        columns={"gene_a": "hsa_gene_a", "gene_b": "hsa_gene_b"})
    key = pd.MultiIndex.from_arrays([base.gene_a, base.gene_b])
    for c in PAIR_COLS:
        out["hsa_" + c] = cell[c].reindex(key).to_numpy()
    out["hsa_bead_n_sections_measured"] = bead["n_sections_measured"].reindex(key).to_numpy()
    out["hsa_bead_obs_um_median"] = bead["obs_um_median"].reindex(key).to_numpy()
    # bead stratum: a homodimer's standard obs_um is 0 by construction there too
    _bself = pd.Series(base.gene_a.astype(str).str.upper().eq(base.gene_b.astype(str).str.upper()).to_numpy(),
                       index=out.index) & base.gene_a.notna().to_numpy()
    out.loc[_bself, "hsa_bead_obs_um_median"] = bead["obs_um_noself_median"].reindex(key).to_numpy()[_bself.to_numpy()]

    # a row that never reached the catalogue must say why, not sit blank
    miss = out.hsa_measurability.isna()
    out.loc[miss & out._fail.notna(), "hsa_measurability"] = (
        "not expanded: " + out.loc[miss & out._fail.notna(), "_fail"])
    # patch 0.9 put the 17 homodimers INTO the universe, so this branch is now only for a
    # self-pair that reached no panel; it no longer says they were excluded by construction.
    selfp = out.hsa_gene_a.notna() & out.hsa_gene_a.str.upper().eq(out.hsa_gene_b.str.upper())
    out.loc[selfp & out.hsa_measurability.isna(), "hsa_measurability"] = (
        "homodimer, on no panel: the same gene on both sides and no section carries it")
    out.loc[out.hsa_measurability.isna(), "hsa_measurability"] = \
        "not in the measured universe"
    # WHICH distance each row reports, as a column, because a homodimer's standard obs_um is 0 by
    # construction (every A+ unit is its own nearest B+ unit) and a 0 um median would otherwise
    # read as "these two molecules are in contact". For a self-pair the distance columns are
    # REPLACED by the noself statistic -- the nearest OTHER positive unit -- and this column says so.
    out["hsa_distance_variant"] = "nearest B+ unit to each A+ unit"
    out.loc[selfp, "hsa_distance_variant"] = (
        "nearest OTHER positive unit (homodimer: A and B are the same gene, so the standard "
        "statistic is 0 in every unit)")
    for dst, src in [("hsa_obs_um_median", "hsa_obs_um_noself_median"),
                     ("hsa_null_um_median", "hsa_null_um_noself_median"),
                     ("hsa_ratio_median", "hsa_ratio_noself_median")]:
        out.loc[selfp, dst] = out.loc[selfp, src]
    # the quartiles have no noself twin at pair level only if 05 was not rerun; blank them rather
    # than leave a self-pair carrying the degenerate 0 spread beside a substituted median
    for c in ["hsa_obs_um_q1", "hsa_obs_um_q3", "hsa_ratio_q1", "hsa_ratio_q3"]:
        if c in out.columns:
            out.loc[selfp, c] = pd.NA
    out = out.drop(columns=["_fail"])
    out.to_csv(OUT / "cpdb_annotation.csv", index=False)
    print("\nwrote %s  (%d rows x %d columns: %d CellPhoneDB, %d ours)"
          % ((OUT / "cpdb_annotation.csv").name, len(out), out.shape[1], len(cpdb_cols),
             out.shape[1] - len(cpdb_cols)))
    print(out.hsa_measurability.value_counts().to_string())

    # ---- one file per organ ------------------------------------------------------------------
    org = pd.read_parquet(HERE / "catalogue_by_organ.parquet")
    org = org[org.stratum == "cell"]
    organs = sorted(org.organ.unique())
    idx = []
    for o in organs:
        sub = org[org.organ == o].set_index(["gene_a", "gene_b"])
        t = base[cpdb_cols + ["gene_a", "gene_b"]].rename(
            columns={"gene_a": "hsa_gene_a", "gene_b": "hsa_gene_b"}).copy()
        t.insert(0, "organ", o)
        for c in ORGAN_COLS:
            t["hsa_" + c] = sub[c].reindex(key).to_numpy() if c in sub.columns else pd.NA
        t["hsa_status"] = t.hsa_status.fillna("no row for this pair in this organ")
        # THE SAME SUBSTITUTION AS THE PAIR TABLE, AND IT HAS TO BE HERE TOO. Patching only the
        # pair table left every organ row of a homodimer carrying obs_um 0 and ratio 0, and the
        # catalogue page rendered "0.0 um, ratio 0.000" beside a 96.9 um null -- a reader would
        # read that as the two molecules touching, which is the one misreading the noself variant
        # exists to prevent. Caught by driving the page in a browser, not by reading the diff.
        t["hsa_distance_variant"] = "nearest B+ unit to each A+ unit"
        t.loc[selfp, "hsa_distance_variant"] = (
            "nearest OTHER positive unit (homodimer: A and B are the same gene, so the standard "
            "statistic is 0 in every unit)")
        for dst, src in [("hsa_obs_um_median", "hsa_obs_um_noself_median"),
                         ("hsa_null_um_median", "hsa_null_um_noself_median"),
                         ("hsa_ratio_median", "hsa_ratio_noself_median")]:
            if src in t.columns:
                t.loc[selfp, dst] = t.loc[selfp, src]
        # a self-pair row that reached an organ but has no noself value is a measured cell with
        # NO reportable distance, and it must be blank rather than 0
        nosub = selfp & t.hsa_obs_um_noself_median.isna() if "hsa_obs_um_noself_median" \
            in t.columns else selfp
        t.loc[nosub, ["hsa_obs_um_median", "hsa_null_um_median", "hsa_ratio_median"]] = pd.NA
        p = BY_ORGAN / ("%s.csv" % slug(o))
        t.to_csv(p, index=False)
        meas = int(t.hsa_status.eq("measured").sum())
        # the study count is a column now, not a status, so this is computed from the column
        ns = pd.to_numeric(t.get("hsa_n_studies_measured"), errors="coerce")
        floor = int((t.hsa_status.eq("measured") & ns.lt(3)).sum()) if ns is not None else 0
        idx.append({"organ": o, "file": p.name, "rows": len(t), "measured": meas,
                    "measured_under_3_studies": floor,
                    "sections": int(sub.n_sections_in_organ.max())
                    if "n_sections_in_organ" in sub else pd.NA})
    ix = pd.DataFrame(idx).sort_values("measured", ascending=False)
    ix.to_csv(OUT / "by_organ_index.csv", index=False)
    print("\nwrote %d organ files to %s" % (len(organs), BY_ORGAN))
    print(ix.head(12).to_string(index=False))
    print("\ntotal measured (interaction, pair, organ) rows: %s"
          % f"{int(ix.measured.sum()):,}")


if __name__ == "__main__":
    main()
