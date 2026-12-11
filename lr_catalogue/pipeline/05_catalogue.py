"""The catalogue: one row per CellPhoneDB interaction, plus a per-organ block for each.

AGGREGATION IS section -> (stratum, study, organ) -> organ, NEVER a pool of sections. Measured
justification: within an organ, the between-study share of variance in nearest-neighbour spacing
is a median eta^2 of 0.896 over the 16 organs with >=3 studies, and recomputing a per-organ median
on study means instead of sections moves it by +150% (large intestine), +104% (lymphoid), +65%
(brain), -34% (lung). Sections from one deposit are pseudoreplicates; a study is the unit.

STRATUM IS A GROUP KEY, NOT A PASSENGER. Bead (Slide-seq, 157 sections) and cell (1,377) sections
never share a denominator. 8 organs hold both and kidney holds 116 bead against 74 cell sections,
so pooled it reports one obs_um_median over both arms with a ct_link_top drawn from the 74 labelled
ones only. The bead stratum is also whole-transcriptome and carries 1,523,573 on-panel rows
(42.8% of the budget), so a pooled "on panel" count makes a pair nameable only on a puck read as
nameable at cell resolution. catalogue_pairs is keyed on (pair, stratum) and catalogue_by_organ on
(pair, stratum, organ); a stratum with nothing in it still gets its row, carrying its own zero.

THE CELL-TYPE LENS IS CONDITIONAL AND CARRIES ITS OWN DENOMINATOR. cell_type is absent for 390 of
the 1,703 selected sections and for 100% of Slide-seq by construction (annotate.py CELL_TECH omits
it), which is 175,533 of 579,348 measured rows (30.3%) in the 561-section partial run and 0 of 72
bead sections against 438 of 489 cell sections. So ct_a/ct_b/ct_link_top are never first-class
columns: each travels with n_sections_ct_available / n_studies_ct_available and an explicit
ct_status, the mode is ONE VOTE PER STUDY (one study is 114 of the 1,313 labelled sections
corpus-wide), and 'unknown' -- a trained class in 135 of 245 celltype models and the modal label of
22 sections -- is excluded by name and counted, never printed as a cell type.

A NaN RATIO AND A ZERO RATIO ARE DIFFERENT FACTS, AND A MEDIAN SWALLOWS BOTH. null_um == 0 gives
ratio NaN (not measured); more than half the A+ set being B+ gives obs_um == 0 and ratio == 0
(measured, and the answer is zero). Measured on the 561-section partial run: 0 NaN and 4,357 of
579,348 exact zeros (0.752%), at 1.092% of annotated rows against 0.666% of decoy rows -- that
per-arm difference IS the bias, so both are counted per (pair, stratum) and printed per arm.

FOUR MEASURABILITY STATES, never two. Absent from the panel, on the panel but below the 40-cell
floor, and on the panel with 0 positive units in every section are three different kinds of "no
number", and the third is MEASURED AND ABSENT: 04_measure.py:228 separates it for that reason and
4,352 of the 40-section pilot's 23,882 below-floor rows are the zero kind. Every per-organ cell
prints one of:
    not on any panel here | below the 40-cell floor here
    on panel here, zero positive units in every section | a value, with n_sections and n_studies
A missing row is never emitted -- an absent row reads as biological absence. A selected section that
produced no row at all (matrix gate, too_few_coords, ERROR) is in n_sections_on_panel and in no
other count, so it is carried per pair as n_sections_on_panel_no_row and printed at load.

THE DISTANCE COLUMNS ARE NEVER ALONE. obs_um travels with null_um, n_b, prev_b and diam_um in the
same row, and the schema banner says what they are. Sorting pairs on obs_um is forbidden: it is
rank-determined by partner prevalence.

THE HETEROGENEITY TEST IS A STUDY PERMUTATION, NOT A COMPARISON OF MEDIANS. Tissue is nested in
study here -- 67 of 108 raw tissue labels come from a single study -- so comparing per-organ
medians tests the study, not the tissue. Permuting whole studies across organs matches every
organ's group count by construction. This is the step that stops the column manufacturing a
universal yes: unmatched, 100% of pilot pairs show >3-fold range across tissues (median 12.7-fold),
but with the group count matched the between- and within-tissue spreads are indistinguishable
(1.96 vs 2.13 fold, Wilcoxon p = 0.91). The test runs on log(ratio), never on log(obs_um)
(between-tissue fold spread 9.29 on obs_um against 1.87 on ratio -- the obs_um spread is the
prevalence difference between tissues).

    /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/05_catalogue.py --tag full
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/data/yzy21/yy/space_agent")
OUT = ROOT / "lr_atlas" / "cpdb"
MIN_STUDIES_PER_CELL = 3      # het_test() ONLY: an organ needs this many study units
                              # before its label can be permuted. Not a reporting gate --
                              # the per-organ `status` no longer mentions it (patch 0.9)
MIN_ORGANS_FOR_HET = 2
N_PERM_HET = 499
MEASURED = ("measured", "same_cell_dominated")
# 'unknown' is a TRAINED class (135 of 245 celltype models carry it; it is the modal label of 22
# sections), not a missing value, so it must never reach a mode as if it were a cell type
CT_ABSTAIN = ("unknown", "nan", "none", "null", "na", "")
CT_THIN = ("not_annotated",)   # labelled section, <50% of the positive set labelled: uninformative
MIN_STUDY_VOTES_FOR_CT = 2     # below this a modal cell type is NULL, never a name
# the bead stratum carries NO cross-study claim. Measured on sections.csv: 157 sections giving 84
# study_id units but only 10 distinct donor_id, and patch 0.8 collapses it to 9 study_key units
# (bead kidney 116 sections / 48 study_id units / 4 study_key / 28 donor ids). On the study_id
# fallback 5 bead organs clear MIN_STUDIES_PER_CELL (kidney 48, lymphoid 10, liver 10, lung 7,
# soft_tissue 4), so het_test() WOULD return permutation p-values for bead pairs built on one
# consortium protocol counted 48 times. The 40-section pilot cannot show this: 2 of its sections
# are beads, so every bead pair came back untested there.
NO_CROSS_STUDY_STRATA = ("bead",)
RNG = np.random.default_rng(7)


def load(tag: str) -> tuple:
    sec = pd.read_csv(OUT / "sections.csv", low_memory=False)
    org = pd.read_csv(OUT / "02_organ_rollup.csv")
    sec = sec.merge(org[["uberon", "organ"]], on="uberon", how="left")
    assert sec.organ.notna().all(), "02_organ_rollup.csv does not cover every UBERON term"
    # the study unit. patch 0.8 gives sections.csv a study_key (publication where known), which
    # collapses the bead stratum from 84 study_id units to 9 and bead kidney from 48 to 4. Until it
    # lands the fallback is study_id, and it says so: on study_id the bead kidney cell claims 48
    # cross-study units over 116 sections against 10 distinct donor ids corpus-wide.
    if "study_key" not in sec.columns:
        sec["study_key"] = sec["study_id"]
        print("WARNING: sections.csv carries no study_key (patch 0.8 has not landed) -- grouping on "
              "study_id, which overstates the bead stratum at %d study units against a real 9"
              % sec.loc[sec.stratum == "bead", "study_id"].nunique())
    # stratum leads every group key from here on; a row with no stratum would be pooled into both
    assert sec.stratum.notna().all(), "sections.csv has rows with no stratum"
    print("%d sections by stratum: %s" % (len(sec), sec.stratum.value_counts().to_dict()))
    shards = sorted((OUT / ("rows_%s" % tag)).glob("*.parquet"))
    print("reading %d shards" % len(shards))
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    print("%s on-panel rows" % f"{len(df):,}")
    keep = ["path", "sid", "study_id", "study_key", "accession", "source", "technology", "stratum",
            "panel_class", "unit", "tissue_raw", "uberon", "organ", "n_units", "diam_um",
            "frac_nn_lt1um", "n_big_components", "donor_id", "disease_state", "gene_id_style"]
    df = df.merge(sec[keep], on="path", how="left")
    # a row that joined no section would carry stratum NaN and drop out of every grouped table
    # below without a trace; it is an abort, not a filter
    assert df.stratum.notna().all(), "%d rows joined no section in sections.csv" % int(
        df.stratum.isna().sum())
    print("on-panel rows by stratum: %s" % df.stratum.value_counts().to_dict())
    # a section that produced NO row is in none of the per-pair counts below, and an absent row
    # reads as biological absence. 04_measure.py returns a log-only record (no shard rows at all)
    # for matrix_scaled/dense_positivity_undefined -- patch 0.2 expects exactly 22 sections /
    # 1,108,933 units / 5 studies -- and for too_few_coords, no_onpanel_pairs and ERROR. None of
    # those paths reach this frame, so the count is printed here, where it is still visible.
    no_row = sec.loc[~sec.path.isin(set(df.path)), ["path", "stratum", "organ"]]
    print("%d of %d selected sections produced no row in rows_%s (matrix-gated, too_few_coords, "
          "no_onpanel_pairs or ERROR -- they appear in n_sections_on_panel and in no other count): "
          "%s" % (len(no_row), len(sec), tag, no_row.stratum.value_counts().to_dict()))
    # ct_* are conditional columns -- 04_measure.py omits them for a section with no cell_type, so
    # a tag whose shards hold no labelled section at all has no such column. Declare it empty and
    # say so here, where the count is visible, instead of failing 300 lines down inside an agg.
    for c in ["ct_a", "ct_b", "ct_link_top", "ct_a_purity"]:
        if c not in df.columns:
            df[c] = np.nan
            print("WARNING: no shard carries %s -- the cell-type lens is empty for this run" % c)
    df["prev_b"] = df.n_b / df.n_cells_measured
    df["prev_a"] = df.n_a / df.n_cells_measured
    df["obs_diam"] = df.obs_um / df.diam_um
    return df, sec


def onpanel_counts(sec: pd.DataFrame) -> pd.DataFrame:
    """n_sections_on_panel per (pair, STRATUM), from the resolved gene sets. Exact, 24M rows cheap.

    Per stratum, never pooled: the bead stratum is whole-transcriptome (Slide-seq, 16,294 median
    genes) and carries 1,523,573 of the on-panel rows (42.8%), so one pooled count would let a pair
    that is nameable only on a puck read as nameable at cell resolution.
    """
    pan = pd.read_parquet(OUT / "panel.parquet")
    # panel.parquet must come from the SAME pair_universe.csv, or every pair carrying a repaired
    # token reads "not on any panel" while 04_measure.py measured it. 03_panel.py resolves the
    # universe against each section's var, so a gene it wrote that is NOT in the universe can only
    # mean the two files were built from different versions. Today this fires: panel.parquet
    # (pre-repair) holds C10ORF99 and has never seen HLA-A, HLA-E or MT-RNR2, so the whole
    # 'Signaling by HLA' class -- 360 on-panel sections / 90 studies / 14 organs after repair --
    # would read as absent. The plan's rerun order is 03_panel.py -> 04_measure.py -> 05.
    uni = pd.read_csv(ROOT / "lr_atlas/pair_universe.csv")
    ug = set(uni.gene_a) | set(uni.gene_b)
    pang = set().union(*(set(g.split("|")) for g in pan.genes.dropna())) if len(pan) else set()
    # This used to print one WARNING blaming staleness for two different facts. After the
    # 2026-12-09 rerun of 03_panel.py the warning still fired, so the cause was never staleness:
    # 03_panel.py stores the NORMALISED symbol (norm() upper-cases and strips prefixes), while the
    # universe keeps CellPhoneDB's own spelling, and the membership test below is case-sensitive.
    # One universe gene differs -- C10orf99, token_status=case_variant -- so panel.parquet holds
    # C10ORF99 and the 20 pairs carrying it (2 annotated: GPR15, SUSD2) are positioned by neither
    # 03_panel.py's set nor 04_measure.py's resolver. Measured: C10ORF99 is on 68 panels but only
    # ONE of them is cell resolution, so no cell-stratum result exists for those pairs either way
    # and re-spelling the universe would buy nothing but a 4.5 h re-measure. The fact is printed
    # as a count of lost pairs, not as advice to rerun a step that has already been rerun.
    import re as _re
    _n = lambda x: _re.sub(r"[-_ ]", "", str(x).strip().upper())
    case_only = sorted(g for g in ug - pang if _n(g) in {_n(q) for q in pang})
    if case_only:
        lost = uni[uni.gene_a.isin(case_only) | uni.gene_b.isin(case_only)]
        print("NOTE: %d universe gene(s) are stored in a spelling panel.parquet normalises away "
              "(%s). The %d pairs carrying them (%d annotated) cannot be positioned and read as "
              "'not on any panel in this stratum' in every stratum."
              % (len(case_only), ", ".join(case_only), len(lost), int(lost.label.sum())))
    never = sorted(g for g in ug - pang if g not in case_only)
    if never:
        # two different reasons a universe gene is in no panel, and calling both "panel absence"
        # was wrong: 23 of the 24 are not symbols at all but tokens 00_repair_universe.py already
        # flagged token_status=unparsed_artefact (HLA, MT, RNR2-FPR2, the HLA-allele-prefixed KIR
        # and LILRB tokens), kept as rows so the defect is named instead of silently dropped. All
        # of them sit on DECOY rows only -- 377 of 12,892 -- so no annotated pair depends on one,
        # and an unmeasurable decoy never enters a decoy baseline, which uses measured rows.
        art = set(uni.gene_a[uni.token_status.eq("unparsed_artefact")]) | \
            set(uni.gene_b[uni.token_status.eq("unparsed_artefact")])
        fake = [g for g in never if g in art]
        real = [g for g in never if g not in art]
        nrow = int((uni.gene_a.isin(fake) | uni.gene_b.isin(fake)).sum()) if fake else 0
        if fake:
            print("NOTE: %d universe 'genes' resolved in no section are not symbols at all -- "
                  "tokens already flagged token_status=unparsed_artefact, on %d pairs, %d of "
                  "them annotated (%s%s)."
                  % (len(fake), nrow,
                     int(uni.label[uni.gene_a.isin(fake) | uni.gene_b.isin(fake)].sum()),
                     ", ".join(fake[:6]), ", ..." if len(fake) > 6 else ""))
        if real:
            print("NOTE: %d real symbol(s) were resolved in no section at all -- genuine panel "
                  "absence (%s)." % (len(real), ", ".join(real)))
    # the mirror image of case_only, and it must exclude it: C10ORF99 is in the panel and not in
    # the universe ONLY because the universe spells it C10orf99, which is the NOTE above, not a
    # version skew. Without this the same gene fired both messages and the WARNING told a reader
    # to rerun a step that would change nothing.
    _ugn = {_n(g) for g in ug}
    unexpected = sorted(q for q in pang - ug if _n(q) not in _ugn)
    if unexpected:
        print("WARNING: panel.parquet resolved %d gene(s) that no universe pair contains, under "
              "any spelling (%s). That can only mean the two files were built from different "
              "universe versions; rerun 03_panel.py."
              % (len(unexpected), ", ".join(unexpected[:8])))
    pan = pan.merge(sec[["path", "stratum", "organ", "study_key"]], on="path")
    by_stratum = {}
    for r in pan.itertuples():
        by_stratum.setdefault(r.stratum, []).append(
            (r.organ, r.study_key, set(r.genes.split("|")) if r.genes else set()))
    recs = []
    for r in uni.itertuples():
        a, b = r.gene_a, r.gene_b
        for stratum, gsets in by_stratum.items():
            hits = [(o, s) for o, s, g in gsets if a in g and b in g]
            recs.append({"gene_a": a, "gene_b": b, "stratum": stratum,
                         "n_sections_on_panel": len(hits),
                         "n_studies_on_panel": len({s for _, s in hits}),
                         "n_organs_on_panel": len({o for o, _ in hits})})
    return pd.DataFrame(recs)


def strata(df: pd.DataFrame) -> pd.DataFrame:
    """section -> (stratum, study, organ). Geometric mean for ratios, so a fold-change averages
    correctly.

    stratum leads the key because a bead section and a cell section of one organ are two different
    measurements, not replicates of one: kidney holds 116 bead against 74 cell sections, and bead
    diam_um is a 10 um bead pitch while cell diam_um is a cell diameter.
    """
    m = df[df.status.isin(MEASURED)].copy()
    m["log_ratio"] = np.log(m.ratio.where(m.ratio > 0))
    m["log_obs_diam"] = np.log(m.obs_diam.where(m.obs_diam > 0))
    g = m.groupby(["gene_a", "gene_b", "stratum", "study_key", "organ"], observed=True)
    return g.agg(n_sections=("path", "size"),
                 log_ratio=("log_ratio", "mean"),
                 log_obs_diam=("log_obs_diam", "mean"),
                 ratio=("ratio", "mean"),
                 vs_decoy=("vs_decoy", "mean"),
                 ratio_noself=("ratio_noself", "mean"),
                 ratio_res=("ratio_res", "mean"),
                 obs_um=("obs_um", "mean"),
                 null_um=("null_um", "mean"),
                 prev_b=("prev_b", "mean"),
                 technology=("technology", lambda x: x.iloc[0])).reset_index()


def het_test(st: pd.DataFrame) -> pd.DataFrame:
    """Per (pair, STRATUM): between-organ variance of study means, against a permutation of
    studies->organs.

    Permuting whole studies keeps every organ's study count, so the test cannot be won by an organ
    simply having more groups -- which is how the unmatched version returned a universal yes.

    One test per stratum, never across: pooled, 116 bead kidney sections would stand in for cell
    kidney studies the test never saw. The bead stratum is refused outright (NO_CROSS_STUDY_STRATA):
    at the study_key level it is 9 units over 9 organs so no bead organ would reach the 3-study
    floor anyway, but on the study_id fallback kidney alone claims 48 -- and an untested verdict is
    the honest answer, printed as one, never left as a missing row.
    """
    recs = []
    for (ga, gb, stratum), g in st.groupby(["gene_a", "gene_b", "stratum"], observed=True):
        n_cells = len(g)
        g = g.dropna(subset=["log_ratio"])
        # ratio == 0 (measured, the distance is zero) and ratio NaN (no null to divide by) both
        # give log_ratio NaN in strata(), so the (study, organ) cells they empty leave the test
        # without appearing in any column. Counted here, never a silent drop.
        n_dropped = n_cells - len(g)
        cnt = g.groupby("organ").study_key.nunique()
        usable = cnt[cnt >= MIN_STUDIES_PER_CELL].index
        g = g[g.organ.isin(usable)]
        rec = {"gene_a": ga, "gene_b": gb, "stratum": stratum,
               "n_organs_in_test": g.organ.nunique(),
               "organs_in_test": "|".join(sorted(g.organ.unique())),
               "n_cells_dropped_degenerate": int(n_dropped)}
        # the bead stratum contributes no cross-study p-value: its 84 study_id units are 10 donors
        # and 9 publications, so a permutation over them permutes one consortium protocol against
        # itself. Without this, 5 bead organs clear the 3-study floor on the fallback key and every
        # bead pair measured in >=2 of them would be handed a het_p_perm.
        if stratum in NO_CROSS_STUDY_STRATA:
            rec["het_status"] = ("untested: the %s stratum carries no cross-study claim (157 "
                                 "sections, 84 study_id units, 9 publications, 10 donor ids)"
                                 % stratum)
            recs.append(rec)
            continue
        if g.organ.nunique() < MIN_ORGANS_FOR_HET:
            rec["het_status"] = "untested: <%d organs with >=%d study units" % (
                MIN_ORGANS_FOR_HET, MIN_STUDIES_PER_CELL)
            recs.append(rec)
            continue
        sm = g.groupby(["study_key", "organ"], observed=True).log_ratio.mean().reset_index()
        obs = sm.groupby("organ").log_ratio.mean().var(ddof=1)
        labs = sm.organ.to_numpy()
        vals = sm.log_ratio.to_numpy()
        perm = np.empty(N_PERM_HET)
        for i in range(N_PERM_HET):
            p = RNG.permutation(labs)
            perm[i] = pd.Series(vals).groupby(p).mean().var(ddof=1)
        # variance components, as a description of where the spread lives
        rec.update({
            "het_status": "tested",
            "het_var_organ": float(obs),
            "het_var_perm_median": float(np.nanmedian(perm)),
            "het_excess": float(obs / np.nanmedian(perm)) if np.nanmedian(perm) > 0 else np.nan,
            "het_p_perm": float((1 + np.nansum(perm >= obs)) / (1 + N_PERM_HET)),
            "het_var_study": float(sm.groupby("study_key").log_ratio.mean().var(ddof=1)),
            "het_var_technology": float(
                g.groupby("technology").log_ratio.mean().var(ddof=1)) if g.technology.nunique() > 1
            else np.nan,
            "n_studies_in_test": int(sm.study_key.nunique())})
        recs.append(rec)
    return pd.DataFrame(recs)


def study_vote(m: pd.DataFrame, col: str, keys: list) -> pd.DataFrame:
    """The modal label of `col` by ONE VOTE PER STUDY, with the count it was taken over.

    A mode over sections is pseudoreplication: one study is 114 of the 1,313 labelled sections
    corpus-wide, the top 6 are 25%, and a study vote already flips second place corpus-wide from
    neuron (140 sections) to fibroblast (22 of 199 studies). Abstentions (CT_ABSTAIN, which holds
    the trained class 'unknown') and the thin-set sentinel (CT_THIN) are dropped before the vote,
    so neither can win it; both are counted in celltype_block() instead.
    """
    out_cols = keys + [col + "_mode", col + "_n_studies_voting", col + "_n_studies_labelled",
                       col + "_vote_share"]
    v = m[m[col].notna() & ~m[col].isin(CT_ABSTAIN + CT_THIN)]
    if not len(v):
        return pd.DataFrame(columns=out_cols)
    asc = [True] * len(keys)
    # sections per (group, study, label) -> that study's single vote; ties go to the first label
    # alphabetically so the value does not depend on row order
    per = (v.groupby(keys + ["study_key", col], observed=True).path.nunique()
           .reset_index(name="n_sections")
           .sort_values(keys + ["study_key", "n_sections", col], ascending=asc + [True, False, True])
           .drop_duplicates(keys + ["study_key"]))
    votes = (per.groupby(keys + [col], observed=True).size().reset_index(name="n_votes")
             .sort_values(keys + ["n_votes", col], ascending=asc + [False, True])
             .drop_duplicates(keys)
             .rename(columns={col: col + "_mode", "n_votes": col + "_n_studies_voting"}))
    tot = per.groupby(keys, observed=True).study_key.nunique().reset_index(
        name=col + "_n_studies_labelled")
    out = votes.merge(tot, on=keys)
    out[col + "_vote_share"] = out[col + "_n_studies_voting"] / out[col + "_n_studies_labelled"]
    return out[out_cols]


def celltype_block(m: pd.DataFrame, keys: list, cols=("ct_a", "ct_b")) -> pd.DataFrame:
    """The cell-type lens for one grouping, with its OWN denominator attached to every field.

    Within a group each row is one section, so these counts are section counts. Four states, never
    one, because a mode cannot tell them apart (each tested on BOTH sides of the pair):
        ct_missing    ct_a/ct_b NaN          section carries no labels at all -- NOT MEASURED
                      (390 of 1,703 sections; 0 of 72 bead sections carry labels against 438 of 489
                      cell sections in the 561-section partial run, 30.3% of measured rows)
        ct_thin       == not_annotated       labelled, <50% of the positive set labelled -- measured
                      and uninformative (191 rows in that run)
        ct_abstain    in CT_ABSTAIN          the modal label was 'unknown', a trained class in 135
                      of 245 models and the modal label of 22 sections -- NOT a cell type
        available     a usable label on both sides; only these rows feed a mode or a purity
    Below MIN_STUDY_VOTES_FOR_CT studies the mode is NULL, not a name: a modal cell-type pair is
    never emitted without the vote count it was taken over.
    """
    # the state of the PAIR of labels, because that is what the catalogue reports: a section whose
    # A side is a cell type and whose B side abstained cannot contribute a cell-type pair
    v = m.assign(_miss=m.ct_a.isna() | m.ct_b.isna(),
                 _thin=m.ct_a.isin(CT_THIN) | m.ct_b.isin(CT_THIN),
                 _abst=m.ct_a.isin(CT_ABSTAIN) | m.ct_b.isin(CT_ABSTAIN))
    v["_ok"] = ~(v._miss | v._thin | v._abst)
    out = v.groupby(keys, observed=True).agg(
        n_sections_ct_total=("path", "nunique"),
        n_sections_ct_missing=("_miss", "sum"),
        n_sections_ct_thin=("_thin", "sum"),
        n_sections_ct_abstain=("_abst", "sum"),
        n_sections_ct_available=("_ok", "sum")).reset_index()
    ok = v[v._ok]
    out = out.merge(ok.groupby(keys, observed=True).agg(
        n_studies_ct_available=("study_key", "nunique"),
        ct_purity_median=("ct_a_purity", "median")).reset_index(), on=keys, how="left")
    out["n_studies_ct_available"] = out.n_studies_ct_available.fillna(0).astype(int)
    for c in cols:
        out = out.merge(study_vote(ok, c, keys), on=keys, how="left")
    out["ct_status"] = np.where(
        out.n_sections_ct_available > 0,
        np.where(out.n_studies_ct_available < MIN_STUDY_VOTES_FOR_CT,
                 "labelled, below the %d-study vote floor" % MIN_STUDY_VOTES_FOR_CT, "reported"),
        np.where(out.n_sections_ct_missing == out.n_sections_ct_total,
                 "no cell-type labels here",
                 # a cell that holds BOTH unlabelled sections and thin/abstaining ones is two
                 # facts, and "every section was thin" is false for the unlabelled half: 189 of
                 # 21,816 (pair, stratum) cells on the partial run are this mixture
                 np.where(out.n_sections_ct_missing > 0,
                          "mixed: some sections carry no labels, the rest were thin or abstained",
                          "labelled, but every section was thin or abstained")))
    if "stratum" in keys:
        # the bead stratum is cell-type-free by construction, not by omission, and must say which
        out.loc[(out.stratum == "bead") & (out.n_sections_ct_available == 0), "ct_status"] = (
            "bead stratum: cell-type-free by construction (annotate.py CELL_TECH omits Slide-seq)")
    # a mode without enough votes is a NULL, never a name -- and the floor is per column, because
    # ct_link_top can be voted by fewer studies than ct_a when the two sides are rarely co-labelled
    for c in cols:
        thin_vote = out[c + "_n_studies_labelled"].fillna(0) < MIN_STUDY_VOTES_FOR_CT
        out.loc[out.ct_status.ne("reported") | thin_vote, c + "_mode"] = np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()

    df, sec = load(args.tag)
    # per stratum, because the two strata do not share a keep rate: never one pooled status table
    print("\nSTATUS BY STRATUM (rows)\n%s"
          % df.groupby(["stratum", "status"]).size().unstack(fill_value=0).to_string())
    # A homodimer's standard ratio is 0 by construction (every A+ unit is its own nearest B+
    # unit), so its vs_decoy = 0 - decoy median ~ -1.0 whatever the real clustering, and it
    # ranked the 18 homodimer rows first on every vs_decoy sort. Give self-pairs the noself
    # analogue: ratio_noself minus the median ratio_noself of the SAME section's measured decoys
    # (>= 20, as 04_measure.add_decoy_baseline requires), and use it as their vs_decoy everywhere.
    _m = df.status.isin(MEASURED)
    _dec = df[_m & df.is_decoy].groupby("path", observed=True).ratio_noself.agg(["median", "size"])
    _base = _dec["median"].where(_dec["size"] >= 20)
    _self = df.gene_a.astype(str).str.upper().eq(df.gene_b.astype(str).str.upper())
    df["vs_decoy_noself"] = df.ratio_noself - df.path.map(_base).astype(float)
    df.loc[_self, "vs_decoy"] = df.loc[_self, "vs_decoy_noself"]
    print("self-pair rows given the noself vs_decoy: %d (finite %d)"
          % (int((_self & _m).sum()), int(df.loc[_self & _m, "vs_decoy"].notna().sum())))
    meas = df[df.status.isin(MEASURED)]

    # a NaN ratio (null_um == 0, NOT measured) and a ratio of exactly 0 (>half the A+ set is B+,
    # measured and the answer is zero) are two different facts that .median() absorbs without
    # trace. Measured on the 561-section partial run: 0 NaN, 4,357 of 579,348 zeros (0.752%),
    # 1.092% of annotated rows against 0.666% of decoy rows -- that difference is the bias, so the
    # rates are printed per arm and per stratum, never pooled into one "n dropped" line.
    zz = meas.assign(ratio_nan=meas.ratio.isna(), ratio_zero=meas.ratio.eq(0))
    print("\nRATIO DEGENERACY (counted, never absorbed into a median)\n%s"
          % zz.groupby(["stratum", "is_decoy"]).agg(
              n_measured=("ratio", "size"), n_ratio_nan=("ratio_nan", "sum"),
              n_ratio_zero=("ratio_zero", "sum")).assign(
              frac_nan=lambda t: (t.n_ratio_nan / t.n_measured).round(5),
              frac_zero=lambda t: (t.n_ratio_zero / t.n_measured).round(5)).to_string())

    # the cell-type lens has its own denominator and it is not the measured one
    ctc = meas.assign(ct_ok=~(meas.ct_a.isna() | meas.ct_a.isin(CT_THIN + CT_ABSTAIN)))
    print("\nCELL-TYPE LENS COVERAGE (never printed beside a measured count as if it were one)\n%s"
          % ctc.groupby("stratum").agg(
              rows_measured=("ct_ok", "size"), rows_ct_usable=("ct_ok", "sum"),
              sections_measured=("path", "nunique")).to_string())
    for lab, sub in (("usable label", ctc[ctc.ct_ok]), ("no labels at all", meas[meas.ct_a.isna()]),
                     ("thin (<50% labelled)", meas[meas.ct_a.isin(CT_THIN)]),
                     ("abstained ('unknown')", meas[meas.ct_a.isin(CT_ABSTAIN)])):
        print("  rows %-22s %9s   sections %4d   studies %3d"
              % (lab, f"{len(sub):,}", sub.path.nunique(), sub.study_key.nunique()))

    # the standing prevalence calibration, re-emitted every run
    dec = meas[meas.is_decoy]
    bands = pd.cut(dec.prev_b, [0, 0.05, 0.10, 0.25, 0.40, 0.50, 1.0])
    cal = dec.groupby(bands, observed=True).agg(
        n=("ratio", "size"), decoy_median_ratio=("ratio", "median")).round(4)
    print("\nPREVALENCE CALIBRATION (decoy median ratio by prev_b band)\n%s" % cal.to_string())
    cal.to_csv(OUT / "prevalence_calibration.csv")

    print("\nprevalence-locked, as expected from the geometry:")
    rho = meas.groupby("path").apply(
        lambda g: stats.spearmanr(g.prev_b, g.obs_um).statistic if len(g) > 20 else np.nan,
        include_groups=False).dropna()
    print("  within-section Spearman(prev_b, obs_um): median %.3f  p10 %.3f  p90 %.3f  (n=%d)"
          % (rho.median(), rho.quantile(0.1), rho.quantile(0.9), len(rho)))
    rr = meas.groupby("path").apply(
        lambda g: stats.spearmanr(g.prev_b, g.ratio).statistic if len(g) > 20 else np.nan,
        include_groups=False).dropna()
    print("  the same on ratio:                       median %.3f  (this is why ratio exists)"
          % rr.median())

    st = strata(df)
    st.to_parquet(OUT / "strata.parquet", index=False)
    print("\n%s (pair, stratum, study, organ) cells: %s"
          % (f"{len(st):,}", st.stratum.value_counts().to_dict()))

    # ---- the catalogue row -------------------------------------------------------------------
    def q1(x):
        return x.quantile(0.25)

    def q3(x):
        return x.quantile(0.75)

    # keyed on (pair, STRATUM): pooled, the 116 bead and 74 cell kidney sections share every
    # denominator in this row and the obs_um_median is an average of bead pitches and cell diameters
    pair = meas.groupby(["gene_a", "gene_b", "stratum"], observed=True).agg(
        classification=("classification", "first"), is_decoy=("is_decoy", "first"),
        n_sections_measured=("path", "nunique"),
        n_studies_measured=("study_key", "nunique"),
        n_organs_measured=("organ", "nunique"),
        n_uberon_measured=("uberon", "nunique"),
        obs_um_median=("obs_um", "median"), obs_um_q1=("obs_um", q1), obs_um_q3=("obs_um", q3),
        null_um_median=("null_um", "median"), prev_b_median=("prev_b", "median"),
        # the noself variant is the ONLY non-degenerate distance a homodimer has. When A and B are
        # the same gene every A+ unit is its own nearest B+ unit, so obs_um is identically 0 and
        # the row is stamped same_cell_dominated; obs_um_noself takes the nearest OTHER positive
        # unit, which measures how tightly the positive set clusters. Carried for every pair, not
        # just the self-pairs, so the two statistics stay comparable, and 09_annotation.py names
        # which one a row reports in hsa_distance_variant -- a 0 can never read as "they touch".
        obs_um_noself_median=("obs_um_noself", "median"),
        obs_um_noself_q1=("obs_um_noself", q1), obs_um_noself_q3=("obs_um_noself", q3),
        null_um_noself_median=("null_um_noself", "median"),
        n_b_median=("n_b", "median"), diam_um_median=("diam_um", "median"),
        obs_diam_median=("obs_diam", "median"),
        ratio_median=("ratio", "median"), ratio_q1=("ratio", q1), ratio_q3=("ratio", q3),
        vs_decoy_median=("vs_decoy", "median"), vs_decoy_q1=("vs_decoy", q1),
        vs_decoy_q3=("vs_decoy", q3),
        ratio_res_median=("ratio_res", "median"),
        ratio_noself_median=("ratio_noself", "median"),
        coex_median=("coex", "median"),
        n_suppressed_same_cell=("status", lambda x: int((x == "same_cell_dominated").sum())),
        # the two degenerate values kept apart: NaN is "no null to divide by, not measured", 0 is
        # "measured and the distance is zero". ratio_median hides both (0.752% of measured rows
        # are exactly 0, and the annotated arm carries 1.64x the decoy rate)
        n_ratio_nan=("ratio", lambda x: int(x.isna().sum())),
        n_ratio_zero=("ratio", lambda x: int((x == 0).sum())),
        gene_src_values=("gene_src", lambda x: "|".join(sorted(set(x)))),
        technologies=("technology", lambda x: "|".join(sorted(set(x)))),
    ).reset_index()
    # the cell-type block is conditional and carries its own denominator: ct_a/ct_b, their study
    # vote counts, and n_sections_ct_available / n_studies_ct_available replace the old single
    # n_rows_not_annotated, which summed "no labels at all" and "labelled but thin" into one number
    ct_pair = celltype_block(meas, ["gene_a", "gene_b", "stratum"])

    floors = df[~df.status.isin(MEASURED)].groupby(
        ["gene_a", "gene_b", "stratum"], observed=True).agg(
        n_sections_below_floor=("status", lambda x: int((x == "below_min_cells").sum())),
        n_sections_prevalence_blocked=("status", lambda x: int((x == "prevalence_blocked").sum())),
        # patch 0.3's on_panel_zero_detected is MEASURED AND ABSENT -- the gene is on the panel and
        # no unit expresses it -- which is not the fact "1-39 positive units, not measured", and is
        # not the fact "the matrix gate refused the section". 04_measure.py:228 separates them for
        # that reason and 4,352 of the 40-section pilot's 23,882 below-floor rows (18.2%, 8.6% of
        # all 50,828) are the zero kind, so one "other" bucket would re-merge the largest of the
        # three back into the smallest.
        n_sections_zero_detected=("status",
                                  lambda x: int((x == "on_panel_zero_detected").sum())),
        # anything still outside the four named statuses must not fall between them and vanish
        n_sections_not_measured_other=("status", lambda x: int((~x.isin(
            ["below_min_cells", "prevalence_blocked", "on_panel_zero_detected"])).sum())),
    ).reset_index()

    uni = pd.read_csv(ROOT / "lr_atlas/pair_universe.csv")
    strata_present = sorted(sec.stratum.unique())
    cat = uni[["gene_a", "gene_b", "directionality", "classification"]].rename(
        columns={"classification": "classification_src"})
    # one row per (pair, stratum), both strata always present: a pair nameable only on a puck must
    # not read as measured at cell resolution, and a stratum's zero must be printed, not absent
    cat = cat.merge(pd.DataFrame({"stratum": strata_present}), how="cross")
    KEYS = ["gene_a", "gene_b", "stratum"]
    cat = cat.merge(onpanel_counts(sec), on=KEYS, how="left")
    cat = cat.merge(pair.drop(columns=["classification"]), on=KEYS, how="left")
    cat = cat.merge(floors, on=KEYS, how="left")
    cat = cat.merge(het_test(st), on=KEYS, how="left")
    cat = cat.merge(ct_pair, on=KEYS, how="left")

    # sign tests on STRATA, never on sections
    sg = st.groupby(KEYS, observed=True)
    sign = sg.apply(lambda g: pd.Series({
        "n_strata": len(g),          # (study, organ) cells inside this stratum, not strata
        "sign_frac_ratio_lt1": float((g.ratio < 1).mean()),
        "sign_p_ratio": float(stats.binomtest(int((g.ratio < 1).sum()), len(g), 0.5).pvalue),
        "sign_frac_vsdecoy_lt0": float((g.vs_decoy < 0).mean()) if g.vs_decoy.notna().any() else np.nan,
        "sign_p_vsdecoy": float(stats.binomtest(int((g.vs_decoy < 0).sum()),
                                                int(g.vs_decoy.notna().sum()), 0.5).pvalue)
        if g.vs_decoy.notna().sum() > 0 else np.nan,
    }), include_groups=False).reset_index()
    cat = cat.merge(sign, on=KEYS, how="left")

    for c in ["n_sections_on_panel", "n_studies_on_panel", "n_organs_on_panel",
              "n_sections_measured", "n_sections_below_floor",
              "n_sections_prevalence_blocked", "n_sections_zero_detected",
              "n_sections_not_measured_other",
              "n_studies_measured", "n_organs_measured", "n_ratio_nan", "n_ratio_zero",
              # the cell-type denominators are counts in their own right: a missing merge is a 0
              # section count, never a blank that reads as "not applicable"
              "n_sections_ct_total", "n_sections_ct_missing", "n_sections_ct_thin",
              "n_sections_ct_abstain", "n_sections_ct_available", "n_studies_ct_available"]:
        cat[c] = cat[c].fillna(0).astype(int)
    cat["ct_status"] = cat.ct_status.fillna("no measured section in this stratum")
    # the verdict is now per stratum, and it has to say so: 7,391 of 14,425 measured pairs in the
    # 628-section partial run are measured in BOTH strata, and a pair measurable only on a puck
    # read as "measured" would be read as a cell-resolution result
    cat["measurability"] = np.where(
        cat.n_sections_on_panel == 0, "not on any panel in this stratum",
        np.where(cat.n_sections_measured > 0, "measured",
                 # "the panel lacks the gene", "too few positive cells" and "on panel and nothing
                 # expressed it" are three facts, and the middle string was carrying all of the
                 # third. Only the unambiguous case is renamed: no section reached 1-39 positive
                 # units, every non-measured section detected exactly 0
                 np.where((cat.n_sections_below_floor == 0) & (cat.n_sections_zero_detected > 0),
                          "on panel, zero positive units in every section",
                          "on panel but never above the 40-cell floor")))
    # panel.parquet's on-panel set and 04_measure.py's agree pair-for-pair -- verified exact on the
    # 40-section pilot, 0 disagreements over all 15,591 pairs -- so this difference is sections that
    # produced no row (matrix-gated, too_few_coords, ERROR, or a tag that ran a subset), and it is
    # the only place they are visible per pair. Negative means panel.parquet is older than the
    # universe the rows were measured against, which would print a measured pair as off-panel.
    cat["n_sections_on_panel_no_row"] = (
        cat.n_sections_on_panel - cat.n_sections_measured - cat.n_sections_below_floor
        - cat.n_sections_prevalence_blocked - cat.n_sections_zero_detected
        - cat.n_sections_not_measured_other)
    assert (cat.n_sections_on_panel_no_row >= 0).all(), (
        "%d (pair, stratum) rows have more measured sections than panel.parquet says are on panel "
        "-- panel.parquet predates pair_universe.csv; rerun 03_panel.py"
        % int((cat.n_sections_on_panel_no_row < 0).sum()))
    cat["is_decoy"] = cat.directionality.eq("decoy")

    # ---- the per-organ block -----------------------------------------------------------------
    # every (pair, STRATUM, organ) that is on panel somewhere gets a row, including the absent
    # states. Kidney is the worked example -- 190 sections corpus-wide, 116 of them beads with
    # zero labels. Measured on the 628-section partial run (90 kidney sections, 56 bead / 34 cell):
    # pooled obs_um_median 111.4 um against 43.9 (cell) and 133.3 (bead), a 2.5x inflation of the
    # cell answer, with a ct_link_top drawn from the 23.6% of rows that carry a usable label, all
    # of them from the cell stratum.
    okeys = ["gene_a", "gene_b", "stratum", "organ"]
    pan = pd.read_parquet(OUT / "panel.parquet").merge(
        sec[["path", "stratum", "organ", "study_key"]], on="path")
    gsets = {}
    for r in pan.itertuples():
        gsets.setdefault((r.stratum, r.organ), []).append(
            (r.study_key, set(r.genes.split("|")) if r.genes else set()))
    om = meas.groupby(okeys, observed=True).agg(
        n_sections_measured=("path", "nunique"), n_studies_measured=("study_key", "nunique"),
        obs_um_median=("obs_um", "median"), null_um_median=("null_um", "median"),
        # same reason as the pair table: a homodimer's obs_um is 0 by construction
        obs_um_noself_median=("obs_um_noself", "median"),
        null_um_noself_median=("null_um_noself", "median"),
        ratio_noself_median=("ratio_noself", "median"),
        prev_b_median=("prev_b", "median"), ratio_median=("ratio", "median"),
        vs_decoy_median=("vs_decoy", "median"), diam_um_median=("diam_um", "median"),
        # the degenerate rows behind every median in this row, kept apart as two counts
        n_ratio_nan=("ratio", lambda x: int(x.isna().sum())),
        n_ratio_zero=("ratio", lambda x: int((x == 0).sum())),
    ).reset_index()
    # ct_link_top is a PAIR of labels, so it inherits the vocabulary problem twice: it is voted one
    # study at a time, 'unknown' is excluded by name, and it never appears without its denominator
    ct_org = celltype_block(meas, okeys, cols=("ct_a", "ct_b", "ct_link_top"))
    # the pair table's three-way split, repeated per organ, because this is the table a reader
    # asks "is this interaction present in kidney" of: a cell whose sections all detected 0
    # positive units is MEASURED AND ABSENT and must not read as a 40-cell floor miss. Vectorised
    # (size + unstack), not four lambdas, because this groupby has ~10^5 groups on the corpus.
    NM_NAMED = ("below_min_cells", "prevalence_blocked", "on_panel_zero_detected")
    nm = df[~df.status.isin(MEASURED)]
    ofl = (nm.assign(_s=nm.status.where(nm.status.isin(NM_NAMED), "other"))
           .groupby(okeys + ["_s"], observed=True).size().unstack("_s", fill_value=0)
           .reindex(columns=list(NM_NAMED) + ["other"], fill_value=0)
           .rename(columns={"below_min_cells": "n_sections_below_floor",
                            "prevalence_blocked": "n_sections_prevalence_blocked",
                            "on_panel_zero_detected": "n_sections_zero_detected",
                            "other": "n_sections_not_measured_other"}).reset_index())
    recs = []
    for r in uni.itertuples():
        for (stratum, organ), lst in gsets.items():
            hit = [(s, g) for s, g in lst if r.gene_a in g and r.gene_b in g]
            recs.append({"gene_a": r.gene_a, "gene_b": r.gene_b, "stratum": stratum,
                         "organ": organ,
                         "n_sections_in_organ": len(lst),
                         "n_sections_on_panel": len(hit),
                         "n_studies_on_panel": len({s for s, _ in hit})})
    org_block = pd.DataFrame(recs).merge(om, on=okeys, how="left").merge(
        ct_org, on=okeys, how="left").merge(ofl, on=okeys, how="left")
    # the same int cast the pair table gets, and for the same reason: a row left with
    # n_sections_measured 0 beside n_studies_measured NaN and n_ratio_nan NaN states one count as
    # zero and the next two as unknown for the identical fact. `status` is what says "not measured
    # here"; these are counts, and a blank in a count reads as "not applicable"
    for c in ["n_sections_measured", "n_studies_measured", "n_ratio_nan", "n_ratio_zero",
              "n_sections_below_floor", "n_sections_prevalence_blocked",
              "n_sections_zero_detected", "n_sections_not_measured_other",
              "n_sections_ct_total", "n_sections_ct_missing", "n_sections_ct_thin",
              "n_sections_ct_abstain", "n_sections_ct_available", "n_studies_ct_available"]:
        org_block[c] = org_block[c].fillna(0).astype(int)
    # patch 0.9: the study floor is OFF this label. A cell measured in 2 study units WAS
    # measured -- the number sits in n_studies_measured in the same row, so anyone who wants to
    # require 3 can filter on it -- and folding it into `status` relabelled a real measurement as
    # if it had not happened, which is what the reader uses this column to find out. The floor
    # stays where it is a TEST requirement and nowhere else: het_test() needs >=3 study units in
    # an organ to permute organ labels at all (lines 228/246), and that is reported in
    # het_status, per pair, as "untested: <2 organs with >=3 study units".
    org_block["status"] = np.where(
        org_block.n_sections_on_panel == 0, "not on any panel here",
        np.where(org_block.n_sections_measured > 0, "measured",
                 # on panel and nothing expressed it is a measured zero, not a floor miss
                 np.where((org_block.n_sections_below_floor == 0)
                          & (org_block.n_sections_zero_detected > 0),
                          "on panel here, zero positive units in every section",
                          "below the 40-cell floor here")))
    # the "" sentinel is gone: ct_link_top now holds a value or the reason there is none, so it
    # cannot be read as "labelled, and no dominant link" when the organ has no labels at all
    org_block["ct_status"] = org_block.ct_status.fillna("no measured section here")
    # "no dominant link" was never a fact this code can observe: a study vote returns the top
    # label whenever one usable value exists, so a NULL mode under ct_status == "reported" means
    # either that NO section reported an A->B link (04_measure.py:391 writes "" when no labelled
    # A+ cell has a labelled nearest B -- not measured) or that the link's own study count is
    # below the floor, which ct_a and ct_b can clear while the link does not. Two facts, named.
    _link_n = org_block.ct_link_top_n_studies_labelled.fillna(0)
    org_block["ct_link_top"] = np.where(
        org_block.ct_status.ne("reported"), org_block.ct_status,
        np.where(org_block.ct_link_top_mode.notna(), org_block.ct_link_top_mode,
                 np.where(_link_n == 0,
                          "labelled on both sides, but no section reported an A->B link",
                          "labelled, the link is below the %d-study vote floor"
                          % MIN_STUDY_VOTES_FOR_CT)))
    # check 17: with stratum in the key one (pair, organ) holds at most one row per stratum. More
    # than that means a group key was dropped above and two strata are sharing a denominator again.
    assert org_block.groupby(["gene_a", "gene_b", "organ"]).size().max() <= len(strata_present), \
        "a (pair, organ) cell holds more rows than there are strata -- a group key was lost"

    cat.to_parquet(OUT / "catalogue_pairs.parquet", index=False)
    org_block.to_parquet(OUT / "catalogue_by_organ.parquet", index=False)

    npairs = cat[["gene_a", "gene_b"]].drop_duplicates()
    print("\nCATALOGUE  %s rows = %s pairs x %d strata (%d annotated pairs, %d decoy)"
          % (f"{len(cat):,}", f"{len(npairs):,}", len(strata_present),
             int((~cat.is_decoy).groupby([cat.gene_a, cat.gene_b]).first().sum()),
             int(cat.is_decoy.groupby([cat.gene_a, cat.gene_b]).first().sum())))
    print(cat.groupby(["stratum", "measurability"]).size().unstack(fill_value=0).to_string())
    # one block per stratum: a pooled coverage line is the thing patch 0.9 exists to prevent
    for stratum in strata_present:
        ann = cat[(~cat.is_decoy) & (cat.stratum == stratum)]
        print("\n[%s stratum] annotated-pair coverage: median pair on panel in %.0f sections / "
              "%.0f studies / %.0f organs; measured in %.0f sections"
              % (stratum, ann.n_sections_on_panel.median(), ann.n_studies_on_panel.median(),
                 ann.n_organs_on_panel.median(), ann.n_sections_measured.median()))
        print("  pairs on no panel at all in this stratum: %d of %d"
              % ((ann.n_sections_on_panel == 0).sum(), len(ann)))
        print("  cell-type lens: %s" % ann.ct_status.value_counts().to_dict())
        print("  pairs with a reported cell-type mode: %d; median studies behind it: %s"
              % (int(ann.ct_status.eq("reported").sum()),
                 ann.loc[ann.ct_status.eq("reported"), "n_studies_ct_available"].median()))
        print("  degenerate rows behind the medians: %s NaN ratio, %s ratio == 0"
              % (f"{int(ann.n_ratio_nan.sum()):,}", f"{int(ann.n_ratio_zero.sum()):,}"))
        # the non-measured rows, each as its own fact. The last two are the ones that would
        # otherwise be invisible: a zero-detected section is MEASURED AND ABSENT, and a section
        # with no row at all is in n_sections_on_panel and in nothing else
        print("  not-measured sections behind those pairs: below floor %s | prevalence blocked %s "
              "| detected 0 units %s | other status %s | no row at all %s"
              % tuple(f"{int(ann[c].sum()):,}" for c in
                      ("n_sections_below_floor", "n_sections_prevalence_blocked",
                       "n_sections_zero_detected", "n_sections_not_measured_other",
                       "n_sections_on_panel_no_row")))
        print("  (study, organ) cells dropped from the heterogeneity test for a degenerate "
              "log(ratio): %s"
              % f"{int(cat.loc[cat.stratum == stratum, 'n_cells_dropped_degenerate'].sum()):,}")
        print("  heterogeneity: %s"
              % cat.loc[cat.stratum == stratum, "het_status"].fillna(
                  "untested: no measured stratum cell").value_counts().to_dict())
        t = cat[(cat.het_status == "tested") & (cat.stratum == stratum)]
        if len(t):
            print("    tested %d; fraction at p<0.05: annotated %.3f, decoy %.3f (null 0.05)"
                  % (len(t), (t[~t.is_decoy].het_p_perm < 0.05).mean(),
                     (t[t.is_decoy].het_p_perm < 0.05).mean()))
            print("    median excess variance (observed / permuted): annotated %.3f, decoy %.3f"
                  % (t[~t.is_decoy].het_excess.median(), t[t.is_decoy].het_excess.median()))
    print("\nper-organ block %s rows\n%s"
          % (f"{len(org_block):,}",
             org_block.groupby(["stratum", "status"]).size().unstack(fill_value=0).to_string()))
    print("ct_link_top in the organ block: %s"
          % org_block[org_block.status.str.startswith("measured")].ct_status
          .value_counts().to_dict())
    print("\nwrote catalogue_pairs.parquet, catalogue_by_organ.parquet, strata.parquet")


if __name__ == "__main__":
    sys.exit(main())
