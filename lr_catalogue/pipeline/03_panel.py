"""Which universe genes each section can actually see, and from which var column.

Why this is its own step. `cell_distance_all.py` and `coexpr_confound.py` build their gene index
from `a.var_names` alone. 182 of the on-disk sections index `var` by Ensembl ID -- 181 Slide-seq
plus 1 Xenium, already flagged as `gene_id_style == "ensembl"` in sample_manifest.csv -- and every
one of them would match zero symbols and emit zero rows. A whole technology stratum would read as
"no interaction is measurable in beads", which is a bug, not a result. `score.to_symbols` already
solves it (it was written after 48 Visium samples were discarded for the same reason); this step
runs it corpus-wide, once, and records WHICH column supplied the symbols so a silent failure is
visible in the output.

Writing the resolved gene set per section also makes `off_panel` exact at aggregation time without
storing 24M mostly-empty rows: on-panel for a pair is a set membership test against these lists.

Four traps turn a whole-transcriptome section into "measured and absent", and each one is silent.
(1) `var/_index` is a nullable-string GROUP (`values`/`mask`) in 1,534 of 1,534 sections here, a
categorical GROUP (`categories`/`codes`) in others, and a plain dataset in the rest; a reader that
handles one shape returns nothing for the other two. (2) an Ensembl index with the symbol in
`feature_name` (68 sections), (3) in `hugo_symbol` (62), `gene` (11) or `HGNC` (1) -- 142 of the
1,534 kept sections keep no symbol in the index, and a `var_names`-only lookup gives zero hits on
all 142: 141 of the 157 bead sections plus 1 Xenium. (4) genome prefixes (`GRCh38_`, `GRCh38__`).
So the gene set is the UNION over every string column of `var`, not the one column that scores
best, and `gene_src` records which column supplied the most symbols.
The assert at the end of `main` is what makes it safe: chasing column names one at a time failed
three times in the sister pipeline, and a whole-transcriptome section with a non-empty `var` and
ZERO universe matches raises instead of printing a zero.

On panel is NOT measurable. These counts are an upper bound: a measured 50.2% of on-panel pairs
fall below MIN_CELLS=40 on one side or both (finding "53.3% of pairs that are nameable on panel are
not measurable"), and the keep rate runs 0.249 on Slide-seq beads to 1.000 on Atera and STARmap, so
the pooled figure is never the one to quote. `04_measure.py` decides measurability; no count here
may be read as a measurable count.

Rerunnable by construction, and it must be rerun after `pair_universe.csv` is repaired: nothing is
cached between runs, and every row is stamped with the universe build it was resolved against.

    /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/03_panel.py            # all sections
    /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/03_panel.py --limit 20 # smoke test
"""
import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path("/data/yzy21/yy/space_agent")
OUT = ROOT / "lr_atlas" / "cpdb"
WORKERS = 24
# score.SYMBOL_COLS IMPORTED, never copied: 04_measure.py resolves positions with
# `score.to_symbols`, and a local copy of its column list is how the divergence below stayed
# invisible -- this file's old "mirrors score.SYMBOL_COLS" comment sat above a list of 11 names
# while score's holds 8, missing HGNC, `gene` and `name`. Imported, the gap re-measures itself.
sys.path.insert(0, str(ROOT / "lr_atlas"))
from score import SYMBOL_COLS as SCORE_SYMBOL_COLS      # noqa: E402
# tried in THIS order here, which is wider than score's on purpose (see the gap report in main)
SYMBOL_COLS = ("hugo_symbol", "feature_name", "gene_symbols", "gene_symbol", "gene_name",
               "symbol", "gene_ids", "SYMBOL", "HGNC", "gene", "name")
# `[_-]{1,2}`, not `[_-]`: cellranger writes the genome prefix with one underscore (GRCh38_ACTB)
# and, in a multi-genome reference, with two (GRCh38__ACTB). With a single-separator pattern the
# two-underscore form leaves `_ACTB`, which matches no universe token, and the gene reads as absent
# on the whole section. Measured on this corpus: 0 of 1,534 sections carry either form today (the
# only prefix-shaped tokens are 11 `Human_<GENE>_<ALT|WT>` mutation probes in 4 Xenium Prime
# sections, which resolve to no universe gene, hits 858 with and without the strip), so this is a
# guard for the rerun after the universe repair, not a fix to a number in today's output.
_PREFIX = re.compile(r"^(GRCH38|GRCH37|HG38|HG19|HUMAN|MM10|GRCM38|GRCM39|MOUSE)[_-]{1,2}")
_SUFFIX = re.compile(r"(\.\d+|-V\d+(-PRIME|-ALT)?)$")


def norm(x) -> str:
    s = str(x).strip().upper()
    return _SUFFIX.sub("", _PREFIX.sub("", s))


def read_col(h, node):
    """Read a var column out of h5ad without anndata: plain array, categorical, or nullable."""
    o = h[node]
    if isinstance(o, h5py.Group):
        if "categories" in o:
            codes = np.asarray(o["codes"][:])
            cats = np.asarray(o["categories"].asstr()[:])
            # code -1 means "no value", and `cats[-1]` is the LAST CATEGORY, so a plain fancy-index
            # hands back a real gene symbol for a missing one. Measured: 63 sections carry negative
            # codes over 199,324 var rows (HuBMAP `hugo_symbol`, 2,904-3,336 rows each). Today the
            # last category is ZZZ3/ZZEF1 and the mis-read adds 0 false universe genes on all 63 --
            # but if it ever is a universe gene, that gene reads as present on the panel and
            # 04_measure.py scores a different column's counts under its name.
            return np.where(codes < 0, "", cats[np.clip(codes, 0, None)])
        if "values" in o:
            v = o["values"]
            vals = v.asstr()[:] if v.dtype.kind in "OS" else v[:]
            # a nullable string array stores the missing positions in `mask`, and `values` holds
            # arbitrary filler there. 0 masked entries in the index of all 1,534 sections today;
            # without this a filler string could enter the panel as a gene.
            if "mask" in o:
                vals = np.where(np.asarray(o["mask"][:]), "", vals)
            return vals
        return None
    return o.asstr()[:] if o.dtype.kind in "OS" else o[:]


def scan(path: str, universe: set) -> dict:
    try:
        with h5py.File(path, "r") as h:
            var = h["var"]
            key = var.attrs.get("_index", "_index")
            key = key.decode() if isinstance(key, bytes) else key
            # EVERY string column of var, index first, then score.SYMBOL_COLS order, then the rest
            # alphabetically. The old loop stopped at `len(best) < 50`, so a section whose index
            # already found 50 symbols never looked at a second symbol column; and it only tried
            # the 11 names in SYMBOL_COLS, which is how `HGNC` (1 section, 88 genes) and `gene`
            # (11 sections, median 1,180 genes) were nearly lost. Reading all of them costs 2.9 s
            # of wall time over all 1,534 sections at 24 workers, measured.
            ordered = [key] + [c for c in SYMBOL_COLS if c in var and c != key]
            ordered += [c for c in sorted(var.keys()) if c not in ordered]
            hits, unread, lens, n_index = {}, [], [], 0
            for col in ordered:
                try:
                    vals = read_col(h, "var/%s" % col)
                except Exception as exc:           # noqa: BLE001 - a malformed column is not fatal
                    unread.append("%s:%s" % (col, type(exc).__name__))
                    continue
                if vals is None:                   # a group that is neither categorical nor nullable
                    unread.append("%s:unknown_layout" % col)
                    continue
                arr = np.asarray(vals)
                lens.append(int(arr.size))
                if col == key:
                    n_index = int(arr.size)
                if arr.dtype.kind not in "OSU":    # numeric: cannot carry a symbol
                    continue
                hits[col] = {norm(x) for x in arr} & universe
            # the UNION, not the best column: measured, 7 Slide-seq whole-transcriptome sections
            # hold 26 (section, gene) presences in `gene` that `feature_name` does not hold, and a
            # best-column-only read calls those 26 genes off-panel, i.e. absent.
            genes = set().union(*hits.values()) if hits else set()
            src, best = None, set()
            for col in ordered:                    # strict >, and the index is first: ties go to it
                cand = hits.get(col, set())
                if src is None or len(cand) > len(best):
                    src, best = col, cand
            src = "var_names" if src == key else src
            # WHAT 04_measure.py CAN POSITION, which is not what this union finds. Its resolver is
            # `score.to_symbols`: one column only -- var_names when the index already clears 50
            # universe hits, else the FIRST column of score.SYMBOL_COLS that beats it. Measured
            # against this union: 137 (section, gene) presences over 19 sections are on panel here
            # and unpositionable there -- 88 of them ONE Xenium section whose symbols live in
            # `HGNC` (absent from score.SYMBOL_COLS), where to_symbols positions ZERO and 04 emits
            # `no_onpanel_pairs` for the whole section while this row claims 88 genes, which
            # 05_catalogue.py then reads as "on panel, never above the 40-cell floor"; the other
            # 49 are 1-4 genes each on 18 CELLxGENE Slide-seq sections.
            # The column CHOICE is reproduced on distinct-symbol counts where to_symbols counts
            # var ROWS, so a duplicated symbol could in principle tip the comparison: it picks the
            # same column as to_symbols on 1,534 of 1,534 sections, re-measured against an
            # independent simulation of score.py's own rule.
            n_idx = len(hits.get(key, ()))
            tcol = key if n_idx >= 50 else next(
                (c for c in SCORE_SYMBOL_COLS if len(hits.get(c, ())) > n_idx), key)
            # the index length, taken from the values read above: a nullable-string index is a
            # GROUP, so `var[key].shape` is wrong. Fall back to the longest column read, so an
            # unreadable index cannot make a populated var look empty.
            n_var = n_index or (max(lens) if lens else 0)
        extra = sorted(genes - best)
        # three facts, never one number: a panel that carries NO universe gene (a true zero; 0 of
        # the 1,534 today, so the assert in main() treats it as a broken join), a var we could not
        # read at all (unknown), and a thin but real panel -- the two 27-feature figshare antibody
        # deposits resolve 1 universe gene each, four 541-gene Xenium panels resolve 14 and a
        # 70-gene CosMx panel resolves 10, which is why a >=50-gene floor cannot be the filter:
        # 70 of the 1,376 targeted sections sit below it.
        status = ("empty_var" if n_var == 0 else "no_universe_gene" if not genes else
                  "thin_lt5_universe_genes" if len(genes) < 5 else "ok")
        return {"path": path, "gene_src": src, "panel_status": status,
                "n_universe_genes": len(genes), "n_genes_src_col": len(best),
                "tosym_col": "var_names" if tcol == key else tcol,
                "n_genes_tosym": len(hits.get(tcol, ())),
                "n_genes_union_only": len(extra), "genes_union_only": "|".join(extra),
                # EVERY string column read, zeros included: the whole-transcriptome assert
                # below exists to diagnose a broken join, and in exactly that case every count is
                # 0, so an `if g` filter prints an EMPTY table in the one situation it is for
                # (reproduced: the assert's own negative test printed `gene_src_cols` blank)
                "gene_src_cols": ";".join("%s:%d" % (c, len(g)) for c, g in hits.items()),
                "var_cols_unread": ";".join(unread),
                "n_var": n_var, "genes": "|".join(sorted(genes)), "err": ""}
    except Exception as exc:                        # noqa: BLE001
        # NaN, never 0 and never -1: a section whose var could not be read has an UNKNOWN panel,
        # and a -1 sentinel lands in the median of n_universe_genes while a 0 reads downstream as
        # "this panel carries none of the universe", which is the absence the house rule forbids.
        return {"path": path, "gene_src": "ERROR", "panel_status": "unreadable",
                "n_universe_genes": np.nan, "n_genes_src_col": np.nan,
                "tosym_col": "ERROR", "n_genes_tosym": np.nan,
                "n_genes_union_only": np.nan, "genes_union_only": "",
                "gene_src_cols": "", "var_cols_unread": "",
                "n_var": np.nan, "genes": "", "err": str(exc)[:120]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="scan at most N sections, two per (technology, panel_class, "
                         "gene_id_style) group so every var dialect is exercised; writes "
                         "panel_limit<N>.parquet and leaves panel.parquet alone")
    args = ap.parse_args()
    out_path = OUT / (("panel_limit%d.parquet" % args.limit) if args.limit else "panel.parquet")
    # the diagnostic CSVs below carry the same suffix: a 20-section smoke test must not leave a
    # file named like the corpus-wide one, which is then read as a corpus-wide count
    sfx = ("_limit%d" % args.limit) if args.limit else ""

    sec = pd.read_csv(OUT / "sections.csv", low_memory=False)
    uni_csv = ROOT / "lr_atlas/pair_universe.csv"
    uni = pd.read_csv(uni_csv)
    genes = set(uni.gene_a.map(norm)) | set(uni.gene_b.map(norm))
    # Stamped on every row, because this step MUST be rerun after pair_universe.csv is repaired:
    # the 23 hyphen-split tokens are why HLA-E, MT-RNR2 and ERVH48-1 appear in 0 of the 1,534 rows
    # of the panel.parquet written at 15:35 -- they were never queried, not absent. Re-measured
    # against the repaired universe (v2.1-hyphen-repair, 1,371 tokens) they are on panel in 377,
    # 155 and 108 sections. Nothing is cached between runs, and the stamp is what lets 04/05 tell
    # a panel.parquet built on the old universe from one built on the repaired one.
    stamp = "%s|rows=%d|genes=%d|mtime=%s" % (
        # every distinct version, not `.iloc[0]`: a half-applied repair leaves two versions in
        # one file and the first row's value hides the half that was not repaired
        "+".join(sorted(uni.universe_version.dropna().unique()))
        if "universe_version" in uni.columns else "unversioned",
        len(uni), len(genes),
        datetime.fromtimestamp(uni_csv.stat().st_mtime).isoformat(timespec="seconds"))
    print("pair universe: %d pairs, %d distinct genes [%s]" % (len(uni), len(genes), stamp))

    if args.limit:
        g = sec.groupby(["technology", "panel_class", "gene_id_style"], dropna=False, sort=True)
        sec = pd.concat([d.head(2) for _, d in g]).head(args.limit)
        print("--limit %d: %d sections over %d (technology, panel_class, gene_id_style) groups; "
              "writing %s, panel.parquet untouched" % (args.limit, len(sec), g.ngroups,
                                                       out_path.name))

    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(scan, p, genes) for p in sec.path]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 300 == 0:
                print("  scanned %d/%d" % (i, len(futs)), flush=True)
    pan = pd.DataFrame(rows)
    pan["universe_stamp"] = stamp
    print("errors: %d" % (pan.gene_src == "ERROR").sum())
    print("resolver column used:", pan.gene_src.value_counts().to_dict())
    print("panel_status:", pan.panel_status.value_counts().to_dict())
    if pan.var_cols_unread.ne("").any():
        print("var columns that could not be read (section count by column:reason):",
              pd.Series([c for s in pan.var_cols_unread if s for c in s.split(";")]
                        ).value_counts().to_dict())

    # A section whose var could not be read is a THIRD state, not a panel without the gene: left in
    # place it contributes no on-panel pair and every one of its pairs reads as "measured and
    # absent" downstream. 0 of 1,534 unreadable when this was measured, so this stops the run
    # rather than silently shrinking the denominator.
    dead = pan[pan.panel_status == "unreadable"]
    if len(dead):
        dead.to_csv(OUT / ("panel_unreadable%s.csv" % sfx), index=False)
        raise AssertionError(
            "%d sections could not be read; wrote %s. Resolve or drop them from sections.csv "
            "with a drop_reason -- they must not reach 04_measure.py as empty panels:\n%s"
            % (len(dead), OUT / ("panel_unreadable%s.csv" % sfx),
               dead[["path", "err"]].to_string()))

    # The union over every string column, not the single best one: 7 Slide-seq whole-transcriptome
    # sections carry 26 (section, gene) presences in `gene` that `feature_name` does not hold
    # (max 4 per section), and a best-column-only read calls those 26 off-panel.
    uo = pan[pan.n_genes_union_only > 0]
    print("\nunion over all var string columns beats the best single column on %d sections "
          "(+%d gene presences, max +%d on one section)"
          % (len(uo), int(pan.n_genes_union_only.sum()), int(pan.n_genes_union_only.max())))
    if len(uo):
        # 04_measure.py re-resolves positions with score.to_symbols, which takes ONE column, so
        # these genes are on panel here and invisible there: they must be read as
        # on-panel-but-not-measured, never as absent, until that resolver takes the union too.
        print("    union-only genes 04_measure.py's single-column resolver cannot position:")
        print(uo[["path", "gene_src", "n_genes_union_only", "genes_union_only"]].to_string())

    # THE RESOLVER GAP. This file's union is wider than 04_measure.py's `score.to_symbols`,
    # which takes ONE column out of score.SYMBOL_COLS (no HGNC, no `gene`, no `name`). A gene on
    # panel here that 04 cannot position is a THIRD state -- not measured there -- and 05 would
    # read it as "on panel, never above the 40-cell floor", i.e. as an absence. Measured on this
    # corpus: 137 (section, gene) presences over 19 sections, 88 of them ONE Xenium section that
    # 04 positions NOTHING on -- and that section is invisible in the union report above, because
    # `HGNC` is this file's best column there, so union-minus-best is 0 while panel-minus-
    # measurable is 88.
    gap = pan[pan.n_genes_tosym < pan.n_universe_genes]
    print("\n04_measure.py's resolver (score.to_symbols over %s)" % ", ".join(SCORE_SYMBOL_COLS))
    print("    column it would pick: %s" % pan.tosym_col.value_counts().to_dict())
    print("    sections where it positions FEWER universe genes than this panel claims: %d "
          "(%d (section, gene) presences it cannot position; they are on-panel-but-not-measured "
          "in 04, never absent)"
          % (len(gap), int((gap.n_universe_genes - gap.n_genes_tosym).sum())))
    blind = pan[(pan.n_genes_tosym == 0) & (pan.n_universe_genes > 0)]
    if len(blind):
        blind.to_csv(OUT / ("panel_resolver_blind%s.csv" % sfx), index=False)
        print("    *** %d sections carry universe genes that score.to_symbols positions NONE of. "
              "04_measure.py will emit `no_onpanel_pairs` for every one of them while this table "
              "claims their genes, so every pair on those panels reads as on-panel-never-measured. "
              "Wrote %s. Fix at the source: add %s to score.SYMBOL_COLS (score.py:131)."
              % (len(blind), OUT / ("panel_resolver_blind%s.csv" % sfx),
                 sorted(set(blind.gene_src) - set(SCORE_SYMBOL_COLS))))
        print(blind[["path", "gene_src", "n_universe_genes", "tosym_col", "gene_src_cols"]]
              .to_string())

    m = pan.merge(sec[["path", "technology", "panel_class", "gene_id_style", "stratum",
                       "n_genes", "n_pairs"]], on="path")
    # THE ASSERT below runs on `m`, so a merge that silently loses or duplicates rows is an assert
    # that covers fewer sections than it claims. 1,534 rows / 1,534 unique paths measured today.
    assert len(m) == len(pan) == len(sec), (
        "the sections.csv merge changed the row count: scanned %d, sections.csv %d, merged %d -- "
        "duplicate or missing `path`, and every count below is drawn on the wrong denominator"
        % (len(pan), len(sec), len(m)))
    # Panel SIZE, not technology, is the axis the row count runs on: Xenium here is 957 sections of
    # <=1,000 genes and 247 of more (116 of them the 5,001-gene Prime panel), and the finding
    # measured ~58 measurable pairs on the small ones against ~4,500 on the 5K ones -- a 78x gap
    # inside one technology, which a per-technology table hides.
    m["panel_size_bin"] = pd.cut(m.n_genes, [0, 100, 500, 1000, 6000, 30000, 10 ** 9],
                                 labels=["<=100", "101-500", "501-1000", "1001-6000",
                                         "6001-30000", ">30000"]).astype(str)
    pan = pan.merge(m[["path", "panel_size_bin"]], on="path")
    print()
    print(m.groupby(["technology", "gene_id_style"]).n_universe_genes.describe(
        percentiles=[0.5])[["count", "min", "50%", "max"]].to_string())
    print()
    print(m.groupby(["stratum", "panel_size_bin"], observed=True).n_universe_genes.describe(
        percentiles=[0.5])[["count", "min", "50%", "max"]].to_string())

    zero = m[m.n_universe_genes == 0]
    print("\nsections resolving ZERO universe genes: %d" % len(zero))
    if len(zero):
        print(zero[["technology", "panel_class", "gene_src", "gene_src_cols",
                    "n_genes", "n_var"]].to_string())
    thin = m[(m.n_universe_genes > 0) & (m.n_universe_genes < 5)]
    print("sections resolving <5 (tiny panels, kept): %d" % len(thin))
    print(thin[["technology", "panel_class", "gene_id_style", "gene_src",
                "n_genes", "n_universe_genes"]].to_string())

    # THE ASSERT. This one caught all four var traps in the sister pipeline, where chasing column
    # names one at a time failed three times before it. A whole-transcriptome section whose var is
    # NON-EMPTY and which matches ZERO of the universe tokens is a resolver bug, not a thin panel:
    # measured, the worst real whole-transcriptome section still finds 677 of the 1,371 repaired
    # universe tokens and the median finds 1,110. A var_names-only join gives ZERO hits on exactly
    # 142 sections -- 141 Slide-seq beads of 157 in the stratum, plus 1 Xenium -- and prints
    # medians of 0 while exiting 0.
    bug = m[(m.panel_class == "whole_transcriptome") & (m.n_var > 0)
            & (m.n_universe_genes == 0)]
    assert len(bug) == 0, (
        "%d whole-transcriptome sections with a non-empty var matched ZERO universe genes. The "
        "gene-symbol join is broken, not the panel -- check var layout (nullable/categorical "
        "group), the symbol column and the genome prefix:\n%s"
        % (len(bug), bug[["path", "gene_src", "gene_src_cols", "n_var", "var_cols_unread"]]
           .to_string()))
    # and a whole-transcriptome section under 5 is the same defect one step quieter
    bad = m[(m.panel_class == "whole_transcriptome") & (m.n_universe_genes < 5)]
    assert len(bad) == 0, "whole-transcriptome sections with no symbol mapping:\n%s" % bad

    # PLAN CHECK 7, the other half: `assert (panel.n_universe_genes == 0).sum() == 0`. The
    # whole-transcriptome assert above guards 158 of the 1,534 sections; the other 1,376 are
    # targeted and a resolver regression confined to them -- one renamed column, the suffix rule,
    # the prefix rule -- would only PRINT the table above and exit 0. Measured today: 0 of 1,534
    # resolve zero, and the thinnest real panel in the corpus still resolves 1 (the two 27-feature
    # figshare antibody panels), so this cannot fire on a thin panel, only on a join that stopped
    # working or on a deposit that is not a gene panel at all -- and that one must be dropped in
    # 01_sections.py with a drop_reason, never carried here as an empty panel.
    assert len(zero) == 0, (
        "%d sections resolved ZERO of the %d universe genes. Either the symbol join broke (check "
        "var layout, the symbol column, the genome prefix) or these deposits are not gene panels "
        "and belong in sections_dropped.csv with a drop_reason:\n%s"
        % (len(zero), len(genes), zero[["path", "panel_class", "gene_src", "gene_src_cols",
                                        "n_genes", "n_var"]].to_string()))

    ens = m[m.gene_id_style == "ensembl"]
    print("\nEnsembl-indexed sections: %d, median universe genes recovered %.0f of %d"
          % (len(ens), ens.n_universe_genes.median(), len(genes)))

    # the ledger and the measurement must agree on how many pairs a section carries
    ann = uni[uni.directionality.ne("decoy")]
    dec = uni[uni.directionality.eq("decoy")]
    gs = {r.path: set(r.genes.split("|")) if r.genes else set() for r in pan.itertuples()}
    ann_pairs = list(zip(ann.gene_a.map(norm), ann.gene_b.map(norm)))
    ann_cls = list(zip(ann.gene_a.map(norm), ann.gene_b.map(norm), ann.classification))
    dec_pairs = list(zip(dec.gene_a.map(norm), dec.gene_b.map(norm)))
    counts = []
    for p, g in gs.items():
        na = sum(1 for a, b in ann_pairs if a in g and b in g)
        nac = sum(1 for a, b, c in ann_cls if a in g and b in g and isinstance(c, str))
        nd = sum(1 for a, b in dec_pairs if a in g and b in g)
        counts.append({"path": p, "ann_onpanel": na, "ann_classified_onpanel": nac,
                       "dec_onpanel": nd})
    pan = pan.merge(pd.DataFrame(counts), on="path")
    m = m.merge(pd.DataFrame(counts), on="path")
    agg = dict(n=("path", "size"), ann_med=("ann_onpanel", "median"),
               ann_max=("ann_onpanel", "max"), dec_med=("dec_onpanel", "median"),
               ann_zero=("ann_onpanel", lambda x: int((x == 0).sum())),
               dec_lt20=("dec_onpanel", lambda x: int((x < 20).sum())))
    print("\nON-PANEL pairs per section (annotated / classified / decoy), by technology.")
    # On panel is an upper bound on measurable, never a measurable count: a measured 50.2% of
    # on-panel pairs fall below MIN_CELLS=40 on one side or both, and the loss runs 0.809 on
    # Slide-seq beads against 0.060 on CosMx. 04_measure.py decides measurability.
    print("    (upper bound: a measured 50.2% of these fall below MIN_CELLS=40 -- median loss "
          "0.809 on Slide-seq beads, 0.289 on Xenium, 0.060 on CosMx)")
    print(m.groupby("technology").agg(**agg).to_string())
    print("\nsame, by stratum x panel size -- the axis the row count actually runs on:")
    print(m.groupby(["stratum", "panel_size_bin"], observed=True).agg(**agg).to_string())
    print("\nsections with 0 annotated pairs on panel: %d (a row is still emitted for them)"
          % (pan.ann_onpanel == 0).sum())
    print("sections with <20 decoys on panel: %d (vs_decoy = NA, reason recorded)"
          % (pan.dec_onpanel < 20).sum())
    print("sections with >=1 annotated and >=20 decoy pairs ON PANEL: %d (an upper bound on the "
          "sections usable for ratio and vs_decoy; 04_measure.py decides)"
          % ((pan.ann_onpanel >= 1) & (pan.dec_onpanel >= 20)).sum())

    pan.to_parquet(out_path, index=False)
    print("\nwrote %s (%d sections)" % (out_path, len(pan)))


if __name__ == "__main__":
    sys.exit(main())
