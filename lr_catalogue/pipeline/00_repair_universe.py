"""Repair lr_atlas/pair_universe.csv in place: hyphen-split gene symbols, and the 158
annotated pairs whose classification is blank upstream.

Why this script exists (findings #7, #20, #11; build plan 1.3)
-------------------------------------------------------------
score.py:92 `_universe_cpdb_full` does `left, right = s_.split("-", 1)` on the CellPhoneDB
`interactors` string, which destroys every gene symbol that contains a hyphen:

    HLA-A-KIR3DL1   -> gene_a="HLA"    gene_b="A-KIR3DL1"
    HLA-E-KLRC1+KLRD1 -> ("HLA","E-KLRC1") and ("HLA","KLRD1")
    MT-RNR2-FPR2    -> gene_a="MT"     gene_b="RNR2-FPR2"
    ERVH48-1-SLC1A5 -> gene_a="ERVH48" gene_b="1-SLC1A5"

26 of the 1,352 universe tokens are not in hsa/runs/gene_vocabulary.json and 23 of those
appear on NO panel in the 1,534 sections, while every valid token is on at least one panel.
448 rows carry one (26 annotated, 422 decoys). Consequence measured: "Signaling by HLA"
(16/16 pairs) and "Signaling by Humanin" (2/2) are measurable in 0 of 1,534 sections BY
CONSTRUCTION, and they do not print as zero - they never reach the groupby at all
(06_class_effects.py:69 drops them, pair_sample_long_v2.parquet holds 161 classifications,
not 162). A reader sees MHC signalling missing from a human atlas.

The repair rule is the one measured in plan 1.3, not an invention: for each hyphen index in
`interactors`, split there, expand "+" on both sides, and accept the split only if EVERY
token on both sides is in gene_vocabulary.json union the alias whitelist in
cpdb/gene_alias_whitelist.csv. Measured over the 2,909 unique interactors strings:

    vocabulary only, case-sensitive   2,901 resolved / 0 ambiguous / 8 unresolved
    vocabulary only, case-folded      2,903 / 0 / 6
    + 4-token whitelist, case-folded  2,909 / 0 / 0

The brief called for a five-token whitelist (MT-RNR2, KIR3DS1, C10orf99, GNRHR2, KIR2DL5A).
Only four are needed: gene_vocabulary.json holds 0 entries with a lower-case letter and
C10orf99 is the single mixed-case token in all 2,909 interactors strings, so C10orf99 was
"absent" on case alone - C10ORF99 is in the vocabulary and on 63 of the 1,534 panels. It
stays in the whitelist file under kind=case_variant, documented but granted no exception,
because a hand-written exception standing in for a case-folding bug is how the plan came to
record C10orf99 as being on 0 panels.

This script PATCHES; it never calls build_universe(). build_universe redraws all 12,892
decoys from an RNG, which would change the identity of every decoy and silently invalidate
pair_sample_long_v2.parquet (85.1M rows), scores_v2/ and pair_features_v2.parquet, all keyed
on (gene_a, gene_b). So: rewrite the annotated rows whose symbols were split, mark the
artefact decoys with a column instead of deleting them, and assert the decoy key set is
byte-for-byte the same set it was before.

Run:  /data/yzy21/micromamba/envs/hsa/bin/python -I 00_repair_universe.py [--dry-run]
Rerun order afterwards: 03_panel.py -> 04_measure.py -> 05..08. The repaired symbols are not
in panel.parquet today, so HLA-A / HLA-E / MT-RNR2 / KIR3DL1 / VSIR / SLC1A5 read 0 there
purely because they were never queried.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # /data/yzy21/yy/space_agent
UNIVERSE = ROOT / "lr_atlas" / "pair_universe.csv"
BACKUP = ROOT / "lr_atlas" / "pair_universe_v2.0_prerepair.csv"
REF = ROOT / "lr_atlas" / "ref" / "cpdb_interaction_input.csv"
VOCAB = ROOT / "hsa" / "runs" / "gene_vocabulary.json"
WHITELIST = HERE / "gene_alias_whitelist.csv"
REPAIR_MAP = HERE / "universe_repair_map.csv"

# bump when the universe content changes; the decoy draw itself is still the v2 draw, so
# anything keyed on (gene_a, gene_b) from v2 still joins
UNIVERSE_VERSION = "v2.1-hyphen-repair"
# the label the 158 annotated pairs with no upstream classification get, so that
# .dropna(subset=["classification"]) / .classification.notna() stop deleting them without a
# log line. Deliberately not a CellPhoneDB class name - a reader must not be able to mistake
# it for curation, and classification_missing_upstream recovers the 2,541-of-2,699 denominator.
UNCLASSIFIED = "Unclassified (no CellPhoneDB class)"


def die(msg: str) -> None:
    sys.exit("FATAL: " + msg)


def load_ok_tokens() -> tuple[set, set]:
    vocab = set(json.load(open(VOCAB)))
    if len(vocab) < 30000:
        die("gene_vocabulary.json has %d tokens, expected ~36,601" % len(vocab))
    w = pd.read_csv(WHITELIST)
    if not {"token", "kind", "reason"} <= set(w.columns):
        die("%s is missing a column; every whitelisted token needs a kind and a reason"
            % WHITELIST)
    vocab_up = {t.upper() for t in vocab}
    wl = set(w.token[w.kind == "absent_from_vocabulary"])
    # a hand-written exception must never stand in for a case-folding bug: every token
    # claimed absent has to be absent at ANY case, or it belongs under kind=case_variant
    bogus = sorted(t for t in wl if t.upper() in vocab_up)
    if bogus:
        die("%s lists %s as absent_from_vocabulary, but the vocabulary holds them "
            "upper-cased; mark them kind=case_variant instead" % (WHITELIST.name, bogus))
    doc = sorted(set(w.token) - wl)
    if doc:
        print("whitelist: %d tokens absent from the vocabulary, %d documented case variants "
              "that need no exception (%s)" % (len(wl), len(doc), ", ".join(doc)))
    return vocab, wl


def resolve(s: str, ok_up: set) -> list:
    """Every hyphen index at which both sides expand to known tokens. Len 1 = resolved.

    Compared on UPPER CASE, because gene_vocabulary.json holds 0 entries with a lower-case
    letter while CellPhoneDB writes exactly one mixed-case token in its 2,909 interactors
    strings: C10orf99. Case-sensitively, C10orf99-GPR15 and C10orf99-SUSD2 are "unresolved"
    and C10orf99 looks like a non-HGNC alias on no panel - but C10ORF99 is in the vocabulary
    and on 63 of the 1,534 panels (panel.parquet, which stores score._norm'd symbols;
    C10orf99 x GPR15 is co-present on 50 sections / 50 accessions / 8 tissues, x SUSD2 on
    63 / 61 / 9). Folding case takes the rule from 2,901 to 2,903 resolutions, still 0
    ambiguous, and costs the whitelist one of its five entries.
    """
    hits = []
    for i, ch in enumerate(s):
        if ch != "-":
            continue
        lt = [t.strip() for t in s[:i].split("+")]
        rt = [t.strip() for t in s[i + 1:].split("+")]
        if all(t.upper() in ok_up for t in lt) and all(t.upper() in ok_up for t in rt):
            hits.append((tuple(lt), tuple(rt)))
    return hits


def buggy_sides(s: str) -> tuple:
    """score.py:92 verbatim, so the rewrite maps old key -> new key with no guessing."""
    left, right = s.split("-", 1)
    return (tuple(t.strip() for t in left.split("+")),
            tuple(t.strip() for t in right.split("+")))


def build_map(ok_up: set) -> tuple[dict, dict, dict]:
    """(old_a, old_b) -> (new_a, new_b), plus the source string and the complex flag."""
    d = pd.read_csv(REF, low_memory=False)
    strings = [s for s in d.interactors.astype(str).unique() if "-" in s]
    res = {s: resolve(s, ok_up) for s in strings}
    uniq = [s for s in strings if len(res[s]) == 1]
    ambig = [s for s in strings if len(res[s]) > 1]
    unres = [s for s in strings if not res[s]]
    print("interactors strings: %d unique | resolved %d | ambiguous %d | unresolved %d"
          % (len(strings), len(uniq), len(ambig), len(unres)))
    if ambig:
        die("%d interactors strings split at more than one position: %s"
            % (len(ambig), ambig[:10]))
    if unres:
        # loud by design: an unresolved string means a token this repo has never seen, and
        # guessing a split is how the 23 artefacts got in. Add it to the whitelist WITH a
        # reason, or fix the vocabulary.
        die("%d interactors strings resolve at no hyphen: %s" % (len(unres), unres))

    pmap, src, from_cx = {}, {}, {}
    for s in strings:
        lt, rt = res[s][0]
        bl, br = buggy_sides(s)
        good = [(a, b) for a in lt for b in rt]
        bad = [(a, b) for a in bl for b in br]
        if len(good) != len(bad):
            die("cannot align the repaired parse with score.py's parse for %r "
                "(%d vs %d subunit pairs)" % (s, len(good), len(bad)))
        is_cx = len(lt) > 1 or len(rt) > 1
        for (ga, gb), (ba, bb) in zip(good, bad):
            if not (ga and gb and ga != gb):
                continue
            from_cx[(ga, gb)] = from_cx.get((ga, gb), True) and is_cx
            if not (ba and bb and ba != bb):
                continue
            if pmap.get((ba, bb), (ga, gb)) != (ga, gb):
                die("key (%s,%s) repairs to two different pairs: %s and %s"
                    % (ba, bb, pmap[(ba, bb)], (ga, gb)))
            pmap[(ba, bb)] = (ga, gb)
            src[(ba, bb)] = s
    return pmap, src, from_cx


def report_stale_shards() -> None:
    """Count the measurement shards that were written against the PRE-repair universe.

    Loud because repairing the universe does nothing for a section whose shard already
    exists: 04_measure.py builds `todo = sec[[not shard_path(p, args.tag).exists() ...]]`,
    so a rerun on the same --tag skips every shard on disk and the repaired symbols never
    get measured there. Measured 2026-12-07 16:48 while verifying this patch: a
    `04_measure.py --tag full` run was already in flight, started 15:46 and so holding the
    pre-repair pair list (measure_full.log line 1 `1534 sections x 15591 pairs`, line 2
    `0 shards already present, 1534 to compute`). Of its first 708 shards, 628 carry a NULL
    `classification` -- which only the pre-repair universe can produce, since every
    annotated row now carries a string -- and 0 carry gene_a 'HLA-E' or 'MT-RNR2'.

    Three different facts, never one number: a NULL classification PROVES the shard predates
    the repair; a shard with no `classification` column at all is an empty
    `no_onpanel_pairs` shard and carries no evidence either way; and a shard with no NULLs is
    only CONSISTENT with the repair, because a section where none of the 158 unclassified
    pairs was measurable produces no NULL on either universe. The blocking number is the
    total: any shard under a tag blocks that tag's rerun whatever its content.
    """
    import pyarrow.parquet as pq

    for d in sorted(p for p in HERE.glob("rows_*") if p.is_dir()):
        fs = sorted(d.glob("*.parquet"))
        if not fs:
            continue
        proven, empty = 0, 0
        for f in fs:
            if "classification" not in pq.read_schema(f).names:
                empty += 1                      # an empty shard: no evidence either way
            elif pq.read_table(f, columns=["classification"]).column(0).null_count:
                proven += 1                     # NULL classification = pre-repair universe
        print("\nBLOCKER: %s holds %d shards (%d PROVEN pre-repair by a NULL classification, "
              "%d empty/no evidence, %d consistent with the repair but unproven). "
              "04_measure.py skips a section whose shard exists, so clear this directory, "
              "pass --force, or use a new --tag before the corpus run, or the repair is a "
              "no-op on all %d."
              % (d.name, len(fs), proven, empty, len(fs) - proven - empty, len(fs)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    vocab, wl = load_ok_tokens()
    vocab_up = {t.upper() for t in vocab}
    ok_up = vocab_up | {t.upper() for t in wl}
    print("vocabulary %d symbols (%d with a lower-case letter) + %d whitelisted tokens (%s)"
          % (len(vocab), sum(1 for t in vocab if t != t.upper()), len(wl),
             ", ".join(sorted(wl))))

    pmap, src, from_cx = build_map(ok_up)

    u = pd.read_csv(UNIVERSE)
    n0 = len(u)
    before_rows = set(zip(u.gene_a, u.gene_b))
    dec_before = set(zip(u.gene_a[u.label == 0], u.gene_b[u.label == 0]))
    ann_before = int((u.label == 1).sum())
    tok_before = set(u.gene_a) | set(u.gene_b)
    print("universe in : %d rows (%d annotated, %d decoy), %d tokens, %d classifications"
          % (n0, ann_before, n0 - ann_before, len(tok_before),
             u.classification[u.label == 1].nunique()))

    # ---- 1. four different reasons a token is not in the vocabulary, not one ---------------
    # Conflating them is how the 50 measurable pairs get thrown away. 26 of the 1,352
    # pre-repair tokens are absent from gene_vocabulary.json, over 448 rows, and they split:
    #   case_variant      1 token  (C10orf99; C10ORF99 IS in the vocabulary, 63 panels)
    #   alias_whitelist   2 tokens (GNRHR2 77 panels, KIR2DL5A 2 panels - real, measurable)
    #   artefact         23 tokens (half-symbols, 0 panels, 398 rows) -> repair or mark
    # plus the 2 whitelisted tokens the repair ADDS (MT-RNR2, KIR3DS1).
    def tstat(t: str) -> str:
        if t in vocab:
            return "ok"
        if t.upper() in vocab_up:
            return "case_variant"
        if t in wl:
            return "alias_whitelist"
        return "artefact"

    rank = {"ok": 0, "case_variant": 1, "alias_whitelist": 2, "artefact": 3}
    stat = {t: tstat(t) for t in tok_before}
    row_stat = pd.Series(
        [max(stat[a], stat[b], key=rank.__getitem__) for a, b in zip(u.gene_a, u.gene_b)],
        index=u.index)
    not_hgnc = row_stat != "ok"
    unnameable = row_stat == "artefact"
    for s in ("case_variant", "alias_whitelist", "artefact"):
        toks = sorted(t for t, v in stat.items() if v == s)
        m = row_stat == s
        print("\n%-16s %2d tokens over %3d rows (%d annotated, %d decoy): %s"
              % (s, len(toks), m.sum(), (m & (u.label == 1)).sum(),
                 (m & (u.label == 0)).sum(), toks))

    # ---- 2. rewrite the annotated rows ---------------------------------------------------
    # A status, not a drop: "the vocabulary spells it in upper case" (case_variant), "not in
    # the vocabulary at any case but a real measurable gene" (alias_whitelist), "symbol was
    # cut in half" (repaired) and "an RNG drew a half-symbol" (unparsed_artefact) are four
    # different facts. Marking all 448 rows the same way would discard the 50 measurable
    # pairs built on C10orf99 (63 panels) / GNRHR2 (77) / KIR2DL5A (2).
    #
    # A rerun must not wipe the audit trail of the first one: prerepair_pair is the only
    # surviving record of the pre-repair join key, so carry it over and keep those rows
    # flagged "repaired" instead of silently demoting them to their token status.
    prior = ({i: s for i, s in u.prerepair_pair.items() if isinstance(s, str) and s}
             if "prerepair_pair" in u.columns else {})
    u["token_status"] = row_stat.where(row_stat != "artefact", "unparsed_artefact")
    u["prerepair_pair"] = ""
    for i, s in prior.items():
        u.at[i, "prerepair_pair"] = s
        u.at[i, "token_status"] = "repaired"
    if prior:
        print("\ncarried over %d rows repaired by an earlier run of this script" % len(prior))
    rewritten, missing = [], []
    for i in u.index[unnameable & (u.label == 1)]:
        if i in prior:
            continue
        key = (u.at[i, "gene_a"], u.at[i, "gene_b"])
        if key not in pmap:
            missing.append(key)
            continue
        new = pmap[key]
        if new == key:
            missing.append(key)             # an artefact token that repairs to itself
            continue
        u.at[i, "prerepair_pair"] = "%s|%s" % key
        u.at[i, "gene_a"], u.at[i, "gene_b"] = new
        u.at[i, "token_status"] = "repaired"
        rewritten.append({"old_a": key[0], "old_b": key[1], "new_a": new[0], "new_b": new[1],
                          "interactors": src[key], "classification": u.at[i, "classification"]})
    if missing:
        die("%d annotated rows have no repair in the interactors table: %s"
            % (len(missing), missing[:10]))
    # the map is rebuilt from every row that carries a repaired symbol, not just the ones
    # this run touched, so a second run cannot blank the audit file
    rw = pd.DataFrame([
        {"old_a": u.at[i, "prerepair_pair"].split("|")[0],
         "old_b": u.at[i, "prerepair_pair"].split("|")[1],
         "new_a": u.at[i, "gene_a"], "new_b": u.at[i, "gene_b"],
         "interactors": src.get(tuple(u.at[i, "prerepair_pair"].split("|")), ""),
         "classification": u.at[i, "classification"]}
        for i in u.index[u.token_status == "repaired"]])
    print("\nannotated rows rewritten this run: %d; carrying a repaired symbol in all: %d; "
          "annotated rows left on a whitelisted token: %d; on a case variant: %d"
          % (len(rewritten), len(rw),
             int(((u.token_status == "alias_whitelist") & (u.label == 1)).sum()),
             int(((u.token_status == "case_variant") & (u.label == 1)).sum())))
    if len(rw):
        print(rw.to_string())

    # the brief asserts no repaired pair collides with an existing row in either
    # orientation; checked here rather than taken on trust, because a collision would make
    # two universe rows share a key and double-count the pair in every groupby
    coll = [r for r in rewritten
            if (r["new_a"], r["new_b"]) in before_rows or (r["new_b"], r["new_a"]) in before_rows]
    print("repaired pairs colliding with a pre-repair row (either orientation): %d" % len(coll))
    if coll:
        die("collision: %s" % coll)
    dup = u[u.duplicated(["gene_a", "gene_b"], keep=False)]
    if len(dup):
        die("%d duplicate (gene_a,gene_b) rows after the repair:\n%s" % (len(dup), dup))

    # ---- 3. mark, never delete, the decoys built on the 23 artefact tokens ---------------
    # 377 decoys are RNG draws from pools that contained half-symbols ("HLA", "E-KLRC1"), so
    # they are unmeasurable by construction and cannot be repaired - which half of HLA an
    # RNG meant is not recoverable. Keep the rows so scores_v2/ and
    # pair_sample_long_v2.parquet stay joinable; exclude them downstream by
    # unparsed_token, by name. Cost: 377 of 12,892 = 2.9% of decoy power, no bias
    # (an unmeasurable decoy produces no section rows, so it never entered a decoy median).
    u["unparsed_token"] = u.token_status == "unparsed_artefact"
    if int((u.unparsed_token & (u.label == 1)).sum()):
        die("%d ANNOTATED rows are still unparsed; every one of them must repair"
            % int((u.unparsed_token & (u.label == 1)).sum()))
    print("\ndecoys marked unparsed_artefact: %d of %d (excluded by name, rows kept)"
          % (int(u.unparsed_token.sum()), int((u.label == 0).sum())))
    print("decoys kept on a real but non-vocabulary token (measurable, stay in the "
          "baseline): %d"
          % int((u.token_status.isin(["alias_whitelist", "case_variant"])
                 & (u.label == 0)).sum()))
    print(u.token_status.value_counts().to_string())

    # ---- 4. the 158 annotated pairs with no upstream classification ----------------------
    # They carry a valid iclass but classification is blank in CellPhoneDB itself (136 of
    # 2,911 interactions), so there is nothing to backfill. Left as NaN they are deleted
    # without a log line by 06_class_effects.py:69 (.classification.notna()) and
    # bench/cell_distance_all.py:120 (.dropna(subset=["classification"])), which then PRINTS
    # the post-drop 2,541 under the words "annotated pairs". An explicit bucket keeps them in
    # the groupby; classification_missing_upstream keeps the 2,541-of-2,699 denominator exact
    # so the bucket can be excluded from class-level tests by name.
    refc = pd.read_csv(REF, low_memory=False)
    n_blank_up = int(refc.classification.isna().sum())
    # the already-labelled rows count as missing too, or a second run of this script would
    # silently reset classification_missing_upstream to all-False and lose the 2,541-of-2,699
    # denominator
    miss = (u.classification.isna() | (u.classification == UNCLASSIFIED)) & (u.label == 1)
    u["classification_missing_upstream"] = miss
    u.loc[miss, "classification"] = UNCLASSIFIED
    print("\nannotated pairs with no upstream classification: %d (from %d blank-classification "
          "interactions in %s) -> %r" % (int(miss.sum()), n_blank_up, REF.name, UNCLASSIFIED))
    if int(miss.sum()) != 158:
        print("WARNING: expected 158, measured %d" % int(miss.sum()))
    print("classification levels: %d annotated (%d curated + the unclassified bucket)"
          % (u.classification[u.label == 1].nunique(),
             u.classification[(u.label == 1) & ~miss].nunique()))

    # ---- 5. provenance columns -----------------------------------------------------------
    # from_complex: the pair is a subunit cross-product of an expanded CellPhoneDB complex
    # (ALB-B2M and B2M-IL6ST come from ALB-B2M+FCGRT and B2M+CD1B-IL6ST), not a curated 1:1
    # interaction. Without the flag a reader comparing per-pair distances cannot tell one
    # from the other. Decoys are RNG draws and are False by definition.
    u["from_complex"] = [bool(from_cx.get((a, b), False)) and lab == 1
                         for a, b, lab in zip(u.gene_a, u.gene_b, u.label)]
    u["universe_version"] = UNIVERSE_VERSION
    print("\nfrom_complex: %d of %d annotated pairs are pure complex cross-products"
          % (int((u.from_complex & (u.label == 1)).sum()), int((u.label == 1).sum())))
    # the .get default above is False, so an annotated key the interactors table cannot
    # produce would read "curated 1:1" when the truth is "provenance unknown". Measured
    # 2026-12-07: 0 of 2,699 annotated keys are absent from the map, so the default never
    # fires today -- but it must be counted, not assumed, or the flag silently acquires a
    # third meaning the moment the universe or the CellPhoneDB reference changes.
    orphan = [(a, b) for a, b, lab in zip(u.gene_a, u.gene_b, u.label)
              if lab == 1 and (a, b) not in from_cx]
    print("annotated keys not derivable from %s (from_complex would default to False): %d%s"
          % (REF.name, len(orphan), (" -> %s" % orphan[:10]) if orphan else ""))

    # ---- 6. hard gates -------------------------------------------------------------------
    keep = u[~u.unparsed_token]
    left_bad = sorted(t for t in set(keep.gene_a) | set(keep.gene_b) if t.upper() not in ok_up)
    if left_bad:
        die("%d tokens outside vocabulary+whitelist survive on rows that are NOT marked "
            "unparsed: %s" % (len(left_bad), left_bad))
    print("\nGATE ok: 0 tokens outside vocabulary+whitelist (case-folded) on the %d rows "
          "that are not marked unparsed" % len(keep))
    if len(u) != n0:
        die("row count changed %d -> %d" % (n0, len(u)))
    if int((u.label == 1).sum()) != ann_before:
        die("annotated count changed")
    dec_after = set(zip(u.gene_a[u.label == 0], u.gene_b[u.label == 0]))
    if dec_after != dec_before:
        die("the decoy key set changed - scores_v2/ and pair_sample_long_v2.parquet would "
            "no longer join (%d added, %d lost)"
            % (len(dec_after - dec_before), len(dec_before - dec_after)))
    if int(u.classification.isna().sum()):
        die("%d rows still have a NaN classification" % int(u.classification.isna().sum()))
    print("GATE ok: %d rows, %d annotated, decoy key set unchanged (%d pairs), "
          "0 NaN classifications" % (len(u), ann_before, len(dec_after)))

    tok_after = set(u.gene_a) | set(u.gene_b)
    added = sorted(tok_after - tok_before)
    print("\ntokens the repair ADDS to the universe (never queried by 03_panel, so they read "
          "0 in panel.parquet today): %d -> %s" % (len(added), added))
    print("universe out: %d rows, %d tokens" % (len(u), len(tok_after)))

    # before the early return, so --dry-run shows the blocker too
    report_stale_shards()

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return
    if not BACKUP.exists():
        shutil.copy2(UNIVERSE, BACKUP)
        print("\npre-repair copy kept at %s" % BACKUP)
    else:
        print("\npre-repair copy already at %s (left as it was)" % BACKUP)
    rw.to_csv(REPAIR_MAP, index=False)
    tmp = UNIVERSE.with_suffix(".csv.tmp")
    u.to_csv(tmp, index=False)
    tmp.replace(UNIVERSE)
    print("wrote %s (%d rows, %d cols) and %s" % (UNIVERSE, len(u), u.shape[1], REPAIR_MAP))


if __name__ == "__main__":
    main()
