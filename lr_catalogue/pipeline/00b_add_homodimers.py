"""Add CellPhoneDB's homodimer interactions to the pair universe.

18 CellPhoneDB interactions put the SAME gene on both sides -- CDH2-CDH2, GJA1-GJA1,
L1CAM-L1CAM, the gap junctions, CADM1, CEACAM6, JAM3, CHL1, ESAM, MPZL1 -- and the universe
held none of them, because for a self-pair the default statistic is degenerate: every
A-positive cell IS its own nearest B-positive cell, so obs_um is 0 by construction and
frac_same_cell is 1.0.

They are measurable, just by the other column 04_measure.py already computes. `obs_um_noself`
takes the nearest OTHER positive cell, so for a homodimer it is the nearest-neighbour spacing
WITHIN the positive set -- how clustered the cells expressing that gene are -- against the
same depth-matched null. 05_catalogue.py carries that variant through, and 09_annotation.py
labels which variant each row used, so a 0 can never be read as "they touch".

ADDITIVE ONLY. The decoy rows are untouched, key for key, so every artefact keyed on
(gene_a, gene_b) from v2 still joins; the 18 new rows carry label=1 and no decoy of their own,
which is intended -- a self-pair has no prevalence-matched partner to draw.

Run:  /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/00b_add_homodimers.py [--dry-run]
Then: 03_panel.py -> 04_measure.py --force -> 05..09
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
UNIVERSE = ROOT / "lr_atlas" / "pair_universe.csv"
BACKUP = ROOT / "lr_atlas" / "pair_universe_v2.1_prehomodimer.csv"
REF = ROOT / "lr_atlas" / "ref" / "cpdb_interaction_input.csv"
VERSION = "v2.2-homodimers"


def load_repair_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("repair", HERE / "00_repair_universe.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    u = pd.read_csv(UNIVERSE)
    ref = pd.read_csv(REF, low_memory=False)
    have = set(zip(u.gene_a, u.gene_b))
    canon = {g.upper(): g for g in set(u.gene_a) | set(u.gene_b)}

    # Every expanded pair whose two genes are the same, found with the SAME resolve() the rest
    # of the pipeline uses. A bare-string match on "X-X" is not enough: CRLF2-CRLF2+IL7R is a
    # complex whose expansion contains (CRLF2, CRLF2), and CRLF2 has no bare self row, so a
    # string match drops it. L1CAM arrives twice, from L1CAM-L1CAM and from L1CAM-EZR+L1CAM.
    rep = load_repair_module()
    vocab, wl = rep.load_ok_tokens()
    ok_up = {t.upper() for t in vocab} | {t.upper() for t in wl}
    # L1CAM is a self-pair in two interactions -- L1CAM-L1CAM (Adhesion-Adhesion) and
    # L1CAM-EZR+L1CAM (Ligand-Receptor) -- so iterate the bare "X-X" rows first and let the
    # simpler curation win, instead of taking whichever row the file happens to list first.
    bare = ref.interactors.astype(str).str.fullmatch(r"\s*(\S+)\s*-\s*\1\s*")
    new = []
    for _, r in pd.concat([ref[bare.fillna(False)], ref[~bare.fillna(False)]]).iterrows():
        s = str(r.interactors)
        if "-" not in s:
            continue
        hits = rep.resolve(s, ok_up)
        if len(hits) != 1:
            continue
        lt, rt = hits[0]
        selves = {a for a in lt for b in rt if a.upper() == b.upper()}
        if not selves:
            continue
        g = canon.get(sorted(selves)[0].upper(), sorted(selves)[0])
        if (g, g) in have:
            continue
        new.append({
            "gene_a": g, "gene_b": g,
            "directionality": r.directionality, "classification": r.classification,
            "iclass": r.directionality, "label": 1,
            "token_status": "homodimer",
            "prerepair_pair": pd.NA, "unparsed_token": False,
            "classification_missing_upstream": bool(pd.isna(r.classification)),
            "from_complex": False, "universe_version": VERSION,
        })
    add = pd.DataFrame(new).drop_duplicates(subset=["gene_a", "gene_b"])
    print("homodimer interactions found in CellPhoneDB: %d; new to the universe: %d"
          % (len(new), len(add)))
    print(add[["gene_a", "classification", "directionality"]].to_string(index=False))

    if args.dry_run:
        return
    # the decoy key set must come through byte-for-byte: everything keyed on (gene_a, gene_b)
    # from v2 still has to join
    before = set(zip(u.gene_a[u.label == 0], u.gene_b[u.label == 0]))
    out = pd.concat([u, add], ignore_index=True)
    after = set(zip(out.gene_a[out.label == 0], out.gene_b[out.label == 0]))
    if before != after:
        sys.exit("FATAL: the decoy key set changed; this script is additive only")
    if not BACKUP.exists():
        shutil.copy2(UNIVERSE, BACKUP)
        print("backed up the pre-homodimer universe to %s" % BACKUP.name)
    out.to_csv(UNIVERSE, index=False)
    print("universe %d -> %d rows (annotated %d -> %d, decoys unchanged at %d)"
          % (len(u), len(out), int((u.label == 1).sum()), int((out.label == 1).sum()),
             len(after)))


if __name__ == "__main__":
    main()
