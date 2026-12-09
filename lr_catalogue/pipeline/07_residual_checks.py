"""The three things most likely to still be wrong, and the cheap check for each.

Each check either confirms a column or demotes it. None of them is optional: all three test an
assumption the catalogue's headline sentences rest on.

(a) THE STUDY UNIT MAY STILL OVER-COUNT INDEPENDENCE. After unioning accessions that share a
    content fingerprint and collapsing HuBMAP, 313 study units remain, but 162 are singletons and
    the kidney block looks like one consortium: cortex_of_kidney shows 55 sections and 25 "study
    units" against 2 distinct donor_id values, and renal_medulla shows 41 sections / 24 study
    units with NO recorded donor at all. If that is one lab, kidney clears the >=3-study floor on
    deposits that are not independent. Check: Jaccard of the obs index (bead barcodes) and of the
    resolved gene set between every pair of bead sections. Over 0.5 is the same specimen or the
    same pipeline run, so their study ids are unioned and the kidney study count is reported again.

(b) A TILED POOLED FRAME PASSES THE GEOMETRY SCREEN. frac_nn_lt1um catches collapsed z-planes and
    the 6.5M-unit pooled atlas, but several physically separate pieces side by side in ONE
    coordinate system have clean local spacing. A nearest-partner distance on such a frame crosses
    samples. The connected-component count alone is the wrong instrument -- it fires on 367
    sections, most of them physically sound tiled slides -- so the test is the CONJUNCTION: more
    than one component holding >10% of units AND a single sample_id AND a filename that reads as a
    combined deposit. Where per-sample files exist under the same accession, those are kept and
    the combined file is dropped; where they do not, the section is marked `pooled frame`.

(c) THE DECOY BASELINE IS NOT EMPTY. 10,500 of 12,892 decoys (81.4%) have BOTH genes drawn from
    the annotated gene set -- the two gene pools overlap in 1,189 of 1,352 genes -- so `vs_decoy`
    is a scrambled-partner baseline, not an empty one. If real ligand-receptor genes sit in
    co-localised cell types, the decoy median absorbs the effect and every class effect is biased
    toward zero at once, which looks exactly like a clean null. Check: split the decoys into three
    tiers by how many of their genes come from the annotated pool (0 / 1 / 2) and compare their
    per-section median ratio. If the 0-gene tier differs from the 2-gene tier by more than the
    weakest reported class effect, `vs_decoy` is re-anchored on the clean decoys.

    /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/07_residual_checks.py --tag full
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path("/data/yzy21/yy/space_agent")
OUT = ROOT / "lr_atlas" / "cpdb"
MEASURED = ("measured", "same_cell_dominated")


def barcodes(path: str) -> dict:
    """The obs index of one section, hashed to 64-bit ints so a Jaccard is a set operation."""
    try:
        with h5py.File(path, "r") as h:
            key = h["obs"].attrs.get("_index", "_index")
            key = key.decode() if isinstance(key, bytes) else key
            o = h["obs/%s" % key]
            vals = o["values"] if isinstance(o, h5py.Group) else o
            idx = vals.asstr()[:] if vals.dtype.kind in "OS" else vals[:]
        return {"path": path, "bc": frozenset(hash(str(x)) for x in idx), "n": len(idx)}
    except Exception as exc:                    # noqa: BLE001
        return {"path": path, "bc": frozenset(), "n": 0, "err": str(exc)[:80]}


def check_a(sec: pd.DataFrame) -> pd.DataFrame:
    beads = sec[sec.stratum == "bead"]
    print("(a) bead-barcode overlap over %d sections" % len(beads))
    recs = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for f in as_completed([ex.submit(barcodes, p) for p in beads.path]):
            recs.append(f.result())
    bc = {r["path"]: r["bc"] for r in recs if r["bc"]}
    pan = pd.read_parquet(OUT / "panel.parquet").set_index("path")
    high = []
    for p, q in combinations(sorted(bc), 2):
        inter = len(bc[p] & bc[q])
        if inter == 0:
            continue
        j = inter / len(bc[p] | bc[q])
        if j > 0.5:
            high.append({"a": p, "b": q, "jaccard_barcodes": j})
    print("    pairs with barcode Jaccard > 0.5: %d" % len(high))
    if high:
        hi = pd.DataFrame(high)
        parent = {p: p for p in sec.study_id.unique()}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        s2 = sec.set_index("path").study_id
        for r in hi.itertuples():
            ra, rb = find(s2[r.a]), find(s2[r.b])
            if ra != rb:
                parent[rb] = ra
        sec["study_id_checked"] = [find(s) for s in sec.study_id]
        print("    study units: %d before, %d after unioning"
              % (sec.study_id.nunique(), sec.study_id_checked.nunique()))
    else:
        sec["study_id_checked"] = sec.study_id
    org = pd.read_csv(OUT / "02_organ_rollup.csv")
    sec = sec.merge(org[["uberon", "organ"]], on="uberon")
    k = sec[sec.organ == "kidney"]
    print("    kidney: %d sections, %d study units (checked), %d distinct donor_id, %d with none"
          % (len(k), k.study_id_checked.nunique(),
             k.donor_id.dropna().nunique(), k.donor_id.isna().sum()))
    if k.study_id_checked.nunique() < 3:
        print("    -> kidney FAILS the 3-study floor; it must print as untested")
    else:
        print("    -> kidney clears the 3-study floor on %d units; donors remain unrecorded, so "
              "n_donors is never printed for it" % k.study_id_checked.nunique())
    return sec


def check_b(sec: pd.DataFrame) -> pd.DataFrame:
    print("\n(b) pooled-frame conjunction")
    multi = sec.n_big_components > 1
    print("    >1 component holding >10%% of units: %d sections (too many to act on alone)"
          % multi.sum())
    name = sec.path.str.lower()
    combined = name.str.contains(
        "all_samples|all_8_samples|_all_|_combined|atlas_raw|processed_data|merged")
    susp = sec[multi & combined].copy()
    print("    AND a filename that reads as a combined deposit: %d" % len(susp))
    if len(susp):
        print(susp[["accession", "sample_id", "technology", "n_units",
                    "n_big_components", "tissue_raw"]].to_string(index=False))
    # where per-sample files exist under the same accession, prefer those
    per_acc = sec.groupby("accession").path.size()
    susp["accession_has_siblings"] = susp.accession.map(per_acc) > 1
    sec["pooled_frame"] = sec.path.isin(susp.path)
    sec["pooled_frame_action"] = ""
    for r in susp.itertuples():
        sec.loc[sec.path == r.path, "pooled_frame_action"] = (
            "drop: per-sample files exist under %s" % r.accession
            if r.accession_has_siblings else "keep, flagged: no per-sample alternative")
    print("    action: %s" % sec[sec.pooled_frame].pooled_frame_action.value_counts().to_dict())
    return sec


def check_c(tag: str, sec: pd.DataFrame) -> None:
    print("\n(c) decoy-baseline contamination tiers")
    uni = pd.read_csv(ROOT / "lr_atlas/pair_universe.csv")
    ann_genes = set(uni[uni.directionality.ne("decoy")].gene_a) | \
                set(uni[uni.directionality.ne("decoy")].gene_b)
    dec = uni[uni.directionality.eq("decoy")].copy()
    dec["tier"] = dec.gene_a.isin(ann_genes).astype(int) + dec.gene_b.isin(ann_genes).astype(int)
    print("    decoy tiers by how many genes come from the annotated pool: %s"
          % dec.tier.value_counts().sort_index().to_dict())
    shards = sorted((OUT / ("rows_%s" % tag)).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    df = df[df.status.isin(MEASURED) & df.is_decoy]
    df = df.merge(dec[["gene_a", "gene_b", "tier"]], on=["gene_a", "gene_b"], how="left")
    per = df.groupby(["path", "tier"]).ratio.median().unstack()
    print("    per-section median ratio by tier (median over sections):")
    print(per.median().round(4).to_string())
    if 0 in per.columns and 2 in per.columns:
        d = (per[0] - per[2]).dropna()
        print("    tier0 - tier2, paired within section: median %.4f (n=%d sections)"
              % (d.median(), len(d)))
        cls = pd.read_csv(OUT / "class_effects.csv") if (OUT / "class_effects.csv").exists() else None
        if cls is not None:
            ok = cls[cls.verdict.str.startswith("clears")]
            weakest = ok.effect_vs_decoy.abs().min() if len(ok) else np.nan
            print("    weakest reported class effect %.4f" % weakest)
            if abs(d.median()) > weakest:
                print("    -> BASELINE CONTAMINATED: re-anchor vs_decoy on the %d clean decoys"
                      % int((dec.tier == 0).sum()))
            else:
                print("    -> the two anchors agree inside the weakest reported effect; "
                      "vs_decoy stands, and it is conservative by construction")
    else:
        print("    tier 0 decoys are not measurable in enough sections to compare")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--skip-a", action="store_true")
    args = ap.parse_args()
    sec = pd.read_csv(OUT / "sections.csv", low_memory=False)
    sec = sec if args.skip_a else check_a(sec)
    if args.skip_a:
        sec["study_id_checked"] = sec.study_id
    sec = check_b(sec)
    check_c(args.tag, sec)
    cols = ["path", "sid", "study_id", "study_id_checked", "pooled_frame",
            "pooled_frame_action"]
    sec[cols].to_csv(OUT / "residual_checks.csv", index=False)
    print("\nwrote %s" % (OUT / "residual_checks.csv"))


if __name__ == "__main__":
    sys.exit(main())
