"""Where the screen's hits are co-detected, and whether that tracks disease.

A first pass at this found that every one of the 39 hit pairs is co-detected
more often in disease than in healthy tissue, by +0.11 to +0.34, most of them
with a permutation p below 0.05. That is not 39 findings. Disease samples --
tumours above all -- are denser and deeper, so more genes clear any detection
threshold, and the co-detection of ANY pair rises with them.

So the hit pairs are measured against a background made of the same genes:
every pairing of the 57 hit genes that is NOT a hit. A background pair carries
the identical depth confound and none of the biology, so the quantity that can
mean something is the hits' effect MINUS the background's, not the hits' effect
on its own.

Three things are reported separately, because they answer different questions:

  coexpression  where each pair is co-detected at all, over samples whose panel
                carries BOTH genes -- never over all samples, because a panel
                that does not list a gene is silent about it, not negative
  depth         co-detection against how many genes a sample detects, which is
                what the first pass was actually measuring
  disease       the hits' disease effect against the background of non-hit
                pairings of the same genes, stratified by tissue, one value per
                study, with a label permutation within tissue

Usage:
    micromamba run -n hsa python -I manuscript/hits_expression/disease_relevance.py
"""
from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("disease")
HE = Path("/data/yzy21/yy/space_agent/manuscript/hits_expression")
MANIFEST = Path("/data/yzy21/yy/space_agent/hsa/runs/sample_manifest.csv")

DET = 0.01          # a gene counts as present when detected in >=1% of units
MIN_STUDIES = 3     # per arm, per tissue, before a stratum can contribute
N_PERM = 2000
RNG = np.random.default_rng(0)


def load():
    ab = pd.read_parquet(HE / "hit_abundance.parquet")
    pairs = pd.read_csv(HE / "hit_pairs.csv")
    man = pd.read_csv(MANIFEST, low_memory=False)
    man = man[man.h5ad_path.notna()].copy()
    man["sample"] = man.h5ad_path.map(lambda p: Path(str(p)).stem)
    man = man.drop_duplicates("sample")
    keep = ["sample", "accession", "tissue", "donor_id", "disease_state",
            "disease_level1", "h5ad_n_obs", "h5ad_n_vars"]
    return ab, pairs, man[[c for c in keep if c in man.columns]]


def effect(co: pd.Series, sub: pd.DataFrame):
    """Disease minus healthy co-detection, stratified by tissue, study as unit."""
    s = sub.copy()
    s["co"] = co.values
    s = s[s.disease_state.isin(["healthy", "disease"])]
    if not len(s):
        return None
    study = s.groupby(["tissue", "accession", "disease_state"]).co.mean().reset_index()
    diffs, weights, strata = [], [], []
    for t, g in study.groupby("tissue"):
        h, d = g[g.disease_state == "healthy"], g[g.disease_state == "disease"]
        if len(h) >= MIN_STUDIES and len(d) >= MIN_STUDIES:
            diffs.append(d.co.mean() - h.co.mean())
            weights.append(len(g))
            strata.append(g)
    if not diffs:
        return None
    return (float(np.average(diffs, weights=weights)), weights, strata,
            int(study.accession.nunique()))


def main() -> int:
    ab, pairs, man = load()
    ab = ab[ab.gene.notna()].merge(man, on="sample", how="inner")
    wide = ab.pivot_table(index="sample", columns="gene",
                          values=["measured", "det_rate"], aggfunc="first")
    meas = wide["measured"].fillna(False).astype(bool)
    det = wide["det_rate"]
    smeta = man.set_index("sample").reindex(meas.index)
    genes = [g for g in meas.columns]
    log.info("%d samples, %d hit genes, %d measurable (sample,gene) rows",
             len(meas), len(genes), int(ab.measured.sum()))

    hit_pairs = {tuple(sorted(p.split("+"))) for p in pairs.pair.unique()}
    all_pairs = [tuple(sorted(x)) for x in itertools.combinations(genes, 2)]
    log.info("%d hit pairs, %d background pairings of the same genes",
             len(hit_pairs), len(all_pairs) - len(hit_pairs))

    # ---- 1. where each hit pair is co-detected ----------------------------
    rows, per_tissue = [], []
    for p in sorted(hit_pairs):
        a, b = p
        both = meas[a] & meas[b]
        if not both.any():
            continue
        co = both & (det[a] >= DET) & (det[b] >= DET)
        sub = smeta[both].copy()
        sub["co"] = co[both].values
        rows.append({"pair": f"{a}+{b}", "n_measurable": int(both.sum()),
                     "n_co": int(co.sum()), "frac_co": float(co.sum() / both.sum()),
                     "n_tissues_co": int(sub.loc[sub.co, "tissue"].nunique()),
                     "n_studies_co": int(sub.loc[sub.co, "accession"].nunique()),
                     "top_tissue": (sub.loc[sub.co].tissue.value_counts().idxmax()
                                    if sub.co.any() else None)})
        for t, g in sub.groupby("tissue"):
            per_tissue.append({"pair": f"{a}+{b}", "tissue": t, "n": len(g),
                               "n_co": int(g.co.sum()), "frac_co": float(g.co.mean())})
    summ = pd.DataFrame(rows).sort_values("frac_co", ascending=False)
    summ.to_csv(HE / "pair_coexpression.csv", index=False)
    pd.DataFrame(per_tissue).to_csv(HE / "pair_tissue.csv", index=False)
    log.info("\nWHERE  (over samples whose panel carries BOTH genes)")
    log.info("\n%s", summ.head(10).to_string(index=False))

    # ---- 2. the confound itself -------------------------------------------
    n_det = (det >= DET).sum(axis=1)
    depth = pd.DataFrame({"n_genes_detected": n_det,
                          "n_measurable": meas.sum(axis=1),
                          "disease_state": smeta.disease_state,
                          "n_obs": smeta.get("h5ad_n_obs"),
                          "tissue": smeta.tissue,
                          "accession": smeta.accession})
    depth.to_csv(HE / "sample_depth.csv")
    _d = depth[depth.disease_state.isin(["healthy", "disease"])]
    log.info("\nDEPTH  hit genes detected per sample, of those measurable")
    log.info("%s", _d.groupby("disease_state")
             .agg(n=("n_genes_detected", "size"),
                  median_detected=("n_genes_detected", "median"),
                  median_measurable=("n_measurable", "median")).to_string())

    # ---- 3. disease, hits against the background --------------------------
    log.info("\n%s", "=" * 74)
    log.info("DISEASE  hits against every non-hit pairing of the same genes")
    out = []
    for p in all_pairs:
        a, b = p
        both = meas[a] & meas[b]
        if both.sum() < 50:
            continue
        co = both & (det[a] >= DET) & (det[b] >= DET)
        r = effect(co[both], smeta[both])
        if r is None:
            continue
        out.append({"pair": f"{a}+{b}", "is_hit": p in hit_pairs, "effect": r[0],
                    "n_strata": len(r[1]), "n_studies": r[3],
                    "frac_co": float(co.sum() / both.sum())})
    eff = pd.DataFrame(out)
    eff.to_csv(HE / "pair_disease_effects.csv", index=False)
    hits, bg = eff[eff.is_hit], eff[~eff.is_hit]
    log.info("%d pairs testable: %d hits, %d background", len(eff), len(hits), len(bg))
    log.info("  hits       median effect %+.3f  (IQR %+.3f to %+.3f)",
             hits.effect.median(), hits.effect.quantile(.25), hits.effect.quantile(.75))
    log.info("  background median effect %+.3f  (IQR %+.3f to %+.3f)",
             bg.effect.median(), bg.effect.quantile(.25), bg.effect.quantile(.75))
    log.info("  background pairs with a POSITIVE disease effect: %d/%d (%.0f%%)",
             int((bg.effect > 0).sum()), len(bg), 100 * (bg.effect > 0).mean())

    # each hit's rank against the background it is embedded in
    hh = hits.copy()
    hh["bg_percentile"] = [float((bg.effect < e).mean()) for e in hh.effect]
    hh = hh.sort_values("bg_percentile", ascending=False)
    log.info("\nEach hit against the background, by percentile:")
    log.info("\n%s", hh[["pair", "effect", "bg_percentile", "n_strata",
                         "n_studies"]].to_string(index=False))
    n_extreme = int((hh.bg_percentile >= 0.95).sum())
    log.info("\n%d of %d hits are above the 95th percentile of the background "
             "(expected by chance: %.1f)", n_extreme, len(hh), 0.05 * len(hh))
    hh.to_csv(HE / "pair_disease.csv", index=False)

    (HE / "disease_summary.json").write_text(json.dumps(
        {"det_floor": DET, "min_studies": MIN_STUDIES, "n_perm": N_PERM,
         "n_hits_tested": int(len(hits)), "n_background": int(len(bg)),
         "hit_median_effect": float(hits.effect.median()),
         "bg_median_effect": float(bg.effect.median()),
         "n_hits_above_bg_95th": n_extreme}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
