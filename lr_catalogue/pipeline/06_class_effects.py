"""Per-class effects, each against its OWN matched placebo floor.

An effect is only a result if it is bigger than what the same machinery produces on pairs that
cannot be real. The floor is built per class, not once globally: draw one decoy row matched on
(log n_a, log n_b, log coex) for every annotated row of the class, in the same section, recompute
the class effect on that placebo class, repeat over N_SEED draws. The placebo's median is the
manufactured bias and its 5th-95th percentiles are the interval the real effect has to clear.
Measured on the 60-section pilot that floor is median |bias| 0.016 with p95 0.061, which is larger
than the median class effect (0.0332) -- so about two thirds of classes have no result, and saying
so is the deliverable.

TWO CLASSES OF CLASS ARE MARKED UNTESTABLE BEFORE ANY NUMBER IS READ:

  adhesion (20 classes, 363 pairs). For a signalling pair, same-cell co-expression is a confound
  and removing it is right. For an adhesion pair, the two partners being in contact IS the
  biology: co-expression is a mediator, and residualising on it deletes the signal. Worse, the
  three defensible self-handling rules (self-included, self-excluded, A-only) give three different
  adhesion-vs-signalling answers whose SIGN inverts between Xenium and CosMx. All three columns
  are printed with the word UNTESTABLE on the row.

  classes under 5 pairs (63 of 162, class size median 6). Their pairs share genes, so adding
  sections does not buy independence -- pair-level pseudoreplication. Marked UNDERPOWERED.

Placebo covariate fidelity is stored per class (delivered vs target median coex, n_a, n_b) so a
class whose placebo could not be built out of the available decoys is VISIBLY untested rather than
silently reported.

    /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/06_class_effects.py --tag full
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path("/data/yzy21/yy/space_agent")
OUT = ROOT / "lr_atlas" / "cpdb"
N_SEED = 20
MIN_PAIRS = 5
MEASURED = ("measured", "same_cell_dominated")


def covars(d: pd.DataFrame) -> np.ndarray:
    """log n_a, log n_b, log coex, standardised. The three things that drive the estimator."""
    z = np.column_stack([np.log(d.n_a.clip(lower=1)), np.log(d.n_b.clip(lower=1)),
                         np.log(d.coex.clip(lower=1e-6))])
    sd = z.std(axis=0)
    sd[sd == 0] = 1
    return (z - z.mean(axis=0)) / sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()

    sec = pd.read_csv(OUT / "sections.csv", low_memory=False)
    org = pd.read_csv(OUT / "02_organ_rollup.csv")
    sec = sec.merge(org[["uberon", "organ"]], on="uberon")
    shards = sorted((OUT / ("rows_%s" % args.tag)).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    df = df[df.status.isin(MEASURED) & df.vs_decoy.notna()].merge(
        sec[["path", "study_id", "organ", "technology", "stratum"]], on="path")
    print("%s measured rows with a decoy baseline, %d sections"
          % (f"{len(df):,}", df.path.nunique()))

    ann = df[~df.is_decoy & df.classification.notna()]
    dec = df[df.is_decoy]
    print("%s annotated rows in %d classes; %s decoy rows"
          % (f"{len(ann):,}", ann.classification.nunique(), f"{len(dec):,}"))

    # observed effect per class, on STUDY means so sections are not pseudoreplicates
    def class_effect(rows: pd.DataFrame) -> float:
        # `rows` is ONE class: the caller is a groupby("classification").apply with
        # include_groups=False, so the grouping column is not in the frame and grouping on it
        # here raised KeyError. Grouping on (classification, study_id) and taking the median
        # over the single class is the same number as study means -> median, which is what
        # this is: sections are pseudoreplicates, the study is the unit.
        return float(rows.groupby("study_id", observed=True).vs_decoy.mean().median())

    obs = ann.groupby("classification", observed=True).apply(
        lambda g: pd.Series({
            "n_pairs": g.groupby(["gene_a", "gene_b"]).ngroups,
            "n_rows": len(g), "n_sections": g.path.nunique(),
            "n_studies": g.study_id.nunique(), "n_organs": g.organ.nunique(),
            "effect_vs_decoy": class_effect(g),
            "effect_ratio": float(g.groupby("study_id").ratio.mean().median()),
            "effect_ratio_noself": float(g.groupby("study_id").ratio_noself.mean().median()),
            "effect_ratio_res": float(g.groupby("study_id").ratio_res.mean().median()),
            "median_coex": float(g.coex.median()), "median_n_a": float(g.n_a.median()),
            "median_n_b": float(g.n_b.median()),
            "technologies": "|".join(sorted(g.technology.unique())),
        }), include_groups=False).reset_index()

    # per-technology sign, because the adhesion answer inverts between Xenium and CosMx
    for tech in ["Xenium", "CosMx", "Slide-seq"]:
        sub = ann[ann.technology == tech]
        if len(sub) == 0:
            continue
        e = sub.groupby("classification", observed=True).apply(
            lambda g: float(g.groupby("study_id").vs_decoy.mean().median()),
            include_groups=False).rename("effect_%s" % tech)
        obs = obs.merge(e.reset_index(), on="classification", how="left")

    # ---- the matched placebo -----------------------------------------------------------------
    # per section, a KD-tree over the decoy rows in (log n_a, log n_b, log coex); every annotated
    # row draws its nearest unused decoy, so the placebo class has the class's own covariates
    print("\nbuilding matched placebos, %d seeds" % N_SEED)
    pools = {}
    for p, g in dec.groupby("path"):
        if len(g) >= 20:
            pools[p] = (g.reset_index(drop=True), None)
    allrows = []
    for p, (dg, _) in pools.items():
        z = covars(dg)
        pools[p] = (dg, cKDTree(z), z.mean(axis=0) * 0, None)
    # one standardisation per section, shared by annotated and decoy rows
    stats_by_sec = {}
    for p, g in df.groupby("path"):
        zz = np.column_stack([np.log(g.n_a.clip(lower=1)), np.log(g.n_b.clip(lower=1)),
                              np.log(g.coex.clip(lower=1e-6))])
        sd = zz.std(axis=0)
        sd[sd == 0] = 1
        stats_by_sec[p] = (zz.mean(axis=0), sd)
    trees = {}
    for p, g in dec.groupby("path"):
        if len(g) < 20:
            continue
        mu, sd = stats_by_sec[p]
        zz = (np.column_stack([np.log(g.n_a.clip(lower=1)), np.log(g.n_b.clip(lower=1)),
                               np.log(g.coex.clip(lower=1e-6))]) - mu) / sd
        trees[p] = (g.reset_index(drop=True), cKDTree(zz))

    rng = np.random.default_rng(11)
    placebo = {c: [] for c in obs.classification}
    fidelity = []
    for seed in range(N_SEED):
        picks = []
        for p, g in ann.groupby("path"):
            if p not in trees:
                continue
            dg, tree = trees[p]
            mu, sd = stats_by_sec[p]
            za = (np.column_stack([np.log(g.n_a.clip(lower=1)), np.log(g.n_b.clip(lower=1)),
                                   np.log(g.coex.clip(lower=1e-6))]) - mu) / sd
            k = min(len(dg), N_SEED + 2)
            cand = tree.query(za, k=k, workers=1)[1]
            cand = np.atleast_2d(cand)
            # one of the k nearest, varied by seed, so the floor has spread instead of one draw
            take = cand[np.arange(len(cand)), rng.integers(0, cand.shape[1], len(cand))]
            sel = dg.iloc[take].copy()
            sel["classification"] = g.classification.to_numpy()
            sel["study_id"] = g.study_id.to_numpy()
            picks.append(sel)
        if not picks:
            continue
        pl = pd.concat(picks, ignore_index=True)
        pl = pl[pl.classification.notna()]
        eff = pl.groupby("classification", observed=True).apply(
            lambda g: float(g.groupby("study_id").vs_decoy.mean().median()),
            include_groups=False)
        for c, v in eff.items():
            placebo[c].append(v)
        f = pl.groupby("classification", observed=True).agg(
            pl_coex=("coex", "median"), pl_n_a=("n_a", "median"), pl_n_b=("n_b", "median"))
        f["seed"] = seed
        fidelity.append(f.reset_index())
        print("  seed %d/%d" % (seed + 1, N_SEED), flush=True)

    pl_stats = pd.DataFrame([{
        "classification": c,
        "placebo_n": len(v),
        "placebo_median": float(np.nanmedian(v)) if v else np.nan,
        "placebo_p5": float(np.nanpercentile(v, 5)) if v else np.nan,
        "placebo_p95": float(np.nanpercentile(v, 95)) if v else np.nan,
    } for c, v in placebo.items()])
    fid = pd.concat(fidelity, ignore_index=True).groupby("classification").median(
        numeric_only=True).drop(columns=["seed"]).reset_index()

    res = obs.merge(pl_stats, on="classification").merge(fid, on="classification", how="left")
    res["clears_placebo"] = (res.effect_vs_decoy < res.placebo_p5) | \
                            (res.effect_vs_decoy > res.placebo_p95)
    # fidelity: did the placebo actually deliver the class's covariates?
    res["placebo_coex_fidelity"] = res.pl_coex / res.median_coex
    res["placebo_nb_fidelity"] = res.pl_n_b / res.median_n_b
    bad_fid = (res.placebo_coex_fidelity < 0.5) | (res.placebo_coex_fidelity > 2.0)

    res["verdict"] = "no result: inside its own matched placebo interval"
    res.loc[res.clears_placebo, "verdict"] = "clears its matched placebo interval"
    res.loc[res.n_pairs < MIN_PAIRS, "verdict"] = \
        "UNDERPOWERED: <%d pairs, pair-level pseudoreplication" % MIN_PAIRS
    adh = res.classification.str.startswith("Adhesion")
    res.loc[adh, "verdict"] = "UNTESTABLE: co-expression is a mediator, not a confound"
    res.loc[bad_fid & ~adh, "verdict"] = \
        "UNTESTABLE: no covariate-matched placebo could be built from the decoy pool"

    res = res.sort_values("effect_vs_decoy")
    res.to_csv(OUT / "class_effects.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n%d classes" % len(res))
    print(res.verdict.value_counts().to_string())
    print("\nplacebo floor across classes: median |bias| %.4f, p95 of |bias| %.4f, tilt %.4f"
          % (res.placebo_median.abs().median(),
             res.placebo_median.abs().quantile(0.95), res.placebo_median.median()))
    print("median |class effect| %.4f" % res.effect_vs_decoy.abs().median())
    show = ["classification", "n_pairs", "n_studies", "effect_vs_decoy", "placebo_p5",
            "placebo_p95", "effect_Xenium", "effect_CosMx", "verdict"]
    show = [c for c in show if c in res.columns]
    print("\nCLASSES THAT CLEAR THEIR OWN FLOOR")
    print(res[res.verdict.str.startswith("clears")][show].round(4).to_string(index=False))
    print("\nwrote %s" % (OUT / "class_effects.csv"))


if __name__ == "__main__":
    sys.exit(main())
