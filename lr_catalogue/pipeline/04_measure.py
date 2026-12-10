"""The per-(section, pair) distance measurement. One parquet shard per section, restartable.

WHAT IS MEASURED. For a pair (A, B) in one section: the median distance from each A-positive unit
to its nearest B-positive unit, in microns. Positivity is a non-zero count.

WHAT THE NUMBER IS NOT. The raw micron value is a readout of how common B is. Measured on this
corpus: within-section Spearman(prev_b, obs_um) is -0.957 (p10 -0.990), because the expected
nearest-neighbour distance to n_b points in area S scales as sqrt(S/n_b) -- the exponent measures
at -0.539, close to the -0.5 the geometry demands. Dividing by section diameter does not help; it
is one constant per section and leaves every rank untouched (pooled rho -0.950 on obs_diam). So
`obs_um` is NEVER written without `n_b`, `prev_b` and `null_um` in the same row, and the schema
forbids sorting pairs on it. Cross-pair ordering happens on `ratio` or `vs_decoy` only.

THE NULL AND WHY THE BUCKET IS EXACT. `null_um` repeats the measurement against N_PERM random
draws of EXACTLY n_b units from the same section, queried from that pair's own A-positive set, so
it is literally the prevalence-expected distance and `ratio = obs/null` is what carries signal
(Spearman(ratio, prev_b) = -0.083). Draws are shared between every pair with the same n_b, which
is what makes a corpus-scale run affordable. The tolerance on that sharing is zero: bucketing n_b
into one-octave bins costs a median 9.5% / p90 16.3% relative error on `ratio`, against 1.4%
two-seed replicate noise -- 2.9x the median class effect. Exact-n_b sharing costs 1.50%, inside
the noise. A fixed shared reference point set (query 2,000 fixed cells instead of each pair's own
A set) is the obvious 10x saving and is also not usable: Spearman 0.988 but median 3.5% error.

THE PREVALENCE GATE IS CALIBRATED ON THE DECOYS, NOT CHOSEN. Decoy median `ratio` by prev_b band
measures 1.005 (0-0.05), 0.993 (0.05-0.10), 0.977 (0.10-0.25), 0.900 (0.25-0.40), 0.000 (>0.40).
Above 0.40 the estimator is dead -- a B-positive unit is always adjacent -- so those rows are
blocked BEFORE the query and marked, never measured and then filtered for being extreme. 0.25-0.40
is measured and flagged. The band table is re-emitted every run as the standing calibration.

THE POOL IS THE TRANSCRIPT-BEARING UNITS. 2,190,560 of 197,195,856 units (1.11%) detect nothing
at all; 1,149 of 1,534 sections carry at least one, 109 are above 5% and 5 above 48% (worst
72.06%). Such a unit holds a coordinate but no information about any gene, so it is dropped from
the permutation pool and from the spacing, and `n_units_zero` / `n_units_retained` /
`diam_um_retained` are recorded per section. `obs_um`, `coex` and `frac_same_cell` are exactly
invariant to this (max abs diff 0.000); `null_um` and the spacing are not -- the retained-unit NN
median is 1.33x to 1.61x the all-unit value on the three worst sections. The prevalence gate is
applied to `prev_b_pool = n_b / n_units_retained` for the same reason: `n_b / n_cells_measured`
cannot reach 0.40 on a 72%-empty section even when every retained unit is B-positive.

FOUR MEASURABILITY STATES, NOT TWO. off_panel is not a row at all (an exact set test against
panel.parquet); `on_panel_zero_detected` means both genes are on the panel and one is expressed by
zero units, which is MEASURED AND ABSENT; `below_min_cells` means 1-39 positive units, which is
NOT MEASURED; `measured` means >=40 on both sides and prev_b_pool < 0.40. In the pilot 18.2% of
below-floor rows are the zero-detected kind, and `prev_a`, `prev_b` and
`prev_floor = MIN_CELLS / n_cells_measured` are written on every row, measured or not, because the
floor spans 7.08% of a 565-unit section to 0.00124% of the 3,218,210-unit maximum.

SELF-COUNTING. An A-positive unit that is also B-positive is its own nearest neighbour, so
obs_um = 0. That is not an artefact to hide: it is the measurement telling you the pair is
co-expressed and not resolvable by distance. frac_same_cell > 0.5 implies obs_um == 0 (1.8% of
rows), those rows carry status `same_cell_dominated`, and `obs_um == 0` is printed as "<= same
cell". The self-excluded estimator is ALSO computed, in both arms, because the three possible
rules (self-included, self-excluded, A-only) give three different adhesion-vs-signalling answers
that invert in sign between Xenium and CosMx. All three columns ship; none is called the truth.

    /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/04_measure.py --workers 16
    ... --limit 40 --tag pilot          # timing run on a random subset
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/yzy21/yy/space_agent")
OUT = ROOT / "lr_atlas" / "cpdb"
MIN_CELLS = 40            # fewer positive units than this and a median is not a measurement
N_PERM = 25
PREV_BLOCK = 0.40         # calibrated above: decoy ratio collapses to 0 past this
PREV_FLAG = 0.25
SEED = 0


def shard_path(path: str, tag: str) -> Path:
    return OUT / ("rows_%s" % tag) / ("%s.parquet" % hashlib.md5(path.encode()).hexdigest()[:16])


def write_shard(df: pd.DataFrame, out: Path) -> None:
    """Write via <name>.parquet.tmp and os.replace, so the shard appears whole or not at all.

    `main()` treats an existing shard as a completed section, so a worker killed mid-write
    would otherwise leave a truncated file that every later resume counts as done and never
    recomputes -- a section silently missing from the catalogue instead of loudly absent. The
    .tmp name is not what shard_path() tests, so a leftover .tmp is ignored, not trusted.
    """
    tmp = out.with_name(out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)


def measure(path: str, genes_csv: str, pairs: list, tag: str) -> dict:
    """Measure every on-panel pair in one section and write its shard."""
    out = shard_path(path, tag)
    t0 = time.time()
    try:
        import anndata as ad
        import scipy.sparse as sp
        from scipy.spatial import cKDTree
        sys.path.insert(0, str(ROOT / "lr_atlas"))
        from score import to_symbols

        a = ad.read_h5ad(path)
        a, gene_src = to_symbols(a)
        # um for every section: bin2cell Visium HD cells are stored in image pixels
        from coord_scale import um_per_unit_path
        xy = np.asarray(a.obsm["spatial"], dtype=float)[:, :2] * um_per_unit_path(path)
        finite = np.isfinite(xy).all(axis=1)
        a, xy = a[finite].copy(), xy[finite]
        n = len(xy)
        if n < 500:
            return {"path": path, "status": "too_few_coords", "t": time.time() - t0}

        idx = {}
        for i, g in enumerate(a.var_names.astype(str)):
            idx.setdefault(g, i)                    # first occurrence wins, matches to_symbols
        onpanel = [(ga, gb, cls, dec) for ga, gb, cls, dec in pairs
                   if ga in idx and gb in idx]
        if not onpanel:
            out.parent.mkdir(parents=True, exist_ok=True)
            write_shard(pd.DataFrame(), out)
            return {"path": path, "status": "no_onpanel_pairs", "n_onpanel": 0,
                    "t": time.time() - t0}

        # Positivity from a CSC copy: slicing a column out of CSR costs 24.3 s on a 5,001-gene
        # Xenium section, out of CSC it costs 0.2 s. One conversion pays for all 5,000 columns.
        need_genes = sorted({g for p in onpanel for g in p[:2]})
        X = a.X
        if sp.issparse(X):
            # POSITIVITY ONLY MEANS "DETECTED" WHERE A ZERO MEANS "NOT DETECTED", and two kinds
            # of matrix in this corpus break that. Re-measured over all 1,534 kept sections:
            # 19 carry negative X (18 Slide-seq + 1 Xenium, every one with x_max exactly 10.0,
            # the sc.pp.scale(max_value=10) signature), where `>0` silently becomes "above this
            # gene's mean"; 22 are stored dense-in-sparse at density >= 0.999998 (those 19 plus
            # 3 CosMx), where `>0` marks 100% of units positive for every gene and MIN_CELLS
            # cannot reject them. Union 22 sections / 1,108,933 units, 17 of them one HuBMAP
            # kidney study_key. The equivalent test exists in the dense `else` branch below and
            # is dead code there: 1,534 of 1,534 sections are csr_matrix (re-measured, 0 dense).
            # Gated on sign+density and not on is_counts: 148 kept sections are is_counts=False
            # and 126 of those are log/CPM-normalised, where log1p keeps the zero pattern.
            xmin = float(X.data.min()) if X.data.size else 0.0
            if xmin < 0:
                return {"path": path, "status": "matrix_scaled_positivity_undefined",
                        "x_min": xmin, "n_cells_measured": n, "t": time.time() - t0}
            dens = X.nnz / float(X.shape[0] * X.shape[1]) if X.shape[1] else 1.0
            if dens > 0.98:
                return {"path": path, "status": "matrix_dense_positivity_undefined",
                        "density": dens, "n_cells_measured": n, "t": time.time() - t0}
            Xc = X.tocsc()
            # a unit with no positive entry in ANY gene detected nothing, so it carries no
            # information about any pair while still holding a coordinate. Counted on positive
            # entries and not on stored entries, because 48 sections store explicit zeros, and
            # in 20M-entry blocks so the scan adds no peak to the 15.5 GB worst-case section.
            det = np.zeros(n, dtype=bool)
            for blk in range(0, Xc.data.size, 20_000_000):
                sl = slice(blk, min(blk + 20_000_000, Xc.data.size))
                det[Xc.indices[sl][Xc.data[sl] > 0]] = True
            pos = {}
            for g in need_genes:
                j = idx[g]
                s, e = Xc.indptr[j], Xc.indptr[j + 1]
                mask = np.zeros(n, dtype=bool)
                ii, dv = Xc.indices[s:e], Xc.data[s:e]
                mask[ii[dv > 0]] = True
                pos[g] = mask
        else:
            Xd = np.asarray(X)
            if (Xd < 0).any():
                return {"path": path, "status": "matrix_scaled_positivity_undefined",
                        "n_cells_measured": n, "t": time.time() - t0}
            pos = {g: np.asarray(Xd[:, idx[g]]).ravel() > 0 for g in need_genes}
            det = (Xd > 0).any(axis=1)

        # ZERO-DETECTION UNITS ARE DROPPED FROM THE PERMUTATION POOL AND FROM THE SPACING.
        # Re-measured over all 1,534: 2,190,560 of 197,195,856 units (1.11%) detect nothing;
        # 1,149 sections carry at least one, 109 are above 5% and 5 above 48% (worst 0.7206,
        # GSE280741 GSM8605284). obs_um, coex and frac_same_cell are exactly invariant to this
        # (max abs diff 0.000, re-measured on GSE294466 GSM8907606) because an undetected unit
        # is in neither positive set; null_um and the spacing are not. The retained-unit NN
        # median runs 1.33x to 1.61x the all-unit value on the three worst sections
        # (12.403 -> 19.940, 7.490 -> 10.582, 9.213 -> 12.206 um), so obs_diam taken against
        # the stored all-unit diam_um is overstated by up to 61% on exactly those sections.
        pool = np.flatnonzero(det)
        n_zero, n_ret = int(n - len(pool)), int(len(pool))
        # the spacing recomputed on the pool, by a FULL k=2 query and never a subsample (the
        # ledger's 20,000-point nn_spacing overstates by up to 12.8x). Cost measured on random
        # points: 0.05 s at 50,000 units, 2.0 s at 1M, 8.0 s at the corpus maximum 3,218,210,
        # against a pilot median of 15.0 s/section -- about 0.3% of the run.
        diam_ret = np.nan
        if n_ret >= 2:
            qp = xy[pool]
            diam_ret = float(np.median(cKDTree(qp).query(qp, k=2, workers=1)[0][:, 1]))

        # per-cell labels, for the ct_* columns. 'unknown' is dropped before the mode and the
        # entropy -- it is not a cell type, and leaving it in makes it the mode of thin sets.
        ct = None
        if "cell_type" in a.obs.columns:
            ct = a.obs["cell_type"].astype(str).to_numpy()
            ct = np.where(np.isin(ct, ["unknown", "nan", "None", ""]), "", ct)
            if (ct != "").sum() == 0:
                ct = None

        counts = {g: int(pos[g].sum()) for g in need_genes}
        trees = {g: cKDTree(xy[pos[g]]) for g in need_genes if counts[g] >= MIN_CELLS}
        rng = np.random.default_rng(SEED)

        work, rows = {}, []
        for ga, gb, cls, dec in onpanel:
            na, nb = counts[ga], counts[gb]
            # prev_a / prev_b / prev_floor on EVERY row, measured or not: MIN_CELLS=40 is a
            # 7.08% prevalence floor on the smallest measurable section (565 finite units) and
            # 0.00124% on the largest (3,218,210), a 5,696x spread across the 1,529 sections
            # that clear the 500-coordinate minimum, so an "absent" is only readable against
            # the floor that produced it. prev_b_pool is the prevalence the null actually sees.
            base = {"gene_a": ga, "gene_b": gb, "classification": cls, "is_decoy": dec,
                    "n_a": na, "n_b": nb, "prev_a": na / n, "prev_b": nb / n,
                    "prev_floor": MIN_CELLS / n,
                    "prev_b_pool": nb / n_ret if n_ret else np.nan}
            # a panel gene that NO unit expresses is measured and absent; a panel gene with
            # 1-39 positive units is not measured. Two different facts: in the 40-section pilot
            # 4,352 of the 23,882 below_min_cells rows (18.2% of them, 8.6% of all 50,828 rows)
            # are the first kind, and one status collapses them into a single number.
            if na == 0 or nb == 0:
                rows.append({**base, "status": "on_panel_zero_detected"})
                continue
            if na < MIN_CELLS or nb < MIN_CELLS:
                rows.append({**base, "status": "below_min_cells"})
                continue
            both = int((pos[ga] & pos[gb]).sum())
            union = na + nb - both
            base.update({"n_both": both, "coex": both / union if union else np.nan,
                         "frac_same_cell": both / na})
            # the gate is applied to the POOL prevalence, because the pool is what the null
            # draws from: on the 72.06%-empty section nb/n cannot reach 0.40 even when every
            # retained unit is B-positive, which is precisely the dead estimator the decoy
            # calibration blocks. Costs 2 of 26,146 pilot rows (0.008%), both at prev_b
            # 0.395-0.400; prev_b (over all units) is still written for the band table.
            if base["prev_b_pool"] >= PREV_BLOCK:
                rows.append({**base, "status": "prevalence_blocked"})
                continue
            work.setdefault(nb, []).append((ga, gb, base))

        for nb, items in work.items():
            # drawn from `pool`, not from range(n): a positive unit always has >=1 transcript
            # so it is never an undetected unit, hence nb <= n_ret and the draw is always
            # possible. The reference this defines is "nb positions among the transcript-
            # bearing units", recorded per section as n_units_retained.
            draws = [rng.choice(pool, nb, replace=False) for _ in range(N_PERM)]
            null_trees = [cKDTree(xy[d]) for d in draws]
            null_member = [np.zeros(n, dtype=bool) for _ in draws]
            for m, d in zip(null_member, draws):
                m[d] = True
            for ga, gb, base in items:
                sel = pos[ga]
                xa = xy[sel]
                d2 = trees[gb].query(xa, k=2, workers=1)
                nearest = d2[0][:, 0]
                # an A+ unit that is also B+ is its own nearest neighbour; the self-excluded arm
                # takes its second neighbour instead, and the null arm uses the same rule
                self_hit = pos[gb][sel]
                noself = np.where(self_hit, d2[0][:, 1], d2[0][:, 0])
                obs = float(np.median(nearest))
                obs_ns = float(np.median(noself))
                nv, nv_ns = [], []
                for t, memb in zip(null_trees, null_member):
                    # k=1 for every A+ unit, and k=2 ONLY for the handful that landed in this
                    # draw and would otherwise find themselves. Querying k=2 for all of them
                    # doubles the dominant cost of the whole run for a correction that touches
                    # an expected n_a * n_b / n units.
                    q1 = t.query(xa, k=1, workers=1)[0]
                    nv.append(np.median(q1))
                    hit = memb[sel]
                    if hit.any():
                        q1 = q1.copy()
                        q1[hit] = t.query(xa[hit], k=2, workers=1)[0][:, 1]
                    nv_ns.append(np.median(q1))
                null = float(np.median(nv))
                null_ns = float(np.median(nv_ns))
                row = {**base, "status": "measured",
                       "obs_um": obs, "null_um": null,
                       "ratio": obs / null if null > 0 else np.nan,
                       # null_um == 0 is the ONLY source of a NaN ratio and it must carry a
                       # reason, because a NaN that .median() skips reads as "measured and
                       # nothing found": the pre-gate bench table lost 2.08% of measured rows
                       # that way, and they were systematically the closest-together ones (NaN
                       # rate 0.00-10.40% by tissue), so the loss biases the between-organ
                       # medians apart. 0 of 26,146 pilot rows trip it now, because PREV_BLOCK
                       # already removes the abundance route; what remains is coincident
                       # coordinates (0.94% of units share an exact xy on one MERFISH section),
                       # so this column is a standing guard, not a 2.08% correction.
                       "null_degenerate": null == 0,
                       "obs_um_noself": obs_ns, "null_um_noself": null_ns,
                       "ratio_noself": obs_ns / null_ns if null_ns > 0 else np.nan,
                       "null_degenerate_noself": null_ns == 0,
                       # flagged on the pool prevalence for the same reason as the block above;
                       # 1,208 -> 1,219 flagged rows on the pilot
                       "prev_flagged": base["prev_b_pool"] >= PREV_FLAG}
                if base["frac_same_cell"] > 0.5:
                    row["status"] = "same_cell_dominated"
                if ct is not None:
                    bidx = np.flatnonzero(pos[gb])
                    row.update(celltype_cols(ct, sel, pos[gb], bidx[d2[1][:, 0]]))
                rows.append(row)

        df = pd.DataFrame(rows)
        df["path"] = path
        df["gene_src"] = gene_src
        df["n_cells_measured"] = n
        df["n_units_zero"] = n_zero
        df["n_units_retained"] = n_ret
        df["diam_um_retained"] = diam_ret
        df["n_perm"] = N_PERM
        for c in ("null_degenerate", "null_degenerate_noself"):
            # True / False / not-measured are three facts, so these are nullable booleans and
            # never floats that a mean could average a missing row into.
            df[c] = (df[c].astype("boolean") if c in df.columns
                     else pd.Series(pd.NA, index=df.index, dtype="boolean"))
        # --- in-section columns: both need every row of THIS section, so they are done here ---
        df = add_decoy_baseline(df)
        df = add_coex_residual(df)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_shard(df, out)
        return {"path": path, "status": "ok", "n_onpanel": len(onpanel), "n_rows": len(df),
                "n_measured": int(df.status.isin(["measured", "same_cell_dominated"]).sum()),
                # every non-measured state counted separately, so a resumed or killed run can
                # still be reconciled against sections.csv from the log alone
                "n_zero_detected": int((df.status == "on_panel_zero_detected").sum()),
                "n_below_min_cells": int((df.status == "below_min_cells").sum()),
                "n_prevalence_blocked": int((df.status == "prevalence_blocked").sum()),
                "n_same_cell_dominated": int((df.status == "same_cell_dominated").sum()),
                "n_null_degenerate": int(df.null_degenerate.fillna(False).sum()),
                "n_cells_measured": n, "n_units_zero": n_zero, "n_units_retained": n_ret,
                "diam_um_retained": diam_ret,
                "n_distinct_nb": len(work), "gene_src": gene_src, "t": time.time() - t0}
    except Exception:                                # noqa: BLE001 - recorded, run continues
        return {"path": path, "status": "ERROR", "err": traceback.format_exc()[-400:],
                "t": time.time() - t0}


def celltype_cols(ct, sel_a, pos_b, nearest_b_global) -> dict:
    """Modal cell type of each positive set, its entropy, and the commonest A->nearest-B link."""
    def mode_entropy(labels):
        lab = labels[labels != ""]
        frac_ann = len(lab) / max(len(labels), 1)
        if len(lab) == 0:
            return "not_annotated", np.nan, frac_ann, np.nan
        vals, cnt = np.unique(lab, return_counts=True)
        p = cnt / cnt.sum()
        H = float(-(p * np.log(p)).sum())
        purity = float(p.max())
        # below half annotated, the mode is a guess about the unlabelled majority
        return (vals[cnt.argmax()] if frac_ann >= 0.5 else "not_annotated"), H, frac_ann, purity

    a_lab, b_lab = ct[sel_a], ct[pos_b]
    ct_a, Ha, fa, pa = mode_entropy(a_lab)
    ct_b, Hb, fb, pb = mode_entropy(b_lab)
    link = ""
    tgt = ct[nearest_b_global]
    keep = (a_lab != "") & (tgt != "")
    if keep.sum():
        combo = np.char.add(np.char.add(a_lab[keep].astype(str), " -> "), tgt[keep].astype(str))
        vals, cnt = np.unique(combo, return_counts=True)
        link = str(vals[cnt.argmax()])
    return {"ct_a": ct_a, "ct_b": ct_b, "ct_a_H": Ha, "ct_b_H": Hb,
            "ct_a_frac_ann": fa, "ct_b_frac_ann": fb,
            "ct_a_purity": pa, "ct_b_purity": pb, "ct_link_top": link}


def add_decoy_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """vs_decoy: ratio minus this section's own decoy median. NA, with a reason, below 20 decoys.

    The decoy median is formed from the SAME shared null draws as the annotated rows, so the
    Monte-Carlo component is common to both and cancels in the difference.
    """
    m = df.status.isin(["measured", "same_cell_dominated"])
    dec = df[m & df.is_decoy]
    nd = len(dec)
    df["n_decoys_in_baseline"] = nd
    if nd >= 20:
        base = float(dec.ratio.median())
        df["sec_decoy_median_ratio"] = base
        df["vs_decoy"] = df.ratio - base
        df["vs_decoy_reason"] = ""
    else:
        df["sec_decoy_median_ratio"] = np.nan
        df["vs_decoy"] = np.nan
        df["vs_decoy_reason"] = "decoy baseline below floor (%d < 20 measured decoys)" % nd
    return df


def add_coex_residual(df: pd.DataFrame) -> pd.DataFrame:
    """ratio_res: within-section rank residual of ratio on co-expression.

    An AUDIT column, never a replacement for `ratio`. Same-cell co-expression dominates the
    estimator (Spearman(coex, ratio) = -0.329, negative in 59 of 60 pilot sections), so for a
    signalling pair it is a confound worth removing -- but for an adhesion pair the two partners
    being in contact IS the biology, co-expression is a mediator, and residualising on it deletes
    the signal. Both columns ship so a reader can see which way the answer moves.
    """
    # A SECTION WITH ZERO MEASURED ROWS IS A RESULT, NOT A CRASH. `ratio` and `coex` are written
    # only on rows that clear the 40-cell floor, so on a section where every pair is
    # on_panel_zero_detected / below_min_cells / prevalence_blocked the columns do not exist and
    # the mask below raised AttributeError: 'DataFrame' object has no attribute 'ratio'. The
    # worker's `except Exception` turned that into status="ERROR" and NO shard -- and
    # 05_catalogue.py reads shards (05:93-95), so the section vanished from the catalogue with no
    # assert anywhere to catch it. Reproduced on the live corpus: 2 of the first 710 sections
    # died exactly here (measure_full.log), i.e. ~4 of 1,534 lost silently.
    if "ratio" not in df.columns or "coex" not in df.columns:
        df["ratio_res"] = np.nan                    # same NaN the <30-row case already writes
        return df
    m = df.status.isin(["measured", "same_cell_dominated"]) & df.ratio.notna() & df.coex.notna()
    df["ratio_res"] = np.nan
    if m.sum() >= 30:
        x = df.loc[m, "coex"].rank().to_numpy()
        y = df.loc[m, "ratio"].rank().to_numpy()
        x = x - x.mean()
        if (x ** 2).sum() > 0:
            beta = (x * (y - y.mean())).sum() / (x ** 2).sum()
            df.loc[m, "ratio_res"] = (y - y.mean()) - beta * x
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="random subset, for timing")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--force", action="store_true", help="recompute shards that already exist")
    args = ap.parse_args()

    # PREFLIGHT, BEFORE ANY WORKER EXISTS. The worker imports anndata itself (inside measure(),
    # so the module is not pickled) and its `except Exception` turns an ImportError into one
    # status="ERROR" row per section. Reproduced: the structmod env has no anndata, so a
    # wrong-interpreter run of this script writes 1,534 ERROR rows and exits 0 -- a corpus that
    # reads as measured-and-absent everywhere. A missing module must fail at second one.
    import importlib.metadata
    import anndata                                   # noqa: F401 - fail here, not in 1,534 workers
    import scipy.sparse                              # noqa: F401
    import scipy.spatial                             # noqa: F401
    import pyarrow.parquet as pq                      # shard writer AND the resume check below
    # the worker's fourth import, and the only one that is not pip-installed: score.py lives
    # beside this file's parent and is reached by a sys.path.insert inside measure(). A broken or
    # moved score.py is the same 1,534-ERROR-rows-and-exit-0 failure as a missing anndata, so it
    # is loaded here too. Costs 0.34 s; lr_atlas holds 4 modules and shadows no stdlib name.
    sys.path.insert(0, str(ROOT / "lr_atlas"))
    from score import to_symbols                     # noqa: F401
    print("anndata %s | scipy %s | pandas %s | numpy %s | pyarrow %s"
          % (importlib.metadata.version("anndata"), importlib.metadata.version("scipy"),
             pd.__version__, np.__version__, importlib.metadata.version("pyarrow")), flush=True)

    sec = pd.read_csv(OUT / "sections.csv", low_memory=False)
    pan = pd.read_parquet(OUT / "panel.parquet")
    sec = sec.merge(pan[["path", "genes", "n_universe_genes", "ann_onpanel", "dec_onpanel"]],
                    on="path")
    uni = pd.read_csv(ROOT / "lr_atlas/pair_universe.csv")
    pairs = [(r.gene_a, r.gene_b,
              r.classification if isinstance(r.classification, str) else None,
              r.directionality == "decoy") for r in uni.itertuples()]
    print("%d sections x %d pairs (%d annotated, %d decoy)"
          % (len(sec), len(pairs), sum(1 for p in pairs if not p[3]),
             sum(1 for p in pairs if p[3])))

    if args.limit:
        sec = sec.sample(args.limit, random_state=3)
        print("TIMING RUN on %d random sections" % len(sec))
    # A SHARD COUNTS AS DONE ONLY IF ITS SCHEMA IS THIS CODE'S. `.exists()` alone is not a
    # completeness test: measured on this directory, 685 of 685 rows_full shards on disk were
    # written by a run that started at 15:46, before the Step 0 patches landed at 16:40. They
    # carry 35 columns and none of prev_floor / prev_b_pool / null_degenerate /
    # n_units_retained / diam_um_retained, and their null_um was drawn from the all-unit pool
    # rather than the transcript-bearing one. Resuming on `.exists()` would have skipped all
    # 685 and shipped a corpus that is 45% old schema and 55% new, with no error anywhere --
    # which is the one failure this file's status machinery cannot report, because the stale
    # rows look measured. Reading the parquet footer of 688 shards costs 0.12 s, so the check
    # is free. A column added later only needs adding to REQUIRED.
    REQUIRED = ("prev_a", "prev_b", "prev_floor", "prev_b_pool", "null_degenerate",
                "n_units_zero", "n_units_retained", "diam_um_retained")
    n_stale, n_empty, n_bad = 0, 0, 0

    def shard_is_current(p: str) -> bool:
        nonlocal n_stale, n_empty, n_bad
        f = shard_path(p, args.tag)
        if not f.exists():
            return False
        try:
            cols = set(pq.read_schema(f).names)
        except Exception as e:           # truncated or unreadable: recompute, and name it
            print("  unreadable shard, recomputing (%s): %s" % (type(e).__name__, f.name))
            n_bad += 1
            return False
        if not cols:
            n_empty += 1                 # a no_onpanel_pairs section writes a 0-column frame
            return True
        miss = [c for c in REQUIRED if c not in cols]
        if miss:
            n_stale += 1
            return False
        return True

    if args.force:
        todo = sec
        print("--force: recomputing all %d sections" % len(todo))
    else:
        todo = sec[[not shard_is_current(p) for p in sec.path]]
        print("%d shards already present and current, %d to compute "
              "(%d stale schema, %d unreadable, %d accepted as empty/no-onpanel)"
              % (len(sec) - len(todo), len(todo), n_stale, n_bad, n_empty))
        if n_stale:
            print("  NOTE: %d existing shards predate this code and are being recomputed. The "
                  "rest of rows_%s/ is NOT checked for schema agreement past REQUIRED, so after "
                  "a pair_universe.csv or panel.parquet change use --force or wipe the directory."
                  % (n_stale, args.tag))
    if len(todo) == 0:
        return

    # LONGEST PREDICTED SECTION FIRST. Fitted on the 40-section pilot,
    # log t = -10.394 + 0.925 log n_units + 0.589 log n_onpanel (R^2 0.833, x1.252 calibration).
    # An ORDERING KEY only -- never quoted as a cost. Submitting in table order risks the
    # single slowest section (predicted 1.3-2.0 h, CosMx 1,852,946 units x 7,693 pairs) starting
    # near the end, where it alone becomes the run's wall clock.
    todo = todo.copy()
    todo["pred_s"] = 1.252 * np.exp(
        -10.394 + 0.925 * np.log(todo.n_units.clip(lower=1))
        + 0.589 * np.log((todo.ann_onpanel + todo.dec_onpanel).clip(lower=1)))
    todo = todo.sort_values("pred_s", ascending=False)
    print("submitting longest-first: pred_s max %.0f s, %d sections above 600 s, median %.0f s"
          % (todo.pred_s.max(), int((todo.pred_s > 600).sum()), todo.pred_s.median()))

    # ONE JSON LINE PER SECTION, FLUSHED AS IT FINISHES. The CSV at the end of this function is
    # written only once the pool has drained, so a killed run loses every status row and a
    # resumed run's CSV covers only the resumed subset -- while the shards it did write stay on
    # disk and are skipped. Appended, never truncated, and the CSV below is rebuilt from it so
    # the union survives a resume. NOT YET CONSUMED: 05_catalogue.py reads sections.csv,
    # 02_organ_rollup.csv, pair_universe.csv and the shards only (grepped: no measure_log
    # reference anywhere in it), so the reconciliation plan check #5 asks for -- assert
    # set(sections.path) == set(paths with a status row) -- is still unowned. Until it lands,
    # the "NO STATUS ROW" print at the end of this function is the only thing that reports a
    # section which produced neither a shard nor a status.
    jsonl = OUT / ("measure_log_%s.jsonl" % args.tag)
    log, t0 = [], time.time()
    with jsonl.open("a") as jf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(measure, r.path, r.genes, pairs, args.tag): r.path
                for r in todo.itertuples()}
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            log.append(rec)
            jf.write(json.dumps(rec, default=str) + "\n")
            jf.flush()
            if rec["status"] == "ERROR":
                print("  ERROR %s\n%s" % (rec["path"], rec["err"]), flush=True)
            if i % 25 == 0 or i == len(futs):
                done = pd.DataFrame(log)
                print("  %d/%d  wall %.1f min  median %.1f s/section  rows so far %s"
                      % (i, len(futs), (time.time() - t0) / 60, done.t.median(),
                         f"{int(done.get('n_rows', pd.Series([0])).fillna(0).sum()):,}"),
                      flush=True)
    # THE CSV IS THE UNION OF EVERY RUN UNDER THIS TAG, NOT THIS RUN'S SUBSET. It is overwritten
    # each time, so building it from `log` alone meant a resumed run's CSV covered only the
    # sections it recomputed and the first run's status rows were destroyed -- the other half of
    # the defect the jsonl exists to fix. Rebuilt from the appended jsonl, last record per path
    # winning, so core-hours and the status counts below are the whole corpus.
    lg = pd.DataFrame([json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()])
    lg = lg.drop_duplicates(subset="path", keep="last").reset_index(drop=True)
    lg.to_csv(OUT / ("measure_log_%s.csv" % args.tag), index=False)
    print("\n%d status rows this run, %d distinct sections in measure_log_%s.jsonl"
          % (len(log), len(lg), args.tag))
    print("status:", lg.status.value_counts().to_dict())
    # a section with no status row at all produced neither a measurement nor a reason, which is
    # the one outcome nothing downstream can see: 05 reads shards, so it is simply absent
    nostat = sorted(set(sec.path) - set(lg.path))
    if nostat:
        print("NO STATUS ROW for %d of %d sections -- these carry a shard from a pre-jsonl run, "
              "or the run was killed before they finished. Neither measured nor explained:"
              % (len(nostat), len(sec)))
        for p in nostat[:20]:
            print("   %s" % Path(p).name)
        if len(nostat) > 20:
            print("   ... and %d more" % (len(nostat) - 20))
    good = lg[lg.status == "ok"]
    if len(good):
        print("per-section seconds: median %.1f  mean %.1f  p90 %.1f  max %.1f"
              % (good.t.median(), good.t.mean(), good.t.quantile(0.9), good.t.max()))
        print("total core-hours %.2f, wall %.1f min on %d workers"
              % (lg.t.sum() / 3600, (time.time() - t0) / 60, args.workers))
        print("rows %s, measured %s" % (f"{int(good.n_rows.sum()):,}",
                                        f"{int(good.n_measured.sum()):,}"))
        # the keep chain, never one pooled rate: four row states with their own counts, so
        # "the panel lacks the gene", "no unit expresses it", "too few positive units" and
        # "measured" stay four facts. Per-technology and per-size-bin breakdown is 05's job.
        print("row states: on_panel %s -> zero_detected %s | below_min_cells %s | "
              "prevalence_blocked %s | measured %s (of which same_cell_dominated %s, "
              "null_degenerate %s)"
              % tuple(f"{int(good[c].sum()):,}" for c in
                      ("n_onpanel", "n_zero_detected", "n_below_min_cells",
                       "n_prevalence_blocked", "n_measured", "n_same_cell_dominated",
                       "n_null_degenerate")))
        print("units: %s retained, %s zero-detection dropped from the null pool and the "
              "spacing (%.2f%%), %d of %d sections affected"
              % (f"{int(good.n_units_retained.sum()):,}", f"{int(good.n_units_zero.sum()):,}",
                 100 * good.n_units_zero.sum() / max(good.n_cells_measured.sum(), 1),
                 int((good.n_units_zero > 0).sum()), len(good)))
    gated = lg[lg.status.isin(["matrix_scaled_positivity_undefined",
                               "matrix_dense_positivity_undefined", "too_few_coords",
                               "no_onpanel_pairs", "ERROR"])]
    if len(gated):
        # never a silent absence: every section that produced no measurement is named here and
        # carries its own status line in measure_log_<tag>.jsonl
        print("\nnot measured (%d sections): %s" % (len(gated),
                                                    gated.status.value_counts().to_dict()))
        for r in gated.itertuples():
            print("  %-42s %s" % (r.status, Path(r.path).name))


if __name__ == "__main__":
    sys.exit(main())
