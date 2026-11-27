"""Per-sample abundance of the screen's hit genes, across the whole atlas.

The published abundance table (lr_atlas/abundance_long_v2.parquet) covers the
1,329 genes of the ligand-receptor pair universe, and six of the ten
construct-arm hit receptors are not among them: GPR45, GPR65, GPR4, GPR152,
MRGPRX2 and MRGPRF. So the hits cannot be placed in tissue from it.

This re-reads every standardised sample and records, for each target gene,
BOTH whether the sample's panel could measure it and, where it could, how much
there was. That distinction is the whole point. A 480-gene Xenium panel that
does not list GPR39 is silent about GPR39; treating its zero as absence would
invent a tissue restriction that is a property of the panel.

Writes one row per (sample, gene) with:
    measured   gene is in this sample's var_names
    mean_expr  mean of the stored X over all cells/spots (nan when not measured)
    det_rate   fraction of cells/spots with a non-zero count

Flushes every 50 samples to a temp file and renames, so a kill costs at most
50 samples of work.

Usage:
    micromamba run -n hsa python -I manuscript/hits_expression/extract_hit_genes.py
"""
from __future__ import annotations

import glob
import json
import multiprocessing as mp
import logging
import os
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("hit-genes")
ROOT = Path("/data/yzy21/yy/space_agent")
SM = ROOT / "structural_modelling" / "results"
OUT = ROOT / "manuscript" / "hits_expression"
STD = ROOT / "hsa" / "standardised"
FLUSH = 50


def target_genes() -> pd.DataFrame:
    """Every gene in a current hit pair, with which arm it came from."""
    rows = []
    cv = pd.read_csv(SM / "confirm_verdicts.csv")
    for r in cv[cv.verdict == "CONFIRMED"].itertuples():
        rows += [{"gene": r.receptor, "role": "receptor", "arm": "construct",
                  "pair": f"{r.receptor}+{r.partner}"},
                 {"gene": r.partner, "role": "partner", "arm": "construct",
                  "pair": f"{r.receptor}+{r.partner}"}]
    sl = pd.read_csv(SM / "v2_shortlist.csv")
    for r in sl[sl.status.eq("CLEAN")].itertuples():
        rows += [{"gene": r.receptor, "role": "receptor", "arm": "screen",
                  "pair": f"{r.receptor}+{r.partner}"},
                 {"gene": r.partner, "role": "partner", "arm": "screen",
                  "pair": f"{r.receptor}+{r.partner}"}]
    return pd.DataFrame(rows)


def one(f: str) -> list[dict]:
    """Every target gene's abundance in one sample, or the error that stopped it."""
    sid = Path(f).stem
    out: list[dict] = []
    try:
        a = ad.read_h5ad(f, backed="r")
    except Exception as e:                                       # noqa: BLE001
        return [{"sample": sid, "gene": None, "measured": False, "mean_expr": np.nan,
                 "det_rate": np.nan, "n_obs": 0, "n_vars": 0, "error": str(e)[:120]}]
    try:
        vn = a.var_names
        have = [g for g in GENES if g in vn]
        n_obs, n_vars = int(a.n_obs), int(a.n_vars)
        if have and n_obs:
            idx = np.array([vn.get_loc(g) for g in have])
            order = np.argsort(idx)
            X = a.X[:, idx[order]]
            X = X.toarray() if sp.issparse(X) else np.asarray(X)
            mean, det = X.mean(axis=0), (X > 0).mean(axis=0)
            back = np.argsort(order)
            for g, m, d in zip(have, mean[back], det[back]):
                out.append({"sample": sid, "gene": g, "measured": True,
                            "mean_expr": float(m), "det_rate": float(d),
                            "n_obs": n_obs, "n_vars": n_vars, "error": None})
        for g in GENES:
            if g not in have:
                out.append({"sample": sid, "gene": g, "measured": False,
                            "mean_expr": np.nan, "det_rate": np.nan,
                            "n_obs": n_obs, "n_vars": n_vars, "error": None})
    except Exception as e:                                       # noqa: BLE001
        out = [{"sample": sid, "gene": None, "measured": False, "mean_expr": np.nan,
                "det_rate": np.nan, "n_obs": 0, "n_vars": 0, "error": str(e)[:120]}]
    finally:
        try:
            a.file.close()
        except Exception:                                        # noqa: BLE001
            pass
    return out


GENES: list[str] = []
WORKERS = 3


def main() -> int:
    pairs = target_genes()
    pairs.to_csv(OUT / "hit_pairs.csv", index=False)
    global GENES
    genes = sorted(pairs.gene.unique())
    GENES = genes
    log.info("%d hit pairs over %d distinct genes", pairs.pair.nunique(), len(genes))

    files = sorted(glob.glob(str(STD / "*.h5ad")), key=os.path.getsize)
    log.info("%d standardised samples", len(files))

    done = set()
    part = OUT / "hit_abundance.parquet"
    rows: list[dict] = []
    if part.exists():
        prev = pd.read_parquet(part)
        done = set(prev["sample"].unique())
        rows = prev.to_dict("records")
        log.info("resuming: %d samples already done", len(done))

    t0 = time.time()
    n_new = 0
    todo = [f for f in files if Path(f).stem not in done]
    log.info("%d samples to do, %d workers", len(todo), WORKERS)
    with mp.Pool(WORKERS) as pool:
        for got in pool.imap_unordered(one, todo, chunksize=4):
            rows.extend(got)
            n_new += 1
            if n_new % FLUSH == 0:
                tmp = part.with_suffix(".parquet.tmp")
                pd.DataFrame(rows).to_parquet(tmp, index=False)
                os.replace(tmp, part)
                rate = (time.time() - t0) / n_new
                log.info("%d/%d done, %.2f s/sample, ~%.0f min left",
                         n_new, len(todo), rate, rate * (len(todo) - n_new) / 60)
                sys.stdout.flush()

    tmp = part.with_suffix(".parquet.tmp")
    d = pd.DataFrame(rows)
    d.to_parquet(tmp, index=False)
    os.replace(tmp, part)
    ok = d[d.measured]
    log.info("DONE %d samples, %d rows, %d (sample,gene) pairs measurable",
             d["sample"].nunique(), len(d), len(ok))
    log.info("per-gene measurable sample counts, lowest first:")
    cnt = ok.groupby("gene").size().sort_values()
    for g, n in list(cnt.items())[:8]:
        log.info("   %-10s %5d", g, n)
    (OUT / "extract_summary.json").write_text(json.dumps(
        {"n_samples": int(d["sample"].nunique()), "n_rows": int(len(d)),
         "n_measurable": int(len(ok)), "n_errors": int(d.error.notna().sum()),
         "genes": genes}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
