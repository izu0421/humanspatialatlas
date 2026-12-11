"""Representative sections for the public LR catalogue page (run AFTER 10c_moran_payload.py).

The catalogue reports, for every pair, a distance and a SpatialDM z pooled over hundreds of
sections. This stage ships one picture of what those numbers summarise: for each organ, one
cell-resolution section and one spot section, stored so the page can draw the cells that express
gene A and the cells that express gene B for any pair, fetching two genes at a time.

Selection (stated on the page, so keep the two in step)
  cell   among the organ's measured cell-resolution sections (04_measure status ok), the one with
         the most measured pairs; a healthy section is preferred when it measures at least 90% as
         many pairs as the best one. Ties go to the larger section.
  spot   among the organ's Visium sections in the deduplicated ledger, the one with the most
         catalogue genes detected (finite Moran's I); if the organ has no Visium section, any
         other spot technology by the same rule.

Payload, under hsa/lr_catalogue/sections/
  index.json     the gene list, the selection rule, and one record per section
  <id>.json      byte offsets of every gene in <id>.bin, and this section's own numbers per pair
                 (cells: n_a, n_b, n_both, obs_um, null_um, ratio, vs_decoy; spots: z, z_norm)
  <id>.bin       [coordinates: uint16 x,y interleaved][one block per gene]
                 A gene block is the set of drawn units where the gene has a non-zero count, as a
                 bitmap (enc 0, bit i = unit i, least significant bit first) or as sorted uint16
                 unit indices (enc 1), whichever is smaller. The page reads blocks with HTTP Range
                 requests, so a click costs the coordinates plus two blocks.

At most MAX_UNITS units are drawn per section, a seeded uniform sample without replacement, in
random order. Counts quoted beside the picture (n_full) are over the WHOLE section.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

LR = Path(__file__).resolve().parents[1]
HSA = LR.parent / "hsa"
OUT = HSA / "lr_catalogue" / "sections"
MAX_UNITS = 15_000
SEED = 0
HEALTHY_WITHIN = 0.90
RULE = ("cell: the organ's measured cell-resolution section with the most measured pairs, "
        "preferring a healthy section when it measures at least 90% as many; "
        "spot: the organ's Visium section with the most catalogue genes detected. "
        f"At most {MAX_UNITS:,} units are drawn per section, sampled uniformly at random.")


def _load(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def catalogue_genes() -> list[str]:
    p = pd.read_csv(HSA / "lr_catalogue" / "tables" / "pairs.csv", usecols=["hsa_gene_a", "hsa_gene_b"])
    return sorted(set(p.hsa_gene_a.dropna().astype(str)) | set(p.hsa_gene_b.dropna().astype(str)))


def choose() -> pd.DataFrame:
    """One cell and one spot section per organ."""
    sec = pd.read_csv(LR / "cpdb" / "sections.csv", low_memory=False)
    roll = pd.read_csv(LR / "cpdb" / "02_organ_rollup.csv")
    sec = sec.merge(roll[["uberon", "organ"]], on="uberon", how="left")
    log = pd.read_csv(LR / "cpdb" / "measure_log_full.csv")
    sec = sec.merge(log[["path", "status", "n_measured", "n_cells_measured"]], on="path", how="left")
    c = sec[(sec.stratum == "cell") & (sec.status == "ok") & sec.organ.ne("unresolved")].copy()
    c = c[[os.path.exists(p) for p in c.path]]
    picks = []
    for organ, g in c.groupby("organ"):
        best = g.n_measured.max()
        near = g[g.n_measured >= HEALTHY_WITHIN * best]
        healthy = near[near.disease_state.astype(str).eq("healthy")]
        pool = healthy if len(healthy) else g
        r = pool.sort_values(["n_measured", "n_cells_measured"], ascending=False).iloc[0]
        picks.append({"organ": organ, "kind": "cell", "path": r.path,
                      "tech": r.technology_resolved, "source": r.source, "accession": r.accession,
                      "sample": r.sample_id, "tissue": r.tissue, "disease": r.disease_state,
                      "n_measured": int(r.n_measured)})

    sdm = _load("sdm", "10b_spatialdm_payload.py")
    organ_of = sdm.section_organs()                              # stem -> organ, ledger only
    led = pd.read_csv(LR / "lr_sections_v3.csv", low_memory=False)
    led = led[led.include.astype(bool)].copy()
    led["organ"] = led.stem.map(organ_of)
    mor = pd.read_csv(LR / "moran_log.csv")
    mor = mor[mor.status == "ok"].drop_duplicates("name").set_index("name")
    led["n_finite"] = led.stem.map(mor.n_finite)
    man = pd.read_csv(HSA / "runs" / "sample_manifest.csv", low_memory=False,
                      usecols=["source", "accession", "sample_id", "disease_state", "tissue"])
    led = led.drop(columns=["tissue"]).merge(man, on=["source", "accession", "sample_id"], how="left")
    cell_tech = {"Xenium", "CosMx", "MERFISH", "Atera", "STARmap"}
    s = led[~led.technology_resolved.isin(cell_tech) & led.n_finite.notna() & led.organ.ne("unresolved")
            & ~led.sample_id.astype(str).str.endswith("/cells")
            & ~led.h5ad_path.astype(str).str.contains("visium_hd_cells|segmented", regex=True)].copy()
    s = s[[os.path.exists(str(p)) for p in s.h5ad_path]]
    for organ, g in s.groupby("organ"):
        v = g[g.technology_resolved == "Visium"]
        pool = v if len(v) else g
        for _, r in pool.sort_values("n_finite", ascending=False).head(4).iterrows():   # 3 spares
            picks.append({"organ": organ, "kind": "spot", "path": r.h5ad_path,
                          "tech": r.technology_resolved, "source": r.source,
                          "accession": r.accession, "sample": r.sample_id, "tissue": r.tissue,
                          "disease": r.disease_state, "n_finite": int(r.n_finite), "stem": r.stem})
    out = pd.DataFrame(picks)
    # the specific diagnosis and the dataset URL, for the caption under the picture
    info = pd.read_csv(HSA / "runs" / "sample_manifest.csv", low_memory=False,
                       usecols=["source", "accession", "sample_id", "disease_level2", "url"])
    info = info.rename(columns={"sample_id": "sample", "disease_level2": "disease_name"})
    info = info.drop_duplicates(["source", "accession", "sample"])
    return out.merge(info, on=["source", "accession", "sample"], how="left")


def _pairs_cell(path: str) -> dict:
    meas = _load("measure", "04_measure.py")
    sh = meas.shard_path(path, "full")
    if not sh.exists():
        return {}
    d = pd.read_parquet(sh)
    d = d[~d.is_decoy.astype(bool)]
    out = {}
    r3 = lambda v, k=3: None if v is None or not np.isfinite(v) else round(float(v), k)
    i0 = lambda v: None if v is None or not np.isfinite(v) else int(v)
    for r in d.itertuples(index=False):
        homo = str(r.gene_a).upper() == str(r.gene_b).upper()
        obs, nul, ratio = ((r.obs_um_noself, r.null_um_noself, r.ratio_noself) if homo
                           else (r.obs_um, r.null_um, r.ratio))
        out[f"{r.gene_a}|{r.gene_b}"] = [i0(r.n_a), i0(r.n_b), i0(r.n_both), r3(obs, 1),
                                         r3(nul, 1), r3(ratio), r3(r.vs_decoy), str(r.status)]
    return out


def _pairs_spot(stem: str) -> dict:
    f = LR / "scores_v2" / f"{stem}.parquet"
    if not f.exists():
        return {}
    d = pd.read_parquet(f, columns=["gene_a", "gene_b", "label", "z"])
    d = d[np.isfinite(d.z)]
    dec = d[d.label == 0].z
    mu, sd = (float(dec.mean()), float(dec.std())) if len(dec) >= 20 else (np.nan, np.nan)
    a = d[d.label == 1]
    zn = (a.z - mu) / sd if sd and np.isfinite(sd) and sd > 0 else pd.Series(np.nan, index=a.index)
    return {f"{ga}|{gb}": [round(float(z), 3), None if not np.isfinite(n) else round(float(n), 3)]
            for ga, gb, z, n in zip(a.gene_a.astype(str), a.gene_b.astype(str), a.z, zn)}


def build_one(rec: dict, genes: list[str]) -> dict:
    t0 = time.time()
    sid = f"{rec['organ']}_{rec['kind']}"
    try:
        import anndata as ad
        import scipy.sparse as sp
        from scipy.spatial import cKDTree
        sys.path.insert(0, str(LR))
        from coord_scale import um_per_unit_path
        from score import to_symbols

        path = str(rec["path"])
        a = ad.read_h5ad(path)
        a, gene_src = to_symbols(a)
        xy = np.asarray(a.obsm["spatial"], dtype=float)[:, :2]
        finite = np.isfinite(xy).all(axis=1)
        if not finite.all():
            a, xy = a[finite].copy(), xy[finite]
        n_full = len(xy)
        if n_full < 500:
            return {"id": sid, "error": "too_few_units"}
        X = a.X
        if not sp.issparse(X):
            X = sp.csr_matrix(X)
        X = X.tocsr()
        if X.data.size and float(X.data.min()) < 0:
            return {"id": sid, "error": "matrix_scaled"}
        if X.nnz / float(X.shape[0] * X.shape[1]) > 0.98:
            return {"id": sid, "error": "matrix_dense"}

        # microns. Cells: the catalogue's own rule. Visium: the 100 um centre-to-centre pitch,
        # read off the full-section nearest-neighbour spacing. Other spot technologies: unknown.
        d2, _ = cKDTree(xy).query(xy[np.random.default_rng(SEED).choice(n_full, min(n_full, 50_000), replace=False)], k=2)
        nn = float(np.median(d2[:, 1]))
        if rec["kind"] == "cell":
            um, um_src = float(um_per_unit_path(path)), "coordinates are microns"
        elif rec["tech"] == "Visium" and nn > 0:
            um, um_src = 100.0 / nn, "Visium spot pitch taken as 100 um"
        else:
            um, um_src = None, "unknown"

        idx = {}
        for i, g in enumerate(a.var_names.astype(str)):
            idx.setdefault(g, i)
        have = [g for g in genes if g in idx]
        pos_full = np.bincount(X.indices[X.data > 0], minlength=X.shape[1])

        rng = np.random.default_rng(SEED)
        keep = rng.permutation(n_full)[:MAX_UNITS] if n_full > MAX_UNITS else rng.permutation(n_full)
        n = len(keep)
        Xs = X[keep][:, [idx[g] for g in have]].tocsc()
        sx = xy[keep]
        lo = sx.min(axis=0)
        span = float((sx.max(axis=0) - lo).max()) or 1.0
        q = np.round((sx - lo) / span * 65535).astype("<u2")

        blob = bytearray(q.tobytes())                           # x0,y0,x1,y1,...
        gdir = {}
        nbm = (n + 7) // 8
        for j, g in enumerate(have):
            s, e = Xs.indptr[j], Xs.indptr[j + 1]
            ii = np.sort(Xs.indices[s:e][Xs.data[s:e] > 0]).astype("<u2")
            nf = int(pos_full[idx[g]])
            if len(ii) == 0:
                gdir[g] = [0, 0, 1, 0, nf]
                continue
            if 2 * len(ii) <= nbm:
                enc, b = 1, ii.tobytes()
            else:
                m = np.zeros(nbm * 8, dtype=np.uint8)
                m[ii] = 1
                enc, b = 0, np.packbits(m, bitorder="little").tobytes()
            gdir[g] = [len(blob), len(b), enc, int(len(ii)), nf]
            blob += b

        pairs = _pairs_cell(path) if rec["kind"] == "cell" else _pairs_spot(rec.get("stem", ""))
        OUT.mkdir(parents=True, exist_ok=True)
        for name, data, mode in ((f"{sid}.bin", bytes(blob), "wb"),
                                 (f"{sid}.json", json.dumps({"id": sid, "n": n, "coords": [0, 4 * n],
                                                             "genes": gdir, "pairs": pairs},
                                                            separators=(",", ":")), "w")):
            tmp = OUT / (name + ".tmp")
            with open(tmp, mode) as fh:
                fh.write(data)
            os.replace(tmp, OUT / name)

        has = np.zeros(((len(genes) + 7) // 8) * 8, dtype=np.uint8)
        gi = {g: i for i, g in enumerate(genes)}
        for g in have:
            has[gi[g]] = 1
        ext = (sx.max(axis=0) - lo)
        clean = lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) or str(v) in ("nan", "None", "") else v
        return {"id": sid, "organ": rec["organ"], "kind": rec["kind"], "tech": rec["tech"],
                "source": clean(rec.get("source")), "accession": clean(rec.get("accession")),
                "sample": clean(rec.get("sample")), "tissue": clean(rec.get("tissue")),
                "disease": clean(rec.get("disease")), "disease_name": clean(rec.get("disease_name")),
                "url": clean(rec.get("url")), "n_units": int(n_full), "n_shown": int(n),
                "w": int(round(ext[0] / span * 65535)), "h": int(round(ext[1] / span * 65535)),
                "um_per_q": None if um is None else round(span * um / 65535, 5),
                "um_note": um_src, "nn_um": None if um is None else round(nn * um, 2),
                "n_genes": len(have), "n_pairs": len(pairs),
                "has": base64.b64encode(np.packbits(has, bitorder="little").tobytes()).decode(),
                "bytes": len(blob), "gene_src": gene_src,
                "md5": hashlib.md5(bytes(blob)).hexdigest()[:12], "secs": round(time.time() - t0, 1)}
    except Exception as e:                                       # noqa: BLE001
        return {"id": sid, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="", help="comma-separated section ids, for a partial rebuild")
    a = ap.parse_args()
    genes = catalogue_genes()
    picks = choose()
    print(f"{len(genes)} catalogue genes; candidates: {int((picks.kind == 'cell').sum())} cell, "
          f"{picks[picks.kind == 'spot'].organ.nunique()} organs with a spot section", flush=True)
    done, errors = {}, []
    # cells: one job per organ. spots: try the organ's candidates in order until one builds.
    jobs = [r for r in picks.to_dict("records") if r["kind"] == "cell"]
    spot_q = {o: g.to_dict("records") for o, g in picks[picks.kind == "spot"].groupby("organ")}
    jobs += [q.pop(0) for q in spot_q.values()]
    if a.only:
        want = set(a.only.split(","))
        jobs = [j for j in jobs if f"{j['organ']}_{j['kind']}" in want]
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(build_one, j, genes): j for j in jobs}
        while fut:
            for f in as_completed(list(fut)):
                j = fut.pop(f)
                r = f.result()
                if "error" in r:
                    errors.append((r["id"], r["error"]))
                    print(f"  FAIL {r['id']}: {r['error']}", flush=True)
                    nxt = spot_q.get(j["organ"]) if j["kind"] == "spot" else None
                    if nxt:
                        fut[ex.submit(build_one, nxt.pop(0), genes)] = j | {"retry": True}
                else:
                    done[r["id"]] = r
                    print(f"  ok   {r['id']:34s} {r['tech']:10s} {r['n_shown']:6d}/{r['n_units']:8d} units "
                          f"{r['n_genes']:5d} genes {r['bytes'] / 1e6:5.2f} MB  {r['secs']:.0f}s", flush=True)
                break
    if a.only and (OUT / "index.json").exists():                 # partial rebuild: keep the rest
        old = {s["id"]: s for s in json.loads((OUT / "index.json").read_text())["sections"]}
        old.update(done)
        done = old
    secs = [done[k] for k in sorted(done)]
    for s in secs:
        s.pop("secs", None)
    tmp = OUT / "index.json.tmp"
    tmp.write_text(json.dumps({"genes": genes, "max_units": MAX_UNITS, "rule": RULE, "sections": secs},
                              separators=(",", ":")))
    os.replace(tmp, OUT / "index.json")
    tot = sum(s["bytes"] for s in secs)
    print(f"{len(secs)} sections, {tot / 1e6:.1f} MB of .bin; organs with cell: "
          f"{sum(s['kind'] == 'cell' for s in secs)}, with spot: {sum(s['kind'] == 'spot' for s in secs)}; "
          f"{len(errors)} failures", flush=True)


if __name__ == "__main__":
    main()
