"""Which sections the CellPhoneDB distance catalogue is measured on, and why each one is in.

Everything downstream joins on `path`, so this file is the single place the corpus is defined.
Four screens, in this order, each with its count printed and its removals written out:

  1. lr_ready filter        technology in the cell/bead set, verdict ready|usable_with_care,
                            coord_unit == microns.
  2. on disk                a path in a ledger is not a file. The ledger is ~2 months old and the
                            corpus is still growing, so this asserts a FRACTION missing, never a
                            fixed count -- a hard `len == N` would fail on the next ingest.
  3. content fingerprint    md5 of rounded obsm/spatial plus md5 of the first 200k X/data values.
                            THE SCREEN THAT MATTERS MOST. Byte-identical sections are deposited
                            under several accessions, 28 fingerprint groups carry CONFLICTING
                            tissue labels, and one section (GSE335761) is deposited 20 times under
                            one tissue -- without this screen that tissue looks like n=20 and
                            clears every study floor on its own.
  4. geometry               full-data nearest-neighbour spacing. `lr_ready.nn_spacing` is a
                            20,000-point SUBSAMPLE and cannot be used: it reports 2.4-9.5 um on
                            sections whose full-data median is 0.08-2.1 um (collapsed z-planes,
                            merged duplicate frames), and 39.3 um on a 6.5M-unit pooled atlas
                            whose real spacing is 2.35 um. Reject on frac_nn_lt1um > 0.05; that
                            threshold separates with a 2x margin on the real corpus.

A fifth flag, `pooled_frame`, is recorded but does NOT remove a section here: several physically
separate pieces side by side in one coordinate frame have clean local spacing and pass screen 4,
yet a nearest-partner distance on them crosses samples. It is measured by labelling connected
components of a 5 x nn_full grid, and acted on in 05_residual_checks.py where the per-sample
alternatives from the same accession can be preferred.

Groupings written here so no later script re-derives them:

  study_id   accessions unioned when they share a content fingerprint, with all HuBMAP accessions
             collapsed to one consortium id. Sections from one study are pseudoreplicates and 49
             of 51 duplicate groups span accessions, so an accession is NOT a study.
  study_key  THE grouping unit every downstream group-by, sign test and permutation must use:
             sample_manifest.publication where present (918 of 1,534 rows), else study_id.
             A content fingerprint cannot see that two accessions are one publication, so study_id
             reports 84 study units in the bead stratum where there are 9, and 48 in bead kidney
             where there are 4 -- 116 sections of one consortium protocol read as 48 independent
             replicates. On the cell stratum it is a labelling fix only, 229 -> 228.
  stratum    cell or bead. A Slide-seq bead is ~10 um and holds 1-2 cells, so a bead-to-bead
             distance is not a cell-to-cell distance. Never pooled.
  uberon     sample_manifest.tissue_ontology_term_id, the de-aliaser: one canonical label per
             term where tissue_raw has skin_of_body / zone_of_skin / dermis for one thing.
  organ      a checked-in uberon -> organ table (02_organ_rollup.csv), reviewed by hand, never a
             regex: a `cortex` regex pulls cortex_of_kidney into brain and `caudate` pulls
             caudate_lobe_of_liver. celltype_counts.organ is unusable for this -- measured, it
             maps synovial_membrane to "blood" for 51 sections and oropharynx to "lymph node".
             NOT a column of sections.csv: every consumer merges that table itself (05:79, 06:61,
             07:102, 08:85), and a column of that name makes each of those merges organ_x/organ_y
             and then a KeyError. It is mapped here only for the per-organ counts printed below.

Per-section facts also persisted here (patch 0.7) so that NO later script reopens an h5ad to learn
them: has_cell_type, n_cells_annotated, frac_cells_annotated, frac_cells_ct_sentinel, x_layout,
x_min, x_max, x_scanned_frac, density, frac_integral, n_units_zero, diam_status. They come out of
the same single h5py pass as the fingerprint and the geometry: measured 6.3 s over all 1,534 kept
sections at 24 workers.

    /data/yzy21/micromamba/envs/hsa/bin/python -I cpdb/01_sections.py
"""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, "/data/yzy21/yy/space_agent/lr_atlas")
from coord_scale import um_per_unit  # noqa: E402  one scale rule, shared with 04_measure.py

ROOT = Path("/data/yzy21/yy/space_agent")
OUT = ROOT / "lr_atlas" / "cpdb"
TECH = {"Xenium", "CosMx", "MERFISH", "STARmap", "Atera", "Slide-seq", "Visium HD"}
# Visium HD enters ONLY as segmented cells (added 2026-12-10): 10x Space Ranger segmented_outputs
# (`<capture>/segmented_cells`, already in um) and bin2cell objects in hsa/visium_hd_cells/ (image
# pixels; scaled by coord_scale.um_per_unit). Its 2/8/16 um bins never enter -- a bin is not a cell.
HD_CELLS_DIR = "/data/yzy21/yy/space_agent/hsa/visium_hd_cells/"
BEAD_TECH = {"Slide-seq"}
FRAC_NN_LT1_MAX = 0.05          # screen 4
MIN_FINITE_COORDS = 500
MISSING_FRAC_MAX = 0.05         # screen 2 assertion
WORKERS = 24
# patch 0.7. The corpus holds 26.1G stored X values (104 GB as float32), so x_min/x_max/
# frac_integral are read from a strided sample of at most 40 x 50,000 = 2M values per section --
# measured 0.09 s on the largest section (956M stored values, 3.8 GB if read whole), and the whole
# scan of all 1,534 is 6.3 s at 24 workers. Sampled on 968 sections, exact on the other 566;
# x_scanned_frac is written beside them so a sampled minimum is never mistaken for a proven one.
X_SAMPLE_SLICES = 40
X_SAMPLE_PER_SLICE = 50_000
CT_CHUNK = 500_000              # obs/cell_type is read in bounded blocks: 3.2M strings a section
# labels that mean "the annotation model had no answer", NOT a cell type. "unknown" is a trained
# class of that model, so a count of labelled cells that includes it overstates annotation:
# measured over the 1,241 annotated sections, 59 are over 10% "unknown" and 7 over 50%, the worst
# at 94.7% (frac_cells_annotated 0.053).
CT_SENTINELS = {"", "unknown", "unassigned", "unlabeled", "unlabelled", "na", "n/a", "nan",
                "none", "not_annotated", "not annotated"}


def _x_shape(X) -> tuple:
    """(n_obs, n_vars) of an h5ad X, sparse group or dense dataset, without reading it."""
    if isinstance(X, h5py.Group):
        return tuple(int(v) for v in X.attrs["shape"])
    return (int(X.shape[0]), int(X.shape[1]))


def _matrix_facts(X) -> dict:
    """Patch 0.7: what `v > 0` means on this section's X, and how many units carry nothing.

    Without these columns a later script has to reopen 1,534 h5ads to find out whether positivity
    is even defined, and two of them decide whether a row is measurable at all:
      x_min / density   19 KEPT sections carry negative X with x_max exactly 10.0 (the
                        sc.pp.scale(max_value=10) signature; 85.8% of values negative, 0.1%
                        integral on the worst), where `v > 0` silently becomes "above this gene's
                        mean". 3 more KEPT CosMx sections are non-negative but stored dense
                        (density > 0.98, x_max 23,731-40,982), where `v > 0` calls 100.0% of cells
                        positive for all 70 genes and 70/70 pairs clear MIN_CELLS -- degenerate
                        ratio ~ 1 rows that read as "measured, not co-localised". A sign test
                        alone passes those three, which is why density is recorded too.
      n_units_zero      units with NO STORED ENTRY, off the CSR indptr, so it is a LOWER BOUND on
                        units at zero total counts: 48 kept sections store at least one explicit
                        zero (x_min == 0.0) and a unit holding only those is not counted.
                        04_measure.py's value-based count (X.data > 0 per unit) agrees with it to
                        1.11% of all kept units, so the bound is tight on this corpus.
                        5 kept Xenium sections have 48-72% of units at zero total counts (worst
                        117,935 units, 72.1%). They sit in the KD-tree as valid positions, and
                        keeping them moves diam by 1.32-1.61x on those sections.
    """
    out = {}
    n_obs, n_vars = _x_shape(X)
    enc = X.attrs.get("encoding-type", b"")
    enc = enc.decode() if isinstance(enc, bytes) else str(enc)
    if isinstance(X, h5py.Group):
        out["x_layout"] = enc or "sparse_unlabelled"
        data = X["data"]
        n = int(data.shape[0])
        out["density"] = n / float(n_obs * n_vars) if n_obs and n_vars else np.nan
        if enc == "csr_matrix":
            out["n_units_zero"] = int((np.diff(X["indptr"][:]) == 0).sum())
        else:
            # a CSC indptr counts empty GENES, not empty units. Leave it unmeasured rather than
            # write a number that means something else; x_layout says which case this is.
            out["n_units_zero"] = np.nan
        if n <= X_SAMPLE_SLICES * X_SAMPLE_PER_SLICE:
            vals = data[:]
        else:
            starts = np.linspace(0, n - X_SAMPLE_PER_SLICE, X_SAMPLE_SLICES).astype(np.int64)
            vals = np.concatenate([data[s:s + X_SAMPLE_PER_SLICE] for s in starts])
        out["x_scanned_frac"] = len(vals) / n if n else np.nan
    else:
        out["x_layout"] = "dense"
        out["density"] = 1.0
        out["n_units_zero"] = np.nan
        vals = np.asarray(X[: min(2000, n_obs), :]).ravel()
        out["x_scanned_frac"] = vals.size / float(n_obs * n_vars) if n_obs and n_vars else np.nan
    vals = np.asarray(vals, dtype=np.float64)
    if vals.size:
        out["x_min"] = float(vals.min())
        out["x_max"] = float(vals.max())
        out["frac_integral"] = float((vals == np.rint(vals)).mean())
    return out


def _celltype_facts(h, n_obs: int) -> dict:
    """Patch 0.7: is this section annotated, and how much of it. THREE facts, not one.

      has_cell_type False       no labels at all -- 293 of 1,534 sections, including 157 of 157
                                Slide-seq, i.e. the whole bead stratum. NOT MEASURED.
      frac_cells_ct_sentinel    labelled, and the label IS "unknown": measured and uninformative.
      frac_cells_annotated      labelled with a real cell type.
    A median over ct_* columns cannot tell those apart: an unlabelled section reads as "no
    dominant cell type" unless a column says it was never labelled -- kidney's ct_link_top would
    be the mode over 8.2% of the organ's rows (78 bead sections with 0 annotated pooled with 73
    Xenium). 05_catalogue.py now carries its own per-cell denominator from the measured rows
    (n_sections_ct_missing / _thin / _abstain / _available and ct_status, 05:274-293), so these
    columns are the section-level record of the same fact, not its only source.
    """
    out = {"has_cell_type": "cell_type" in h["obs"]}
    if not out["has_cell_type"] or not n_obs:
        return out
    ct = h["obs/cell_type"]
    if isinstance(ct, h5py.Group):                      # categorical: categories + codes
        cats = [c.decode() if isinstance(c, bytes) else str(c) for c in ct["categories"][:]]
        sent = np.array([c.strip().lower() in CT_SENTINELS for c in cats] + [True])
        codes = np.asarray(ct["codes"][:])
        n_sent = int(sent[np.where(codes < 0, len(cats), codes)].sum())   # code -1 = no label
    else:                                               # string array, read in bounded blocks
        n_sent = 0
        for s in range(0, n_obs, CT_CHUNK):
            n_sent += int(sum(
                (v.decode() if isinstance(v, bytes) else str(v)).strip().lower() in CT_SENTINELS
                for v in ct[s:s + CT_CHUNK]))
    out["n_cells_annotated"] = int(n_obs - n_sent)
    out["frac_cells_annotated"] = (n_obs - n_sent) / n_obs
    out["frac_cells_ct_sentinel"] = n_sent / n_obs
    return out


def probe(path: str) -> dict:
    """Geometry and content fingerprint of one section, from the HDF5 file without anndata.

    One pass, because both screens need the same bytes and reading a 40 MB h5ad twice over 1,656
    sections is 20 minutes of pure IO. The KD-tree is built on ALL finite coordinates, not a
    subsample -- that is the whole point of screen 4.
    """
    out = {"path": path}
    try:
        with h5py.File(path, "r") as h:
            xy = np.asarray(h["obsm/spatial"][:, :2], dtype=float)
            out["xy_md5"] = hashlib.md5(np.ascontiguousarray(xy.round(3))).hexdigest()[:16]
            # geometry below is in um for every section; the fingerprint above stays on raw bytes
            out["coord_scale"] = um_per_unit(h)
            xy = xy * out["coord_scale"]
            X = h["X"]
            if isinstance(X, h5py.Group):                      # sparse
                out["x_md5"] = hashlib.md5(np.ascontiguousarray(X["data"][:200_000])).hexdigest()[:16]
                out["nnz"] = int(X["data"].shape[0])
            else:                                              # dense
                out["x_md5"] = hashlib.md5(
                    np.ascontiguousarray(X[: min(2000, X.shape[0]), :])).hexdigest()[:16]
                out["nnz"] = -1
            # patch 0.7: matrix semantics and annotation coverage, in the SAME pass. Both are
            # facts a later script would otherwise reopen the h5ad for, and nothing downstream is
            # allowed to do that; see _matrix_facts / _celltype_facts for what goes wrong without
            # them. ~5 s over the 1,656 live sections at 24 workers.
            out.update(_matrix_facts(X))
            out.update(_celltype_facts(h, _x_shape(X)[0]))
        finite = np.isfinite(xy).all(axis=1)
        xy = xy[finite]
        out["n_finite"] = int(len(xy))
        if len(xy) < MIN_FINITE_COORDS:
            out["err"] = "fewer than %d finite coordinates" % MIN_FINITE_COORDS
            return out
        nn = cKDTree(xy).query(xy, k=2, workers=1)[0][:, 1]
        out["nn_full"] = float(np.median(nn))
        out["frac_nn_lt1um"] = float((nn < 1).mean())
        span_x = xy[:, 0].max() - xy[:, 0].min()
        span_y = xy[:, 1].max() - xy[:, 1].min()
        out["dens_spacing"] = float(np.sqrt(span_x * span_y / len(xy)))
        # one coordinate value shared by a large share of units = a collapsed axis
        out["axis_collapse"] = float(max(
            np.unique(xy[:, 0], return_counts=True)[1].max(),
            np.unique(xy[:, 1], return_counts=True)[1].max()) / len(xy))
        # pooled-frame flag: label connected components of a grid at 5 x local spacing. A grid
        # beats a radius graph here -- query_pairs at 5 x nn on 1M points is billions of pairs.
        cell = max(out["nn_full"] * 5.0, 1e-9)
        gx = np.floor((xy[:, 0] - xy[:, 0].min()) / cell).astype(np.int64)
        gy = np.floor((xy[:, 1] - xy[:, 1].min()) / cell).astype(np.int64)
        if gx.max() < 20000 and gy.max() < 20000:
            grid = np.zeros((gx.max() + 1, gy.max() + 1), dtype=bool)
            grid[gx, gy] = True
            lab, nlab = ndimage.label(grid)
            if nlab > 1:
                share = np.bincount(lab[gx, gy], minlength=nlab + 1)[1:] / len(xy)
                out["n_components"] = int(nlab)
                out["n_big_components"] = int((share > 0.10).sum())
                out["biggest_component_frac"] = float(share.max())
            else:
                out["n_components"] = 1
                out["n_big_components"] = 1
                out["biggest_component_frac"] = 1.0
    except Exception as exc:                                    # noqa: BLE001 - recorded, not raised
        out["err"] = str(exc)[:120]
    return out


def main() -> None:
    lr = pd.read_csv(ROOT / "hsa/runs/lr_ready.csv", low_memory=False)
    sel = lr[lr.technology.isin(TECH)
             & lr.verdict.isin(["ready", "usable_with_care"])
             & lr.coord_unit.eq("microns")].copy()
    hd = sel.technology.eq("Visium HD")
    sel = sel[~hd | sel.sample_id.astype(str).str.endswith("/segmented_cells")]
    # bin2cell Visium HD cells are not lr_ready rows: they reach the manifest only as hd_cells_path
    # of their parent capture. Taken from the LR ledger, include == True, so the duplicate and
    # xenograft exclusions that ledger applies hold here too. sample_id stays the PARENT's for the
    # manifest join below and gets its "/cells" suffix right after it.
    led = pd.read_csv(ROOT / "lr_atlas/lr_sections_v3.csv", low_memory=False)
    b2c = led[led.include & led.h5ad_path.astype(str).str.startswith(HD_CELLS_DIR)].copy()
    # the parent key comes from the manifest row that points at this file, never from string
    # surgery on the ledger's sample_id (rsplit gave 37 keys the manifest does not hold)
    par = pd.read_csv(ROOT / "hsa/runs/sample_manifest.csv", low_memory=False,
                      usecols=["source", "accession", "sample_id", "hd_cells_path"])
    par = par[par.hd_cells_path.notna()].drop_duplicates("hd_cells_path")
    b2c = b2c.merge(par.rename(columns={"sample_id": "parent_sid"}),
                    left_on=["source", "accession", "h5ad_path"],
                    right_on=["source", "accession", "hd_cells_path"], how="left")
    assert b2c.parent_sid.notna().all(), "bin2cell file with no manifest parent row"
    b2c = pd.DataFrame({"source": b2c.source, "accession": b2c.accession,
                        "sample_id": b2c.parent_sid,
                        "technology": "Visium HD", "path": b2c.h5ad_path,
                        "is_counts": True, "coord_unit": "microns", "verdict": "ready",
                        "panel_class": "whole_transcriptome", "reasons": "bin2cell Visium HD cells"})
    b2c["_b2c"] = True
    sel = pd.concat([sel, b2c], ignore_index=True)
    print("1. lr_ready filter          %5d sections, %d accessions (Visium HD cells: %d segmented "
          "+ %d bin2cell)" % (len(sel), sel.accession.nunique(),
                              int(sel.technology.eq("Visium HD").sum() - len(b2c)), len(b2c)))

    man = pd.read_csv(ROOT / "hsa/runs/sample_manifest.csv", low_memory=False)
    keep = ["source", "accession", "sample_id", "unit", "tissue", "tissue_ontology_term_id",
            "donor_id", "disease_state", "gene_id_style", "n_files", "coord_source", "sex",
            "age_group", "technology_resolved",
            # patch 0.8: `publication` is the only column that says two accessions are one study.
            # Without it the bead stratum reports 84 study units where there are 9, and bead
            # kidney 48 where there are 4 -- 116 sections of one protocol as 48 replicates.
            "publication"]
    # the merge below keeps the FIRST manifest row per (source, accession, sample_id); a key whose
    # rows disagreed on `publication` would silently take one of them and study_key would depend
    # on manifest row order. Measured: 0 of 12,378 keys disagree.
    pub_split = man.groupby(["source", "accession", "sample_id"]).publication.nunique(dropna=True)
    assert pub_split.max() <= 1, ("publication disagrees inside %d (source, accession, sample_id) "
                                  "keys; study_key would depend on row order" % (pub_split > 1).sum())
    sel = sel.merge(man[keep].drop_duplicates(["source", "accession", "sample_id"]),
                    on=["source", "accession", "sample_id"], how="left")
    is_b2c = sel["_b2c"].eq(True)
    sel.loc[is_b2c, "sample_id"] = sel.loc[is_b2c, "sample_id"].astype(str) + "/cells"
    sel = sel.drop(columns=["_b2c"], errors="ignore")
    miss = sel.tissue_ontology_term_id.isna().sum()
    print("   manifest join             %5d rows with no metadata (must be 0)" % miss)
    assert miss == 0, "sample_manifest does not cover every section; fix the join keys first"

    sel["ondisk"] = [Path(p).exists() for p in sel.path]
    frac_missing = 1 - sel.ondisk.mean()
    print("2. on disk                  %5d sections, %d missing (%.1f%%)"
          % (sel.ondisk.sum(), (~sel.ondisk).sum(), 100 * frac_missing))
    print(sel[~sel.ondisk].technology.value_counts().to_string())
    assert frac_missing < MISSING_FRAC_MAX, (
        "%.1f%% of the ledger is not on disk; the ledger is stale, regenerate lr_ready.csv"
        % (100 * frac_missing))
    sel.loc[~sel.ondisk, "drop_reason"] = "file not on disk"

    live = sel[sel.ondisk].copy()
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(probe, p) for p in live.path]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 200 == 0:
                print("   probed %d/%d" % (i, len(futs)), flush=True)
    live = live.merge(pd.DataFrame(rows), on="path", how="left")
    live.to_csv(OUT / "sections_probe.csv", index=False)

    unread = live.xy_md5.isna()
    print("   unreadable                %5d" % unread.sum())
    live.loc[unread, "drop_reason"] = "unreadable: " + live.loc[unread, "err"].astype(str)

    # ---- screen 3: content fingerprint -------------------------------------------------------
    live["fingerprint"] = (live.xy_md5.astype(str) + "|" + live.x_md5.astype(str)
                           + "|" + live.nnz.astype(str))
    ok = live[~unread].copy()
    grp = ok.groupby("fingerprint")
    sizes = grp.size()
    dup_keys = sizes[sizes > 1].index
    dup = ok[ok.fingerprint.isin(dup_keys)]
    conflict = dup.groupby("fingerprint").tissue.nunique()
    print("3. content fingerprint      %5d groups hold >1 section, %d redundant sections"
          % (len(dup_keys), len(dup) - len(dup_keys)))
    print("   groups spanning >1 accession %d; groups with CONFLICTING tissue labels %d (%d sections)"
          % (dup.groupby("fingerprint").accession.nunique().gt(1).sum(),
             (conflict > 1).sum(), len(dup[dup.fingerprint.isin(conflict[conflict > 1].index)])))
    with open(OUT / "duplicate_groups.txt", "w") as fh:
        for key, g in dup.groupby("fingerprint"):
            fh.write("%s  n_units=%s  tissues=%s\n" % (key, g.n_units.iloc[0],
                                                       sorted(g.tissue.unique())))
            for r in g.itertuples():
                fh.write("    %s %s %s  %s\n" % (r.source, r.accession, r.sample_id, r.tissue))
    # keep one per fingerprint, deterministically: the largest file, then the first path
    ok["_size"] = [Path(p).stat().st_size for p in ok.path]
    ok = ok.sort_values(["fingerprint", "_size", "path"], ascending=[True, False, True])
    ok["dup_rank"] = ok.groupby("fingerprint").cumcount()
    # the dedupe was the one screen that wrote no reason: 77 of the 169 rows of
    # sections_dropped.csv arrived with drop_reason NaN, so the file recorded that they went but
    # not why. Set on `ok` before the slice, so the dup_rank == 0 winners keep an empty reason.
    ok.loc[ok.dup_rank > 0, "drop_reason"] = (
        "duplicate content fingerprint: the largest file in the group was kept")
    dropped_dup = ok[ok.dup_rank > 0]
    print("   removed by technology:", dropped_dup.technology.value_counts().to_dict())
    uniq = ok[ok.dup_rank == 0].copy()
    print("   after de-duplication      %5d sections" % len(uniq))

    # study_id: union accessions that share a fingerprint, collapse HuBMAP to one consortium
    parent = {a: a for a in ok.accession.unique()}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for _, g in dup.groupby("fingerprint"):
        accs = sorted(g.accession.unique())
        for b in accs[1:]:
            ra, rb = find(accs[0]), find(b)
            if ra != rb:
                parent[rb] = ra
    uniq["study_id"] = [find(a) for a in uniq.accession]
    hub = uniq.source.astype(str).str.lower().str.contains("hubmap")
    uniq.loc[hub, "study_id"] = "hubmap:consortium"
    print("   study units               %5d (from %d accessions)"
          % (uniq.study_id.nunique(), uniq.accession.nunique()))

    # patch 0.8: study_key -- the grouping unit, written here so no later script re-derives it.
    # A content fingerprint unions accessions that hold the SAME BYTES; it cannot see that two
    # different deposits are one publication. Measured on the live table: bead 84 -> 9 study
    # units, bead kidney 48 -> 4, cell 229 -> 228, all strata 313 -> 237. publication is absent
    # for 616 of 1,534 rows -- including all 62 HuBMAP rows, which is why the fingerprint-unioned
    # study_id (already "hubmap:consortium" there) has to stay the fallback and never a drop.
    pub = uniq.publication.astype("string").str.strip()
    has_pub = pub.notna() & pub.ne("")
    uniq["study_key"] = pub.where(has_pub, uniq.study_id.astype("string")).astype(str)
    uniq["study_key_src"] = np.where(has_pub, "publication", "fingerprint_union")

    # ---- screen 4: geometry ------------------------------------------------------------------
    bad_geom = uniq.frac_nn_lt1um > FRAC_NN_LT1_MAX
    print("4. geometry                 %5d fail frac_nn_lt1um > %.2f" % (bad_geom.sum(), FRAC_NN_LT1_MAX))
    passing = uniq[~bad_geom]
    print("   margin: worst passing frac_nn_lt1um %.4f, best failing %.4f"
          % (passing.frac_nn_lt1um.max(), uniq[bad_geom].frac_nn_lt1um.min()
             if bad_geom.any() else float("nan")))
    print(uniq[bad_geom][["accession", "sample_id", "technology", "n_finite", "nn_full",
                          "nn_spacing", "dens_spacing", "frac_nn_lt1um", "axis_collapse",
                          "tissue"]].round(3).to_string())
    uniq.loc[bad_geom, "drop_reason"] = "geometry: frac_nn_lt1um=%s" % "see column"
    final = uniq[~bad_geom].copy()

    final["stratum"] = np.where(final.technology.isin(BEAD_TECH), "bead", "cell")
    final["diam_um"] = final.nn_full            # one definition of spacing, shared with the screen
    # diam_um is the FULL-coordinate nearest-neighbour median and never the ledger's nn_spacing,
    # which is a 20,000-point subsample: 1,301 of the selected sections exceed 20k units and the
    # subsample overstates spacing by up to 12.8x (SEAAD MTG 28.03 vs 2.23 um), with the error
    # scaling as sqrt(N/20000) and so confounded with technology and tissue. nn_spacing stays in
    # the table only as the column the screen-4 print compares against.
    # probe() returns early with no nn_full on sections under MIN_FINITE_COORDS finite
    # coordinates, so diam_um is NaN for 5 kept sections (4 CosMx + 1 Xenium, 359-446 units).
    # NaN > FRAC_NN_LT1_MAX is False, so they pass screen 4 with no spacing at all; say WHY it is
    # missing, or obs_diam = obs_um / diam_um reads NaN as if the spacing had been measured.
    err_txt = final.err.astype(str) if "err" in final.columns else "probe recorded no error"
    final["diam_status"] = np.where(final.diam_um.notna(), "nn_full_median",
                                    "unmeasured: " + err_txt)
    final["uberon"] = final.tissue_ontology_term_id.fillna("unknown")
    final["tissue_raw"] = final.tissue.fillna("unknown")
    final["sid"] = (final.source.astype(str) + "|" + final.accession.astype(str)
                    + "|" + final.sample_id.astype(str))

    # organ, for the printed per-organ breakdowns below. Deliberately NOT a column of
    # sections.csv: 05_catalogue.py:79, 06_class_effects.py:61, 07_residual_checks.py:102 and
    # 08_build_notebook.py:85 each merge 02_organ_rollup.csv onto sections.csv themselves, and a
    # column of that name in the file turns every one of those merges into organ_x/organ_y and
    # then a KeyError on `organ`. A map, not a merge, so it cannot change the row count.
    roll = pd.read_csv(OUT / "02_organ_rollup.csv")
    assert roll.uberon.is_unique, "02_organ_rollup.csv repeats a uberon term; lookups are ambiguous"
    organ = final.uberon.map(roll.set_index("uberon").organ)
    if organ.isna().any():
        print("uberon terms absent from 02_organ_rollup.csv (%d sections): %s"
              % (organ.isna().sum(), sorted(final.loc[organ.isna(), "uberon"].unique())))
        organ = organ.fillna("unmapped")                # loud, and never silently a real organ
    by_organ = final[["path", "stratum", "study_id", "study_key"]].assign(organ=organ.to_numpy())

    # patch 0.8: the headline study count is on study_key, with study_id beside it. Quoting only
    # study_id would publish 313 independent units where the publication key gives 237.
    print("\nFINAL                       %5d sections, %.1fM units, %d study_key units "
          "(%d study_id), %d UBERON terms"
          % (len(final), final.n_units.sum() / 1e6, final.study_key.nunique(),
             final.study_id.nunique(), final.uberon.nunique()))
    print(final.groupby(["technology", "stratum"]).agg(
        n=("path", "size"), units=("n_units", "sum")).to_string())
    print("\npooled-frame flag: %d sections have >1 component holding >10%% of units"
          % (final.n_big_components > 1).sum())
    print("tissue unresolved (uberon == unknown): %d sections, %d raw labels, %d study_key units "
          "(%d study_id)"
          % ((final.uberon == "unknown").sum(),
             final[final.uberon == "unknown"].tissue_raw.nunique(),
             final[final.uberon == "unknown"].study_key.nunique(),
             final[final.uberon == "unknown"].study_id.nunique()))

    # ---- patch 0.8: BOTH keys, side by side, so the collapse is visible as a collapse ---------
    # A renumbering that is not printed is a silent change of denominator: bead kidney goes from
    # 48 "studies" to 4, and every bead p-value computed on the old key was 12x over-powered.
    print("\nstudy grouping unit: study_key = publication where present, else study_id")
    print(final.groupby("stratum").agg(
        sections=("path", "size"), study_id=("study_id", "nunique"),
        study_key=("study_key", "nunique"),
        from_publication=("study_key_src", lambda s: int((s == "publication").sum())),
        from_study_id=("study_key_src", lambda s: int((s == "fingerprint_union").sum()))
    ).to_string())
    print("   all strata                study_id %d -> study_key %d (publication on %d of %d rows)"
          % (final.study_id.nunique(), final.study_key.nunique(),
             (final.study_key_src == "publication").sum(), len(final)))
    # the RAW publication string is the key, and the manifest is not written to one format:
    # "PMID:40449655" and "PMID 40449655", "10.1101/x" and "https://doi.org/10.1101/x" both occur
    # in sample_manifest.csv (2 such pairs). Two spellings of one paper would be two study units
    # -- a silent SPLIT, the same over-powering 0.8 exists to remove. Measured on the kept rows:
    # 88 distinct values, 88 after normalising, so the key is clean today. Printed and not
    # normalised in place, because a silent merge of two papers would be as wrong as the split.
    pk = final.loc[final.study_key_src == "publication", "study_key"].astype(str)
    pk_norm = (pk.str.lower().str.replace(r"^https?://(dx\.)?doi\.org/", "", regex=True)
               .str.replace(r"^(pmid|pubmed)[:\s]*", "pmid:", regex=True).str.rstrip(". "))
    print("   publication spellings that collide after normalising (must be 0): %d of %d distinct"
          % (pk.nunique() - pk_norm.nunique(), pk.nunique()))
    bead = by_organ[by_organ.stratum == "bead"]
    if len(bead):
        print("   bead stratum by organ (the collapse lands here):")
        print(bead.groupby("organ").agg(
            sections=("path", "size"), study_id=("study_id", "nunique"),
            study_key=("study_key", "nunique")).to_string())
    cell = by_organ[by_organ.stratum == "cell"]
    print("   organs with >=3 study_key units: %d of %d (cell stratum %d of %d)"
          % ((by_organ.groupby("organ").study_key.nunique() >= 3).sum(), by_organ.organ.nunique(),
             (cell.groupby("organ").study_key.nunique() >= 3).sum(), cell.organ.nunique()))

    # ---- patch 0.7: what the persisted per-section facts say about the kept corpus ------------
    # Printed because each of these is a "not measurable the way you think" count that a later
    # median would swallow. None of them removes a section HERE: 04_measure.py owns those gates,
    # and it needs the numbers rather than a shortened table.
    neg = final.x_min < 0
    dense = final.density > 0.98
    print("\npositivity audit (x_min / density / frac_integral, persisted per section):")
    print("  X carries negative values: %d sections (%s) -- `v > 0` means 'above this gene's "
          "mean' there, not 'detected'" % (neg.sum(), final[neg].technology.value_counts().to_dict()))
    print("  X stored dense (density > 0.98): %d sections (%s) -- no zeros, so nothing is 'absent'"
          % (dense.sum(), final[dense].technology.value_counts().to_dict()))
    # x_min NaN (an X with no stored value) is a THIRD state: `final.x_min < 0` is False there,
    # so an unmeasured minimum would read as "non-negative, positivity is fine". 0 of 1,534 today
    print("  x_min/x_max are a strided sample on %d sections (x_scanned_frac < 1); exact on %d; "
          "unmeasured on %d (NaN, which is not 'non-negative')"
          % ((final.x_scanned_frac < 1).sum(), (final.x_scanned_frac >= 1).sum(),
             final.x_min.isna().sum()))
    print("  frac_integral < 0.5 (not counts): %d sections" % (final.frac_integral < 0.5).sum())
    zf = final.n_units_zero / final.n_units
    print("zero-count units: %.2f%% of all kept units; %d sections over 5%%, %d over 25%%, "
          "%d over 48%% (worst %.1f%%); n_units_zero unmeasured on %d (non-CSR X)"
          % (100 * final.n_units_zero.sum() / final.n_units.sum(), (zf > 0.05).sum(),
             (zf > 0.25).sum(), (zf > 0.48).sum(), 100 * zf.max(),
             final.n_units_zero.isna().sum()))
    # a section whose h5py pass failed after the fingerprint carries has_cell_type NaN, which is
    # neither True nor False and would abort the mask; it is "not scanned", so it prints with the
    # unannotated group and keeps its NaN in the table
    hct = final.has_cell_type.fillna(False).astype(bool)
    print("cell-type labels: has_cell_type %d of %d sections (by technology %s)"
          % (hct.sum(), len(final), final[hct].technology.value_counts().to_dict()))
    print("  of the annotated, frac_cells_annotated median %.3f, min %.3f; %d sections are over "
          "50%% \"unknown\" (a trained class, NOT a missing label)"
          % (final.loc[hct, "frac_cells_annotated"].median(),
             final.loc[hct, "frac_cells_annotated"].min(),
             (final.frac_cells_ct_sentinel > 0.5).sum()))
    print("  unannotated sections: %d (%s) -- NOT MEASURED, never 'no dominant cell type'"
          % ((~hct).sum(), final[~hct].technology.value_counts().to_dict()))
    print("diam_um: %d of %d from the full-coordinate nn median; %d unmeasured"
          % ((final.diam_status == "nn_full_median").sum(), len(final),
             (final.diam_status != "nn_full_median").sum()))
    if (final.diam_status != "nn_full_median").any():
        print(final[final.diam_status != "nn_full_median"][
            ["accession", "sample_id", "technology", "n_units", "n_finite", "diam_status"]
        ].to_string())

    # tissues that lose EVERY section to a screen must be printed, not silently absent
    before = set(sel[sel.ondisk].tissue.dropna())
    after = set(final.tissue_raw)
    gone = sorted(before - after)
    print("\ntissue labels with no surviving section (%d): %s" % (len(gone), gone))

    final.drop(columns=["_size", "dup_rank"], errors="ignore").to_csv(
        OUT / "sections.csv", index=False)
    drops = pd.concat([sel[~sel.ondisk], live[unread], dropped_dup, uniq[bad_geom]])
    drops.to_csv(OUT / "sections_dropped.csv", index=False)
    pd.Series(sorted(final.uberon.unique())).to_csv(
        OUT / "uberon_terms.csv", index=False, header=["uberon"])
    print("\nwrote %s (%d) and %s (%d)"
          % (OUT / "sections.csv", len(final), OUT / "sections_dropped.csv", len(drops)))


if __name__ == "__main__":
    sys.exit(main())
