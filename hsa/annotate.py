"""Organ-specific cell-type annotation for the cell-resolution part of the atlas.

Why a model per organ AND per panel, rather than one pre-trained CellTypist model:

  * The published CellTypist models are trained on whole transcriptomes. A Xenium section carries
    477 genes and a MERFISH section 315, so applying a 20,000-gene model means imputing >97% of
    its input as zero. The model then scores on absence, and absence in a targeted panel means
    "not on the panel", not "not expressed" -- the single most common silent failure in this
    corpus. Training on the panel's own genes keeps every feature a measured one.
  * Cell types are organ-specific. A pan-tissue model spends its capacity separating hepatocytes
    from neurons; an organ model spends it on the distinctions that are actually in the section.

Reference data is CELLxGENE Census: uniformly processed, ontology-labelled, and queryable per
tissue, which is what makes an organ-by-organ reference practical at all. Labels are kept at
`cell_type` (the ontology term) so annotations are comparable across studies.

Each trained model is cached by (organ, panel hash), because a panel is shared across many
sections -- 1,261 Xenium sections use a handful of distinct panels, so the training cost is paid
per panel, not per section.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RUNS

logger = logging.getLogger(__name__)
MODELS = RUNS.parent / "celltype_models"
REFS = RUNS.parent / "celltype_refs"
OUT = RUNS / "annotation_log.csv"

CELL_TECH = ("Xenium", "CosMx", "MERFISH", "Atera", "cell-level WTA", "STARmap", "seqFISH")
MIN_GENES = 50            # below this a panel cannot support a multi-class model
MIN_REF_CELLS = 500       # per organ
# 40,000 balanced cells, not 120,000. The model has at most a few hundred features (a panel),
# so the extra rows buy very little and cost a lot: the 97,816-cell lung fetch died part way
# through pulling its matrix. A bounded fetch that completes is worth more than a large one
# that does not.
MAX_REF_CELLS = 25_000    # per organ, balanced across types; the fetch is the slow step
MIN_CELLS_PER_TYPE = 50


# Census labels are far finer than a spatial panel can support. The lung reference carries 212
# types -- "B cell", "B-1a B cell" and "B-1b B cell" as three separate classes, and
# "hematopoietic stem cell" in lung -- and _balance() then gives each of them the same ~117
# cells, so a hyper-specific subset is as prominent to the model as a real population. Trained
# that way on a 957-gene panel the classifier scatters: 79% of per-cell calls were overruled by
# the cluster consensus, no type exceeded 22% of a section, and "chondrocyte" came out dominant
# in 7 lung sections.
#
# So fine labels are rolled up to major classes BEFORE balancing. The rules are ordered and the
# first match wins, so the specific patterns must precede the general ones. Anything unmatched
# keeps its own name, which is what preserves genuine organ epithelium (AT1, club, ciliated)
# rather than flattening the whole reference to immune classes.
COARSE_MIN_CELLS = 200   # a coarse class below this is dropped before training
COARSE_RULES = [
    (r"\bplasma\b|plasmablast", "plasma cell"),
    (r"\b(t cell|thymocyte|t-cell)\b|cd4-positive|cd8-positive|regulatory t|"
     r"gamma-delta|mucosal invariant|nkt|t-helper|t follicular|lymphocyte", "T cell"),
    (r"natural killer|\bnk cell\b|innate lymphoid", "NK/ILC"),
    (r"\bb cell\b|b-1a|b-1b|pre-b|pro-b|germinal center", "B cell"),
    (r"macrophage|kupffer|histiocyte|mononuclear phagocyte|myeloid", "macrophage"),
    (r"monocyte", "monocyte"),
    (r"dendritic", "dendritic cell"),
    (r"microglia", "microglia"),
    (r"mast cell|basophil", "mast cell"),
    (r"neutrophil|granulocyte", "neutrophil"),
    (r"erythro|megakaryo|platelet|hematopoietic|myeloid progenitor|stem cell", "progenitor"),
    (r"endothelial|vein|capillary|lymphatic", "endothelial cell"),
    (r"pericyte", "pericyte"),
    (r"smooth muscle|myofibroblast|contractile", "smooth muscle"),
    (r"fibroblast|stromal cell|mesenchymal|adventitial", "fibroblast"),
    (r"skeletal muscle|myocyte|cardiac muscle|cardiomyocyte", "muscle cell"),
    (r"adipocyte", "adipocyte"),
    (r"neuron|neural|glutamatergic|gabaergic", "neuron"),
    (r"astrocyte", "astrocyte"),
    (r"oligodendrocyte|opc", "oligodendrocyte"),
    (r"schwann", "Schwann cell"),
    (r"melanocyte", "melanocyte"),
    (r"keratinocyte", "keratinocyte"),
    (r"chondrocyte|osteo", "skeletal cell"),
    (r"glandular|secretory|goblet|club cell|ciliated|basal cell|epithelial|enterocyte|"
     r"hepatocyte|podocyte|pneumocyte|type i |type ii |secreting|ionocyte|hillock|"
     r"deuterosomal|acinar|neuroendocrine|tuft cell|serous|mucus|luminal|"
     r"myoepithelial", "epithelial cell"),
]


def coarsen(labels) -> "np.ndarray":
    """Roll Census cell types up to major classes. Unmatched labels are kept as they are."""
    import re
    out = []
    for lab in map(str, labels):
        low = lab.lower()
        for pat, coarse in COARSE_RULES:
            if re.search(pat, low):
                out.append(coarse)
                break
        else:
            out.append(lab)
    return np.array(out, dtype=object)


# Targeted-panel files carry the platform's control probes in var_names alongside the genes.
# They are not genes: NegControlProbe/NegControlCodeword/UnassignedCodeword on Xenium, Blank-N on
# MERSCOPE, DEPRECATED_ENSG* on whole-transcriptome references. 590 of 7,705 sections (7.7%) carry
# them, 307,079 columns in all, and one 541-column Xenium file is 50 genes padded with 491 probes.
# They never reach a model (Census has no such feature, so `present` drops them), but they DO
# inflate every count taken off var_names -- which is how a 50-gene panel passed a MIN_GENES=50
# gate and then crashed PCA. Counted and reported, not silently dropped from the panel hash:
# re-hashing would change the identity of 137 trained models to merge 5 redundant ones.
CONTROL_PROBE = re.compile(
    r"^(neg_?control|unassigned|blank[-_]?\d|deprecated_ensg|intergenic|antisense_)", re.I)


def real_genes(names) -> list[str]:
    """The measured genes among var_names, with the platform's control probes removed."""
    return [str(g) for g in names if not CONTROL_PROBE.match(str(g))]


# A var_names entry is not guaranteed to be a gene symbol, and nothing downstream checked.
# Two forms in this corpus make a whole section unannotatable while failing loudly enough to look
# like a thin panel:
#
#   * Xenium Prime probe ids. GSE315411 is 351,166 cells x 5,481 genes and matched 0 of 5,481
#     against Census -- reported as "only 0 of 5481 panel genes in the lung reference", which
#     reads as a coverage problem and is a string problem. It carries TWO decorations, not one:
#     480 names as "ABHD16A-v1-prime" and 5,001 as "A2ML1-prime-with-v1-seg". A regex written
#     for the first form silently left 91% of the panel unresolved, so the rule strips any run
#     of trailing prime/with/seg/v<n> tokens and refuses to strip unless the removed run
#     actually names a probe version -- a gene is never called "FOO-seg", but stripping a bare
#     "-seg" on that assumption is how this kind of fix goes wrong.
#   * Ensembl ids: "ENSG00000166535". The pipeline already DETECTS this and writes
#     uns/hsa/gene_id_style = "ensembl"; annotate.py simply never read it.
#
# Normalisation is identity for every one of the 1,453 sections annotated before this was added,
# so no existing panel_key or trained model changes.
PROBE_SUFFIX = re.compile(r"((?:[-_](?:prime|with|seg|v\d+))+)$", re.I)
_PROBE_REQUIRED = re.compile(r"prime|v\d+", re.I)   # the run must name a version, not just "-seg"
ENSEMBL_ID = re.compile(r"^ENSG\d{11}(?:\.\d+)?$")
_ens_map: dict[str, str] | None = None


def ensembl_symbol_map() -> dict[str, str]:
    """Ensembl gene id -> symbol, built from the cached Census references.

    No network call: every reference in celltype_refs/ already carries a `feature_id` column
    beside its symbol index, because census_reference() promotes feature_name to the index and
    keeps feature_id. The union over the organs fetched so far is the map. Census is only
    consulted if that union turns out not to cover the panel in hand.
    """
    global _ens_map
    if _ens_map is not None:
        return _ens_map
    import anndata as ad

    m: dict[str, str] = {}
    for f in sorted(REFS.glob("*.h5ad")):
        try:
            a = ad.read_h5ad(f, backed="r")
        except Exception:
            continue
        if "feature_id" not in a.var.columns:
            continue
        for sym, fid in zip(a.var_names, a.var["feature_id"]):
            m.setdefault(str(fid).split(".")[0], str(sym))
    logger.info("Ensembl->symbol map: %d ids from %d cached references", len(m), len(list(REFS.glob("*.h5ad"))))
    _ens_map = m
    return m


def _census_symbol_map() -> dict[str, str]:
    """The full Census feature table, for when the cached references do not cover a panel."""
    import cellxgene_census

    with cellxgene_census.open_soma(census_version="stable") as census:
        var = cellxgene_census.get_var(census, "Homo sapiens",
                                       column_names=["feature_id", "feature_name"])
    m = {str(i).split(".")[0]: str(n) for i, n in zip(var.feature_id, var.feature_name)}
    logger.info("Ensembl->symbol map widened from Census: %d ids", len(m))
    return m


def normalise_genes(names) -> list[str]:
    """var_names as gene symbols: probe-version suffixes stripped, Ensembl ids resolved.

    Returns a list the same length and order as `names`, so a caller can rename an AnnData's
    var axis with it directly. Normalisation can collide (two probe versions of one gene), which
    is the caller's job to de-duplicate -- silently dropping one here would change the matrix
    without saying so.
    """
    def _strip(n: str) -> str:
        m = PROBE_SUFFIX.search(n)
        if not m or not _PROBE_REQUIRED.search(m.group(1)):
            return n
        base = n[: m.start()]
        return base or n                 # never strip a name down to nothing

    out = [_strip(str(n)) for n in names]
    n_suffix = sum(1 for a, b in zip(names, out) if str(a) != b)

    ens = [i for i, g in enumerate(out) if ENSEMBL_ID.match(g)]
    if ens:
        m = ensembl_symbol_map()
        hit = sum(1 for i in ens if out[i].split(".")[0] in m)
        if hit < 0.5 * len(ens):
            # The cached references are organ-specific and may simply not hold this panel.
            logger.info("cached map resolved only %d of %d Ensembl ids; asking Census", hit, len(ens))
            try:
                m = {**m, **_census_symbol_map()}
            except Exception as e:
                logger.warning("Census feature table unavailable (%s); keeping unresolved ids", str(e)[:60])
        resolved = 0
        for i in ens:
            sym = m.get(out[i].split(".")[0])
            if sym:
                out[i] = sym
                resolved += 1
        logger.info("%d of %d Ensembl ids resolved to symbols", resolved, len(ens))
    if n_suffix:
        logger.info("%d of %d var_names carried a probe-version suffix (e.g. %s -> %s)",
                    n_suffix, len(out), next(str(a) for a, b in zip(names, out) if str(a) != b),
                    next(b for a, b in zip(names, out) if str(a) != b))
    return out


def panel_key(genes: list[str]) -> str:
    """Stable id for a gene panel, so one model serves every section that shares it."""
    return hashlib.md5("|".join(sorted(set(map(str, genes)))).encode()).hexdigest()[:12]


# Census uses UBERON-backed tissue_general; the atlas stores free-text tissue. Map the organs
# that actually carry cell-resolution sections here, and fall back to a pan-tissue model when a
# sample's organ has no usable reference.
ORGAN_MAP = {
    "lung": "lung", "brain": "brain", "dorsolateral_prefrontal_cortex": "brain",
    "cerebral_cortex": "brain", "prefrontal_cortex": "brain",
    "skin_of_body": "skin of body", "zone_of_skin": "skin of body",
    "breast": "breast", "kidney": "kidney", "pancreas": "pancreas",
    "colon": "large intestine", "rectum": "large intestine", "large_intestine": "large intestine",
    "small_intestine": "small intestine", "liver": "liver", "heart": "heart",
    "bone_marrow": "bone marrow", "lymph_node": "lymph node", "spleen": "spleen",
    "prostate_gland": "prostate gland", "uterus": "uterus", "ovary": "ovary",
    "stomach": "stomach", "esophagus": "esophagus", "thymus": "thymus",
    "placenta": "placenta", "testis": "testis", "bladder_organ": "urinary bladder",
    "synovial_membrane_of_synovial_joint": "blood",
    # Sub-regions map to the organ Census indexes them under. Left out, a third of the
    # cell-resolution corpus had no reference at all -- 33 carotid artery sections, 22 frontal
    # cortex, 20 lung parenchyma -- not because the reference is missing but because the atlas
    # records a finer anatomical term than Census's tissue_general.
    "frontal_cortex": "brain", "occipital_cortex": "brain", "parietal_cortex": "brain",
    "temporal_cortex": "brain", "primary_visual_cortex": "brain", "cerebellum": "brain",
    "ammon_s_horn": "brain", "striatum": "brain", "caudate_nucleus": "brain",
    "middle_temporal_gyrus": "brain", "inferior_parietal_cortex": "brain",
    "right_frontal_lobe": "brain", "hippocampal_formation": "brain",
    "lung_parenchyma": "lung", "pleura": "lung",
    "sigmoid_colon": "large intestine", "ascending_colon": "large intestine",
    "colonic_mucosa": "large intestine", "descending_colon": "large intestine",
    "transverse_colon": "large intestine", "caecum": "large intestine",
    "ileum": "small intestine", "terminal_ileum": "small intestine",
    "duodenum": "small intestine", "jejunum": "small intestine", "intestine": "small intestine",
    "heart_left_ventricle": "heart", "heart_right_ventricle": "heart",
    "cardiac_atrium": "heart", "cardiac_ventricle": "heart",
    # Census calls this "vasculature"; "blood vessel" returns nothing and the 47 carotid, aorta
    # and coronary sections would have had no reference at all.
    "carotid_artery_segment": "vasculature", "ascending_aorta": "vasculature",
    "coronary_artery": "vasculature", "aorta": "vasculature", "artery": "vasculature",
    "urinary_bladder": "urinary bladder", "cortex_of_kidney": "kidney",
    "caudate_lobe_of_liver": "liver",
    # Census names these differently from the atlas, and all three returned nothing under the
    # obvious term: "musculature" not "skeletal muscle tissue", "reproductive system" not
    # "vagina", and tonsil has no term of its own -- it is secondary lymphoid tissue, so the
    # lymph node reference is the closest honest match and is noted as a substitution.
    "skeletal_muscle_tissue": "musculature", "muscle_tissue": "musculature",
    "mucosa_of_vagina": "reproductive system", "vagina": "reproductive system",
    "tonsil": "lymph node", "palatine_tonsil": "lymph node", "oropharynx": "lymph node",
    "subcutaneous_adipose_tissue": "adipose tissue", "adipose_tissue": "adipose tissue",
    # Peripheral nerve has no tissue_general in Census (only "central nervous system", which is
    # a different tissue). 8 sections are left without a reference rather than annotated from a
    # CNS model that has never seen a Schwann cell.
}


def census_reference(organ: str, genes: list[str], census_version: str = "stable",
                     max_cells: int = MAX_REF_CELLS, min_per_type: int = MIN_CELLS_PER_TYPE,
                     seed: int = 0):
    """Per-organ reference restricted to `genes`, sampled before the matrix is fetched.

    Done in two passes on purpose. The obs pass is cheap and tells us which cells exist and what
    they are labelled; the matrix pass is the expensive one. Lung alone holds 3.1M Census cells
    across 253 types, so fetching the matrix first and subsampling after would move two orders of
    magnitude more data than the model will ever use. Sampling the indices first, then asking for
    exactly those rows, keeps each organ to a bounded fetch.

    The sample is balanced across cell types rather than drawn at random: Census is dominated by
    whatever assay happened to be run most, and an unbalanced reference teaches the model the
    prior rather than the biology.
    """
    import cellxgene_census

    rng = np.random.default_rng(seed)
    obs_filter = (f"tissue_general == '{organ}' and is_primary_data == True "
                  "and disease == 'normal'")
    with cellxgene_census.open_soma(census_version=census_version) as census:
        obs = cellxgene_census.get_obs(
            census, "Homo sapiens", value_filter=obs_filter,
            column_names=["soma_joinid", "cell_type", "assay", "donor_id"])
        if not len(obs):
            raise ValueError(f"no Census cells for organ={organ}")
        vc = obs.cell_type.value_counts()
        keep = vc[vc >= min_per_type].index
        obs = obs[obs.cell_type.isin(keep)]
        if not len(obs):
            raise ValueError(f"no Census type in {organ} reaches {min_per_type} cells")
        per = max(min_per_type, int(max_cells / max(1, obs.cell_type.nunique())))
        take = []
        for _, sub in obs.groupby("cell_type", observed=True):
            ids = sub.soma_joinid.to_numpy()
            take.append(rng.choice(ids, per, replace=False) if len(ids) > per else ids)
        coords = np.sort(np.concatenate(take))
        logger.info("%s: %d Census cells, %d types -> sampling %d",
                    organ, len(obs), obs.cell_type.nunique(), len(coords))

        # Genes are selected by integer coordinate, not by a `feature_name in [...]` filter.
        # A 480-term filter string is handed to the tiledbsoma C++ layer and the fetch died
        # there with no Python traceback -- the silent-exit signature of a crash below the
        # interpreter, not an exception. Resolving the names to indices once keeps the query
        # trivial and makes the gene mapping inspectable.
        var = cellxgene_census.get_var(census, "Homo sapiens",
                                       column_names=["soma_joinid", "feature_name"])
        want = set(map(str, genes))
        hit = var[var.feature_name.astype(str).isin(want)]
        if not len(hit):
            raise ValueError(f"none of the {len(want)} panel genes are in Census")
        var_coords = np.sort(hit.soma_joinid.to_numpy())
        logger.info("%s: %d of %d panel genes resolved in Census", organ, len(hit), len(want))

        # Fetched in blocks of cells: one request for tens of thousands of rows is the step that
        # kept failing, and a failure part way through a single request leaves nothing.
        import anndata as ad_
        blocks, B = [], 5_000
        for i in range(0, len(coords), B):
            blocks.append(cellxgene_census.get_anndata(
                census, organism="Homo sapiens",
                obs_coords=coords[i:i + B], var_coords=var_coords,
                column_names={"obs": ["cell_type", "assay", "donor_id"],
                              "var": ["feature_name", "feature_id"]}))
            logger.info("  fetched %d/%d cells", min(i + B, len(coords)), len(coords))
        a = ad_.concat(blocks, join="outer", merge="first") if len(blocks) > 1 else blocks[0]
        if "feature_name" not in a.var.columns:
            a.var = blocks[0].var.reindex(a.var_names)
    a.var_names = a.var["feature_name"].astype(str)
    # anndata refuses to write a var index whose name collides with a column of different values,
    # so the column goes once it has been promoted to the index. The fetch itself had succeeded;
    # only the write failed, which is the worst place to lose a 20-minute network call.
    a.var = a.var.drop(columns=["feature_name"])
    a.var.index.name = None
    a.var_names_make_unique()
    a.obs["cell_type"] = a.obs["cell_type"].astype(str)
    return a


def _balance(a, rng, max_cells=MAX_REF_CELLS, min_per_type=MIN_CELLS_PER_TYPE):
    """Drop types too rare to learn, then cap the common ones so one type cannot dominate."""
    vc = a.obs.cell_type.value_counts()
    keep_types = vc[vc >= min_per_type].index
    a = a[a.obs.cell_type.isin(keep_types)].copy()
    if a.n_obs <= max_cells:
        return a
    per = max(min_per_type, int(max_cells / max(1, a.obs.cell_type.nunique())))
    idx = []
    for t, sub in a.obs.groupby("cell_type", observed=True):
        take = sub.index.to_numpy()
        if len(take) > per:
            take = rng.choice(take, per, replace=False)
        idx.extend(take)
    return a[a.obs_names.isin(set(idx))].copy()


def cached_reference(organ: str, genes: list[str], seed: int = 0, force: bool = False):
    """Fetch an organ's reference once and reuse it for every panel in that organ.

    A Census fetch is the slow step by a wide margin -- block times for one lung reference ranged
    from 24 seconds to 13 minutes, all network -- and an organ carries several panels that mostly
    overlap. Fetching per (organ, panel) pays that cost once per panel; fetching the UNION of the
    organ's panel genes once and subsetting locally pays it once per organ.

    The cache is keyed on the organ and checked for coverage, so a later panel with genes the
    cached reference does not hold triggers one re-fetch of the widened union rather than
    silently training on a subset of its own features.
    """
    import anndata as ad

    REFS.mkdir(parents=True, exist_ok=True)
    f = REFS / f"{organ.replace(' ', '_')}.h5ad"
    want = {str(g) for g in genes}
    if f.exists() and not force:
        a = ad.read_h5ad(f)
        # A cache file that opens is not a cache file that is usable. A write that failed after
        # the obs axis left 20,000-cell references with ZERO genes on disk -- readable, the right
        # n_obs, and worthless. Anything downstream would have trained on nothing.
        if a.n_vars == 0 or a.n_obs == 0:
            logger.warning("%s: cached reference is empty %s, refetching", organ, a.shape)
            f.unlink(missing_ok=True)
        else:
            # Census does not carry every panel gene, so a gene missing from the cache is only a
            # reason to refetch when the cache was built from a NARROWER request than this one --
            # which is why the request itself is recorded at build time.
            built_from = {str(x) for x in a.uns.get("requested_genes", [])}
            if not (want - built_from):
                return a
            logger.info("%s: cache built from %d genes, now want %d; widening", organ,
                        len(built_from), len(want))
            want |= built_from
    a = census_reference(organ, sorted(want), seed=seed)
    a.uns["requested_genes"] = sorted(want)
    if a.n_vars == 0 or a.n_obs == 0:
        raise ValueError(f"{organ}: fetched reference is empty {a.shape}; refusing to cache")
    a.write_h5ad(f, compression="gzip")
    check = ad.read_h5ad(f, backed="r")          # read back: the write is the step that failed
    if check.n_vars != a.n_vars or check.n_obs != a.n_obs:
        f.unlink(missing_ok=True)
        raise ValueError(f"{organ}: wrote {a.shape} but read back {check.shape}")
    logger.info("%s: cached reference %s -> %s", organ, a.shape, f.name)
    return a


def _patch_celltypist_sklearn() -> str:
    """CellTypist 1.7.1 passes `multi_class='ovr'` to LogisticRegression; scikit-learn removed
    that argument in 1.7, so training raises TypeError on any current install.

    Downgrading scikit-learn is not an option here -- the ligand-receptor analysis in
    lr_atlas/ is built against the current one -- so the argument is dropped instead. That is
    not a no-op: without it scikit-learn fits a multinomial softmax rather than one-vs-rest,
    so the probabilities are normalised across types instead of independent per type. For a
    confidence read as `probability_matrix.max()` the multinomial form is the better behaved
    of the two, but it IS a different model from a stock CellTypist one, so the fact is
    recorded in every model's metadata rather than left implicit.
    """
    import sklearn
    from sklearn.linear_model import LogisticRegression

    import importlib

    # celltypist/__init__.py does `from .train import train`, so the attribute
    # `celltypist.train` is the FUNCTION, not the module the class lives in.
    _ct = importlib.import_module("celltypist.train")

    if getattr(_ct.LogisticRegression, "_hsa_shim", False):
        return "multinomial (multi_class dropped)"
    try:
        LogisticRegression(multi_class="ovr")
        return "ovr (sklearn still accepts multi_class)"
    except TypeError:
        pass

    # A factory, not a subclass: scikit-learn introspects an estimator's __init__ signature
    # and refuses one that takes *args, so a subclass that swallows the argument fails at fit.
    def _LR(*a, multi_class=None, **kw):
        return LogisticRegression(*a, **kw)

    _LR._hsa_shim = True
    _ct.LogisticRegression = _LR
    logger.info("celltypist shimmed for scikit-learn %s: multinomial, not one-vs-rest",
                sklearn.__version__)
    return "multinomial (multi_class dropped)"


def _patch_celltypist_pca() -> str:
    """CellTypist's majority-voting over-clustering hardcodes 50 principal components
    (classifier.py: `pp.pca(adata, n_comps=50)`, then `pp.neighbors(adata, n_pcs=50)`).

    PCA requires n_comps STRICTLY below min(n_cells, n_genes), so a section whose usable gene
    count is 50 or fewer raises and the whole annotation dies. 27 sections of this corpus did:
    all of them 50-gene Xenium custom panels padded out to 541 columns with control probes
    (see CONTROL_PROBE). It is not a small-section failure -- those sections carry 17k-465k
    cells, and the limiting dimension is the panel, not the cells. scanpy's own
    filter_genes(min_cells=5) inside the same function can take the count down by one more,
    which is why the identical cause also surfaced as "between 1 and 49".

    So the component count is clamped to what the data can support rather than assumed. On any
    ordinary panel min(n_cells, n_genes) is far above 50 and this changes nothing; on a thin
    panel it is the difference between an annotation and an exception. A clamp is NOT a
    silent improvement, though: fewer components means a coarser over-clustering, so the
    number used is recorded on the section and warned about when it is below 50.
    """
    import celltypist.classifier as _cls
    import scanpy as sc

    if getattr(_cls.Classifier._construct_neighbor_graph, "_hsa_shim", False):
        return "pca n_comps clamped to min(50, n_genes-1, n_cells-1)"

    original = _cls.Classifier._construct_neighbor_graph

    def _graph(adata, use_GPU: bool = False):
        # The GPU path is a different code path in celltypist and is never taken here
        # (annotate_one does not pass use_GPU); hand it back rather than reimplement it blind.
        if use_GPU:
            return original(adata, use_GPU)
        if "log1p" in adata.uns and isinstance(adata.uns["log1p"], dict):
            adata.uns["log1p"].setdefault("base", None)
        if "X_pca" not in adata.obsm:
            if adata.X[:1000].min() < 0:
                adata = adata.raw.to_adata()
            if "highly_variable" not in adata.var:
                sc.pp.filter_genes(adata, min_cells=5)
                sc.pp.highly_variable_genes(adata, n_top_genes=min(2500, adata.n_vars))
            adata = adata[:, adata.var.highly_variable].copy()
            sc.pp.scale(adata, max_value=10)
            n_comps = min(50, adata.n_vars - 1, adata.n_obs - 1)
            if n_comps < 2:
                raise ValueError(f"{adata.n_vars} usable genes x {adata.n_obs} cells cannot "
                                 "support an over-clustering; refusing to annotate")
            if n_comps < 50:
                logger.warning("thin panel: %d usable genes -> PCA clamped to %d components "
                               "(celltypist assumes 50)", adata.n_vars, n_comps)
            sc.pp.pca(adata, n_comps=n_comps)
        n_pcs = min(50, adata.obsm["X_pca"].shape[1])
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=n_pcs)
        _patch_celltypist_pca.last_n_comps = int(adata.obsm["X_pca"].shape[1])
        return (adata.obsm["X_pca"], adata.obsp["connectivities"],
                adata.obsp["distances"], adata.uns["neighbors"])

    _graph._hsa_shim = True
    _cls.Classifier._construct_neighbor_graph = staticmethod(_graph)
    logger.info("celltypist over-clustering shimmed: PCA components clamped to the data")
    return "pca n_comps clamped to min(50, n_genes-1, n_cells-1)"


def train(organ: str, genes: list[str], seed: int = 0, force: bool = False):
    """Train (or load) a CellTypist model for one organ restricted to one panel."""
    import celltypist
    import scanpy as sc

    solver_note = _patch_celltypist_sklearn()
    pca_note = _patch_celltypist_pca()

    MODELS.mkdir(parents=True, exist_ok=True)
    key = panel_key(genes)
    path = MODELS / f"{organ.replace(' ', '_')}__{key}.pkl"
    meta_path = path.with_suffix(".json")
    if path.exists() and not force:
        return celltypist.models.Model.load(str(path)), json.loads(meta_path.read_text())

    rng = np.random.default_rng(seed)
    ref = cached_reference(organ, genes, seed=seed)
    # Roll up BEFORE balancing. Balancing first would hand a hyper-specific Census subset the
    # same weight as a real population, which is what made the first run unusable.
    n_fine = int(ref.obs.cell_type.nunique())
    ref.obs["cell_type"] = pd.Categorical(coarsen(ref.obs.cell_type))
    vc = ref.obs.cell_type.value_counts()
    keep = vc[vc >= COARSE_MIN_CELLS].index
    ref = ref[ref.obs.cell_type.isin(keep)].copy()
    ref.obs["cell_type"] = ref.obs.cell_type.cat.remove_unused_categories()
    logger.info("%s: %d fine types -> %d coarse, %d cells kept",
                organ, n_fine, len(keep), ref.n_obs)
    ref = _balance(ref, rng)   # a second pass: types can still fall under the floor after the fetch
    present = [g for g in genes if g in set(ref.var_names)]
    if len(present) < MIN_GENES:
        raise ValueError(f"only {len(present)} of {len(genes)} panel genes in the {organ} "
                         "reference")
    ref = ref[:, present].copy()
    # CellTypist expects log1p of library-size-normalised counts at 10,000
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)
    model = celltypist.train(ref, labels="cell_type", n_jobs=8, feature_selection=False,
                             check_expression=False)
    model.write(str(path))
    meta = {"organ": organ, "panel_key": key, "solver": solver_note,
            "label_granularity": f"coarse ({n_fine} Census types rolled up)",
            "n_genes_requested": len(genes),
            "n_control_probes": len(genes) - len(real_genes(genes)),
            "over_clustering": pca_note,
            "n_genes_used": len(present), "n_ref_cells": int(ref.n_obs),
            "n_types": int(ref.obs.cell_type.nunique()),
            "types": sorted(map(str, ref.obs.cell_type.unique()))}
    meta_path.write_text(json.dumps(meta, indent=1))
    logger.info("trained %s: %d genes, %d cells, %d types", path.name, len(present),
                ref.n_obs, meta["n_types"])
    return model, meta


def annotate_one(path: str, organ: str, majority_voting: bool = True, seed: int = 0) -> dict:
    """Annotate one section in place: writes obs.cell_type / cell_type_conf / cell_type_model."""
    import anndata as ad
    import celltypist
    import scanpy as sc

    a = ad.read_h5ad(path)
    a.var_names_make_unique()

    # What scale is X on? annotate_one applied normalize_total + log1p unconditionally, which is
    # right for counts and wrong for everything else. Two consequences, both found 2026-11-03:
    #
    #   * a z-scored matrix (matrix_kind "scaled", min -5.5, max exactly 10.0 -- the signature of
    #     scale(max_value=10)) gives log1p(negative) = NaN, which surfaced as a scikit-learn
    #     complaint about missing values, three steps from the cause. Those files carry no raw
    #     and no layers and counts_recoverable = "no", so the counts are gone and refusing is the
    #     only honest outcome.
    #   * an ALREADY log1p matrix was silently log1p'd a second time. That produces no error at
    #     all and no NaN -- just a compressed matrix the model was not trained on. 22 of the
    #     1,453 sections annotated before this check were in that state (19 log1p, 3 "other"),
    #     which is why they are re-annotated with --force rather than left as they are.
    #
    # "log1p" does NOT mean "already what CellTypist wants". Measured on this corpus, expm1 row
    # sums for log1p sections come out at 1e6 (log1p of CPM) and at ~413 (log1p of raw counts),
    # not only at 1e4. Simply SKIPPING normalisation -- the first version of this fix -- was
    # therefore wrong in both directions: CellTypist refused the CPM ones outright, and silently
    # accepted the raw-scale ones and scored them on a matrix it was never trained on. So a
    # log1p matrix is taken back to linear with expm1, renormalised to 10,000 and re-logged.
    # That is a no-op when the matrix really is log1p(CP10K) and a repair otherwise.
    #
    # The matrix_kind is measured from the values by the standardise stage, not taken from a
    # depositor label, so it is the right thing to branch on.
    kind = str(a.uns.get("hsa", {}).get("matrix_kind", "")) or "unknown"
    if kind in ("scaled", "other"):
        raise ValueError(
            f"matrix_kind={kind!r}: CellTypist needs log1p of library-size-normalised counts, "
            f"and this matrix cannot be returned to that scale "
            f"(counts_recoverable={a.uns.get('hsa', {}).get('counts_recoverable', '?')}, "
            f"raw={a.raw is not None}, layers={list(a.layers)})")
    already_log = kind == "log1p"

    # var_names are not always gene symbols. Normalising collapses probe versions, so the axis is
    # de-duplicated afterwards -- keeping the first occurrence, and saying how many were dropped.
    norm = normalise_genes(list(a.var_names))
    if norm != [str(g) for g in a.var_names]:
        a.var["var_name_original"] = list(a.var_names)
        a.var_names = pd.Index(norm)
        dup = a.var_names.duplicated()
        if dup.any():
            logger.info("%d var_names collapsed onto an existing symbol and were dropped",
                        int(dup.sum()))
            a = a[:, ~dup].copy()
    genes = [str(g) for g in a.var_names]
    model, meta = train(organ, genes)      # also installs the celltypist shims
    _patch_celltypist_pca()                # idempotent; train() may have returned a cached model

    use = [g for g in model.features if g in set(a.var_names)]
    # Cleared before every section, so the component count written to the file below is this
    # section's own and never a leftover from the previous one in the same process.
    _patch_celltypist_pca.last_n_comps = None
    sub = a[:, use].copy()
    if already_log:
        import scipy.sparse as _sp
        if _sp.issparse(sub.X):
            sub.X.data = np.expm1(sub.X.data)
        else:
            sub.X = np.expm1(sub.X)
        rs = np.asarray(sub.X.sum(1)).ravel()
        logger.info("matrix is log1p; expm1 row sums median %.0f -> renormalising to 1e4",
                    float(np.median(rs)))
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    pred = celltypist.annotate(sub, model=model, majority_voting=majority_voting)
    lab = pred.predicted_labels
    col = "majority_voting" if majority_voting and "majority_voting" in lab.columns \
        else "predicted_labels"
    calls = lab[col].astype(str).to_numpy()
    raw = lab["predicted_labels"].astype(str).to_numpy()
    # The model's own probability is NOT shipped as a confidence. On a panel it saturates:
    # on the first section tested, 97% of cells exceeded 0.999, the whole range spanned
    # 0.993-1.000 across 30 distinct values, and the top-to-second margin had a median of
    # 6e-5 and did not separate the cells majority voting went on to overrule. A column that
    # reads 1.0 for everything would be filtered on by someone downstream and tell them
    # nothing. What does carry information is whether the cell's own call survived its
    # neighbourhood consensus -- which it does not for about half of cells.
    agrees = (raw == calls)

    import h5py
    with h5py.File(path, "r+") as h:
        g = h.require_group("obs")
        for name, vals, dt in (("cell_type", calls, h5py.string_dtype("utf-8")),
                               ("cell_type_raw", raw, h5py.string_dtype("utf-8")),
                               ("cell_type_agrees", agrees.astype("int8"), "int8")):
            if name in g:
                del g[name]
            ds = g.create_dataset(name, data=vals, dtype=dt)
            # Without these the column is in the file and invisible to anndata: it reads the
            # frame from `column-order`, and types each column from its own encoding attrs.
            ds.attrs["encoding-type"] = ("string-array" if dt not in ("float32", "int8")
                                         else "array")
            ds.attrs["encoding-version"] = "0.2.0"
        order = [str(c) for c in g.attrs.get("column-order", [])]
        for name in ("cell_type", "cell_type_raw", "cell_type_agrees"):
            if name not in order:
                order.append(name)
        g.attrs["column-order"] = np.array(order, dtype=object)
        u = h.require_group("uns/hsa")
        for k, v in (("celltype_model", f"{organ}__{meta['panel_key']}"),
                     ("celltype_n_genes_used", len(use)),
                     ("celltype_n_types", meta["n_types"]),
                     ("celltype_solver", meta.get("solver", "")),
                     ("celltype_frac_agrees", float(agrees.mean())),
                     ("celltype_n_pcs", int(_patch_celltypist_pca.last_n_comps or 0)),
                     ("celltype_input_scale", kind),
                     ("celltype_renormalised", int(already_log))):
            if k in u:
                del u[k]
            if isinstance(v, str):
                u.create_dataset(k, data=v, dtype=h5py.string_dtype("utf-8"))
            else:
                u.create_dataset(k, data=v)
    vc = pd.Series(calls).value_counts()
    return {"path": path, "organ": organ, "n_cells": int(a.n_obs), "n_genes_used": len(use),
            "n_types_called": int(vc.size), "top_type": str(vc.index[0]),
            "top_frac": float(vc.iloc[0] / len(calls)),
            "frac_agrees": float(agrees.mean()), "model": meta["panel_key"],
            "n_pcs": int(_patch_celltypist_pca.last_n_comps or 0),
            "input_scale": kind}
