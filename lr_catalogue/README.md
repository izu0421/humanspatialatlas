# CellPhoneDB interactions, annotated with HSA spatial measurements

Two layers in every file. Columns with **no prefix** are CellPhoneDB's own, carried verbatim
from `interaction_input.csv`. Columns prefixed **`hsa_`** are measured here, on the Human
Spatial Atlas cell-resolution corpus: 2,145 sections that yielded measurements (plus 160
Slide-seq bead sections, reported as a separate stratum), across 37 organs and 3.16 million
measured (gene pair, section) rows, decoys included. Columns prefixed **`hsa_sdm_`** add SpatialDM z,
and **`hsa_moran_`** the univariate Moran's I of gene A and of gene B, both from all 7,019
deduplicated atlas sections, spots included.

Browse it at **[humanspatialatlas.org/lr_catalogue.html](https://humanspatialatlas.org/lr_catalogue.html)**.

## Files

| file | rows | what it is |
|---|---|---|
| `cpdb_annotation.csv.gz` | 6,003 | every interaction, pooled over all organs, all 79 columns (`pair_id` first) |
| `pairs.csv` | 6,003 | the same table trimmed to the 61 columns the web page reads (distance, SpatialDM, Moran's I) |
| `organs.csv` | 98,053 | long form: one row per **measured** (pair, organ) cell |
| `by_organ/<organ>.csv.gz` | 6,003 each, 38 files | every interaction within one organ, measured or not; `pair_id` first |
| `by_organ_index.csv` | 38 | how many interactions are measurable in each organ (37 organs plus `unresolved`) |
| `spatialdm_organs.csv` | 239,671 | SpatialDM z per organ, spot-only organs included (see below) |
| `spatialdm_organ_index.csv` | 42 | organs SpatialDM scored: pairs, sections, and whether the organ also has a distance |
| `moran_genes.csv` | 1,354 | Moran's I per gene: sections, organs, median I, I against genes of equal detection |
| `moran_gene_organs.csv` | 54,678 | the same per (gene, organ) |
| `../sections/` | 75 sections | one cell-resolution and one spot section per organ, for the page's tissue view (see below) |

Every table joins on `pair_id`, which is the row position in `pairs.csv`.

## One row per (interaction, gene pair)

A CellPhoneDB interaction involving a complex expands to one row per gene pair:
`CDH1-ITGA2+ITGB1` is two rows, both carrying the same `interactors` string. The gene pair is
the unit that was measured, and collapsing the two would average two different distances.
2,911 CellPhoneDB rows expand to 6,003.

`id_cp_interaction` is empty in CellPhoneDB's own `interaction_input.csv`, so join on
`interactors` (2,909 distinct) or on `hsa_gene_a` + `hsa_gene_b`. Note that 4,264 of the 6,003
rows share a gene pair with another row (2,716 distinct gene pairs), so `(hsa_gene_a, hsa_gene_b)` is **not** a unique key.

## What was measured

For each section, the distance from every cell expressing gene A to the **nearest** cell
expressing gene B, compared with a null that places the same number of B-positive cells at random
among the section's cells with any detected transcript. The null ignores tissue compartments, so two
unrelated genes that share a compartment also come out below 1: the median decoy pair has a ratio of
0.98. The medians and quartiles are over measured sections, so a study with many sections weighs
more; study-level aggregation is used only for the between-organ test.

| column | meaning |
|---|---|
| `hsa_obs_um_median` | observed nearest-partner distance, µm |
| `hsa_null_um_median` | the same distance under the random-placement null |
| `hsa_ratio_median` | observed / null. Below 1 is closer than random placement |
| `hsa_vs_decoy_median` | that ratio minus the median ratio of the section's measured decoy pairs (a difference, not a log; at least 20 decoys, median about 110 per section); negative = closer than unrelated gene pairs. Decoys are random re-pairings of ligand-side and receptor-side genes within the same interaction class, annotated and self pairs excluded |
| `hsa_diam_um_median` | the section's median nearest-neighbour spacing between units, for scale |
| `hsa_coex_median` | co-expression: Jaccard index of the A-positive and B-positive cell sets |
| `hsa_prev_b_median` | how often gene B is detected — read it beside any distance |
| `hsa_distance_variant` | **which** statistic the distance columns report (see below) |
| `hsa_ct_a_mode`, `hsa_ct_b_mode` | most frequent CellTypist label among the cells expressing each gene, one vote per study; not corrected for cell-type abundance, so common types dominate |
| `hsa_ct_link_top` | the most frequent cell-type link, per-organ files only |
| `hsa_n_sections_measured`, `hsa_n_studies_measured`, `hsa_n_organs_measured` | support |

Distances are not comparable between pairs without their prevalence: a frequently detected
partner is nearer by construction, and within a section Spearman(`prev_b`, `obs_um`) = −0.94.
**Do not rank interactions on `hsa_obs_um_median`** — use `hsa_ratio_median` or
`hsa_vs_decoy_median`, which divide that out.

## SpatialDM z, a second reading on every section

The distance needs cell resolution. SpatialDM's global bivariate Moran z does not, so it is scored
on every deduplicated atlas section, spots included (Visium, Visium HD, Stereo-seq, Slide-seq, and
the cell platforms), and joined here as its own block of `hsa_sdm_*` columns by
`pipeline/10b_spatialdm_payload.py`. It is never pooled into the distance statistics.

| column | meaning |
|---|---|
| `hsa_sdm_n_sections`, `hsa_sdm_n_studies`, `hsa_sdm_n_organs` | sections with a finite z for this gene pair |
| `hsa_sdm_z_median`, `hsa_sdm_z_q1`, `hsa_sdm_z_q3` | raw SpatialDM z across those sections |
| `hsa_sdm_znorm_median` | z standardised against the same section's decoy pairs, (z − decoy mean) / decoy sd; the statistic Fig. 2b uses |
| `hsa_sdm_frac_sig` | fraction of sections with standardised z > 2.576; decoy pairs cross it in 2.1% of their sections |

`organs.csv` and `by_organ/*.csv.gz` carry `hsa_sdm_n_sections`, `hsa_sdm_z_median`,
`hsa_sdm_znorm_median` and `hsa_sdm_frac_sig` for that organ. `spatialdm_organs.csv` has every
(pair, organ) with a z, including organs that have spot sections but no cell section and so no
distance (e.g. thymus, testis, thyroid gland).

Read the two statistics side by side. Raw z grows with the number of cells or spots in a section,
which is why the standardised column exists. Higher means A and B co-vary more. 0 is the decoy
*mean*; decoys are right-skewed, so the median decoy pair sits at −0.18 and the median annotated
pair at −0.15. SpatialDM measures whether A and B co-vary over a kernel a few cells wide; the
distance measures where the nearest partner cell is. Across pairs the two agree only loosely
(Spearman ≈ −0.4 between `hsa_sdm_znorm_median` and `hsa_vs_decoy_median`, negative because a closer
pair has a lower vs_decoy). For a homodimer the SpatialDM z is the gene's own spatial
autocorrelation, standardised against cross-gene decoys, so it is not comparable with other rows. Organs here follow the catalogue roll-up
(`02_organ_rollup.csv`); sections it leaves unresolved take the organ the atlas organ files use.

## Moran's I, each gene on its own

`pipeline/10c_moran_payload.py` adds the univariate Moran's I of gene A and of gene B, scored per
(gene, section) on the same 6,940 sections as SpatialDM. It asks whether one gene's expression is
spatially clustered (patches, layers, compartments), whatever its partner does.

| column | meaning |
|---|---|
| `hsa_moran_{a,b}_n_sections` | sections where the gene was detected (I is undefined where it never is) |
| `hsa_moran_{a,b}_I_median`, `_I_q1`, `_I_q3` | Moran's I across those sections |
| `hsa_moran_{a,b}_resid_median` | I minus the running median of I among genes detected about as often in the same section; above 0 = more clustered than its detection rate predicts |

Raw I rises with detection rate (Spearman +0.71 across (gene, section) rows); the residual removes
that (Spearman −0.01). `organs.csv` and `by_organ/*.csv.gz` carry `hsa_moran_{a,b}_I_median` and
`hsa_moran_{a,b}_resid_median` for that organ.

## Representative sections, the picture behind the numbers

Clicking a pair on the page draws it in a real tissue section: every cell (or spot) of the section
as a grey dot, the ones expressing gene A in blue, gene B in pink, both in black. Built by
`pipeline/10d_section_payload.py` into `sections/`.

**Which section.** One cell-resolution section and one spot section per organ, 77 in all
(37 cell: 19 Xenium, 9 Visium HD segmented cells, 5 CosMx, 3 Atera, 1 STARmap; 40 spot: 39 Visium and 1 other array).

| kind | rule |
|---|---|
| cell | the organ's measured cell-resolution section with the most measured pairs; a healthy section is preferred when it measures at least 90% as many pairs as the best one |
| spot | the organ's Visium section with the most catalogue genes detected, with no preference for healthy tissue (35 of the 40 are diseased) |

Urethra and vagina have a cell section only; soft tissue, testis, thymus,
thyroid gland and uterus have a spot section only. 6,000 of the 6,003 gene pairs have both genes
in at least one of the 77 sections (median 57 sections per pair); the page opens the section of
the organ filter if one is set, otherwise the organ where the most sections measured the pair.

**What is drawn.** At most 15,000 units per section, a uniform random sample (seed 0) when the
section is larger: 35 sections are sampled, 40 are drawn whole. A sampled picture is therefore
sparser than the tissue, and the distance between two dots in it is not the measured distance.
The counts in the legend and the distances in the sentence under the picture are over the
**whole** section, taken from the same `04_measure` rows that feed the catalogue (cells) or from
the section's SpatialDM scores (spots). They describe that one section; the tiles above the
picture are medians over every section.

**Files.**

| file | content |
|---|---|
| `index.json` | gene list (1,354), the selection rule, and one record per section: organ, technology, accession, disease state, units in the section and drawn, micron scale, which genes it carries |
| `<id>.json` | byte offset of every gene in `<id>.bin`, and the section's own numbers per pair (cells: `n_a, n_b, n_both, obs_um, null_um, ratio, vs_decoy, status`; spots: `z, z_norm`) |
| `<id>.bin` | coordinates as interleaved little-endian uint16 x, y (one scale for both axes), then one block per gene: the drawn units with a non-zero count, as a bitmap (least significant bit first) or as sorted uint16 indices, whichever is smaller |

The page reads a `.bin` with HTTP Range requests, so a click costs the coordinates plus two gene
blocks (about 60 kB) and never the whole file (35.5 MB over all sections). A unit counts as
expressing a gene when its raw count is above zero, the same rule as the distance measurement.

## A distance of zero is never a distance of zero

Two different facts produce `hsa_obs_um_median == 0`, and `hsa_distance_variant` says which.

**Homodimers** (18 rows, 17 genes: CDH2/3/5/6/7, GJA1/3/5, GJC1, CADM1, CEACAM6, CHL1, CRLF2,
ESAM, JAM3, L1CAM, MPZL1; L1CAM appears twice, and the CRLF2 row is the CRLF2-CRLF2+IL7R receptor
complex). When A and B are the same gene, every A-positive cell is its own
nearest B-positive cell, so the standard statistic is 0 in every unit. These rows report the
distance to the nearest **other** positive cell instead — a measure of how tightly the positive
set clusters — and `hsa_distance_variant` names it. Their `hsa_vs_decoy_median` is the same
noself ratio minus the median noself ratio of the section's decoys. All 17 genes come out below 1
(CDH5: 26.8 µm against a 44.5 µm null, ratio 0.70), which is what contiguous tissue looks like.
The unsubstituted columns are kept as `hsa_*_noself_*` for anyone who wants both.

**Co-expression.** In a section where over half the A-positive cells are themselves B-positive,
the nearest B-positive cell *is* that cell and the distance is 0. `hsa_n_ratio_zero` counts those
sections per row. No pooled row is 0 any more (DSG1-DSC1 is the most frequent, in 21 of its 68
sections); within single organs, 316 measured (pair, organ) cells are 0, e.g. DSG1-DSC1 in skin and
GLS2-GRIN1 in brain. Neither case means the two molecules were measured 0 µm apart.

## Measurability is not a yes/no

`hsa_measurability` (pooled) and `hsa_status` (per organ) carry four distinct states:

- `measured` — a number, with its section and study counts beside it (zero-detected occurs only
  per organ, so the pooled column has three of the states)
- `on panel but never above the 40-cell floor` — targeted, too few cells expressed them
- `on panel, zero positive units in every section` — targeted, and **measured as absent**
- `not on any panel` — never targeted, so nothing is known either way

The last two are different facts. An interaction absent from a panel is not an interaction
shown to be absent from the tissue. No row is omitted from any file for being unmeasured.

**The study count is a column, not a state.** An organ that measured a pair in two studies is
reported as `measured` with `hsa_n_studies_measured = 2`. Filter on that column if you want a
three-study floor; several organs are thin (cervix has 2 sections, prostate 9), and suppressing
them would have hidden every measurement they carry.

## Caveats

- **Prevalence-blocked sections.** Where gene B is detected in 40% or more of units the
  nearest-neighbour estimator saturates, so the section is not measured and is not counted in the
  not-measured columns either.
- **Cell-resolution only.** Slide-seq (bead) sections are summarised in two columns
  (`hsa_bead_*`) and otherwise excluded: the median pair has 157 measured sections at cell
  resolution and 2 on beads, and pooling them would average cell diameters with bead pitches.
- **Between-organ variation is not established.** `hsa_het_p_perm` tests whether a pair's
  distance differs between organs, but the same test fires (p < 0.05) on 23.7% of decoys against
  24.9% of real interactions. Treat it as a diagnostic, not as evidence.
- **Six rows carry no cell-resolution measurement.** Five are on no cell-resolution panel
  (C10orf99-GPR15, C10orf99-SUSD2, MT-RNR2-FPR2, GNRH1-GNRHR2, GNRH2-GNRHR2; GNRH1-GNRHR2 has a
  bead measurement in 4 sections) and one, CGA+CGB1-LHCGR (gene pair CGB1-LHCGR), never clears the
  40-cell floor. All six still carry SpatialDM z.

Built by `pipeline/09_annotation.py` from `catalogue_pairs.parquet` and
`catalogue_by_organ.parquet`; the web tables by `pipeline/10_web_payload.py`,
`pipeline/10b_spatialdm_payload.py` and `pipeline/10c_moran_payload.py`; the representative
sections by `pipeline/10d_section_payload.py`.
