# CellPhoneDB interactions, annotated with HSA spatial measurements

Two layers in every file. Columns with **no prefix** are CellPhoneDB's own, carried verbatim
from `interaction_input.csv`. Columns prefixed **`hsa_`** are measured here, on the Human
Spatial Atlas cell-resolution corpus: 1,732 sections that yielded measurements (plus 139
Slide-seq bead sections, reported as a separate stratum), across 36 organs and 2.68 million
measured (pair, section) rows. Columns prefixed **`hsa_sdm_`** add SpatialDM z from all 6,940
deduplicated atlas sections, spots included.

Browse it at **[humanspatialatlas.org/lr_catalogue.html](https://humanspatialatlas.org/lr_catalogue.html)**.

## Files

| file | rows | what it is |
|---|---|---|
| `cpdb_annotation.csv.gz` | 6,003 | every interaction, pooled over all organs, all 60 columns |
| `pairs.csv` | 6,003 | the same table trimmed to the 51 columns the web page reads (43 distance + 8 SpatialDM) |
| `organs.csv` | 97,274 | long form: one row per **measured** (pair, organ) cell |
| `by_organ/<organ>.csv.gz` | 6,003 each, 37 files | every interaction within one organ, measured or not |
| `by_organ_index.csv` | 37 | how many interactions are measurable in each organ |
| `spatialdm_organs.csv` | 239,270 | SpatialDM z per organ, spot-only organs included (see below) |

`pairs.csv` and `organs.csv` join on `pair_id`, which is the row position in `pairs.csv`.

## One row per (interaction, gene pair)

A CellPhoneDB interaction involving a complex expands to one row per gene pair:
`CDH1-ITGA2+ITGB1` is two rows, both carrying the same `interactors` string. The gene pair is
the unit that was measured, and collapsing the two would average two different distances.
2,911 CellPhoneDB rows expand to 6,003.

`id_cp_interaction` is empty in CellPhoneDB's own `interaction_input.csv`, so join on
`interactors` (2,909 distinct) or on `hsa_gene_a` + `hsa_gene_b`. Note that 3,287 of the 6,003
rows share a gene pair with another row, so `(hsa_gene_a, hsa_gene_b)` is **not** a unique key.

## What was measured

For each section, the distance from every cell expressing gene A to the **nearest** cell
expressing gene B, compared with a depth-matched null that preserves how often B is detected.
Sections are pseudoreplicates, so every number aggregates section → (study, organ) → organ,
with the study as the unit.

| column | meaning |
|---|---|
| `hsa_obs_um_median` | observed nearest-partner distance, µm |
| `hsa_null_um_median` | the same distance under the depth-matched null |
| `hsa_ratio_median` | observed / null. Below 1 is closer than chance |
| `hsa_vs_decoy_median` | log2 of that ratio against the section's own median over ~12,900 decoy pairs |
| `hsa_diam_um_median` | the section's nearest-neighbour spacing, for scale |
| `hsa_prev_b_median` | how often gene B is detected — read it beside any distance |
| `hsa_distance_variant` | **which** statistic the distance columns report (see below) |
| `hsa_ct_a_mode`, `hsa_ct_b_mode` | modal cell type expressing each gene, one vote per study |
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
| `hsa_sdm_frac_sig` | fraction of sections with standardised z > 2.576 |

`organs.csv` and `by_organ/*.csv.gz` carry `hsa_sdm_n_sections`, `hsa_sdm_z_median`,
`hsa_sdm_znorm_median` and `hsa_sdm_frac_sig` for that organ. `spatialdm_organs.csv` has every
(pair, organ) with a z, including organs that have spot sections but no cell section and so no
distance (e.g. thymus, testis, thyroid gland).

Read the two statistics side by side. Raw z grows with the number of cells or spots in a section,
which is why the standardised column exists. Because the decoy distribution is right-skewed, a
typical pair's standardised median sits slightly below 0. SpatialDM measures whether A and B
co-vary over a kernel a few cells wide; the distance measures where the nearest partner cell is.
Across pairs the two agree only loosely (Spearman ≈ 0.4). For a homodimer the SpatialDM z is the
gene's own spatial autocorrelation. Organs here follow the catalogue roll-up
(`02_organ_rollup.csv`); sections it leaves unresolved take the organ the atlas organ files use.

## A distance of zero is never a distance of zero

Two different facts produce `hsa_obs_um_median == 0`, and `hsa_distance_variant` says which.

**Homodimers** (18 rows, 17 genes: CDH2/3/5/6/7, GJA1/3/5, GJC1, CADM1, CEACAM6, CHL1, CRLF2,
ESAM, JAM3, L1CAM, MPZL1). When A and B are the same gene, every A-positive cell is its own
nearest B-positive cell, so the standard statistic is 0 in every unit. These rows report the
distance to the nearest **other** positive cell instead — a measure of how tightly the positive
set clusters — and `hsa_distance_variant` names it. All 17 genes come out below 1
(CDH5: 23.4 µm against a 44.3 µm null, ratio 0.66), which is what contiguous tissue looks like.
The unsubstituted columns are kept as `hsa_*_noself_*` for anyone who wants both.

**Co-expression** (9 rows, among them `DSG1-DSC1` and four `COL10A1`–integrin pairs). Over half
the A-positive cells are themselves B-positive, so the nearest B-positive cell *is* that cell.
`hsa_n_ratio_zero` counts the sections where this happened and `hsa_coex_median` gives the
co-expression fraction. Neither case means the two molecules were measured 0 µm apart.

## Measurability is not a yes/no

`hsa_measurability` (pooled) and `hsa_status` (per organ) carry four distinct states:

- `measured` — a number, with its section and study counts beside it
- `on panel but never above the 40-cell floor` — targeted, too few cells expressed them
- `on panel, zero positive units in every section` — targeted, and **measured as absent**
- `not on any panel` — never targeted, so nothing is known either way

The last two are different facts. An interaction absent from a panel is not an interaction
shown to be absent from the tissue. No row is omitted from any file for being unmeasured.

**The study count is a column, not a state.** An organ that measured a pair in two studies is
reported as `measured` with `hsa_n_studies_measured = 2`. Filter on that column if you want a
three-study floor; several organs are thin (cervix has 2 sections, prostate 8), and suppressing
them would have hidden every measurement they carry.

## Caveats

- **Cell-resolution only.** Slide-seq (bead) sections are summarised in two columns
  (`hsa_bead_*`) and otherwise excluded: the median pair has 91 measured sections at cell
  resolution and 2 on beads, and pooling them would average cell diameters with bead pitches.
- **Between-organ variation is not established.** `hsa_het_p_perm` tests whether a pair's
  distance differs between organs, but the same test fires on 36.8% of prevalence-matched
  decoys against 34.0% of real interactions. Treat it as a diagnostic, not as evidence.
- **Ten rows carry no measurement.** Nine are on no spatial panel in either stratum, one
  (`ALB-B2M+FCGRT`) never clears the 40-cell floor. Two of the nine are `C10orf99` pairs lost to
  a symbol-casing mismatch between the gene universe and the panel index; `C10ORF99` appears on
  68 panels but only one is cell resolution, so no cell-stratum result exists for them anyway.

Built by `pipeline/09_annotation.py` from `catalogue_pairs.parquet` and
`catalogue_by_organ.parquet`; the web tables by `pipeline/10_web_payload.py`. Every claim traces
to `6_1_cpdb_distance_catalogue.ipynb`.
