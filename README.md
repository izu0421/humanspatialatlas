# Manuscript figures

One notebook per figure. Each notebook reads only from the tables in
`lr_atlas/bench/` and `structural_modelling/results/`, draws the figure, writes
`figures/<NAME>.png`, `.pdf` and `.svg`, and ends with the figure legend as a markdown
cell. The manuscript page reads that cell, so a legend cannot drift from the panels it
describes.

## Shared modules

| file | what it holds |
|---|---|
| `figstyle.py` | house style: bold lowercase panel letters outside the axes, no panel titles, palette, significance markers, `save()` |
| `schematic.py` | line-glyph primitives for the pipeline and interaction-class schematics |

## Main figures

| notebook | figure | environment |
|---|---|---|
| `fig1_atlas.ipynb` | Figure 1 — the atlas and the agents that assembled it | `hsa` |
| `fig2_ligand_receptor.ipynb` | Figure 2 — one proximity statistic, four interaction classes | `hsa` |
| `fig3_benchmark.ipynb` | Figure 3 — folding engine, agentic triage and the orphan screen | `structmod` |

## Extended data figures

| notebook | figure | environment |
|---|---|---|
| `edf5_interaction_range.ipynb` | EDF5 — physical range sets what proximity can detect | `hsa` |
| `edf6_method_replication.ipynb` | EDF6 — a second method scores the same pairs the same way | `hsa` |
| `edf2_platform_saturation.ipynb` | EDF2 — where each platform saturates | `hsa` |
| `edf3_statistic_components.ipynb` | EDF3 — which component each class leans on | `hsa` |
| `edf4_range_families.ipynb` | EDF4 — interaction range across signalling families | `hsa` |
| `edf8_recurrence_null.ipynb` | EDF8 — the recurrence screen is a negative result, and why | `hsa` |
| `edf10_benchmark_validity.ipynb` | EDF10 — study bias in the folding benchmark, and the replacement | `structmod` |
| `edf7_coexpression_confound.ipynb` | EDF7 — same-cell co-expression confounds proximity | `hsa` |
| `edf8_recurrence_null.ipynb` | EDF9 — recurrence barely separates pairs from decoys | `hsa` |

`edf8_recurrence_null.ipynb` draws two figures, EDF8 and EDF9; the page finds each
legend by its own label.

## Text

`MANUSCRIPT.md` holds the abstract, main text, results, discussion and methods. Figure
legends live with their figures, not here.

## Rebuilding

```bash
micromamba run -n hsa jupyter nbconvert --to notebook --execute --inplace fig1_atlas.ipynb
micromamba run -n structmod jupyter nbconvert --to notebook --execute --inplace fig3_benchmark.ipynb
# then rebuild the web page, which copies the figures and reads the legends
micromamba run -n hsa python -c "import sys; sys.path.insert(0, '../hsa'); from hsa import manuscript; manuscript.build()"
```
