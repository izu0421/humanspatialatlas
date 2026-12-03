# Figure legend style

Taken from the group's own manuscript, `250210_main_text.docx` (the GPR85 paper), which
is the house style every legend here follows.

## Title line

    **Figure 3 – Integrated deorphanization proposes acetylcholine as the endogenous ligand for GPR85:**

- `Figure N`, `Extended Data Figure N`, `Supplementary Figure N`
- an EN DASH (`–`), not an em dash, and not a hyphen
- the title states the finding where there is one and names the subject where the figure
  is a method or a panel of controls, e.g. `Figure 2 – Deorphanization capabilities of
  spatial transcriptomics:`
- it ends in a COLON, because the panel descriptions that follow complete the sentence
- `sync_captions.py` writes this line from `FIGURES` in `hsa/manuscript.py`; do not hand-edit it

## Panel paragraphs

One paragraph per panel, opened by its letter and a close parenthesis, exactly as Word
numbers them in the docx: `a)`, `b)`, and `c, d)` for a pair of panels that share a
description. Panels are described, not interpreted: name the quantity and the axis it is
on, then the keys that make the drawing readable.

**Do not open with the kind of plot.** A reader can see that it is a bar plot. `Bar plot of
samples per archive, x-axis` spends its first three words on what the eye already has; what
the reader cannot see is which archives, on what scale, and what the colour means. Lead
with the quantity:

    a) The assembly pipeline, drawn as a cycle around the atlas it maintains.

    b) Samples per archive, x-axis on a log scale, for the eight archives contributing the
    most with all others pooled, y-axis; colour separates primary deposition repositories
    from general-purpose hosts, see key.

    c) Measured units per tissue, x-axis on a log scale, for the fifteen tissues carrying
    the most, y-axis; colour indicates the fraction of those units measured at single-cell
    resolution, see right colour bar.

A panel that repeats another takes `As in (b), stratified by interaction class, x-axis.`
How a mark is to be read still belongs in the legend, because it cannot be seen: `solid
boxes are observed and hatched grey boxes are a null`, `the open circle marks the
saturation point`, `the dashed line at 2,000 genes separates targeted panels from
whole-transcriptome assays`. Keys are pointed at where they sit: `see key`, `see bottom
legend`, `see right colour bar`. Abbreviations are defined where first used:
`acetylcholine, ACh`.

Why a panel was drawn a particular way belongs in the Results or the Methods, never in
the legend. A number belongs in the legend only when it says what is drawn (an n, a
threshold, what a dashed line marks).

## Closing statistics sentence

Each legend ends with one unlettered paragraph naming every test and summary in it, in
the docx's own words:

- `Reported p-values when comparing two groups were calculated based on Mann-Whitney
  U-test (non-parametric).` (`or Wilcoxon's when paired, indicated by connecting dashed
  lines.`)
- `Reported FDR for enrichment analysis was calculated based on the Fisher Exact test.`
- `Reported correlations were computed using Pearson's method.`
- `Box plots represent median and interquartile range.`
- `Bar heights represent arithmetic mean with error bars denoting standard error.`

A legend with no test and no summary statistic carries no closing sentence.
