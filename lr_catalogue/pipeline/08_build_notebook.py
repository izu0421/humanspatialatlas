"""Generate 6_1_cpdb_distance_catalogue.ipynb -- the figure notebook every claim traces to.

Plain notebook, one small step per cell, explicit paths, table displayed at the end of a cell.
Figures follow the user's own paper: bold lowercase panel letters outside the top-left, no title on
the panel, the statistic on the plot, the test named in the legend text below.
"""
import json
import sys
from pathlib import Path

OUT = Path("/data/yzy21/yy/space_agent/lr_atlas")
NB = OUT / "6_1_cpdb_distance_catalogue.ipynb"

CELLS = []


def _src(text):
    # nbformat stores source as a list of lines WITH their newlines; split("\n") drops them and
    # the whole cell arrives at the kernel as one line, which is a SyntaxError on the first
    # import. splitlines(keepends=True) keeps every newline but the last.
    return text.strip().splitlines(keepends=True)


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": _src(text)})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": _src(text)})


md("""
# CellPhoneDB ligand-receptor distances across the HSA cell-resolution corpus

For every CellPhoneDB interaction, how far an A-positive cell sits from the nearest B-positive
cell, across 1,534 de-duplicated spatial sections (197.2M cells and beads, 313 study units,
36 organs), against a prevalence-matched permutation null and against each section's own decoy
pairs.

**What this is not.** It is not evidence that an interaction occurs. Spatial co-expression does not
discriminate canonical ligand-receptor pairs in this corpus (AUROC 0.589 spatial against 0.588
abundance-only over 6,188 sections), and this measurement is built from the same signal. The raw
micron distance is close to a pure readout of how commonly the partner gene is detected, so it is
never read alone and never sorted across pairs.

Pipeline: `cpdb/01_sections.py` -> `cpdb/03_panel.py` -> `cpdb/04_measure.py` ->
`cpdb/05_catalogue.py` -> `cpdb/06_class_effects.py` -> `cpdb/07_residual_checks.py`.
Design and every measured justification: `design/cpdb_catalogue_spec.md`.
""")

code("""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CPDB = Path("/data/yzy21/yy/space_agent/lr_atlas/cpdb")
FIG = Path("/data/yzy21/yy/space_agent/lr_atlas/figures")
FIG.mkdir(exist_ok=True)

mpl.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "legend.frameon": False})


def panel_letter(ax, letter, dx=-0.13, dy=1.06):
    \"\"\"Bold lowercase letter outside the top-left of the axes. No title on the panel itself.\"\"\"
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            ha="left", va="bottom")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "NS"
""")

md("""
## 1 The corpus

Four screens, each printed with the count it changes. The third matters most: 77 sections are
byte-identical re-deposits of another section, 28 fingerprint groups carry conflicting tissue
labels, and one section is deposited twenty times under a single tissue label.
""")

code("""
sections = pd.read_csv(CPDB / "sections.csv", low_memory=False)
organ_rollup = pd.read_csv(CPDB / "02_organ_rollup.csv")
sections = sections.merge(organ_rollup[["uberon", "organ"]], on="uberon")
dropped = pd.read_csv(CPDB / "sections_dropped.csv", low_memory=False)

print("sections kept      ", len(sections))
print("units              ", f"{sections.n_units.sum():,.0f}")
print("study units        ", sections.study_id.nunique())
print("UBERON terms       ", sections.uberon.nunique(), "->", sections.organ.nunique(), "organs")
sections.groupby(["technology", "stratum"]).agg(
    sections=("path", "size"), units=("n_units", "sum"),
    study_units=("study_id", "nunique")).sort_values("sections", ascending=False)
""")

code("""
organ_summary = sections.groupby("organ").agg(
    sections=("path", "size"), study_units=("study_id", "nunique"),
    uberon_terms=("uberon", "nunique"), units=("n_units", "sum")).sort_values(
    "sections", ascending=False)
organ_summary["testable"] = np.where(organ_summary.study_units >= 3,
                                     "tested", "untested: <3 study units")
print("organs clearing the 3-study floor:", int((organ_summary.study_units >= 3).sum()),
      "of", len(organ_summary), "covering",
      int(organ_summary[organ_summary.study_units >= 3].sections.sum()), "sections")
organ_summary
""")

code("""
probe = pd.read_csv(CPDB / "sections_probe.csv", low_memory=False)
probe = probe.dropna(subset=["nn_full"])
probe["spacing_ratio"] = probe.nn_full / probe.dens_spacing

fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9))

ax = axes[0]
passing = probe[probe.frac_nn_lt1um <= 0.05]
failing = probe[probe.frac_nn_lt1um > 0.05]
ax.scatter(passing.dens_spacing, passing.nn_full, s=5, c="#3b6ea5",
           alpha=0.45, lw=0, label="passes (n=%d)" % len(passing))
ax.scatter(failing.dens_spacing, failing.nn_full, s=16, c="#c23b22",
           alpha=0.9, lw=0, label="fails (n=%d)" % len(failing))
lims = [0.05, 200]
ax.plot(lims, lims, color="0.4", lw=0.7, ls="--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("spacing implied by density, sqrt(area / n)  (um)")
ax.set_ylabel("measured median NN distance (um)")
ax.legend(loc="upper left", fontsize=6.5)
panel_letter(ax, "a")

ax = axes[1]
ax.hist(np.clip(probe.frac_nn_lt1um, 0, 0.6), bins=60, color="#3b6ea5")
ax.axvline(0.05, color="#c23b22", lw=1.0)
ax.set_yscale("log")
ax.set_xlabel("fraction of units with a neighbour inside 1 um")
ax.set_ylabel("sections")
ax.annotate("threshold 0.05\\nworst passing %.4f\\nbest failing %.4f"
            % (passing.frac_nn_lt1um.max(), failing.frac_nn_lt1um.min()),
            xy=(0.40, 0.72), xycoords="axes fraction", fontsize=6.5)
panel_letter(ax, "b")

ax = axes[2]
ax.scatter(probe.nn_spacing, probe.nn_full, s=5, c="#777777", alpha=0.4, lw=0)
ax.scatter(failing.nn_spacing, failing.nn_full, s=16, c="#c23b22", alpha=0.9, lw=0)
ax.plot([0.05, 200], [0.05, 200], color="0.4", lw=0.7, ls="--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("ledger nn_spacing, 20,000-point subsample (um)")
ax.set_ylabel("full-data median NN distance (um)")
panel_letter(ax, "c")

fig.tight_layout()
fig.savefig(FIG / "cpdb_f01_corpus_geometry.png", bbox_inches="tight")
plt.show()
""")

md("""
**Figure 1. The geometry screen, and why the ledger column cannot replace it.**
(**a**) Measured median nearest-neighbour distance against the spacing the section's own density
implies. Sections on the diagonal are physically sensible; the 45 rejected sections sit one to two
orders of magnitude below it, which is what a collapsed z-plane or a merged duplicate frame looks
like. (**b**) The screen statistic. Every passing section has at most 4.9% of units with a
neighbour inside 1 µm and every failing section at least 5.3%, a 2× margin around the threshold.
(**c**) The ledger's `nn_spacing` is a 20,000-point subsample and overstates spacing on exactly the
pathological sections, by up to 30-fold; rejected sections (red) lie far off the diagonal. Screening
on it would have passed all 45.
""")

md("""
## 2 The distance in microns is a detection-rate number

This is the single most important property of the measurement and the reason the catalogue's
headline column is a ratio, not a distance. The expected nearest-neighbour distance to `n_b` points
in area S scales as sqrt(S / n_b), so any correct measurement must be anti-correlated with partner
prevalence. The question is only whether anything survives dividing it out.
""")

code("""
shards = sorted((CPDB / "rows_full").glob("*.parquet"))
rows = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
rows = rows.merge(sections[["path", "technology", "stratum", "organ", "study_id", "diam_um"]],
                  on="path", how="left")
rows["prev_b"] = rows.n_b / rows.n_cells_measured
rows["obs_diam"] = rows.obs_um / rows.diam_um
measured = rows[rows.status.isin(["measured", "same_cell_dominated"])]
print("on-panel rows", f"{len(rows):,}", "| measured", f"{len(measured):,}")
rows.status.value_counts()
""")

code("""
def per_section_rho(frame, col):
    out = {}
    for path, g in frame.groupby("path"):
        if len(g) > 20:
            out[path] = stats.spearmanr(g.prev_b, g[col]).statistic
    return pd.Series(out).dropna()


rho_obs = per_section_rho(measured, "obs_um")
rho_diam = per_section_rho(measured, "obs_diam")
rho_ratio = per_section_rho(measured, "ratio")
summary_rho = pd.DataFrame({
    "obs_um": rho_obs.describe(percentiles=[0.1, 0.5, 0.9]),
    "obs_diam": rho_diam.describe(percentiles=[0.1, 0.5, 0.9]),
    "ratio": rho_ratio.describe(percentiles=[0.1, 0.5, 0.9])}).round(3)
summary_rho
""")

code("""
calibration = pd.read_csv(CPDB / "prevalence_calibration.csv")

fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9))

ax = axes[0]
busiest = measured.path.value_counts().idxmax()
one = measured[measured.path == busiest]
ax.scatter(one.prev_b, one.obs_um, s=3, c="#3b6ea5", alpha=0.25, lw=0)
grid = np.logspace(np.log10(one.prev_b.min()), np.log10(one.prev_b.max()), 50)
fit = np.polyfit(np.log(one.prev_b), np.log(one.obs_um.clip(lower=0.1)), 1)
ax.plot(grid, np.exp(fit[1]) * grid ** fit[0], color="#c23b22", lw=1.2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("partner prevalence, n_b / n_cells")
ax.set_ylabel("median distance to nearest B+ cell (um)")
ax.annotate("one section, n=%d pairs\\nslope %.3f\\nsqrt law predicts -0.5\\nSpearman %.3f"
            % (len(one), fit[0], stats.spearmanr(one.prev_b, one.obs_um).statistic),
            xy=(0.04, 0.06), xycoords="axes fraction", fontsize=6.5)
panel_letter(ax, "a")

ax = axes[1]
for vals, lab, col in [(rho_obs, "obs_um", "#c23b22"),
                       (rho_diam, "obs_um / diameter", "#e08c3b"),
                       (rho_ratio, "ratio = obs / null", "#3b6ea5")]:
    ax.hist(vals, bins=40, histtype="step", lw=1.3, color=col,
            label="%s  median %.3f" % (lab, vals.median()))
ax.axvline(0, color="0.5", lw=0.7)
ax.set_xlabel("within-section Spearman with partner prevalence")
ax.set_ylabel("sections")
ax.legend(loc="upper left", fontsize=6.3)
panel_letter(ax, "b")

ax = axes[2]
lab = calibration.iloc[:, 0].astype(str)
ax.bar(range(len(calibration)), calibration.decoy_median_ratio, color="#3b6ea5", width=0.7)
ax.axhline(1.0, color="0.4", lw=0.7, ls="--")
ax.axvline(3.5, color="#c23b22", lw=1.0)
ax.set_xticks(range(len(calibration)))
ax.set_xticklabels(lab, rotation=40, ha="right", fontsize=6.2)
ax.set_xlabel("partner prevalence band")
ax.set_ylabel("decoy median ratio")
ax.annotate("blocked ->", xy=(3.6, 0.55), fontsize=6.5, color="#c23b22")
panel_letter(ax, "c")

fig.tight_layout()
fig.savefig(FIG / "cpdb_f02_prevalence.png", bbox_inches="tight")
plt.show()
""")

md("""
**Figure 2. The micron distance is prevalence, and the gate is calibrated on the decoys.**
(**a**) In the single section carrying the most measurable pairs, the median distance to the nearest
partner-positive cell falls with partner prevalence at close to the exponent −0.5 that
nearest-neighbour geometry demands: it is a density measurement, not a biological one.
(**b**) Across sections, `obs_um` and the diameter-normalised `obs_diam` are both almost perfectly
rank-determined by prevalence — dividing by section diameter changes nothing, because it is one
constant per section — while the permutation ratio is close to independent of it. This is why the
catalogue forbids ranking pairs on microns. (**c**) The prevalence gate is not a chosen threshold:
the decoy median ratio stays within 2.5% of 1 up to 25% prevalence, falls to 0.90 by 40%, and
collapses to 0 above it, where a partner-positive cell is always adjacent. Rows above 0.40 are
blocked before the query, so a blocked row is "not measured" and never a value filtered out for
being extreme.
""")

md("""
## 3 What survives its own placebo

A class effect is only a result if it is larger than what the same machinery produces on pairs that
cannot be real. For every class, one decoy row matched on (log n_a, log n_b, log co-expression) is
drawn for each annotated row in the same section, the class effect is recomputed on that placebo
class, and the exercise is repeated over 20 draws. The placebo's 5th-95th percentiles are the
interval the real effect has to clear.
""")

code("""
class_effects = pd.read_csv(CPDB / "class_effects.csv")
print(class_effects.verdict.value_counts().to_string())
print()
print("placebo floor: median |bias| %.4f, p95 %.4f"
      % (class_effects.placebo_median.abs().median(),
         class_effects.placebo_median.abs().quantile(0.95)))
print("median |class effect|: %.4f" % class_effects.effect_vs_decoy.abs().median())
class_effects[class_effects.verdict.str.startswith("clears")][
    ["classification", "n_pairs", "n_studies", "effect_vs_decoy",
     "placebo_p5", "placebo_p95"]].round(4)
""")

code("""
top = class_effects.reindex(
    class_effects.effect_vs_decoy.abs().sort_values(ascending=False).index).head(22)
top = top.iloc[::-1]
y = np.arange(len(top))

fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.0),
                         gridspec_kw={"width_ratios": [1.45, 1]})

ax = axes[0]
ax.barh(y, top.effect_vs_decoy, color=np.where(top.verdict.str.startswith("clears"),
                                               "#3b6ea5", "#bcbcbc"), height=0.68)
for i, r in enumerate(top.itertuples()):
    ax.plot([r.placebo_p5, r.placebo_p95], [i, i], color="#c23b22", lw=1.6, solid_capstyle="butt")
ax.axvline(0, color="0.4", lw=0.7)
ax.set_yticks(y)
ax.set_yticklabels(["%s  (%d pairs)" % (c[:44], n)
                    for c, n in zip(top.classification, top.n_pairs)], fontsize=6.3)
ax.set_xlabel("class effect: ratio minus the section's own decoy median")
ax.annotate("red bar, 5th-95th percentile of the\\ncovariate-matched placebo for that class",
            xy=(0.03, 0.03), xycoords="axes fraction", fontsize=6.4, color="#c23b22")
panel_letter(ax, "a", dx=-0.52)

ax = axes[1]
adhesion = class_effects[class_effects.classification.str.startswith("Adhesion")]
other = class_effects[~class_effects.classification.str.startswith("Adhesion")]
has_tech = {"effect_Xenium", "effect_CosMx"} <= set(class_effects.columns)
if has_tech:
    ax.scatter(other.effect_Xenium, other.effect_CosMx, s=14, c="#bcbcbc", lw=0,
               label="other classes")
    ax.scatter(adhesion.effect_Xenium, adhesion.effect_CosMx, s=26, c="#c23b22", lw=0,
               label="adhesion (n=%d)" % len(adhesion))
    lim = np.nanpercentile(np.abs(np.r_[class_effects.effect_Xenium.values,
                                        class_effects.effect_CosMx.values]), 98)
    ax.plot([-lim, lim], [-lim, lim], color="0.5", lw=0.7, ls="--")
    ax.axhline(0, color="0.8", lw=0.6)
    ax.axvline(0, color="0.8", lw=0.6)
    ax.set_xlabel("class effect, Xenium only")
    ax.set_ylabel("class effect, CosMx only")
    agree = np.sign(adhesion.effect_Xenium) == np.sign(adhesion.effect_CosMx)
    ax.annotate("adhesion classes agreeing in sign\\nbetween technologies: %d of %d"
                % (int(agree.sum()), int(agree.notna().sum())),
                xy=(0.04, 0.90), xycoords="axes fraction", fontsize=6.5)
    ax.legend(loc="lower right", fontsize=6.5)
panel_letter(ax, "b")

fig.tight_layout()
fig.savefig(FIG / "cpdb_f03_class_effects.png", bbox_inches="tight")
plt.show()
""")

md("""
**Figure 3. Most class effects do not clear the bias the method manufactures.**
(**a**) The 22 largest class effects, each with the 5th-95th percentile interval of its own
covariate-matched placebo class in red. Blue bars clear that interval; grey bars do not and are
reported as having no result. The placebo is drawn from decoy pairs matched within the same section
on positive-cell counts and co-expression, so its spread is the bias the estimator produces on
pairs that cannot interact. (**b**) The same class effects computed on Xenium sections alone
against CosMx sections alone. Adhesion classes (red) do not agree in sign between the two
technologies, which is why they are reported as untestable by this method rather than as a result:
for an adhesion pair, same-cell co-expression is a mediator of the biology, not a confound to
remove, and the three defensible ways of handling a cell that expresses both partners give three
different answers.
""")

md("""
## 4 Does the distance vary between tissues?

Tissue is nested in study in this corpus, so comparing per-organ medians tests the study, not the
tissue. The test permutes whole study units across organs, which matches every organ's group count
by construction.
""")

code("""
catalogue = pd.read_parquet(CPDB / "catalogue_pairs.parquet")
by_organ = pd.read_parquet(CPDB / "catalogue_by_organ.parquet")
print(catalogue.measurability.value_counts().to_string())
print()
print(catalogue.het_status.fillna("no strata").value_counts().to_string())
tested = catalogue[catalogue.het_status == "tested"]
print()
print("heterogeneity p<0.05:  annotated %.3f   decoy %.3f   (null rate 0.05)"
      % ((tested[~tested.is_decoy].het_p_perm < 0.05).mean(),
         (tested[tested.is_decoy].het_p_perm < 0.05).mean()))
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9))

ax = axes[0]
bins = np.linspace(0, 1, 21)
for sub, lab, col in [(tested[~tested.is_decoy], "annotated", "#3b6ea5"),
                      (tested[tested.is_decoy], "decoy", "#bcbcbc")]:
    ax.hist(sub.het_p_perm, bins=bins, histtype="step", lw=1.4, density=True,
            color=col, label="%s (n=%d)" % (lab, len(sub)))
ax.axhline(1.0, color="#c23b22", lw=0.9, ls="--")
ax.set_xlabel("permutation p, between-organ variance of study means")
ax.set_ylabel("density")
ax.legend(loc="upper right", fontsize=6.5)
ax.annotate("dashed line, the uniform null", xy=(0.04, 0.05),
            xycoords="axes fraction", fontsize=6.4, color="#c23b22")
panel_letter(ax, "a")

ax = axes[1]
ann_t = tested[~tested.is_decoy].dropna(subset=["het_excess"])
dec_t = tested[tested.is_decoy].dropna(subset=["het_excess"])
parts = [np.log2(ann_t.het_excess.clip(0.05, 20)), np.log2(dec_t.het_excess.clip(0.05, 20))]
bp = ax.boxplot(parts, widths=0.55, showfliers=False, patch_artist=True)
for patch, col in zip(bp["boxes"], ["#3b6ea5", "#bcbcbc"]):
    patch.set_facecolor(col)
    patch.set_linewidth(0.7)
for med in bp["medians"]:
    med.set_color("black")
    med.set_linewidth(1.0)
ax.axhline(0, color="#c23b22", lw=0.9, ls="--")
ax.set_xticks([1, 2])
ax.set_xticklabels(["annotated", "decoy"])
ax.set_ylabel("log2 (observed / permuted between-organ variance)")
if len(ann_t) and len(dec_t):
    p = stats.mannwhitneyu(ann_t.het_excess, dec_t.het_excess).pvalue
    ax.annotate(stars(p), xy=(1.5, np.nanpercentile(parts[0], 92)), ha="center", fontsize=9)
panel_letter(ax, "b")

ax = axes[2]
counts = by_organ.status.value_counts()
order = ["not on any panel here", "below the 40-cell floor here",
         "on panel here, zero positive units in every section", "measured"]
# every observed state must be IN this list: an order list that silently drops a state turns a
# "no cell is omitted" panel into one that omits a whole category. The zero-detected state was
# missing from it until the study-floor state was removed.
missing = sorted(set(counts.index) - set(order))
assert not missing, "panel c would drop these states: %s" % missing
order = [o for o in order if o in counts.index]
ax.barh(range(len(order)), [counts[o] for o in order],
        color=["#c23b22", "#e08c3b", "#9aa7b4", "#3b6ea5"][:len(order)], height=0.65)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([o.replace(" here", "") for o in order], fontsize=6.6)
ax.set_xlabel("(pair, organ) cells")
# linear, not log: these counts span less than one decade, a log axis made the minor tick
# labels overlap into one another, and on a bar chart it makes bar LENGTH not proportional
# to the count it encodes
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: format(int(v), ",")))
ax.set_xlim(0, max(counts[o] for o in order) * 1.22)
for i, o in enumerate(order):
    ax.annotate("%.1f%%" % (100 * counts[o] / counts.sum()),
                xy=(counts[o], i), xytext=(3, 0), textcoords="offset points",
                va="center", fontsize=6.3)
panel_letter(ax, "c", dx=-0.42)

fig.tight_layout()
fig.savefig(FIG / "cpdb_f04_tissue.png", bbox_inches="tight")
plt.show()
""")

md("""
**Figure 4. Between-tissue variation, once the study is the unit.**
(**a**) Permutation p for the between-organ variance of study means, per pair, with whole study
units permuted across organs so every organ keeps its group count. Annotated and decoy pairs are
compared against the uniform null; an excess over 5% is the only evidence that distance genuinely
varies by tissue. (**b**) Observed between-organ variance divided by its own permuted median
(asterisks, two-sided Mann-Whitney U across pairs; `***` P<0.001, `**` P<0.01, `*` P<0.05, NS
otherwise). (**c**) Every (pair, organ) cell in its four non-collapsible measurability states. A cell
absent from a panel, a cell on the panel but below the 40-cell floor, and a cell on the panel
whose every section detected zero positive units are three different facts, and only the last is
biological absence; no cell is omitted from the table. The study count is reported as a column
(`n_studies_measured`), not as a measurability state: a cell measured in two studies was still
measured.
""")

md("""
## 5 The catalogue

One row per interaction. `obs_um` never appears without `null_um`, `n_b` and `prev_b` beside it,
and the schema forbids sorting pairs on it: it is rank-determined by partner prevalence. Ordering
across pairs uses `ratio` or `vs_decoy`.
""")

code("""
show = ["gene_a", "gene_b", "classification_src", "measurability",
        "n_sections_on_panel", "n_sections_measured", "n_studies_measured", "n_organs_measured",
        "n_b_median", "prev_b_median", "obs_um_median", "null_um_median", "diam_um_median",
        "ratio_median", "vs_decoy_median", "n_suppressed_same_cell",
        "het_status", "het_p_perm"]
annotated = catalogue[~catalogue.is_decoy]
annotated[show].sort_values("n_sections_measured", ascending=False).head(25).round(3)
""")

code("""
widest = annotated[annotated.n_organs_measured >= 5].sort_values(
    "vs_decoy_median").head(15)[["gene_a", "gene_b", "classification_src",
                                 "n_organs_measured", "n_studies_measured",
                                 "ratio_median", "vs_decoy_median", "obs_um_median",
                                 "null_um_median", "prev_b_median"]]
print("the 15 pairs sitting closest relative to their own section's decoys,")
print("among pairs measured in at least 5 organs -- ordered on vs_decoy, never on microns")
widest.round(3)
""")

code("""
example = annotated.sort_values("n_sections_measured", ascending=False).iloc[0]
cells = by_organ[(by_organ.gene_a == example.gene_a) & (by_organ.gene_b == example.gene_b)]
print("%s - %s   (%s)" % (example.gene_a, example.gene_b, example.classification_src))
print("measured in %d sections, %d study units, %d organs; heterogeneity: %s"
      % (example.n_sections_measured, example.n_studies_measured,
         example.n_organs_measured, example.het_status))
cells.sort_values("n_sections_measured", ascending=False)[
    ["organ", "n_sections_in_organ", "n_sections_on_panel", "n_sections_measured",
     "n_studies_measured", "obs_um_median", "null_um_median", "ratio_median",
     "vs_decoy_median", "ct_link_top", "status"]].round(3)
""")

md("""
## 6 What this method cannot answer

Printed from the run, not asserted.
""")

code("""
untestable = class_effects[class_effects.verdict.str.startswith(("UNTESTABLE", "UNDERPOWERED"))]
print("classes marked untestable or underpowered: %d of %d" % (len(untestable), len(class_effects)))
print(untestable.verdict.value_counts().to_string())
print()
geometry_excluded = sorted(set(dropped.tissue.dropna()) - set(sections.tissue_raw))
print("tissue labels with no surviving section (%d):" % len(geometry_excluded))
for t in geometry_excluded:
    print("   ", t)
print()
print("organs below the 3-study floor, reported as untested:")
organ_summary[organ_summary.study_units < 3][["sections", "study_units", "uberon_terms"]]
""")

code("""
residual = pd.read_csv(CPDB / "residual_checks.csv")
print("study units before the barcode check:", residual.study_id.nunique())
print("study units after:                   ", residual.study_id_checked.nunique())
print("sections flagged as a pooled frame:  ", int(residual.pooled_frame.sum()))
residual[residual.pooled_frame][["sid", "pooled_frame_action"]]
""")

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "hsa", "language": "python", "name": "hsa"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    NB.write_text(json.dumps(NOTEBOOK, indent=1))
    print("wrote %s (%d cells: %d markdown, %d code)"
          % (NB, len(CELLS),
             sum(1 for c in CELLS if c["cell_type"] == "markdown"),
             sum(1 for c in CELLS if c["cell_type"] == "code")))


if __name__ == "__main__":
    sys.exit(main())
