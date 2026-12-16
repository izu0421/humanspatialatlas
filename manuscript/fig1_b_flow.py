"""Figure 1b: what the atlas is made of, as a flow from archive to platform to organ.

This replaces the lollipop of measured units per tissue. That panel answered one question --
which tissues carry the most units, and how much of each is at cell resolution -- and answered
it for the top fifteen tissues only. The flow answers the same question and two more on the same
ink: which archive the material came from, which platform measured it, and how big one section
of each organ actually is. The colour still carries resolution, so nothing the lollipop said is
lost; its colour bar becomes a two-entry key.

Weighting. Ribbons are SECTIONS, and the two numbers on each organ are its sections and its
measured units. Weighting the ribbons by units instead was tried and is wrong here: a 2 um
Visium HD bin counts as one unit, so 333 Visium HD sections are 64% of the atlas's 906.7M units,
and at that weighting ArrayExpress -- the third largest archive, 522 sections -- fell below the
pooling threshold and disappeared into `other archives`. The unit scale is not lost, it moves to
where it is readable: the violin puts units per section on a log axis, where Visium HD sits three
orders of magnitude above Visium, and the leaf labels carry each organ's unit total.

Every number is read when the figure is drawn, from the same `atlas_counts.load_manifest()` the
other panels read, so this panel cannot disagree with them about what the atlas is.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HSA = HERE.parent
for p in (str(HERE), str(HSA)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib.pyplot as plt  # noqa: E402

import atlas_counts  # noqa: E402
import figstyle  # noqa: E402
import flow as F  # noqa: E402
from figstyle import BLUE, BLUE_L, GREY, RED, RED_L  # noqa: E402

# The platforms that measure one cell per unit, character for character the set the Figure 1
# notebook and Supplementary Figure 8 use, so the three panels cannot colour the same platform
# differently. It gives 1,648 of 7,930 sections and 276.7M of 906.7M units.
#
# It is not the only set in this codebase and the differences are small but real:
# `hsa.annotate.CELL_TECH` leaves out `cell-level (unknown platform)` because that label
# cannot pick a Census reference, and `export.headline()`'s per-platform table additionally
# calls ISS/Cartana, Unknown and Other cell-resolution, which is 8 sections and 1.2M units,
# 0.1% of the atlas. Matching the figures was chosen over matching the headline because the
# disagreement is invisible either way at this size, while a panel that colours a platform
# differently from the panel beside it is not.
CELL_RES = {"Xenium", "CosMx", "MERFISH", "Atera", "STARmap", "seqFISH",
            "cell-level WTA", "cell-level (unknown platform)"}

UNIT_COLOUR = {"cell resolution": RED, "spot / bin": BLUE}
# Nodes below this share of SECTIONS are pooled, so a column stays readable. Organs get their
# own, looser threshold: the lollipop this panel replaces drew the top fifteen tissues, and at
# the archive threshold the organ column runs to 32 leaves, which does not fit the figure cell
# and is thinner per row than the text in it. The full-resolution version is the supplementary
# figure; `MIN_SHARE_ORGAN = 0` there.
MIN_SHARE = 0.004
MIN_SHARE_ORGAN = 0.01
POOL_ARCHIVE, POOL_PLATFORM, POOL_ORGAN = "other archives", "other platforms", "other organs"
# Sections that none of the four passes below could place in an organ: tissue arrays and cell
# pellets, which hold many organs or none, and tumours whose deposit does not say where the
# biopsy was taken. "not rolled up" named the MECHANISM, which only means anything to someone
# who knows there is a roll-up; this names the state a reader sees.
UNMAPPED = "organ not assigned"

# Organ roll-up, in four passes, each one only filling what the one before left.
#
# 1. The reviewed UBERON table of the interaction catalogue, keyed on the ontology id.
# 2. `hsa.annotate.ORGAN_MAP`, keyed on the tissue name. It exists to fetch a CELLxGENE Census
#    reference, not to label a figure -- it maps synovial membrane to blood, which is right for
#    finding a reference and wrong here -- so it is used only where the UBERON table is silent,
#    and its blood entry is overridden.
# 3. `organ_rollup_extra.csv`, written for this panel: ordered regular expressions, first match
#    wins. The two tables above left 1,387 sections unmapped and sent another 765 to
#    `unresolved`, 27% of the atlas in two nodes that say nothing, and most of those sections
#    are brain subregions (Brodmann areas, motor cortex, locus ceruleus) or plain organs the
#    tables happen not to list (adrenal gland, thyroid, endometrium). Order matters: the kidney,
#    heart and ovary rules run BEFORE the brain rules, because `cortex_of_right_kidney` contains
#    "cortex".
#
# 4. `organ_by_section.csv`, one row per section, for sections whose tissue field is "unknown" or
#    names no organ. Reviewed 2026-12-16 from the deposit, its paper and the section's own tissue
#    genes; `basis` says which (stated, inferred) and `evidence` says what was seen.
#
# Whatever all four leave is printed with its section count and drawn as its own node. Nothing
# is assigned by guess, and a label this file does not know does not disappear.
UBERON_ROLLUP = Path("/data/yzy21/yy/space_agent/lr_atlas/cpdb/02_organ_rollup.csv")
EXTRA_ROLLUP = HERE / "organ_rollup_extra.csv"
SECTION_ORGANS = HERE / "organ_by_section.csv"
# `unresolved` is a roll-up value, not an organ: it means the table saw the term and had nowhere
# to put it, so those sections go on to the later passes instead of stopping here.
NOT_AN_ORGAN = {"unresolved", "unknown", "nan", ""}


def organ_of(atlas: pd.DataFrame) -> pd.Series:
    roll = pd.read_csv(UBERON_ROLLUP)
    organ = atlas.tissue_ontology_term_id.astype(str).map(dict(zip(roll.uberon, roll.organ)))
    organ = organ.where(~organ.isin(NOT_AN_ORGAN))
    n_uberon = int(organ.notna().sum())

    from hsa.annotate import ORGAN_MAP
    census = {k: v for k, v in ORGAN_MAP.items() if v != "blood"}
    by_name = atlas.tissue.astype(str).map(census).str.replace(" ", "_", regex=False)
    organ = organ.fillna(by_name.where(~by_name.isin(NOT_AN_ORGAN)))
    n_name = int(organ.notna().sum()) - n_uberon

    extra = pd.read_csv(EXTRA_ROLLUP)
    left = atlas.tissue.astype(str).str.lower()
    for row in extra.itertuples():
        hit = organ.isna() & left.str.contains(row.pattern, regex=True, na=False)
        organ = organ.mask(hit, row.organ)
    n_extra = int(organ.notna().sum()) - n_uberon - n_name

    key = ["source", "accession", "sample_id"]
    reviewed = pd.read_csv(SECTION_ORGANS, dtype=str).set_index(key).organ
    assert reviewed.index.is_unique, "organ_by_section.csv lists a section twice"
    by_section = pd.Series(list(zip(*(atlas[k].astype(str) for k in key))), index=atlas.index)
    organ = organ.fillna(by_section.map(reviewed.to_dict()))
    n_section = int(organ.notna().sum()) - n_uberon - n_name - n_extra

    missing = atlas.tissue[organ.isna()].value_counts()
    print(f"organ roll-up: {n_uberon:,} sections by UBERON id, {n_name:,} more by tissue name, "
          f"{n_extra:,} more by the ordered rules, {n_section:,} more one by one, {int(organ.isna().sum()):,} left as "
          f"'{UNMAPPED}' ({atlas.n_cells[organ.isna()].sum() / atlas.n_cells.sum():.1%} of "
          f"cells or spots, {len(missing)} distinct labels)")
    if len(missing):
        print(f"  largest unmapped: {', '.join(f'{k} ({v})' for k, v in missing.head(8).items())}")
    return organ.fillna(UNMAPPED)


def pool(labels: pd.Series, weight: pd.Series, name: str, what: str,
         min_share: float = MIN_SHARE) -> pd.Series:
    """Labels below `min_share` of the weight, pooled into one node and named in the output."""
    share = weight.groupby(labels).sum() / weight.sum()
    small = set(share.index[share < min_share])
    if small:
        print(f"{what}: {len(small)} below {min_share:.1%} of sections pooled into '{name}' "
              f"({', '.join(sorted(small)[:6])}{' ...' if len(small) > 6 else ''})")
    return labels.where(~labels.isin(small), name)


def frames(min_share_organ: float = MIN_SHARE_ORGAN) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(one row per path, one row per section, the numbers the legend quotes)."""
    _, atlas = atlas_counts.load_manifest()
    at = atlas.copy()
    at["units"] = at.n_cells.astype(float)
    at["resolution"] = np.where(at.unit.eq("cell"),
                                "cell resolution", "spot / bin")
    at["organ"] = organ_of(at).str.replace("_", " ", regex=False)
    ones = pd.Series(1.0, index=at.index)
    at["archive"] = pool(at.source.astype(str), ones, POOL_ARCHIVE, "archives")
    at["platform"] = pool(at.technology_resolved.astype(str), ones, POOL_PLATFORM, "platforms")
    at["organ"] = pool(at.organ, ones, POOL_ORGAN, "organs", min_share_organ)

    # `cells` is the toolkit's name for the ribbon weight; here one section weighs one
    paths = (at.groupby(["archive", "platform", "organ", "resolution"], observed=True)
             .agg(cells=("units", "size"), units=("units", "sum")).reset_index())
    per_section = at[["organ", "units", "resolution", "donor_id", "technology_resolved"]].copy()
    facts = {
        "sections": int(len(at)),
        "units": float(at.units.sum()),
        "archives_drawn": int(paths.archive.nunique()),
        "platforms_drawn": int(paths.platform.nunique()),
        "organs_drawn": int(paths.organ.nunique()),
        "cell_resolution_units": float(at.units[at.resolution.eq("cell resolution")].sum()),
        "cell_resolution_sections": int(at.resolution.eq("cell resolution").sum()),
        "units_per_section_median": float(at.units.median()),
        "units_per_section_min": float(at.units.min()),
        "units_per_section_max": float(at.units.max()),
        "donors": int(at.donor_id.nunique()),
    }
    return paths, per_section, facts


def draw(fig, box, paths: pd.DataFrame, per_section: pd.DataFrame, flow_w=0.50, label_w=0.30):
    """Draw the panel into `box` = [left, bottom, width, height] in figure coordinates.

    Three axes side by side sharing one y range: the flow, the leaf labels, the violins. The
    widths are fractions of the box, so the panel scales with whatever cell it is given.
    """
    left, bottom, width, height = box
    axes = []
    for frac_x, frac_w in ((0.0, flow_w), (flow_w, label_w), (flow_w + label_w,
                                                              1 - flow_w - label_w)):
        ax = fig.add_axes([left + frac_x * width, bottom, frac_w * width, height])
        ax.set_ylim(1.005, -0.005)          # the toolkit draws top-to-bottom in [0, 1]
        axes.append(ax)
    ax, ax_lab, ax_vio = axes
    ax.axis("off")
    ax_lab.axis("off")
    ax.set_xlim(-0.02, 2.3)

    # order each column by units, so a reader meets the biggest first and the pooled node last
    def order(col):
        s = paths.groupby(col).cells.sum().sort_values(ascending=False)
        tail = [n for n in s.index if n in (POOL_ARCHIVE, POOL_PLATFORM, POOL_ORGAN, UNMAPPED)]
        return [n for n in s.index if n not in tail] + tail

    leaf_units = paths.groupby("organ").units.sum()
    nodes, leaves = F.alluvial(
        ax, paths, ["archive", "platform", "organ"], colour="resolution", colours=UNIT_COLOUR,
        orders={c: order(c) for c in ("archive", "platform", "organ")},
        # every platform is labelled, not only the ones thick enough to carry a label: the
        # column is the panel's middle claim and Visium HD alone is most of its height.
        label_all=("platform",), label_side={"platform": "left"}, label_size=5.2,
        # titles are drawn here, not by the toolkit: it centres each on its node column, and
        # at this width the organ title then lands on top of the platform one. The organ column
        # is named over the LABELS, which is where a reader looks for it.
        titles=None, leaf_ax=ax_lab, leaf_size=5.6,
        # Only the cell-or-spot total. The section count used to sit here too and again in
        # the violin's own count column on the far right, the same number twice on every row.
        # It stays on the right, next to the violin it is the n of, and the rows remain
        # ordered by it.
        leaf_text=lambda r: f"{r.node}  {F.fmt_n(leaf_units.get(r.node, 0))}")

    for x, text, target in ((0.0, "archive", ax), (1.0, "platform", ax)):
        target.text(x, -0.014, text, ha="left", va="bottom", fontsize=6.2)
    # x in axes fractions, y in DATA units: these axes run y from 1.005 at the top to -0.005
    # at the bottom, so an axes-fraction y of -0.014 is below the figure, not above the column.
    ax_lab.text(0.0, -0.014, "organ  (cells or spots)", ha="left", va="bottom",
                fontsize=6.2,
                transform=F.blended_transform_factory(ax_lab.transAxes, ax_lab.transData))

    by_leaf = per_section.groupby("organ").units.apply(np.array)
    # by SECTIONS, not by units. A cell-resolution section carries two to three orders of
    # magnitude more units than a Visium one, so a units-weighted majority painted skin, heart
    # and stomach as cell resolution off a handful of Xenium sections among hundreds of Visium.
    leaf_colour = (per_section.groupby(["organ", "resolution"]).units.size().rename("n")
                   .reset_index().sort_values("n").groupby("organ").resolution.last())
    F.violins(ax_vio, leaves.slot,
              [by_leaf.get(n, np.array([])) for n in leaves.node],
              ["#9AA0AC" for _ in leaves.node],
              row_height=0.85 * 7.0 / F.points_per_unit(ax_vio),
              xlabel="cells or spots per section (log10)", n_label="sections", n_empty="--")
    # the last row sits on the axis line, which would cut its violin in half
    for artist in (*ax_vio.collections, *ax_vio.lines):
        artist.set_clip_on(False)
    ax_vio.spines["bottom"].set_position(("outward", 4))
    return {"flow": ax, "labels": ax_lab, "violin": ax_vio}, nodes, leaves


def legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=F.to_rgba(c, 0.8), label=k) for k, c in UNIT_COLOUR.items()]


def main() -> int:
    """Render the panel on its own, at the width it would get in Figure 1, to look at it."""
    figstyle.use_house_style("print")
    paths, per_section, facts = frames()
    for k, v in facts.items():
        print(f"  {k:28s} {v:,.0f}" if isinstance(v, float) else f"  {k:28s} {v:,}")
    fig = plt.figure(figsize=(figstyle.FULL_WIDTH, 3.3))
    axes, nodes, leaves = draw(fig, [0.105, 0.145, 0.825, 0.79], paths, per_section)
    axes["flow"].legend(handles=legend_handles(), loc="lower left",
                        bbox_to_anchor=(0.0, -0.085), ncol=2, fontsize=6,
                        handlelength=1.8, borderaxespad=0)
    out = HERE / "figures" / "fig1b_flow_preview"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    print(f"wrote {out}.png")
    clipped = figstyle.clipped(fig)
    print("clipped text:", clipped if clipped else "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
