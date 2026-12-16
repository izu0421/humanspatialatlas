"""Flow panels of what the atlas is made of: Figure 1b and Supplementary Figure 8e.

Both are the same instrument: ribbons from one column of the section table to the next, the last
column labelled with its cells or spots, and beside each label the spread of section sizes.

Figure 1b runs archive -> condition -> platform. Organs are on the body map (Figure 1d), so they
are not drawn here; the flow adds what the body map cannot show, which is where the sections were
deposited, what disease they come from and how they were measured. The platform is the last column
because section size is a property of the platform: a Visium section holds about 3,500 spots and a
Xenium section about 61,000 cells, while the spread by condition looks the same in every row.

Supplementary Figure 8e runs archive -> platform -> organ and gives the sections of each organ,
which the body map leaves out.

Weighting. Ribbons are SECTIONS. Weighted by cells or spots, a few hundred Visium HD and imaging
sections would be most of the height and the archive column would collapse. The totals in cells or
spots are on the labels of the last column, and the violins show the size of one section.

Every number is read when the figure is drawn, from the same `atlas_counts.load_manifest()` the
other panels read, so a panel cannot disagree with them about what the atlas is.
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

# Condition of the tissue, from the catalogue's three disease levels. The top level files many
# tumours by organ system (melanoma under `other_disease`, lymphoma under
# `immune_system_disorder`, meningioma under `nervous_system_disorder`), 431 sections when this
# was written, so a tumour named at any level goes to one class. Benign tumours are included,
# which is why the class is called tumour and not cancer.
TUMOUR = (r"cancer|carcinom|neoplas|tumou?r|lymphoma|leuk[ae]*mia|myeloma|sarcoma|melanoma|glio|"
          r"blastoma|metasta|adenoma|meningioma|ependym|myelodysplastic|astrocytoma|mesothelioma|"
          r"seminoma|myoepithelioma|angiomyolipoma|rhabdomyoma|lymphangioleiomyomatosis")
NOT_TUMOUR = {"pseudolymphoma"}
CONDITION = {"cancer": "tumour", "benign_neoplasm": "tumour", "healthy": "healthy",
             "unknown": "not stated", "nervous_system_disorder": "nervous system",
             "digestive_system_disorder": "digestive", "cardiovascular_disorder": "cardiovascular",
             "immune_system_disorder": "immune", "sjogren_syndrome_immune_system_disorder": "immune",
             "infectious_disease": "infection", "respiratory_system_disorder": "respiratory",
             "urinary_system_disorder": "kidney", "integumentary_system_disorder": "skin"}
POOL_CONDITION, NOT_STATED = "other disease", "not stated"
MIN_SHARE_CONDITION = 0.011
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


def condition_of(atlas: pd.DataFrame) -> pd.Series:
    names = atlas[["disease_level1", "disease_level2", "disease_level3"]].astype(str)
    tumour = pd.Series(False, index=atlas.index)
    for c in names:
        tumour |= names[c].str.contains(TUMOUR)
    tumour &= ~names.disease_level3.isin(NOT_TUMOUR)
    out = names.disease_level1.map(CONDITION).fillna(POOL_CONDITION)
    moved = tumour & out.ne("tumour")
    print(f"condition: {int(tumour.sum()):,} tumour sections, {int(moved.sum())} of them filed "
          "under another class in the catalogue")
    return out.mask(tumour, "tumour")


def frames(min_share_organ: float = MIN_SHARE_ORGAN) -> pd.DataFrame:
    """One row per section, with the columns the two panels flow through."""
    _, atlas = atlas_counts.load_manifest()
    at = atlas.copy()
    from hsa import platform_fix
    at["merged"] = platform_fix.is_merged(at)
    at["units"] = at.n_cells.astype(float)
    at["resolution"] = np.where(at.unit.eq("cell"), "cell resolution", "spot / bin")
    ones = pd.Series(1.0, index=at.index)
    at["organ"] = pool(organ_of(at).str.replace("_", " ", regex=False), ones, POOL_ORGAN,
                       "organs", min_share_organ)
    at["archive"] = pool(at.source.astype(str), ones, POOL_ARCHIVE, "archives")
    at["platform"] = pool(at.technology_resolved.astype(str), ones, POOL_PLATFORM, "platforms")
    at["condition"] = pool(condition_of(at), ones, POOL_CONDITION, "conditions", MIN_SHARE_CONDITION)
    return at


def facts(at: pd.DataFrame) -> dict:
    """The numbers the legend quotes."""
    one = at[~at.merged]
    hd = at.platform.eq("Visium HD")
    out = {"sections": len(at), "units": at.units.sum(),
           "cell resolution sections": int(at.resolution.eq("cell resolution").sum()),
           "segmented Visium HD sections": int((hd & at.resolution.eq("cell resolution")).sum()),
           "merged files": int(at.merged.sum()),
           "units per section: smallest": one.units.min(), "median": one.units.median(),
           "largest": one.units.max()}
    for p in ("Visium", "Xenium", "Visium HD"):
        k = at.platform.eq(p)
        out[f"{p}: sections, share"] = f"{int(k.sum()):,}, {k.mean():.1%}"
        out[f"{p}: cells or spots, share"] = (f"{at.units[k].sum():,.0f}, "
                                              f"{at.units[k].sum() / at.units.sum():.1%}")
        out[f"{p}: median per section"] = one.units[one.platform.eq(p)].median()
    for c in ("tumour", "healthy", NOT_STATED):
        k = at.condition.eq(c)
        out[f"{c}: sections, share"] = f"{int(k.sum()):,}, {k.mean():.1%}"
    return out


def draw(fig, box, at: pd.DataFrame, columns=("archive", "condition", "platform"),
         flow_w=0.47, label_w=0.265, leaf_size=5.8, max_row=15.0):
    """Draw the panel into `box` = [left, bottom, width, height] in figure coordinates.

    Three axes side by side sharing one y range: the flow, the labels of the last column, the
    violins. The widths are fractions of the box, so the panel scales with whatever cell it is
    given. `max_row` is the largest distance between two rows of labels, in points.
    """
    columns = list(columns)
    leaf = columns[-1]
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

    paths = (at.groupby([*columns, "resolution"], observed=True)
             # `cells` is the toolkit's name for the ribbon weight; here one section weighs one
             .agg(cells=("units", "size"), units=("units", "sum")).reset_index())

    # each column runs from most to fewest sections, with the pooled nodes last
    last = [POOL_ARCHIVE, POOL_PLATFORM, POOL_ORGAN, UNMAPPED, POOL_CONDITION, NOT_STATED]

    def order(col):
        s = paths.groupby(col).cells.sum().sort_values(ascending=False)
        return [n for n in s.index if n not in last] + [n for n in last if n in s.index]

    leaf_units = paths.groupby(leaf).units.sum()
    row = min(max_row, 0.965 * F.points_per_unit(ax) / max(1, paths[leaf].nunique() - 1))
    nodes, leaves = F.alluvial(
        ax, paths, columns, colour="resolution", colours=UNIT_COLOUR,
        orders={c: order(c) for c in columns},
        # every node of the middle column is labelled, not only the ones thick enough to carry
        # a label
        label_all=(columns[1],), label_side={columns[1]: "left"}, label_size=5.4,
        # titles are drawn here, not by the toolkit: it centres each on its node column, and
        # at this width the last title then lands on top of the middle one. The last column is
        # named over the LABELS, which is where a reader looks for it.
        titles=None, leaf_ax=ax_lab, leaf_size=leaf_size, leaf_sep_points=row,
        leaf_text=lambda r: f"{r.node}  {F.fmt_n(leaf_units.get(r.node, 0))}")

    for x, text in ((0.0, columns[0]), (1.0, columns[1])):
        ax.text(x, -0.014, text, ha="left", va="bottom", fontsize=6.2)
    # x in axes fractions, y in DATA units: these axes run y from 1.005 at the top to -0.005
    # at the bottom, so an axes-fraction y of -0.014 is below the figure, not above the column.
    ax_lab.text(0.0, -0.014, f"{leaf}  (cells or spots)", ha="left", va="bottom", fontsize=6.2,
                transform=F.blended_transform_factory(ax_lab.transAxes, ax_lab.transData))

    # One value per section, so files in which the deposit merged several sections are left out of
    # the violins. They are in the ribbons, the totals and the counts on the right.
    sizes = at[~at.merged].groupby(leaf).units.apply(np.array)
    major = at.groupby([leaf, "resolution"]).size().unstack(fill_value=0).idxmax(axis=1)
    colours = [UNIT_COLOUR[major[n]] if leaf == "platform" and n != POOL_PLATFORM else "#9AA0AC"
               for n in leaves.node]
    F.violins(ax_vio, leaves.slot, [sizes.get(n, np.array([])) for n in leaves.node], colours,
              row_height=min(0.85 * row, 11.0) / F.points_per_unit(ax_vio),
              xlabel="cells or spots per section (log10)", n_text=False)
    n_sections = at.groupby(leaf).size()
    at_right = F.blended_transform_factory(ax_vio.transAxes, ax_vio.transData)
    for y, n in zip(leaves.slot, leaves.node):
        ax_vio.text(1.02, y, f"{n_sections[n]:,}", transform=at_right, ha="left", va="center",
                    fontsize=5.5, color="#555555")
    ax_vio.text(1.02, -0.012, "sections", transform=at_right, ha="left", va="bottom", fontsize=6)
    # the last row sits on the axis line, which would cut its violin in half
    for artist in (*ax_vio.collections, *ax_vio.lines):
        artist.set_clip_on(False)
    ax_vio.spines["bottom"].set_position(("outward", 4))
    return {"flow": ax, "labels": ax_lab, "violin": ax_vio}, nodes, leaves


def legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=F.to_rgba(c, 0.8), label=k) for k, c in UNIT_COLOUR.items()]


def main() -> int:
    """Render both panels on their own, to look at them."""
    figstyle.use_house_style("print")
    at = frames()
    for k, v in facts(at).items():
        print(f"  {k:36s} {v if isinstance(v, str) else format(v, ',.0f')}")
    for name, columns, size in (("fig1b", ("archive", "condition", "platform"), 2.8),
                                ("suppl8e", ("archive", "platform", "organ"), 3.3)):
        fig = plt.figure(figsize=(figstyle.FULL_WIDTH, size))
        axes, nodes, leaves = draw(fig, [0.105, 0.145, 0.825, 0.79], at, columns)
        axes["flow"].legend(handles=legend_handles(), loc="lower left",
                            bbox_to_anchor=(0.0, -0.095), ncol=2, fontsize=6,
                            handlelength=1.8, borderaxespad=0)
        out = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "figures") / f"{name}_preview.png"
        fig.savefig(out, dpi=300, facecolor="white")
        clipped = figstyle.clipped(fig)
        print(f"wrote {out}; clipped text:", clipped if clipped else "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
