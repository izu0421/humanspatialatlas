"""Shared figure conventions for the Human Spatial Atlas manuscript.

The conventions follow the group's own papers (Yu et al., Cell Death Dis 2024,
PMID 39582067; Chen et al., GPR85 deorphanization manuscript):

  - bold LOWERCASE panel letters, outside the top-left corner of each panel
  - NO descriptive text on the panel: no titles and no commentary. A panel carries
    data, axis labels, a legend key and at most a statistic. What the data means is
    written in the figure legend, the final markdown cell of each notebook
  - significance marked on the plot (*** P<0.001, ** P<0.01, * P<0.05, NS otherwise),
    with the test named in the legend
  - one sans-serif face throughout (Liberation Sans, metric-compatible with Arial),
    sentence-case axis labels, 0.6 pt axis lines

Two canvases are supported. New figures are drawn at print size (183 mm wide, 7 pt
text). Figures inherited from the atlas analysis notebook were laid out on a larger
canvas and are scaled down at print; they use the 'large' preset so their text lands
at a comparable printed size.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Palette. RED/BLUE are the two contrasting data colours, GREY is for nulls and
# baselines, INK is text and rules, MUT is de-emphasised annotation.
RED, BLUE, GREY, INK = "#B2182B", "#2166AC", "#9A9AA2", "#1A1A1F"
# Secondary text -- the line under a panel's heading, the unit beneath a count,
# the label on a leader line -- used to be grey. Grey reads as "specification",
# as though the sentence were a caption on the figure instead of part of it, and
# it is the first thing to vanish in print or on a projector. MUT keeps its name
# so every figure can go on using it, but it is now the body colour; where a
# LINE still needs to recede, use GREY_L or a named line constant instead.
MUT = INK
RED_L, BLUE_L, GREY_L = "#D98C98", "#7FA8CE", "#D9D9DE"

# A categorical palette for series that are neither increased nor decreased -- the six
# assay platforms, the five signalling modes, the interaction classes. RED and BLUE are
# semantic and stay reserved for a contrast; shading a six-level category in tints of
# them reads as an ordering that is not there.
#
# Paul Tol's muted scheme: distinguishable under deuteranopia and protanopia, and in
# greyscale by lightness. https://personal.sron.nl/~pault/
# ordered so that consecutive categories are far apart in hue: taken in sequence,
# Tol's own ordering puts teal next to green, which two adjacent series cannot be told
# apart by
CATEGORICAL = ["#332288", "#CC6677", "#44AA99", "#DDCC77", "#88CCEE",
               "#882255", "#117733", "#AA4499", "#999933", "#6699CC"]


def categorical(keys, start: int = 0) -> dict:
    """Map each key to a colour from CATEGORICAL, in the order given.

    Pass the keys in the order they should read in the legend, which is usually the
    order they are plotted, so that the legend and the panel agree.
    """
    keys = list(dict.fromkeys(keys))
    if len(keys) > len(CATEGORICAL):
        raise ValueError(f"{len(keys)} categories exceeds the {len(CATEGORICAL)}-colour palette")
    return {k: CATEGORICAL[(start + i) % len(CATEGORICAL)] for i, k in enumerate(keys)}

# One colour per interaction class, used wherever a figure colours by class. Blue is
# the diffusible class and red the contact class throughout the manuscript; the
# metabolite class, which acts across a cleft, takes the hue between them.
CLASS_COLOUR = {"Ligand-Receptor": "#2166AC", "Metabolite-Receptor": "#6A51A3",
                "Adhesion-Adhesion": "#B2182B", "Ligand-Ligand": "#2A8C82", "Gap-Gap": "#C47D1A", "Receptor-Receptor": "#D6604D"}


def shade(colour, factor: float):
    """A darker (factor < 1) or lighter (factor > 1) version of `colour`.

    Below one the colour is scaled toward black; above one it is moved the matching
    fraction of the way to white, so 1.6 is 60% of the way there.
    """
    rgb = np.array(mpl.colors.to_rgb(colour))
    out = rgb * factor if factor <= 1 else rgb + (1 - rgb) * (factor - 1)
    return mpl.colors.to_hex(np.clip(out, 0, 1))


FULL_WIDTH = 7.2      # inches; 183 mm, a full-width journal figure
HALF_WIDTH = 3.5      # inches; 89 mm, a single column

_COMMON = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "pdf.fonttype": 42,          # editable text in Illustrator
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 400,
}

_PRINT = {
    "figure.dpi": 150,
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "lines.linewidth": 1.0,
    "patch.linewidth": 0.6,
    "legend.handlelength": 1.4,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2,
    "axes.labelpad": 2.5,
}

# The large preset used to be written out in full and set only 10 keys, so the
# five figures drawn on it fell back to matplotlib's defaults for spine
# visibility, label colours, tick direction, fonttype and the rest -- the whole
# house style, silently, on a third of the set. It now inherits print and
# overrides only what genuinely differs: the figure is drawn big and reduced,
# so the type is set bigger to survive the reduction.
_LARGE = {
    **_PRINT,
    "figure.dpi": 120,
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "savefig.bbox": "tight",
}

PANEL_LETTER_PT = {"print": 9, "large": 13}
_canvas = "print"


def use_house_style(canvas: str = "print") -> None:
    """Apply the manuscript rcParams. Call once at the top of a notebook.

    canvas='print' draws at final size (FULL_WIDTH inches, 7 pt text).
    canvas='large' is for figures laid out on the ~11 inch canvas of the original
    atlas notebook, which are reduced at print.
    """
    global _canvas
    if canvas not in ("print", "large"):
        raise ValueError("canvas must be 'print' or 'large'")
    _canvas = canvas
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(_COMMON)
    mpl.rcParams.update(_PRINT if canvas == "print" else _LARGE)


def panel(ax, letter: str, dx: float = -0.16, dy: float = 1.06) -> None:
    """Bold lowercase panel letter outside the top-left corner of `ax`.

    Used by the large-canvas figures, where each panel is nudged by hand. Print-size
    figures should call `label_panels` once instead, which aligns every letter to
    the panel's drawn extent.
    """
    draw = getattr(ax, "text2D", ax.text)
    draw(dx, dy, letter, transform=ax.transAxes, fontsize=PANEL_LETTER_PT[_canvas],
         fontweight="bold", va="bottom", ha="left", color=INK)


def label_panels(fig, axes_by_letter: dict, dy: float = 0.006) -> None:
    """Place bold lowercase letters at the top-left of each panel's drawn extent.

    The letter is positioned from the panel's tight bounding box -- axes plus tick
    labels plus axis labels -- so it can never sit on top of a y-axis label, which a
    fixed offset in axes coordinates cannot guarantee. Letters of panels that share a
    column are aligned to one x, and letters that share a row to one y, so the page
    reads as a grid.
    """
    # draw_without_rendering lays the figure out on whichever backend is active; the
    # inline notebook backend has no canvas.get_renderer(), so the renderer is not
    # asked for by name
    fig.draw_without_rendering()
    renderer = fig._get_renderer()
    to_fig = fig.transFigure.inverted()

    boxes = {}
    for letter, ax in axes_by_letter.items():
        bb = ax.get_tightbbox(renderer)
        (x0, y0), (x1, y1) = to_fig.transform((bb.x0, bb.y0)), to_fig.transform((bb.x1, bb.y1))
        pos = ax.get_position()
        boxes[letter] = dict(x0=x0, y1=max(y1, pos.y1), col=round(pos.x0, 2), row=round(pos.y1, 2))

    col_x = {}
    row_y = {}
    for b in boxes.values():
        col_x[b["col"]] = min(col_x.get(b["col"], 1.0), b["x0"])
        row_y[b["row"]] = max(row_y.get(b["row"], 0.0), b["y1"])

    for letter, b in boxes.items():
        fig.text(col_x[b["col"]], row_y[b["row"]] + dy, letter,
                 fontsize=PANEL_LETTER_PT[_canvas], fontweight="bold",
                 va="bottom", ha="left", color=INK)


def legend_right(ax, title: str = "", handles=None, labels=None, pad: float = 0.02,
                 **kwargs):
    """Legend outside the axes on the right, with a bold title above the entries.

    A legend inside the axes either covers data or forces empty space to be left for
    it. Placing it outside lets the panel use its whole area, and a bold title names
    what the colours encode, so the reader does not have to infer it from the entries.
    """
    kwargs.setdefault("loc", "upper left")
    kwargs.setdefault("borderaxespad", 0.0)
    kwargs.setdefault("handlelength", 1.2)
    kwargs.setdefault("handletextpad", 0.5)
    kwargs.setdefault("labelspacing", 0.35)
    # handles are passed by keyword: a single positional list of Artists is read as a
    # list of labels and rejected. Labels stay optional, since a handle usually
    # carries its own.
    if handles is not None:
        kwargs["handles"] = handles
    if labels is not None:
        kwargs["labels"] = labels
    legend = ax.legend(bbox_to_anchor=(1 + pad, 1), **kwargs)
    if title:
        legend.set_title(title, prop={"weight": "bold", "size": mpl.rcParams["legend.fontsize"]})
        legend._legend_box.align = "left"
    return legend


def legend_titled(ax, title: str = "", loc: str = "upper right", handles=None,
                  **kwargs):
    """Legend inside the axes, with a bold title naming what the colours encode.

    Use where the panel has an empty corner and no room beside it -- in a two-column
    grid an outside legend runs into the neighbouring panel or off the page.
    `legend_right` is the better choice for a panel that spans the figure.
    """
    kwargs.setdefault("handlelength", 1.2)
    kwargs.setdefault("handletextpad", 0.5)
    kwargs.setdefault("labelspacing", 0.3)
    kwargs.setdefault("borderpad", 0.3)
    if handles is not None:
        kwargs["handles"] = handles
    legend = ax.legend(loc=loc, **kwargs)
    if title:
        legend.set_title(title, prop={"weight": "bold", "size": mpl.rcParams["legend.fontsize"]})
        legend._legend_box.align = "left"
    return legend


def thousands(ax, axis: str = "y") -> None:
    """Thousands separators on a numeric axis: 10000 reads as 10,000."""
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def stars(p: float) -> str:
    """Significance marker in the group's convention ('NS' for P > 0.05)."""
    if not np.isfinite(p):
        return "NS"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "NS"


def bracket(ax, x1: float, x2: float, y: float, text: str, h: float = 0.02) -> None:
    """Significance bracket spanning x1..x2 at height y (data coordinates)."""
    lo, hi = ax.get_ylim()
    hh = h * (hi - lo)
    ax.plot([x1, x1, x2, x2], [y, y + hh, y + hh, y], lw=0.6, color=INK,
            clip_on=False, solid_joinstyle="miter")
    ax.text((x1 + x2) / 2, y + hh, text, ha="center", va="bottom", color=INK)


def sem(values) -> float:
    """Standard error of the mean, the error bar used throughout."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def _sentence_case(label: str) -> str:
    """Capitalise the first letter of an axis label, leaving symbols alone.

    'measured units' becomes 'Measured units'. A label that opens with a symbol or a
    one-letter variable ('z$_{max}$ ...', 'n ...') is left as written, because the
    case of a symbol is part of its meaning.
    """
    m = re.match(r"([a-z]{2,})(\b.*)", label, flags=re.S)
    if not m:
        return label
    return m.group(1).capitalize() + m.group(2)


def finalise(fig) -> None:
    """Enforce the conventions that are easy to forget panel by panel.

    Axis labels, categorical tick labels and legend entries are put in sentence case,
    so one panel cannot read 'Brain' while its neighbour reads 'brain'. Numeric tick
    labels are never touched: only axes whose ticks were placed by hand are relabelled.
    """
    from matplotlib.ticker import FixedLocator

    fig.draw_without_rendering()
    for ax in fig.axes:
        ax.set_xlabel(_sentence_case(ax.get_xlabel()))
        ax.set_ylabel(_sentence_case(ax.get_ylabel()))
        for axis in (ax.xaxis, ax.yaxis):
            if not isinstance(axis.get_major_locator(), FixedLocator):
                continue
            labels = [tick.get_text() for tick in axis.get_ticklabels()]
            cased = [_sentence_case(label) for label in labels]
            if cased != labels:
                axis.set_ticklabels(cased)
        if ax.get_legend() is not None:
            for text in ax.get_legend().get_texts():
                text.set_text(_sentence_case(text.get_text()))
    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_text(_sentence_case(text.get_text()))


def clipped(fig, tolerance_pt: float = 1.0) -> dict:
    """How far drawn content extends beyond each edge of the figure, in points.

    A print-size figure is saved at its exact size, so anything outside the canvas is
    silently cut off -- a y-axis label that loses its first letters still saves
    without error. Returns only the edges that overflow by more than `tolerance_pt`.
    """
    fig.draw_without_rendering()
    tight = fig.get_tightbbox(fig._get_renderer())      # inches
    w, h = fig.get_size_inches()
    over = {"left": -tight.x0, "bottom": -tight.y0, "right": tight.x1 - w, "top": tight.y1 - h}
    return {edge: round(v * 72, 1) for edge, v in over.items() if v * 72 > tolerance_pt}


def save(fig, name: str, outdir="/data/yzy21/yy/space_agent/manuscript/figures") -> None:
    """Write PNG (reading), PDF (submission) and SVG (the manuscript web page)."""
    finalise(fig)
    if mpl.rcParams["savefig.bbox"] != "tight":
        over = clipped(fig)
        if over:
            raise ValueError(
                f"{name}: content is clipped at the figure edge, in points: {over}. "
                "Widen the margins; a print-size figure is saved at its exact size.")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}")
    w, h = fig.get_size_inches()
    print(f"wrote {out/name}.png, .pdf and .svg  ({w:.1f} x {h:.1f} in)")


def assert_in_view(ax, x, y=None, *, name="", allow=0, axis="both"):
    """Refuse to draw a panel that silently leaves data outside its own axes.

    `ax.set_xlim(-200, 8600)` is a number typed once against the data that
    existed that day. When the screen grows the new points are simply not drawn,
    and nothing says so: the panel still looks complete, the caption still
    claims one point per candidate, and the omitted points are exactly the ones
    the figure was redrawn to include. On the orphan screen 96 folds moved
    outside that limit as the large complexes landed, and the buried-surface
    maximum went from 12,263 to 36,736 square angstroms.

    So a typed limit has to be accompanied by a claim about what it excludes.
    Call this after setting the limits; it raises unless the number of points
    outside is at most `allow`, which is the honest way to keep a limit that
    does crop something (say so in the legend too).

    Returns the number of points outside, so a caller can report it.
    """
    import numpy as np

    x = np.asarray(x, dtype=float)
    out = np.zeros(x.shape, dtype=bool)
    if axis in ("both", "x"):
        lo, hi = ax.get_xlim()
        out |= np.isfinite(x) & ((x < min(lo, hi)) | (x > max(lo, hi)))
    if y is not None and axis in ("both", "y"):
        yy = np.asarray(y, dtype=float)
        lo, hi = ax.get_ylim()
        out |= np.isfinite(yy) & ((yy < min(lo, hi)) | (yy > max(lo, hi)))
    n = int(out.sum())
    if n > allow:
        xs = x[out]
        raise ValueError(
            f"{name or ax.get_label() or 'panel'}: {n} of {len(x)} points fall outside "
            f"the axis limits and would not be drawn "
            f"(x limits {ax.get_xlim()}, offending x range "
            f"{np.nanmin(xs):.3g} to {np.nanmax(xs):.3g}). Either widen the limits, "
            f"use a log scale, or pass allow={n} and say in the legend what is cropped.")
    return n


def view_limits(values, pad=0.04, lo=None, hi=None):
    """Axis limits from the data, with padding; `lo`/`hi` pin an end if needed.

    For the common case where a limit was typed only to get tidy padding. Keeps
    the panel tidy without the limit becoming a silent filter.
    """
    import numpy as np

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return (0.0, 1.0)
    a, b = float(v.min()), float(v.max())
    span = (b - a) or max(abs(b), 1.0)
    return (a - pad * span if lo is None else lo,
            b + pad * span if hi is None else hi)
