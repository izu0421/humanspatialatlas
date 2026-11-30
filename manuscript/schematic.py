"""Line-glyph schematic primitives shared by the manuscript figures.

Drawn from matplotlib primitives rather than a font, so the glyphs scale with the
figure and keep the same stroke weight as the data panels. Lifted unchanged from
`lr_atlas/1_2_per_class_prediction.ipynb` when that monolithic notebook was split
into one notebook per figure, so the published figures do not change.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Wedge,
                                Polygon, Arc, Ellipse)
from matplotlib.lines import Line2D
import matplotlib.transforms as mtransforms

def _ln(ax, xs, ys, col, lw=1.35, **kw):
    ax.add_line(Line2D(xs, ys, color=col, lw=lw, solid_capstyle="round",
                       solid_joinstyle="round", zorder=6, **kw))

def icon(ax, kind, cx, cy, s, col, lw=1.35):
    """One glyph, centred on (cx, cy), fitting a box of side s.

    `lw` is the weight of the main stroke in points; lighter strokes scale with it, so
    the same glyph can be drawn large in a tile or small inside a badge.
    """
    h = s / 2
    k = lw / 1.35
    if kind == "harvest":                                   # magnifier
        ax.add_patch(Circle((cx - h*.12, cy + h*.10), h*.52, fill=False, ec=col, lw=lw, zorder=6))
        _ln(ax, [cx + h*.26, cx + h*.72], [cy - h*.26, cy - h*.72], col, lw=lw)
    elif kind == "curate":                                  # funnel
        ax.add_patch(Polygon([[cx-h*.72, cy+h*.62], [cx+h*.72, cy+h*.62],
                              [cx+h*.16, cy-h*.10], [cx+h*.16, cy-h*.72],
                              [cx-h*.16, cy-h*.46], [cx-h*.16, cy-h*.10]],
                             closed=True, fill=False, ec=col, lw=lw, zorder=6,
                             joinstyle="round"))
    elif kind == "fetch":                                   # download into a tray
        _ln(ax, [cx, cx], [cy + h*.70, cy - h*.12], col, lw=lw)
        _ln(ax, [cx - h*.34, cx, cx + h*.34], [cy + h*.22, cy - h*.14, cy + h*.22], col, lw=lw)
        _ln(ax, [cx - h*.66, cx - h*.66, cx + h*.66, cx + h*.66],
            [cy - h*.30, cy - h*.70, cy - h*.70, cy - h*.30], col, lw=lw)
    elif kind == "standardise":                             # many shapes into one grid
        ax.add_patch(Rectangle((cx - h*.78, cy + h*.10), h*.26, h*.26,
                               fill=False, ec=col, lw=1.15*k, zorder=6))
        ax.add_patch(Circle((cx - h*.62, cy - h*.36), h*.15, fill=False, ec=col,
                            lw=1.15*k, zorder=6))
        _ln(ax, [cx - h*.20, cx - h*.20], [cy - h*.52, cy + h*.52], col, lw=1.0*k)
        for ix in (0, 1):
            for iy in (0, 1):
                ax.add_patch(Rectangle((cx + h*.06 + ix*h*.36, cy - h*.40 + iy*h*.36),
                                       h*.28, h*.28, fill=False, ec=col, lw=1.15*k, zorder=6))
    elif kind == "harmonise":                               # stacked layers, aligned
        for i, dy in enumerate((-h*.44, 0, h*.44)):
            ax.add_patch(Polygon([[cx-h*.66, cy+dy], [cx, cy+dy+h*.26],
                                  [cx+h*.66, cy+dy], [cx, cy+dy-h*.26]],
                                 closed=True, fill=False, ec=col, lw=1.2*k, zorder=6,
                                 joinstyle="round"))
    elif kind == "annotate":                                # a cell with a nucleus and a tag
        ax.add_patch(Circle((cx - h*.10, cy), h*.58, fill=False, ec=col, lw=lw, zorder=6))
        ax.add_patch(Circle((cx - h*.10, cy), h*.20, facecolor=col, lw=0, zorder=6))
        _ln(ax, [cx + h*.46, cx + h*.78], [cy + h*.40, cy + h*.70], col, lw=1.2*k)
    elif kind == "review":                                  # a tick
        _ln(ax, [cx - h*.50, cx - h*.12, cx + h*.56], [cy + h*.02, cy - h*.40, cy + h*.46],
            col, lw=lw)
    elif kind == "gate":                                    # a fixed threshold
        # a dashed bar with marks above and below it: the point of this stage is
        # that the cut is a number set in advance, not a judgement
        _ln(ax, [cx - h*.74, cx + h*.74], [cy, cy], col, lw=lw, ls=(0, (2.0, 1.4)))
        for dx, dy in ((-.42, .40), (.04, .52), (.50, .34)):
            ax.add_patch(Circle((cx + h*dx, cy + h*dy), h*.11, facecolor=col,
                                edgecolor="none", zorder=6))
        for dx, dy in ((-.24, -.44), (.34, -.40)):
            ax.add_patch(Circle((cx + h*dx, cy + h*dy), h*.11, facecolor="none",
                                edgecolor=col, lw=lw*.7, zorder=6))
    elif kind == "refold":                                  # fold again
        # a helix turn with an arrow curling back into it
        _ln(ax, [cx - h*.30, cx + h*.10, cx - h*.18, cx + h*.26],
            [cy + h*.52, cy + h*.22, cy - h*.16, cy - h*.48], col, lw=lw)
        t = np.linspace(np.pi*0.30, np.pi*1.62, 40)
        ax.add_patch(Polygon(np.column_stack([cx + h*.60*np.cos(t), cy + h*.60*np.sin(t)]),
                             closed=False, fill=False, ec=col, lw=lw*.8, zorder=6))
        tipx, tipy = cx + h*.60*np.cos(t[0]), cy + h*.60*np.sin(t[0])
        ax.add_patch(Polygon([[tipx + h*.16, tipy + h*.06], [tipx - h*.10, tipy + h*.18],
                              [tipx - h*.04, tipy - h*.16]], closed=True,
                             facecolor=col, edgecolor="none", zorder=6))
    elif kind == "pose":                                    # a molecule in a cleft
        # two walls of a pocket with the molecule down inside it, because the
        # question this stage asks is where the thing sits, not how sure we are
        _ln(ax, [cx - h*.62, cx - h*.62, cx - h*.22, cx - h*.22],
            [cy + h*.70, cy - h*.22, cy - h*.52, cy - h*.74], col, lw=lw)
        _ln(ax, [cx + h*.62, cx + h*.62, cx + h*.22, cx + h*.22],
            [cy + h*.70, cy - h*.22, cy - h*.52, cy - h*.74], col, lw=lw)
        ax.add_patch(Circle((cx, cy - h*.20), h*.26, facecolor=col, edgecolor="none",
                            zorder=6))
    elif kind == "report":                                  # a page with lines
        ax.add_patch(Polygon([[cx - h*.52, cy - h*.70], [cx - h*.52, cy + h*.70],
                              [cx + h*.26, cy + h*.70], [cx + h*.52, cy + h*.42],
                              [cx + h*.52, cy - h*.70]], closed=True, fill=False,
                             ec=col, lw=lw, zorder=6, joinstyle="round"))
        for dy in (.26, -.02, -.30):
            _ln(ax, [cx - h*.30, cx + h*.28], [cy + h*dy, cy + h*dy], col, lw=lw*.7)

def cell_blob(ax, x, y, w, hgt, face, edge, lw=1.4, rounding=.55):
    """A cell body: a rounded rectangle, which reads as a cell without pretending to be one."""
    ax.add_patch(FancyBboxPatch((x, y), w, hgt,
                                boxstyle=f"round,pad=0,rounding_size={rounding}",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=1))


# ---------------------------------------------------------------------------
# Molecular glyphs. Drawn at the same stroke weight as the data panels so a
# schematic panel sits beside a scatter without looking like clip art.
# ---------------------------------------------------------------------------

def membrane(ax, x0, x1, y, h, col="#C7D2E2", core="#EEF2F8", zorder=2):
    """A lipid bilayer spanning x0..x1, centred on y, of total thickness h."""
    ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, facecolor=core,
                           edgecolor="none", zorder=zorder))
    for yy in (y - h / 2, y + h / 2):
        ax.add_line(Line2D([x0, x1], [yy, yy], color=col, lw=1.1, zorder=zorder + 1,
                           solid_capstyle="butt"))


def helix(ax, cx, y0, y1, w, col, turns=3.0, lw=1.3, zorder=6):
    """One transmembrane helix, drawn as a coil so it reads as a helix at 6 pt."""
    t = np.linspace(0, 1, 120)
    ys = y0 + t * (y1 - y0)
    xs = cx + (w / 2) * np.sin(2 * np.pi * turns * t)
    ax.add_line(Line2D(xs, ys, color=col, lw=lw, solid_capstyle="round", zorder=zorder))


def gpcr(ax, cx, y, w, h, col, n=7):
    """A seven-transmembrane receptor sitting in a membrane centred on y.

    The helices are coils of alternating height with loops joining them at
    alternating faces, so the glyph carries the one structural fact that matters
    here: the ligand pocket is a cleft between helices, not a flat surface.
    """
    xs = cx + np.linspace(-w / 2, w / 2, n)
    tops, bots = [], []
    for i, x in enumerate(xs):
        lean = 0.10 * h * (-1 if i % 2 else 1)
        top, bot = y + h / 2 + (0.06 * h if i % 2 else 0), y - h / 2
        helix(ax, x + lean * 0.3, bot, top, w / (n * 1.9), col)
        tops.append((x, top)); bots.append((x, bot))
    for i in range(n - 1):
        pts = tops if i % 2 == 0 else bots
        (xa, ya), (xb, yb) = pts[i], pts[i + 1]
        off = 0.16 * h * (1 if i % 2 == 0 else -1)
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-", lw=1.0,
                                     color=col, zorder=5, shrinkA=0, shrinkB=0,
                                     connectionstyle=f"arc3,rad={0.9 if off > 0 else -0.9}"))


def protein_blob(ax, cx, cy, r, col, lw=1.2, zorder=6):
    """A folded protein domain: an irregular outline with secondary structure inside."""
    ang = np.linspace(0, 2 * np.pi, 9)[:-1]
    rad = r * np.array([1.0, .82, .95, .78, 1.02, .80, .92, .85])
    ax.add_patch(Polygon(np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang)],
                         closed=True, facecolor="none", edgecolor=col, lw=lw,
                         joinstyle="round", zorder=zorder))
    helix(ax, cx - r * .28, cy - r * .40, cy + r * .40, r * .34, col, turns=2.0,
          lw=lw * .85, zorder=zorder)
    for dx in (r * .30, r * .52):
        ax.add_patch(FancyArrowPatch((cx + dx, cy - r * .42), (cx + dx, cy + r * .42),
                                     arrowstyle="-|>", mutation_scale=5, lw=lw * .85,
                                     color=col, zorder=zorder, shrinkA=0, shrinkB=0))


def metabolite(ax, cx, cy, r, col, lw=1.2, zorder=6):
    """A small molecule: one ring with a short substituent."""
    ang = np.linspace(np.pi / 6, 2 * np.pi + np.pi / 6, 7)
    ax.add_patch(Polygon(np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)],
                         closed=True, facecolor="none", edgecolor=col, lw=lw,
                         joinstyle="round", zorder=zorder))
    _ln(ax, [cx + r * .87, cx + r * 1.7], [cy + r * .5, cy + r * 1.0], col, lw=lw)
    ax.add_patch(Circle((cx + r * 1.7, cy + r * 1.0), r * .22, facecolor=col, lw=0,
                        zorder=zorder))


def funnel(ax, x, y_top, w, row_h, stages, col, label_dx=0.6, fontsize=5.5,
           count_fontsize=6.5, mut="#1A1A1F"):
    """A retention funnel: one bar per stage, width proportional to the count.

    `stages` is a sequence of (label, count). The widest bar is the first stage, so
    the taper is the attrition and the printed count is the number behind it.
    """
    top = float(stages[0][1]) or 1.0
    ys = []
    for i, (label, count) in enumerate(stages):
        frac = max(count / top, 0.012) ** 0.5
        bw = w * frac
        yy = y_top - i * row_h
        ys.append(yy)
        ax.add_patch(FancyBboxPatch((x + (w - bw) / 2, yy - row_h * .34), bw, row_h * .62,
                                    boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor=col, edgecolor="none", alpha=0.18 + 0.10 * (i == 0),
                                    zorder=3))
        ax.text(x + w / 2, yy, f"{count:,}", ha="center", va="center",
                fontsize=count_fontsize, fontweight="bold", color=col, zorder=7)
        ax.text(x + w + label_dx, yy, label, ha="left", va="center",
                fontsize=fontsize, color=mut, zorder=7)
    return ys


# ---------------------------------------------------------------------------
# Flat glyphs. Each glyph is built as shapely geometry and drawn as one patch, so a
# shape made of several parts has a single outline with no seam where the parts
# overlap, and every dimension is in data units and scales with the panel.
#
# Local frame of a membrane glyph: the membrane mid-line is the y axis and +x points
# out of the cell, so the same constructor serves either cell once it is placed.
# ---------------------------------------------------------------------------
from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from matplotlib.path import Path as _MPath
from matplotlib.patches import PathPatch


def geom_patch(geom, **kw):
    """One matplotlib patch for a shapely polygon or multipolygon, holes included."""
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    verts, codes = [], []
    for poly in polys:
        poly = orient(poly, 1.0)             # exterior one way, holes the other
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)
            verts.append(xy)
            codes += [_MPath.MOVETO] + [_MPath.LINETO] * (len(xy) - 2) + [_MPath.CLOSEPOLY]
    return PathPatch(_MPath(np.concatenate(verts), codes), **kw)


def stroke(points, width):
    """A line of constant width with round ends and joins, as a polygon."""
    return LineString(points).buffer(width / 2, cap_style="round", join_style="round",
                                     quad_segs=12)


def disc(x, y, r):
    return Point(x, y).buffer(r, quad_segs=24)


def oval(x, y, rx, ry, angle=0.0):
    g = affinity.scale(Point(0, 0).buffer(1.0, quad_segs=24), rx, ry, origin=(0, 0))
    return affinity.translate(affinity.rotate(g, angle, origin=(0, 0)), x, y)


def place(geom, x, y, angle=0.0, mirror=False):
    """Move a glyph from its local frame to (x, y), rotated by `angle` degrees.

    `mirror` flips the glyph to point in -x, which is how a glyph is put on the
    right-hand cell, whose outside lies to its left.
    """
    if mirror:
        geom = affinity.scale(geom, -1, 1, origin=(0, 0))
    return affinity.translate(affinity.rotate(geom, angle, origin=(0, 0)), x, y)


def receptor_single_pass(reach=1.02, spread=0.44, w=0.21):
    """A single-pass receptor: cytoplasmic domain, transmembrane stem and a two-armed
    ectodomain that cups its ligand."""
    return unary_union([oval(-0.86, 0, 0.21, 0.31),
                        stroke([(-0.62, 0), (0.42, 0)], w),
                        stroke([(0.40, 0), (reach, spread)], w),
                        stroke([(0.40, 0), (reach, -spread)], w)])


def receptor_knob(reach=0.90, r=0.30, w=0.21):
    """A single-pass receptor ending in a globular head: the partner that a cupped
    receptor clasps."""
    return unary_union([oval(-0.86, 0, 0.21, 0.31),
                        stroke([(-0.62, 0), (reach - r * 0.6, 0)], w),
                        disc(reach, 0, r)])


def receptor_multi_pass(n=7, pitch=0.215, half=0.25, w=0.115):
    """A multi-pass receptor drawn as a serpentine through the membrane.

    The chain starts outside the cell, crosses the membrane `n` times and ends inside,
    which for seven crossings is the topology of a G-protein-coupled receptor.
    """
    r = pitch / 2
    pts = [(half + 0.36, -(n - 1) / 2 * pitch - 0.17)]            # extracellular end
    for i in range(n):
        y = (i - (n - 1) / 2) * pitch
        inward = i % 2 == 0
        xa, xb = (half, -half) if inward else (-half, half)
        pts += [(xa, y), (xb, y)]
        if i < n - 1:                                              # loop to the next helix
            side = -1 if inward else 1
            for t in np.radians(np.linspace(-90, 90, 9)[1:-1]):
                pts.append((xb + side * r * np.cos(t), y + r + r * np.sin(t)))
    pts.append((-half - 0.36, (n - 1) / 2 * pitch + 0.17))        # cytoplasmic end
    return stroke(pts, w)


def adhesion_molecule(length, n=4, w=0.34, tm=0.19):
    """An adhesion molecule reaching `length` out from the membrane mid-line.

    Returns the membrane anchor and the list of ectodomain repeats separately, so the
    repeats can be drawn as distinct beads.
    """
    anchor = unary_union([oval(-0.72, 0, 0.17, 0.25), stroke([(-0.52, 0), (0.24, 0)], tm)])
    start = 0.22
    seg = (length - start) / n
    beads = [oval(start + seg * (i + 0.5), 0, seg * 0.56, w / 2) for i in range(n)]
    return anchor, beads


def enzyme(r=0.58, cleft=0.25):
    """An enzyme: a globule with an active-site cleft opening toward +x."""
    return disc(0, 0, r).difference(disc(r * 1.02, 0, cleft))


def signal_mark(n=3, r0=0.20, r1=0.46, fan=36, w=0.075):
    """Short rays into the cytoplasm (-x): the mark for a receptor that signals."""
    rays = []
    for a in np.radians(np.linspace(-fan, fan, n)):
        rays.append(stroke([(-r0 * np.cos(a), r0 * np.sin(a)),
                            (-r1 * np.cos(a), r1 * np.sin(a))], w))
    return unary_union(rays)


# ---------------------------------------------------------------------------
# Flow diagram primitives: a ribbon whose thickness is a count, strata that leave it,
# and the badges that name the stages. All in data units, on an equal-aspect axes.
# ---------------------------------------------------------------------------

def flow_band(ax, x0, x1, y_lo, y_hi, colour, **kw):
    """A straight run of one stratum."""
    kw.setdefault("zorder", 3)
    ax.add_patch(Rectangle((x0, y_lo), x1 - x0, y_hi - y_lo, facecolor=colour,
                           edgecolor=kw.pop("edgecolor", "white"),
                           linewidth=kw.pop("linewidth", 0.5), **kw))


def flow_exit(ax, x0, x1, y_lo, y_hi, y_end, colour, r=1.0, head=0.95, **kw):
    """A stratum that runs from x0 to x1, turns downward and leaves the flow.

    The turn is a quarter annulus of inner radius `r`, so the stratum keeps its
    thickness through it, and the leg ends in an arrowhead at `y_end`. Returns the x
    of the centre of the leg, which is where its label belongs.
    """
    t = y_hi - y_lo
    cx, cy = x1, y_lo - r
    arc = np.radians(np.linspace(90, 0, 24))
    outer = np.c_[cx + (r + t) * np.cos(arc), cy + (r + t) * np.sin(arc)]
    inner = np.c_[cx + r * np.cos(arc[::-1]), cy + r * np.sin(arc[::-1])]
    wing = max(0.42, 0.32 * t)
    xa, xb = x1 + r, x1 + r + t
    verts = np.vstack([[(x0, y_hi)], outer, [(xb, y_end), (xb + wing, y_end),
                       ((xa + xb) / 2, y_end - head), (xa - wing, y_end), (xa, y_end)],
                       inner, [(x0, y_lo)]])
    kw.setdefault("zorder", 3)
    ax.add_patch(Polygon(verts, closed=True, facecolor=colour,
                         edgecolor=kw.pop("edgecolor", "white"),
                         linewidth=kw.pop("linewidth", 0.5), joinstyle="round", **kw))
    return (xa + xb) / 2


def flow_fan(ax, x0, x1, left, right, colour, **kw):
    """A stratum whose two edges move from `left` = (y_lo, y_hi) to `right` over x0..x1,
    each along an S-curve that is horizontal at both ends."""
    xm = (x0 + x1) / 2
    (a_lo, a_hi), (b_lo, b_hi) = left, right
    verts = [(x0, a_hi), (xm, a_hi), (xm, b_hi), (x1, b_hi),
             (x1, b_lo), (xm, b_lo), (xm, a_lo), (x0, a_lo), (x0, a_hi)]
    codes = [_MPath.MOVETO, _MPath.CURVE4, _MPath.CURVE4, _MPath.CURVE4,
             _MPath.LINETO, _MPath.CURVE4, _MPath.CURVE4, _MPath.CURVE4, _MPath.CLOSEPOLY]
    kw.setdefault("zorder", 3)
    ax.add_patch(PathPatch(_MPath(verts, codes), facecolor=colour,
                           edgecolor=kw.pop("edgecolor", "white"),
                           linewidth=kw.pop("linewidth", 0.5), **kw))


def flow_head(ax, x0, x1, y_lo, y_hi, colour, tip=1.6, **kw):
    """The last run of the stratum that is kept, ending in a point."""
    ym = (y_lo + y_hi) / 2
    kw.setdefault("zorder", 3)
    ax.add_patch(Polygon([(x0, y_lo), (x1 - tip, y_lo), (x1, ym), (x1 - tip, y_hi), (x0, y_hi)],
                         closed=True, facecolor=colour, edgecolor=kw.pop("edgecolor", "white"),
                         linewidth=kw.pop("linewidth", 0.5), joinstyle="round", **kw))


def badge(ax, kind, x, y, r, face, lw=0.75):
    """A stage marker: a filled disc carrying the stage glyph in white."""
    ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor="none", zorder=5))
    icon(ax, kind, x, y, r * 1.42, "white", lw=lw)


# ---------------------------------------------------------------------------
# The agent glyph. Both pipelines in this manuscript are run by LLM agents, and
# a row of plain boxes says "pipeline" and not "agent pipeline". One mark that
# reads as a machine, at badge size, carries that without a caption.
# ---------------------------------------------------------------------------

def robot(ax, cx, cy, s, col, face="white", lw=1.1, antenna=True):
    """A small robot head, centred on (cx, cy), fitting a box of side `s`.

    Drawn as geometry so it keeps the figure's stroke weight and scales with
    the panel, like the other glyphs here: a rounded head, two eyes, a mouth
    slot, side ears and an antenna. Legible down to about 10 pt.
    """
    h = s / 2
    if antenna:
        _ln(ax, [cx, cx], [cy + h * 0.72, cy + h * 1.06], col, lw=lw)
        ax.add_patch(Circle((cx, cy + h * 1.17), h * 0.13, facecolor=col,
                            edgecolor="none", zorder=7))
    # ears, drawn first so the head sits on top of them
    for side in (-1, 1):
        ax.add_patch(FancyBboxPatch((cx + side * h * 0.92 - h * 0.09, cy - h * 0.2),
                                    h * 0.18, h * 0.4,
                                    boxstyle=f"round,pad=0,rounding_size={h * 0.09}",
                                    facecolor=col, edgecolor="none", zorder=6))
    ax.add_patch(FancyBboxPatch((cx - h * 0.78, cy - h * 0.62), h * 1.56, h * 1.34,
                                boxstyle=f"round,pad=0,rounding_size={h * 0.34}",
                                facecolor=face, edgecolor=col, linewidth=lw, zorder=7))
    for side in (-1, 1):
        ax.add_patch(Circle((cx + side * h * 0.3, cy + h * 0.22), h * 0.17,
                            facecolor=col, edgecolor="none", zorder=8))
    ax.add_patch(FancyBboxPatch((cx - h * 0.34, cy - h * 0.38), h * 0.68, h * 0.17,
                                boxstyle=f"round,pad=0,rounding_size={h * 0.07}",
                                facecolor=col, edgecolor="none", zorder=8))


def agent_badge(ax, x, y, r, face, lw=0.85):
    """A stage marker for an agent: a filled disc carrying the robot in white.

    The counterpart of `badge`, which carries a task glyph. Using the two
    together in one panel is what distinguishes the steps an agent performs
    from the steps that are plain code.
    """
    ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor="none", zorder=5))
    robot(ax, x, y - r * 0.08, r * 1.30, "white", face=face, lw=lw)
