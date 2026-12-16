"""Figure 1d: the organs of the atlas on a woman's body, coloured by their cells or spots.

The organ totals are the ones printed on panel b (`fig1_b_flow.organ_of`), so the two panels
cannot disagree. Organ shapes come from the female anatomogram of the EBI Expression Atlas
(CC BY 4.0, attributed in the legend) and are kept in `body_map_shapes.json` under their UBERON
ids; the few organs it lacks are drawn here at their anatomical position.

`draw` refuses to produce a picture that leaves an organ out: every label of the roll-up is
either on the body or in the list beside it.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextToPath
from scipy.interpolate import splev, splprep
from scipy.optimize import isotonic_regression
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union

from figstyle import INK

#: pale yellow to dark purple, lightness falling all the way; red and blue stay free for the
#: platform classes of panel b
RAMP = LinearSegmentedColormap.from_list(
    "cells", ["#FDF3D8", "#FDD49A", "#FBA566", "#EF6F5C", "#C8406F", "#8C2981", "#2F1160"])
NORM = LogNorm(1e5, 1.5e8, clip=True)
BODY_FILL, FEATURE, LEADER = "#F6F4F1", "#DCD6CF", "#4A4A52"
MIDLINE = 52.7

#: labels of the roll-up that a woman's body cannot show, or that name no single organ
LISTED = {"intestine unspecified": "intestine, part not given", "organ not assigned": "organ not assigned",
          "embryo or whole body": "embryo or whole body", "prostate": "prostate",
          "soft tissue": "soft tissue", "testis": "testis", "penis": "penis"}

# organ -> the point its leader line ends on, by the block of labels it belongs to
UPPER_LEFT = {"brain": (47.5, 6), "spinal cord": (52.6, 18), "artery": (50.0, 27.2), "skin": (26.3, 45),
              "thymus": (51.2, 38.6), "lung": (44, 46), "pleura": (41.2, 61), "liver": (43.5, 65),
              "pancreas": (51, 69.5), "large intestine": (42.2, 78), "small intestine": (48, 80)}
LOWER_LEFT = {"urinary bladder": (49, 87), "skeletal muscle": (40.5, 110), "bone": (43.5, 146)}
UPPER_RIGHT = {"lymphoid": (68.2, 41), "heart": (55, 45), "breast": (63, 48), "esophagus": (55.5, 55.5),
               "peripheral nerve": (80, 58), "stomach": (56.5, 65), "kidney": (60.5, 68),
               "peritoneum": (64.5, 76)}
LOWER_RIGHT = {"bone marrow": (64, 93), "urethra": (52.7, 94), "adipose": (70, 103)}
HEAD = {"eye": (56, 13), "inner ear": (57.9, 16.2), "oral cavity": (54.6, 20.9), "pharynx": (53.2, 26.6), "larynx": (53.2, 28.4),
        "thyroid gland": (54.2, 30)}
PELVIS = {"fallopian tube": (57.5, 87.8), "uterus": (55, 90.5), "placenta": (54.2, 89.2),
          "ovary": (58.6, 90.8), "cervix": (53.3, 94.6), "vagina": (52.9, 96.6)}
SYNOVIUM = {"synovium": (62.5, 137.2)}


def amount(n) -> str:
    """The number format of panel b: 146.93M, 578k."""
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


# ---------------------------------------------------------------------------------------------
# shapes
# ---------------------------------------------------------------------------------------------
def _to_path(record):
    """One path per record; strokes without area (cut lines in the artwork) are dropped."""
    parts, start = [], None
    for name, points in record:
        points = [tuple(p) for p in points]
        if name == "moveTo":
            start = points[0]
            parts.append(([start], [MPath.MOVETO]))
            continue
        verts, codes = parts[-1]
        if name == "lineTo":
            verts += points; codes.append(MPath.LINETO)
        elif name == "curveTo":
            verts += points; codes += [MPath.CURVE4] * 3
        elif name == "qCurveTo":
            verts += points; codes += [MPath.CURVE3] * 2
        elif name == "closePath":
            verts.append(start); codes.append(MPath.CLOSEPOLY)
    kept = [(v, c) for v, c in parts if len(v) > 2 and np.ptp(np.array(v), axis=0).min() > 0.02]
    return MPath([x for v, _ in kept for x in v], [x for _, c in kept for x in c]) if kept else None


def _area(paths):
    """Filled area of some paths, for the shapes derived from others."""
    fine = 200           # curves are flattened in units of the drawing, so enlarge first
    return unary_union([Polygon(p / fine).buffer(0) for path in paths
                        for p in MPath(path.vertices * fine, path.codes).to_polygons(closed_only=True)
                        if len(p) > 3])


def _paths(shape):
    return [MPath(np.array(p.exterior.coords), closed=True) for p in getattr(shape, "geoms", [shape])]


def _blob(points, width=0.0):
    """A closed blob through some points, or a tube of the given width along them."""
    points = np.array(points, float)
    if width:
        tck, _ = splprep(points.T, s=0, k=min(3, len(points) - 1))
        return _paths(LineString(np.array(splev(np.linspace(0, 1, 80), tck)).T).buffer(width / 2))
    tck, _ = splprep(np.vstack([points, points[:1]]).T, s=0, per=True)
    return [MPath(np.array(splev(np.linspace(0, 1, 120), tck)).T, closed=True)]


def _oval(x, y, rx, ry):
    return _paths(Polygon([(x + rx * np.cos(t), y + ry * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)]))


def layers(shapes):
    """Organs back to front, for the body, the magnified head and the magnified pelvis."""
    def organ(*ids):
        made = [_to_path(r) for i in ids for r in shapes["organs"][i]]
        return [path for path in made if path is not None]

    def her_left(paths):
        return [p for p in paths if p.get_extents().x0 > MIDLINE]

    skin = organ("0000014")
    silhouette = _paths(Polygon(_area(skin).exterior))
    gut = _area(organ("0002107", "0000945", "0001155", "0001153", "0002108"))
    peritoneum = _paths(unary_union([gut.convex_hull.buffer(0.4), gut.buffer(0.9)]))
    throat = _area(organ("0000341"))
    x0, y0, x1, y1 = throat.bounds
    cut = y0 + 0.30 * (y1 - y0)
    pharynx, larynx = _paths(throat.intersection(box(x0, y0, x1, cut))), _paths(throat.intersection(box(x0, cut, x1, y1)))
    cord = _blob([(52.7, 11), (52.6, 20), (52.7, 30), (52.7, 42), (52.9, 55), (52.9, 66)], 1.5)
    thymus = _blob([(52.6, 36.4), (54.2, 37.0), (55.2, 39.5), (54.9, 42.3), (53.3, 41.6), (52.6, 40.6),
                    (51.9, 41.6), (50.2, 42.3), (49.9, 39.5), (51.0, 37.0)])
    urethra = _blob([(52.6, 91.0), (52.6, 93.5), (52.6, 96.0)], 1.1)
    mouth = _blob([(49.7, 20.7), (51.3, 19.8), (52.2, 19.5), (52.7, 19.75), (53.2, 19.5), (54.1, 19.8),
                   (55.7, 20.7), (54.4, 21.7), (52.7, 22.1), (51.0, 21.7)])
    tonsils = _oval(50.9, 26.5, 0.5, 0.75) + _oval(54.3, 26.5, 0.5, 0.75)
    ears = _oval(57.9, 16.2, 0.75, 0.75) + _oval(47.5, 16.2, 0.75, 0.75)
    # lymph nodes of the neck, armpits and groin; the other patches would hide organs
    shapes_ln = [_area([path]) for path in organ("0000029")[:6]]
    shapes_ln[2:4] = [s.convex_hull for s in shapes_ln[2:4]]
    nodes = [path for s in shapes_ln for path in _paths(s)]
    lungs = _paths(_area(organ("0002048")).buffer(0.5).buffer(-0.5))            # closes cuts in the artwork
    ovaries = _paths(_area(organ("0000992")).buffer(0.3).buffer(-0.3))
    kidneys = _paths(_area(organ("0002113")))

    body = [                                             # organ, paths, window (x0, y0, x1, y1) or None
        ("adipose", organ("0001013")[2:3], (62, 78, 80, 130)),
        ("peripheral nerve", organ("0001021")[2:3], (65.5, 25, 106, 106)),
        ("artery", [organ("0001637")[i] for i in (9, 10)], (0, 11, MIDLINE, 106)),
        ("skeletal muscle", organ("0001134"), None),
        ("bone marrow", organ("0002371"), None),
        ("bone", organ("0002481"), None),
        ("synovium", organ("0007844"), None),
        ("spinal cord", cord, None),
        ("peritoneum", peritoneum, None),
        ("pleura", organ("0000977"), None),
        ("esophagus", organ("0001043"), None),
        ("lung", lungs, None),
        ("heart", organ("0000948"), None),
        ("thymus", thymus, None),
        ("kidney", kidneys, None),
        ("lymphoid", nodes + organ("0002106"), None),
        ("small intestine", organ("0002108"), None),
        ("large intestine", organ("0001155", "0001153", "0001052"), None),
        ("liver", organ("0002107"), None),
        ("stomach", organ("0000945"), None),
        ("pancreas", organ("0001264"), None),
        ("kidney", her_left(kidneys), None),             # one kidney is brought to the front
        ("urethra", urethra, None),
        ("urinary bladder", organ("0001255"), None),
        ("breast", her_left(organ("0000310")), None),    # one breast, so that a lung shows
        ("brain", organ("0000955"), None)]
    head = [
        ("esophagus", organ("0001043"), None),
        ("pharynx", organ("0001728") + pharynx, None),
        ("larynx", larynx, None),
        ("thyroid gland", organ("0002046"), None),
        ("oral cavity", mouth, None),
        ("lymphoid", tonsils + nodes[:2], None),
        ("eye", organ("0000970"), None),
        ("inner ear", ears, None),
        ("brain", organ("0000955"), None)]
    pelvis = [
        ("ovary", ovaries, None),
        ("fallopian tube", organ("0003889"), None),
        ("uterus", organ("0000995", "0001295"), None),
        ("placenta", organ("0001987"), None),
        ("vagina", organ("0000996"), None),
        ("cervix", _paths(_area(organ("0000002"))), None)]
    features = [p for p in map(_to_path, shapes["outline"]) if p is not None]     # eyes, nose, lips, folds
    return dict(body=body, head=head, pelvis=pelvis, skin=skin, silhouette=silhouette, features=features)


# ---------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------
def _on_organ(anchors, drawn, skin):
    """Each point moved to the nearest place inside the visible part of its organ."""
    areas = [(o, _area(p).intersection(box(*w)) if w else _area(p)) for o, p, w in drawn]
    edges = sorted((Polygon(p).buffer(0) for path in skin for p in path.to_polygons()), key=lambda p: -p.area)
    areas.append(("skin", edges[0].difference(edges[1])))          # the band between the two outlines
    moved = {}
    for organ, at in anchors.items():
        visible = unary_union([
            area.difference(unary_union([a for o, a in areas[i + 1:] if o != organ] or [Polygon()]))
            for i, (o, area) in enumerate(areas) if o == organ])
        for margin in (0.45, 0.3, 0.2, 0.1, 0.05, 0.0):  # thin organs allow less margin
            inside = visible.buffer(-margin)
            if not inside.is_empty:
                spot = nearest_points(inside, Point(at))[0]
                if spot.distance(Point(at)) < 1.2:
                    break
        assert visible.buffer(1e-6).contains(spot) and spot.distance(Point(at)) < 1.2, (organ, spot, at)
        moved[organ] = (spot.x, spot.y)
    return moved


def _arrange(anchors, x, gap, low, high):
    """Label heights, as close to the organs as `gap` allows, in an order in which no leaders cross."""
    def lines(order):
        base = np.arange(len(order)) * gap
        y = isotonic_regression(np.array([anchors[o][1] for o in order], float) - base).x + base
        y = np.clip(y, low + base, high - base[::-1])
        return y, [LineString([(x, v), anchors[o]]) for o, v in zip(order, y)]

    def crossings(order):
        return sum(a.crosses(b) for a, b in itertools.combinations(lines(order)[1], 2))

    order = sorted(anchors, key=lambda o: anchors[o][1])
    best, improved = crossings(order), True
    while best and improved:
        improved = False
        for i, j in itertools.combinations(range(len(order)), 2):
            trial = order.copy()
            trial[i], trial[j] = trial[j], trial[i]
            c = crossings(trial)
            if c < best:
                order, best, improved = trial, c, True
    assert best == 0, f"{best} leader lines cross"
    return dict(zip(order, lines(order)[0]))


def draw(ax, counts, *, fontsize=6.0):
    """Draw the map into `ax`. `counts` is cells or spots per organ label of the roll-up.

    The axes is in units of the anatomogram, y down, at equal aspect; its height is set to the
    body and its width follows from the box.
    """
    fig = ax.figure
    side = ax.get_position()
    width, height = side.width * fig.get_figwidth(), side.height * fig.get_figheight()
    unit = 197.0 / height                                # anatomogram units per inch
    x_left = 58.2 - width * unit / 2
    ax.set_xlim(x_left, x_left + width * unit)
    ax.set_ylim(196.0, -1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    pt = unit / 72                                       # one point in anatomogram units
    gap, cap = fontsize * 1.48 * pt, fontsize * 0.716 * pt
    chip = cap * 1.02

    def colour(organ):
        return RAMP(NORM(counts[organ]))

    art = layers(json.loads((Path(__file__).resolve().parent / "body_map_shapes.json").read_text()))

    def put(path, fc, edge, clip=None, z=1.0):
        patch = ax.add_patch(PathPatch(path, fc=fc, ec="white" if edge else "none", lw=edge,
                                       joinstyle="round", zorder=z))
        if clip is not None:
            patch.set_clip_path(clip)

    # ---- the body
    for path in art["silhouette"]:
        put(path, BODY_FILL, 0)
    for path in art["features"]:
        put(path, FEATURE, 0)
    for organ, paths, window in art["body"]:
        clip = window and Rectangle(window[:2], window[2] - window[0], window[3] - window[1], transform=ax.transData)
        for path in paths:
            put(path, colour(organ), 0.3, clip)
    for path in art["skin"]:
        put(path, colour("skin"), 0)

    # ---- two regions magnified, because their organs are too small at this scale
    def inset(drawn, centre, radius, at, size):
        centre, at = np.array(centre, float), np.array(at, float)
        step = (at - centre) / np.hypot(*(at - centre))
        ax.plot(*np.array([centre + step * radius, at - step * size]).T, color=INK, lw=0.5, zorder=4)
        ax.add_patch(Circle(centre, radius, fc="none", ec=INK, lw=0.5, zorder=4))
        ax.add_patch(Circle(at, size, fc="white", ec="none", zorder=7))
        ax.add_patch(Circle(at, size, fc="none", ec=INK, lw=0.7, zorder=9))
        rim = Circle(at, size, transform=ax.transData)

        def move(points):
            return (np.asarray(points, float) - centre) * size / radius + at

        def add(path, fc, edge):
            put(MPath(move(path.vertices), path.codes), fc, edge, rim, 8)

        for path in art["silhouette"]:
            add(path, BODY_FILL, 0)
        for path in art["features"]:
            add(path, FEATURE, 0)
        for organ, paths, _ in drawn:
            for path in paths:
                add(path, colour(organ), 0.35)
        for path in art["skin"]:
            add(path, colour("skin"), 0)
        return move

    in_head = inset(art["head"], (52.7, 22.2), 12.0, (84.0, 14.6), 14.6)
    in_pelvis = inset(art["pelvis"], (52.8, 92.0), 8.5, (84.0, 147.0), 16.5)

    # ---- labels: a chip of the organ's colour, its name and its count
    family = FontProperties().get_family()               # widths are measured unhinted, so they hold at any dpi
    ruler = TextToPath()
    labelled = []

    def label(organ, x, y, toward, anchor=None, name=None, z=5.0):
        ax.add_patch(FancyBboxPatch((x - (chip if toward < 0 else 0), y - chip / 2), chip, chip,
                                    boxstyle="round,pad=0,rounding_size=0.5", fc=colour(organ), ec="#6B5A4E",
                                    lw=0.25, zorder=z))
        words = [(name or organ, "normal"), (amount(counts[organ]), "bold")]
        at = x + toward * (chip + 2.2 * pt)
        for word, weight in words[::toward]:
            ax.text(at, y + cap / 2, word, fontweight=weight, fontsize=fontsize, color=INK, zorder=z,
                        ha="left" if toward > 0 else "right", va="baseline")
            font = FontProperties(family=family, weight=weight, size=fontsize)
            at += toward * (ruler.get_text_width_height_descent(word, font, False)[0] + 3.0) * pt
        if anchor is not None:
            ax.plot([x - toward * 0.8, anchor[0]], [y, anchor[1]], color=LEADER, lw=0.4, zorder=z)
            ax.plot(*anchor, "o", ms=1.7, mfc=INK, mec="white", mew=0.3, zorder=z + 0.1)
        labelled.append(organ)

    XL, XR = 14.5, 100.5
    for anchors, drawn, move, x, toward, low, high in [
            (UPPER_LEFT, "body", None, XL, -1, 3, 66), (LOWER_LEFT, "body", None, XL, -1, 109, 122),
            (HEAD, "head", in_head, XR, 1, 1.5, 30.6), (UPPER_RIGHT, "body", None, XR, 1, 36.6, 81),
            (LOWER_RIGHT, "body", None, XR, 1, 108.5, 122), (PELVIS, "pelvis", in_pelvis, XR + 1.5, 1, 131, 163)]:
        points = _on_organ(anchors, art[drawn], art["skin"])
        if move is not None:
            points = {o: tuple(move(p)) for o, p in points.items()}
        for organ, y in _arrange(points, x, gap, low, high).items():
            label(organ, x, y, toward, points[organ], z=5 if move is None else 10)
    label("synovium", 74, 173, 1, _on_organ(SYNOVIUM, art["body"], art["skin"])["synovium"])

    x_list = x_left + 0.5
    ax.text(x_list, 135 + cap / 2, "not on this body", fontsize=fontsize, fontweight="bold", color=INK, va="baseline")
    for i, (organ, name) in enumerate(LISTED.items()):
        label(organ, x_list, 135 + gap * (i + 1.1), 1, name=name)
    assert sorted(labelled) == sorted(counts.index), set(counts.index) ^ set(labelled)

    # ---- the colour scale
    x0, x1 = x_list + 1.5, 22.0
    bar = fig.add_axes([side.x0 + (x0 - x_left) / unit / fig.get_figwidth(),
                        side.y0 + (196 - 185.0) / unit / fig.get_figheight(),
                        (x1 - x0) / unit / fig.get_figwidth(), 0.075 / fig.get_figheight()])
    cb = fig.colorbar(ScalarMappable(NORM, RAMP), cax=bar, orientation="horizontal", extend="min")
    cb.set_ticks([1e5, 1e6, 1e7, 1e8], labels=["100k", "1M", "10M", "100M"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=fontsize, length=2, width=0.5, pad=1.5)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Cells or spots", fontsize=fontsize + 0.4, labelpad=1.5)
    return labelled
