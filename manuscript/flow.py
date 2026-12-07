"""The alluvial-and-violin instrument, for Figure 1b.

A COPY of /data/yzy21/yy/tatlas/scripts/ms_flow.py as it stood on 2026-12-07, with its three
figure-level helpers (flow_figure, panel_letter, save) removed: this panel is drawn into a cell
of an existing figure, and the HSA takes its canvas, panel letters and saving from `figstyle`.

It is a copy, not an import, on purpose. The two live in different papers with different house
styles, so they are expected to diverge, and an absolute-path import across repositories would
break the moment either is moved. What must NOT diverge silently is the layout maths, so a fix
to `spread`, `band` or `alluvial` here is worth carrying back to the other copy by hand.

Columns of nodes stacked top to bottom with heights proportional to a weight on ONE scale, joined
by cubic-Bezier bands, one band per (source node, target node, colour key, style key); beside the
leaves, a horizontal violin on a log10 axis with the median as a dot.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.transforms import blended_transform_factory
from scipy.stats import gaussian_kde

TAIL = re.compile(r"other|unassigned|uncertain|several|not stated|not on")


# The level-1 lineage key, Okabe-Ito. It lives here, not in a notebook cell, because manuscript
# Figure 1b and the Figure 9 panels both colour by it and two copies would drift apart.
LINEAGE_COLOUR = {"T CD4": "#0072B2", "T CD8": "#D55E00", "T MAI": "#009E73", "iNKT": "#CC79A7",
                  "T G/D": "#E69F00", "other": "#56B4E9",
                  "uncertain (CD4/CD8 disagreement)": "#7f7f7f", "unassigned": "#bdbdbd",
                  "not on expression map": "#dcdcdc"}


def fmt_n(n):
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e5:
        return f"{n / 1e3:.0f}k"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return f"{int(n)}"


def points_per_unit(ax):
    """Points per y data unit of an axes placed with fig.add_axes."""
    height_in = ax.get_position().height * ax.figure.get_figheight()
    low, high = ax.get_ylim()
    return height_in * 72 / abs(high - low)


def spread(centres, min_sep, low, high):
    """Label positions closest (least squares) to the centres with at least min_sep between neighbours, within [low, high]."""
    c = np.asarray(centres, float)
    n = len(c)
    if n == 0:
        return c
    min_sep = min(min_sep, (high - low) / max(n - 1, 1))
    z = c - min_sep * np.arange(n)
    blocks = []
    for v in z:                                   # pool-adjacent-violators: non-decreasing fit of z
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, k = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += k
    fit = np.concatenate([[s / k] * k for s, k in blocks])
    fit = np.clip(fit, low, high - min_sep * (n - 1))
    return fit + min_sep * np.arange(n)


def band(x0, a0, a1, x1, b0, b1):
    xm = (x0 + x1) / 2
    verts = [(x0, a0), (xm, a0), (xm, b0), (x1, b0), (x1, b1), (xm, b1), (xm, a1), (x0, a1), (x0, a0)]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 3 + [MplPath.LINETO] + [MplPath.CURVE4] * 3 + [MplPath.CLOSEPOLY]
    return MplPath(verts, codes)


def alluvial(ax, flows, columns, colour, colours, weight="cells", style=None, styles=None, orders=None, groups=None,
             names=None, node_width=0.06, gap=0.004, max_gap=0.03, grey_first=True, label_min_points=7,
             label_size=6, label_all=(), label_side=None, node_colours=None, leaf_ax=None, leaf_text=None,
             leaf_size=6.5, leaf_sep_points=8.5, titles=None):
    """Draw an alluvial plot of `flows` (one row per path, a `weight` column) over `columns` (left to right) on `ax`,
    whose x runs 0 .. len(columns) - 1 and y 0 (top) .. 1. Returns the node table and the leaf rows (label slots)."""
    names = names or {}
    styles = styles or {}
    colour_rank = {c: i for i, c in enumerate(colours)}
    style_rank = {s: i for i, s in enumerate(styles)}
    total = flows[weight].sum()
    n_max = max(flows[c].nunique() for c in columns)
    scale = (1 - gap * (n_max - 1)) / total
    pos, node_rows = {}, []
    for k, col in enumerate(columns):
        size = flows.groupby(col, observed=True)[weight].sum()
        size = size[size > 0]
        if orders and col in orders:
            listed = [n for n in orders[col] if n in size.index]
            order = listed + [n for n in size.sort_values(ascending=False).index if n not in listed]
        else:
            if k == 0:
                bary = pd.Series(0.0, index=size.index)
            else:
                prev = columns[k - 1]
                pair = flows.groupby([prev, col], observed=True)[weight].sum().reset_index()
                pair = pair[pair[weight] > 0]
                pair["centre"] = [sum(pos[(prev, p)]) / 2 for p in pair[prev]]
                pair["wc"] = pair.centre * pair[weight]
                agg = pair.groupby(col)[["wc", weight]].sum()
                bary = agg.wc / agg[weight]
            if groups and col in groups:
                group_column, group_order = groups[col]
                major = (flows.groupby([col, group_column], observed=True)[weight].sum().reset_index()
                         .sort_values(weight).drop_duplicates(col, keep="last").set_index(col)[group_column])
                rank = major.map({g: i for i, g in enumerate(group_order)}).fillna(len(group_order))
            else:
                rank = pd.Series(0, index=size.index)
            key = pd.DataFrame({"group": rank.reindex(size.index), "tail": [bool(TAIL.search(str(n))) for n in size.index],
                                "bary": bary.reindex(size.index).round(9), "size": -size})
            order = list(key.sort_values(["group", "bary", "tail", "size"]).index)
        heights = size[order].to_numpy() * scale
        n = len(order)
        step = min((1 - heights.sum()) / (n - 1), max_gap) if n > 1 else 0
        y = (1 - heights.sum() - step * (n - 1)) / 2
        if col == colour:
            purity = pd.Series(size.index, index=size.index)
        else:
            purity = flows.groupby([col, colour], observed=True)[weight].sum().reset_index()
            purity = purity[purity[weight] > 0]
            purity = purity.groupby(col)[colour].agg(lambda s: s.iloc[0] if len(s) == 1 else None)
        for name, h in zip(order, heights):
            pos[(col, name)] = (y, y + h)
            node_rows.append({"column": col, "node": name, "y0": y, "y1": y + h, "cells": size[name],
                              "colour_key": purity.get(name)})
            y += h + step
    nodes = pd.DataFrame(node_rows)

    # bands
    for k in range(len(columns) - 1):
        src, dst = columns[k], columns[k + 1]
        keys = list(dict.fromkeys([src, dst, colour] + ([style] if style else [])))
        agg = flows.groupby(keys, observed=True)[weight].sum().reset_index()
        agg = agg[agg[weight] > 0].reset_index(drop=True)
        src_y = np.array([pos[(src, s)][0] for s in agg[src]])
        dst_y = np.array([pos[(dst, d)][0] for d in agg[dst]])
        c_rank = agg[colour].map(colour_rank).fillna(99).to_numpy()
        s_rank = agg[style].map(style_rank).fillna(99).to_numpy() if style else np.zeros(len(agg))
        h = agg[weight].to_numpy() * scale
        start_src, start_dst = np.zeros(len(agg)), np.zeros(len(agg))
        cursor = {}
        for i in np.lexsort((s_rank, c_rank, dst_y, src_y)):
            node = agg[src].iat[i]
            start_src[i] = cursor.get(node, pos[(src, node)][0])
            cursor[node] = start_src[i] + h[i]
        cursor = {}
        for i in np.lexsort((s_rank, c_rank, src_y, dst_y)):
            node = agg[dst].iat[i]
            start_dst[i] = cursor.get(node, pos[(dst, node)][0])
            cursor[node] = start_dst[i] + h[i]
        for i in range(len(agg)):
            look = styles.get(agg[style].iat[i], {}) if style else {}
            face = to_rgba(colours.get(agg[colour].iat[i], "#999999"), look.get("alpha", 0.75))
            ax.add_patch(PathPatch(band(k + node_width, start_src[i], start_src[i] + h[i], k + 1, start_dst[i], start_dst[i] + h[i]),
                                   facecolor=face, lw=0, hatch=look.get("hatch"), hatchcolor=look.get("hatchcolor", "white")))
    # nodes
    for r in nodes.itertuples():
        k = columns.index(r.column)
        fill = "#9a9a9a" if (grey_first and k == 0) else colours.get(r.colour_key, "#555555")
        if node_colours and r.column in node_colours:
            fill = node_colours[r.column].get(r.node, fill)
        ax.add_patch(Rectangle((k, r.y0), node_width, r.y1 - r.y0, facecolor=fill, lw=0))

    # labels of inner columns: nodes tall enough, not a pass-through of a same-named parent
    ppu = points_per_unit(ax)
    parent_name = {}
    for k in range(1, len(columns)):
        pair = flows.groupby([columns[k - 1], columns[k]], observed=True)[weight].sum().reset_index()
        pair = pair[pair[weight] > 0]
        for node, sub in pair.groupby(columns[k]):
            parent_name[(columns[k], node)] = sub[columns[k - 1]].iloc[0] if len(sub) == 1 else None
    for k, col in enumerate(columns[:-1]):
        inner = nodes[nodes.column == col].copy()
        inner = inner[[parent_name.get((col, n)) != n for n in inner.node]]
        if k > 0 and col not in label_all:
            inner = inner[(inner.y1 - inner.y0) * ppu >= label_min_points]
        if inner.empty:
            continue
        inner["centre"] = (inner.y0 + inner.y1) / 2
        inner["slot"] = spread(inner.centre.to_numpy(), (label_size + 1.6) / ppu, 0.0, 1.0)
        for r in inner.itertuples():
            text = names.get(col, {}).get(r.node, r.node)
            moved = abs(r.slot - r.centre) > (r.y1 - r.y0) / 2
            # An inner column labels to its right by default. `label_side` puts a column's labels
            # on its left instead, for the case where the bands LEAVING a column are dense and the
            # ones arriving are thin: a column of many small nodes then has somewhere to write.
            left = (label_side or {}).get(col, "right") == "left"
            if k == 0 or left:
                ax.text(k - (0.07 if moved else 0.03), r.slot, text, ha="right", va="center", fontsize=label_size,
                        **({} if k == 0 else dict(bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))))
                if moved:
                    ax.plot([k, k - 0.06], [r.centre, r.slot], lw=0.4, color="#9a9a9a", clip_on=False)
            else:
                ax.text(k + node_width + (0.07 if moved else 0.03), r.slot, text, ha="left", va="center", fontsize=label_size,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
                if moved:
                    ax.plot([k + node_width, k + node_width + 0.06], [r.centre, r.slot], lw=0.4, color="#6a6a6a", clip_on=False)
    if titles:
        for k, t in enumerate(titles):
            ax.text(k + node_width / 2, -0.012, t, ha="center", va="bottom", fontsize=7)

    # leaf labels, spread and joined by leader lines
    last = columns[-1]
    leaves = nodes[nodes.column == last].copy()
    leaves["centre"] = (leaves.y0 + leaves.y1) / 2
    leaves["slot"] = spread(leaves.centre.to_numpy(), leaf_sep_points / ppu, 0.0, 1.0)
    x_end = ax.get_xlim()[1]
    x0 = len(columns) - 1 + node_width
    for r in leaves.itertuples():
        text = leaf_text(r) if leaf_text else names.get(last, {}).get(r.node, r.node)
        if text is None:
            continue
        ax.plot([x0, x0 + 0.06, x_end - 0.08, x_end], [r.centre, r.centre, r.slot, r.slot], lw=0.4, color="#9a9a9a",
                clip_on=False, solid_capstyle="butt")
        target = leaf_ax if leaf_ax is not None else ax
        tx = blended_transform_factory(target.transAxes, target.transData)
        target.text(0.02 if leaf_ax is not None else 1.0, r.slot, text, transform=tx, ha="left", va="center", fontsize=leaf_size)
    return nodes, leaves


def violins(ax, slots, samples, colours, row_height, n_text=True, xlabel="cells per donor (log10)",
            n_label="donors", n_empty="no donor id"):
    """One horizontal violin per row (log10 of the samples), median as a dot, n counted at the right.

    `n_label` names what the right-hand count IS. It is a parameter and not the word "donors"
    because the count is simply len(values): in Figure 1b one value is one SECTION, and a column
    of section counts under the heading "donors" would be read as a donor count and believed.
    """
    top = 0
    for y, values, colour in zip(slots, samples, colours):
        v = np.log10(np.asarray(values, float))
        if len(v):
            top = max(top, v.max())
        if len(v) >= 3 and np.ptp(v) > 0:
            grid = np.linspace(v.min(), v.max(), 120)
            dens = gaussian_kde(v)(grid)
            dens = dens / dens.max() * row_height / 2
            ax.fill_between(grid, y - dens, y + dens, color=colour, alpha=0.6, lw=0.3, edgecolor=colour)
        elif len(v):
            ax.plot(v, np.full(len(v), y), "|", ms=3, color=colour, mew=0.6)
        if len(v):
            ax.plot(np.median(v), y, "o", ms=2.2, color="black", zorder=3)
        if n_text:
            ax.text(1.02, y, f"{len(v):,}" if len(v) else n_empty, transform=blended_transform_factory(ax.transAxes, ax.transData),
                    ha="left", va="center", fontsize=5.5, color="#555555")
    ax.set_xlim(-0.15, np.ceil(top) + 0.15)
    ax.set_xticks(range(int(np.ceil(top)) + 1))
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.4)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=7)
    if n_text:
        ax.text(1.02, -0.012, n_label, transform=blended_transform_factory(ax.transAxes, ax.transData), ha="left", va="bottom", fontsize=6)
