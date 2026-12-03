"""The record flow: what happens to every candidate dataset and to every sample it holds.

Drawn as Figure 1b. It lived in the Extended Data figure's own notebook until the figure
moved, and it is a module rather than a copied cell because the panel and the accounting
behind it have to stay one thing: the strata are read from `atlas_counts`, and the assert
inside `draw` refuses to produce a picture that leaves a fate out of the flow while the
ribbons still fill the frame.
"""
from __future__ import annotations

import figstyle
import schematic as S
from figstyle import BLUE, INK, MUT
from matplotlib.patches import Rectangle

#: the seven stages, in the order they run, placed above the part of the flow each acts on
STAGES = ['Harvest', 'Curate', 'Fetch', 'Standardise', 'Harmonise', 'Annotate', 'Review']


def num(n: int) -> str:
    """A count set in bold inside an otherwise regular label."""
    return r'$\mathbf{' + f'{n:,}'.replace(',', '{,}') + '}$'


def draw(ax, H, *, dataset_fate, sample_fate, n_labelled, n_datasets, stage_fact):
    """Draw the flow into `ax`, which is 100 units wide and `H` high at equal aspect.

    Ribbon thickness is a count: of datasets left of the dark node in the middle, and of
    samples right of it, where the processed datasets are re-expressed as the samples they
    hold. `stage_fact` gives the one line printed under each stage name, each read from
    what that stage wrote.
    """
    KEPT, LOST = BLUE, ['#CDD2DA', '#DEE1E7']
    T = 9.4                                    # thickness of a full block
    y_top = H - 6.2                            # the flat upper edge of the ribbon
    y_bot = y_top - T
    y_end = y_bot - 3.3                        # where the leg of an exit ends
    X0, X_NODE, X_FAN, X_END = 1.3, 41.6, 47.2, 99.6

    def tone(t, colour):
        # a stratum too thin to survive a white outline is drawn darker and stroked in
        # its own colour, so that a count of 70 is still a visible line
        if t >= 0.3:
            return colour, {}
        dark = figstyle.shade(colour, 0.80)
        return dark, dict(edgecolor=dark, linewidth=0.7)

    def exit_label(x, n, words):
        ax.text(x, y_end - 2.25, num(n), ha='center', va='baseline', fontsize=5.6, color=INK)
        for k, line in enumerate(words.split('\n')):
            ax.text(x, y_end - 3.75 - 1.4 * k, line, ha='center', va='baseline',
                    fontsize=4.8, color=MUT)

    # ---- datasets: strata leave from the bottom, in the order the stages reject them
    n_d = int(dataset_fate.sum())
    y = y_bot
    for i, (name, x_exit, words) in enumerate([
            ('out of scope', 12.6, 'not spatial\nor not human'),
            ('restricted access', 19.9, 'restricted\naccess'),
            ('raw data only', 26.6, 'raw data\nonly'),
            ('awaiting processing', 33.6, 'awaiting\nprocessing')]):
        t = dataset_fate[name] / n_d * T
        colour, style = tone(t, LOST[i % 2])
        x_leg = S.flow_exit(ax, X0, x_exit, y, y + t, y_end, colour, **style)
        exit_label(x_leg, int(dataset_fate[name]), words)
        y += t
    y_proc = y
    S.flow_band(ax, X0, X_NODE, y_proc, y_top, KEPT)
    ax.add_patch(Rectangle((X0 - 0.55, y_bot), 0.55, T, facecolor=INK, edgecolor='none', zorder=4))
    ax.add_patch(Rectangle((X_NODE, y_proc), 0.55, y_top - y_proc, facecolor=INK,
                           edgecolor='none', zorder=4))

    # ---- samples: the processed datasets, re-expressed as the samples they hold
    n_s = int(sample_fate.sum())
    strata = [('format not recognised', 50.6, 'format not\nrecognised'),
              ('no coordinates', 58.2, 'no\ncoordinates'),
              ('failed to materialise', 65.0, 'failed to\nmaterialise'),
              ('re-deposited or not human', 73.5, 're-deposited\nor not human'),
              ('quarantined', 87.6, 'quarantined\nat review')]
    # Every fate has to leave the flow somewhere. A fate that exists in the accounting but
    # is missing from this list is simply not drawn, and the ribbons still fill the frame,
    # so the picture reads as complete while 102 samples have quietly left it.
    strata_names = {n for n, _x, _w in strata}
    assert strata_names | {'in the atlas'} == set(sample_fate.index), (
        f'undrawn fates: {set(sample_fate.index) - strata_names - {"in the atlas"}}')
    c = 0.0
    for i, (name, x_exit, words) in enumerate(strata + [('in the atlas', None, None)]):
        f = sample_fate[name] / n_s
        left = (y_proc + c * (y_top - y_proc), y_proc + (c + f) * (y_top - y_proc))
        right = (y_bot + c * T, y_bot + (c + f) * T)
        colour, style = (KEPT, {}) if x_exit is None else tone(f * T, LOST[i % 2])
        S.flow_fan(ax, X_NODE + 0.55, X_FAN, left, right, colour, **style)
        if x_exit is None:
            S.flow_head(ax, X_FAN, X_END, right[0], right[1], KEPT)
            y_atlas = right[0]
        else:
            x_leg = S.flow_exit(ax, X_FAN, x_exit, right[0], right[1], y_end, colour, **style)
            exit_label(x_leg, int(sample_fate[name]), words)
        c += f

    # the samples that carry cell-type labels, as a darker band inside the kept stratum
    t_lab = n_labelled / n_s * T
    ax.add_patch(Rectangle((73.4, y_top - t_lab), X_END - 2.1 - 73.4, t_lab,
                           facecolor=figstyle.shade(KEPT, 0.62), edgecolor='none', zorder=4))

    # ---- what the ribbon is carrying, written on it and above it
    ax.text(X0 - 0.55, y_top + 0.95, f'{num(n_d)} candidate datasets', ha='left',
            va='baseline', fontsize=5.6, color=INK)
    ax.text(X_NODE + 0.28, y_top + 0.95,
            f"{num(int(dataset_fate['processed']))} datasets hold {num(n_s)} samples",
            ha='center', va='baseline', fontsize=5.6, color=INK)
    ax.text(X_END, y_top + 0.95, f"{num(int(sample_fate['in the atlas']))} samples in the atlas",
            ha='right', va='baseline', fontsize=5.6, color=INK)
    ax.text(74.2, y_top - t_lab / 2, f'{n_labelled:,} with cell types', ha='left',
            va='center', fontsize=4.6, color='white', zorder=6)
    ax.text(X_END - 3.0, (y_atlas + y_top - t_lab) / 2,
            f'from {n_datasets:,} datasets', ha='right', va='center',
            fontsize=5.0, color='white', zorder=6)
    ax.text(X0 + 0.8, (y_proc + y_top) / 2, 'processed', ha='left', va='center',
            fontsize=5.0, color='white', zorder=6)

    # ---- the seven stages, each above the part of the flow it acts on
    for i, name in enumerate(STAGES):
        x = 1.75 + 14.1 * i
        S.badge(ax, name.lower(), x, H - 1.9, 1.5, INK, lw=0.7)
        ax.text(x + 2.25, H - 1.6, name, ha='left', va='baseline', fontsize=6.2,
                fontweight='bold', color=INK)
        ax.text(x + 2.25, H - 3.25, stage_fact[name], ha='left', va='baseline', fontsize=4.8,
                color=MUT)
