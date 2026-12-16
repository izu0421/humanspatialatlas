"""The record flow: what happens to every candidate dataset and to every sample it holds.

Drawn as Figure 1c, from top to bottom so that it fits half a row. It lived in the Extended
Data figure's own notebook until the figure moved, and it is a module rather than a copied
cell because the panel and the accounting behind it have to stay one thing: the strata are
read from `atlas_counts`, and the assert inside `draw` refuses to produce a picture that
leaves a fate out of the flow while the ribbons still fill the frame.
"""
from __future__ import annotations

import figstyle
import schematic as S
from figstyle import BLUE, INK, MUT
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

#: the seven stages, in the order they run, placed beside the part of the flow each acts on
STAGES = ['Harvest', 'Curate', 'Fetch', 'Standardise', 'Harmonise', 'Annotate', 'Review']

#: inches per unit of the panel; badges and arrowheads are sized in these units
UNIT = 0.0684


class _Turned:
    """An axes on which a flow drawn left to right comes out top to bottom.

    The ribbons are drawn by `schematic` in (along, across) coordinates, where exits leave
    toward negative `across`. Here `along` runs down the page from `top` and `across` runs
    from `right` to the left, so the exits leave to the right, where their labels are.
    """

    def __init__(self, ax, right, top):
        self.ax, self.right, self.top = ax, right, top

    def add_patch(self, patch):
        path = patch.get_path().transformed(patch.get_patch_transform())
        turned = [(self.right - across, self.top - along) for along, across in path.vertices]
        self.ax.add_patch(PathPatch(
            MPath(turned, path.codes), facecolor=patch.get_facecolor(), edgecolor=patch.get_edgecolor(),
            linewidth=patch.get_linewidth(), joinstyle='round', zorder=patch.get_zorder()))


def num(n: int) -> str:
    """A count set in bold inside an otherwise regular label."""
    return r'$\mathbf{' + f'{n:,}'.replace(',', '{,}') + '}$'


def draw(ax, W, H, *, dataset_fate, sample_fate, n_labelled, n_datasets, stage_fact):
    """Draw the flow into `ax`, which is `W` wide and `H` high in units of `UNIT` inches.

    Ribbon thickness is a count: of datasets above the dark node in the middle, and of
    samples below it, where the processed datasets are re-expressed as the samples they
    hold. `stage_fact` gives the one line printed under each stage name, each read from
    what that stage wrote.
    """
    KEPT, LOST = BLUE, ['#CDD2DA', '#DEE1E7']
    T = 9.4                                    # thickness of a full block
    X_LEFT = 14.4                              # the straight left edge of the ribbon
    X_RIGHT = X_LEFT + T
    Y_TOP = H - 2.6
    LEG = -2.4                                 # where the leg of an exit ends, across the flow
    X_WORDS = X_RIGHT - LEG + 1.7              # where the exit labels start
    flow = _Turned(ax, X_RIGHT, Y_TOP)

    L = Y_TOP - 0.4                            # length of the flow
    A_NODE, A_FAN = 0.395 * L, 0.475 * L
    first, last = 0.030 * L, 0.880 * L         # where the first and the last exit turn

    def tone(t, colour):
        # a stratum too thin to survive a white outline is drawn darker and stroked in
        # its own colour, so that a count of 70 is still a visible line
        if t >= 0.3:
            return colour, {}
        dark = figstyle.shade(colour, 0.80)
        return dark, dict(edgecolor=dark, linewidth=0.7)

    def exit_label(along, n, words):
        y = Y_TOP - along
        ax.text(X_WORDS, y + 0.25, num(n), ha='left', va='baseline', fontsize=6.0, color=INK)
        ax.text(X_WORDS, y - 1.0, words, ha='left', va='baseline', fontsize=5.4, color=MUT)

    # ---- datasets: strata leave to the right, in the order the stages reject them
    n_d = int(dataset_fate.sum())
    rejected = [('out of scope', 'not spatial or not human'), ('restricted access', 'restricted access'),
                ('raw data only', 'raw data only'), ('awaiting processing', 'awaiting processing')]
    across = 0.0
    for i, (name, words) in enumerate(rejected):
        t = dataset_fate[name] / n_d * T
        colour, style = tone(t, LOST[i % 2])
        turn = first + i * (A_NODE - 4.6 - first) / (len(rejected) - 1)
        leg = S.flow_exit(flow, 0.0, turn, across, across + t, LEG, colour, **style)
        exit_label(leg, int(dataset_fate[name]), words)
        across += t
    kept = across
    S.flow_band(flow, 0.0, A_NODE, kept, T, KEPT, edgecolor='none')
    S.flow_band(flow, -0.55, 0.0, 0.0, T, INK, edgecolor='none')
    S.flow_band(flow, A_NODE, A_NODE + 0.55, kept, T, INK, edgecolor='none', zorder=4)

    # ---- samples: the processed datasets, re-expressed as the samples they hold
    n_s = int(sample_fate.sum())
    strata = [('format not recognised', 'format not recognised'), ('no coordinates', 'no coordinates'),
              ('failed to materialise', 'failed to materialise'),
              ('re-deposited or not human', 're-deposited or not human'),
              ('quarantined', 'quarantined at review')]
    # Every fate has to leave the flow somewhere. A fate that exists in the accounting but
    # is missing from this list is simply not drawn, and the ribbons still fill the frame,
    # so the picture reads as complete while 102 samples have quietly left it.
    strata_names = {n for n, _w in strata}
    assert strata_names | {'in the atlas'} == set(sample_fate.index), (
        f'undrawn fates: {set(sample_fate.index) - strata_names - {"in the atlas"}}')
    c = 0.0
    for i, (name, words) in enumerate(strata + [('in the atlas', None)]):
        f = sample_fate[name] / n_s
        before = (kept + c * (T - kept), kept + (c + f) * (T - kept))
        after = (c * T, (c + f) * T)
        colour, style = (KEPT, dict(edgecolor='none')) if words is None else tone(f * T, LOST[i % 2])
        S.flow_fan(flow, A_NODE + 0.55, A_FAN, before, after, colour, **style)
        if words is None:
            S.flow_head(flow, A_FAN, L, after[0], after[1], KEPT, edgecolor='none')
            in_atlas = after[0]
        else:
            turn = A_FAN + 0.6 + i * (last - A_FAN - 0.6) / (len(strata) - 1)
            leg = S.flow_exit(flow, A_FAN, turn, after[0], after[1], LEG, colour, **style)
            exit_label(leg, int(sample_fate[name]), words)
        if f * T >= 0.3:                       # one stratum, so no outline where its two halves meet
            S.flow_band(flow, A_FAN - 0.25, A_FAN + 0.25, after[0] + 0.06, after[1] - 0.06, colour,
                        edgecolor='none', zorder=3.5)
        c += f

    # the samples that carry cell-type labels, as a darker band inside the kept stratum
    labelled = n_labelled / n_s * T
    S.flow_band(flow, 0.62 * L, L - 2.1, T - labelled, T, figstyle.shade(KEPT, 0.62), edgecolor='none', zorder=4)

    # ---- what the ribbon is carrying, written on it and beside it
    ax.text(X_LEFT, Y_TOP + 1.15, f'{num(n_d)} candidate datasets', ha='left', va='baseline',
            fontsize=6.0, color=INK)
    for k, line in enumerate([f"{num(int(dataset_fate['processed']))} datasets", f'hold {num(n_s)} samples']):
        ax.text(X_RIGHT + 1.2, Y_TOP - A_NODE - 0.2 - 1.45 * k, line, ha='left', va='baseline',
                fontsize=6.0, color=INK)
    ax.text(X_RIGHT + 1.2, Y_TOP - L + 1.5, f"{num(int(sample_fate['in the atlas']))} samples in the atlas",
            ha='left', va='baseline', fontsize=6.0, color=INK)
    ax.text(X_RIGHT + 1.2, Y_TOP - L + 0.2, f'from {n_datasets:,} datasets', ha='left', va='baseline',
            fontsize=5.4, color=MUT)
    ax.text(X_LEFT + labelled / 2, Y_TOP - 0.64 * L, f'{n_labelled:,} with cell types', ha='center', va='top',
            rotation=90, fontsize=5.4, color='white', zorder=6)
    ax.text(X_LEFT + (T - kept) / 2, Y_TOP - 0.03 * L, 'processed', ha='center', va='top', rotation=90,
            fontsize=5.4, color='white', zorder=6)

    # ---- the seven stages, each beside the part of the flow it acts on
    for i, name in enumerate(STAGES):
        y = Y_TOP - 0.2 - i * (L - 3.6) / (len(STAGES) - 1)
        S.badge(ax, name.lower(), 1.6, y, 1.5, INK, lw=0.7)
        ax.text(3.8, y + 0.25, name, ha='left', va='baseline', fontsize=6.4, fontweight='bold', color=INK)
        ax.text(3.8, y - 1.15, stage_fact[name], ha='left', va='baseline', fontsize=5.4, color=MUT)
