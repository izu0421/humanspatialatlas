"""Renumber Extended Data Figures to citation order, everywhere at once.

A figure id appears in six places, and missing one leaves the manuscript
internally inconsistent in a way no single file shows:

  1. the notebook filename                 edf5_range_families.ipynb
  2. the figstyle.save() call inside it     figstyle.save(fig, 'EDF5')
  3. the legend and heading inside it       "Extended Data Figure 5 - ..."
  4. the rendered outputs                   figures/EDF5.png / .pdf / .svg
  5. the page generator's registry          hsa/hsa/manuscript.py FIGURES
  6. every citation in MANUSCRIPT.md        "Extended Data Figure 5", "...Figure 5e"

The remap is a permutation with cycles -- EDF1 becomes EDF4 while EDF4 becomes
EDF5 -- so every rename goes through a temporary namespace first. Renaming in
place would have one figure overwrite another and the loss would be silent.

Citations wrap across lines in the Markdown ("Extended Data\nFigure 7c, d"), so
the text substitution works on a normalised view and writes back preserving the
original line breaks; a line-based pass silently misses the wrapped ones. That
same wrapping is what made a first pass of this audit report two defects that did
not exist.

Usage:
    python renumber_figures.py --dry-run
    python renumber_figures.py
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

MS = Path(__file__).resolve().parent
REPO = MS.parent
REGISTRY = REPO / "hsa" / "hsa" / "manuscript.py"
FIGDIR = MS / "figures"

# old EDF number -> new EDF number, in order of first citation in the text
REMAP = {10: 1, 3: 2, 4: 3, 5: 4, 1: 5, 2: 6, 8: 7, 6: 8, 9: 9, 7: 10}

# the notebook that builds each OLD figure id (edf6 builds two figures)
NOTEBOOK = {
    1: "edf1_interaction_range", 2: "edf2_method_replication",
    3: "edf3_platform_saturation", 4: "edf4_statistic_components",
    5: "edf5_range_families", 6: "edf6_recurrence_null",
    7: "edf7_benchmark_validity", 8: "edf8_coexpression_confound",
    9: "edf6_recurrence_null", 10: "edf10_pipeline_accounting",
}

# a notebook's new basename comes from the figure it builds; the one that builds
# two keeps a single file, named for the lower of its two new numbers
NEW_STEM = {}
for old, new in REMAP.items():
    stem = NOTEBOOK[old]
    tail = stem.split("_", 1)[1]
    cur = NEW_STEM.get(stem)
    if cur is None or new < cur[0]:
        NEW_STEM[stem] = (new, f"edf{new}_{tail}")


def sub_ids(text: str) -> str:
    """Rewrite every EDF<n> token and 'Extended Data Figure <n>' via a temp namespace."""
    # EDF<n> tokens, word-boundary so EDF1 does not match inside EDF10
    text = re.sub(r"\bEDF(\d+)\b",
                  lambda m: f"__EDFTMP{REMAP[int(m.group(1))]}__"
                  if int(m.group(1)) in REMAP else m.group(0), text)
    # "Extended Data Figure <n>", allowing a line break anywhere in the phrase
    # whitespace between EVERY word of the phrase, not only between "Data" and
    # "Figure": a line break fell inside "Extended Data" once and that single citation
    # silently kept its old number, which collided with another figure's new one
    text = re.sub(r"Extended(\s+)Data(\s+)Figure(\s+)(\d+)",
                  lambda m: (f"Extended{m.group(1)}Data{m.group(2)}Figure{m.group(3)}"
                             f"__EDFNUMTMP{REMAP[int(m.group(4))]}__")
                  if int(m.group(4)) in REMAP else m.group(0), text)
    text = re.sub(r"__EDFTMP(\d+)__", lambda m: f"EDF{m.group(1)}", text)
    text = re.sub(r"__EDFNUMTMP(\d+)__", lambda m: m.group(1), text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    act = not a.dry_run

    print("remap (old -> new), in citation order:")
    for old, new in sorted(REMAP.items(), key=lambda kv: kv[1]):
        print(f"  EDF{old:<3d} -> EDF{new:<3d}  {NOTEBOOK[old]}")
    cycles = [o for o, n in REMAP.items() if o != n]
    print(f"\n{len(cycles)} of {len(REMAP)} figures change number; "
          f"renaming via a temporary namespace to avoid collisions")

    # --- 1. notebooks: contents, then filename ---
    print("\nnotebooks:")
    for stem, (_, new_stem) in sorted(NEW_STEM.items()):
        src = MS / f"{stem}.ipynb"
        if not src.exists():
            print(f"  MISSING {src.name}")
            continue
        txt = src.read_text()
        new_txt = sub_ids(txt)
        changed = new_txt != txt
        dest = MS / f"{new_stem}.ipynb"
        print(f"  {src.name:36s} -> {dest.name:36s} "
              f"{'content rewritten' if changed else 'content unchanged'}")
        if act:
            src.write_text(new_txt)
            if dest != src:
                shutil.move(str(src), str(dest))

    # --- 2. rendered figures, via temp names ---
    print("\nrendered figures:")
    moves = []
    for old, new in REMAP.items():
        for ext in ("png", "pdf", "svg"):
            f = FIGDIR / f"EDF{old}.{ext}"
            if f.exists():
                moves.append((f, FIGDIR / f"__tmp_EDF{new}.{ext}", FIGDIR / f"EDF{new}.{ext}"))
    print(f"  {len(moves)} files to move")
    if act:
        for src, tmp, _ in moves:
            shutil.move(str(src), str(tmp))
        for _, tmp, dest in moves:
            shutil.move(str(tmp), str(dest))
        print("  moved via temporary names")

    # --- 3. the page generator's registry ---
    print("\nregistry:")
    reg = REGISTRY.read_text()
    new_reg = sub_ids(reg)
    # the registry also names notebook stems
    for stem, (_, new_stem) in NEW_STEM.items():
        new_reg = new_reg.replace(f"'{stem}'", f"'{new_stem}'")
    print(f"  {REGISTRY.relative_to(REPO)}: "
          f"{'rewritten' if new_reg != reg else 'unchanged'}")
    if act:
        REGISTRY.write_text(new_reg)

    # --- 4. prose ---
    print("\nprose:")
    for name in ("MANUSCRIPT.md", "README.md"):
        f = MS / name
        if not f.exists():
            continue
        t = f.read_text()
        nt = sub_ids(t)
        # README maps each notebook FILENAME to its figure label, so the stems have to
        # be rewritten here too or the table points at files that no longer exist
        for stem, (_, new_stem) in NEW_STEM.items():
            nt = nt.replace(f"{stem}.ipynb", f"__STEMTMP_{new_stem}__.ipynb")
        nt = re.sub(r"__STEMTMP_([a-z0-9_]+)__", r"\1", nt)
        n_before = len(re.findall(r"Extended Data\s+Figure\s+\d+", t.replace("\n", " ")))
        print(f"  {name}: {n_before} Extended Data citations, "
              f"{'rewritten' if nt != t else 'unchanged'}")
        if act:
            f.write_text(nt)

    if not act:
        print("\ndry run: nothing written")
        return 0

    # --- 5. verify the result is in citation order ---
    print("\nverifying:")
    txt = (MS / "MANUSCRIPT.md").read_text().replace("\n", " ")
    order, seen = [], set()
    for m in re.finditer(r"Extended Data\s+Figure\s+(\d+)", txt):
        n = int(m.group(1))
        if n not in seen:
            seen.add(n)
            order.append(n)
    print(f"  ED first-mention order is now: {order}")
    ok = order == sorted(order) and order == list(range(1, len(order) + 1))
    print(f"  in ascending order with no gaps: {ok}")
    if order != list(range(1, len(order) + 1)):
        missing = sorted(set(range(1, max(order) + 1)) - set(order))
        print(f"  GAP: figures {missing} are never cited, so the sequence skips them")
    uncited = sorted(set(REMAP.values()) - seen)
    print(f"  never cited: {uncited or 'none'}")
    for new in sorted(set(REMAP.values())):
        p = FIGDIR / f"EDF{new}.png"
        if not p.exists():
            print(f"  MISSING render: EDF{new}.png")
    return 0 if ok and not uncited else 1


if __name__ == "__main__":
    raise SystemExit(main())
