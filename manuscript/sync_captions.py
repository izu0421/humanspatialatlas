#!/usr/bin/env python3
"""Write the figure titles in `hsa/manuscript.py` into the notebooks' caption cells.

The manuscript page renders the LEGEND, which is the notebook's own final markdown
cell, and that cell opens with its own bold `<label> -- <title>.` run. The title in
`FIGURES` is only the image's alt text and the caption of last resort. So renaming a
figure means rewriting that bold run in the notebook, and the two would drift the
moment one was edited alone. This script makes `FIGURES` the one place a title is
written: it replaces each notebook's leading bold run and leaves the legend body,
which describes the panels, untouched.

The titles are read out of `manuscript.py` with `ast`, not imported, so the script
runs with no environment and cannot be affected by anything else in the package.

    python sync_captions.py --check   # report drift, write nothing
    python sync_captions.py           # rewrite the caption headings
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANUSCRIPT_PY = HERE.parent / "hsa" / "hsa" / "manuscript.py"
if not MANUSCRIPT_PY.exists():  # the package sits beside the notebooks in some checkouts
    MANUSCRIPT_PY = HERE.parent / "hsa" / "manuscript.py"

HEAD = re.compile(r"^\*\*(.*?)\*\*", re.S)
WIDTH = 88


def figures() -> list[tuple[str, str, str, str]]:
    """The FIGURES list, read as a literal so this script imports nothing."""
    tree = ast.parse(MANUSCRIPT_PY.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "FIGURES" for t in node.targets):
            return [tuple(ast.literal_eval(e)) for e in node.value.elts]
    raise SystemExit(f"no FIGURES list in {MANUSCRIPT_PY}")


def heading(label: str, title: str) -> str:
    """`**<label> -- <title>:**`, wrapped, in the house style of LEGEND_STYLE.md.

    An EN dash and a trailing colon, both taken from the group's own manuscript: the
    colon is there because the panel paragraphs that follow complete the sentence.
    """
    text = f"{label} – {title}".rstrip(".:")
    return "**" + textwrap.fill(text + ":", WIDTH - 4) + "**"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report drift, write nothing")
    args = ap.parse_args()

    changed, missing = [], []
    for notebook_stem, _stem, label, title in figures():
        path = HERE / f"{notebook_stem}.ipynb"
        if not path.exists():
            missing.append((label, f"no notebook {path.name}"))
            continue
        nb = json.loads(path.read_text())
        # the caption for THIS label: one notebook can carry two (EDF8 and EDF9),
        # so the cell is found by its own label and never by position
        target = None
        for cell in nb["cells"]:
            if cell["cell_type"] != "markdown":
                continue
            if "".join(cell["source"]).lstrip().startswith(f"**{label} "):
                target = cell
        if target is None:
            missing.append((label, f"{path.name} carries no caption cell for this label"))
            continue
        text = "".join(target["source"]).lstrip()
        m = HEAD.match(text)
        want = heading(label, title)
        # The title is its own paragraph. The page splits a legend on blank lines, so a
        # title that runs straight into panel a renders as one block with it while every
        # other panel gets its own, which reads as a typo rather than a style.
        rest = text[m.end():].lstrip("\n")
        new = want + "\n\n" + rest
        if new == text:
            continue
        changed.append((label, " ".join(m.group(1).split())[:70]))
        if not args.check:
            target["source"] = new.splitlines(keepends=True)
            path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")

    verb = "would rewrite" if args.check else "rewrote"
    for label, old in changed:
        print(f"{verb} {label}: was {old!r}")
    for label, why in missing:
        print(f"MISSING {label}: {why}")
    print(f"{len(changed)} {verb}, {len(missing)} missing")
    return 1 if missing and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
