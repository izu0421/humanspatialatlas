#!/usr/bin/env python3
"""Assemble MANUSCRIPT.md, the figures and their legends into one .docx to be rewritten.

The page at manuscript.html is for reading; this is for editing. It carries the text, then
every figure as an image with the legend the notebook that drew it wrote, in the order
`FIGURES` lists them, so a collaborator can rewrite a paragraph and its figure caption in
one document without opening a notebook.

Legends are read from the notebooks, never retyped, for the same reason the page reads
them: a legend that is copied is a legend that drifts from the panels it describes.

    python build_docx.py            # -> HSA_manuscript_<date>.docx beside this file

A reference .docx is deliberately NOT passed to pandoc: `--reference-doc` copies the
template's own media into the output, and the group's template carries its figures.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
# manuscript/ is a symlink inside the package checkout, so the package sits beside it
PKG = next(q for q in (HERE.parent / "hsa" / "manuscript.py",
                       HERE.parent / "hsa" / "hsa" / "manuscript.py") if q.exists())
WIDTH = "6.3in"                       # a portrait page with the default pandoc margins

SECTIONS = [("Figure ", "Main figure legends"),
            ("Extended Data Figure ", "Extended data figure legends"),
            ("Supplementary Figure ", "Supplementary figure legends")]


def figures() -> list[tuple[str, str, str, str]]:
    """(notebook stem, file stem, label, title), read as a literal from manuscript.py."""
    for node in ast.parse(PKG.read_text()).body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "FIGURES" for t in node.targets):
            return [tuple(ast.literal_eval(e)) for e in node.value.elts]
    raise SystemExit(f"no FIGURES list in {PKG}")


def legend(stem: str, label: str) -> str:
    """The legend cell for `label`, as markdown, from the notebook that draws it."""
    nb = json.loads((HERE / f"{stem}.ipynb").read_text())
    for cell in reversed(nb["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"]).lstrip()
        if text.startswith(f"**{label} "):
            return text.strip()
    raise SystemExit(f"{stem}.ipynb carries no legend for {label}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=HERE / f"HSA_manuscript_{date.today():%Y-%m-%d}.docx")
    args = ap.parse_args()

    # A reviewer rewriting this needs to know which version they hold: the text and the
    # figures move most days, and a comment against a number that has since changed costs
    # them the work twice.
    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True)
    stamp = (f"*Built {date.today():%-d %B %Y} from commit "
             f"{head.stdout.strip() or 'unknown'}. Figures and legends are generated; every "
             "number in a legend is printed by the notebook that drew the figure.*\n")
    parts = [(HERE / "MANUSCRIPT.md").read_text().rstrip(), "\n" + stamp]
    seen: set[str] = set()
    missing: list[str] = []

    for notebook_stem, stem, label, _title in figures():
        png = FIGDIR / f"{stem}.png"
        if not png.exists():
            missing.append(f"{label} ({png.name})")
            continue
        for prefix, head in SECTIONS:
            if label.startswith(prefix) and head not in seen:
                seen.add(head)
                parts.append(f"\n\\newpage\n\n## {head}\n")
        # the image first, then its legend, which is how the figure is read
        parts.append(f"![]({png.as_posix()}){{ width={WIDTH} }}\n")
        parts.append(legend(notebook_stem, label) + "\n")

    md = HERE / ".manuscript_for_docx.md"
    md.write_text("\n".join(parts) + "\n")
    cmd = ["pandoc", str(md), "-f", "markdown+raw_tex", "-o", str(args.out),
           "--resource-path", str(FIGDIR), "--toc", "--toc-depth=2"]
    subprocess.run(cmd, check=True)
    md.unlink()

    size = args.out.stat().st_size / 1e6
    print(f"wrote {args.out} ({size:,.1f} MB)")
    if missing:
        print("MISSING, so not in the document:", ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
