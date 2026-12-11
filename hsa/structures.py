"""Build structures.html: the pairs that pass every gate of the orphan-receptor screen.

Everything on the page is read from the screen's own hits tables
(chaperone/reports/hits/{meta,spatial}.json), so the page cannot drift from them.
The numbers quoted in a hit's `why` sentence are parsed with a regex that has to
match every confirmed entry; the build stops if one does not.

    python -m hsa.structures
"""
from __future__ import annotations

import datetime
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                  # the hsa repository
HITS = ROOT.parent / "chaperone" / "reports" / "hits"
TEMPLATE = Path(__file__).with_name("structures_template.html")
OUT = ROOT / "structures.html"
PDB_DIR = ROOT / "structures" / "s"
EVIDENCE = "https://www.yizhouyu.com/chaperone/reports/hits/pair/"

RE_PROT = re.compile(
    r"Folded as (?P<product>.+?), (?P<n>\d+) residues?: (?P<pae>[\d.]+) Å interface PAE"
    r".*?against (?P<precursor>[\d.]+) for the precursor.*?and (?P<decoy>[\d.]+) for a decoy", re.S)
RE_LIG = re.compile(
    r"ipTM (?P<iptm>[\d.]+) \(cut (?P<iptm_cut>[\d.]+)\) and ligand pLDDT (?P<plddt>[\d.]+) "
    r"\(cut (?P<plddt_cut>[\d.]+)\), with the ligand (?P<enclosed>[\d.]+) enclosed", re.S)
RE_RANGE = re.compile(r"_(\d+)-(\d+)$")


def _text(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def _first_sentence(s: str) -> str:
    t = _text(s)
    if not t:
        return ""
    t = re.split(r"(?<=[.!?])\s", t, maxsplit=1)[0].rstrip(".")
    return t[0].upper() + t[1:]


def _chain_counts(pdb: Path) -> dict:
    """Atoms per chain, split by record type. Read-only; used to check the files drawn."""
    n: dict = {}
    for line in pdb.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            key = (line[21], line[:6].strip())
            n[key] = n.get(key, 0) + 1
    return n


def build() -> dict:
    meta = json.loads((HITS / "meta.json").read_text())
    spatial = json.loads((HITS / "spatial.json").read_text())["entries"]
    conf = {k: v for k, v in meta.items() if v["role"].endswith("-confirmed")}
    assert conf, "no confirmed entries in meta.json"

    PDB_DIR.mkdir(parents=True, exist_ok=True)
    wanted, groups = set(), {"prot": [], "lig": []}
    for key, v in conf.items():
        kind = "protein" if v["role"].startswith("protein") else "ligand"
        rec, lig = [s.strip() for s in v["label"].split("+")]
        assert rec == v["receptor"], (key, rec, v["receptor"])
        why = _text(v["why"])
        m = (RE_PROT if kind == "protein" else RE_LIG).search(why)
        assert m, f"cannot parse the evidence sentence of {key}: {why[:120]}"
        g = m.groupdict()

        slug = re.sub(r"[^A-Za-z0-9]+", "_", v["label"])
        assert slug + ".pdb" not in wanted, f"two hits share the name {slug}"
        wanted.add(slug + ".pdb")
        src = HITS / v["file"]
        shutil.copyfile(src, PDB_DIR / (slug + ".pdb"))
        atoms = _chain_counts(src)
        rc, lc = v["receptor_chain"], v["ligand_chain"]
        assert atoms.get((rc, "ATOM"), 0) > 500, (key, atoms)
        assert atoms.get((lc, "ATOM" if kind == "protein" else "HETATM"), 0) > 0, (key, atoms)

        page = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_") + ".html"
        link = (f' · <a href="{EVIDENCE}{page}">evidence</a>' if (HITS / "pair" / page).exists() else "")
        caveat = _first_sentence(v.get("caveat", ""))
        caveat = f" · caveat: {html.escape(caveat[0].lower() + caveat[1:])}" if caveat else ""

        contacts = (f'{v["n_contacts"]}',
                    f'receptor residues in contact: {v["ext_contacts"]} outside the cell, '
                    f'{v["tm_contacts"]} in the membrane, {v["cyt_contacts"]} inside')
        if kind == "protein":
            rng = RE_RANGE.search(key)
            assert rng, key
            n_res = int(g["n"])
            assert int(rng[2]) - int(rng[1]) + 1 == n_res == int(v["partner_residues"]), (key, rng.groups(), n_res)
            assert float(g["pae"]) < float(g["precursor"]) < float(g["decoy"]), (key, g)
            readout = (f'<b>{html.escape(g["product"])}</b> · residues {rng[1]}–{rng[2]} of '
                       f'{html.escape(lig)} · {n_res} residues{caveat}{link}')
            facts = [(f'<span class="h">{g["pae"]}</span><em>vs</em><span class="l">{g["decoy"]}</span> Å',
                      "predicted interface error, this ligand against a decoy of the same length. Lower is better"),
                     contacts]
            sp = [p for p in spatial.get(key, {}).get("pairs", []) if p["a"] == rec and p["b"] == lig]
            if sp:
                facts.append((f'{sp[0]["closer"]}<em>of</em>{sp[0]["meas_sections"]}',
                              "tissue sections where cells with the ligand sit closer to receptor cells "
                              "than a depth-matched null"))
            order = float(g["pae"])
        else:
            n_res = 1
            assert float(g["iptm"]) >= float(g["iptm_cut"]) and float(g["plddt"]) >= float(g["plddt_cut"]), (key, g)
            readout = f'<b>{html.escape(lig)}</b> · small molecule in the receptor pocket{caveat}{link}'
            facts = [(f'<span class="h">{g["iptm"]}</span><em>cut</em>{float(g["iptm_cut"]):g}',
                      "ipTM, confidence in the interface, against the calibrated cut"),
                     (f'<span class="h">{g["plddt"]}</span><em>cut</em>{float(g["plddt_cut"]):g}',
                      "ligand pLDDT, confidence in where the ligand sits"),
                     (f'{round(float(g["enclosed"]) * 100)}%',
                      f'of the ligand enclosed by the pocket, {v["n_contacts"]} receptor residues in contact')]
            order = -float(g["iptm"])

        groups["prot" if kind == "protein" else "lig"].append(dict(
            rec=rec, lig=lig, kind=kind, rc=rc, lc=lc, n_res=n_res,
            file=f"structures/s/{slug}.pdb", contacts=sorted(int(c) for c in v["contacts"]),
            axis={k: [round(x, 2) for x in v["axis"][k]] for k in ("ext", "cyt")},
            tm_spans=[[int(a), int(b)] for a, b in v["tm_spans"]],
            readout=readout, facts=[list(f) for f in facts], _order=order, _key=key))

    for g in groups.values():
        g.sort(key=lambda d: d["_order"])
        for d in g:
            del d["_order"], d["_key"]
    for old in PDB_DIR.glob("*.pdb"):                       # one current answer per page
        if old.name not in wanted:
            old.unlink()

    page = TEMPLATE.read_text()
    fill = {"__META__": json.dumps(groups, ensure_ascii=False, separators=(",", ":")),
            "__N_PASS__": str(len(conf)), "__N_PROT__": str(len(groups["prot"])),
            "__N_LIG__": str(len(groups["lig"])), "__N_ALL__": str(len(meta)),
            "__BUILT__": datetime.date.today().isoformat()}
    for k, val in fill.items():
        assert k in page, k
        page = page.replace(k, val)
    assert not re.search(r"__[A-Z_]+__", page), "unfilled placeholder"
    OUT.write_text(page)
    return groups


if __name__ == "__main__":
    g = build()
    for k, items in g.items():
        for d in items:
            print(f'{k:5s} {d["rec"]:8s} + {d["lig"]:14s} contacts {len(d["contacts"]):3d}  '
                  f'{" | ".join(re.sub("<[^>]+>", " ", f[0]).strip() for f in d["facts"])}')
    print("wrote", OUT, f"({OUT.stat().st_size / 1e3:.0f} kB)",
          "and", len(list(PDB_DIR.glob("*.pdb"))), "structures",
          f"({sum(p.stat().st_size for p in PDB_DIR.glob('*.pdb')) / 1e6:.1f} MB)")
