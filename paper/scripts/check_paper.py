"""Validate a --keep-logs --keep-intermediates Tectonic build and package it."""

import re
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.check_output(args, cwd=root, text=True)


for ext in ("log", "blg"):
    log = (root / f"main.{ext}").read_text()
    issues = re.findall(
        r"^.*(?:warning[:_-]|overfull|underfull|undefined|multiply defined|^!).*$",
        log,
        re.I | re.M,
    )
    assert not issues, issues

txt = run("pdftotext", "-layout", "main.pdf", "-")
assert not re.search(r"\?\?|\[\?\]|\ufffd", txt)
pages = int(re.search(r"Pages:\s+(\d+)", run("pdfinfo", "main.pdf"))[1])
assert len(txt.rstrip().split("\f")) == pages
figs = sorted(root.glob("figures/fig*.pdf"))
tables = sorted(root.glob("generated/table_*.tex"))
assert len(figs) == len(tables) == 5
for kind in ("Figure", "Table"):
    assert re.findall(r"^\s*" + kind + r" (\d+)\. ", txt, re.M) == [
        str(i) for i in range(1, len(figs) + 1)
    ]
assert len(run("pdfimages", "-list", "main.pdf").splitlines()) == 2
tex = [root / "main.tex", *sorted(root.glob("sections/*.tex"))]
source = "\n".join(f.read_text() for f in tex)
assert source.count(r"\begin{theorem}") == source.count(r"\begin{proof}") == 3
assert source.count(r"\begin{algorithm}") == 1
assert r"\begin{tabular" not in source
for f in figs:
    assert source.count(f.name) == 1
for f in tables:
    assert source.count(r"\tabdata{" + f.stem.removeprefix("table_") + "}") == 1
with tarfile.open(root / "fluxlease-arxiv.tar.gz", "w:gz") as bundle:
    for f in [
        *tex,
        root / "main.bbl",
        root / "references.bib",
        *figs,
        *tables,
        root / "generated/facts.tex",
    ]:
        bundle.add(f, arcname=str(f.relative_to(root)))
print(
    f"Verified {pages} pages, {len(figs)} vector figures, {len(tables)} tables, clean logs and resolved references."
)
