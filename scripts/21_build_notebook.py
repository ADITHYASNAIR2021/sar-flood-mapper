"""Build notebooks/FloodKD_Colab_Kaggle.ipynb: the whole repository as one runnable Colab / Kaggle notebook.

Every project file is embedded verbatim in a ``%%writefile`` cell (with a short note on what it does), and the
notebook re-checks each written file against a SHA-256 manifest, so the code it runs is identical to this repo.
Then it builds the same two Python environments and runs the same pipeline scripts in the same order.

    python scripts/21_build_notebook.py           # (re)build after any code change
    python scripts/21_build_notebook.py --check   # verify the notebook still matches the repo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "FloodKD_Colab_Kaggle.ipynb"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _notebook_text import FILE_NOTES, GROUPS, PIPELINE, PREAMBLE  # noqa: E402

SKIP_DIRS = {"model", "samples", "__pycache__", ".pytest_cache"}
SUFFIXES = {".py", ".yaml", ".md", ".txt", ".csv", ".tex", ".bib", ".toml", ".ps1", ".sh", ""}
EXCLUDE = {"scripts/21_build_notebook.py", "scripts/_notebook_text.py"}  # notebook tooling, not the pipeline


def norm(text: str) -> str:
    """LF line endings, exactly one trailing newline (what %%writefile reliably reproduces)."""
    return text.replace("\r\n", "\n").rstrip("\n") + "\n"


def sha(text: str) -> str:
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def group_files() -> list[tuple[str, str, list[str]]]:
    """(title, intro, files) per notebook section; each repo file appears once, in glob order."""
    seen: set[str] = set()
    out = []
    for title, intro, globs in GROUPS:
        fs = []
        for g in globs:
            for p in sorted(ROOT.glob(g)):
                rel = p.relative_to(ROOT).as_posix()
                if (p.is_file() and p.suffix in SUFFIXES and rel not in seen and rel not in EXCLUDE
                        and not set(p.relative_to(ROOT).parts) & SKIP_DIRS):
                    seen.add(rel)
                    fs.append(rel)
        out.append((title, intro, fs))
    return out


def project_files() -> list[str]:
    return [f for _, _, fs in group_files() for f in fs]

def lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text.strip("\n"))}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": lines(text.strip("\n"))}


def note_for(rel: str) -> str:
    if rel in FILE_NOTES:
        return FILE_NOTES[rel]
    if rel.startswith("configs/experiments/"):
        return "Experiment config: inherits `student_base.yaml` (the FULL model) and changes only what is listed."
    if rel.startswith("configs/features/"):
        return "Feature switch fragment (documents one ablation switch; experiment configs set it inline)."
    if rel.startswith("tests/fixtures/"):
        return "Test fixture (small CSV) used by the unit tests; no raw data."
    return "Project file."


def build() -> dict:
    files = project_files()
    texts = {f: norm((ROOT / f).read_text(encoding="utf-8")) for f in files}
    cells = [md(PREAMBLE["title"]), md(PREAMBLE["how"]), code(PREAMBLE["settings"]), code(PREAMBLE["helpers"])]

    cells.append(md("# 1. Write the project files\n"
                    "Each cell below writes one file of the repository **exactly** as it is in the repo "
                    f"({len(files)} files). Run them all; section 1.Z checks every file against its SHA-256."))
    dirs = sorted({str(Path(f).parent.as_posix()) for f in files if "/" in f})
    cells.append(code("# create the folder tree first (%%writefile does not create folders)\n"
                      f"for d in {dirs!r}:\n    (WORK / d).mkdir(parents=True, exist_ok=True)\n"
                      "print('folders ready under', WORK)"))
    for title, intro, group in group_files():
        if not group:
            continue
        cells.append(md(f"## {title}\n{intro}"))
        for f in group:
            cells.append(md(f"**`{f}`** — {note_for(f)}"))
            cells.append(code(f"%%writefile {f}\n{texts[f]}"))
    manifest = {f: sha(texts[f]) for f in files}
    cells.append(md("## 1.Z Exact-copy check\nRecomputes SHA-256 of every written file and compares it with the "
                    "manifest taken from the repository when this notebook was built. Any mismatch means a cell "
                    "was edited or skipped."))
    cells.append(code("import hashlib, json\nMANIFEST = json.loads(r'''" + json.dumps(manifest, indent=0) + "''')\n"
                      "bad = []\nfor rel, h in MANIFEST.items():\n"
                      "    p = WORK / rel\n"
                      "    if not p.exists():\n        bad.append((rel, 'missing')); continue\n"
                      "    t = p.read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip('\\n') + '\\n'\n"
                      "    p.write_text(t, encoding='utf-8')  # normalise the final newline\n"
                      "    if hashlib.sha256(t.encode('utf-8')).hexdigest() != h:\n        bad.append((rel, 'differs'))\n"
                      "print(f'{len(MANIFEST) - len(bad)}/{len(MANIFEST)} files identical to the repository')\n"
                      "assert not bad, bad"))
    for kind, text in PIPELINE:
        cells.append(md(text) if kind == "md" else code(text))
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:03d}"  # stable ids (nbformat 4.5)
    return {"cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def check(nb: dict) -> list[str]:
    """Return a list of problems: files whose %%writefile cell differs from the repo, or missing files."""
    written = {}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and src.startswith("%%writefile "):
            head, _, body = src.partition("\n")
            written[head.split(maxsplit=1)[1]] = body
    problems = [f"missing in notebook: {f}" for f in project_files() if f not in written]
    problems += [f"differs: {f}" for f, body in written.items()
                 if not (ROOT / f).exists() or sha(body) != sha((ROOT / f).read_text(encoding="utf-8"))]
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and not "".join(c["source"]).startswith("%%"):
            try:
                compile("".join(l for l in c["source"] if not l.lstrip().startswith(("!", "%"))), f"cell{i}", "exec")
            except SyntaxError as e:
                problems.append(f"syntax error in code cell {i}: {e}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        problems = check(json.loads(OUT.read_text(encoding="utf-8")))
        print("\n".join(problems) or f"OK: {OUT.name} matches the repository")
        sys.exit(1 if problems else 0)
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    problems = check(nb)
    n = sum(1 for c in nb["cells"] if "".join(c["source"]).startswith("%%writefile"))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(nb['cells'])} cells, {n} files, "
          f"{OUT.stat().st_size / 1e6:.2f} MB; check: {'OK' if not problems else problems}")


if __name__ == "__main__":
    main()
