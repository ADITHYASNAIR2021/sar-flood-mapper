"""Render the generated result tables into README.md and docs/MODEL_CARD.md (between marker comments), so the
documentation never contains hand-typed numbers.

    python scripts/20_update_docs.py
"""
from __future__ import annotations

import re

import _common  # noqa: F401
import pandas as pd

from floodkd.utils import ROOT

T = ROOT / "results" / "tables"


def md(path, cols=None) -> str:
    if not path.exists():
        return "_(table not generated yet)_"
    df = pd.read_csv(path)
    if cols:
        df = df[[c for c in cols if c in df]]
    df = df.fillna("–")
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: f"{v:.4g}")  # 0.6921, 24.44, 236.8, 9.7
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.to_numpy())


def block(name: str, body: str) -> str:
    return f"<!-- {name}:start -->\n{body}\n<!-- {name}:end -->"


def put(text: str, name: str, body: str, placeholder: str) -> str:
    new = block(name, body)
    pat = re.compile(rf"<!-- {name}:start -->.*?<!-- {name}:end -->", re.S)
    if pat.search(text):
        return pat.sub(lambda _: new, text)
    return text.replace(placeholder, new)


def main() -> None:
    parts = ["### Comparison with baselines (Sen1Floods11, SAR-only inference)", md(T / "t2_comparison.csv"), "",
             "### Ablations (3 seeds; Δ vs FULL in IoU points; Wilcoxon on per-chip IoU)", md(T / "t3_ablation.csv"), "",
             "### Calibration and uncertainty", md(T / "t4_calibration.csv"), "",
             "### Compression (shipped model, ONNX Runtime CPU)", md(T / "t5_compression.csv")]
    le = T / "t7_label_efficiency.csv"
    if le.exists():
        parts += ["", "### Label efficiency (fraction of hand-labelled train chips)", md(le)]
    sw = T / "sweep_kd.csv"
    if sw.exists():
        parts += ["", "### Validation sweep used to freeze KD hyper-parameters (seed 0)", md(sw)]
    parts += ["", "Figures: `results/figures/` (pipeline, curves, confusion, qualitative, reliability, risk–coverage, "
              "failures, ablation bars, cloud check, reliability weights)."]
    readme = ROOT / "README.md"
    readme.write_text(put(readme.read_text(encoding="utf-8"), "results", "\n".join(parts), "RESULTS_PLACEHOLDER"),
                      encoding="utf-8")
    card = ROOT / "docs" / "MODEL_CARD.md"
    body = "\n".join(["Ablation / main results:", md(T / "t3_ablation.csv"), "", "Calibration:", md(T / "t4_calibration.csv"),
                      "", "Deployed INT8 model:", md(T / "t5_compression.csv")])
    card.write_text(put(card.read_text(encoding="utf-8"), "results", body, "MODEL_RESULTS_PLACEHOLDER"), encoding="utf-8")
    print("README.md and docs/MODEL_CARD.md updated")


if __name__ == "__main__":
    main()
