"""Publish the two trained models as a Hugging Face model repository (D49).

Builds a stand-alone folder: the ONNX files and inference code of app/, the full-precision PyTorch weights as
safetensors, one example pair and the model card docs/HF_MODEL_README.md. Before any upload it checks that the
PyTorch weights give the same output as the full-precision ONNX files that the packaged INT8 / FP16 files were made from. Needs a local Hugging Face sign-in with write access.

    python scripts/37_publish_model.py --out some/empty/folder          # build and check only
    python scripts/37_publish_model.py --repo USER/sar-flood-mapper --message "What changed"
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from floodkd.train_loop import load_trained
from floodkd.utils import ROOT, load_json

MODEL_FILES = ("student_int8.onnx", "student_features_int8.onnx", "head.npz", "optical.onnx",
               "stats.json", "stats_s2.json", "fusion.json", "card.json")
CODE = ("floodmap.py", "tiling.py", "cli.py")
EXAMPLES = {"new_rufiji_2024_flood.tif": "rufiji_2024_radar.tif", "new_rufiji_2024_optical.tif": "rufiji_2024_photo.tif"}
RUNS = {"radar": "FULL_seed0", "photo": "OPTICAL_seed0"}
FP32 = {"radar": "app_radar", "photo": "app_optical"}   # models/<name>/student_fp32.onnx, source of the small files


def build(out: Path) -> None:
    """Copy and export everything the repository holds into the empty folder ``out``."""
    app = ROOT / "app"
    for sub in ("model", "examples", "pytorch"):
        (out / sub).mkdir(parents=True)
    for name in MODEL_FILES:
        shutil.copy2(app / "model" / name, out / "model" / name)
    for name in CODE:
        text = (app / name).read_text(encoding="utf-8").replace("python app/cli.py", "python cli.py")
        (out / name).write_text(text.replace("(app/tiling.py)", "(tiling.py)"), encoding="utf-8", newline="\n")
    for src, dst in EXAMPLES.items():
        shutil.copy2(app / "samples" / src, out / "examples" / dst)
    pins = [ln for ln in (app / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if ln.split("==")[0] in ("onnxruntime", "numpy", "scipy", "rasterio")]
    assert len(pins) == 4, "app/requirements.txt changed"
    (out / "requirements.txt").write_text("\n".join(pins) + "\n", encoding="utf-8", newline="\n")
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    shutil.copy2(ROOT / "docs" / "HF_MODEL_README.md", out / "README.md")
    for part, run in RUNS.items():
        model, _ = load_trained(ROOT / "runs" / run, "cpu")
        folder = out / "pytorch" / part
        model.base.save_pretrained(folder)
        (folder / "README.md").unlink(missing_ok=True)   # the library writes its own empty card


def check(out: Path) -> None:
    """The saved PyTorch weights, opened the way the card says, must equal the full-precision ONNX files.

    The agreement with the packaged small files is only printed: INT8 rounding alone moves up to 12 % of the pixels."""
    import onnxruntime as ort
    import segmentation_models_pytorch as smp

    sys.path.insert(0, str(out))
    import floodmap

    assert Path(floodmap.__file__).parent == out, "the check must use the packaged code"
    fm = floodmap.FloodMapper(out / "model")
    s1, _ = floodmap.validate_and_read(out / "examples" / "rufiji_2024_radar.tif")
    a, _ = floodmap.validate_optical(out / "examples" / "rufiji_2024_photo.tif")
    s2, clear = floodmap.split_optical(a)
    x, valid = fm.encode(s1)
    seen: list[np.ndarray] = []
    onnx_photo = fm.optical_logits
    fm.optical_logits = lambda z: (seen.append(z), onnx_photo(z))[1]  # type: ignore[method-assign]
    photo_prob = fm.optical_prob(s2, clear)
    onnx = {"radar": (x, fm.main.run(None, {"sar": x})[0][0, 0] >= 0, valid), "photo": (seen[0], photo_prob >= 0.5, clear)}
    card = (out / "README.md").read_text(encoding="utf-8")
    for part, (inp, water, where) in onnx.items():
        net = smp.from_pretrained(str(out / "pytorch" / part)).eval()
        t = float(load_json(ROOT / "runs" / RUNS[part] / "temperature.json")["temperature"])
        with torch.inference_mode():
            z = net(torch.from_numpy(inp)).numpy()[0, 0] / t
        full = ort.InferenceSession(str(ROOT / "models" / FP32[part] / "student_fp32.onnx"), providers=["CPUExecutionProvider"])
        worst = float(np.abs(z - full.run(None, {"sar": inp})[0][0, 0])[where].max())
        same = float(((z >= 0) == water)[where].mean())
        print(f"{part}: T = {t:.4f}, largest difference to full-precision ONNX {worst:.1e}, "
              f"same map as the packaged file on {same:.2%} of pixels")
        assert worst < 1e-2, f"{part}: PyTorch weights do not match the ONNX export"
        assert f"{t:.4f} ({part})" in card, f"{part}: temperature in the card is wrong"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="USER/NAME of the model repository; without it nothing is uploaded")
    ap.add_argument("--out", type=Path, help="keep the built folder here (must not exist or be empty)")
    ap.add_argument("--message", default="Update the models")
    ap.add_argument("--co-author", action="append", default=[], metavar="NAME:USER",
                    help="credit another Hugging Face account on this commit")
    args = ap.parse_args()
    if not args.repo and not args.out:
        ap.error("give --out (build only) or --repo (publish)")
    with tempfile.TemporaryDirectory() as tmp:
        out = (args.out or Path(tmp) / "model_repo").resolve()
        if out.exists() and any(out.iterdir()):
            ap.error(f"{out} is not empty")
        build(out)
        check(out)
        shutil.rmtree(out / "__pycache__", ignore_errors=True)
        files = [p for p in out.rglob("*") if p.is_file()]
        print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")
        if not args.repo:
            return
        from huggingface_hub import HfApi

        api = HfApi()
        credit = [f"Co-authored-by: {n} <{u}@users.noreply.huggingface.co>"
                  for n, u in (c.rsplit(":", 1) for c in args.co_author)]
        api.create_repo(args.repo, repo_type="model", exist_ok=True)
        print(api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=out, delete_patterns="*",
                                commit_message=args.message, commit_description="\n".join(credit)))


if __name__ == "__main__":
    main()
