"""Publish app/ as a Hugging Face Space on free ZeroGPU hardware (D48).

Builds a copy of app/ in a temporary folder with three changes for that host, then uploads it as one commit:
  model/optical_gpu.pt   the photo model as TorchScript in full precision, checked against model/optical.onnx first
  requirements.txt       + torch
  README.md              Python 3.12 (ZeroGPU has no 3.11)
Files that are on the Space but not in app/ are removed there. Needs a local Hugging Face sign-in with write access.

    python scripts/36_publish_space.py --dry-run
    python scripts/36_publish_space.py --repo USER/sar-flood-mapper --message "What changed"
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

TORCH = "torch==2.11.0"
PYTHON = "3.12.12"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".gradio", "flood_outputs")


class Calibrated(torch.nn.Module):
    """Same as in 12_export_onnx.py; TorchScript cannot store a class from a module whose name starts with a digit."""

    def __init__(self, m: torch.nn.Module, t: float) -> None:
        super().__init__()
        self.m, self.t = m, float(t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m(x) / self.t


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{path.name}: expected one {old!r}"
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def gpu_model(run: str, out: Path) -> torch.jit.ScriptModule:
    """The trained photo network with its temperature, traced and saved."""
    run_dir = ROOT / "runs" / run
    model, _ = load_trained(run_dir, "cpu")
    t = float(load_json(run_dir / "temperature.json")["temperature"])
    net = Calibrated(model, t).eval()
    with torch.inference_mode():
        traced = torch.jit.trace(net, torch.zeros(1, 6, 512, 512))
    traced.save(str(out))
    return torch.jit.load(str(out), map_location="cpu")


def check_gpu_model(net: torch.jit.ScriptModule, app: Path) -> None:
    """Same water map as the packaged ONNX file on every sample photo. That file is FP16, and its rounding alone
    changes up to 0.17 % of the pixels against the full-precision network, so the limit is 0.5 %."""
    sys.path.insert(0, str(app))
    from floodmap import FloodMapper, validate_and_read, validate_optical

    fm = FloodMapper(app / "model")
    grabbed: list[tuple[np.ndarray, np.ndarray]] = []
    on_cpu = fm.optical_logits

    def both(x: np.ndarray) -> np.ndarray:
        z = on_cpu(x)
        with torch.inference_mode():
            grabbed.append((z, net(torch.from_numpy(x)).numpy()))
        return z

    fm.optical_logits = both  # type: ignore[method-assign]
    for photo in sorted((app / "samples").glob("*_optical.tif")):
        radar = photo.with_name(photo.name.replace("_optical", "_flood"))
        s1, profile = validate_and_read(radar)
        fm.predict(s1, profile, mc_samples=0, optical=validate_optical(photo)[0])
        a, b = grabbed[-1]
        p, q = 1 / (1 + np.exp(-a)), 1 / (1 + np.exp(-b))
        same = float(((p >= 0.5) == (q >= 0.5)).mean())
        print(f"{photo.name}: max difference in water chance {np.abs(p - q).max():.4f}, same map on {same:.4%} of pixels")
        assert same > 0.995, "the GPU model does not match optical.onnx"
    assert grabbed, "no sample photo found"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="USER/NAME of the Space")
    ap.add_argument("--optical-run", default="OPTICAL_seed0")
    ap.add_argument("--message", default="Update the app")
    ap.add_argument("--co-author", action="append", default=[], metavar="NAME:USER",
                    help="credit another Hugging Face account on this commit")
    ap.add_argument("--dry-run", action="store_true", help="build and check only")
    args = ap.parse_args()
    if not args.dry_run and not args.repo:
        ap.error("--repo is needed (or --dry-run)")
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "space"
        shutil.copytree(ROOT / "app", app, ignore=SKIP)
        check_gpu_model(gpu_model(args.optical_run, app / "model" / "optical_gpu.pt"), app)
        with (app / "requirements.txt").open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"{TORCH}\n")
        replace_once(app / "README.md", 'python_version: "3.11"', f'python_version: "{PYTHON}"')
        shutil.rmtree(app / "__pycache__", ignore_errors=True)
        files = [p for p in app.rglob("*") if p.is_file()]
        print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")
        if args.dry_run:
            return
        from huggingface_hub import HfApi

        api = HfApi()
        credit = [f"Co-authored-by: {n} <{u}@users.noreply.huggingface.co>"
                  for n, u in (c.rsplit(":", 1) for c in args.co_author)]
        api.create_repo(args.repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
        print(api.upload_folder(repo_id=args.repo, repo_type="space", folder_path=app, delete_patterns="*",
                                commit_message=args.message, commit_description="\n".join(credit)))


if __name__ == "__main__":
    main()
