"""Text of the Colab / Kaggle notebook built by scripts/21_build_notebook.py: section notes, per-file notes and the
pipeline cells. Kept apart from the builder so the builder stays short. Not used by the pipeline itself."""
from __future__ import annotations

# (section title, intro, file globs in the order they are written)
GROUPS = [
    ("1.1 Environment pins",
     "Exact package versions frozen from the development machine. Two environments because TerraTorch 1.1.1 needs "
     "numpy 1.26 + segmentation-models-pytorch 0.5, while the student stack uses numpy 2.4 + smp 0.6.",
     ["requirements-main.txt", "requirements-teacher.txt", "pyproject.toml"]),
    ("1.2 Configs",
     "All hyper-parameters live in YAML. `inherit:` chains configs (experiment -> `student_base.yaml` -> `data.yaml`); "
     "any key can be overridden from the command line with `--set dotted.key=value`. `student_base.yaml` **is** the "
     "FULL model; each experiment file changes only the switch it ablates.",
     ["configs/*.yaml", "configs/experiments/*.yaml", "configs/features/*.yaml"]),
    ("1.3 Library `src/floodkd`",
     "The reusable code: data loading, SAR encoding, datasets, models, the distillation loss, metrics, calibration, "
     "uncertainty and the training loop. Scripts in `scripts/` only wire these together.",
     [f"src/floodkd/{m}.py" for m in ("__init__", "utils", "io", "transforms", "speckle", "cloud", "dataset", "models",
                                      "losses", "metrics", "uncertainty", "evaluation", "train_loop", "viz")]),
    ("1.4 Pipeline scripts `scripts/`",
     "Numbered in execution order. `_common.py` puts `src/` on the path; `_teacher.py` is the TerraTorch-only teacher "
     "wrapper (Env B). `run_matrix.py` queues training + evaluation; `sweep_kd.py` is the validation-only KD sweep.",
     ["scripts/_common.py", "scripts/_teacher.py", "scripts/[0-9]*.py", "scripts/run_matrix.py",
      "scripts/sweep_kd.py", "scripts/score_external.py"]),
    ("1.5 Deployable app `app/` (CPU, no PyTorch)",
     "ONNX Runtime + numpy + rasterio only, so it runs on a free CPU host. Input validation, upload deletion and a "
     "request queue follow the security section of the spec.",
     ["app/*.py", "app/requirements.txt", "app/README.md", "Dockerfile", ".dockerignore"]),
    ("1.6 Unit tests `tests/`",
     "pytest suite: I/O parsing, transforms, losses, metrics, model shapes, the exact MC-dropout identity, "
     "temperature scaling, leakage rules and ONNX parity. Fixtures are tiny CSVs (no satellite data).",
     ["tests/*.py", "tests/fixtures/*.csv", "tests/fixtures/*/*.csv"]),
    ("1.7 Documentation and paper",
     "README, plan, deviation log, data / model / security cards, and the IEEE paper source. "
     "`scripts/20_update_docs.py` writes the generated result tables into README and MODEL_CARD.",
     ["README.md", "docs/*.md", "paper/main.tex", "paper/refs.bib", "LICENSE", ".gitignore"]),
    ("1.8 Demo / showcase `demo/`",
     "Presentation guide and app launchers. `scripts/31_build_demo.py` (section 14) fills `demo/` with example maps, "
     "key figures and an offline `index.html`.",
     ["demo/README.md", "demo/run_demo.ps1", "demo/run_demo.sh"]),
]

FILE_NOTES = {
    "requirements-main.txt": "Env A (`.venv`): student training, evaluation, ONNX export / INT8, figures, app.",
    "requirements-teacher.txt": "Env B (`.venv-teacher`): TerraTorch 1.1.1 for the Prithvi teacher and TerraMind.",
    "pyproject.toml": "Package metadata (`floodkd` from `src/`) and pytest settings.",
    "configs/data.yaml": "Paths, chip size, the verified S1 band order, the 6 S2 bands the teacher needs "
                         "(B02,B03,B04,B8A,B11,B12), weak-subset size (1,000, Bolivia excluded) and the pinned teacher "
                         "repo + revision.",
    "configs/student_base.yaml": "The FULL model: MobileNetV3-Large U-Net, dropout 0.1, features F1-F5 on, KD "
                                 "λ=2 (picked on validation), τ=2, γ=1; 80 epochs, batch 16 (8 hand + 8 weak), "
                                 "256 px crops, AdamW with warm-up + cosine, AMP, early stopping (patience 15). "
                                 "`train.steps_mult` (default 1) multiplies optimiser steps per epoch (D36 budget study).",
    "configs/export.yaml": "ONNX opset, input size, INT8 calibration settings and benchmark repetitions.",
    "src/floodkd/__init__.py": "Package marker.",
    "src/floodkd/utils.py": "Seeding (python / numpy / torch / cuDNN determinism), YAML loading with `inherit:` and "
                            "`--set` overrides, JSON/YAML I/O, environment capture, checkpoints loaded with "
                            "`weights_only=True` (no pickle execution).",
    "src/floodkd/io.py": "Chip-id parsing, the official split CSVs, file paths and safe raster reading "
                         "(S1 dB with NaN no-data, labels in {-1, 0, 1}).",
    "src/floodkd/transforms.py": "**F1 SAR encoding**: VV, VH and VV−VH (dB) clipped to train-set 1-99 % "
                                 "percentiles, standardised, with ±1 dB calibration jitter during training. "
                                 "Augmentation (crop, flips, 90° rotations) is applied identically to input, label, "
                                 "teacher map and weight map.",
    "src/floodkd/speckle.py": "Optional Lee speckle filter (7×7, ENL 4.4) on linear intensity.",
    "src/floodkd/cloud.py": "Cloud probability for the teacher's S2 image: s2cloudless (LightGBM, run at ¼ "
                            "resolution and upsampled) with a simple heuristic fallback; S2 validity mask.",
    "src/floodkd/dataset.py": "Hand and weak datasets kept in RAM in compact form (float16 / uint8). Computes the "
                              "**reliability weight** `w = c_t^γ · (1 − cloud) · valid_S2` (F3) per pixel, and the "
                              "mixed sampler that puts 50 % hand + 50 % weak chips in every batch.",
    "src/floodkd/models.py": "U-Net students from segmentation-models-pytorch (MobileNetV3 / ResNet-34, ImageNet "
                             "init = F2) with `Dropout2d` right before a 1×1 linear head (F5), and a SegFormer-B0 "
                             "baseline. Also parameter counting and per-group learning rates.",
    "src/floodkd/losses.py": "Masked BCE, soft Dice and focal loss (F4 = Dice + focal), and the **distillation "
                             "loss**: temperature-τ binary KL to the teacher's soft probability, weighted per pixel "
                             "by `w` and scaled by τ².",
    "src/floodkd/metrics.py": "Confusion-matrix IoU / F1 / precision / recall, per-chip IoU, bootstrap confidence "
                              "intervals, ECE + reliability diagram, Brier, NLL, risk-coverage and AUROC.",
    "src/floodkd/uncertainty.py": "Temperature scaling (LBFGS on log T) and **exact single-pass MC dropout**: since "
                                  "dropout sits right before a linear head, each MC sample is a weighted sum of "
                                  "per-channel head contributions, so 20 samples cost one forward pass.",
    "src/floodkd/evaluation.py": "The single shared evaluator every method (student, Otsu, TerraMind, teacher) is "
                                 "scored with: same masks, thresholds and bootstrap.",
    "src/floodkd/train_loop.py": "Builds datasets, trains with AMP + gradient clipping + warm-up/cosine LR, "
                                 "validates each epoch, keeps `best.pt` by validation water IoU, early-stops, and can "
                                 "resume from `last_state.pt`. Loss = supervised (hand) + λ · KD (weak + hand).",
    "src/floodkd/viz.py": "Colour-blind-safe (Okabe-Ito) palette and figure helpers (PNG + PDF).",
    "scripts/_common.py": "Puts `src/` on `sys.path`; standard `--config` / `--set` argument parser.",
    "scripts/_teacher.py": "Loads Prithvi-EO-2.0-300M-TL-Sen1Floods11 from the official HF repo at a pinned "
                           "revision; band selection, scaling and normalisation exactly as the model card; "
                           "returns the softmax water probability.",
    "scripts/00_download.py": "HTTPS download of Sen1Floods11 v1.1 from the public GCS bucket: paginated listing, "
                              "retries, atomic `.part` files, size skip (so re-running resumes) and MD5 checks.",
    "scripts/01_verify_data.py": "Checks counts (252/89/90/15 chips), band order, dtypes, CRS and label values; "
                                 "must print **ALL CHECKS PASSED**.",
    "scripts/02_eda.py": "Water fraction, no-data and backscatter histograms per split / event.",
    "scripts/03_compute_stats.py": "Normalisation statistics from the **train split only**.",
    "scripts/04_select_weak_subset.py": "Leakage-safe weak subset: drops Bolivia and every weak chip whose footprint "
                                        "overlaps a valid / test / Bolivia chip, then stratifies 1,000 chips.",
    "scripts/05_preprocess_cache.py": "Reads every chip once into compact `.npz` caches (+ Lee-filtered SAR).",
    "scripts/06_teacher_sanity.py": "**Env B.** Teacher on the 90 test chips (must reach ≥ 0.70 water IoU; expected "
                                    "≈ 0.80-0.83) and Bolivia; saves its maps for the comparison table.",
    "scripts/07_teacher_infer.py": "**Env B.** Teacher soft labels + confidence + cloud probability for train and "
                                   "weak chips (never valid / test / Bolivia); `--index` also writes the MNDWI / "
                                   "index-label targets for the WEAK_INDEX ablation.",
    "scripts/08_cloud_mask.py": "Cloud-mask visual check, reliability-weight examples and the label-calibrated "
                                "cloud map (isotonic fit on train labels).",
    "scripts/09_train.py": "Trains one run: `runs/<RUN>_seed<n>/` with config, metrics.csv, best/last checkpoints, "
                           "environment and summary. Finished runs are skipped.",
    "scripts/10_evaluate.py": "Fits T on validation, then scores valid / test / Bolivia (raw and calibrated), MC "
                              "uncertainty quality, bootstrap CIs and per-chip IoU.",
    "scripts/11_calibrate.py": "Stand-alone temperature fit on validation (also done inside 10_evaluate).",
    "scripts/12_export_onnx.py": "Exports the chosen run to ONNX FP32 / FP16 with T folded in, plus the "
                                 "feature-map model + head weights used for single-pass MC dropout in the app.",
    "scripts/13_quantize_int8.py": "Static INT8 (QDQ, per-channel) with ONNX Runtime, calibrated on 64 train chips; "
                                   "tries MinMax / Percentile / Entropy and keeps the best on **validation**.",
    "scripts/14_benchmark_cpu.py": "CPU latency (1 thread and all threads) and accuracy of FP32 / FP16 / INT8.",
    "scripts/14b_arch_latency.py": "CPU latency of each student architecture (random weights, same input).",
    "scripts/15_baseline_otsu.py": "Otsu thresholding baselines (per chip, global, and Sen1Floods11's own Otsu labels).",
    "scripts/16_baseline_terramind.py": "**Env B.** Fine-tunes TerraMind-1.0-tiny on S1 only (a SAR foundation-"
                                        "model baseline) and writes its probability maps.",
    "scripts/17_make_tables.py": "Aggregates every run into the paper tables (CSV + LaTeX), with mean ± std over "
                                 "seeds and Wilcoxon tests.",
    "scripts/18_make_figures.py": "All paper figures from logged outputs (pipeline, curves, confusion, qualitative, "
                                  "failures, reliability, risk-coverage, ablation, sweep).",
    "scripts/19_package_app.py": "Copies the radar model, the photo model (if trained) and sample chips into `app/`; measures the app's own "
                                 "accuracy for its info card.",
    "scripts/20_update_docs.py": "Writes the generated tables into README / MODEL_CARD between marker comments.",
    "scripts/run_matrix.py": "Training queue: runs each (experiment, seed), retries with `--resume` after a crash, "
                             "evaluates, and skips anything already finished; `--resume` continues interrupted runs.",
    "scripts/sweep_kd.py": "One-factor-at-a-time sweep of λ, γ, τ and the cloud calibration on **validation**, "
                           "seed 0, around the pre-sweep defaults.",
    "scripts/score_external.py": "Scores TerraMind / teacher maps with the shared evaluator (Env A).",
    "app/floodmap.py": "Inference core (radar model, plus the photo model where a Sentinel-2 image is clear): validates the GeoTIFF (.tif, ≤ 20 MB, 2 float32 bands, 512×512), encodes it "
                       "like training, runs INT8 ONNX, computes exact MC-dropout uncertainty, flooded area in km², "
                       "and writes a 3-band GeoTIFF (water, probability, uncertainty).",
    "app/demo.py": "Gradio UI: a clickable gallery of 15 cases (3 floods with a satellite photo, 5 radar-only with normal-day images, 5 Sen1Floods11 "
                   "chips with the expert map and agreement score, 2 known look-alike failures), before/after "
                   "slider, plain result cards, live threshold and confidence sliders; own-image upload, batch "
                   "(≤ 20 chips), large scene (local only); accuracy and about tabs. Queue of 16, 2 concurrent jobs, "
                   "uploads deleted after use. `launch()` honours HOST/PORT, GRADIO_SERVER_* and Hugging Face Spaces.",
    "app/app.py": "Hugging Face Spaces entry point (the app/ folder is the Space; see app/README.md front matter).",
    "app/cases.py": "Catalogue of the gallery cases: file, caption, title, story, what to look for, and the paired "
                    "satellite photo, normal-day image or expert label.",
    "app/ui_core.py": "Processing behind the UI in two steps: infer_chip (runs the network) and render (water, change "
                      "map, expert-label overlap, sure vs unsure area, result cards, warnings, PNG / JSON / GeoTIFF), so "
                      "the sliders redraw without new inference; batch zip; previews of large scenes.",
    "app/pages.py": "Fixed page content: styles, the Accuracy tab (every score read from card.json and "
                    "case_studies.json) and the About tab.",
    "app/cli.py": "Batch mode: a folder of chips → GeoTIFF per chip + summary.csv; larger rasters go to tiling.py.",
    "app/zerogpu.py": "Used only on the free Hugging Face host: runs the photo model on its shared GPU, with the processor as fallback.",
    "app/tiling.py": "Large scenes: overlapping 512×512 tiles (64 px), linear-ramp blending, streamed strip by strip so a full Sentinel-1 scene fits in RAM; writes the same 3-band GeoTIFF.",
    "app/requirements.txt": "The app's own small CPU-only dependency list.",
    "app/README.md": "Hugging Face Space card (Gradio SDK, app.py) and how to run the app anywhere.",
    "Dockerfile": "python:3.11-slim, non-root user, port 7860 — for Hugging Face Spaces or any container host.",
    ".dockerignore": "Keeps data, runs and environments out of the image.",
    "docs/DEVIATIONS.md": "Every change of plan, with reason and evidence.",
    "docs/PLAN.md": "Phase plan and status.",
    "docs/ISSUES.md": "Every problem met (data, environment, method, notebook, app), its effect and its fix.",
    "scripts/22_inference_boost.py": "Follow-up without retraining: 8-view flip/rotate averaging, 3-seed ensembles, "
                                     "threshold tuned on validation, paired Wilcoxon tests.",
    "scripts/23_sar_teacher.py": "Two-step distillation: a ResNet-34 SAR student ensemble labels the weak chips "
                                 "(`data/teacher_sar`) for a second student.",
    "scripts/24_external_case_study.py": "The new floods (17 of 2021-2026, 20 for the final test) from Planetary Computer: download, tiled "
                                         "mapping, teacher run, scores vs Sentinel-2, app sample pairs.",
    "scripts/25_precision_study.py": "FP32 / FP16 / INT16 / INT8 on CPU and simulated FP8 (E4M3, E5M2) for the same "
                                     "student: accuracy, calibration, size and latency.",
    "scripts/26_fetch_aux.py": "Static extra inputs per chip from Planetary Computer: Copernicus DEM (→ height above "
                               "local low, slope) and JRC water occurrence, on each chip's own grid.",
    "scripts/27_stress_test.py": "No-flood stress tests on landscapes the dataset lacks (dunes, glaciers, wet snow, "
                                 "city): false-alarm rate against JRC permanent water, vs a VV threshold; `samples` cuts the "
                                 "two look-alike chips shown in the app gallery.",
    "scripts/28_fetch_negatives.py": "Hard negatives: Sentinel-1 chips over other sand deserts and melting-snow ranges "
                                     "(label 0, JRC water ignored) for FULL_NEG; stress-test sites are held out.",
    "scripts/29_runs_external.py": "Scores any trained run on the stress boxes (false alarms) and the unseen-flood "
                                   "boxes (IoU vs Sentinel-2), to check a fix both ways.",
    "scripts/30_final_report.py": "Final roll-up of every logged run: IoU, F1, precision, recall, accuracy, mIoU, "
                                  "Cohen's kappa, ECE per family and split (t13), plus the metric maths worked on a "
                                  "real confusion matrix; paired Wilcoxon tests of the D36 training-budget study "
                                  "(t14_budget); refreshes the appendix of docs/RESULTS.md.",
    "scripts/31_build_demo.py": "Builds the showcase folder demo/: maps of every app sample by the app models, "
                                "key figures and an offline index.html with the headline numbers.",
    "scripts/33_teacher_vs_student.py": "One table for the project: teacher vs student vs the student without a teacher on "
                                        "test, Bolivia and every new flood, with paired tests.",
    "scripts/34_flood_chips.py": "Cuts training chips (radar and Sentinel-2) from the 16 known floods, with a cross-validation "
                                 "fold per flood (D43).",
    "scripts/35_fusion.py": "Radar + satellite photo: cross-validation of the rule, expert-label scores, the one-time final "
                            "test on 18 other floods, and the no-flood sites (D43-D47).",
    "scripts/36_publish_space.py": "Publishes `app/` as a Hugging Face Space (D48). Needs your own account; the notebook does not run it.",
    "scripts/37_publish_model.py": "Publishes both models as a Hugging Face model page (D49). Needs your own account; the notebook does not run it.",
    "scripts/32_doc_figures.py": "Figures of docs/PROJECT_DOCUMENTATION.md: block diagrams (system, network, training "
                                 "step, inference, code layout) and charts read from results/tables and runs/ "
                                 "-> docs/figures/*.png.",
    "docs/PROJECT_DOCUMENTATION.md": "Complete illustrated documentation: idea, data, input encoding, teacher, network "
                                     "shapes and parameters, losses with maths, calibration and MC-dropout, model "
                                     "choice (D37), compression, results, external tests, app, code map, reproduce.",
    "docs/PAPER_SCOPE.md": "Blunt review of the paper's scope: closest prior work, weaknesses, what is new, the "
                           "experiments that would make it publishable, suggested framing.",
    "docs/RESULTS.md": "Final results report: teacher and student accuracy, 256 vs 512 training, baselines, "
                       "ablations, follow-ups, precision, external tests and their data, metric formulas.",
    "demo/README.md": "What is in demo/ and a 5-minute presentation script.",
    "demo/run_demo.ps1": "Starts the web app on Windows.",
    "demo/run_demo.sh": "Starts the web app on macOS / Linux.",
}

PREAMBLE = {
"title": r"""
# Cloud-proof flood mapping — complete pipeline (Colab / Kaggle)
**Reliability-weighted knowledge distillation from a 300 M optical foundation model (Prithvi-EO-2.0) into a
6.7 M-parameter SAR-only MobileNetV3 U-Net**, with calibration, MC-dropout uncertainty, INT8 ONNX for CPU and a
Gradio app. Dataset: Sen1Floods11 (Sentinel-1 SAR + Sentinel-2 optical, 11 flood events).

> Research prototype. Not for operational flood decisions.

This notebook is **generated from the project repository** (`scripts/21_build_notebook.py`). Section 1 writes every
source file verbatim and verifies each against a SHA-256 manifest, so the code that runs here is identical to the
repo. Sections 2-14 run the same scripts, in the same order, as the repo's README.

```
 Sentinel-2 (optical) ──► Prithvi-EO-2.0-300M teacher ──► soft water prob p_t, confidence c_t
        │                                                         │
        └─► s2cloudless cloud prob ─────────────► reliability  w = c_t^γ · (1 − cloud) · valid_S2
                                                                  │
 Sentinel-1 (VV, VH) ─► F1 encoding ─► MobileNetV3 U-Net student ─┤ loss = Dice+Focal(hand labels)
                                          (dropout → linear head) │      + λ · w-weighted KD(p_t, τ)
                                                                  ▼
                 temperature scaling ─► exact 1-pass MC dropout ─► INT8 ONNX ─► Gradio / CLI on CPU
```
**What is new here:** (1) per-pixel *reliability-weighted* cross-modal distillation from a foundation model into a
tiny SAR CNN; (2) a label-calibrated cloud term (s2cloudless proved over-confident on hazy scenes); (3) exact
single-pass MC dropout (20 samples for the cost of one); (4) outlier-robust INT8 (percentile calibration recovers
the 6-11 points MinMax loses); (5) strict leakage control (footprint filter, Bolivia never seen, test-blind tuning).
""",
"how": r"""
## How to run
* **Colab:** Runtime → Change runtime type → **T4 GPU** (or better) → Runtime → Run all.
* **Kaggle:** Settings → Accelerator **GPU T4** (not P100: PyTorch 2.11 + CUDA 12.8 needs compute capability ≥ 7.5)
  and **Internet on** → Run all. Kaggle works in `/tmp/floodkd` and copies the outputs to `/kaggle/working`.
* **Own laptop / PC (Windows or Linux):** an NVIDIA GPU of the RTX 20xx generation or newer (compute capability
  ≥ 7.5, ideally ≥ 8 GB) with a driver for CUDA 12.8 (R570 or newer); Python ≥ 3.10 with Jupyter
  (`pip install notebook`, then `jupyter notebook`); open this file and *Run all*. It works in `./floodkd_nb` next
  to the notebook; uv downloads its own Python 3.11, so nothing else needs installing. Without a GPU the teacher and
  training steps would take days.
* Nothing needs an account or key: the data comes from Sen1Floods11's public bucket and the models from public
  Hugging Face repos.
* Needs about **35 GB free disk** (14 GB raw data; ~55 GB at `paper` level) and ~12 GB RAM (16 GB+ for `paper`).

| `RUN_LEVEL` | What runs | Time on a T4 (rough estimate) |
|---|---|---|
| `smoke` | everything end-to-end with 2-epoch FULL and NO_F3 runs — checks the pipeline, numbers meaningless | ~1.5-2 h |
| `quick` | FULL (with KD), NO_F3 (no KD) and the U-Net ResNet-34 baseline, seed 0, full training; Otsu; teacher; INT8; app | ~3-5 h |
| `paper` | KD sweep, full ablation matrix + baselines × 3 seeds, label-efficiency study, TerraMind × 3 | ~30-40 h, over several sessions |

Data download (~14 GB) and teacher inference are the same at every level. **Resuming:** with Google Drive on
(Colab), `runs/`, `results/` and `models/` live on Drive; after a disconnect, simply *Run all* again — finished
downloads, teacher maps, training runs and evaluations are skipped and interrupted runs resume from their last epoch.
""",
"settings": r"""
# ============================ SETTINGS (edit, then Run all) ============================
RUN_LEVEL = "quick"     # "smoke" | "quick" | "paper"  (see the table above)
USE_DRIVE = True        # Colab: keep runs/ results/ models/ on Google Drive (survives disconnects)
PERSIST_DATA = False    # Colab: also keep data/ (~17 GB) on Drive, so a new session does not re-download
RUN_TERRAMIND = False   # quick level: also fine-tune the TerraMind-tiny SAR baseline (seed 0, roughly +1 h)
JOBS = 1                # training runs in parallel (2 only with a >= 16 GB GPU and >= 25 GB RAM)
RUN_FOLLOWUP = False    # section 13: follow-up studies (needs the paper-level runs; ~12-15 h on a T4, ~25 GB more data)
# ======================================================================================
import os, sys, shutil, subprocess, time
from pathlib import Path

assert RUN_LEVEL in ("smoke", "quick", "paper"), RUN_LEVEL
try:
    import google.colab  # noqa: F401
    ON_COLAB = True
except ImportError:
    ON_COLAB = False
ON_KAGGLE = Path("/kaggle").exists()
WORK = Path("/content/floodkd") if ON_COLAB else Path("/tmp/floodkd") if ON_KAGGLE else Path.cwd() / "floodkd_nb"
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
BIN, EXE = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
PY_EXE = WORK / ".venv" / BIN / EXE                  # Env A: students, evaluation, export, app
TPY_EXE = WORK / ".venv-teacher" / BIN / EXE         # Env B: TerraTorch (Prithvi teacher, TerraMind)
PY, TPY = f'"{PY_EXE}"', f'"{TPY_EXE}"'               # quoted for shell commands (paths may contain spaces)
SEEDS = "0 1 2" if RUN_LEVEL == "paper" else "0"
TAG = "_smoke" if RUN_LEVEL == "smoke" else ""       # smoke runs get their own names, never mixed with real ones
SMOKE_SET = "--set train.epochs=2 eval.bootstrap=100" if RUN_LEVEL == "smoke" else ""
# the run that becomes the app's model: at paper level the D37 pick (best INT8 validation IoU of the top-5 runs)
EXPORT_RUN = "FULL_WEAK4K_S8_seed0" if RUN_LEVEL == "paper" else f"FULL{TAG}_seed0"

if ON_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    KEEP = Path("/content/drive/MyDrive/floodkd_outputs")
    for d in ["runs", "results", "models"] + (["data"] if PERSIST_DATA else []):
        (KEEP / d).mkdir(parents=True, exist_ok=True)
        p = WORK / d
        if not p.is_symlink():
            if p.exists():
                shutil.copytree(p, KEEP / d, dirs_exist_ok=True)
                shutil.rmtree(p)
            p.symlink_to(KEEP / d, target_is_directory=True)
print(f"platform: {'Colab' if ON_COLAB else 'Kaggle' if ON_KAGGLE else 'local'} | work dir: {WORK} | level: {RUN_LEVEL}")
""",
"helpers": r"""
# Helpers: run a command with live output (and stop on failure), show figures / tables, read training logs.
from IPython.display import Image, Markdown, display

os.environ.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "TQDM_MININTERVAL": "20",
                   "MPLBACKEND": "Agg", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                   "UV_CACHE_DIR": str(WORK / ".uv-cache"), "UV_LINK_MODE": "hardlink"})


def run(cmd: str, check: bool = True) -> int:
    print(f"$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"[exit {rc}, {(time.time() - t0) / 60:.1f} min]")
    if check and rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {cmd}")
    return rc


def show(*patterns: str, width: int = 900) -> None:
    for pat in patterns:
        files = sorted((WORK / "results" / "figures").glob(f"{pat}.png"))
        if not files:
            print("not produced yet:", pat)
        for f in files:
            display(Markdown(f"**{f.stem}**"))
            display(Image(filename=str(f), width=width))


def table(name: str):
    import pandas as pd
    f = WORK / "results" / "tables" / f"{name}.csv"
    return pd.read_csv(f) if f.exists() else print("not produced yet:", f.name)


def tail(run_name: str, n: int = 20) -> None:
    f = WORK / "runs" / "_queue_logs" / f"{run_name}.log"
    print("".join(f.read_text(errors="replace").splitlines(True)[-n:]) if f.exists() else f"no log {f.name}")


def summary():
    import json
    import pandas as pd
    rows = []
    for f in sorted((WORK / "runs").glob("*/final_metrics.json")):
        m = json.loads(f.read_text())
        row = {"run": f.parent.name}
        for s in ("valid", "test", "bolivia"):
            if s in m:
                row[f"{s}_IoU"] = round(m[s]["water_iou"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


free = shutil.disk_usage(WORK).free / 2**30
print(f"free disk: {free:.0f} GB" + ("  <-- WARNING: about 35 GB are needed" if free < 35 else ""))
""",
}

PIPELINE = [
    ("md", """# 2. Python environments
Two isolated environments are built with **uv** from the pinned freezes written above, on a uv-managed Python 3.11
(the development version). PyTorch 2.11.0 + CUDA 12.8 is installed first (PyTorch index), then everything else from PyPI.
Both share one uv cache, so PyTorch is stored on disk once. Takes ~5-10 min; skipped if already built."""),
    ("code", """print(subprocess.run("nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout or "No GPU visible: training would be very slow.")"""),
    ("code", """run(f'"{sys.executable}" -m pip install -q uv')
UV = f'"{sys.executable}" -m uv'
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
for venv, req, exe in [(".venv", "requirements-main.txt", PY_EXE), (".venv-teacher", "requirements-teacher.txt", TPY_EXE)]:
    py = f'"{exe}"'
    if not exe.exists():
        run(f"{UV} venv {venv} --python 3.11")
    pins = [l.strip() for l in Path(req).read_text().splitlines() if l.strip() and not l.startswith("#")]
    torch_pins = [l for l in pins if l.split("==")[0] in ("torch", "torchvision")]
    Path(f"{venv}.rest.txt").write_text("\\n".join(l for l in pins if l not in torch_pins) + "\\n")
    run(f"{UV} pip install --python {py} {' '.join(torch_pins)} --extra-index-url {TORCH_INDEX}")
    run(f"{UV} pip install --python {py} -r {venv}.rest.txt")
run(f'{PY} -c "import torch, segmentation_models_pytorch as smp; print(torch.__version__, smp.__version__, torch.cuda.is_available())"')
run(f'{TPY} -c "import torch; from importlib.metadata import version; print(torch.__version__, version(\\'terratorch\\'), torch.cuda.is_available())"')"""),
    ("md", """# 3. Unit tests
Runs the pytest suite (no satellite data needed). The ONNX tests are skipped until a model is exported (section 11)."""),
    ("code", """run(f'{PY} -m pytest -q -k "not onnx"')"""),
    ("md", """# 4. Data: download, verify, explore, select, cache
* **Hand-labelled** split: 446 chips × (S1, S2, labels) — train 252 / valid 89 / test 90 / Bolivia 15.
  Bolivia is a whole flood event held out to test generalisation; it is never used for training or tuning.
* **Weak** chips: 4,384 unlabelled-by-hand chips. We keep 1,000 after removing Bolivia and every chip whose footprint
  overlaps a valid / test / Bolivia chip (leakage control), stratified by event.
* Normalisation statistics come from the train split only. Files already on disk with the right size are skipped."""),
    ("code", """run(f"{PY} scripts/00_download.py --what hand")
run(f"{PY} scripts/00_download.py --what weak --folders S1Weak S2IndexLabelWeak S1OtsuLabelWeak")
run(f"{PY} scripts/01_verify_data.py")"""),
    ("code", """run(f"{PY} scripts/02_eda.py")
run(f"{PY} scripts/03_compute_stats.py")
run(f"{PY} scripts/00_download.py --what weak --list-only")  # bucket listing -> data/splits/weak_manifest.csv
run(f"{PY} scripts/04_select_weak_subset.py")
show("eda_*")"""),
    ("code", """run(f"{PY} scripts/00_download.py --what weak --folders S2Weak --ids data/splits/weak_selected.csv")
run(f"{PY} scripts/05_preprocess_cache.py --weak --lee")"""),
    ("md", """# 5. Teacher: Prithvi-EO-2.0-300M (optical)
IBM/NASA's foundation model fine-tuned on Sen1Floods11, loaded from the official Hugging Face repo at a pinned
revision with `weights_only=True`. The sanity check must reach ≥ 0.70 water IoU on test (expected ≈ 0.80-0.83).
Then it labels the 252 train + 1,000 weak chips with a soft water probability `p_t` and confidence
`c_t = |2p_t − 1|`, and s2cloudless adds a cloud probability. It never sees valid / test / Bolivia for training."""),
    ("code", """run(f"{TPY} scripts/06_teacher_sanity.py")
run(f"{TPY} scripts/07_teacher_infer.py --index")"""),
    ("md", """# 6. Clouds and reliability weights
Visual check of the cloud mask on the cloudiest train chips, examples of the per-pixel reliability weight
`w = c_t^γ (1 − cloud) valid_S2`, and the label-calibrated cloud map (an isotonic fit of s2cloudless probability to
the hand labels' cloud mask, on train only)."""),
    ("code", """run(f"{PY} scripts/08_cloud_mask.py")
show("cloud*", "reliab*")"""),
    ("md", """# 7. Training-free baseline: Otsu thresholding
Classic SAR water mapping: threshold VH backscatter with Otsu's method — per chip (as the spec states), one global
threshold, and the dataset's own Otsu labels. Scored with the same evaluator as everything else."""),
    ("code", """run(f"{PY} scripts/15_baseline_otsu.py")
summary()"""),
    ("md", """# 8. KD hyper-parameter sweep (validation only, `paper` level)
One factor at a time around λ=1, γ=1, τ=2 on the **validation** split, seed 0. It picked λ = 2, which is already
frozen in `configs/student_base.yaml`, so the other levels skip this step. Test and Bolivia are never looked at."""),
    ("code", """if RUN_LEVEL == "paper":
    run(f"{PY} scripts/sweep_kd.py --jobs {JOBS}")
    display(table("sweep_kd"))
else:
    print("skipped at this level: kd.lambda=2.0, kd.gamma=1.0, kd.tau=2.0 are already frozen from the sweep")"""),
    ("md", """# 9. Train the SAR students
Every batch mixes 8 hand-labelled and 8 weak chips. Loss = Dice + focal on hand labels + λ · reliability-weighted KD
to the teacher. AMP, gradient clipping, warm-up + cosine LR, best checkpoint by validation IoU, early stopping;
each run is then evaluated (temperature fitted on validation; test + Bolivia scored once, with bootstrap CIs and
MC-dropout uncertainty). Runs and features:

| Run | Change vs FULL | | Run | Change vs FULL |
|---|---|---|---|---|
| FULL | F1-F5 on, KD from the teacher | | NO_F4 | plain BCE instead of Dice + focal |
| NO_F1 | raw VV/VH, no ratio / jitter | | NO_F5 | no dropout / temperature / MC |
| NO_F2 | encoder from scratch | | FULL_R34 | ResNet-34 encoder |
| F3_UNIFORM | KD with uniform weights | | WEAK_INDEX | KD targets from S2 water index instead of the teacher |
| NO_F3 | no KD at all (hand labels only) | | FULL_CLOUDCAL | label-calibrated cloud term |
| FULL_WEAK4K (`paper`) | KD on all 3,993 leakage-safe weak chips | | *_S4 / *_S8 (`paper`) | 4x / 8x optimiser steps per epoch (D36) |
| UNET_R34_SUP / SEGFORMER_B0 | supervised baselines | | | |

Progress goes to `runs/_queue_logs/<run>.log` — use `tail("FULL_seed0")` in a new cell to watch it."""),
    ("code", """queue = {"smoke": "FULL NO_F3", "quick": "FULL NO_F3 UNET_R34_SUP",
         "paper": "MATRIX BASELINES WEAK_INDEX FULL_CLOUDCAL"}[RUN_LEVEL]
tag = f"--tag {TAG}" if TAG else ""
run(f"{PY} scripts/run_matrix.py --runs {queue} --seeds {SEEDS} --jobs {JOBS} --eval --resume {tag} {SMOKE_SET}")
if RUN_LEVEL == "paper":  # label efficiency: same runs with 25 % / 50 % of the hand-labelled train chips
    for frac, ftag in ((0.25, "_frac25"), (0.5, "_frac50")):
        run(f"{PY} scripts/run_matrix.py --runs FULL NO_F3 --seeds 0 1 2 --jobs {JOBS} --eval --resume "
            f"--tag {ftag} --set train.hand_fraction={frac}")
if RUN_LEVEL == "paper":  # larger distillation set: all 3,993 leakage-safe weak chips (+~18 GB of S2)
    pool = "data/splits/weak_pool_after_filter.csv"
    run(f"{PY} scripts/00_download.py --what weak --folders S2Weak --ids {pool}")
    run(f"{PY} scripts/05_preprocess_cache.py --weak --lee --set paths.weak_selected={pool}")
    run(f"{TPY} scripts/07_teacher_infer.py --weak-list {pool}")
    run(f"{PY} scripts/run_matrix.py --runs FULL_WEAK4K --seeds 0 1 2 --jobs {JOBS} --eval --resume")
if RUN_LEVEL == "paper":  # D36 training budget: 4x / 8x steps per epoch, with a no-KD control at the same budget
    run(f"{PY} scripts/run_matrix.py --runs FULL_S4 FULL_WEAK4K_S4 NO_F3_S4 FULL_WEAK4K_S8 --seeds 0 1 2 "
        f"--jobs {JOBS} --eval --resume")
summary()"""),
    ("md", """# 10. Teacher and TerraMind under the shared evaluator
The optical teacher is scored on exactly the same pixels as the students. TerraMind-1.0-tiny is a SAR foundation
model fine-tuned on S1 only — the strongest "just fine-tune a foundation model" alternative (`paper` level, or
`quick` with `RUN_TERRAMIND = True`)."""),
    ("code", """run(f"{PY} scripts/score_external.py --teacher")
tm_seeds = [0, 1, 2] if RUN_LEVEL == "paper" else [0] if (RUN_LEVEL == "quick" and RUN_TERRAMIND) else []
for s in tm_seeds:
    rd = WORK / "runs" / f"TERRAMIND_TINY_S1_seed{s}"
    if not (rd / "final_metrics.json").exists():
        shutil.rmtree(rd, ignore_errors=True)  # an interrupted fine-tune restarts cleanly
        run(f"{TPY} scripts/16_baseline_terramind.py --seed {s}")
        run(f"{PY} scripts/score_external.py --run TERRAMIND_TINY_S1_seed{s}")
summary()"""),
    ("md", """# 11. Deployment model: ONNX → INT8 → CPU benchmark
Export FULL seed 0 with the temperature folded in, quantise to INT8 (calibration recipe chosen on validation), and
time FP32 / FP16 / INT8 on this machine's CPU. Then the full test suite, including ONNX parity."""),
    ("code", """run(f"{PY} scripts/12_export_onnx.py --run {EXPORT_RUN}")
run(f"{PY} scripts/13_quantize_int8.py")
run(f"{PY} scripts/14_benchmark_cpu.py")
run(f"{PY} scripts/14b_arch_latency.py")
run(f"{PY} -m pytest -q")"""),
    ("md", """# 12. Result tables and figures
Every number below is computed from the logged runs (nothing typed by hand). At `smoke` / `quick` level the tables
contain only the runs trained here; seed-averaged columns need the `paper` level."""),
    ("code", """run(f"{PY} scripts/17_make_tables.py")
run(f"{PY} scripts/18_make_figures.py")
for f in sorted((WORK / "results" / "tables").glob("t*.csv")):
    display(Markdown(f"**{f.stem}**"))
    display(table(f.stem))"""),
    ("code", """show("pipeline", "curves*", "confusion*", "qualitative*", "failure*", "reliability*", "risk*", "ablation*", "sweep*")"""),
    ("md", """# 13. Follow-up studies (`RUN_FOLLOWUP = True`)
Run after the `paper` level. Each block is logged in `docs/DEVIATIONS.md` (D24-D28); choices are made on validation,
and because test / Bolivia were already seen, these numbers are reported as a separate follow-up table.

* **Inference boosts** (`22_inference_boost.py`): 8-view flip/rotate averaging, 3-seed ensembles, threshold tuned on
  validation; paired Wilcoxon tests on per-chip IoU.
* **Better distillation**: flip-averaged teacher labels (`07 --tta`), mean-teacher consistency (`FULL_MT`, weight
  1 chosen on validation from {1, 3, 10}), agreement-weighted KD (`FULL_MT_AGREE`), two-step SAR → SAR distillation
  from the ResNet-34 students (`23_sar_teacher.py`, `FULL_2STEP`), and the mean-teacher at 25 % labels.
* **Whole 512 × 512 chips** instead of 256 crops (`FULL_CROP512`, `NO_F3_CROP512`).
* **Static extra inputs** (`26_fetch_aux.py`): JRC permanent-water occurrence + height-above-local-low + slope from
  the Copernicus DEM (`FULL_AUX`, `NO_F3_AUX`).
* **Numeric precision** (`25_precision_study.py`): FP32 / FP16 / INT16 / INT8 on CPU and simulated FP8.
* **No-flood stress tests** (`27_stress_test.py`): dunes, glaciers, wet snow, a city. Dunes are mapped as water, so
  **hard negatives** are added (`28_fetch_negatives.py`, `FULL_NEG`); alone they teach a shortcut (the sea is missed),
  so JRC-labelled coasts and lakes from the same radar source are added too (`FULL_NEGJRC`), checked both ways with
  `29_runs_external.py`.
* **17 unseen floods, 2021-2026** (`24_external_case_study.py`) from Microsoft Planetary Computer (no account), mapped with
  the tiled CLI and scored against Sentinel-2; `33_teacher_vs_student.py` compares teacher and student on all of them."""),
    ("code", """if RUN_FOLLOWUP:
    pool = "data/splits/weak_pool_after_filter.csv"
    fams = "FULL NO_F3 FULL_WEAK4K F3_UNIFORM FULL_R34 UNET_R34_SUP SEGFORMER_B0 FULL_frac25 NO_F3_frac25 FULL_frac50 NO_F3_frac50"
    run(f"{PY} scripts/22_inference_boost.py --families {fams} --compare FULL:NO_F3 FULL_WEAK4K:NO_F3 FULL:F3_UNIFORM "
        "FULL_frac25:NO_F3_frac25 FULL_frac50:NO_F3_frac50 FULL_R34:UNET_R34_SUP")
    run(f"{TPY} scripts/07_teacher_infer.py --tta --out data/teacher_tta --weak-list {pool}")
    run(f"{PY} scripts/23_sar_teacher.py --runs FULL_R34_seed0 FULL_R34_seed1 FULL_R34_seed2 --weak-list {pool}")
    run(f"{PY} scripts/run_matrix.py --runs FULL_W4K_TTA FULL_2STEP FULL_MT FULL_MT_AGREE --seeds 0 1 2 "
        f"--jobs {JOBS} --eval --resume")
    run(f"{PY} scripts/run_matrix.py --runs FULL_MT FULL_W4K_TTA --seeds 0 1 2 --jobs {JOBS} --eval --resume "
        "--tag _frac25 --set train.hand_fraction=0.25")
    run(f"{PY} scripts/run_matrix.py --runs FULL_CROP512 NO_F3_CROP512 --seeds 0 1 2 --jobs {JOBS} --eval --resume")
    run(f"{PY} scripts/26_fetch_aux.py --workers 12")
    run(f"{PY} scripts/26_fetch_aux.py --workers 4")  # second pass fills chips that hit a network error
    run(f"{PY} scripts/run_matrix.py --runs FULL_AUX NO_F3_AUX --seeds 0 1 2 --jobs {JOBS} --eval --resume")
    run(f"{PY} scripts/25_precision_study.py")
    run(f"{PY} scripts/17_make_tables.py")
    for t_ in ("t8_inference", "t8_paired", "t10_precision"):
        display(Markdown(f"**{t_}**")); display(table(t_))"""),
    ("code", """if RUN_FOLLOWUP:  # unseen floods: download 30.7 km boxes, map them with the tiled CLI, score against Sentinel-2
    run(f"{PY} scripts/24_external_case_study.py fetch")
    run(f"{PY} scripts/24_external_case_study.py map")
    run(f"{PY} scripts/24_external_case_study.py s2bands")
    run(f"{TPY} scripts/24_external_case_study.py teacher")
    run(f"{PY} scripts/24_external_case_study.py compare")
    run(f"{PY} scripts/24_external_case_study.py samples")   # flood / normal pairs for the app's sample list
    run(f"{PY} scripts/27_stress_test.py all")                # no-flood landscapes the dataset lacks
    run(f"{PY} scripts/28_fetch_negatives.py --kind all")     # deserts / melting snow (label 0) + JRC coasts and lakes
    run(f"{PY} scripts/run_matrix.py --runs FULL_NEG --seeds 0 --jobs {JOBS} --eval --resume")      # negatives only
    run(f"{PY} scripts/run_matrix.py --runs FULL_NEGJRC --seeds 0 1 2 --jobs {JOBS} --eval --resume")
    run(f"{PY} scripts/29_runs_external.py --runs FULL_seed0 FULL_seed1 FULL_seed2 FULL_NEG_seed0 "
        "FULL_NEGJRC_seed0 FULL_NEGJRC_seed1 FULL_NEGJRC_seed2")
    display(table("t11_stress")); display(table("t12_runs_external"))
    display(table("t9_external"))
    show("external_*")"""),
    ("md", """# 14. Package and try the app
The published app also holds a photo model (`OPTICAL_seed0`, D43-D47). Training it needs the flood boxes of section 13, so this
notebook packages the radar model only; the commands for the photo model are in the README.

`19_package_app.py` copies the INT8 model and five sample chips into `app/` and measures the app's own accuracy;
`20_update_docs.py` writes the tables into README / MODEL_CARD, `30_final_report.py` rolls every run up into one
table, `31_build_demo.py` builds the `demo/` showcase and `32_doc_figures.py` draws the figures of
`docs/PROJECT_DOCUMENTATION.md`. The Gradio app then runs on CPU only.
On Colab it opens through Colab's private port proxy. Kaggle has no proxy, so there it creates a temporary public
`gradio.live` link — **anyone with that link can use the app while this notebook runs**; set `PUBLIC_LINK = False`
to keep it off."""),
    ("code", """run(f"{PY} scripts/19_package_app.py")
run(f"{PY} scripts/20_update_docs.py")
run(f"{PY} app/cli.py app/samples --out flood_outputs --mc 20")
run(f"{PY} scripts/30_final_report.py")   # t13 roll-up of every run + metric maths (docs/RESULTS.md appendix)
run(f"{PY} scripts/31_build_demo.py")     # demo/: example maps, figures, offline index.html
run(f"{PY} scripts/32_doc_figures.py")    # docs/figures/: diagrams + charts of docs/PROJECT_DOCUMENTATION.md"""),
    ("code", """PUBLIC_LINK = not ON_COLAB
log_file = WORK / "app_demo.log"
env = {**os.environ, "PORT": "7860", "HOST": "127.0.0.1", "GRADIO_SHARE": "1" if PUBLIC_LINK else "0"}
APP = subprocess.Popen([str(PY_EXE), "app/demo.py"], cwd=WORK, env=env, stdout=open(log_file, "w"), stderr=subprocess.STDOUT)
for _ in range(90):
    time.sleep(2)
    txt = log_file.read_text(errors="replace")
    if ("public URL" in txt if PUBLIC_LINK else "Running on" in txt) or APP.poll() is not None:
        break
print(txt[-1500:])
if ON_COLAB:
    from google.colab import output
    output.serve_kernel_port_as_window(7860)"""),
    ("code", """# Stop the app when done
APP.terminate()"""),
    ("md", """# 15. Save the outputs
Copies results, models, the packaged app, docs and the light part of `runs/` (metrics, configs, best checkpoints —
not prediction maps) to persistent storage and zips them: `/kaggle/working` on Kaggle, Google Drive on Colab."""),
    ("code", """if ON_KAGGLE:
    dest = Path("/kaggle/working/floodkd_outputs")
elif ON_COLAB and USE_DRIVE:
    dest = Path("/content/drive/MyDrive/floodkd_outputs")
else:
    dest = WORK / "outputs_export"
dest.mkdir(parents=True, exist_ok=True)
skip = shutil.ignore_patterns("preds", "preds_all", "last.pt", "last_state.pt", "_archive*")
for d in ["results", "models", "runs", "app/model", "app/samples", "docs", "demo", "flood_outputs"]:
    src = WORK / d
    if src.exists() and not src.is_symlink():  # symlinked folders already live on Drive
        shutil.copytree(src, dest / d, ignore=skip, dirs_exist_ok=True)
for f in ["README.md"]:
    shutil.copy2(WORK / f, dest / f)
print("zip:", shutil.make_archive(str(dest), "zip", dest))"""),
]
