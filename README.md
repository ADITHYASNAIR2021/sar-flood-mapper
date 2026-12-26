# Cloud-proof flood mapping: distilling an optical foundation model into a calibrated INT8 SAR segmenter

By **Adithya S Nair** and **Athul Gireesh**. M.Tech Deep Learning case study (26AI635 / 26AM644).
Execution plan and status: [`docs/PLAN.md`](docs/PLAN.md). Every change from the original plan: [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

**Start here:** the final report with every result, the external tests and the metric maths is
[`docs/RESULTS.md`](docs/RESULTS.md); the complete illustrated documentation (architecture, maths, diagrams, charts,
app, code map) is [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md); a 5-minute showcase (offline page, example maps, app launcher) is in
[`demo/`](demo/README.md). Does it make a research paper? A blunt review against the closest prior work is in
[`docs/PAPER_SCOPE.md`](docs/PAPER_SCOPE.md); the paper itself is [`paper/main.pdf`](paper/main.pdf).

> **Research prototype. Not for operational flood decisions.**

## The app today: radar + satellite photo
**Try it online:** <https://huggingface.co/spaces/AdithyaSNair/sar-flood-mapper>

Two small networks, both taught by the same large optical model. The radar model works through cloud and at night; the photo
model takes over wherever a Sentinel-2 photo shows clear ground. Water IoU of the packaged app:

| Test | Radar only | **Radar + photo** | 300 M teacher (photo) |
|---|---|---|---|
| 18 new floods, 2022–2025, scored once (pixels correct) | 0.467 (85.4 %) | **0.788** (95.5 %) | 0.725 (94.1 %) |
| Sen1Floods11 test, expert labels | 0.701 | **0.828** | 0.813 |
| Bolivia, unseen event, expert labels | 0.712 | **0.768** | 0.677 |

On the new floods the reference is a water index of the same photo, which favours the photo. Radar alone does not reach 75 % IoU.
A photo also stops the false water in deserts (100 % to 0 %), but snow still fools the app. Details: [`docs/RESULTS.md`](docs/RESULTS.md) §13.4, D43–D47. The study below
is about the radar student; "shipped" there means the first app model (D37).

## What this is
Optical satellites cannot see through the clouds that come with floods; radar (Sentinel-1 SAR) can, but SAR-only
models are less accurate. We train a **6.7 M-parameter MobileNetV3 U-Net that sees only SAR**, and during training
let it learn from **Prithvi-EO-2.0-300M** (an optical foundation model fine-tuned on Sen1Floods11) on 1,000 extra
unlabelled chips. Each pixel of the teacher's soft label can be weighted by how much it can be trusted (we test
whether this matters — it does not):

$$w = c_t^{\gamma}\,(1-\text{cloud})\,\text{valid}_{S2}, \qquad c_t = |2p_t-1|$$

The student is then **calibrated** (temperature scaling), gives **MC-dropout uncertainty maps**, and is compressed to
**INT8 ONNX for CPU**. A Gradio app and a batch CLI turn any Sentinel-1 chip into a georeferenced water map.

### Key findings (3 seeds, water IoU)
* **Distillation helps, most when labels are scarce and the flood is unseen:** +1.0 test / +2.4 Bolivia points with
  all hand labels, **+9.7 on Bolivia with 25 % of them** (label-efficiency table below).
* **Teacher soft labels beat the dataset's water-index weak labels** on the unseen event (−2.0 points, p = 0.039).
* **Distilled students need almost no calibration** (T ≈ 1.04, raw ECE 1.8 % vs 3.4–3.7 % for supervised models), but the
  few pixels with middle probabilities stay overconfident (70 % stated, 51 % true); exact MC-dropout uncertainty detects errors with AUROC 0.87 (test) / 0.91 (Bolivia).
* The 6.7 M student **matches a 24 M supervised U-Net-R34** and beats the SAR foundation model **TerraMind-tiny by 24
  points on Bolivia**; INT8 is 6.9 MB, about 150 ms per 512² chip on one CPU core, −0.13 validation points.
* **Training budget unmasks distillation (D36):** with 4× optimiser steps the KD gain becomes significant (+1.9 /
  +2.5 per-chip test points, p = 0.0015 / 0.0002) while extra steps without the teacher gain nothing (p = 0.21).
  The shipped app model is the best D36 run on INT8 validation (`FULL_WEAK4K_S8_seed0`, D37): validation 0.731,
  test 0.706, Bolivia 0.688.
* **16 new floods, 2021–2026 (D41):** teacher 0.758 mean IoU, shipped student 0.621, radar threshold 0.447. With 4× longer training
  the teacher helps the student on new floods (+4.3 points, 12 of 16 floods, p = 0.005); at the normal length there is no clear
  gain (+0.5). The simpler `FULL` recipe is 5.7 points better there than the shipped one. Table: `results/tables/t15_teacher_student.md`.
* **Negative result:** weighting teacher pixels by confidence × cloud-free probability gives no gain over uniform
  weights, and the label-calibrated cloud term does not help either.

### Contributions beyond the original plan
1. **Cross-modal KD from a 300 M foundation model into a tiny SAR CNN**, with features F1–F6, teacher vs index weak
   labels, weak-set size (1,000 vs 3,993 chips) and hand-label fraction (25/50/100 %) all ablated over 3 seeds.
2. **Label-calibrated cloud term** — s2cloudless is strongly over-confident on hazy scenes relative to the hand labels;
   an isotonic map fitted on *train* labels turns it into an honest probability (tested; did not improve KD).
3. **Exact single-pass MC-dropout** — dropout sits before a linear head, so 20 MC samples cost one network pass plus
   20 cheap channel-weighted sums (proved equal in `tests/test_uncertainty.py`); used in evaluation and in the app.
4. **Outlier-robust INT8** — on MobileNetV3, MinMax calibration loses 2.5–4.1 and entropy calibration 5.7–6.0 validation
   IoU points because of rare activation outliers; percentile-99.9 calibration loses 0.13 (`docs/DEVIATIONS.md` D12).
5. Strict **leakage control** (footprint filter + Bolivia held out), a fully logged test-blind protocol, and a
   Colab/Kaggle notebook that reproduces everything.

## Results
All numbers are produced by `scripts/17_make_tables.py` from logged runs (`results/tables/*.csv|.tex`).

<!-- results:start -->
### Comparison with baselines (Sen1Floods11, SAR-only inference)
| Method | Input | Seeds | Test water IoU | Bolivia water IoU | Test F1 | Params (M) | CPU ms |
|---|---|---|---|---|---|---|---|
| Otsu (per chip, VH) | S1 | 1 | 0.2317 | 0.4044 | 0.3762 | 0 | – |
| Otsu (global train threshold) | S1 | 1 | 0.4665 | 0.6631 | 0.6362 | 0 | – |
| Otsu (dataset S1OtsuLabelHand) | S1 | 1 | 0.5545 | 0.7176 | 0.7134 | 0 | – |
| U-Net R34, supervised | S1 | 3 | 0.6806 ± 0.0036 | 0.6790 ± 0.0176 | 0.8099 ± 0.0025 | 24.44 | 51 |
| SegFormer-B0, supervised | S1 | 3 | 0.6631 ± 0.0054 | 0.7089 ± 0.0070 | 0.7974 ± 0.0039 | 3.71 | 69 |
| TerraMind-tiny (S1), fine-tuned | S1 | 3 | 0.6725 ± 0.0065 | 0.4454 ± 0.0425 | 0.8041 ± 0.0047 | 12.33 | – |
| MobileNetV3 U-Net, no KD | S1 | 3 | 0.6682 ± 0.0114 | 0.6562 ± 0.0153 | 0.8011 ± 0.0082 | 6.69 | 31 |
| **Ours** MobileNetV3 U-Net + optical KD (F1–F5) | S1 | 3 | 0.6786 ± 0.0130 | 0.6805 ± 0.0282 | 0.8085 ± 0.0092 | 6.69 | 31 |
| Ours, ResNet-34 student | S1 | 3 | 0.6907 ± 0.0068 | 0.6911 ± 0.0433 | 0.8171 ± 0.0047 | 24.44 | 51 |
| Prithvi-EO-2.0 teacher (S2 optical, reference) | S2 | 1 | 0.8135 | 0.6772 | 0.8971 | 300 | – |

### Ablations (3 seeds; Δ vs FULL in IoU points; Wilcoxon on per-chip IoU)
| Run | Seeds | Val IoU | Test IoU | ΔTest (pts) | p test | Bolivia IoU | ΔBolivia (pts) | p bolivia | Test ECE (cal) |
|---|---|---|---|---|---|---|---|---|---|
| FULL | 3 | 0.7254 ± 0.0008 | 0.6786 ± 0.0130 | – | – | 0.6805 ± 0.0282 | – | – | 0.0159 ± 0.0009 |
| NO_F1 | 3 | 0.7088 ± 0.0036 | 0.6803 ± 0.0162 | +0.17 | 0.343 | 0.7003 ± 0.0459 | +1.97 | 0.0747 | 0.0157 ± 0.0023 |
| NO_F2 | 3 | 0.6573 ± 0.0066 | 0.6839 ± 0.0014 | +0.53 | 0.000373 | 0.6539 ± 0.0224 | -2.66 | 0.311 | 0.0121 ± 0.0019 |
| F3_UNIFORM | 3 | 0.7220 ± 0.0028 | 0.6840 ± 0.0120 | +0.54 | 0.336 | 0.7031 ± 0.0094 | +2.26 | 0.064 | 0.0165 ± 0.0030 |
| NO_F3 | 3 | 0.7023 ± 0.0124 | 0.6682 ± 0.0114 | -1.04 | 0.741 | 0.6562 ± 0.0153 | -2.43 | 0.101 | 0.0191 ± 0.0006 |
| NO_F4 | 3 | 0.7179 ± 0.0012 | 0.6850 ± 0.0084 | +0.64 | 6.69e-05 | 0.6923 ± 0.0250 | +1.18 | 0.311 | 0.0132 ± 0.0011 |
| NO_F5 | 3 | 0.7259 ± 0.0032 | 0.6770 ± 0.0181 | -0.16 | 0.249 | 0.6887 ± 0.0207 | +0.82 | 0.807 | 0.0209 ± 0.0040 |
| WEAK_INDEX | 3 | 0.7027 ± 0.0194 | 0.6780 ± 0.0033 | -0.06 | 0.319 | 0.6607 ± 0.0920 | -1.99 | 0.0392 | 0.0152 ± 0.0015 |
| FULL_CLOUDCAL | 3 | 0.7219 ± 0.0048 | 0.6857 ± 0.0138 | +0.71 | 0.197 | 0.6588 ± 0.0537 | -2.17 | 0.279 | 0.0151 ± 0.0029 |
| FULL_WEAK4K | 3 | 0.7198 ± 0.0022 | 0.6892 ± 0.0007 | +1.07 | 0.227 | 0.6808 ± 0.0289 | +0.02 | 0.917 | 0.0151 ± 0.0011 |

### Calibration and uncertainty
| Run | T | test ECE raw (%) | test ECE cal (%) | test MC AUROC | bolivia ECE raw (%) | bolivia ECE cal (%) | bolivia MC AUROC |
|---|---|---|---|---|---|---|---|
| FULL | 1.038 ± 0.004 | 1.83 ± 0.10 | 1.59 ± 0.09 | 0.872 ± 0.009 | 2.23 ± 0.43 | 2.36 ± 0.41 | 0.911 ± 0.014 |
| NO_F5 | 1.000 ± 0.000 | 2.09 ± 0.40 | 2.09 ± 0.40 | n/a (no dropout) | 2.09 ± 0.23 | 2.09 ± 0.23 | n/a (no dropout) |
| NO_F3 | 1.708 ± 0.029 | 3.71 ± 0.28 | 1.91 ± 0.06 | 0.845 ± 0.016 | 4.35 ± 0.42 | 2.16 ± 0.13 | 0.905 ± 0.010 |
| F3_UNIFORM | 0.887 ± 0.012 | 1.62 ± 0.36 | 1.65 ± 0.30 | 0.865 ± 0.018 | 3.43 ± 1.23 | 2.86 ± 1.05 | 0.910 ± 0.011 |
| FULL_R34 | 1.092 ± 0.026 | 1.90 ± 0.07 | 1.41 ± 0.25 | 0.864 ± 0.021 | 2.28 ± 0.74 | 2.13 ± 0.52 | 0.909 ± 0.012 |
| UNET_R34_SUP | 1.658 ± 0.027 | 3.37 ± 0.11 | 2.13 ± 0.64 | 0.849 ± 0.023 | 3.94 ± 0.26 | 2.53 ± 1.29 | 0.888 ± 0.040 |
| SEGFORMER_B0 | 1.529 ± 0.007 | 3.40 ± 0.18 | 1.80 ± 0.25 | 0.877 ± 0.010 | 3.69 ± 0.93 | 3.11 ± 1.80 | 0.908 ± 0.005 |

### Compression (shipped model, ONNX Runtime CPU)
| precision | file_mb | test_water_iou | bolivia_water_iou | test_ece | lat_med_ms_1thr | lat_p90_ms_1thr | lat_med_ms_allthr | lat_p90_ms_allthr |
|---|---|---|---|---|---|---|---|---|
| FP32 | 25.5 | 0.7017 | 0.6761 | 0.0144 | 238.8 | 247.6 | 37.86 | 38.59 |
| FP16 | 12.8 | 0.7018 | 0.676 | 0.0144 | 244.8 | 256.6 | 40.53 | 41.75 |
| INT8 | 6.885 | 0.7059 | 0.6881 | 0.0127 | 149.7 | 180.2 | 71.76 | 73.87 |

### Label efficiency (fraction of hand-labelled train chips)
| Hand chips used | NO_F3 test | NO_F3 bolivia | FULL test | FULL bolivia | KD gain test (pts) | KD gain bolivia (pts) |
|---|---|---|---|---|---|---|
| 63 (25%) | 0.6689 ± 0.0084 | 0.5793 ± 0.0630 | 0.6690 ± 0.0123 | 0.6763 ± 0.0242 | 0.02 | 9.7 |
| 126 (50%) | 0.6539 ± 0.0105 | 0.6814 ± 0.0188 | 0.6712 ± 0.0040 | 0.7140 ± 0.0298 | 1.73 | 3.25 |
| 252 (100%) | 0.6682 ± 0.0114 | 0.6562 ± 0.0153 | 0.6786 ± 0.0130 | 0.6805 ± 0.0282 | 1.04 | 2.43 |

### Validation sweep used to freeze KD hyper-parameters (seed 0)
| tag | overrides | best_val_water_iou | best_epoch |
|---|---|---|---|
| lam2 | kd.lambda=2.0 | 0.7255 | 46 |
| tau1 | kd.tau=1.0 | 0.7213 | 55 |
| default | - | 0.7199 | 36 |
| gam0.5 | kd.gamma=0.5 | 0.7132 | 36 |
| tau4 | kd.tau=4.0 | 0.7127 | 47 |
| gam2 | kd.gamma=2.0 | 0.7071 | 36 |
| cloudcal | kd.cloud_calibration=label | 0.6933 | 17 |
| lam0.5 | kd.lambda=0.5 | 0.6854 | 17 |

Figures: `results/figures/` (pipeline, curves, confusion, qualitative, reliability, risk–coverage, failures, ablation bars, cloud check, reliability weights).
<!-- results:end -->

## Repository layout
```
configs/        data.yaml, student_base.yaml (FULL), experiments/*.yaml (matrix + baselines), features/*, export.yaml
scripts/        00_download … 21_build_notebook, 22-29 follow-up studies, 30_final_report, 31_build_demo, 32_doc_figures, 33_teacher_vs_student, 34_flood_chips + 35_fusion (radar + photo), 36_publish_space, 37_publish_model (Hugging Face model page), run_matrix.py, sweep_kd.py, score_external.py
src/floodkd/    io, dataset, transforms, speckle, cloud, models, losses, metrics, uncertainty, evaluation, ensemble, semi, train_loop, viz
app/            floodmap.py (torch-free inference), demo.py + ui_core.py + pages.py + cases.py (Gradio), cli.py (batch GeoTIFF), tiling.py (large scenes), model/, samples/
notebooks/      FloodKD_Walkthrough.ipynb (the project explained step by step, with outputs),
                FloodKD_Colab_Kaggle.ipynb (whole repo + pipeline, generated by scripts/21_build_notebook.py)
tests/          pytest unit tests (io, transforms, losses, metrics, model, uncertainty, leakage, onnx)
results/        tables (CSV + LaTeX), figures (PNG + PDF), data reports
paper/          main.tex, refs.bib, main.pdf (IEEE format)
docs/           PROJECT_DOCUMENTATION (everything, illustrated), RESULTS (final report), PAPER_SCOPE (paper review), PLAN, DEVIATIONS, ISSUES, DATA_CARD, MODEL_CARD, SECURITY
demo/           showcase: index.html, example maps, key figures, run_demo.ps1 / .sh, presentation script
```

## Reproduce
**To understand the project first:** open [`notebooks/FloodKD_Walkthrough.ipynb`](notebooks/FloodKD_Walkthrough.ipynb).
All outputs are saved in it, so it can be read without running anything.

**On Colab or Kaggle:** open [`notebooks/FloodKD_Colab_Kaggle.ipynb`](notebooks/FloodKD_Colab_Kaggle.ipynb), pick a T4
GPU and *Run all*. It contains every file of this repository verbatim (checked by SHA-256), builds the same two
environments and runs the pipeline below at a chosen level (`smoke`, `quick` or `paper`). After any code change,
rebuild it with `python scripts/21_build_notebook.py` (`--check` verifies it still matches).

**Locally:** two environments (TerraTorch pins its own stack, so it is isolated):
```powershell
uv venv .venv; uv pip install --python .venv\Scripts\python.exe -r requirements-main.txt --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128
uv venv .venv-teacher; uv pip install --python .venv-teacher\Scripts\python.exe -r requirements-teacher.txt --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128
```
Pipeline (Env A = `.venv`, Env B = `.venv-teacher`):
```powershell
python scripts/00_download.py --what hand                     # 2,230 files, MD5-checked
python scripts/00_download.py --what weak --folders S1Weak S2IndexLabelWeak S1OtsuLabelWeak
python scripts/01_verify_data.py                              # must print ALL CHECKS PASSED
python scripts/02_eda.py; python scripts/03_compute_stats.py
python scripts/00_download.py --what weak --list-only   # weak_manifest.csv (bucket listing)
python scripts/04_select_weak_subset.py
python scripts/00_download.py --what weak --folders S2Weak --ids data/splits/weak_selected.csv
python scripts/05_preprocess_cache.py --weak --lee
.venv-teacher\Scripts\python scripts/06_teacher_sanity.py      # teacher test IoU must be >= 0.70
.venv-teacher\Scripts\python scripts/07_teacher_infer.py --index
python scripts/08_cloud_mask.py                               # cloud check + label-calibrated cloud map
python scripts/15_baseline_otsu.py
python scripts/sweep_kd.py --jobs 3                           # validation only
python scripts/run_matrix.py --runs ALL WEAK_INDEX --seeds 0 1 2 --jobs 3 --eval
.venv-teacher\Scripts\python scripts/16_baseline_terramind.py --seed 0   # then: python scripts/score_external.py --run TERRAMIND_TINY_S1_seed0
python scripts/score_external.py --teacher
python scripts/12_export_onnx.py --run FULL_WEAK4K_S8_seed0; python scripts/13_quantize_int8.py; python scripts/14_benchmark_cpu.py; python scripts/14b_arch_latency.py
python scripts/17_make_tables.py; python scripts/18_make_figures.py; python scripts/19_package_app.py
pytest
```
Follow-up studies (after the main results; chosen on validation, reported apart — `docs/DEVIATIONS.md` D24-D37).
Validation decides; only longer training with the teacher (D36) beats FULL (0.725) on validation:

| Change | Valid | Test | Bolivia | Outcome |
|---|---|---|---|---|
| FULL (256 crops) | 0.725 | 0.679 | 0.681 | main recipe |
| Whole 512 × 512 chips (seed 0) | 0.710 | 0.670 | 0.669 | worse |
| Mean-teacher consistency | 0.700 | 0.690 | 0.704 | worse on valid; unstable at 25 % labels |
| Two-step SAR teacher | 0.708 | 0.689 | 0.699 | worse on valid |
| DEM + JRC extra inputs | 0.722 | 0.695 | 0.672 | no gain |
| + desert / snow negatives + JRC water | 0.712 | 0.673 | 0.671 | dunes ≈ 0 % false water (was 100 %), floods −1 to −8 |
| 4× / 8× optimiser steps with KD (D36) | 0.727–0.731 | 0.685–0.701 | 0.659–0.693 | best run shipped (D37) |
| INT8 vs FP32 / FP16 / INT16 / FP8 (shipped run) | 0.731 vs 0.732 | 0.706 vs 0.702 | 0.688 vs 0.676 | INT8 kept (smallest, fastest) |

Commands:
```powershell
python scripts/22_inference_boost.py                          # 8-view TTA, seed ensembles, paired tests
python scripts/23_sar_teacher.py; python scripts/run_matrix.py --runs FULL_2STEP FULL_MT FULL_MT_AGREE FULL_W4K_TTA --seeds 0 1 2 --eval
python scripts/run_matrix.py --runs FULL_CROP512 NO_F3_CROP512 --seeds 0 1 2 --eval      # whole 512 px chips
python scripts/26_fetch_aux.py; python scripts/run_matrix.py --runs FULL_AUX NO_F3_AUX --seeds 0 1 2 --eval   # DEM + JRC inputs
python scripts/25_precision_study.py                          # FP32 / FP16 / INT16 / INT8 / FP8
python scripts/24_external_case_study.py all                  # 17 unseen floods 2021-2026 (teacher step in Env B)
python scripts/27_stress_test.py all                          # no-flood landscapes: dunes, glaciers, wet snow, city
python scripts/28_fetch_negatives.py --kind all; python scripts/run_matrix.py --runs FULL_NEGJRC --seeds 0 1 2 --eval
python scripts/29_runs_external.py --runs FULL_seed0 FULL_NEGJRC_seed0   # false alarms + unseen-flood IoU per run
python scripts/30_final_report.py                             # t13: every run, every metric; docs/RESULTS.md appendix
python scripts/31_build_demo.py                               # demo/ showcase folder
# second app version, radar + photo (D43-D47)
python scripts/34_flood_chips.py                              # training chips from the 16 known floods
python scripts/run_matrix.py --runs OPTICAL --seeds 0 1 2 --eval
python scripts/35_fusion.py bench --radar FULL_seed0 --optical OPTICAL_seed0   # also: cv, final, lookalikes, rule
python scripts/12_export_onnx.py --help                       # export FULL_seed0 -> models/app_radar, OPTICAL_seed0 -> models/app_optical
python scripts/19_package_app.py
```

## Run the app
```powershell
pip install -r app/requirements.txt
python app/demo.py                      # http://127.0.0.1:7860 (click-to-run gallery of 15 cases, own upload, batch, accuracy)
$env:FLOOD_MAX_SIDE=8192; python app/demo.py   # local only: also enables the Large-scene tab
python app/cli.py my_chips/ --out flood_outputs/   # batch: GeoTIFF + summary.csv
python app/cli.py whole_scene.tif --out flood_outputs/   # any size: 512 px tiles, 64 px overlap, blended seams
python app/cli.py radar.tif --optical photo.tif --out flood_outputs/   # radar + Sentinel-2 photo on the same pixel grid
docker build -t sar-flood-mapper . ; docker run --rm -p 7860:7860 sar-flood-mapper
```
The app needs no GPU and no PyTorch. **Online copy:** <https://huggingface.co/spaces/AdithyaSNair/sar-flood-mapper>, on Hugging Face's
free shared-GPU service (D48). `python scripts/36_publish_space.py --repo USER/sar-flood-mapper` publishes the current `app/` folder there again.
**Models to download:** <https://huggingface.co/AdithyaSNair/sar-flood-mapper> holds both networks (ONNX and PyTorch weights) with the
inference code (D49, `scripts/37_publish_model.py`).

## Citation and licences
Code: MIT. Data: Sen1Floods11 (Bonafilia et al., CVPR-W 2020) — contains modified Copernicus Sentinel data; not
redistributed. Models: Prithvi-EO-2.0 (Szwarcman et al.), TerraMind (Jakubik et al.), both Apache-2.0.
See [`docs/DATA_CARD.md`](docs/DATA_CARD.md), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/SECURITY.md`](docs/SECURITY.md).
