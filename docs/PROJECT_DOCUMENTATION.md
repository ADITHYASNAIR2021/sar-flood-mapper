# FloodKD: flood mapping through clouds with a radar student taught by an optical foundation model

**Complete project documentation**: idea, data, architecture, training, maths, compression, app, results,
code and reproduction. Every number below is read from files in this repository (`results/tables/`, `runs/`,
`app/model/card.json`, `models/onnx/quant_info.json`); nothing is estimated. Deeper tables: [`RESULTS.md`](RESULTS.md).
Every change of plan: [`DEVIATIONS.md`](DEVIATIONS.md) (D1–D47).

> **Research prototype. Not for operational flood decisions.**

**Contents.** 1 Idea · 2 Results at a glance · 3 System overview · 4 Data · 5 Input encoding · 6 Teacher ·
7 Student network · 8 Training · 9 Calibration and uncertainty · 10 Choosing the shipped model · 11 Compression and
deployment · 12 Results · 13 External tests · 14 The app · 15 Code map · 16 Reproduce · 17 Limitations ·
18 Glossary · 19 Credits

---

## 1. The idea in one page

**Problem.** Floods come with clouds. Optical satellites (Sentinel-2) map water very well but see only the cloud
during a storm. Radar satellites (Sentinel-1, C-band SAR) see through cloud, day and night, but radar images are
hard to read: calm water is dark, but so are dry sand, wet snow, tarmac and radar shadow.

**Idea.** Use a large optical foundation model as a *teacher* where the sky is clear, and teach a small radar-only
*student* to copy it (knowledge distillation, KD). After training the teacher is never needed again: the student
maps water from radar alone, on a CPU, in about 0.15 s per 5 × 5 km chip.

| Role | Model | Input | Size | Where it runs |
|---|---|---|---|---|
| Teacher | Prithvi-EO-2.0-300M (IBM / NASA), Sen1Floods11 fine-tune | Sentinel-2, 6 bands | 300 M params | once, offline, GPU |
| Student | U-Net, MobileNetV3-Large encoder | Sentinel-1 VV, VH (dB) | 6.69 M params, 6.9 MB INT8 | anywhere, CPU |

**What is new here** (beyond "distil a big model into a small one"):

1. **Reliability-weighted KD**: each teacher pixel is trusted in proportion to its confidence, the absence of cloud
   and valid optical data: `w = c_t · (1 − cloud) · s2_valid` (§8.2).
2. **Calibrated, uncertainty-aware student**: temperature scaling + MC-dropout, with an exact one-pass trick so 20
   dropout samples cost one network pass (§9).
3. **Deployment-first**: temperature folded into the graph, static INT8, 6.9 MB, uncertainty kept after
   quantisation (§11), a Gradio app, a CLI for whole scenes, a Docker image and a Colab / Kaggle notebook.
4. **Honest evaluation**: three seeds, paired Wilcoxon tests, unseen-event (Bolivia) and unseen-flood (2021–2026)
   tests, stress tests on look-alikes, and every negative result reported.

---

## 2. Results at a glance

**The app today: radar + satellite photo (D43–D47).** Two small networks of the same design, both taught by Prithvi. Where a
Sentinel-2 photo shows clear ground, the photo model draws the map; under cloud, on snow, at night or without a photo, the radar model does.

```
 Sentinel-1 radar (VV, VH) ──► radar model  (FULL_seed0,    INT8,  6.9 MB) ──┐
                                                                             ├─► per pixel: clear photo? photo model : radar model ─► map
 Sentinel-2 photo (optional) ─► photo model (OPTICAL_seed0, FP16, 13.4 MB) ──┘
            └─► class band: cloud, shadow, snow = "not clear"
```

| Water IoU of the packaged app | Radar only | **Radar + photo** | Teacher |
|---|---|---|---|
| 18 new floods 2022–2025, scored once | 0.467 | **0.788** (14 of 18 above 0.75) | 0.725 |
| Pixels correct on those floods | 85.4 % | **95.5 %** | 94.1 % |
| Test images, expert labels | 0.701 | **0.828** | 0.813 |
| Bolivia, expert labels | 0.712 | **0.768** | 0.677 |

The reference for the new floods comes from the same photo and favours it. Full table, method and limits: [`RESULTS.md`](RESULTS.md) §13.4.

![New floods](figures/fig15_final_floods.png)

*The 18 new floods, one row each: radar only against radar + photo.*

**First app model.** The rest of this document describes the radar study and the first app model, called "shipped" below:
`FULL_WEAK4K_S8_seed0` (KD on 3,993 weak chips, 8× training steps), INT8 ONNX, 6.9 MB,
chosen on validation only (D37).

| Measure | Value | Source |
|---|---|---|
| Validation water IoU (INT8, used for the choice) | **0.731** | `models/onnx/quant_info.json` |
| Test water IoU / F1 / ECE (90 chips, INT8, scored through the app code) | **0.706 / 0.828 / 1.3 %** | `app/model/card.json` |
| Bolivia (flood event never seen) IoU / F1 / ECE | **0.688 / 0.815 / 3.0 %** | `app/model/card.json` |
| Teacher (optical) test / Bolivia IoU | 0.813 / 0.677 | `runs/TEACHER_S2` |
| Student vs teacher on test | 87 % of the teacher's IoU, with radar only | §12 |
| 16 unseen floods 2021–2026, mean IoU vs optical reference | **0.621** (teacher 0.758, radar threshold 0.447) | `t15_teacher_student.csv` |
| Latency, 512 × 512 chip, 1 CPU core | **150 ms** (FP32: 239 ms) | `compression.csv` |
| Model file | **6.9 MB** (FP32: 25.5 MB) | `compression.csv` |

![Model comparison](figures/fig07_model_comparison.png)

*Figure 1. Water IoU of every model family (3-seed means) on validation, test and the unseen Bolivia event.*

---

## 3. System overview

![System overview](figures/fig01_system_overview.png)

*Figure 2. Four stages: data, teacher (offline), student training, and deployment. Only the purple lane ships.*

The pipeline is 37 numbered scripts (`scripts/00_*.py` … `scripts/36_*.py`) over a library `src/floodkd/`. Each
stage writes files the next stage reads, so any stage can be rerun alone. Two Python environments are used:
**Env A** (`.venv`, PyTorch 2.11 + CUDA 12.8, segmentation-models-pytorch 0.6, ONNX Runtime 1.32, Gradio 6.34) for
students, export and the app; **Env B** (`.venv-teacher`, TerraTorch) only for the Prithvi teacher and TerraMind.

---

## 4. Data

### 4.1 Sen1Floods11 (Bonafilia et al., CVPR-W 2020, CC BY 4.0)

446 hand-labelled 512 × 512 chips at 10 m (≈ 5.1 × 5.1 km) from 11 flood events, each with co-registered
Sentinel-1 (VV, VH, dB), Sentinel-2 (13 bands) and labels (1 water, 0 land, −1 no data), plus 4,385 weakly
labelled chips.

| Split | Chips | Labelled pixels | Water % | Radar NaN % | Label no-data % | Events | Used for |
|---|---|---|---|---|---|---|---|
| train | 252 | 57.3 M | 9.5 | 2.0 | 13.3 | 10 | supervised loss |
| valid | 89 | 20.3 M | 11.0 | 0.9 | 13.0 | 10 | **every** choice (epochs, λ, τ, γ, T, INT8 variant, shipped run) |
| test | 90 | 20.5 M | 12.5 | 2.4 | 13.0 | 10 | final score only |
| Bolivia | 15 | 2.9 M | 15.9 | 10.3 | 27.1 | 1 (held out) | final score, unseen event |
| weak pool | 3,993 leakage-safe (1,000 selected for `FULL`) | teacher soft labels | – | – | – | 11 | distillation |

![Dataset](figures/fig06_dataset.png)

*Figure 3. Split sizes and water share.*

**Leakage control** (`scripts/04_select_weak_subset.py`, `tests/test_leakage.py`): every Bolivia chip is removed
from every training source; weak chips whose footprint (EPSG:4326 bounds) touches any valid, test or Bolivia chip
are removed; the 1,000-chip subset is a per-event stratified sample with a fixed seed. Normalisation statistics,
INT8 calibration chips and cloud calibration use **train only**.

![EDA examples](../results/figures/eda_examples.png)

*Figure 4. Sen1Floods11 examples: radar, optical, label.*

### 4.2 External data (never used for training unless stated)

| Set | Content | Source |
|---|---|---|
| Unseen floods | 17 events 2021–2026, 30.72 × 30.72 km boxes (3,072² px): flood-date radar, normal-date radar, optical reference | Microsoft Planetary Computer `sentinel-1-rtc`, `sentinel-2-l2a` |
| Stress sites | 5 no-flood boxes: 2 sand seas, a glacier with wet snow, Himalaya terrain, New Delhi | `sentinel-1-rtc`, JRC surface water |
| Hard negatives (follow-up D32 only) | 42 desert / snow chips + 28 JRC water chips | `sentinel-1-rtc`, `jrc-gsw` |

Planetary Computer radar is γ⁰ (terrain-flattened); Sen1Floods11 is σ⁰. One fixed factor converts it:
`dB = 10 · log10(γ⁰ · cos 37°)` (≈ −0.97 dB), inside the ±1 dB training jitter and never tuned on a result.

---

## 5. Input encoding (feature F1)

```
s1 (2 × 512 × 512, dB)  ──►  [VV, VH, VV − VH]  ──►  clip to train p1..p99  ──►  z = (x − μ) / σ  ──►  NaN → 0
                                     ▲ training only: + one offset u ~ U(−1, +1) dB to VV and VH (sensor drift; VV − VH unchanged)
```

| Channel | p1 (dB) | p99 (dB) | μ | σ |
|---|---|---|---|---|
| VV | −23.85 | −2.41 | −10.39 | 3.88 |
| VH | −34.15 | −9.52 | −17.21 | 4.48 |
| VV − VH | −0.27 | 16.96 | 6.83 | 3.27 |

(From `data/stats.json`, 252 train chips, 64.7 M pixels.) VV − VH is the cross-polarisation ratio in dB; water has
low VV *and* low VH, while sand and snow often differ in the ratio. Missing radar (NaN) becomes 0 after
normalisation and is excluded from the loss and metrics. Training augmentations: random 256 × 256 crop, flips,
90° rotations (applied identically to radar, labels and teacher maps) and the dB jitter.

![Input encoding](figures/fig13_input_encoding.png)

*Figure 5. One training chip: the three channels and their normalised histograms. Water forms the left peak.*

---

## 6. Teacher: Prithvi-EO-2.0-300M

| Item | Value |
|---|---|
| Checkpoint | `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11`, pinned revision `91ce9d38…` |
| Architecture | Prithvi-EO-2.0 ViT encoder (300 M) + segmentation decoder from the checkpoint's own TerraTorch config |
| Input | Sentinel-2 bands Blue, Green, Red, NIR-narrow, SWIR1, SWIR2 |
| Sanity check (spec M3: ≥ 0.75) | test IoU 0.817 (stand-alone), **0.8135** with the shared evaluator |
| Output per chip (`data/teacher/<id>.npz`) | `p_t` water probability, `c_t = |2p_t − 1|` confidence, `cloud` (s2cloudless), `s2_valid` (uint8 / bool) |

The teacher runs once over the 252 train chips and the weak chips; **never** on valid, test or Bolivia for
training. Cloud probability comes from s2cloudless on the L1C bands.

![KD weights](figures/fig14_kd_weights.png)

*Figure 6. A real weak chip: radar input, teacher probability, confidence, cloud, and the resulting KD weight.
Cloudy and boundary pixels (where the teacher hesitates) get a low weight.*

---

## 7. Student network

![Student architecture](figures/fig02_student_architecture.png)

*Figure 7. U-Net with a MobileNetV3-Large encoder; skip connections at 1/2, 1/4, 1/8 and 1/16 resolution.*

| Block | Output shape (512 input) | Parameters |
|---|---|---|
| Input: VV, VH, VV − VH | 3 × 512 × 512 | – |
| Encoder stage 1 (stem, stride 2) | 16 × 256 × 256 | |
| Encoder stage 2 | 24 × 128 × 128 | |
| Encoder stage 3 (with squeeze-excite) | 40 × 64 × 64 | |
| Encoder stage 4 | 112 × 32 × 32 | |
| Encoder stage 5 (bottleneck) | 960 × 16 × 16 | **2,971,952** encoder total (`tu-mobilenetv3_large_100`, ImageNet init) |
| Decoder block 1 (up ×2, concat 112, 2 × conv3×3-BN-ReLU) | 256 × 32 × 32 | |
| Decoder block 2 (concat 40) | 128 × 64 × 64 | |
| Decoder block 3 (concat 24) | 64 × 128 × 128 | |
| Decoder block 4 (concat 16) | 32 × 256 × 256 | |
| Decoder block 5 (no skip) | 16 × 512 × 512 | **3,713,728** decoder total |
| Dropout2d (p = 0.1) → conv 3 × 3, 16 → 1 | 1 × 512 × 512 logit | **145** |
| **Total** | | **6,685,825** (25.6 MB FP32) |

Why this design: MobileNetV3 uses depthwise-separable convolutions and hard-swish, so it is fast on CPU; the U-Net
decoder restores 10 m detail for thin rivers and flood edges; the head is **linear after the dropout layer**, which
makes the exact MC-dropout trick in §9 possible. The network is fully convolutional, so it trains on 256 crops and
predicts whole 512 chips (or larger tiles).

---

## 8. Training

![Training step](figures/fig03_training_step.png)

*Figure 8. One training step: half the batch has hand labels (supervised loss), half has teacher maps (KD loss).*

### 8.1 Loss

For logits z, hand labels y on mask m_h (label ≠ −1 and radar valid), teacher maps on weak pixels:

```
L      = L_sup + λ · L_KD                                                    λ = 2
L_sup  = Dice(σ(z), y; m_h) + Focal(z, y; α = 0.75, γ_f = 2; m_h)
Dice   = 1 − (2 Σ p y + ε) / (Σ p + Σ y + ε)
Focal  = mean[ −α_y (1 − p_y)^γ_f log p_y ],  α_y = 0.75 for water, 0.25 for land
L_KD   = τ² · Σ_i w_i · [ BCE(σ(z_i/τ), q_i) − H(q_i) ] / Σ_i w_i            τ = 2
q_i    = σ( logit(p_t,i) / τ )                  (teacher softened at the same temperature)
```

`BCE − H(q)` equals the KL divergence KL(q ‖ σ(z/τ)), so the KD loss is zero when the student copies the softened
teacher. The τ² factor keeps gradient size independent of τ. Dice handles the 10 % water imbalance at the region
level; focal loss down-weights the many easy land pixels.

### 8.2 Reliability weight (feature F3)

```
w = c_t^γ · (1 − cloud) · s2_valid,     c_t = |2 p_t − 1|,  γ = 1
```

A pixel where the teacher says 0.5 (c_t = 0), where the optical image is cloudy, or where optical bands are
missing, teaches nothing. λ, τ and γ were chosen one at a time on **validation** seed 0
(`results/tables/sweep_kd.csv`, figure `sweep_kd.png`) and then frozen. Ablation `F3_UNIFORM` (w = 1) scores the
same, which is reported as a negative result (§12.3).

### 8.3 Optimisation

| Setting | Value | Why |
|---|---|---|
| Batch | 16 = 8 hand + 8 weak, 256 × 256 crops | equal supervision and distillation per step |
| Optimiser | AdamW, lr encoder 3e-4, decoder 1e-3, weight decay 1e-4 | pre-trained encoder moves slower |
| Schedule | 3 warm-up epochs, cosine to 1e-6 | |
| Steps per epoch | ⌈252 / 8⌉ = 32 × `steps_mult` (shipped: 8 → 256) | D36 budget study |
| Stopping | ≤ 80 epochs, stop after 15 without validation gain, keep best | |
| Precision | FP16 autocast (AMP), gradient clip 1.0 | |
| Determinism | fixed seeds 0, 1, 2; deterministic cuDNN; a full retrain of `FULL_seed0` gave the same metrics in all 62 epochs and identical weights (D39) | 3 seeds for every family |

The shipped run reached its best validation IoU (0.7321, FP32) at epoch 22 of 38 (≈ 9,700 steps, 36 min on one
RTX 5070 Laptop GPU).

![Training curves](figures/fig11_training_curves.png)

*Figure 9. Losses and validation IoU of the shipped run. The red dot is the kept checkpoint.*

---

## 9. Calibration and uncertainty (feature F5)

**Temperature scaling.** One scalar T is fitted on validation by minimising the negative log-likelihood of
σ(z / T). Shipped run: **T = 1.077**. Distilled students need almost none (T ≈ 1.04–1.08); the no-KD student needs
T = 1.71, because the teacher's soft labels already teach honest probabilities.

**ECE** (15 bins): `ECE = Σ_b (n_b / N) · |acc_b − conf_b|`. Shipped INT8: 1.3 % on test.

**MC-dropout in one pass.** Dropout2d drops whole feature channels of the last 16-channel map F, and the head is a
linear convolution h. For a mask m_k ∈ {0, 1/(1−p)}¹⁶:

```
z_k = h(m_k ⊙ F) = Σ_c m_k,c · (W_c * F_c) + b
```

so the 16 per-channel responses `W_c * F_c` are computed **once** and each of the 20 samples is a weighted sum of
them. The mean probability p̄ and the uncertainty `H(p̄) = −p̄ ln p̄ − (1 − p̄) ln(1 − p̄)` (0 to 0.69 nats) are exact
(proved equal to 20 full passes in `tests/test_uncertainty.py`). In the app the INT8 graph outputs F and the head
weights are in `head.npz`.

| | Calibration (3 seeds, FULL) | Error detection by uncertainty |
|---|---|---|
| Test | ECE 1.83 % → 1.59 % after scaling | AUROC 0.872 |
| Bolivia | 2.23 % → 2.36 % | AUROC 0.911 |

**The low ECE hides a weak spot.** 96 % of the test pixels get a probability below 0.1 or above 0.9, and they dominate the
average. For the remaining 4 % (9 % on Bolivia) the model is overconfident: pixels given 70 % are water in 51 % of cases,
pixels given 84 % in 60 % (shipped model after temperature scaling, `reliability_cal` in `final_metrics.json`). One
temperature cannot repair this shape. Read middle values as "unsure", not as an exact chance.

![Reliability diagram](../results/figures/reliability_diagram.png)

*Figure 10. Reliability diagram: predicted probability vs observed water frequency.*

![Risk coverage](../results/figures/risk_coverage.png)

*Figure 11. Dropping the most uncertain pixels first lowers the error rate: the uncertainty map is useful.*

---

## 10. Choosing the shipped model (D37)

Rule (spec §12): **validation only**. The five single runs with the highest FP32 validation IoU were each exported,
temperature-folded and quantised with six calibration variants; the highest **INT8 validation** IoU wins.

| Run | FP32 valid | INT8 valid (best variant) | Note |
|---|---|---|---|
| **FULL_WEAK4K_S8_seed0** | 0.7320 | **0.7307** (Percentile 99.9) | **shipped** |
| FULL_WEAK4K_S8_seed1 | 0.7299 | 0.7274 | |
| FULL_S4_seed1 | 0.7330 | 0.7262 | best FP32, loses more in INT8 |
| FULL_S4_seed0 | 0.7300 | 0.7233 (Percentile 99.99) | |
| FULL_WEAK4K_S8_seed2 | 0.7304 | 0.7055 | |
| FULL_seed0 (previous app model) | 0.7255 | 0.7243 | replaced |

Reported for transparency, not used for the choice: test IoU rose 0.701 → **0.706**; Bolivia fell 0.712 → **0.688**
(15 chips, one event; with longer training the 3,993-chip families score lower on Bolivia on average, §12.4).

---

## 11. Compression and deployment

![Inference pipeline](figures/fig04_inference_pipeline.png)

*Figure 12. What runs in the app: validation of the file, encoding, INT8 features, 20-sample head, outputs.*

1. **Export** (`12_export_onnx.py`): PyTorch → ONNX opset 17, logits divided by T inside the graph; max difference
   to PyTorch 1.3e-4.
2. **Static INT8** (`13_quantize_int8.py`): QDQ format, per-channel int8 weights, uint8 activations, calibrated on
   64 **train** chips. Six variants, best on validation:

| Calibration | INT8 valid IoU | Loss vs FP32 (points) |
|---|---|---|
| MinMax | 0.6910 | 4.10 |
| Percentile 99.999 | 0.6955 | 3.65 |
| Percentile 99.99 | 0.7091 | 2.30 |
| **Percentile 99.9 (chosen)** | **0.7307** | **0.13** |
| Entropy | 0.6720 | 6.00 |
| Percentile 99.99 + first / last layer kept FP32 | 0.7084 | 2.36 |

MobileNetV3's hard-swish layers have rare, huge activations; MinMax spends the 256 levels on them, and clipping at
the 99.9th percentile keeps resolution where the data are.

3. **Benchmark** (`14_benchmark_cpu.py`, AMD Ryzen 9 9955HX, ONNX Runtime 1.32):

| Format | File | Test IoU | Bolivia IoU | Test ECE | 1 thread | all threads |
|---|---|---|---|---|---|---|
| FP32 | 25.5 MB | 0.7017 | 0.6761 | 1.44 % | 239 ms | 38 ms |
| FP16 | 12.8 MB | 0.7018 | 0.6760 | 1.44 % | 245 ms | 41 ms |
| **INT8 (shipped)** | **6.9 MB** | **0.7059** | **0.6881** | **1.27 %** | **150 ms** | 72 ms |

INT8 is 3.7× smaller and 1.6× faster on one core (the app's setting). With all 32 threads FP32 is faster because
ONNX Runtime parallelises float kernels better than QDQ ones on this CPU.

![Precision](figures/fig10_precision.png)

*Figure 13. Precision study (`25_precision_study.py`): FP32, FP16, INT16, INT8 and simulated FP8 on the same weights.*

| Precision | Runtime | File | Valid IoU | Test IoU | Bolivia IoU | Test ECE | 1 thread | all threads |
|---|---|---|---|---|---|---|---|---|
| FP32 | ONNX Runtime | 25.5 MB | 0.7320 | 0.7017 | 0.6761 | 1.44 % | 236 ms | 35 ms |
| FP16 | ONNX Runtime | 12.8 MB | 0.7320 | 0.7018 | 0.6760 | 1.44 % | 242 ms | 42 ms |
| INT16 | ONNX Runtime | 13.3 MB | 0.7321 | 0.7019 | 0.6757 | 1.44 % | 428 ms | 105 ms |
| **INT8 (shipped)** | ONNX Runtime | **6.9 MB** | 0.7307 | **0.7059** | **0.6881** | **1.27 %** | **145 ms** | 49 ms |
| FP8 E4M3 | simulated (PyTorch) | ~6.4 MB | 0.7319 | 0.6946 | 0.6504 | 1.46 % | no CPU kernels | |
| FP8 E5M2 | simulated (PyTorch) | ~6.4 MB | 0.7149 | 0.6948 | 0.6808 | 1.65 % | no CPU kernels | |

Higher precision buys nothing: FP32, FP16 and INT16 agree to the 4th decimal. INT16 is the slowest (no INT16 CPU
kernels). Simulated FP8 E4M3 keeps the validation score; E5M2 loses 1.7 points. Multi-thread timings vary run to run (the separate
benchmark above measured 72 ms for INT8); the single-thread numbers are stable.

---

## 12. Results

### 12.1 Main families (3 seeds, mean ± std, pooled water IoU)

| Model | Params | Valid | Test | Bolivia | Test F1 | Test ECE |
|---|---|---|---|---|---|---|
| Teacher, optical | 300 M | – | 0.813 | 0.677 | 0.897 | – |
| Student, no KD (`NO_F3`) | 6.7 M | 0.702 ± 0.012 | 0.668 ± 0.011 | 0.656 ± 0.015 | 0.801 | 1.91 % |
| Student + KD (`FULL`) | 6.7 M | 0.725 ± 0.001 | 0.679 ± 0.013 | 0.681 ± 0.028 | 0.808 | 1.59 % |
| + 4× steps (`FULL_S4`) | 6.7 M | 0.730 ± 0.003 | 0.685 ± 0.003 | 0.693 ± 0.039 | | |
| + 3,993 weak chips, 4× (`FULL_WEAK4K_S4`) | 6.7 M | 0.727 ± 0.001 | 0.701 ± 0.006 | 0.664 ± 0.015 | 0.824 | |
| + 3,993 weak chips, 8× (`FULL_WEAK4K_S8`) | 6.7 M | **0.731 ± 0.001** | **0.701 ± 0.012** | 0.659 ± 0.032 | 0.824 | |

### 12.2 Baselines (radar-only inference, 3 seeds unless noted)

| Method | Test IoU | Bolivia IoU | Params | CPU ms, all cores |
|---|---|---|---|---|
| Otsu threshold per chip (VH) | 0.232 | 0.404 | 0 | – |
| Otsu, one global threshold | 0.466 | 0.663 | 0 | – |
| Dataset's own S1 Otsu labels | 0.554 | 0.718 | 0 | – |
| U-Net ResNet-34, supervised | 0.681 ± 0.004 | 0.679 ± 0.018 | 24.4 M | 51 |
| SegFormer-B0, supervised | 0.663 ± 0.005 | 0.709 ± 0.007 | 3.7 M | 69 |
| TerraMind-tiny (SAR foundation model), fine-tuned | 0.672 ± 0.007 | 0.445 ± 0.042 | 12.3 M | – |
| **Ours, KD student** | 0.679 ± 0.013 (0.701 at 8×) | 0.681 ± 0.028 | 6.7 M | **31** |

### 12.3 Ablations (one feature removed at a time; Δ test IoU points, Wilcoxon p on per-chip IoU)

| Run | Change | Valid | Test (Δ, p) | Bolivia (Δ, p) |
|---|---|---|---|---|
| NO_F1 | raw VV, VH | 0.709 | +0.2, 0.34 | +2.0, 0.075 |
| NO_F2 | random encoder init | **0.657** | +0.5, 0.0004 | −2.7, 0.31 |
| F3_UNIFORM | KD weight w = 1 | 0.722 | +0.5, 0.34 | +2.3, 0.064 |
| NO_F3 | no KD | 0.702 | −1.0, 0.74 | −2.4, 0.10 |
| NO_F4 | BCE instead of Dice + Focal | 0.718 | +0.6, 0.00007 | +1.2, 0.31 |
| NO_F5 | no dropout / T / MC | 0.726 | −0.2, 0.25 | +0.8, 0.81 |
| WEAK_INDEX | KD targets = water index | 0.703 | −0.1, 0.32 | −2.0, **0.039** |

![Ablations](../results/figures/ablation_bars.png)

*Figure 14. Ablation bars. ImageNet initialisation matters most; teacher labels beat index labels on Bolivia.*

### 12.4 When does distillation matter?

![Label efficiency](figures/fig09_label_efficiency.png)

*Figure 15. With 25 % of the hand labels, KD adds +9.7 Bolivia points (p = 0.011).*

![Budget study](figures/fig08_budget_study.png)

*Figure 16. Training budget (D36). Longer training helps only with the teacher.*

| Paired comparison (per-chip IoU, 3-seed mean) | Test Δ | p | Bolivia Δ | p |
|---|---|---|---|---|
| 4× steps, no teacher (`NO_F3_S4` vs `NO_F3`) | +0.46 | 0.21 | −0.82 | 0.70 |
| 4× steps, with teacher (`FULL_S4` vs `FULL`) | +1.95 | **0.0003** | +1.54 | 0.019 |
| KD gain at 4×, 1K chips (`FULL_S4` vs `NO_F3_S4`) | +1.94 | **0.0015** | +4.52 | 0.019 |
| KD gain at 4×, 4K chips (`FULL_WEAK4K_S4` vs `NO_F3_S4`) | +2.47 | **0.0002** | +1.38 | 0.17 |
| 8× vs 4× (`FULL_WEAK4K_S8` vs `FULL_WEAK4K_S4`) | −0.82 | 0.012 | −0.56 | 0.35 |

The short default schedule hid the KD effect; at 4× it is significant even after Bonferroni correction (0.003).
Gap to the closest published radar-only KD result (Garg et al., 0.719 test IoU) shrank from 4.0 to 1.8 points.

### 12.5 Metrics explained, on a real confusion matrix

Water IoU = TP / (TP + FP + FN) is strict: the same predictions give pixel accuracy ≈ 95.5 %, F1 ≈ 0.81 and κ ≈ 0.79.
F1 = 2·IoU / (1 + IoU), so IoU 0.70 ≡ F1 0.82. Scores are **pooled** (confusion matrix summed over all chips).
Worked example: [`results/tables/t13_worked_example.md`](../results/tables/t13_worked_example.md).

![Confusion](../results/figures/confusion_test.png)

*Figure 17. Test confusion matrix (FULL seed 0).*

![Qualitative](../results/figures/qualitative.png)

*Figure 18. Radar, label, prediction, uncertainty on test and Bolivia chips.*

![Failures](../results/figures/failures.png)

*Figure 19. The worst chips: flooded vegetation and radar look-alikes.*

---

## 13. External tests

### 13.1 Unseen floods (shipped INT8 model, 30.72 km boxes, tiled)

![External floods](figures/fig12_external_floods.png)

*Figure 20. IoU against a Sentinel-2 MNDWI reference on clear pixels (approximate, favours the optical teacher).*

**Two checks, 17 floods, 16 with a score.** The first check (D27) had four scored floods. The second (D41, 26 Dec 2026)
adds twelve floods from 2021 to 2026, five of them from 2026. Their dates were fixed by data availability before any
model was run (one pair, Multan, had to be replaced; see below), and all twelve are reported. The teacher is Prithvi-EO-2.0-300M as published, fine-tuned on Sen1Floods11.

| Test data | Teacher IoU | Student IoU | Teacher F1 | Student F1 | Teacher P / R | Student P / R | Better |
|---|---|---|---|---|---|---|---|
| Sen1Floods11 test (90 chips) | 0.813 | 0.706 | 0.897 | 0.828 | 0.923 / 0.873 | 0.866 / 0.792 | teacher |
| Bolivia, unseen event (15 chips) | 0.677 | 0.688 | 0.808 | 0.815 | 0.959 / 0.697 | 0.783 / 0.850 | student |
| Porto Alegre / Guaiba, Brazil (2024-05-11) | 0.937 | 0.794 | 0.967 | 0.885 | 0.979 / 0.956 | 0.979 / 0.808 | teacher |
| Dadu / Johi, Sindh, Pakistan (2022-09-08) | 0.858 | 0.805 | 0.924 | 0.892 | 0.992 / 0.864 | 0.912 / 0.874 | teacher |
| Valencia / l'Horta Sud, Spain (2024-11-01) | 0.961 | 0.863 | 0.980 | 0.926 | 0.995 / 0.966 | 0.984 / 0.875 | teacher |
| Kherson / lower Dnipro, Ukraine (dam breach) (2023-06-13) | 0.528 | 0.847 | 0.691 | 0.917 | 0.996 / 0.529 | 0.906 / 0.928 | student |
| Sylhet / Sunamganj, Bangladesh (2022-06-18) | – | – | – | – | – / – | – / – | no score (cloud) |
| Evros / Maritsa, Greece and Turkey (2026-02-24) | 0.891 | 0.742 | 0.943 | 0.852 | 0.987 / 0.902 | 0.917 / 0.795 | teacher |
| Tejo / Santarem, Portugal (2026-02-02) | 0.397 | 0.396 | 0.568 | 0.567 | 0.988 / 0.399 | 0.845 / 0.426 | teacher |
| Lower Sinu, Cordoba, Colombia (2026-02-14) | 0.148 | 0.559 | 0.257 | 0.717 | 0.932 / 0.149 | 0.816 / 0.639 | student |
| Gharb plain / Sebou, Morocco (2026-02-14) | 0.877 | 0.753 | 0.934 | 0.859 | 0.995 / 0.881 | 0.980 / 0.764 | teacher |
| Lower Limpopo, Mozambique (2026-01-24) | 0.969 | 0.938 | 0.984 | 0.968 | 0.998 / 0.971 | 0.995 / 0.942 | teacher |
| Channel Country, Queensland, Australia (2025-04-04) | 0.993 | 0.116 | 0.996 | 0.208 | 0.996 / 0.996 | 0.887 / 0.118 | teacher |
| Thessaly (Storm Daniel), Greece (2023-09-12) | 0.926 | 0.441 | 0.962 | 0.612 | 0.967 / 0.957 | 0.988 / 0.443 | teacher |
| Emilia-Romagna, Italy (2023-05-23) | 0.716 | 0.617 | 0.834 | 0.763 | 0.993 / 0.720 | 0.906 / 0.659 | teacher |
| Forbes / Lachlan River, Australia (2022-11-19) | 0.873 | 0.451 | 0.932 | 0.622 | 0.984 / 0.886 | 0.979 / 0.456 | teacher |
| Lokoja, Niger-Benue confluence, Nigeria (2022-10-25) | 0.938 | 0.766 | 0.968 | 0.868 | 0.992 / 0.945 | 0.991 / 0.771 | teacher |
| Bentiu, South Sudan (2021-11-04) | 0.325 | 0.133 | 0.490 | 0.235 | 0.552 / 0.441 | 0.141 / 0.696 | teacher |
| Multan / Chenab, Pakistan (2025-09-14) | 0.798 | 0.710 | 0.887 | 0.831 | 0.965 / 0.821 | 0.899 / 0.772 | teacher |
| **Mean, first check, 2022-2024 (4)** | **0.821** | **0.827** | 0.891 | 0.905 | 0.990 / 0.829 | 0.945 / 0.871 | |
| **Mean, second check, 2021-2026 (12)** | **0.738** | **0.552** | 0.813 | 0.675 | 0.946 / 0.756 | 0.862 / 0.624 | |
| **Mean, all floods (16)** | **0.758** | **0.621** | 0.832 | 0.733 | 0.957 / 0.774 | 0.883 / 0.685 | teacher at 14 of 16 |

P / R = precision / recall. F1 = 2 IoU / (1 + IoU). The radar threshold (VV < −18 dB) reaches 0.447 on the same 16 floods.

- **The first check was too kind.** On four floods the student (0.827) looked level with the teacher (0.821). On the
  twelve new ones it reaches **0.552 against 0.738**. Over all 16 it is 0.621 against 0.758, and the teacher is better at 14 of 16
  (p = 0.025). The earlier sentence "level with the teacher on new floods" is withdrawn.
- **The student still beats a simple radar threshold** at 15 of 16 floods (0.621 against 0.447, p = 0.002).
- **The student mostly misses water; it rarely invents it** (precision 0.862, recall 0.624 on the new floods). Water that
  is rough from wind, shallow or under plants is not dark to radar (Channel Country, Thessaly, Forbes).
- **Where the student wins:** Kherson (turbid water that the teacher misses) and Lower Sinu, Colombia (hazy, broken cloud).
- **The reference is weak at two sites.** At Tejo it counts cloud shadow as water and most of the flood is under cloud; at
  Bentiu it misses flooding under plants, so both models score low there. They stay in the average.
- At Multan the first image pair had radar and optical data on opposite halves of the box, so the next valid pair was used.

**Did learning from the teacher help on each flood?** Without → with the teacher, same number of training steps, mean of
3 seeds; in brackets the gain in IoU points and how many of the 3 seeds improved.

| Test data | 1× steps, 1,000 weak chips | 4× steps, 1,000 weak chips | 4× steps, 3,993 weak chips |
|---|---|---|---|
| Sen1Floods11 test | 0.668 → 0.679 (**+1.0**, 2/3) | 0.681 → 0.685 (**+0.4**, 3/3) | 0.681 → 0.701 (**+2.0**, 3/3) |
| Bolivia | 0.656 → 0.681 (**+2.4**, 2/3) | 0.636 → 0.693 (**+5.7**, 2/3) | 0.636 → 0.664 (**+2.8**, 2/3) |
| Porto Alegre / Guaiba 2024 | 0.807 → 0.812 (**+0.6**, 2/3) | 0.769 → 0.807 (**+3.7**, 3/3) | 0.769 → 0.788 (**+1.9**, 3/3) |
| Dadu / Johi 2022 | 0.806 → 0.847 (**+4.1**, 3/3) | 0.754 → 0.833 (**+7.9**, 3/3) | 0.754 → 0.819 (**+6.5**, 3/3) |
| Valencia / l'Horta Sud 2024 | 0.874 → 0.873 (**-0.1**, 2/3) | 0.874 → 0.860 (**-1.3**, 0/3) | 0.874 → 0.858 (**-1.6**, 0/3) |
| Kherson / lower Dnipro 2023 | 0.809 → 0.822 (**+1.3**, 2/3) | 0.757 → 0.820 (**+6.2**, 3/3) | 0.757 → 0.837 (**+7.9**, 3/3) |
| Evros / Maritsa 2026 | 0.734 → 0.751 (**+1.7**, 3/3) | 0.683 → 0.748 (**+6.5**, 3/3) | 0.683 → 0.722 (**+3.9**, 3/3) |
| Tejo / Santarem 2026 | 0.388 → 0.382 (**-0.6**, 1/3) | 0.376 → 0.372 (**-0.4**, 2/3) | 0.376 → 0.341 (**-3.5**, 0/3) |
| Lower Sinu 2026 | 0.562 → 0.556 (**-0.6**, 1/3) | 0.531 → 0.550 (**+1.9**, 3/3) | 0.531 → 0.543 (**+1.2**, 3/3) |
| Gharb plain / Sebou 2026 | 0.791 → 0.797 (**+0.6**, 2/3) | 0.758 → 0.791 (**+3.3**, 3/3) | 0.758 → 0.718 (**-4.0**, 1/3) |
| Lower Limpopo 2026 | 0.945 → 0.955 (**+1.0**, 3/3) | 0.928 → 0.948 (**+2.0**, 3/3) | 0.928 → 0.944 (**+1.6**, 3/3) |
| Multan / Chenab 2025 | 0.775 → 0.759 (**-1.6**, 1/3) | 0.671 → 0.785 (**+11.4**, 3/3) | 0.671 → 0.757 (**+8.6**, 3/3) |
| Channel Country 2025 | 0.723 → 0.669 (**-5.4**, 1/3) | 0.583 → 0.681 (**+9.8**, 2/3) | 0.583 → 0.448 (**-13.5**, 2/3) |
| Thessaly 2023 | 0.444 → 0.451 (**+0.7**, 2/3) | 0.444 → 0.427 (**-1.7**, 1/3) | 0.444 → 0.411 (**-3.3**, 0/3) |
| Emilia-Romagna 2023 | 0.619 → 0.642 (**+2.3**, 3/3) | 0.554 → 0.628 (**+7.4**, 3/3) | 0.554 → 0.566 (**+1.2**, 2/3) |
| Forbes / Lachlan River 2022 | 0.479 → 0.484 (**+0.5**, 2/3) | 0.446 → 0.499 (**+5.3**, 2/3) | 0.446 → 0.396 (**-5.0**, 1/3) |
| Lokoja 2022 | 0.837 → 0.886 (**+4.9**, 2/3) | 0.775 → 0.855 (**+8.0**, 3/3) | 0.775 → 0.833 (**+5.8**, 2/3) |
| Bentiu 2021 | 0.142 → 0.126 (**-1.6**, 1/3) | 0.124 → 0.116 (**-0.8**, 1/3) | 0.124 → 0.141 (**+1.8**, 3/3) |

| Question (16 floods, each the mean of 3 seeds) | Mean IoU from → to | Mean gain | Floods better | p (Wilcoxon, Holm-corrected) |
|---|---|---|---|---|
| Teacher, normal training length | 0.671 → 0.676 | +0.5 | 10 / 16 | 0.60 (no difference shown) |
| **Teacher, 4× longer training** | 0.627 → 0.670 | **+4.3** | 12 / 16 | **0.005** |
| Teacher, 4× longer training, 3,993 chips | 0.627 → 0.633 | +0.6 | 10 / 16 | 0.60 (no difference shown) |
| 4× longer training, no teacher | 0.671 → 0.627 | **−4.4** | 0 / 16 | **0.0002** |
| 4× longer training, with teacher | 0.676 → 0.670 | −0.6 | 3 / 16 | 0.35 (no difference shown) |
| Shipped recipe (3,993 chips, 8×) instead of the simple one (`FULL`) | 0.676 → 0.619 | **−5.7** | 2 / 16 | **0.0008** |

- **The teacher helps, but not in all cases.** With long training it adds 4.3 points and helps at 12 of 16 floods. It
  works as a guard: longer training alone makes the student worse on new floods (at all 16), and the teacher prevents that.
- **At the normal training length there is no clear gain on new floods** (+0.5). The best students with and without the
  teacher are almost equal there (0.676 and 0.671).
- **The shipped model is not the best one on new floods.** It was chosen by its Sen1Floods11 validation score (D37), and
  that choice did not carry over: the simpler `FULL` recipe is 5.7 points better, mostly because of Channel Country
  (0.669 against 0.223). On the benchmark the order is the other way round (test 0.679 against 0.701, 3-seed means).

**Uncertainty on a new radar source.** The app marks a pixel unsure when the averaged answer is less than 80 % confident (D38). On sample chips of
these RTC γ⁰ scenes that is 28 % of the area for Kherson, 14 % for Porto Alegre and 4 % for Sindh; on the Sen1Floods11
sample chips it is 1–14 %. The old app model was surer of itself here (with the stricter pre-D38 limit, normalised
entropy above 0.5: Kherson 14 → 51 %, Porto Alegre 5 → 36 %).

![Valencia](../results/figures/external_valencia_2024.png)

*Figure 21. Valencia, Nov 2024: flood-day radar, normal-day radar, map, new flooding (orange), reference.*

### 13.2 Look-alikes (no flood present)

| Site (30.72 km box) | Challenge | Student false alarm (% of dry land) | VV threshold false alarm | Uncertainty on false alarms / on dry land | False alarms flagged uncertain |
|---|---|---|---|---|---|
| Grand Erg Oriental, Algeria | dry sand dunes | **95.7 %** | 83.6 % | 0.51 / 0.52 | 15 % |
| Taklamakan, China | dry sand dunes | **100 %** | 95.7 % | 0.15 / 0.15 | 0 % |
| Aletsch, Swiss Alps | melting snow, glacier | 18.1 % | 16.7 % | 0.63 / 0.33 | 40 % |
| Khumbu / Everest, Nepal | steep terrain, radar shadow | 2.9 % | 3.2 % | 0.71 / 0.18 | 52 % |
| New Delhi, India | dense city, dry season | 0.6 % | 0.6 % | 0.78 / 0.15 | 67 % |

(`results/tables/t11_stress.csv`; false alarm = water predicted where JRC says never water.) "Flagged" means
less than 80 % confident. The uncertainty map catches 40–67 % of the false alarms on snow, mountains and the city, but
only 15 % and 0 % on the two dune fields: there the model is wrong *and* mostly sure.

Dry sand and wet snow scatter radar like calm water; Sen1Floods11 has neither. The app warns when more than 50 % of
a scene is water and no normal-day image was given. A variant trained with 42 desert / snow negatives and 28
same-source water chips (`FULL_NEGJRC`) cuts dune false alarms to ≤ 0.7 % but loses 1–8 IoU points on real floods,
so it is offered as an option, not shipped (D32).

**With a clear photo** (second app version) the dunes fall to 0 % and Delhi to 0.1 %; snow stays a problem (Khumbu 10 %, Aletsch
21 %), so the app does not trust the photo on snow (D47).

![Stress tests](../results/figures/stress_tests.png)

*Figure 22. Stress sites: radar and false water.*

---

## 14. The app

```
online                        → https://huggingface.co/spaces/AdithyaSNair/sar-flood-mapper   (D48)
python app/demo.py            → http://127.0.0.1:7860        (Gradio 6.34, CPU only)
python app/cli.py radar.tif --optical photo.tif --out out/    (radar + photo)
python app/cli.py scene.tif --out out/                        (any size, 512 tiles, 64 px overlap, ramp blending)
docker build -t sar-flood-mapper . && docker run -p 7860:7860 sar-flood-mapper
```

| Tab | What it does |
|---|---|
| Examples | Gallery of 15 cases. 3 new floods with radar and a satellite photo, 5 radar-only floods with a normal-day image (new flooding in orange), 5 Sen1Floods11 chips with the experts' map and agreement score, 2 known failures (Sahara dunes, Alpine snow). Slider: radar ◄► map. |
| Your image | Upload a 2-band VV/VH dB GeoTIFF, 512 × 512, ≤ 20 MB, optional Sentinel-2 photo (7 bands on the same pixels) and optional normal-day image. Batch mode: up to 20 chips → zip with GeoTIFFs + `summary.csv`. Large-scene mode for local use. |
| Accuracy | Scores from `card.json` and `case_studies.json`, failure cases. |
| About | Method, Earth Engine and Planetary Computer recipes for your own input. |

Controls (they redraw the map at once, without running the network again): what to compare the map with (radar image,
satellite photo, normal day, experts' map, chance of water, uncertainty), the water threshold (0.1–0.9, default 0.5) and the confidence
below which a pixel is painted purple (0.55–0.95, default 0.80). The network runs 20 MC-dropout samples. Outputs: result cards (water km², new flooding km², agreement, confidence, look-alike warning), water /
probability / uncertainty GeoTIFFs with the input's georeference, PNG, JSON report. Colours are Okabe-Ito
(colour-blind safe): water blue, new flooding orange, water gone yellow, unsure purple, no data grey.

**Safety by design** ([`SECURITY.md`](SECURITY.md)): extension, size, band-count, dtype, shape and unit (dB, not linear power) checks before any
processing; files read as raster data only; uploads deleted after use; queue with a concurrency limit; model loaded
from local files only; the disclaimer on every page and report.

| Example | Example | Example |
|---|---|---|
| ![](../demo/gallery/new_valencia_2024_flood.png) | ![](../demo/gallery/USA_430764_S1Hand.png) | ![](../demo/gallery/stress_sahara_dunes.png) |
| Valencia 2024 (radar model never trained on it) | Sen1Floods11 test chip | Known failure: dunes |

---

## 15. Code map

![Code layout](figures/fig05_code_layout.png)

*Figure 23. Repository layout.*

| Module (`src/floodkd/`) | Responsibility |
|---|---|
| `io.py` | read chips, splits, events; GeoTIFF helpers |
| `transforms.py` | channel encoding, clipping, z-score, jitter, joint flips / rotations / crops |
| `dataset.py` | hand and weak datasets kept in RAM (float16 / uint8), reliability weight, 50/50 mixed batches |
| `models.py` | U-Net / SegFormer builders, dropout head |
| `losses.py` | Dice, Focal, weighted KD |
| `train_loop.py` | AMP loop, warm-up + cosine, early stopping, `steps_mult` |
| `metrics.py`, `evaluation.py` | pooled confusion, IoU / F1 / κ / ECE, bootstrap, per-chip IoU |
| `uncertainty.py` | temperature fit, exact one-pass MC-dropout |
| `cloud.py`, `speckle.py`, `semi.py`, `ensemble.py` | cloud calibration, Lee filter, mean-teacher, ensembles / TTA (follow-ups) |
| `viz.py`, `utils.py` | figures, config inheritance, seeding |

| Scripts | Stage |
|---|---|
| `00`–`05` | download, verify, EDA, stats, weak selection, cache |
| `06`–`08` | teacher sanity, teacher inference, cloud check |
| `09`–`11`, `run_matrix.py`, `sweep_kd.py` | training, evaluation, calibration, run queue, KD sweep |
| `12`–`14b`, `25` | ONNX export, INT8, benchmark, architecture latency, precision study |
| `15`, `16`, `23` | Otsu, TerraMind and SAR-teacher baselines |
| `17`, `18`, `20`, `30`, `32` | tables, figures, README / MODEL_CARD update, final report, these doc figures |
| `19`, `31` | package the app, build `demo/` |
| `21`, `_notebook_text.py` | build the Colab / Kaggle notebook |
| `33` | teacher against student, flood by flood |
| `34`, `35` | radar + photo: flood chips, cross-validation, final test, no-flood sites |
| `22`, `24`, `26`–`29` | test-time boosting, unseen floods, aux layers, stress tests, negatives, external scoring |

Tests: 60 unit tests (`tests/`): leakage, losses, metrics, transforms, model shapes, ONNX parity, tiling, UI
validation, photo used only where clear, MC-dropout exactness.

---

## 16. Reproduce

```powershell
python -m venv .venv;  .venv\Scripts\pip install -r requirements-main.txt
python -m venv .venv-teacher;  .venv-teacher\Scripts\pip install -r requirements-teacher.txt
.venv\Scripts\python -m pytest -q                                   # 60 tests
.venv\Scripts\python scripts\00_download.py                         # Sen1Floods11 (public bucket)
# data → teacher → training → evaluation, as in README.md §Pipeline, or:
.venv\Scripts\python scripts\run_matrix.py --runs FULL_WEAK4K_S8 --seeds 0 --eval
.venv\Scripts\python scripts\12_export_onnx.py --run FULL_WEAK4K_S8_seed0
.venv\Scripts\python scripts\13_quantize_int8.py
# second app version (radar + photo): OPTICAL seeds, then export FULL_seed0 and OPTICAL_seed0 into models\app_radar and models\app_optical
.venv\Scripts\python scripts\34_flood_chips.py
.venv\Scripts\python scripts\run_matrix.py --runs OPTICAL --seeds 0 1 2 --eval
.venv\Scripts\python scripts\12_export_onnx.py --run OPTICAL_seed0 --out models\app_optical
.venv\Scripts\python scripts\19_package_app.py
.venv\Scripts\python app\demo.py
```

`notebooks/FloodKD_Walkthrough.ipynb` explains the project step by step on this computer: data, teacher, loss, a short
training demo, a fresh evaluation of the shipped model, calibration, INT8, an unseen flood and the failure cases. Its
outputs are saved in the file.

The notebook `notebooks/FloodKD_Colab_Kaggle.ipynb` runs the same pipeline at three levels: `smoke` (minutes, 2
epochs), `quick` (one seed) and `paper` (3 seeds, every study, the D37 shipped run).

---

## 17. Limitations

- **Radar physics.** Dunes, wet snow, tarmac and radar shadow look like water; flooded vegetation and flooded
  streets (double bounce) look like land. Nothing reached 0.75 test IoU with radar alone on Sen1Floods11,
  and on 18 new floods radar alone averages 0.467. The 0.788 of radar + photo needs a clear sky.
- **Small evaluation sets.** Bolivia is 15 chips of one event; a few points are within seed noise.
- **Test and Bolivia were seen** before the follow-up studies (D22–D37); those numbers are reported apart and never
  used for a choice.
- **Approximate external reference.** Unseen floods are scored against an optical water index, not experts; radar
  is RTC γ⁰ converted with one fixed factor.
- Full list: [`ISSUES.md`](ISSUES.md). Model card: [`MODEL_CARD.md`](MODEL_CARD.md). Data card:
  [`DATA_CARD.md`](DATA_CARD.md).

## 18. Glossary

| Term | Meaning |
|---|---|
| SAR, VV, VH | synthetic aperture radar; vertical-send / vertical-receive and vertical-send / horizontal-receive backscatter |
| σ⁰, γ⁰, dB | backscatter normalised by ground or by terrain-flattened area; 10·log10 of it |
| KD | knowledge distillation: the student learns from the teacher's soft outputs |
| IoU, F1, κ, ECE | overlap, harmonic mean of precision and recall, chance-corrected agreement, calibration error |
| MC-dropout | keeping dropout on at inference; the spread of samples measures uncertainty |
| QDQ, INT8 | ONNX quantise / dequantise format; 8-bit integer weights and activations |
| Seed, family | random seed of one run; a family is one recipe trained with seeds 0, 1, 2 |

## 19. Credits

Sen1Floods11 (Bonafilia, Tellman, Anderson, Issenberg, CVPR-W 2020, CC BY 4.0). Prithvi-EO-2.0 (IBM / NASA,
Apache-2.0). TerraMind (IBM / ESA). Microsoft Planetary Computer (Sentinel-1 RTC, Sentinel-2 L2A, JRC GSW,
Copernicus DEM). Contains modified Copernicus Sentinel data. Code: MIT.
