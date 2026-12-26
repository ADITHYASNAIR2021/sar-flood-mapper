# Final results report

**Distilling an optical foundation model into a calibrated INT8 SAR flood segmenter**

> Research prototype. Not for operational flood decisions.

Every number in this report comes from a logged run (`runs/*/final_metrics.json`) or a results table
(`results/tables/*.csv`). Nothing is copied from papers or estimated. To regenerate the roll-up tables, run
`python scripts/30_final_report.py`. Every change of plan is logged in [`DEVIATIONS.md`](DEVIATIONS.md) (D1–D47), and
every known problem in [`ISSUES.md`](ISSUES.md).

---

> **Two versions.** "Shipped model" in §1–§13.3 means the first app model (`FULL_WEAK4K_S8_seed0`, radar only, D37). The
> app now uses a radar model **and** a photo model; its results are in [§13.4](#134-second-version-of-the-app-radar--satellite-photo-d43d47).

## 1. Results in one screen

| Question | Answer (water IoU unless stated) | Source |
|---|---|---|
| **How good is the app now on new floods** (18 floods never used before, scored once)? | **Radar + photo 0.788** (95.5 % of pixels correct, 14 of 18 floods above 0.75); radar only 0.467; teacher 0.725. The reference comes from the same photo and favours it. | `t20`, §13.4 |
| And against expert labels? | Radar + photo **0.828** test, **0.768** Bolivia; radar only 0.701 / 0.712; teacher 0.813 / 0.677 | `card.json`, §13.4 |
| How good is the **teacher** (optical, Prithvi-EO-2.0-300M)? | **0.813** test, 0.677 Bolivia (F1 0.897, pixel accuracy 97.5 %). It needs a cloud-free optical image. | `runs/TEACHER_S2` |
| How good is the **student** (radar only, 6.7 M parameters, 3 seeds)? | **0.725 ± 0.001** validation, **0.679 ± 0.013** test, **0.681 ± 0.028** Bolivia (F1 0.808, pixel accuracy 95.5 %) | `t13_families.csv` |
| How good is the **shipped app model** (`FULL_WEAK4K_S8_seed0`, INT8 ONNX, 6.9 MB, D37)? | **0.731** validation, **0.706** test, **0.688** Bolivia (F1 0.828 / 0.815, ECE 1.3 % / 3.0 %) | `t10_precision.csv`, `app/model/card.json` |
| Student vs teacher | Student test IoU is **83 %** of the teacher's (shipped INT8 model: 87 %). On Bolivia the student matches the teacher (0.681 vs 0.677). | §5 |
| Does distillation help? | Yes, a little with all labels (+1.0 test, +2.4 Bolivia, not significant), and a lot with few labels (**+9.7 Bolivia at 25 % labels**, p = 0.011). Follow-up D36: with 4× more training steps the all-label gain becomes significant (**+1.9 / +2.5 chip-IoU points on test, p = 0.0015 / 0.0002**), while longer training without the teacher gains nothing (p = 0.21). | `t7`, `t8_paired`, `t14_budget` |
| Unseen floods from the web (2021–2026, 16 events with an optical reference) | Teacher **0.758** mean IoU, shipped student **0.621**, simple radar threshold 0.447. The first four floods alone gave 0.821 / 0.827, which was too optimistic. | `t15`, §13.1 |
| Does distillation help on those floods? | With 4× longer training yes: **+4.3 points, 12 of 16 floods, p = 0.005**. At the normal length no clear gain (+0.5). | `t16`, `t17`, §13.1 |
| Places the dataset lacks (deserts, snow, mountains, city) | Shipped model: **dunes mapped as water (95.7–100 %)**, wet snow 18.1 %, mountains 2.9 %, Delhi 0.6 % false alarm. The look-alike-trained variant fixes deserts and snow (≤ 1.9 %) but loses 1–8 IoU points on real floods. | `t11`, `t12` |
| 256 × 256 crops vs whole 512 × 512 chips for training | 256 crops are better on validation: 0.726 vs 0.710 (KD) and 0.714 vs 0.697 (no KD) | §7 |
| INT8 vs FP32 / FP16 / INT16 / FP8 | INT8 is the smallest and fastest model and is as accurate as the others (within seed noise). Simulated FP8 E5M2 loses 1.7 validation points. | §11 |
| Can it reach 75 % IoU? | Not on Sen1Floods11 with radar only. The best validation IoU of any recipe is 0.735 (3-seed ensemble); best single-model recipe 0.731 (D36, 0.701 test). By **F1 / Dice** the student is at **81–82 %**, by pixel accuracy at **95.5 %**, but on 16 new floods it averages only 62 % IoU. With a clear satellite photo beside the radar image it can: 0.788 on 18 new floods. | §12, §13.4 |

---

## 2. What was built

```
            TRAINING (GPU)                                                   DEPLOYMENT (CPU)
 Sentinel-2 optical ──► Prithvi-EO-2.0-300M teacher ──► soft water map p_t ┐
 (13 bands, needs clear sky)   (frozen, fine-tuned on Sen1Floods11)        │  KD loss (weighted, τ = 2)
                                                                           ▼
 Sentinel-1 radar ────► MobileNetV3-Large U-Net student (6.7 M) ◄── hand labels (Dice + Focal)
 (VV, VH dB; 256×256 random crops)            │
                                              ├─► temperature scaling (T ≈ 1.04) ─► calibrated probability
                                              ├─► MC-dropout (20 samples, one pass) ─► uncertainty map
                                              └─► ONNX ─► INT8 (percentile 99.9) ─► 6.9 MB, ~150 ms / 512² chip, 1 CPU core
```

| Part | What it is |
|---|---|
| Teacher | Prithvi-EO-2.0-300M (IBM / NASA, Apache-2.0), fine-tuned Sen1Floods11 checkpoint, run once offline on Sentinel-2 to make soft labels. Not needed at inference. |
| Student | U-Net with a MobileNetV3-Large encoder (`tu-mobilenetv3_large_100`, ImageNet init), dropout 0.1 before a 3 × 3 convolution head (16 → 1 channel, 145 weights), 6,685,825 parameters. |
| Input | Sentinel-1 VV and VH backscatter in dB → 3 channels VV, VH, VV − VH; normalised with train-only statistics; ±1 dB random jitter while training. |
| Training data | 252 hand-labelled chips (supervised) + 1,000 leakage-filtered weak chips with teacher soft labels (distillation). |
| Training crops | **Random 256 × 256 crops** of the 512 × 512 chips, batch 16, AdamW (encoder 3e-4, decoder 1e-3), 3 warm-up epochs then cosine to 1e-6, ≤ 80 epochs, early stop after 15 epochs without validation gain, mixed precision. |
| Evaluation | Whole 512 × 512 chips, threshold 0.5, pixels with label −1 or no radar excluded. |
| Outputs | Water mask, calibrated probability, MC-dropout uncertainty, GeoTIFF + PNG + JSON report. |

The five switchable features (the ablations in §9 remove one at a time):

| Feature | Meaning |
|---|---|
| F1 | SAR-aware input: VV, VH, VV − VH and ±1 dB jitter (off: raw VV, VH only) |
| F2 | ImageNet-initialised encoder (off: random initialisation) |
| F3 | Distillation from the teacher with pixel weights w = c_t^γ · (1 − cloud) · valid_S2 (`uniform`: w = 1; off: no distillation = `NO_F3`) |
| F4 | Dice + Focal loss (off: plain BCE) |
| F5 | Dropout + temperature scaling + MC-dropout uncertainty (off: none) |

---

## 3. Data

### 3.1 Sen1Floods11 (train / tune / test)

| Split | Chips (512 × 512, 10 m) | Labelled pixels | Water % | Radar NaN % | Label no-data % | Flood events | Used for |
|---|---|---|---|---|---|---|---|
| train | 252 | 57.3 M | 9.5 | 2.0 | 13.3 | 10 | training (supervised) |
| valid | 89 | 20.3 M | 11.0 | 0.9 | 13.0 | 10 | **every** choice: epochs, λ / γ / τ, temperature, model selection |
| test | 90 | 20.5 M | 12.5 | 2.4 | 13.0 | 10 | final score only |
| Bolivia | 15 | 2.9 M | 15.9 | 10.3 | 27.1 | 1 (held out) | final score, unseen event |
| weak (selected) | 1,000 (of a 3,993-chip leakage-safe pool) | none (teacher soft labels) | – | – | – | 11 | distillation |

Leakage control: weak chips whose footprint overlaps any valid / test / Bolivia chip are removed, and Bolivia is
excluded from every training source (`tests/test_leakage.py`).

### 3.2 External data (never used for training, except where §13.4 says so)

| Set | What | Source | Size |
|---|---|---|---|
| Unseen floods, first set | 17 events × (flood-date radar, normal-date radar from the same orbit, optical reference), each a fixed 30.72 km × 30.72 km box at 10 m (3,072² px) | Microsoft Planetary Computer: `sentinel-1-rtc`, `sentinel-2-l2a` | `data/external/<event>/` |
| New floods, final test | 18 other events of 2022–2025, same boxes and sources plus a Sentinel-2 photo; never used for training or any choice (§13.4) | as above | `data/external/<event>/` |
| Stress sites | 5 no-flood boxes, same size: Grand Erg Oriental dunes (Algeria), Taklamakan dunes (China), Khumbu glaciers (Nepal), Aletsch wet snow (Switzerland), New Delhi (India) | `sentinel-1-rtc`, JRC Global Surface Water occurrence | `data/external/stress/` |
| Hard negatives | 42 chips over 7 other sand deserts and 4 snow ranges, label "no water" | `sentinel-1-rtc` | `data/processed/neg/NEG_*` |
| Same-source water | 28 chips of coasts and lakes, labelled from JRC occurrence (≥ 90 % water, < 5 % land, else ignored) | `sentinel-1-rtc` + `jrc-gsw` | `data/processed/neg/JRC_*` |
| Static layers | JRC occurrence, height above the local low ground, slope for all 4,439 chips | `jrc-gsw`, `cop-dem-glo-30` | `data/aux_static/` |

Planetary Computer radar is terrain-flattened γ⁰, while Sen1Floods11 is σ⁰. It is converted with one fixed factor,
`dB = 10·log10(γ⁰ · cos 37°)` (≈ −0.97 dB), which is inside the ±1 dB jitter used in training and was not tuned on any
result. The optical reference is **MNDWI > 0 on pixels that the Sentinel-2 scene classification marks clear**
(MNDWI = (green − SWIR1) / (green + SWIR1)). This is an approximate reference, not expert labels.

| Event | Flood radar | Normal radar | Optical reference | Clear pixels |
|---|---|---|---|---|
| Porto Alegre / Guaíba, Brazil (river plain + city) | 2024-05-11 | 2025-05-12 | 2024-05-08 | 87.1 % |
| Dadu / Johi, Sindh, Pakistan (arid plain) | 2022-09-08 | 2023-09-15 | 2022-09-08 | 99.8 % |
| Valencia / l'Horta Sud, Spain (city + farmland) | 2024-11-01 | 2023-10-26 | 2024-10-31 | 38.3 % |
| Kherson / lower Dnipro, Ukraine (Kakhovka dam breach) | 2023-06-13 | 2023-06-01 | 2023-06-13 | 30.7 % |
| Sylhet / Sunamganj, Bangladesh (monsoon wetland) | 2022-06-18 | 2023-06-25 | none (all cloud) | – |

---

## 4. Metrics and their maths

### 4.1 Definitions

Every pixel with a valid label and radar value falls into one cell of the confusion matrix (TP: water called water,
FP: land called water, FN: water called land, TN: land called land). With N = TP + FP + FN + TN:

| Metric | Formula | Meaning |
|---|---|---|
| **Water IoU** (main metric, spec §12) | TP / (TP + FP + FN) | overlap of predicted and true water; ignores the easy land pixels |
| Land IoU, mIoU | TN / (TN + FP + FN); (water IoU + land IoU) / 2 | |
| Precision | TP / (TP + FP) | of the pixels called water, the share that is water |
| Recall | TP / (TP + FN) | of the real water, the share that was found |
| F1 = Dice | 2PR / (P + R) = 2·IoU / (1 + IoU) | |
| Overall (pixel) accuracy | (TP + TN) / N | inflated by the ~89 % land pixels |
| Cohen's κ | (OA − p_e) / (1 − p_e), p_e = [(TP+FP)(TP+FN) + (FN+TN)(FP+TN)] / N² | accuracy corrected for chance |
| ECE (15 bins) | Σ_b (n_b / N) · \|acc_b − conf_b\| | calibration error of the probabilities |
| Uncertainty | H(p̄) = −p̄ ln p̄ − (1 − p̄) ln(1 − p̄), p̄ = mean of 20 MC-dropout samples (0 to ln 2 ≈ 0.69 nats) | |

The scores are **pooled**: the confusion matrix is summed over all chips of a split before dividing. Per-chip IoU
(averaged over chips) is much lower (e.g. 0.49 on validation) because many chips hold only a few water pixels.
Three-seed results are reported as **mean ± sample standard deviation** over seeds 0, 1 and 2. Paired comparisons
use a **Wilcoxon signed-rank test on per-chip IoU** (averaged over seeds); 95 % confidence intervals come from a
1,000-sample chip-level bootstrap.

### 4.2 Why the "accuracy" looks like 60–70 %

The same predictions give very different numbers depending on the metric. For the main KD family (`FULL`, 3 seeds) on the test split:

| Metric | FULL (3 seeds, test) |
|---|---|
| Overall pixel accuracy | **95.5 %** |
| Land IoU | 95.2 % (seed 0) |
| F1 / Dice | **80.8 %** |
| Cohen's κ | 78.3 % |
| Water IoU (reported) | **67.9 %** |

IoU is the strictest of these: one wrong pixel costs IoU more than F1, because F1 = 2·IoU / (1 + IoU). A water IoU of
0.70 is the same model quality as an F1 of 0.82.

### 4.3 Worked example on a real confusion matrix

Worked example: shipped run, `FULL_WEAK4K_S8_seed0` (PyTorch FP32 checkpoint), Sen1Floods11 **test** split, all 90 chips pooled (pixels with label −1 or no radar are excluded).

| | label water | label land |
|---|---|---|
| **predicted water** | TP = 2,020,056 | FP = 364,007 |
| **predicted land** | FN = 494,952 | TN = 17,564,944 |

N = TP + FP + FN + TN = 20,443,959 labelled pixels

- Water IoU = TP / (TP + FP + FN) = 2,020,056 / 2,879,015 = **0.7016**
- Land IoU = TN / (TN + FP + FN) = 17,564,944 / 18,423,903 = 0.9534
- mIoU = (water IoU + land IoU) / 2 = 0.8275
- Precision = TP / (TP + FP) = 0.8473  (of the pixels called water, this share is water)
- Recall = TP / (TP + FN) = 0.8032  (of the real water, this share was found)
- F1 (= Dice) = 2·P·R / (P + R) = 0.8247  (also = 2·IoU / (1 + IoU) = 0.8247)
- Overall accuracy = (TP + TN) / N = 0.9580
- Chance agreement p_e = [(TP+FP)(TP+FN) + (FN+TN)(FP+TN)] / N² = 0.7891
- Cohen's κ = (OA − p_e) / (1 − p_e) = 0.8008

The same calculation for every run and split is in `results/tables/t13_all_runs.csv`.

### 4.4 Training objective

For hand-labelled pixels (mask m_h) and weak pixels with teacher probability p_t (mask m_t):

```
L = L_sup + λ · L_KD                                     λ = 2
L_sup = Dice(σ(z), y; m_h) + Focal(z, y; α = 0.75, γ_f = 2; m_h)
L_KD  = τ² · Σ w · m_t · KL( q_t ‖ σ(z / τ) ) / Σ w · m_t        τ = 2
q_t   = σ( logit(p_t) / τ )       (teacher softened at the same temperature)
w     = c_t^γ · (1 − cloud) · valid_S2,   c_t = |2 p_t − 1|,   γ = 1
```

λ, γ and τ were chosen one at a time on validation seed 0 (`results/tables/sweep_kd.csv`) and then frozen.

### 4.5 Calibration and uncertainty

The temperature T is fitted on validation by minimising the negative log-likelihood of σ(z / T). The MC-dropout head
is linear after the dropout layer, so 20 samples cost one network pass plus 20 channel-weighted sums. This was proved
equal to 20 full passes in `tests/test_uncertainty.py`.

### 4.6 How much of the teacher's lead does distillation recover?

```
gap closed = (IoU_student − IoU_noKD) / (IoU_teacher − IoU_noKD)
test:    (0.6786 − 0.6682) / (0.8135 − 0.6682) = 7.1 %
student / teacher = 0.6786 / 0.8135 = 83.4 %   (shipped INT8: 0.7059 / 0.8135 = 86.8 %)
```

The teacher's lead comes mostly from **seeing optical colour**, which radar cannot provide. That is why most of the
gap stays, and why the student's value is that it works under clouds and at night, where the teacher cannot run.

---

## 5. Teacher accuracy

| Model | Input | Test IoU | Test F1 | Test precision / recall | Test OA | Test κ | Bolivia IoU |
|---|---|---|---|---|---|---|---|
| **Prithvi-EO-2.0-300M teacher** | Sentinel-2 (13 bands) | **0.8135** | 0.897 | 0.923 / 0.873 | 0.975 | 0.883 | 0.6772 |
| Student FULL (3 seeds) | Sentinel-1 (2 bands) | 0.6786 ± 0.0130 | 0.808 | 0.846 / 0.775 | 0.955 | 0.783 | 0.6805 ± 0.0282 |
| Shipped INT8 student (D37) | Sentinel-1 | 0.7059 | 0.828 | – | – | – | 0.6881 |

The teacher sanity check (spec M3: test IoU ≥ 0.75) passed at 0.817 with the stand-alone check script
(`06_teacher_sanity.py`). The shared evaluator gives 0.8135. On Bolivia (more clouds and haze, one event) the teacher
drops to 0.677 and the radar student equals or beats it.

**On new floods the teacher is clearly better:** 0.758 against 0.621 mean IoU over 16 floods from 2021 to 2026, and it wins at 14
of them. The student wins at Kherson and at Lower Sinu, and it can map floods under full cloud (Sylhet), where the teacher
cannot run. The full table is in section 13.1.

---

## 6. Student accuracy

### 6.1 Main families (3 seeds each, 256 × 256 crop training, evaluated on whole 512 × 512 chips)

| Model | Params | Valid IoU | Test IoU | Bolivia IoU | Test F1 | Test ECE (calibrated) |
|---|---|---|---|---|---|---|
| Student, no KD (`NO_F3`) | 6.7 M | 0.702 ± 0.012 | 0.668 ± 0.011 | 0.656 ± 0.015 | 0.801 | 1.91 % |
| **Student + optical KD (`FULL`)** | 6.7 M | **0.725 ± 0.001** | **0.679 ± 0.013** | **0.681 ± 0.028** | 0.808 | 1.59 % |
| ResNet-34 student + KD (`FULL_R34`) | 24.4 M | 0.682 ± 0.011 | 0.691 ± 0.007 | 0.691 ± 0.043 | 0.817 | 1.41 % |

`FULL` has the best and most stable validation score (std 0.001), so it was selected. Model selection uses validation
only (spec §12).

### 6.2 The shipped model (`FULL_WEAK4K_S8_seed0`, scored through the app code; D37)

| Format | Size | Valid IoU | Test IoU | Bolivia IoU | Test ECE | 1-core latency per 512² chip |
|---|---|---|---|---|---|---|
| PyTorch FP32 checkpoint | 25.6 MB | 0.7321 | 0.7016 | 0.6757 | 1.91 % (raw) | – |
| ONNX FP32 (T = 1.077 folded) | 25.5 MB | 0.7320 | 0.7017 | 0.6761 | 1.44 % | 236–239 ms |
| **ONNX INT8 (shipped)** | **6.9 MB** | **0.7307** | **0.7059** | **0.6881** | **1.27 %** | **145–150 ms** |

**How it was chosen (validation only).** The five single runs with the highest FP32 validation IoU were exported and
quantised with the same six calibration variants; the highest INT8 validation IoU won:

| Run | FP32 valid | INT8 valid |
|---|---|---|
| **FULL_WEAK4K_S8_seed0** | 0.7320 | **0.7307** |
| FULL_WEAK4K_S8_seed1 | 0.7299 | 0.7274 |
| FULL_S4_seed1 | 0.7330 | 0.7262 |
| FULL_S4_seed0 | 0.7300 | 0.7233 |
| FULL_WEAK4K_S8_seed2 | 0.7304 | 0.7055 |
| FULL_seed0 (app model until D37) | 0.7255 | 0.7243 (test 0.7007, Bolivia 0.7116) |

INT8 calibration uses percentile 99.9 on 64 train chips. For this run MinMax calibration lost 4.1 and entropy
calibration 6.0 validation points because of rare activation outliers in MobileNetV3 (D12). Compared with the old
app model, test rises 0.5 points and Bolivia falls 2.4 points (15 chips, one event; with longer training the
3,993-chip families are lower on Bolivia on average, not in every seed, §10.1). Bolivia was not used for the choice.

### 6.3 Test-time boosting (no retraining; D24, `t8_inference.csv`)

| FULL family | Valid | Test | Bolivia | Test ECE |
|---|---|---|---|---|
| single model (mean of 3) | 0.725 | 0.679 | 0.681 | 1.59 % |
| 8-view flip/rotate TTA | 0.725 | 0.679 | 0.694 | 1.41 % |
| 3-seed ensemble | **0.735** | 0.686 | 0.702 | 1.16 % |
| 3-seed ensemble + TTA | 0.734 | **0.687** | **0.710** (95 % CI 0.534–0.793) | **1.07 %** |

An ensemble adds about 1 point and improves calibration, at 3× (24× with TTA) the compute. The app stays single-model
for CPU speed.

---

## 7. 256 × 256 crops vs whole 512 × 512 chips (D30)

| Training input | Run | Valid IoU | Test IoU | Bolivia IoU |
|---|---|---|---|---|
| 256 × 256 random crops (shipped) | FULL, seed 0 | **0.7255** | 0.6918 | 0.6980 |
| whole 512 × 512 chips | FULL_CROP512, seed 0 | 0.7104 | 0.6703 | 0.6690 |
| 256 × 256 random crops | NO_F3, seed 0 | **0.7135** | – | – |
| whole 512 × 512 chips | NO_F3_CROP512, seed 0 | 0.6974 | 0.6951 | 0.6820 |

Both 512 runs are worse on validation, so seeds 1–2 were not run and **256 crops stay**. With only 252 hand chips,
random 256 crops act as augmentation (each epoch sees different sub-windows). Evaluation always uses the whole 512 ×
512 chip, which a fully convolutional network handles.

---

## 8. Comparison with baselines (SAR-only inference)

| Method | Seeds | Test IoU | Bolivia IoU | Test F1 | Params | CPU ms (all cores) |
|---|---|---|---|---|---|---|
| Otsu threshold per chip (VH) | 1 | 0.232 | 0.404 | 0.376 | 0 | – |
| Otsu, one global threshold | 1 | 0.466 | 0.663 | 0.636 | 0 | – |
| Dataset's own S1 Otsu label | 1 | 0.554 | 0.718 | 0.713 | 0 | – |
| U-Net ResNet-34, supervised | 3 | 0.681 ± 0.004 | 0.679 ± 0.018 | 0.810 | 24.4 M | 51 |
| SegFormer-B0, supervised | 3 | 0.663 ± 0.005 | 0.709 ± 0.007 | 0.797 | 3.7 M | 69 |
| TerraMind-tiny (SAR foundation model), fine-tuned | 3 | 0.672 ± 0.007 | **0.445 ± 0.042** | 0.804 | 12.3 M | – |
| Student, no KD | 3 | 0.668 ± 0.011 | 0.656 ± 0.015 | 0.801 | 6.7 M | 31 |
| **Student + KD (ours)** | 3 | 0.679 ± 0.013 | 0.681 ± 0.028 | 0.808 | 6.7 M | **31** |
| Ours, ResNet-34 student | 3 | 0.691 ± 0.007 | 0.691 ± 0.043 | 0.817 | 24.4 M | 51 |

The 6.7 M student matches the 3.6× larger supervised U-Net-R34 at 60 % of its latency, and generalises to Bolivia far
better than TerraMind-tiny (+23.5 points).

---

## 9. Ablations (3 seeds each; Δ vs FULL in IoU points; Wilcoxon on per-chip IoU)

| Run | What changes | Valid IoU | Test IoU (Δ, p) | Bolivia IoU (Δ, p) | Test ECE |
|---|---|---|---|---|---|
| FULL | – | **0.725 ± 0.001** | 0.679 ± 0.013 | 0.681 ± 0.028 | 1.59 % |
| NO_F1 | raw VV, VH input | 0.709 | 0.680 (+0.2, 0.34) | 0.700 (+2.0, 0.075) | 1.57 % |
| NO_F2 | random encoder init | **0.657** | 0.684 (+0.5, 0.0004) | 0.654 (−2.7, 0.31) | 1.21 % |
| F3_UNIFORM | KD with w = 1 | 0.722 | 0.684 (+0.5, 0.34) | 0.703 (+2.3, 0.064) | 1.65 % |
| NO_F3 | no KD | 0.702 | 0.668 (−1.0, 0.74) | 0.656 (−2.4, 0.10) | 1.91 % |
| NO_F4 | BCE instead of Dice + Focal | 0.718 | 0.685 (+0.6, 0.00007) | 0.692 (+1.2, 0.31) | 1.32 % |
| NO_F5 | no dropout / temperature / MC | 0.726 | 0.677 (−0.2, 0.25) | 0.689 (+0.8, 0.81) | 2.09 % (no uncertainty map) |
| WEAK_INDEX | KD targets = water-index weak labels | 0.703 | 0.678 (−0.1, 0.32) | 0.661 (−2.0, **0.039**) | 1.52 % |
| FULL_CLOUDCAL | cloud term calibrated on train labels | 0.722 | 0.686 (+0.7, 0.20) | 0.659 (−2.2, 0.28) | 1.51 % |
| FULL_WEAK4K | KD on 3,993 weak chips | 0.720 | 0.689 (+1.1, 0.23) | 0.681 (0.0, 0.92) | 1.51 % |

What the ablations show:

- **Distillation (F3)** adds +2.3 validation points and gives the best calibration without scaling (T = 1.04 vs
  1.71 without KD).
- **Teacher soft labels beat index weak labels** on the unseen Bolivia event (−2.0, p = 0.039).
- **Reliability weighting does not help** (uniform weights are as good). This is reported as a negative result (D23).
- **ImageNet initialisation (F2)** is the most important feature on validation (−6.8 without it).
- Several test differences are significant at p < 0.001, but they point the other way from validation. They are not
  used to pick a model, because test is only for the final score.

### 9.1 Label efficiency (when distillation matters)

| Hand chips | No KD: test / Bolivia | KD: test / Bolivia | KD gain (pts): test / Bolivia | Paired Wilcoxon p, Bolivia (`t8_paired`) |
|---|---|---|---|---|
| 63 (25 %) | 0.669 / 0.579 | 0.669 / 0.676 | +0.0 / **+9.7** | **0.011** |
| 126 (50 %) | 0.654 / 0.681 | 0.671 / 0.714 | +1.7 / +3.3 | 0.51 |
| 252 (100 %) | 0.668 / 0.656 | 0.679 / 0.681 | +1.0 / +2.4 | 0.055 |

With few labels, the teacher's soft labels keep the student from over-fitting to the 10 training events. The gain
shows on the unseen event (Bolivia), not on the in-distribution test split.

---

## 10. Every follow-up study (D22–D37; reported separately because test and Bolivia had been seen)

| Run | Idea | Seeds | Valid | Test | Bolivia | Kept? |
|---|---|---|---|---|---|---|
| FULL (reference) | | 3 | **0.725 ± 0.001** | 0.679 | 0.681 | main recipe; seed 0 shipped until D37 |
| FULL_WEAK4K | 4× more distillation chips | 3 | 0.720 | 0.689 | 0.681 | no (valid lower) |
| FULL_W4K_TTA | + teacher averaged over 4 flips | 3 | 0.718 | 0.690 | 0.656 | no |
| FULL_MT | + mean-teacher consistency | 3 | 0.700 | 0.690 | **0.704** | no |
| FULL_MT_AGREE | + KD weight = teacher / EMA agreement | 3 | 0.700 | 0.686 | 0.697 | no |
| FULL_2STEP | second SAR→SAR distillation from a ResNet-34 ensemble | 3 | 0.708 | 0.689 | 0.699 | no |
| FULL_CROP512 | whole 512 chips | 1 | 0.710 | 0.670 | 0.669 | no |
| FULL_AUX | + JRC occurrence, height above low ground, slope | 3 | 0.722 | **0.695** | 0.672 | no |
| FULL_NEG | + 42 desert / snow negatives | 1 | 0.708 | 0.681 | 0.707 | no (learned a shortcut) |
| FULL_NEGJRC | + negatives + 28 same-source water chips | 3 | 0.712 ± 0.023 | 0.673 | 0.671 | optional variant |
| FULL_MT_frac25 | mean-teacher, 25 % labels | 3 | 0.499 ± 0.295 | 0.505 | 0.515 | no (seed 2 collapsed) |
| NO_F3_S4 | no KD, 4× training steps (D36) | 3 | 0.713 ± 0.003 | 0.681 | 0.636 | control |
| FULL_S4 | KD on 1,000 weak chips, 4× steps (D36) | 3 | 0.730 ± 0.003 | 0.685 | **0.693** | candidate (D37) |
| FULL_WEAK4K_S4 | KD on 3,993 weak chips, 4× steps (D36) | 3 | 0.727 ± 0.001 | **0.701** | 0.664 | no (lower valid) |
| FULL_WEAK4K_S8 | KD on 3,993 weak chips, 8× steps (D36) | 3 | **0.731 ± 0.001** | **0.701** | 0.659 | **seed 0 shipped (D37)** |

Full per-metric version (F1, precision, recall, OA, κ for every family): `results/tables/t13_families.md` (also below
in the appendix).

### 10.1 Training budget and weak-data scale (D36)

Why: every earlier run trained for about 2,300 steps of 16, because steps per epoch are set by the 252 hand chips.
FULL_WEAK4K therefore saw each of its 3,993 teacher-labelled chips only about 5 times. Garg et al. (arXiv 2302.08180)
used about 30k steps of 64. `train.steps_mult` multiplies the steps per epoch and changes nothing else.

Paired Wilcoxon signed-rank on per-chip IoU averaged over the 3 seeds (`results/tables/t14_budget.md`; test 90 chips,
Bolivia 15):

| Comparison | Test Δ (pts) | p | Bolivia Δ (pts) | p |
|---|---|---|---|---|
| Longer training, **no** teacher (`NO_F3_S4` vs `NO_F3`) | +0.46 | 0.21 | −0.82 | 0.70 |
| Longer training, with teacher, 1K chips (`FULL_S4` vs `FULL`) | +1.95 | **0.0003** | +1.54 | 0.019 |
| Longer training, with teacher, 4K chips (`FULL_WEAK4K_S4` vs `FULL_WEAK4K`) | +1.82 | **1.3e-6** | −0.80 | 0.60 |
| **KD gain at 4× budget, 1K chips** (`FULL_S4` vs `NO_F3_S4`) | +1.94 | **0.0015** | +4.52 | 0.019 |
| **KD gain at 4× budget, 4K chips** (`FULL_WEAK4K_S4` vs `NO_F3_S4`) | +2.47 | **0.0002** | +1.38 | 0.17 |
| 4K vs 1K chips at 4× (`FULL_WEAK4K_S4` vs `FULL_S4`) | +0.53 | 0.60 | −3.14 | 0.087 |
| 8× vs 4× (`FULL_WEAK4K_S8` vs `FULL_WEAK4K_S4`) | −0.82 | 0.012 | −0.56 | 0.35 |

What it shows:

1. **The short schedule was hiding the distillation effect.** Extra steps do nothing for the supervised model (it is
   already fitted to its 252 chips) but help every KD model. At the 4× budget the KD gain on test is significant even
   after a Bonferroni correction over these 16 tests (threshold 0.003).
2. **Budget mattered more than pool size.** At 4×, going from 1,000 to 3,993 teacher-labelled chips adds +1.6 pooled
   test IoU (0.685 → 0.701) but is not significant per chip, and Bolivia drops. 8× is no better than 4×.
3. **Gap to Garg et al.:** pooled test IoU 0.701 ± 0.006 (`FULL_WEAK4K_S4`) vs their 0.719 ± 0.009 at 16 m
   (0.727 at 10 m), down from a 4.0-point gap to 1.8 points, with about 7× fewer teacher-labelled tiles.
4. **Selection on validation only:** the three KD recipes are within 0.004 validation IoU of each other (0.727–0.731),
   inside seed noise, so validation cannot pick a clear recipe. The shipped model was then chosen per run, on INT8
   validation IoU (§6.2, D37); their test and Bolivia numbers stay follow-up results.

---

## 11. Numeric precision (D28, same weights: the shipped run `FULL_WEAK4K_S8_seed0`)

| Precision | Runtime | Size | Valid IoU | Test IoU | Bolivia IoU | Test ECE | 1-core latency |
|---|---|---|---|---|---|---|---|
| FP32 | ONNX Runtime CPU | 25.5 MB | 0.7320 | 0.7017 | 0.6761 | 1.44 % | 236 ms |
| FP16 | ONNX Runtime CPU | 12.8 MB | 0.7320 | 0.7018 | 0.6760 | 1.44 % | 242 ms |
| INT16 | ONNX Runtime CPU | 13.3 MB | 0.7321 | 0.7019 | 0.6757 | 1.44 % | 428 ms |
| **INT8 (shipped)** | ONNX Runtime CPU | **6.9 MB** | 0.7307 | **0.7059** | **0.6881** | **1.27 %** | **145 ms** |
| FP8 E4M3 | simulated (PyTorch) | ~6.4 MB | 0.7319 | 0.6946 | 0.6504 | 1.46 % | no CPU kernels |
| FP8 E5M2 | simulated (PyTorch) | ~6.4 MB | 0.7149 | 0.6948 | 0.6808 | 1.65 % | no CPU kernels |

Higher precision gives no accuracy gain. INT16 runs about 1.8× slower than FP32 because CPUs have no INT16 kernels.
Simulated FP8 E4M3 keeps the validation score and E5M2 loses 1.7 points; both lose 0.7 test points. (For the earlier `FULL_seed0` weights
E5M2 lost 4.5 test points; the size of the FP8 loss depends on the weights.) Deployment precision does not change
how the student learns: training uses FP32 weights with FP16 autocast, and the teacher runs in FP32.

---

## 12. Can the student reach 75 %?

| Route tried | Best validation IoU |
|---|---|
| Single FULL model | 0.726 |
| 3-seed ensemble (+ TTA) | **0.735** |
| More weak data, teacher TTA, mean-teacher, agreement weights, 2-step KD | 0.700–0.720 |
| 4× / 8× training steps with KD (D36) | 0.727–0.731 |
| 512 training, extra DEM / water layers, look-alike data | 0.708–0.722 |
| Larger student (ResNet-34) | 0.682 |

Nothing reached 0.75 water IoU on Sen1Floods11 with radar alone. The ceiling has three causes:

1. **Radar physics:** calm water, dry sand, wet snow, tarmac and radar shadow all return little signal. The optical
   teacher separates them by colour; a radar model cannot.
2. **Label noise and size:** 252 hand chips, about 13 % no-data per chip, and edges drawn on optical imagery. The
   300 M optical teacher itself reaches 0.81.
3. **Small, varied validation set:** a 1-point change is within seed spread for most recipes.

Measured differently, the student is already above 75 %: **F1 0.81–0.82, κ 0.78–0.80, pixel accuracy 95.5 %**, and
**62 % mean IoU on 16 new floods from 2021 to 2026**.

**What did reach it:** adding a photo. Where the sky is clear, a second small network reads Sentinel-2, and the app reaches
0.828 on test and 0.788 on 18 new floods (§13.4). Under full cloud the radar limit above still holds.

---

## 13. External tests: data the training set does not have

### 13.1 Unseen floods (shipped INT8 model, 30.72 km boxes)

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

**Uncertainty under a new radar source.** The app marks a pixel unsure when the averaged answer is less than 80 % confident (D38). On sample chips of
these RTC γ⁰ scenes that is 28 % of the area for Kherson, 14 % for Porto Alegre and 4 % for Sindh; on the Sen1Floods11
sample chips it is 1–14 %. The old app model was surer of itself here (with the stricter pre-D38 limit, normalised
entropy above 0.5: Kherson 14 → 51 %, Porto Alegre 5 → 36 %). Read purple areas on external scenes as
"different radar processing", not only as "wrong".

Leaving out pixels that are also water on the normal date (sea, rivers, lakes; easy and flattering), the 16-flood means are
0.579 for the student and 0.725 for the teacher.

These are **case studies against an approximate reference**, not benchmark scores: some boxes hold one large easy flood
(Limpopo 0.938), others flooding that radar hardly shows (Bentiu 0.133). Figures: `results/figures/external_*.png`.

### 13.2 No-flood stress tests (shipped INT8 model; false alarm = water predicted on JRC dry land)

| Site | Challenge | Student false alarm | VV threshold false alarm | Uncertainty on false alarms / dry land | False alarms flagged unsure (< 80 % confident) |
|---|---|---|---|---|---|
| Grand Erg Oriental, Algeria | dry sand dunes | **95.7 %** | 83.6 % | 0.51 / 0.52 | 15 % |
| Taklamakan, China | dry sand dunes | **100 %** | 95.7 % | 0.15 / 0.15 | 0 % |
| Aletsch, Swiss Alps | melting snow, glaciers | 18.1 % | 16.7 % | 0.63 / 0.33 | 40 % |
| Khumbu / Everest, Nepal | steep terrain, radar shadow | 2.9 % | 3.2 % | 0.71 / 0.18 | 52 % |
| New Delhi, India | dense city, dry season | 0.6 % | 0.6 % | 0.78 / 0.15 | 67 % |

Dry sand and wet snow have the same low VV / VH backscatter and smooth texture as calm water. Sen1Floods11 holds no
such scenes, so the model calls them water with confidence. The app now warns when more than 50 % of a scene is
mapped as water and no *before* image was given. Figure: `results/figures/stress_tests.png`.

### 13.3 Fixing the look-alikes (D32; 3-seed means, PyTorch FP32)

| | FULL | FULL_NEG (seed 0) | FULL_NEGJRC |
|---|---|---|---|
| Sahara / Taklamakan dunes, false alarm | 99.9 % / 100 % | 0.0 % / 0.0 % | **0.7 % / 0.0 %** |
| Alps wet snow, false alarm | 15.8 % | 0.03 % | **0.04 %** |
| Khumbu / Delhi, false alarm | 2.1 % / 1.7 % | 0.4 % / 0.4 % | 1.8 % / 1.3 % |
| Unseen floods IoU: Porto Alegre / Sindh / Valencia / Kherson | **0.813 / 0.847 / 0.873 / 0.822** | 0.637 / 0.626 / **0.061** / 0.786 | 0.802 / 0.771 / 0.811 / 0.780 |
| Sen1Floods11 valid / test / Bolivia | **0.725 / 0.679 / 0.681** | 0.708 / 0.681 / 0.707 | 0.712 / 0.673 / 0.671 |

- `FULL_NEG` learned a shortcut, "a large dark area from this new radar source means land", and missed the sea and
  the Valencia flood.
- Adding same-source water chips (`FULL_NEGJRC`) removed the shortcut. It fixes deserts and snow, but costs 1–8
  points on real floods and varies more between seeds (seed 1: 0.685 validation, 0.642 Sindh).
- The shipped app keeps a radar-only KD model without negatives (`FULL_WEAK4K_S8_seed0`, D37) and shows the look-alike warning. `FULL_NEGJRC` is the recommended variant for desert or
  snow regions.
- The stress sites were never used for training.

---

### 13.4 Second version of the app: radar + satellite photo (D43–D47)

**Goal, set by the author:** above 75 % on new floods, using both images and radar. Everything above this section was
measured with the first app model. The app now holds two small networks and one rule:

| Part | What it is |
|---|---|
| Radar model | `FULL_seed0`, INT8, 6.9 MB. Used under cloud, at night, or when no photo is given. |
| Photo model | `OPTICAL_seed0`: the same 6.7 M U-Net on 6 Sentinel-2 bands, taught by the same teacher, trained also on the 16 floods of §13.1. FP16, 13.4 MB (INT8 lost 2.5 validation points, over the 2-point limit). |
| Rule | Photo model where the sky is clear, radar model everywhere else, cut at 0.5. |

**How it was chosen.** Recipe, rule and cut were fixed by 4-fold cross-validation over the 16 floods of §13.1 and by the
expert validation labels. Averaging radar into clear pixels did not help, and extra flood chips did not help the radar model.

**Final test: 18 other floods (2022–2025), scored once, after everything was frozen.** IoU against a water index of the photo.

| Flood | Clear sky | App, radar + photo | App, radar only | Teacher (photo) | Radar threshold | Pixels correct, radar + photo | Pixels correct, radar only |
|---|---|---|---|---|---|---|---|
| Tulare Lake, California, USA | 100 % | **0.979** | 0.200 | 0.969 | 0.267 | 99.4 % | 76.8 % |
| Bahia Blanca, Argentina | 100 % | **0.971** | 0.448 | 0.969 | 0.233 | 99.6 % | 91.5 % |
| Ohio / Wabash River, USA | 52 % | **0.964** | 0.807 | 0.937 | 0.680 | 98.4 % | 91.4 % |
| Petropavl / Ishim River, Kazakhstan | 64 % | **0.963** | 0.318 | 0.942 | 0.117 | 98.8 % | 78.0 % |
| Lower Shire, Malawi (Cyclone Freddy) | 23 % | **0.952** | 0.743 | 0.921 | 0.088 | 99.2 % | 95.1 % |
| Huarong / Dongting Lake, China | 95 % | **0.942** | 0.132 | 0.904 | 0.048 | 98.0 % | 66.2 % |
| Rufiji, Tanzania | 86 % | **0.909** | 0.697 | 0.835 | 0.170 | 97.9 % | 90.5 % |
| Bago, Myanmar | 75 % | **0.905** | 0.798 | 0.848 | 0.484 | 98.0 % | 95.2 % |
| Oder / Lewin Brzeski, Poland | 63 % | **0.900** | 0.647 | 0.825 | 0.480 | 99.3 % | 97.1 % |
| Ayutthaya, Thailand | 83 % | **0.876** | 0.704 | 0.794 | 0.546 | 94.9 % | 83.8 % |
| Mekong, Cambodia | 85 % | **0.820** | 0.516 | 0.745 | 0.450 | 91.6 % | 61.3 % |
| Trinidad / Beni, Bolivia | 66 % | **0.776** | 0.606 | 0.680 | 0.525 | 95.8 % | 90.8 % |
| Mopti / Inner Niger Delta, Mali | 100 % | **0.773** | 0.418 | 0.548 | 0.234 | 93.1 % | 78.9 % |
| Ingham, Queensland, Australia | 49 % | **0.759** | 0.447 | 0.668 | 0.366 | 97.0 % | 88.1 % |
| Bongor / Logone, Chad | 100 % | **0.686** | 0.468 | 0.522 | 0.262 | 97.5 % | 94.0 % |
| Taree / Manning River, Australia | 12 % | **0.615** | 0.322 | 0.569 | 0.329 | 99.9 % | 99.7 % |
| Fitzroy Crossing, Australia | 54 % | **0.344** | 0.036 | 0.341 | 0.017 | 93.0 % | 89.5 % |
| Kosi, Bihar, India | 32 % | **0.055** | 0.101 | 0.036 | 0.028 | 67.8 % | 68.8 % |
| **Mean of 18 floods** | 69 % | **0.788** | **0.467** | 0.725 | 0.296 | **95.5 %** | 85.4 % |

- **With a photo the goal is met:** mean IoU 0.788 (95 % interval over floods 0.67 to 0.89), 14 of 18 floods above 0.75,
  95.5 % of pixels correct. It beats the 300 M teacher at all 18.
- **With radar alone it is not met:** mean IoU 0.467, only 2 of 18 above 0.75. "85 % of pixels correct" sounds good but
  mostly counts dry land; predicting no water at all would already score about 77 %.
- **The table favours the photo.** Its reference is computed from the same photo. The expert labels are the fairer check
  (packaged app):

| Expert-labelled images | Radar only | Radar + photo | Teacher |
|---|---|---|---|
| Test (90 images) | 0.701 | **0.828** | 0.813 |
| Bolivia (15 images) | 0.712 | **0.768** | 0.677 |

  Even these labels were drawn on optical images and corrected by hand, and their labelled pixels are almost all cloud-free, so
  this is in effect the photo model's score.
- **The change of the radar model brought nothing here:** 0.467 against 0.490 for the first app model (p = 0.26). It had
  looked 5.7 points better on the 16 earlier floods. It was kept, because changing it now would use the test for a choice.
- **Weak spots:** Kosi scores 0.05 because the index calls 34 % of the clear area water and no model agrees; nobody has
  checked which is right. At Taree only 0.2 % of the scored area is water. Both stay in the mean.
- **Excluded before scoring:** Aller 2024 (32 % snow) and Maiduguri 2024 (radar covers 1 %). The search for La Mojana 2024
  never finished. Nine unlabelled training chips from 2018 lie inside the Mekong box (same place, other date); without Mekong
  the mean is 0.786.

**Places without a flood** (`t21_photo_lookalikes.csv`; land falsely called water, clear pixels only):

| Place | Radar only | Photo model alone | **App, radar + photo** |
|---|---|---|---|
| Grand Erg Oriental, Algeria (dunes) | 100.0 % | 0.0 % | **0.0 %** |
| Taklamakan, China (dunes) | 100.0 % | 0.0 % | **0.0 %** |
| Khumbu / Everest, Nepal (glaciers) | 1.1 % | 37.1 % | **10.0 %** |
| Aletsch, Swiss Alps (melting snow) | 21.1 % | 60.4 % | **21.2 %** |
| New Delhi, India (city) | 3.1 % | 0.1 % | **0.1 %** |

A clear photo removes the desert problem completely. Snow does not get better: the photo model calls 84 % of snow water, so the app
uses radar wherever the Sentinel-2 class band says snow (D47, added after the final test; 17 of the 18 floods have no such pixel, the
other 0.35 %, so the mean above can change by at most about 0.1 point).

Files: `t18_fusion_cv.csv`, `t19_fusion_bench.csv`, `t20_final_floods.csv`; scripts `34_flood_chips.py`, `35_fusion.py`.

## 14. Calibration and uncertainty (3 seeds)

| Model | Temperature T | Test ECE raw → calibrated | Bolivia ECE raw → calibrated | Error-detection AUROC (test / Bolivia) |
|---|---|---|---|---|
| **FULL** | 1.038 | 1.83 % → 1.59 % | 2.23 % → 2.36 % | **0.872 / 0.911** |
| NO_F3 (no KD) | 1.708 | 3.71 % → 1.91 % | 4.35 % → 2.16 % | 0.845 / 0.905 |
| U-Net R34 supervised | 1.658 | 3.37 % → 2.13 % | 3.94 % → 2.53 % | 0.849 / 0.888 |
| SegFormer-B0 | 1.529 | 3.40 % → 1.80 % | 3.69 % → 3.11 % | 0.877 / 0.908 |

Distilled students need almost no temperature scaling (T close to 1) and have about half the raw ECE of the others. The uncertainty map ranks wrong pixels above right ones with AUROC 0.87–0.91. Figures:
`reliability_diagram.png`, `risk_coverage.png`.

**The low ECE hides a weak spot.** 96 % of the test pixels get a probability below 0.1 or above 0.9, and they dominate the
average. For the remaining 4 % (9 % on Bolivia) the model is overconfident: pixels given 70 % are water in 51 % of cases,
pixels given 84 % in 60 % (shipped model after temperature scaling, `reliability_cal` in `final_metrics.json`). One
temperature cannot repair this shape. Read middle values as "unsure", not as an exact chance.

---

## 15. Limitations

- Radar look-alikes (dunes, wet snow) and the approximate optical reference are discussed above. Flooded vegetation,
  flooded cities and wind-roughened water are known radar weaknesses and were not measured separately.
- The external events use RTC γ⁰ radar, converted with one fixed factor. Sen1Floods11 uses σ⁰ GRD.
- Test and Bolivia were seen before the follow-up studies (D22–D37). Those results are reported separately and were
  never used to choose the shipped model.
- The second version (§13.4) needs a clear photo to pass 75 % IoU. Under full cloud only the radar model is left, and it is weak on
  new floods (0.467). Deserts without a photo, and snow with or without one, still give false water.
- Full list: [`ISSUES.md`](ISSUES.md).

## 16. Reproduce

```powershell
python scripts/17_make_tables.py      # t1-t8 tables (+ LaTeX)
python scripts/18_make_figures.py     # figures
python scripts/30_final_report.py     # t13 roll-up, worked example
python scripts/24_external_case_study.py compare   # unseen floods (needs data/external)
python scripts/27_stress_test.py score               # stress tests
python scripts/29_runs_external.py --runs FULL_seed0 FULL_NEGJRC_seed0   # any checkpoint on external boxes
```

The full pipeline, from download to app, is in [`../README.md`](../README.md) and in the Colab / Kaggle notebook
`notebooks/FloodKD_Colab_Kaggle.ipynb`. The showcase is in [`../demo/`](../demo/).

---

## Appendix A. Every family, every metric (from `scripts/30_final_report.py`; test-split columns are means over seeds)

<!-- t13:start -->
| Group | Model / run | Seeds | Valid IoU | Test IoU | Bolivia IoU | Test F1 | Test precision | Test recall | Test OA | Test κ |
|---|---|---|---|---|---|---|---|---|---|---|
| teacher | `TEACHER_S2` — Prithvi-EO-2.0-300M teacher, Sentinel-2 optical input (upper reference, needs clear sky) | 1 | – | 0.813 | 0.677 | 0.897 | 0.923 | 0.873 | 0.975 | 0.883 |
| baseline | `Otsu` — Otsu threshold per chip on VH | 1 | 0.220 | 0.232 | 0.404 | 0.376 | 0.254 | 0.729 | 0.703 | 0.237 |
| baseline | `Otsu_global` — One Otsu threshold fitted on train | 1 | 0.416 | 0.466 | 0.663 | 0.636 | 0.525 | 0.807 | 0.886 | 0.572 |
| baseline | `Otsu_s1hand` — Dataset's own S1 Otsu label | 1 | 0.507 | 0.554 | 0.718 | 0.713 | 0.682 | 0.748 | 0.926 | 0.671 |
| baseline | `UNET_R34_SUP` — U-Net ResNet-34, supervised, no KD (24.4 M) | 3 | 0.678 ± 0.008 | 0.681 ± 0.004 | 0.679 ± 0.018 | 0.810 | 0.806 | 0.814 | 0.953 | 0.783 |
| baseline | `SEGFORMER_B0` — SegFormer-B0, supervised, no KD (3.7 M) | 3 | 0.676 ± 0.007 | 0.663 ± 0.005 | 0.709 ± 0.007 | 0.797 | 0.812 | 0.784 | 0.951 | 0.770 |
| baseline | `TERRAMIND_TINY_S1` — TerraMind-tiny SAR foundation model, fine-tuned | 3 | 0.667 ± 0.011 | 0.672 ± 0.007 | 0.445 ± 0.042 | 0.804 | 0.833 | 0.777 | 0.953 | 0.778 |
| main | `NO_F3` — Student, no distillation (supervised MobileNetV3 U-Net, 6.7 M) | 3 | 0.702 ± 0.012 | 0.668 ± 0.011 | 0.656 ± 0.015 | 0.801 | 0.811 | 0.792 | 0.952 | 0.774 |
| main | `FULL` — Student + optical KD, all features F1-F5 (shipped model family) | 3 | 0.725 ± 0.001 | 0.679 ± 0.013 | 0.681 ± 0.028 | 0.808 | 0.846 | 0.775 | 0.955 | 0.783 |
| main | `FULL_R34` — Same recipe, ResNet-34 student (24.4 M) | 3 | 0.682 ± 0.011 | 0.691 ± 0.007 | 0.691 ± 0.043 | 0.817 | 0.833 | 0.802 | 0.956 | 0.792 |
| ablation | `NO_F1` — without F1 (SAR encoding VV, VH, VV-VH + dB jitter; raw VV, VH only) | 3 | 0.709 ± 0.004 | 0.680 ± 0.016 | 0.700 ± 0.046 | 0.810 | 0.839 | 0.783 | 0.955 | 0.784 |
| ablation | `NO_F2` — without F2 (ImageNet encoder initialisation; random init) | 3 | 0.657 ± 0.007 | 0.684 ± 0.001 | 0.654 ± 0.022 | 0.812 | 0.854 | 0.775 | 0.956 | 0.787 |
| ablation | `F3_UNIFORM` — F3 KD with uniform pixel weights (no confidence x cloud weighting) | 3 | 0.722 ± 0.003 | 0.684 ± 0.012 | 0.703 ± 0.009 | 0.812 | 0.831 | 0.795 | 0.955 | 0.787 |
| ablation | `NO_F4` — without F4 (Dice + Focal loss; plain BCE instead) | 3 | 0.718 ± 0.001 | 0.685 ± 0.008 | 0.692 ± 0.025 | 0.813 | 0.872 | 0.762 | 0.957 | 0.789 |
| ablation | `NO_F5` — without F5 (dropout, temperature scaling, MC-dropout) | 3 | 0.726 ± 0.003 | 0.677 ± 0.018 | 0.689 ± 0.021 | 0.807 | 0.847 | 0.771 | 0.955 | 0.782 |
| ablation | `WEAK_INDEX` — KD targets = water-index weak labels instead of the teacher | 3 | 0.703 ± 0.019 | 0.678 ± 0.003 | 0.661 ± 0.092 | 0.808 | 0.816 | 0.801 | 0.953 | 0.781 |
| ablation | `FULL_CLOUDCAL` — cloud term calibrated on train hand labels (isotonic) | 3 | 0.722 ± 0.005 | 0.686 ± 0.014 | 0.659 ± 0.054 | 0.813 | 0.857 | 0.775 | 0.956 | 0.789 |
| labels | `FULL_frac50` — FULL with 50 % of hand labels | 3 | 0.699 ± 0.012 | 0.671 ± 0.004 | 0.714 ± 0.030 | 0.803 | 0.844 | 0.766 | 0.954 | 0.777 |
| labels | `NO_F3_frac50` — no KD with 50 % of hand labels | 3 | 0.685 ± 0.006 | 0.654 ± 0.010 | 0.681 ± 0.019 | 0.791 | 0.835 | 0.751 | 0.951 | 0.763 |
| labels | `FULL_frac25` — FULL with 25 % of hand labels | 3 | 0.670 ± 0.008 | 0.669 ± 0.012 | 0.676 ± 0.024 | 0.802 | 0.813 | 0.791 | 0.952 | 0.774 |
| labels | `NO_F3_frac25` — no KD with 25 % of hand labels | 3 | 0.645 ± 0.008 | 0.669 ± 0.008 | 0.579 ± 0.063 | 0.802 | 0.800 | 0.803 | 0.951 | 0.774 |
| followup | `FULL_WEAK4K` — KD on all 3,993 weak chips | 3 | 0.720 ± 0.002 | 0.689 ± 0.001 | 0.681 ± 0.029 | 0.816 | 0.846 | 0.788 | 0.956 | 0.791 |
| followup | `FULL_W4K_TTA` — KD on 3,993 chips, teacher averaged over 4 flips | 3 | 0.718 ± 0.010 | 0.690 ± 0.009 | 0.656 ± 0.051 | 0.816 | 0.862 | 0.775 | 0.957 | 0.792 |
| followup | `FULL_W4K_TTA_frac25` — same, 25 % labels | 3 | 0.691 ± 0.004 | 0.656 ± 0.017 | 0.661 ± 0.043 | 0.792 | 0.816 | 0.770 | 0.950 | 0.764 |
| followup | `FULL_MT` — + mean-teacher consistency | 3 | 0.700 ± 0.005 | 0.690 ± 0.003 | 0.704 ± 0.013 | 0.817 | 0.832 | 0.803 | 0.956 | 0.792 |
| followup | `FULL_MT_AGREE` — + mean-teacher, KD weight = teacher/EMA agreement | 3 | 0.700 ± 0.011 | 0.686 ± 0.009 | 0.697 ± 0.023 | 0.814 | 0.823 | 0.806 | 0.955 | 0.788 |
| followup | `FULL_MT_frac25` — + mean-teacher, 25 % labels (seed 2 collapsed) | 3 | 0.499 ± 0.295 | 0.505 ± 0.290 | 0.515 ± 0.279 | 0.633 | 0.605 | 0.735 | 0.845 | 0.560 |
| followup | `FULL_2STEP` — SAR-to-SAR second distillation from a ResNet-34 ensemble | 3 | 0.708 ± 0.005 | 0.689 ± 0.001 | 0.699 ± 0.048 | 0.816 | 0.831 | 0.802 | 0.956 | 0.791 |
| followup | `FULL_CROP512` — whole 512 x 512 chips instead of 256 x 256 crops (seed 0 only) | 1 | 0.710 | 0.670 | 0.669 | 0.803 | 0.818 | 0.788 | 0.952 | 0.775 |
| followup | `NO_F3_CROP512` — no KD, whole 512 x 512 chips (seed 0 only) | 1 | 0.697 | 0.695 | 0.682 | 0.820 | 0.839 | 0.802 | 0.957 | 0.796 |
| followup | `FULL_AUX` — + JRC water occurrence, height above low ground, slope (5 input bands) | 3 | 0.722 ± 0.006 | 0.695 ± 0.005 | 0.672 ± 0.002 | 0.820 | 0.851 | 0.792 | 0.957 | 0.796 |
| followup | `FULL_NEG` — + 42 desert / wet-snow negative chips (seed 0 only, learned a shortcut) | 1 | 0.708 | 0.681 | 0.707 | 0.810 | 0.850 | 0.774 | 0.955 | 0.785 |
| followup | `FULL_NEGJRC` — + 42 negatives + 28 same-source JRC water chips | 3 | 0.712 ± 0.023 | 0.673 ± 0.018 | 0.671 ± 0.037 | 0.804 | 0.841 | 0.771 | 0.954 | 0.778 |
| budget | `NO_F3_S4` — no KD, 4x optimiser steps per epoch (D36) | 3 | 0.713 ± 0.003 | 0.681 ± 0.006 | 0.636 ± 0.041 | 0.810 | 0.840 | 0.783 | 0.955 | 0.785 |
| budget | `FULL_S4` — KD on 1,000 weak chips, 4x steps (D36) | 3 | 0.730 ± 0.003 | 0.685 ± 0.003 | 0.693 ± 0.039 | 0.813 | 0.834 | 0.794 | 0.955 | 0.788 |
| budget | `FULL_WEAK4K_S4` — KD on all 3,993 weak chips, 4x steps (D36) | 3 | 0.727 ± 0.001 | 0.701 ± 0.006 | 0.664 ± 0.015 | 0.824 | 0.868 | 0.785 | 0.959 | 0.801 |
| budget | `FULL_WEAK4K_S8` — KD on all 3,993 weak chips, 8x steps (D36) | 3 | 0.731 ± 0.001 | 0.701 ± 0.012 | 0.659 ± 0.032 | 0.824 | 0.850 | 0.800 | 0.958 | 0.800 |
<!-- t13:end -->
