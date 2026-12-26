# Model card — flood segmenters (MobileNetV3 U-Nets, distilled from Prithvi-EO-2.0)

## Models in the app
| | Radar model | Photo model |
|---|---|---|
| Run | `FULL_seed0` | `OPTICAL_seed0` |
| Input | Sentinel-1 VV, VH (dB) + VV−VH | Sentinel-2 L2A B02, B03, B04, B8A, B11, B12 (reflectance) + the SCL class band to find clear pixels |
| File | INT8 ONNX, 6.9 MB | FP16 ONNX, 13.4 MB (INT8 loses 2.5 validation points) |
| Training data | 252 hand-labelled + 1,000 weak chips | the same, plus chips from 16 floods of 2021–2026 |
| Used for | cloud, night, or no photo | pixels where the photo shows clear ground |

| Water IoU of the packaged app | Radar only | Radar + photo |
|---|---|---|
| Sen1Floods11 test / Bolivia (expert labels) | 0.701 / 0.712 | **0.828 / 0.768** |
| 18 new floods 2022–2025, scored once (water index of the photo) | 0.467 | **0.788** |

**Limits:** the 0.788 needs clear sky and comes from a reference that favours the photo. Radar only is weak on new floods and calls
sand dunes water (a clear photo fixes the dunes). Snow gives false water with or without a photo. The sections below describe the first app model (`FULL_WEAK4K_S8_seed0`, radar only, D37), which the
compression study uses; the architecture is the same.

## Model details
- **Architecture:** U-Net with a timm MobileNetV3-Large-100 encoder (ImageNet init), Dropout2d(0.1) before a
  linear 3×3 head, one logit output. 6.69 M parameters, 25.6 MB FP32.
- **Input:** Sentinel-1 GRD VV and VH backscatter in dB plus VV−VH, 512 × 512 chips at ~10 m, clipped and
  z-scored with train-split statistics (`app/model/stats.json`). NaN pixels → 0 and reported as no-data.
- **Output:** calibrated water probability (temperature folded into the ONNX graph), binary water mask at 0.5,
  MC-dropout predictive entropy (exact single-pass computation, see `docs/DEVIATIONS.md` D13).
- **Training:** hand labels (Dice + Focal) + distillation from Prithvi-EO-2.0-300M-TL-Sen1Floods11 on 252 train
  chips and all 3,993 leakage-filtered weak chips, each teacher pixel weighted by confidence × (1 − cloud) × S2-valid,
  with 8× optimiser steps per epoch (run `FULL_WEAK4K_S8_seed0`, best epoch 22, T = 1.077). Chosen among the five
  best validation runs by INT8 validation IoU (0.731), see `docs/DEVIATIONS.md` D37.
- **Deployment:** INT8 static QDQ ONNX (per-channel weights), CPU via ONNX Runtime.
- **Version / provenance:** see `app/model/card.json` (run id, temperature, quantisation recipe) and the run
  folder's `config.yaml` / `env.json`.

## Intended use
Research and education on SAR flood mapping, cross-modal distillation, calibration and edge deployment; a
starting point for analysts who want a quick, cloud-independent first look at flood extent with an
uncertainty map that tells them where to look harder.

## Out-of-scope use
Operational emergency decisions, insurance or legal determinations, or any use without expert review.
Inputs that are not Sentinel-1 GRD dB chips of the same processing as Sen1Floods11.

## Evaluation
Official Sen1Floods11 hand-labelled splits; SAR-only input at inference; pooled water IoU over valid pixels;
95 % CI by chip-level bootstrap; mean ± std over 3 seeds. Full tables in `results/tables/`.

<!-- results:start -->
Ablation / main results:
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

Calibration:
| Run | T | test ECE raw (%) | test ECE cal (%) | test MC AUROC | bolivia ECE raw (%) | bolivia ECE cal (%) | bolivia MC AUROC |
|---|---|---|---|---|---|---|---|
| FULL | 1.038 ± 0.004 | 1.83 ± 0.10 | 1.59 ± 0.09 | 0.872 ± 0.009 | 2.23 ± 0.43 | 2.36 ± 0.41 | 0.911 ± 0.014 |
| NO_F5 | 1.000 ± 0.000 | 2.09 ± 0.40 | 2.09 ± 0.40 | n/a (no dropout) | 2.09 ± 0.23 | 2.09 ± 0.23 | n/a (no dropout) |
| NO_F3 | 1.708 ± 0.029 | 3.71 ± 0.28 | 1.91 ± 0.06 | 0.845 ± 0.016 | 4.35 ± 0.42 | 2.16 ± 0.13 | 0.905 ± 0.010 |
| F3_UNIFORM | 0.887 ± 0.012 | 1.62 ± 0.36 | 1.65 ± 0.30 | 0.865 ± 0.018 | 3.43 ± 1.23 | 2.86 ± 1.05 | 0.910 ± 0.011 |
| FULL_R34 | 1.092 ± 0.026 | 1.90 ± 0.07 | 1.41 ± 0.25 | 0.864 ± 0.021 | 2.28 ± 0.74 | 2.13 ± 0.52 | 0.909 ± 0.012 |
| UNET_R34_SUP | 1.658 ± 0.027 | 3.37 ± 0.11 | 2.13 ± 0.64 | 0.849 ± 0.023 | 3.94 ± 0.26 | 2.53 ± 1.29 | 0.888 ± 0.040 |
| SEGFORMER_B0 | 1.529 ± 0.007 | 3.40 ± 0.18 | 1.80 ± 0.25 | 0.877 ± 0.010 | 3.69 ± 0.93 | 3.11 ± 1.80 | 0.908 ± 0.005 |

First app model, compression study:
| precision | file_mb | test_water_iou | bolivia_water_iou | test_ece | lat_med_ms_1thr | lat_p90_ms_1thr | lat_med_ms_allthr | lat_p90_ms_allthr |
|---|---|---|---|---|---|---|---|---|
| FP32 | 25.5 | 0.7017 | 0.6761 | 0.0144 | 238.8 | 247.6 | 37.86 | 38.59 |
| FP16 | 12.8 | 0.7018 | 0.676 | 0.0144 | 244.8 | 256.6 | 40.53 | 41.75 |
| INT8 | 6.885 | 0.7059 | 0.6881 | 0.0127 | 149.7 | 180.2 | 71.76 | 73.87 |
<!-- results:end -->

## Known failure modes
- **Radar shadow / layover** in steep terrain and **very smooth surfaces** (dry sand, tarmac) look dark like water → false positives.
- **Urban flooding** (double-bounce makes flooded streets bright) and **flooded vegetation** → missed water.
- **Wind-roughened or ice-covered water** looks bright → missed water.
- Swath edges (NaN) are reported as no-data, never as land.
- The uncertainty map is high on these cases and along water edges; it is a ranking signal, not a guarantee.

## New floods (16 events, 2021–2026, approximate optical reference)
Mean IoU 0.621 (precision 0.88, recall 0.69); optical teacher 0.758; VV threshold 0.447. The range is wide: 0.938 (Limpopo 2026) to
0.116 (Channel Country 2025). The simpler `FULL` recipe averages 5.7 points more on these floods (3-seed means).

## Probability limits
Middle probabilities are overconfident: of the test pixels given about 70 %, 51 % are water (4 % of all pixels lie
between 10 % and 90 %). Treat them as "unsure".

## Data limits
11 flood events (+ Colombia in the weak set), 2016–2019; Bolivia is held out entirely as an unseen-event test.
Hand labels were drawn on optical imagery acquired close to, but not at, the radar time.

## Ethical considerations
No personal data. Errors could mislead people if used operationally — hence the visible disclaimer in the
app and in every output GeoTIFF's metadata.

## Licences
Code MIT; data Sen1Floods11 (citation required, contains modified Copernicus Sentinel data); teacher
Prithvi-EO-2.0 and TerraMind baseline Apache-2.0.
