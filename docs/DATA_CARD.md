# Data card — Sen1Floods11 v1.1 as used in this project

## Source and licence
- **Dataset:** Sen1Floods11 v1.1 — D. Bonafilia, B. Tellman, T. Anderson, E. Issenberg, "Sen1Floods11: a
  georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1," CVPR Workshops 2020.
- **Location:** public bucket `gs://sen1floods11` (read over HTTPS, no login). Docs: https://github.com/cloudtostreet/Sen1Floods11
- **Licence:** no explicit licence from the creators; mirrors list CC BY 4.0. Used for non-commercial academic
  research with citation. Contains modified Copernicus Sentinel data (2016–2019).
- The raw dataset is **not** redistributed in this repository (download script: `scripts/00_download.py`).
  The app ships 5 S1 chips for demonstration with attribution (`app/samples/ATTRIBUTION.md`).

## Verified file facts ([VERIFY] items, from `scripts/01_verify_data.py`)
| Item | Finding |
|---|---|
| Hand-labelled files | 446 each in S1Hand, S2Hand, LabelHand (+ S1OtsuLabelHand, JRCWaterHand); all MD5-verified on download |
| S1Hand | 2 bands, float32, descriptions `('VV', 'VH')`, dB, NaN outside swath |
| S2Hand | 13 bands, **int16** (spec expected uint16), DN = TOA reflectance × 10000, nodata 0, descriptions `B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12` |
| LabelHand | 1 band, int16, values ⊆ {−1, 0, 1} (−1 = cloud / no data / unlabelled) |
| Geometry | every raster 512 × 512, EPSG:4326, identical geotransform across S1/S2/label per chip |
| Split CSVs | no header, two columns (S1 file, label file); parsed via chip-id regex → 252 / 89 / 90 / 15 unique, disjoint ids, union = 446 |
| Weak data | 4,384 chips in each of S1Weak, S2Weak, S1OtsuLabelWeak, S2IndexLabelWeak (S1Weak 6.82 GiB, S2Weak 23.93 GiB); S2IndexLabelWeak values {−1, 0, 1} |

## Split statistics (hand-labelled)
| Split | Chips | Events | Labelled px | Water % of labelled | S1 NaN % | Label −1 % |
|---|---|---|---|---|---|---|
| train | 252 | 10 | 57.3 M | 9.51 | 2.01 | 13.26 |
| valid | 89 | 10 | 20.3 M | 11.03 | 0.94 | 13.01 |
| test | 90 | 10 | 20.5 M | 12.51 | 2.38 | 13.04 |
| Bolivia (unseen event) | 15 | 1 | 2.9 M | 15.86 | 10.33 | 27.07 |

Events (hand): Bolivia 15, Ghana 53, India 68, Mekong 30, Nigeria 18, Pakistan 28, Paraguay 67, Somalia 26,
Spain 30, Sri-Lanka 42, USA 69. Per-chip / per-event detail: `results/data_report.csv`, `results/data_report_summary.csv`.

## Weak (unlabelled) subset — leakage control (`scripts/04_select_weak_subset.py`)
| Step | Chips |
|---|---|
| Listed in bucket (S1Weak, all paired with S2Weak) | 4,384 |
| After removing the **Bolivia** event (must stay unseen) | 4,160 |
| After removing chips whose EPSG:4326 footprint intersects any valid / test / Bolivia hand chip | 3,993 |
| Stratified (by event, proportional) sample, seed 42 | **1,000** |

Selected per event: Colombia 134, Ghana 45, India 103, Mekong 333, Nigeria 27, Pakistan 59, Paraguay 77,
Somalia 32, Spain 36, Sri-Lanka 42, USA 112 (Colombia exists only in the weak data, not in the hand-labelled
splits). The list (with bounds) is committed as `data/splits/weak_selected.csv`;
`tests/test_leakage.py` re-checks it against the held-out footprints.

## Pre-processing
- **S1 normalisation** (`data/stats.json`, train split only, 57.3 M valid pixels): per channel clip to
  [p1, p99] then z-score. VV [−23.85, −2.41] dB, mean −10.39, std 3.88; VH [−34.15, −9.52], mean −17.21,
  std 4.48; VV−VH [−0.27, 16.96], mean 6.83, std 3.27.
- NaN S1 pixels → 0 after normalisation and excluded from every loss and metric.
- Cache: `data/processed/{split}/{id}.npz` (S1 float16 dB, label int8, 7×7 Lee-filtered S1).
- **Teacher inputs:** S2 bands [1, 2, 3, 8, 11, 12] = B2, B3, B4, B8A, B11, B12, DN × 1e-4, then TerraTorch's
  Sen1Floods11 means/stds.

## Known limitations
- 11 flood events, 2016–2019 imagery, 512 × 512 chips; geographically clustered — not a global sample.
- Hand labels were drawn on Sentinel-2 imagery; −1 marks clouds and areas annotators left unlabelled.
- S1 and S2 acquisitions are close in time but not simultaneous; water extent can change between them.
- No personal data; no human subjects.
