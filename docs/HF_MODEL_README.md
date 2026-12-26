---
license: mit
language:
- en
library_name: onnx
pipeline_tag: image-segmentation
tags:
- flood-mapping
- water-segmentation
- remote-sensing
- earth-observation
- sentinel-1
- sentinel-2
- sar
- knowledge-distillation
- mobilenetv3
- unet
- segmentation-models-pytorch
---

# SAR Flood Mapper: small flood-water models for Sentinel-1 radar and Sentinel-2 photos

Two small U-Nets (6.7 M parameters each, MobileNetV3-Large encoder) that mark water in satellite images. They were
taught by a 300 M parameter model, [Prithvi-EO-2.0 fine-tuned on Sen1Floods11](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11),
through knowledge distillation, and run on an ordinary processor.

- **Radar model** (6.9 MB): Sentinel-1 only. Works through cloud and at night.
- **Photo model** (13.4 MB): Sentinel-2. More accurate, but needs a clear sky.
- **Both together:** the photo model decides where the sky is clear, the radar model everywhere else.

**Try it in the browser:** [live app](https://huggingface.co/spaces/AdithyaSNair/sar-flood-mapper) ·
**Training code, paper and all results:** [GitHub](https://github.com/ADITHYASNAIR2021/sar-flood-mapper)

> **Research prototype. Not for operational flood decisions.**

## Results

Water IoU, higher is better. The teacher sees the photo only.

| Test | Radar only | Radar + photo | Prithvi teacher (300 M) |
|---|---|---|---|
| Sen1Floods11 test, 90 images, expert labels | 0.701 | **0.828** | 0.813 |
| Bolivia, 15 images, flood not used in training, expert labels | 0.712 | **0.768** | 0.677 |
| 18 new floods, 2022–2025, scored once | 0.467 | **0.788** | 0.725 |

How to read them:

- The labelled pixels of the first two rows are almost all cloud-free, so "radar + photo" is there in effect the photo model.
- The reference of the 18 new floods is a water index computed from the same photo, not expert labels. It favours the photo.
- **Radar alone is weak on new floods** (0.467). Under full cloud, expect missed water.

## Quick start

Needs Python 3.11 or 3.12.

```bash
pip install huggingface_hub
hf download AdithyaSNair/sar-flood-mapper --local-dir flood && cd flood
pip install -r requirements.txt
python cli.py examples/rufiji_2024_radar.tif --out out/
python cli.py examples/rufiji_2024_radar.tif --optical examples/rufiji_2024_photo.tif --out out_both/
```

Each run writes a GeoTIFF (water mask, water probability, uncertainty) and a CSV with the water area. Images larger than
512 × 512 pixels are cut into tiles automatically. From Python:

```python
from floodmap import FloodMapper, validate_and_read, validate_optical

mapper = FloodMapper()
radar, profile = validate_and_read("examples/rufiji_2024_radar.tif")
photo, _ = validate_optical("examples/rufiji_2024_photo.tif")

result = mapper.predict(radar, profile, optical=photo)   # leave out optical= for radar only
print(result.water_km2, result.water.shape, result.prob.max())
```

## Input

| | Radar | Photo (optional) |
|---|---|---|
| Source | Sentinel-1 GRD or RTC | Sentinel-2 L2A |
| Bands, in this order | VV, VH | B02, B03, B04, B8A, B11, B12, SCL |
| Values | **decibels**, float32 | digital numbers (reflectance × 10000, processing offset removed), SCL classes 0–11 |
| Pixel size | about 10 m | the same pixel grid as the radar image |

Linear radar power must be converted first: `dB = 10 * log10(value)`.

## Fine-tune in PyTorch

The full-precision weights are in `pytorch/` and open directly in
[segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (`pip install segmentation-models-pytorch==0.6.0`):

```python
import segmentation_models_pytorch as smp

radar_net = smp.from_pretrained("pytorch/radar")   # input (N, 3, H, W): VV, VH, VV-VH
photo_net = smp.from_pretrained("pytorch/photo")   # input (N, 6, H, W): B02, B03, B04, B8A, B11, B12
```

Output: one logit per pixel. Water probability = `sigmoid(logit / T)` with T = 1.0347 (radar) or 0.8429 (photo).
Normalise the input first:

- radar: `(clip(x, p1, p99) - mean) / std`, values in `model/stats.json`
- photo: `(clip(reflectance, 0, 1) - mean) / std`, values in `model/stats_s2.json`

The scores above belong to the small files in `model/`. The full-precision radar weights score 0.692 (test) and 0.698
(Bolivia) instead of 0.701 and 0.712. On a single image the two can differ more: on the Rufiji example they disagree on about
12 % of the pixels, on most other samples on less than 2 %.

## Files

| File | What it is |
|---|---|
| `model/student_int8.onnx` | radar model, INT8 |
| `model/student_features_int8.onnx`, `model/head.npz` | radar model without its last layer, and that layer: used for the uncertainty map |
| `model/optical.onnx` | photo model, FP16 |
| `model/*.json` | normalisation values, the switching rule, measured scores |
| `pytorch/radar`, `pytorch/photo` | full-precision weights (safetensors) |
| `floodmap.py`, `tiling.py`, `cli.py` | inference code; needs no PyTorch |
| `examples/` | one radar and photo pair: Rufiji, Tanzania, May 2024 |

## Training

- **Radar model:** 252 hand-labelled Sen1Floods11 images plus 1,000 images labelled by the teacher.
- **Photo model:** the same, plus images of 16 floods from 2021–2026. None of them is among the 18 test floods.
- **Loss:** Dice and focal loss on the hand labels plus distillation from the teacher.
- Bolivia was kept out of the Sen1Floods11 training images.

## Known limits

- **Sand dunes** look like water to radar: nearly all of the two dune scenes tested was mapped as water. A clear photo fixes this.
- **Snow and ice** cause false water, with or without a photo (with a photo, 10 % and 21 % of the land in two mountain scenes).
- **Flooded streets and flooded vegetation** are often missed by radar.
- Water probabilities between 10 % and 90 % are overconfident. Read them as "unsure".
- The maps show all water, including rivers and lakes. To see new flooding, compare with a map of a normal day.

Do not use the models for emergency, insurance or legal decisions.

## Authors, licence and credits

By **Adithya S Nair** ([AdithyaSNair](https://huggingface.co/AdithyaSNair)) and **Athul Gireesh** ([Athulg](https://huggingface.co/Athulg)).

- Code and weights: MIT.
- Teacher: Prithvi-EO-2.0 (Szwarcman et al., 2024, [arXiv 2412.02732](https://arxiv.org/abs/2412.02732)), Apache-2.0.
- Training data: [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (Bonafilia, Tellman, Anderson and Issenberg, CVPR Workshops 2020).
  The dataset is not included here.
- Contains modified Copernicus Sentinel data (2016–2026).

```bibtex
@misc{nair2026sarfloodmapper,
  title  = {SAR Flood Mapper: small flood-water models distilled from Prithvi-EO-2.0},
  author = {Nair, Adithya S and Gireesh, Athul},
  year   = {2026},
  url    = {https://huggingface.co/AdithyaSNair/sar-flood-mapper}
}
```
