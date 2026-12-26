---
title: SAR Flood Mapper
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Flood maps from Sentinel-1 radar and Sentinel-2 photos
---

# SAR Flood Mapper

Two small AI models (6.9 MB and 13 MB ONNX, CPU only) map flood water. One reads a **Sentinel-1 radar** image, which sees
through cloud and works at night. The other reads an optional **Sentinel-2 photo** and takes over wherever the sky was
clear. Both were taught by an optical foundation model (Prithvi-EO-2.0-300M) through knowledge distillation. On 18 new
floods that no model had seen, radar + photo reaches a mean IoU of 0.79 and radar alone 0.47 (the reference is a water index
of the same photo, which favours the photo). The app gives a calibrated water probability, an uncertainty map, the flooded area in km² and GeoTIFF
downloads with the original georeference.

**Research prototype. Not for operational flood decisions.**

## How to use it

### Quick look (no files needed)
1. Open **Examples** and click a place. The map appears after about a second.
2. Drag the line in the picture: the left side is the image, the right side is the flood map.
3. Use the buttons above the picture to change the left side, for example to the satellite photo or the chance of water.

### Map your own image
1. Open **Your image**.
2. **Box 1, needed:** the radar image of the flood day.
3. **Box 2, optional but recommended:** a satellite photo of the same place, taken within about three days. The map is much
   better where the sky was clear.
4. **Box 3, optional:** a radar image of a normal day. It shows which water is new.
5. Press **Map water** and wait. On the website this takes about 15 to 20 seconds.
6. Open **Numbers and downloads** under the map to save the files.

No image yet? Click a place under the boxes to load its files, then press **Map water**. For many radar images, use
**Many images at once** at the bottom of that page.

Ordinary pictures (JPG, PNG, phone or drone photos) do not work. The app needs satellite files (GeoTIFF, 512 × 512
pixels). **About** shows how to get them for free.

The **How to use** tab of the app also explains the colours, the limits and common problems.

## What is on the page

- **Examples**: 15 places, each one click away. A slider compares the flood map with the radar image, the normal day, the
  experts' map, the chance of water or the uncertainty. Cards give the answer in plain words.
  - three new floods with radar and a partly cloudy **satellite photo** (Rufiji, Beni, Kosi), never used for training;
  - five radar-only floods from 2022-2024 that the radar model never trained on (Valencia, Porto Alegre, Sindh, Kherson, Sylhet), each with a
    normal-day image, so **new flooding** shows in orange;
  - five Sen1Floods11 chips with the **experts' water map** and the overlap score;
  - two known failures (Sahara dunes, melting Alpine snow), which radar confuses with water.
- **Your image**: upload a 512 × 512 chip (2-band GeoTIFF, VV and VH in dB, ≤ 20 MB), optionally with a normal-day
  image and a Sentinel-2 L2A photo of the same pixels (7 bands: B02, B03, B04, B8A, B11, B12, SCL). Batch mode maps up to 20 chips into a zip.
- **Accuracy**: scores against experts and on new floods, with and without a photo, and the failure cases.
- **About**: how it works, and how to export your own radar image and photo.

Under every map, two sliders change the water threshold and the confidence limit for "unsure" and redraw at once, and
the GeoTIFF, PNG and JSON report can be downloaded.

Colours are colour-blind safe (Okabe-Ito) and are also named in words. Uploads are validated (type, size, bands,
shape, dB units), read as raster data only and deleted after use; requests are queued.

## Run it

| Where | How |
|---|---|
| Local | `pip install -r app/requirements.txt` then `python app/demo.py` → http://127.0.0.1:7860 |
| Hugging Face Space | online at <https://huggingface.co/spaces/AdithyaSNair/sar-flood-mapper>. `python scripts/36_publish_space.py --repo USER/NAME` uploads this folder. On the free ZeroGPU host the photo model of an uploaded image runs on the shared GPU (`zerogpu.py`); if none is free it runs on the processor. Everything else always runs on the processor. |
| Docker | `docker build -t sar-flood-mapper . && docker run --rm -p 7860:7860 sar-flood-mapper` (from the repository root) |
| Whole scenes | `python app/cli.py scene.tif --out flood_outputs/` (any size, overlapping 512-px tiles) |
| Large scenes in the UI | `FLOOD_MAX_SIDE=8192 FLOOD_MAX_MB=600 python app/demo.py` (local use only) |

With a photo on the command line: `python app/cli.py radar.tif --optical photo.tif --out flood_outputs/` (same pixel grid).

`app/model/` and `app/samples/` are produced by `scripts/19_package_app.py` and `scripts/24_external_case_study.py`.

## Credits

Made by [Adithya S Nair](https://huggingface.co/AdithyaSNair) and [Athul Gireesh](https://huggingface.co/Athulg), M.Tech Deep Learning project.

Data: Sen1Floods11 (Bonafilia et al., CVPR-W 2020, CC BY 4.0); new-flood and look-alike samples from Microsoft
Planetary Computer (Sentinel-1 RTC, Sentinel-2 L2A); see `samples/ATTRIBUTION.md`. Contains modified Copernicus Sentinel data.
Teacher: Prithvi-EO-2.0 (Apache-2.0). Code: MIT.
