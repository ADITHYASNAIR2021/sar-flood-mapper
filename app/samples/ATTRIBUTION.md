# Sample chips

Sentinel-1 chips from **Sen1Floods11** (Bonafilia, Tellman, Anderson, Issenberg, CVPR Workshops 2020), hand-labelled test / Bolivia splits. Contains modified Copernicus Sentinel data (2016–2019). Redistributed here only as 5 demonstration chips for non-commercial research and education, with attribution. Chips: India_900498, USA_430764, Paraguay_790830, Bolivia_314919, Spain_7370579

## New-flood sample pairs (`new_<event>_flood.tif` / `new_<event>_normal.tif`)

512×512 crops of **Sentinel-1 RTC** scenes from Microsoft Planetary Computer (collection `sentinel-1-rtc`, γ⁰ converted
to dB with a fixed cos 37° factor), cut by `scripts/24_external_case_study.py samples` around the largest new flooding:
Porto Alegre, Brazil (11 May 2024 / 12 May 2025), Dadu, Sindh, Pakistan (8 Sep 2022 / 15 Sep 2023), Valencia, Spain
(1 Nov 2024 / 26 Oct 2023), Kherson, Ukraine (13 Jun 2023 / 1 Jun 2023), Sylhet, Bangladesh (18 Jun 2022 / 25 Jun 2023).
Contains modified Copernicus Sentinel data (2022–2025). The radar model never trained on these events; the photo model did
train on Porto Alegre, Sindh, Valencia and Kherson, so these examples are mapped from radar only.

## Radar + photo samples (`new_<event>_flood.tif` / `new_<event>_optical.tif`)

Rufiji, Tanzania (13 / 14 May 2024), Trinidad, Beni, Bolivia (16 Apr 2025) and Kosi, Bihar, India (9 / 8 Oct 2024):
512×512 crops of Sentinel-1 RTC (as above) and **Sentinel-2 L2A** (collection `sentinel-2-l2a`; bands B02, B03, B04, B8A, B11,
B12 as reflectance × 10000 with the processing offset removed, and the SCL class band), cut by the same script before any
model was scored on them. No model was trained on these events. Contains modified Copernicus Sentinel data (2024–2025).

## Expert labels (`labels/*_LabelHand.tif`)

The Sen1Floods11 hand labels of the five chips above (−1 = not labelled, 0 = land, 1 = water), used only to show the
expert map beside the model's map in the app. Same source and licence (CC BY 4.0).

## Look-alike samples (`stress_*.tif`)

512×512 crops (pixel offset 1280, 1280) of the no-flood stress scenes cut by `scripts/27_stress_test.py`: Grand Erg
Oriental dunes, Algeria (9 Jan 2024) and Aletsch, Swiss Alps, wet snow (22 May 2024). Sentinel-1 RTC from Microsoft
Planetary Computer, γ⁰ converted to dB as above. Contains modified Copernicus Sentinel data (2024).
