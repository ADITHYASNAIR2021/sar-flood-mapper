# Security, safety and compliance (spec Section 19)

## Secrets
- No API keys or tokens in code, configs or notebooks. Hugging Face downloads are public and need no token;
  if one is ever needed use the `HF_TOKEN` environment variable.
- `.gitignore` excludes `.env`, `*.key`, `kaggle.json`, `wandb/`, all data, checkpoints and virtual environments.
- Before publishing the repository run a secret scan, e.g. `gitleaks detect --no-git -v` or `detect-secrets scan`.

## Supply chain
- Dependencies pinned in `requirements-main.txt` / `requirements-teacher.txt` (frozen from working
  environments) and `app/requirements.txt`; installed only from PyPI and the official PyTorch index.
- Model weights only from the official Hugging Face repos, pinned by revision:
  `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11@91ce9d38086a80b078a192b374df758b8855b732`,
  `ibm-esa-geospatial/TerraMind-1.0-tiny` (revision recorded by the HF cache at download time).
- Every `torch.load` uses `weights_only=True` (the Prithvi Lightning checkpoint loads this way too);
  our own checkpoints are plain `state_dict`s.

## Untrusted input (app and loaders)
- Accept only `.tif/.tiff`, ≤ 20 MB, exactly 2 float32 bands of 512 × 512; a plausibility check rejects
  data that is not dB backscatter. Rejections show a short message without internals (`app/floodmap.py`).
- Files are opened with rasterio inside `try/except`; nothing from the file is executed, evaluated or used as a path.
- Uploaded files are deleted immediately after reading; Gradio's cache is purged (`delete_cache`).
- Requests are queued (`max_size=16`, concurrency 2). The container runs as a non-root user.
- CPU-only ONNX Runtime inference; no network access is needed at inference time. The online copy also runs our own
  TorchScript file of the photo model on the shared GPU (`app/zerogpu.py`); no visitor file is ever loaded as a model.

## Data integrity
- Downloads verified by size and the bucket's MD5; raw data kept read-only in `data/raw`; all derived data
  in separate folders. Verification report: `results/data_report.csv`.

## Licences and attribution
- Sen1Floods11: cite Bonafilia et al. (2020); "contains modified Copernicus Sentinel data"; licence situation
  stated honestly in `docs/DATA_CARD.md`. Raw data is not redistributed.
- Prithvi-EO-2.0 and TerraMind: Apache-2.0 (verified on the model cards); cite Szwarcman et al. and Jakubik et al.
- Code: MIT (`LICENSE`).

## Responsible use
Research prototype — **not for operational flood decisions** without expert review. See `docs/MODEL_CARD.md`
for intended use, out-of-scope use and failure modes.

## Academic integrity
All numbers in tables / README come from logged runs (`runs/*/final_metrics.json` → `scripts/17_make_tables.py`).
Published baselines are labelled as reported by their authors. AI-assisted code must be reviewed and understood
by both team members.
