# Execution plan and status

Source of truth: the team's original build specification ("the spec", a planning document not included here). Plan shifts are logged in
`docs/DEVIATIONS.md`; this file tracks phases, acceptance checks and status. Numbers below are copied
from logged runs only.

| Phase | Spec milestone | Work | Acceptance check | Status |
|---|---|---|---|---|
| P0 | M0 | Repo skeleton, Env A (`.venv`, torch 2.11 cu128) and Env B (`.venv-teacher`, terratorch 1.1.1), unit tests | `pytest` green | DONE (33 passed) |
| P1 | M1 | Download (HTTPS, MD5), `01_verify_data`, EDA, train-only stats, cache | verify passes, figures saved | DONE |
| P2 | M2 | Otsu baselines (3 variants), supervised U-Net-R34, MobileNetV3 NO_F3 | Otsu ≈ 0.5–0.6 (dataset Otsu), U-Net ≥ 0.60 val IoU | DONE (Otsu-dataset 0.55 test; U-Net R34 0.686 val) |
| P3 | M3 | Teacher sanity + cloud masks | teacher test IoU ≥ 0.75 | DONE (0.8168) |
| P4 | M4 | Leakage-safe weak subset + teacher cache | `test_leakage.py` passes; 1,000 chips cached | DONE (1,000 chips; leakage tests pass) |
| P5 | M5–M6 | Student F1/F2/F4, F3 weighted & uniform, one-factor sweeps λ, γ, τ (+ cloud-calibration variant) on validation, seed 0 | KD stable; hyper-parameters frozen | DONE (λ=2, γ=1, τ=2) |
| P6 | M7 | Temperature scaling, MC-dropout, risk–coverage | ECE before/after | DONE |
| P7 | M8 | SegFormer-B0 baseline; TerraMind-tiny S1 baseline (Env B) | scored by shared evaluator | DONE (3 seeds each) |
| P8 | M9 | Full matrix × 3 seeds (+ WEAK_INDEX, FULL_CLOUDCAL) | `results/all_runs.csv` complete | DONE (+ label efficiency 25/50 %) |
| P9 | M10 | ONNX FP32/FP16/INT8 + CPU benchmark | compression table | DONE (INT8 6.9 MB, −0.13 val pts, 150 ms 1 core for the shipped model) |
| P10 | M11 | Tables (CSV + LaTeX), figures, Wilcoxon tests, failure gallery | all Section 16 items generated | DONE (paper compiled: `paper/main.pdf`) |
| P11 | M12 | Gradio app (INT8 ONNX, CPU), Dockerfile / HF Space, README, model + data cards | app runs locally | DONE (browser-tested: Bolivia chip 291 ms incl. MC-20) |
| P8b | — | FULL_WEAK4K: KD on all 3,993 leakage-safe weak chips, 3 seeds (D22) | scored by shared evaluator | DONE (test 0.689, Bolivia 0.681) |
| P13 | — | Follow-ups D24–D33, final report `docs/RESULTS.md`, accessible UI, `demo/` showcase (D34) | tests pass; notebook check OK | DONE (54 passed) |
| P14 | — | Gallery-first app, Hugging Face Gradio Space, paper-scope review (D35) | tests pass; notebook check OK; app checked in browser | DONE (55 passed) |
| P15 | — | Training-budget and weak-data scaling study (D36): `train.steps_mult`, 12 runs, t14_budget | runs finished; tables built; tests pass; notebook check OK | DONE |
| P16 | — | Ship the best D36 run by INT8 validation (D37), rescore all shipped-model results, clean-up, illustrated `docs/PROJECT_DOCUMENTATION.md`, notebook rebuild, UI check | all shipped numbers from the new model | DONE |
| P18 | — | Second app version: radar + satellite photo (D43–D46): selection on the 16 known floods, one final score on 18 others, app, documents | mean IoU above 0.75 on new floods | DONE with a photo (0.788); not reached with radar alone (0.467) |
| P19 | — | App published on Hugging Face after the author said yes (D48) | works for a visitor who is not signed in | DONE: examples, uploads with and without a photo, wrong file rejected |
| P17 | — | Final audit: reproducibility re-run (D39), app rework and bug fixes (D38), paper extended and compiled, walkthrough notebook (D40), clean-up | tests pass; notebooks run; links and secret scan clean | DONE |
| P12 | — | Colab / Kaggle notebook generated from the repo (`scripts/21_build_notebook.py`), levels smoke / quick / paper | notebook == repo (SHA-256); envs build + tests pass on Windows; Colab data steps run | DONE; full cloud GPU run in progress (user) |

## Compute
Local RTX 5070 Laptop 8 GB. MobileNetV3 student ≈ 10 s/epoch at bs 16 / crop 256 → ≈ 10–15 min/run.
Small students under-use the GPU, so the matrix runner trains up to 3 runs concurrently.
