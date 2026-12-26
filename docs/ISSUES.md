# Issues log

Every problem met while building and running the project: what happened, what it caused and how it was handled.
Plan changes that resulted are in `docs/DEVIATIONS.md` (D-numbers below).

## A. Data and dataset

| # | Issue | Effect | Fix / status |
|---|---|---|---|
| A1 | `gsutil` not available / not wanted on Windows | Could not use the spec's download command | HTTPS + GCS JSON API downloader with retries, atomic writes, size skip and MD5 check (D2) |
| A2 | S2Hand is `int16`, not `uint16` as the spec assumed | Wrong decoding would corrupt teacher input | Verified band order and dtype from the files; code reads int16, nodata 0 (D3) |
| A3 | Weak pool has 4,384 chips (paper says 4,385) and overlaps valid / test / Bolivia footprints | Possible leakage into the KD set | Footprint-overlap filter → 3,993 leakage-safe chips; unit test `test_leakage.py` (D4) |
| A4 | Spec's per-chip Otsu baseline scores 0.23, not ≈ 0.55 | Baseline far below the spec's expectation | Reported three Otsu variants honestly (per-chip, global, dataset labels) (D6) |
| A5 | Only 15 Bolivia chips (one event) | Wide confidence intervals; single-event generalisation claim | Bootstrap CIs, paired Wilcoxon tests, 5 unseen 2022-2024 floods as case studies (D26, D27); leave-one-event-out offered, declined for now |
| A6 | Benchmark Pakistan / Somalia (arid) and USA (urban) chips score low (0.21-0.59) | Weakest events | Explained (dry sand / urban radar look-alikes); new Sindh 2022 flood scored 0.85; terrain + permanent-water inputs being tested (Tier 3) |

## B. Environment, hardware and tooling

| # | Issue | Effect | Fix / status |
|---|---|---|---|
| B1 | RTX 5070 (Blackwell, sm_120) needs CUDA 12.8 builds | Older torch wheels fail on the GPU | torch 2.11 + cu128 (D1) |
| B2 | TerraTorch 1.1.1 needs numpy 1.26 / smp 0.5, students need numpy 2.4 / smp 0.6 | One environment impossible | Two uv environments: `.venv` (students, app) and `.venv-teacher` (Prithvi, TerraMind) (D1) |
| B3 | smp 0.6 `tu-` encoders take `encoder_weights=True`, not `"imagenet"` | ImageNet init silently missing | Fixed in `models.py` (D5) |
| B4 | 3 trainings + TerraMind at once ran the 8 GB GPU out of memory (NO_F1 seed 0) | One crashed run | `run_matrix.py` retries a failed run once alone; default 1-2 parallel jobs (D18) |
| B5 | ONNX Runtime histogram calibration buffers all activations | > 31 GB RAM for 64 chips | Smaller calibration batches / chips (D19) |
| B6 | MiKTeX on this laptop stalls on hidden install prompts (siunitx, latexmk Perl) | Paper not compiled locally | Removed siunitx; `pdflatex` + `bibtex` called directly work, only `latexmk` hangs. `paper/main.pdf` is built |
| B7 | PowerShell appends wrote cp1252 into UTF-8 docs (λ, τ, ≈ garbled) | Mojibake in DEVIATIONS.md | Repaired line by line; all writes now explicit UTF-8 |
| B8 | Intermittent DNS failures (`getaddrinfo failed`) during large web downloads | Some downloads aborted | Retries with back-off in `24_external_case_study.py` and `26_fetch_aux.py`; second pass fills gaps |
| B9 | Folder `data/aux` is a reserved Windows device name | Explorer, cmd and PowerShell cannot open or delete it | Renamed `data/aux_static` |

## C. Method and results

| # | Issue | Effect | Fix / status |
|---|---|---|---|
| C1 | s2cloudless is over-confident vs the hand cloud masks | Cloud term in the KD weight too aggressive | Label-calibrated cloud map tested (`FULL_CLOUDCAL`); no gain (D10) |
| C2 | Reliability weighting = uniform weighting with 3 seeds | Original headline claim not supported | Paper reframed: "when does cross-modal distillation help?" (D23) |
| C3 | Full-label KD gain small and not significant (+1.0 test, +2.4 Bolivia) | Weak main effect | Clear effect where labels are scarce: +9.7 Bolivia at 25 % labels (p = 0.011 after ensembling) |
| C4 | Validation and test disagree for F2 / F4 ablations | Risk of test-set tuning | Choices kept on validation only; reported openly (D23) |
| C5 | INT8 MinMax / Percentile-99.999 lost ~11 IoU points | Unusable INT8 model | Percentile-99.9 chosen on validation: −0.13 points (D12) |
| C6 | Re-running the KD sweep after freezing λ = 2 would have overwritten `FULL_seed0` | Silent result corruption | Sweep pins its own defaults and tags (D20) |
| C7 | `--resume` on a finished run would retrain it; refills re-evaluated everything | Wasted hours, changed numbers | Finished runs always skipped; evaluation skipped when metrics are newer than the checkpoint |
| C8 | Tier 2 tricks (flip-averaged teacher, mean-teacher, agreement weights, two-step) do not beat FULL on validation | No easy accuracy gain | Reported as negative results in the follow-up table (D24) |
| C9 | Test was seen during the main study | Later improvements cannot be selected on test | All follow-ups chosen on validation and reported as a separate table (D24) |
| C10 | Whole 512 × 512 chips train worse than 256 crops on validation | No gain from larger inputs | Stopped after seed 0 (D30) |

## D. Colab / Kaggle notebook

| # | Issue | Effect | Fix / status |
|---|---|---|---|
| D1 | Windows paths (`Scripts/python.exe`, spaces, single quotes in cmd.exe) | Notebook failed on a local Windows laptop | Platform-aware interpreter paths and quoting (D21) |
| D2 | **Section 4 → 5 "missing file"** (probable cause; exact error text still needed): `04_select_weak_subset.py` needs `data/splits/weak_manifest.csv`, created by `00_download.py --what weak --list-only`, a step that older notebook copies lacked | `FileNotFoundError` in section 4; section 5 then has no weak chips to label | Step is in the current notebook (section 4) and README; notebook rebuilt and checked against the repo; all path names checked for upper/lower-case mismatches (Colab's Linux is case-sensitive, Windows is not): none |
| D3 | Notebook could drift from the repo | Colab runs different code | `21_build_notebook.py --check` verifies all embedded files by SHA-256 |

## E. Deployment and app

| # | Issue | Effect | Fix / status |
|---|---|---|---|
| E1 | App accepted only 512 × 512 chips | Whole scenes could not be mapped | Tiled large-scene mapping in the CLI and a local-only "Large scene" tab (D25) |
| E2 | Planetary Computer Sentinel-1 is RTC γ⁰, not the σ⁰ used in training | Input shift of about 1 dB | Fixed cos 37° conversion (within the ±1 dB training jitter) (D26) |
| E3 | Re-packaging the app would delete the new-flood samples | Lost sample pairs | `19_package_app.py` now only replaces the Sen1Floods11 chips |
| E4 | Monsoon floods (Sylhet 2022) have no clear optical image | No reference to score against | Mapped and reported without a score: the use case radar exists for |
| E5 | **Dry sand dunes mapped as water** (≈ 100 % of two desert boxes) with low uncertainty; melting snow 22 % | Confident false floods in deserts / snowmelt; the uncertainty map gives no warning | App warns when most of a scene is water without a before image. Hard negatives alone caused a shortcut (sea and floods missed); with same-source JRC water chips (`FULL_NEGJRC`, D32) dunes fall to ≈ 0-0.7 % at a cost of ≈ 1-8 IoU points on unseen floods |
| E6 | The app compared a normalised uncertainty (0 to 1) with a limit given in nats | Too many pixels shown as unsure | One conversion function, `confidence_to_entropy`; "unsure" now means under 80 % confident (D38) |
| E7 | Radar files in linear power instead of dB were accepted | Meaningless maps without any warning | Such files are refused with an explanation (D38) |
| E8 | The page was wider than a phone screen; the highlight in the example gallery stayed on the old picture | Hard to use on a phone, misleading selection | Layout and tab names fixed; one highlight across the galleries (D38) |
| E9 | **The shipped model generalises worse than the simpler recipe** (mean IoU on 16 new floods 0.619 against 0.676, 3-seed means; Channel Country 0.223 against 0.669) | More missed water on shallow or wind-roughened floods | Closed (D44, D46): the app's radar model is now `FULL_seed0`. On 18 further floods the switch made no difference (0.467 against 0.490, p = 0.26), so the 16-flood advantage did not hold |
| E10 | The optical reference is weak at some floods (cloud shadow counted as water at Tejo; flooding under plants missed at Bentiu) | Scores there are too low for both models | Kept in the averages and stated beside the table (D41) |
| E11 | **Radar alone is weak on new floods** (mean IoU 0.467 on 18 floods, D46) | Under full cloud the map misses much water | Open: a limit of the radar model. A clear Sentinel-2 photo lifts the mean to 0.788; the app says how much of the map used the photo |
| E12 | INT8 costs the photo model 2.5 validation points | Over the 2-point limit | Shipped in FP16, 13.4 MB (D45) |
| E13 | Quantising the photo model beside another job used up the 32 GB of memory and stopped a training run | A lost hour | Heavy jobs run one at a time; the run was resumed from its last checkpoint |
| E14 | The water index calls a third of the clear Kosi 2024 area water, no model agrees (all 0.03 to 0.10) | One flood pulls every mean down | Kept in the mean and stated; nobody has checked the place by hand |
| E15 | **The photo model calls 84 % of snow water** | A photo would make mountain maps worse than radar alone | The app uses radar on snow pixels (D47). False water stays at 10 % (Khumbu) and 21 % (Aletsch) |
