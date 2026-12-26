# Demo / showcase

Everything needed to show the project in 5 minutes. All maps here were made by the app models through the same
code the app uses; all numbers come from the logged result tables. Rebuild with `python scripts/31_build_demo.py`.

| File | What it is |
|---|---|
| `index.html` | Offline showcase page: headline numbers, accuracy tables, unseen floods, failure cases, example maps, key figures. Open it in any browser; no server needed. |
| `run_demo.ps1` / `run_demo.sh` | Start the live web app at http://127.0.0.1:7860 (Windows / macOS-Linux). |
| `gallery/*.png` | Radar or photo, water / change map and uncertainty for every bundled sample (15 places). |
| `gallery/*.json` | The app's report for each map (water km², new flooding km², uncertainty, run time). |
| `figures/*.png` | Pipeline, qualitative results, ablations, calibration, unseen floods, stress tests, failures. |

## Start the live app

```powershell
.\demo\run_demo.ps1
```

On a machine without the project's `.venv`, install first with `pip install -r app/requirements.txt` (CPU only, no
GPU or PyTorch needed).

## Suggested 5-minute presentation

1. **Problem (30 s).** Floods come with clouds, so optical satellites go blind. Radar (Sentinel-1) sees through clouds
   but is harder to read. Open `index.html` and show the four headline numbers.
2. **Idea (60 s).** Show `figures/pipeline.png`. A large optical model (Prithvi-EO-2.0, 300 M parameters) teaches two small
   models (6.7 M each): one reads radar, one reads a satellite photo. The photo model is used where the sky is clear, the
   radar model everywhere else. Both run on any CPU.
3. **Live run (90 s).** Start the app. *Rufiji 2024* is already on screen: blue = water, purple = unsure. Choose *Satellite photo*
   above the picture and drag the handle. Then click *Valencia 2024* (radar only; orange = new flooding since the normal-day
   image) and *Sylhet 2022*: no optical satellite could see this flood through the monsoon cloud.
4. **How good (60 s).** Open the *Accuracy* tab. On 18 new floods: 0.79 IoU and 96 % of pixels correct with a photo, 0.47 with
   radar only. Against expert labels: 0.83 with a photo, 0.70 with radar only. Say it plainly: the 18-flood reference comes from
   the same photo, so the expert numbers are the fairer ones.
5. **Honest limits (30 s).** Click *Sahara dunes*: radar alone calls dry sand water; a clear photo fixes that, but not melting
   snow. Under full cloud the app has only radar.

Research prototype. Not for operational flood decisions.
