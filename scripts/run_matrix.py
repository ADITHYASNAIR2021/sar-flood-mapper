"""Run a queue of training runs (skips finished runs), optionally several at once, then evaluate each.

    python scripts/run_matrix.py --runs NO_F3 UNET_R34_SUP --seeds 0 1 2 --jobs 3 --eval
    python scripts/run_matrix.py --runs MATRIX --seeds 0 1 2 --jobs 3 --eval
    python scripts/run_matrix.py --runs FULL --seeds 0 --tag _lam0.5 --set kd.lambda=0.5

Small students under-use an 8 GB GPU, so 2-3 concurrent runs roughly double/triple throughput.
Every run stays individually deterministic (own process, own seed).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ["FULL", "NO_F1", "NO_F2", "F3_UNIFORM", "NO_F3", "NO_F4", "NO_F5", "FULL_R34"]
BASELINES = ["UNET_R34_SUP", "SEGFORMER_B0"]


def run_one(name: str, seed: int, tag: str, sets: list[str], do_eval: bool, resume: bool = False) -> tuple[str, int]:
    py = sys.executable
    cfg = ROOT / "configs" / "experiments" / f"{name}.yaml"
    log = ROOT / "runs" / "_queue_logs" / f"{name}{tag}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [py, str(ROOT / "scripts" / "09_train.py"), "--config", str(cfg), "--seed", str(seed), "--tag", tag]
    if resume:  # continue an interrupted run from runs/<run>/last_state.pt (fresh start if there is none)
        cmd += ["--resume"]
    if sets:
        cmd += ["--set", *sets]
    with open(log, "a", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        for attempt in range(2):  # transient failures (e.g. CUDA OOM when runs overlap): resume from last epoch
            if rc == 0:
                break
            f.write(f"\n!!! rc={rc}; retry {attempt + 1} with --resume in 60 s\n")
            f.flush()
            time.sleep(60)
            rc = subprocess.call(cmd if resume else cmd + ["--resume"], stdout=f, stderr=subprocess.STDOUT)
        run_dir = ROOT / "runs" / f"{name}{tag}_seed{seed}"
        fm, ck = run_dir / "final_metrics.json", run_dir / "best.pt"
        evaluated = fm.exists() and ck.exists() and fm.stat().st_mtime >= ck.stat().st_mtime  # eval is deterministic
        if rc == 0 and do_eval and not evaluated:
            rc = subprocess.call([py, str(ROOT / "scripts" / "10_evaluate.py"), "--run", f"{name}{tag}_seed{seed}"]
                                 + (["--save-preds"] if seed == 0 else []), stdout=f, stderr=subprocess.STDOUT)
    print(f"[{'ok' if rc == 0 else 'FAIL rc=' + str(rc)}] {name}{tag} seed {seed}  (log: {log.name})", flush=True)
    return f"{name}{tag}_seed{seed}", rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="experiment names, or ALL / MATRIX / BASELINES")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--eval", action="store_true", help="run 10_evaluate.py after each training")
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true", help="resume interrupted runs (e.g. after a notebook disconnect)")
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation when runs overlap
    runs: list[str] = []
    for r in args.runs:
        runs += {"ALL": MATRIX + BASELINES, "MATRIX": MATRIX, "BASELINES": BASELINES}.get(r, [r])
    queue = [(r, s) for s in args.seeds for r in runs]
    print(f"{len(queue)} runs, {args.jobs} at a time", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        results = list(ex.map(lambda q: run_one(q[0], q[1], args.tag, args.set, args.eval, args.resume), queue))
    failed = [n for n, rc in results if rc != 0]
    print(f"finished; {len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()
