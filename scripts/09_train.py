"""Train a student run (spec Section 11).

    python scripts/09_train.py --config configs/experiments/FULL.yaml --seed 0
    python scripts/09_train.py --config configs/experiments/NO_F3.yaml --seed 1 --set train.epochs=5
    python scripts/09_train.py --config ... --resume

Output: runs/{run_id}_seed{n}/ (config.yaml, metrics.csv, best.pt, last.pt, env.json, stdout.log, train_summary.json)
"""
from __future__ import annotations

import _common  # noqa: F401

from floodkd.train_loop import train
from floodkd.utils import data_path, load_config


def main() -> None:
    ap = _common.base_parser(__doc__, "configs/experiments/FULL.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the run directory (e.g. sweep tags)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["run_id"] = f"{cfg['run_id']}{args.tag}"  # tagged variants never aggregate with the untagged run
    run_dir = data_path(cfg, "runs") / f"{cfg['run_id']}_seed{cfg['seed']}"
    if (run_dir / "train_summary.json").exists():  # finished runs are never retrained, not even with --resume
        print(f"{run_dir} already finished; skipping (delete it to retrain)")
        return
    train(cfg, run_dir, resume=args.resume)


if __name__ == "__main__":
    main()
