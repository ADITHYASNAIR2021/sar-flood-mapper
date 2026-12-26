"""Shared bootstrap for scripts: puts ``src`` on sys.path and provides a standard arg parser."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def base_parser(desc: str, default_config: str = "configs/data.yaml") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=default_config, help="YAML config")
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=value (dotted keys)")
    return ap
