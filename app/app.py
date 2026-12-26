"""Hugging Face Spaces entry point. The app/ folder is the Space: README.md front matter points here."""
import os
from pathlib import Path


def allowed_cpus() -> int:
    """Processors this container may use. The host reports all of its own, and too many threads slow the app down."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        return max(1, round(int(quota) / int(period)))
    except (OSError, ValueError):  # no container limit set
        return min(os.cpu_count() or 1, 4)


if os.environ.get("SPACE_ID"):  # must be set before NumPy and ONNX Runtime are loaded
    n = str(allowed_cpus())
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLOOD_THREADS"):
        os.environ.setdefault(name, n)
    print(f"processors: {n} of {os.cpu_count()}", flush=True)

from demo import demo, launch  # noqa: E402, F401  (Spaces looks for `demo`)

if __name__ == "__main__":
    launch()
