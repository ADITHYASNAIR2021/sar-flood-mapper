"""Download Sen1Floods11 v1.1 from the public GCS bucket over HTTPS (no gsutil needed).

Features (spec Section 6.4):
  * paginated object listing via the GCS JSON API
  * retries with exponential back-off (max 5)
  * streaming to ``.part`` then atomic rename
  * skip files that already exist with the matching size
  * MD5 verification against the listing's base64 ``md5Hash``
  * parallel downloads with a thread pool

Examples
--------
Hand-labelled data + splits::

    python scripts/00_download.py --what hand

A list of weak chip ids (one per line or CSV with ``chip_id`` column)::

    python scripts/00_download.py --what weak --ids data/splits/weak_selected.csv --folders S1Weak S2Weak

Listing only (writes a manifest CSV, no download)::

    python scripts/00_download.py --what weak --list-only
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

BUCKET = "sen1floods11"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
OBJ_URL = f"https://storage.googleapis.com/{BUCKET}/"
ROOT = Path(__file__).resolve().parents[1]

HAND_PREFIX = "v1.1/data/flood_events/HandLabeled/"
WEAK_PREFIX = "v1.1/data/flood_events/WeaklyLabeled/"
SPLIT_PREFIX = "v1.1/splits/flood_handlabeled/"
HAND_FOLDERS = ["S1Hand", "S2Hand", "LabelHand", "S1OtsuLabelHand", "JRCWaterHand"]
WEAK_FOLDERS = ["S1Weak", "S2Weak", "S1OtsuLabelWeak", "S2IndexLabelWeak"]

MAX_RETRIES = 5


def list_objects(prefix: str, session: requests.Session) -> list[dict]:
    """Return every object (name, size, md5Hash) under ``prefix`` handling pagination."""
    items: list[dict] = []
    token = None
    while True:
        params = {"prefix": prefix, "fields": "items(name,size,md5Hash),nextPageToken", "maxResults": 1000}
        if token:
            params["pageToken"] = token
        for attempt in range(MAX_RETRIES):
            try:
                r = session.get(LIST_URL, params=params, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException as e:  # pragma: no cover - network
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)
                print(f"[list retry {attempt + 1}] {e}", file=sys.stderr)
        js = r.json()
        items.extend(js.get("items", []))
        token = js.get("nextPageToken")
        if not token:
            return items


def md5_b64(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def download_one(obj: dict, dest: Path, session: requests.Session, verify_md5: bool) -> str:
    """Download a single object. Returns 'skip', 'ok' or raises after retries."""
    size = int(obj["size"])
    if dest.exists() and dest.stat().st_size == size:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    url = OBJ_URL + urllib.parse.quote(obj["name"])
    for attempt in range(MAX_RETRIES):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if part.stat().st_size != size:
                raise IOError(f"size mismatch {part.stat().st_size} != {size}")
            if verify_md5 and obj.get("md5Hash") and md5_b64(part) != obj["md5Hash"]:
                raise IOError("md5 mismatch")
            part.replace(dest)  # atomic on same filesystem
            return "ok"
        except (requests.RequestException, IOError) as e:
            if attempt == MAX_RETRIES - 1:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"failed {obj['name']}: {e}") from e
            time.sleep(2 ** attempt)
    return "fail"  # unreachable


def read_ids(path: Path) -> set[str]:
    """Read chip ids from a CSV with a ``chip_id`` column or one id per line."""
    ids: set[str] = set()
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if rows and "chip_id" in rows[0]:
        col = rows[0].index("chip_id")
        ids = {r[col] for r in rows[1:] if r}
    else:
        ids = {r[0].strip() for r in rows if r and r[0].strip()}
    return ids


def weak_chip_id(name: str) -> str:
    """'.../S2Weak/India_1000_S2Weak.tif' -> 'India_1000'."""
    stem = Path(name).stem
    return stem.rsplit("_", 1)[0]


def run(objs: list[dict], out_root: Path, strip_prefix: str, workers: int, verify_md5: bool) -> None:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("https://", adapter)
    total = sum(int(o["size"]) for o in objs)
    print(f"{len(objs)} objects, {total / 2**30:.2f} GiB -> {out_root}")
    stats = {"ok": 0, "skip": 0}
    errors: list[str] = []
    with ThreadPoolExecutor(workers) as ex, tqdm(total=len(objs), unit="file") as bar:
        futs = {
            ex.submit(download_one, o, out_root / o["name"][len(strip_prefix):], session, verify_md5): o
            for o in objs
        }
        for fu in as_completed(futs):
            try:
                stats[fu.result()] += 1
            except Exception as e:  # noqa: BLE001 - collect and report
                errors.append(str(e))
            bar.update(1)
    print(f"done: {stats}, errors: {len(errors)}")
    for e in errors[:20]:
        print("  ERROR", e)
    if errors:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["hand", "weak", "splits"], required=True)
    ap.add_argument("--folders", nargs="*", default=None, help="sub-folders to fetch")
    ap.add_argument("--ids", type=Path, default=None, help="restrict weak download to these chip ids")
    ap.add_argument("--list-only", action="store_true", help="write a manifest CSV and exit")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-md5", action="store_true")
    args = ap.parse_args()

    session = requests.Session()
    verify = not args.no_md5

    if args.what in ("hand", "splits"):
        splits = list_objects(SPLIT_PREFIX, session)
        run(splits, ROOT / "data" / "splits", SPLIT_PREFIX, 4, verify)
        if args.what == "splits":
            return

    if args.what == "hand":
        folders = args.folders or HAND_FOLDERS
        objs = [o for f in folders for o in list_objects(HAND_PREFIX + f + "/", session)]
        objs = [o for o in objs if o["name"].endswith(".tif")]
        run(objs, ROOT / "data" / "raw" / "HandLabeled", HAND_PREFIX, args.workers, verify)
        return

    folders = args.folders or WEAK_FOLDERS
    objs = [o for f in folders for o in list_objects(WEAK_PREFIX + f + "/", session)]
    objs = [o for o in objs if o["name"].endswith(".tif")]
    if args.list_only:
        out = ROOT / "data" / "splits" / "weak_manifest.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["folder", "chip_id", "event", "size", "name"])
            for o in objs:
                cid = weak_chip_id(o["name"])
                w.writerow([o["name"].split("/")[-2], cid, cid.split("_")[0], o["size"], o["name"]])
        for fo in folders:
            sel = [o for o in objs if f"/{fo}/" in o["name"]]
            print(f"{fo}: {len(sel)} files, {sum(int(o['size']) for o in sel) / 2**30:.2f} GiB")
        print("manifest ->", out)
        return
    if args.ids:
        keep = read_ids(args.ids)
        objs = [o for o in objs if weak_chip_id(o["name"]) in keep]
    run(objs, ROOT / "data" / "raw" / "WeaklyLabeled", WEAK_PREFIX, args.workers, verify)


if __name__ == "__main__":
    main()
