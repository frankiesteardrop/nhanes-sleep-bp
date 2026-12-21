"""Download the public NHANES files used in the project and record provenance.

Every file is saved under data/raw (data/external for auxiliary tables) and a
MANIFEST.csv records URL, download time (UTC), size and SHA-256 so that the
exact inputs of any run can be verified later.
"""
import csv
import hashlib
import shutil
import urllib.request
from datetime import datetime, timezone

from . import config


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "nhanes-sleep-bp/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def download_all(force=False):
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    config.DATA_EXTERNAL.mkdir(parents=True, exist_ok=True)
    targets = []
    for name in config.FILES:
        targets.append((f"{config.BASE_URL}/{name}.xpt", config.DATA_RAW / f"{name}.xpt"))
        targets.append((f"{config.BASE_URL}/{name}.htm", config.DATA_RAW / "docs" / f"{name}.htm"))
    targets.append((config.RESPONSE_RATES_URL, config.DATA_EXTERNAL / "response_rates_2021_2023.xlsx"))

    manifest = config.DATA_RAW / "MANIFEST.csv"
    previous = {}
    if manifest.exists():
        with open(manifest, newline="") as f:
            previous = {row["file"]: row for row in csv.DictReader(f)}

    rows = []
    for url, dest in targets:
        dest.parent.mkdir(parents=True, exist_ok=True)
        rel = dest.relative_to(config.ROOT).as_posix()      # always "data/raw/..." (also on Windows)
        if dest.exists() and not force and rel in previous:
            rows.append(previous[rel])
            print(f"  [cached] {rel}")
            continue
        print(f"  [download] {url}")
        _fetch(url, dest)
        rows.append({
            "file": rel, "url": url,
            "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "bytes": dest.stat().st_size, "sha256": _sha256(dest),
        })
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "url", "downloaded_utc", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    download_all()
