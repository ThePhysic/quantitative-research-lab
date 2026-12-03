"""Acquire and verify Bitstamp first-of-month historical books and trades."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/micro.json"
MANIFEST = ROOT / "configs/micro-sources.json"
RAW = ROOT / "data/raw/micro"


def protocol():
    return json.loads(PROTOCOL.read_text(encoding="utf8"))


def specifications(cfg):
    files = {}
    for date in cfg["train"] + cfg["validation"] + cfg["test"]:
        assets = cfg["test_assets"] if date in cfg["test"] else [cfg["training_asset"]]
        for asset in assets:
            for kind in ("book_snapshot_5", "trades"):
                name = f"bitstamp_{kind}_{date}_{asset}.csv.gz"
                url = f"https://datasets.tardis.dev/v1/bitstamp/{kind}/{date.replace('-', '/')}/{asset}.csv.gz"
                files[name] = dict(date=date, asset=asset, kind=kind, name=name, url=url)
    return files


def hashfile(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verified_files(raw=RAW):
    records = json.loads(MANIFEST.read_text(encoding="utf8"))["files"]
    specs = specifications(protocol())
    if len(records) != len(specs) or {item["name"] for item in records} != set(specs):
        raise ValueError("Source lock does not cover the registered dates, assets and feeds")
    by_day = {}
    for item in records:
        name = item["name"]
        if any(item.get(key) != val for key, val in specs[name].items()):
            raise ValueError(f"Source metadata mismatch for {name}")
        path = raw / name
        if path.stat().st_size != item["bytes"] or hashfile(path) != item["sha256"]:
            raise ValueError(f"Source hash mismatch for {name}")
        by_day.setdefault((item["date"], item["asset"]), {})[item["kind"]] = path
    return by_day


def acquire(raw=RAW, reuse=None, initialize=False):
    specs = specifications(protocol())
    if initialize and MANIFEST.exists():
        raise ValueError("Refusing to replace existing pinned manifest")
    lock = {} if initialize else {o["name"]: o for o in json.loads(MANIFEST.read_text())["files"]}
    if not initialize and set(lock) != set(specs):
        raise ValueError("Incomplete source manifest")
    raw.mkdir(parents=True, exist_ok=True)

    def one(item):
        name = item["name"]
        dst = raw / name

        def check(path):
            digest = hashfile(path)
            if name in lock and (digest != lock[name]["sha256"] or path.stat().st_size != lock[name]["bytes"]):
                raise ValueError(f"Unexpected source revision {name}")
            return dict(item, bytes=path.stat().st_size, sha256=digest)

        if dst.is_file():
            return check(dst)
        for attempt in range(3):
            with tempfile.NamedTemporaryFile(dir=raw, suffix=".part", delete=False) as tmp:
                stage = Path(tmp.name)
            try:
                if reuse and (reuse / name).is_file():
                    shutil.copyfile(reuse / name, stage)
                else:
                    request = Request(item["url"], headers={"User-Agent":"quantitative-research-lab/1.0"})
                    with urlopen(request, timeout=90) as source, stage.open("wb") as out:
                        shutil.copyfileobj(source, out)
                with gzip.open(stage, "rb") as decoded:
                    while decoded.read(1024 * 1024):
                        pass
                row = check(stage)
                stage.replace(dst)
                print(f"Verified {name}", flush=True)
                return row
            except (OSError, EOFError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            finally:
                stage.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(one, specs.values()))
    if initialize:
        manifest = dict(provider="Tardis.dev", recorded_utc=datetime.now(timezone.utc).date().isoformat(),
                        timezone="UTC receipt day", terms="https://docs.tardis.dev/legal/terms-of-service",
                        files=rows)
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    verified_files(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize-lock", action="store_true")
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    acquire(reuse=args.reuse, initialize=args.initialize_lock)
