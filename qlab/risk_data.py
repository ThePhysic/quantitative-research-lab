"""Checksum-pinned complete Bitstamp BTC/USD quote archives used by the risk study."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .risk_liquidity import summarize_quotes

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/risk-quotes.json"
DEFAULT_CACHE = ROOT / "data/raw/risk"
PROFILE_SNAPSHOT = ROOT / "data/snapshots/risk-btcusd-liquidity-v1.json"
PROFILE_MANIFEST = ROOT / "configs/risk-profiles.json"


def verify(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Source size mismatch: {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch: {path.name}")


def fetch(cache=DEFAULT_CACHE):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    cache.mkdir(parents=True, exist_ok=True)
    for record in manifest["files"]:
        path = cache / record["name"]
        if path.exists():
            verify(path, record)
            continue
        request = Request(record["url"], headers={"User-Agent": "qlab-empirical-risk/1.0"})
        tmp = None
        try:
            with urlopen(request, timeout=90) as response, NamedTemporaryFile(
                    dir=cache, suffix=".part", delete=False) as stream:
                tmp = Path(stream.name)
                copied = 0
                while chunk := response.read(1024 * 1024):
                    copied += len(chunk)
                    if copied > record["bytes"]:
                        raise ValueError("Response larger than locked source")
                    stream.write(chunk)
            verify(tmp, record)
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def canonical_profiles(cache=DEFAULT_CACHE):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    fields = ["symbol", "exchange", "local_timestamp", "bids[0].price", "asks[0].price", "bids[0].amount"]
    frames = []
    invalid = 0
    count = 0
    for record in manifest["files"]:
        path = cache / record["name"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}; acquire with python -m qlab.risk_data")
        verify(path, record)
        frame = pd.read_csv(path, usecols=fields).rename(columns={
            "bids[0].price": "bid", "asks[0].price": "ask", "bids[0].amount": "bid_size"})
        day = pd.Timestamp(record["date"], tz="UTC")
        stamp = pd.to_datetime(frame.local_timestamp, unit="us", utc=True)
        if (not stamp.is_monotonic_increasing or stamp.isna().any()
                or (stamp < day).any() or (stamp >= day + pd.Timedelta(days=1)).any()
                or not (frame.symbol == manifest["symbol"]).all()
                or not (frame.exchange == manifest["exchange"]).all()):
            raise ValueError(f"Unexpected instrument or receipt timestamps in {path.name}")
        numbers = frame[["bid", "ask", "bid_size"]]
        valid = (np.isfinite(numbers).all(axis=1) & (numbers > 0).all(axis=1)
                 & (frame.ask >= frame.bid))
        count += len(frame)
        invalid += int((~valid).sum())
        group = frame.loc[valid].assign(asset="bitstamp:BTCUSD", date=record["date"],
                                        receipt_time=stamp[valid])
        if group.empty:
            raise ValueError("No valid states in registered session")
        frames.append(summarize_quotes(group))
    desc = (f"The separate liquidity sample covers all {count:,} vendor-reconstructed book "
            f"updates on Bitstamp BTC/USD on January 1 and July 1 of 2021 through 2024. "
            f"The top-level validity checks excluded {invalid:,} rows. The archive groups rows "
            "by UTC receipt date. Price is USD per BTC and bid quantity is BTC. Sessions "
            "sample eight dates with sparse seasonal coverage. [Source metadata and checksums]"
            "(../../configs/risk-quotes.json) · [Provider schema]"
            "(https://docs.tardis.dev/downloadable-csv-files/data-types)")
    return pd.concat(frames, ignore_index=True), desc


def serialize_profiles(profiles, description):
    """Publish session-level aggregates only, in the original numeric precision."""
    document = {"schema_version": 1, "description": description,
                "columns": profiles.columns.tolist(), "rows": profiles.to_numpy().tolist()}
    return (json.dumps(document, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8")


def validate_profile_payload(payload):
    manifest = json.loads(PROFILE_MANIFEST.read_text(encoding="utf-8"))
    if hashlib.sha256(payload).hexdigest() != manifest["sha256_lf_utf8"]:
        raise ValueError("Aggregate liquidity profile SHA-256 mismatch")


def load_profiles(path=PROFILE_SNAPSHOT):
    # text mode normalizes platform-native Git checkout line endings before hashing
    payload = Path(path).read_text(encoding="utf-8").encode("utf-8")
    validate_profile_payload(payload)
    doc = json.loads(payload)
    if doc["schema_version"] != 1:
        raise ValueError("Unknown profile snapshot schema")
    return pd.DataFrame(doc["rows"], columns=doc["columns"]), doc["description"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--profiles-out", type=Path,
                        help="Verify and save the independently rederived aggregate snapshot")
    args = parser.parse_args()
    fetch(args.cache)
    if args.profiles_out is not None:
        from .daily import atomic_write
        payload = serialize_profiles(*canonical_profiles(args.cache))
        validate_profile_payload(payload)
        atomic_write(args.profiles_out, payload)
