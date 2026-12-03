"""Acquire, validate and query a frozen Federal Reserve daily FX panel."""
from __future__ import annotations

import argparse
import bisect
import csv
from datetime import date, timedelta
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/snapshots/h10-2001-2025.csv.gz"
MANIFEST = ROOT / "configs/daily.json"
CACHE = ROOT / "data/raw"
START, END = date(2001, 1, 1), date(2025, 12, 31)
SOURCES = {
    "h10.zip": "https://www.federalreserve.gov/releases/h10/data/FRB_h10_xml.zip",
    "h10-calendar.json": "https://www.federalreserve.gov/releases/h10/releaseDates.json",
}
# FRED identifier -> (Board SDMX daily series, currency, invert source quote)
SERIES = {
    "DEXUSEU": ("RXI$US_N.B.EU", "EUR", False),
    "DEXUSUK": ("RXI$US_N.B.UK", "GBP", False),
    "DEXUSAL": ("RXI$US_N.B.AL", "AUD", False),
    "DEXCAUS": ("RXI_N.B.CA", "CAD", True),
    "DEXJPUS": ("RXI_N.B.JA", "JPY", True),
    "DEXSZUS": ("RXI_N.B.SZ", "CHF", True),
}


def publication_day(observation, releases):
    """UTC date on which a current-vintage observation becomes eligible."""
    monday = observation + timedelta(days=7 - observation.weekday())
    if date(2006, 5, 22) <= observation and monday < date(2009, 1, 5):
        return monday + timedelta(days=4)
    start = bisect.bisect_left(releases, monday)
    end = bisect.bisect_left(releases, monday + timedelta(days=7))
    if start >= len(releases):
        raise ValueError(f"No subsequent H.10 release date for {observation}")
    # Multiple dates can share a release week, including weather delays.
    release = releases[max(start, end - 1)]
    if release > monday + timedelta(days=21):
        raise ValueError(f"Incomplete weekly release calendar near {observation}")
    return release + timedelta(days=1)


def canonical_csv(xml_archive, calendar):
    """Serialize observed source quotes and declared absences on a weekday grid."""
    with ZipFile(xml_archive) as archive, archive.open("H10_data.xml") as stream:
        root = ElementTree.parse(stream).getroot()
    with open(calendar, encoding="utf-8-sig") as f:
        years = json.load(f)
    releases = sorted({date(int(s[:4]), int(s[4:6]), int(s[6:8]))
                       for year in years for month in year["Months"] for s in month["Dates"]})
    assets = {v[0]: asset for asset, v in SERIES.items()}
    raw = {}
    for node in root.findall(".//{*}Series"):
        asset = assets.get(node.get("SERIES_NAME"))
        if asset is None:
            continue
        if (asset in raw or node.get("FREQ") != "9" or node.get("UNIT") != "Currency"
                or node.get("CURRENCY") != SERIES[asset][1] or node.get("UNIT_MULT") != "1"):
            raise ValueError(f"Unexpected SDMX metadata for {asset}")
        observations = {}
        for item in node.findall("{*}Obs"):
            stamp = date.fromisoformat(item.attrib["TIME_PERIOD"])
            if not START <= stamp <= END:
                continue
            if stamp in observations or stamp.weekday() >= 5:
                raise ValueError(f"Duplicate or weekend observation for {asset} on {stamp}")
            status = item.attrib["OBS_STATUS"]
            if status == "ND":
                observations[stamp] = ""
            elif status == "A":
                value = item.attrib["OBS_VALUE"]
                if not np.isfinite(float(value)) or float(value) <= 0:
                    raise ValueError(f"Invalid exchange rate on {stamp}")
                observations[stamp] = value
            else:
                raise ValueError(f"Unknown observation status {status!r}")
        raw[asset] = observations
    weekdays = pd.bdate_range(START, END).date
    if set(raw) != set(SERIES) or any(set(v) != set(weekdays) for v in raw.values()):
        raise ValueError("Incomplete fixed-range weekday grid in daily archive")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["date", "available_at", *SERIES])
    for day in weekdays:
        ready = publication_day(day, releases).isoformat() + "T12:00:00Z"
        writer.writerow([day.isoformat(), ready, *(raw[asset][day] for asset in SERIES)])
    return buf.getvalue().encode("ascii")


def _verified_payload(path):
    with gzip.open(path, "rb") as stream:
        payload = stream.read()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if hashlib.sha256(payload).hexdigest() != manifest["canonical_csv_sha256"]:
        raise ValueError("Daily snapshot differs from the frozen canonical SHA-256")
    return payload


def load_daily(path=SNAPSHOT):
    """Naive mark date, identifier, USD per foreign unit, and UTC availability."""
    wide = pd.read_csv(io.BytesIO(_verified_payload(path)))
    wide["date"] = pd.to_datetime(wide["date"], format="%Y-%m-%d")
    wide["available_at"] = pd.to_datetime(wide["available_at"], utc=True)
    if (wide.columns.tolist() != ["date", "available_at", *SERIES] or wide.date.duplicated().any()
            or not wide.date.is_monotonic_increasing or wide.available_at.isna().any()):
        raise ValueError("Bad daily snapshot schema or order")
    long = wide.melt(id_vars=["date", "available_at"], var_name="asset", value_name="source_rate").dropna()
    invert = long.asset.isin([a for a, (_, _, inv) in SERIES.items() if inv])
    long["close"] = long.source_rate.where(~invert, 1.0 / long.source_rate)
    if (not np.isfinite(long.close).all() or (long.close <= 0).any()
            or (long.available_at <= long.date.dt.tz_localize("UTC")).any()):
        raise ValueError("Invalid daily mark or availability")
    return long[["date", "asset", "close", "available_at"]].sort_values(["date", "asset"]).reset_index(drop=True)


def as_of(daily, decision_time):
    """Latest published observations at a timezone-aware decision time."""
    cutoff = pd.Timestamp(decision_time)
    if cutoff.tzinfo is None:
        raise ValueError("Specify an explicit timezone for a decision")
    observed = daily.loc[daily.available_at <= cutoff]
    if observed.duplicated(["asset", "date", "available_at"]).any():
        raise ValueError("Ambiguous observations share an asset, date and availability")
    observed = observed.sort_values(["asset", "date", "available_at"])
    return observed.drop_duplicates("asset", keep="last").reset_index(drop=True)


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(payload)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def rebuild(cache, out, download):
    for name, url in SOURCES.items():
        path = cache / name
        if download and not path.exists():
            request = Request(url, headers={"User-Agent": "quantitative-research-lab/1.0"})
            with urlopen(request, timeout=60) as response:
                atomic_write(path, response.read())
    payload = canonical_csv(cache / "h10.zip", cache / "h10-calendar.json")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if hashlib.sha256(payload).hexdigest() != manifest["canonical_csv_sha256"]:
        raise ValueError("The source changed within the frozen panel. Use the bundled snapshot.")
    packed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=packed, mtime=0) as stream:
        stream.write(payload)
    atomic_write(out, packed.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="verify", choices=["verify", "fetch", "rebuild"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    if args.command != "verify":
        rebuild(args.cache, args.snapshot, download=args.command == "fetch")
    daily = load_daily(args.snapshot)
    print(f"{len(daily):,} observed marks, {daily.asset.nunique()} assets, "
          f"{daily.date.min().date()} to {daily.date.max().date()}")


if __name__ == "__main__":
    main()
