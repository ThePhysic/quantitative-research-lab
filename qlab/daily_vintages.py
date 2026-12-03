"""Compare the locked SDMX panel to separately archived original H.10 weekly releases."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from decimal import Decimal
import gzip
import hashlib
from html import unescape
import io
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from .daily import ROOT, SERIES, SNAPSHOT, _verified_payload, atomic_write

BASE = "https://www.federalreserve.gov/releases/h10/"
COUNTRIES = {
    "AUSTRALIA": ("DEXUSAL", "DOLLAR", True),
    "EMU MEMBERS": ("DEXUSEU", "EURO", True),
    "UNITED KINGDOM": ("DEXUSUK", "POUND", True),
    "CANADA": ("DEXCAUS", "DOLLAR", False),
    "JAPAN": ("DEXJPUS", "YEN", False),
    "SWITZERLAND": ("DEXSZUS", "FRANC", False),
}


def target_sample():
    wide = pd.read_csv(io.BytesIO(_verified_payload(SNAPSHOT)), keep_default_na=False, dtype=str)
    days = pd.to_datetime(wide.date)
    # First complete Mon–Fri calendar week of April and October in 2015–19.
    monday = days - pd.to_timedelta(days.dt.weekday, unit="D")
    development = (monday.dt.year.between(2015, 2019) & monday.dt.month.isin([4, 10])
                   & (monday.dt.day <= 7))
    heldout = days.dt.year.between(2020, 2025)
    selected = wide.loc[development | heldout].copy()
    selected["split"] = ["development" if s[:4] < "2020" else "held_out" for s in selected.date]
    selected["release"] = (pd.to_datetime(selected.available_at, utc=True).dt.date - timedelta(days=1))
    return selected


def issue_dates(html, release):
    pattern = r"([A-Za-z]+\s+\d{1,2},\s*\d{4})"
    printed = re.search(r"Release Date:\s*" + pattern, html, re.I)
    title_tag = re.search(r"<title>(.*?)</title>", html, re.I | re.S)
    title_match = re.search(pattern, title_tag[1]) if title_tag else None
    if not printed:
        raise ValueError("Missing release masthead")
    masthead = datetime.strptime(printed[1], "%B %d, %Y").date()
    title = datetime.strptime(title_match[1], "%B %d, %Y").date() if title_match else masthead
    if abs((title - release).days) > 3 or (not title_match and masthead != release):
        raise ValueError("Unexpected archive identifier vs title or masthead")
    if abs((masthead - title).days) > 45:
        raise ValueError("Unexpectedly distant revision date on weekly issue")
    return title, masthead


def parse_release(html, release):
    issue_dates(html, release)
    days = []
    values = {}
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr\s*>", html, re.S | re.I):
        cells = [unescape(re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]\s*>", row, re.S | re.I)]
        if not cells:
            continue
        if cells[:2] == ["COUNTRY", "CURRENCY"]:
            for label in cells[2:]:
                month, day = label.replace(".", "").split()
                month = datetime.strptime(month[:3], "%b").month
                d = date(release.year, month, int(day))
                if d >= release:
                    d = d.replace(year=release.year - 1)
                if not 1 <= (release - d).days <= 21:
                    raise ValueError("Unexpected vintage table date")
                days.append(d.isoformat())
            continue
        country = cells[0].lstrip("*").strip()
        if country not in COUNTRIES:
            continue
        asset, unit, usd_per_foreign = COUNTRIES[country]
        if (len(days) != 5 or len(cells) != 2 + len(days) or cells[1] != unit
                or cells[0].startswith("*") != usd_per_foreign):
            raise ValueError(f"Unexpected number of columns or quote units for {country}")
        for day, raw in zip(days, cells[2:]):
            key = day, asset
            if key in values:
                raise ValueError(f"Duplicate vintage cell {key}")
            if raw == "ND":
                values[key] = None
            else:
                rate = Decimal(raw)
                if not rate.is_finite() or rate <= 0:
                    raise ValueError("Invalid archived rate")
                values[key] = rate
    if len(values) != len(SERIES) * 5:
        raise ValueError("Missing one or more currency rows from weekly vintage")
    return values


def fetch_release(release, cache):
    label = release.strftime("%Y%m%d")
    path = cache / (label + ".html.gz")
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as stream:
            html = stream.read()
            return parse_release(html, release), issue_dates(html, release)
    request = Request(BASE + label + "/", headers={"User-Agent": "quantitative-research-lab vintage audit/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                payload = response.read()
            html = payload.decode("utf-8", errors="replace")
            values = parse_release(html, release)
            atomic_write(path, gzip.compress(payload, mtime=0))
            time.sleep(.3)
            return values, issue_dates(html, release)
        except (URLError, TimeoutError) as err:
            if attempt == 2 or (isinstance(err, HTTPError) and err.code not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("Unreachable")


def audit(cache, workers=3):
    selected = target_sample()
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four parallel archive readers")
    releases = sorted(set(selected.release))
    tally = {s: dict(expected_cells=0, matched_observed=0, matched_no_data=0,
                     discrepancies=0, covered_dates=0, observed_joint_dates=0,
                     earlier_than_archived_page=0, earlier_than_title_day_end=0, unavailable_cells=0) for s in ("development", "held_out")}
    issues = []
    mismatches = []
    timing_overrides = []

    def read(issue):
        try:
            return fetch_release(issue, cache), None
        except (ValueError, OSError, ArithmeticError) as err:
            return ({}, None), f"{type(err).__name__}: {err}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for issue, ((original, page_dates), error) in zip(releases, pool.map(read, releases)):
            subset = selected.loc[selected.release == issue]
            split = subset.split.iloc[0]
            summary = tally[split]
            summary["expected_cells"] += len(SERIES) * len(subset)
            record = {"issue": issue.isoformat(), "split": split}
            if error:
                record["error"] = error
            else:
                title, masthead = page_dates
                documented = max(issue, title, masthead)
                record["printed_issue_title_date"] = str(title)
                record["printed_masthead_date"] = str(masthead)
                record["documented_available_at"] = str(documented + timedelta(days=1)) + "T12:00:00Z"
                if documented > issue:
                    timing_overrides.append({
                        "issue_url": BASE + issue.strftime("%Y%m%d") + "/",
                        "all_table_dates": sorted({day for day, _ in original}),
                        "modeled_available_at": str(issue + timedelta(days=1)) + "T12:00:00Z",
                        "archive_available_at": record["documented_available_at"]})
                rows = [(day, asset, str(rate) if rate is not None else "ND")
                        for (day, asset), rate in sorted(original.items())]
                record["table_sha256"] = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
            issues.append(record)
            for row in subset.itertuples(index=False):
                day = str(row.date)
                complete = all((day, asset) in original for asset in SERIES)
                summary["covered_dates"] += int(complete)
                if complete and all(original[day, asset] is not None for asset in SERIES):
                    summary["observed_joint_dates"] += 1
                # Noon UTC of the next calendar day is after the entire US Eastern publication date.
                if complete:
                    modeled = pd.Timestamp(row.available_at)
                    summary["earlier_than_archived_page"] += int(modeled < pd.Timestamp(
                        record["documented_available_at"]))
                    summary["earlier_than_title_day_end"] += int(modeled < pd.Timestamp(
                        title + timedelta(days=1), tz="America/New_York"))
                for asset in SERIES:
                    if (day, asset) not in original:
                        summary["unavailable_cells"] += 1
                        continue
                    vintage = original[day, asset]
                    raw = getattr(row, asset)
                    frozen = Decimal(raw) if raw else None
                    if vintage != frozen:
                        summary["discrepancies"] += 1
                        mismatches.append(dict(date=day, asset=asset, release=str(issue),
                            dated_rate=str(vintage), snapshot_rate=str(frozen),
                            quoted_units=(SERIES[asset][1] + " per USD" if SERIES[asset][2] else "USD per " + SERIES[asset][1]),
                            issue_url=BASE + issue.strftime("%Y%m%d") + "/"))
                    else:
                        field = "matched_no_data" if frozen is None else "matched_observed"
                        summary[field] += 1
    return {
        "audit_version": 1, "source_url_template": BASE + "{YYYYMMDD}/",
        "sample": "Every 2020–2025 weekday and the first full April and October weeks in 2015–2019",
        "unit": "Original Board quote units, checked by exact decimal equality before inversion",
        "publication_check": "Dated issue masthead, observation-day table headers and modeled eligibility after that US Eastern calendar date",
        "tally": tally, "issues": issues, "rate_discrepancies": mismatches,
        "conservative_timing_overrides": timing_overrides,
    }


AUDIT_RECORD = ROOT / "data/manifests/daily-vintage-audit.json"


def load_audited_daily():
    """Sensitivity panel with documented archival rates and conservative revision dates.

    Observations outside the audit keep their current-vintage values and modeled
    availability. This is a robustness panel, not an all-dates vintage archive.
    """
    from .daily import load_daily

    daily = load_daily()
    record = json.loads(AUDIT_RECORD.read_text(encoding="utf-8"))
    for change in record["rate_discrepancies"]:
        asset = change["asset"]
        mask = (daily.date == pd.Timestamp(change["date"])) & (daily.asset == asset)
        if mask.sum() != 1 or change["dated_rate"] == "None":
            raise ValueError("Version adjustment would change the frozen panel universe")
        current = float(change["snapshot_rate"])
        expected = 1 / current if SERIES[asset][2] else current
        if daily.loc[mask, "close"].iloc[0] != expected:
            raise ValueError("Frozen mark differs from the rate named in the vintage audit")
        source = float(change["dated_rate"])
        daily.loc[mask, "close"] = 1 / source if SERIES[asset][2] else source
    for shift in record["conservative_timing_overrides"]:
        mask = daily.date.isin(pd.to_datetime(shift["all_table_dates"]))
        if not (daily.loc[mask, "available_at"] == pd.Timestamp(shift["modeled_available_at"])).all():
            raise ValueError("Availability convention differs from the vintage audit")
        daily.loc[mask, "available_at"] = pd.Timestamp(shift["archive_available_at"])
    return daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/raw/h10-weekly")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/h10-vintage-audit.json")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = audit(args.cache, args.workers)
    atomic_write(args.out, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps(result["tally"], indent=2))
    if any(v["unavailable_cells"] for v in result["tally"].values()):
        raise SystemExit("Some dated releases were unavailable. Inspect the output and retry the same cache.")


if __name__ == "__main__":
    main()
