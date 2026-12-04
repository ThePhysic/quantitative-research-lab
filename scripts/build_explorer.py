"""Build the research explorer from a whitelist of checksummed aggregates."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = "0e5f9e72c89ac66b9fd43f865aa2be8219a0edab"
FIGURES = {
    "fx.png": "reports/mean/results.png",
    "micro.png": "reports/micro/brier.png",
    "risk.png": "reports/risk/basket.png",
}
SITE_FILES = ("index.html", "styles.css", "explorer.js", "social-preview.png")


def read_frozen(path, catalog):
    raw = (ROOT / path).read_bytes()
    if not path.endswith(".png"):
        raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != catalog[path]:
        raise ValueError(f"Frozen evidence differs: {path}")
    return raw


def execution_totals(rows):
    totals = defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
    for row in rows:
        group = totals[row["asset"], row["scenario"]]
        for index, field in enumerate(
            ("entries", "depth_limited_entries", "terminal_positions")
        ):
            group[index] += int(row[field])
        group[3] += float(row["pnl_usd"])
        group[4] += float(row["bought_usd"])
    return [
        dict(
            asset=asset,
            scenario=scenario,
            entries=n,
            partial=partial,
            open=opened,
            pnl=pnl,
            bp=10_000 * pnl / bought if bought else None,
        )
        for (asset, scenario), (n, partial, opened, pnl, bought) in sorted(
            totals.items()
        )
    ]


def build(destination):
    catalog = json.loads(
        (ROOT / "configs/experiments.json").read_text(encoding="utf-8")
    )["sha256"]

    def data(path):
        return json.loads(read_frozen(path, catalog))

    def rows(path):
        return csv.DictReader(read_frozen(path, catalog).decode().splitlines())

    fx = data("reports/mean/study.json")
    archive = data("reports/mean/vintage.json")
    micro = data("reports/micro/summary.json")
    risk = data("reports/risk/scores.json")
    calibration = data("reports/risk/p6-v1.json")
    projected = {
        "revision": EVIDENCE,
        "fx": {key: fx[key] for key in ("tests", "errors", "asset_year_errors")},
        "fxVintage": archive["audited_fit_and_evaluation"]["tests"],
        "micro": micro["comparisons"],
        "microTrials": [
            {
                key: row[key]
                for key in (
                    "phase",
                    "date",
                    "asset",
                    "mode",
                    "horizon",
                    "model",
                    "n",
                    "brier",
                    "balanced_accuracy",
                    "up_frequency",
                    "up_probability",
                )
            }
            for row in rows("reports/micro/trials.csv")
        ],
        "execution": execution_totals(rows("reports/micro/execution.csv")),
        "bothClocks": execution_totals(
            dict(row, scenario="both_clocks")
            for row in micro["exploratory_both_clock_one_bp"]
        ),
        "risk": risk["primary"],
        "riskScores": risk["scores"],
        "riskVintage": risk["vintage_sensitivity"],
        "riskProfiles": calibration["profiles"],
        "stress": calibration["stress_scenarios"],
        "liquidity": calibration["liquidity"]["profiles"],
    }
    destination.mkdir(parents=True, exist_ok=False)
    for name in SITE_FILES:
        shutil.copyfile(ROOT / "explorer" / name, destination / name)
    for name, source in FIGURES.items():
        (destination / name).write_bytes(read_frozen(source, catalog))
    (destination / "evidence.json").write_text(
        json.dumps(projected, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
