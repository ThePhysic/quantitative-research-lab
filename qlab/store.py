"""Indexed, versioned point-in-time queries for daily reference marks."""
import argparse
from contextlib import closing
from datetime import date
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


SCHEMA = """
CREATE TABLE IF NOT EXISTS batches(
    seq INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, source TEXT NOT NULL,
    sha256 TEXT NOT NULL, rows INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS marks(
    asset TEXT NOT NULL, date TEXT NOT NULL, available_at TEXT NOT NULL,
    close REAL NOT NULL CHECK(close > 0), batch_seq INTEGER NOT NULL REFERENCES batches(seq),
    PRIMARY KEY(asset, date, available_at)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS release_lookup ON marks(asset, available_at, date);
"""


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("availability and cutoffs require a timezone")
    return stamp.tz_convert("UTC").isoformat(timespec="nanoseconds")


def ingest(database, panel, name, source):
    """Append a named, content-identified batch atomically. Replays are idempotent.

    Distinct released values require distinct availability times. A backfilled
    historical release enters later ingestion snapshots only.
    """
    if not name or not source or panel.empty:
        raise ValueError("a named batch, source and observations are required")
    rows = []
    for asset, event, known, value in panel[["asset", "date", "available_at", "close"]].itertuples(index=False, name=None):
        event = pd.Timestamp(event)
        if (not isinstance(asset, str) or not asset or event.tzinfo is not None or pd.isna(event) or
                event != event.normalize() or not np.isfinite(value) or value <= 0):
            raise ValueError("invalid reference-mark observation")
        release = _utc(known)
        if release[:10] < event.date().isoformat():
            raise ValueError("availability precedes the observation date")
        rows.append((asset, event.date().isoformat(), release, float(value)))
    rows.sort()
    if any(a[:3] == b[:3] for a, b in zip(rows, rows[1:])):
        raise ValueError("duplicate observation and release within batch")
    digest = hashlib.sha256(json.dumps(rows, separators=(",",":"), allow_nan=False).encode()).hexdigest()
    with closing(sqlite3.connect(database, timeout=30)) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            found = conn.execute("SELECT seq,source,sha256 FROM batches WHERE name=?", (name,)).fetchone()
            if found is not None:
                if found[1:] != (source, digest):
                    raise ValueError("batch name is already bound to different content or provenance")
                return found[0]
            seq = conn.execute("INSERT INTO batches(name,source,sha256,rows) VALUES(?,?,?,?)",
                               (name, source, digest, len(rows))).lastrowid
            # A staging table keeps conflict detection and insertion set-based.
            conn.execute("CREATE TEMP TABLE stage(asset TEXT,date TEXT,available_at TEXT,close REAL)")
            conn.executemany("INSERT INTO stage VALUES(?,?,?,?)", rows)
            conflict = conn.execute("""
                SELECT s.asset,s.date FROM stage s JOIN marks m USING(asset,date,available_at)
                WHERE s.close != m.close LIMIT 1
            """).fetchone()
            if conflict:
                raise ValueError(f"conflicting values at the same release for {conflict}")
            conn.execute("""
                INSERT OR IGNORE INTO marks(asset,date,available_at,close,batch_seq)
                SELECT asset,date,available_at,close,? FROM stage
            """, (seq,))
        return seq


def history(database, asset, start, end, as_of, snapshot=None):
    """Latest eligible version per event date, optionally at a named ingestion snapshot."""
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if start > end:
        raise ValueError("start follows end")
    cutoff = _utc(as_of)
    # Open read-only: a mistyped path must not create an empty research store.
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+"?mode=ro", uri=True)) as conn:
        if snapshot is None:
            seq = conn.execute("SELECT max(seq) FROM batches").fetchone()[0]
        else:
            known = conn.execute("SELECT seq FROM batches WHERE name=?", (snapshot,)).fetchone()
            if known is None:
                raise ValueError(f"unknown snapshot {snapshot}")
            seq = known[0]
        sql = """
            SELECT date,asset,close,available_at FROM (
                SELECT *, ROW_NUMBER() OVER(PARTITION BY date ORDER BY available_at DESC) AS priority
                FROM marks WHERE asset=? AND date BETWEEN ? AND ? AND available_at<=? AND batch_seq<=?
            ) WHERE priority=1 ORDER BY date
        """
        result = pd.read_sql_query(sql, conn, params=(asset, start.isoformat(), end.isoformat(), cutoff, seq))
    result["date"] = pd.to_datetime(result.date)
    result["available_at"] = pd.to_datetime(result.available_at, utc=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("database", type=Path)
    query = sub.add_parser("query")
    query.add_argument("database", type=Path)
    for field in ("asset", "start", "end", "as_of"):
        query.add_argument(field)
    query.add_argument("--snapshot")
    args = parser.parse_args()
    if args.command == "build":
        from .daily import MANIFEST, load_daily
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        args.database.parent.mkdir(parents=True, exist_ok=True)
        number = ingest(args.database, load_daily(), manifest["dataset_id"], manifest["canonical_csv_sha256"])
        print(f"Verified snapshot {number}: {manifest['dataset_id']}")
    else:
        frame = history(args.database, args.asset, args.start, args.end, args.as_of, args.snapshot)
        print(frame.to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
