"""Prepare CRSP CIZ exports without changing the downloads.

From the project root:
    python scripts/prepare_crsp.py data/raw/crsp_daily_2013-2025.csv.gz --output data/processed/main

Accepts one CSV/CSV.GZ, or all such files directly inside a directory.
An output directory must not already exist. Files are published only after
the complete run succeeds. This script does not select the investment universe.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sqlite3
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


COLUMNS = [
    "PERMNO", "SecInfoStartDt", "SecInfoEndDt", "HdrCUSIP", "PrimaryExch",
    "ConditionalType", "TradingStatusFlg", "USIncFlg", "IssuerType",
    "SecurityType", "SecuritySubType", "ShareType", "Ticker", "PERMCO",
    "DlyCalDt", "DlyDelFlg", "DlyPrc", "DlyPrcFlg", "DlyCap", "DlyRet",
    "DlyRetMissFlg", "DlyRetDurFlg", "ShrOut",
]
NUMERIC = ["DlyPrc", "DlyCap", "DlyRet", "ShrOut"]
FLAGS = [
    "DlyRetMissFlg", "DlyRetDurFlg", "DlyDelFlg", "SecurityType",
    "SecuritySubType", "ShareType", "PrimaryExch", "TradingStatusFlg",
]
SCHEMA = pa.schema([
    (name, pa.timestamp("ns") if name == "DlyCalDt"
     else pa.float64() if name in NUMERIC else pa.string())
    for name in COLUMNS
])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(project: Path) -> dict:
    """Git is optional. A commit plus dirty flag describes the working copy."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(project), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(project), "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        return {"commit": commit, "working_tree_dirty": bool(status.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "working_tree_dirty": None}


def input_files(source: Path) -> list[Path]:
    valid = lambda p: p.name.lower().endswith((".csv", ".csv.gz"))
    if source.is_file():
        files = [source] if valid(source) else []
    elif source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and valid(p))
    else:
        files = []
    if not files:
        raise ValueError(f"No CSV or CSV.GZ inputs found at {source}")
    return files


def validate_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Require the agreed extract schema; do not silently discard extra fields."""
    missing = sorted(set(COLUMNS) - set(raw.columns))
    extra = sorted(set(raw.columns) - set(COLUMNS))
    if missing or extra:
        raise ValueError(f"Extract schema differs. Missing: {missing}; extra: {extra}")
    raw = raw[COLUMNS].copy()
    if not raw["PERMNO"].str.fullmatch(r"[1-9][0-9]*").all():
        raise ValueError("PERMNO must be a nonempty positive integer identifier.")
    if not raw["DlyCalDt"].str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
        raise ValueError("DlyCalDt must be a nonempty YYYY-MM-DD date.")
    # Validate calendar dates before using their text representation as a key.
    pd.to_datetime(raw["DlyCalDt"], format="%Y-%m-%d", errors="raise")
    return raw


def new_rows(raw: pd.DataFrame, connection: sqlite3.Connection) -> pd.DataFrame:
    """Detect duplicates both within a chunk and across chunks/files.

    A temporary on-disk index stores each key and a SHA-256 fingerprint of
    ALL original fields. This keeps the full history out of Python memory.
    """
    unique = raw.drop_duplicates().reset_index(drop=True)
    conflicts = unique.duplicated(["PERMNO", "DlyCalDt"], keep=False)
    if conflicts.any():
        row = unique.loc[conflicts].iloc[0]
        raise ValueError(f"Conflicting duplicate key: {row['PERMNO']}, {row['DlyCalDt']}")
    permno_position = COLUMNS.index("PERMNO")
    date_position = COLUMNS.index("DlyCalDt")

    def entries():
        for position, row in enumerate(unique.itertuples(index=False, name=None)):
            serialized = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(serialized.encode("utf-8")).digest()
            yield position, row[permno_position], row[date_position], digest

    with connection:
        connection.execute("DELETE FROM incoming")
        connection.executemany("INSERT INTO incoming VALUES (?, ?, ?, ?)", entries())
        conflict = connection.execute(
            "SELECT i.permno, i.day FROM incoming i JOIN seen s "
            "ON i.permno=s.permno AND i.day=s.day "
            "WHERE i.fingerprint != s.fingerprint LIMIT 1"
        ).fetchone()
        if conflict:
            raise ValueError(f"Conflicting duplicate key: {conflict[0]}, {conflict[1]}")
        positions = [row[0] for row in connection.execute(
            "SELECT i.position FROM incoming i LEFT JOIN seen s "
            "ON i.permno=s.permno AND i.day=s.day "
            "WHERE s.permno IS NULL ORDER BY i.position"
        )]
        connection.execute(
            "INSERT OR IGNORE INTO seen "
            "SELECT permno, day, fingerprint FROM incoming"
        )
    return unique.iloc[positions].copy()


def convert_types(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["DlyCalDt"] = pd.to_datetime(
        data["DlyCalDt"], format="%Y-%m-%d", errors="raise"
    )
    for column in NUMERIC:
        # Only an empty numeric field is treated as missing. Flag values
        # such as NA and N/A remain literal text in their own columns.
        numbers = pd.to_numeric(data[column].replace("", pd.NA), errors="raise")
        data[column] = numbers.astype("Float64")
        values = data[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite numeric value in {column}.")
    return data


class Audit:
    def __init__(self):
        self.rows = 0
        self.securities = set()
        self.dates = set()
        self.missing = Counter()
        self.flags = {name: Counter() for name in FLAGS}
        self.missing_return_flags = Counter()
        self.delisting_rows = 0
        self.returns_below_minus_one = 0
        self.nonpositive_cap = 0

    def add(self, data: pd.DataFrame):
        self.rows += len(data)
        self.securities.update(data["PERMNO"].unique())
        self.dates.update(data["DlyCalDt"].dt.strftime("%Y-%m-%d").unique())
        for column in NUMERIC:
            self.missing[column] += int(data[column].isna().sum())
        for column in FLAGS:
            self.flags[column].update(data[column].value_counts().to_dict())
        self.missing_return_flags.update(
            data.loc[data["DlyRet"].isna(), "DlyRetMissFlg"].value_counts().to_dict()
        )
        self.delisting_rows += int(data["DlyDelFlg"].eq("Y").sum())
        self.returns_below_minus_one += int(data["DlyRet"].lt(-1).sum())
        self.nonpositive_cap += int(data["DlyCap"].le(0).sum())

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "distinct_securities": len(self.securities),
            "observed_dates": len(self.dates),
            "first_date": min(self.dates) if self.dates else None,
            "last_date": max(self.dates) if self.dates else None,
            "missing_numeric": dict(self.missing),
            "flag_counts": self.flags,
            "missing_return_flag_counts": dict(self.missing_return_flags),
            "delisting_rows": self.delisting_rows,
            "returns_below_minus_one": self.returns_below_minus_one,
            "nonpositive_market_cap_rows": self.nonpositive_cap,
        }


def prepare(source: Path, output: Path, chunksize: int = 100_000, source_record: Path | None = None) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    if chunksize < 1:
        raise ValueError("chunksize must be positive.")
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new run directory.")
    files = input_files(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "preparation_script_sha256": sha256_file(script),
        "software": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "pyarrow": pa.__version__,
        },
        "git": git_state(script.parents[1]),
        "chunksize": chunksize,
        "source_files": [],
        "scope": "Mechanical preparation; investment-universe filters are not applied.",
        "notes": [
            "Original downloads are unchanged.",
            "Duplicate comparison uses all original text fields, across files and chunks.",
            "Missing returns and delisting observations are retained.",
            "No return adjustment, filling, clipping or winsorization is performed.",
            "Observed-date counts do not certify a complete exchange calendar.",
            "Each Parquet file contains one calendar year but is not globally sorted.",
        ],
    }
    totals, yearly = Audit(), {}
    raw_rows = 0
    # Temporary files live beside the target, so a successful directory rename
    # publishes the complete output together. Failed runs leave no final output.
    with tempfile.TemporaryDirectory(prefix=".crsp-prep-", dir=output.parent) as temp:
        work = Path(temp)
        publish = work / "result"
        publish.mkdir()
        if source_record is not None:
            record = publish / "source_record.md"
            record.write_bytes(Path(source_record).read_bytes())
            report["source_record"] = {"name": record.name, "sha256": sha256_file(record)}
        with ExitStack() as stack:
            connection = sqlite3.connect(work / "duplicate-index.sqlite")
            stack.callback(connection.close)
            connection.execute("PRAGMA cache_size=-32768")
            connection.execute(
                "CREATE TABLE seen (permno TEXT, day TEXT, fingerprint BLOB, "
                "PRIMARY KEY (permno, day)) WITHOUT ROWID"
            )
            connection.execute(
                "CREATE TEMP TABLE incoming "
                "(position INTEGER, permno TEXT, day TEXT, fingerprint BLOB)"
            )
            writers = {}
            for file in files:
                before = file.stat()
                source_record = {
                    "name": file.name, "bytes": before.st_size,
                    "sha256": sha256_file(file),
                    "raw_rows": 0, "kept_rows": 0, "exact_duplicates_removed": 0,
                }
                print(f"Reading {file.name}", flush=True)
                reader = pd.read_csv(
                    file, dtype="string", keep_default_na=False,
                    encoding="utf-8-sig", chunksize=chunksize, on_bad_lines="error",
                )
                with reader:
                    for number, raw in enumerate(reader, start=1):
                        try:
                            raw = validate_raw(raw)
                            unique = new_rows(raw, connection)
                            data = convert_types(unique)
                        except (ValueError, TypeError) as error:
                            raise ValueError(f"{file.name}, chunk {number}: {error}") from error
                        raw_rows += len(raw)
                        source_record["raw_rows"] += len(raw)
                        source_record["kept_rows"] += len(data)
                        source_record["exact_duplicates_removed"] += len(raw) - len(data)
                        if data.empty:
                            continue
                        totals.add(data)
                        for year, group in data.groupby(data["DlyCalDt"].dt.year):
                            year = int(year)
                            if year not in writers:
                                yearly[year] = Audit()
                                writers[year] = pq.ParquetWriter(
                                    publish / f"crsp_daily_{year}.parquet",
                                    SCHEMA, compression="snappy",
                                )
                                stack.callback(writers[year].close)
                            yearly[year].add(group)
                            table = pa.Table.from_pandas(
                                group, schema=SCHEMA, preserve_index=False, safe=True
                            )
                            writers[year].write_table(table, row_group_size=50_000)
                        print(
                            f"  chunk {number}: {len(raw):,} read, {len(data):,} retained",
                            flush=True,
                        )
                after = file.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"Input changed during preparation: {file.name}")
                report["source_files"].append(source_record)
        if totals.rows == 0:
            raise ValueError("The inputs contain no observations.")
        report.update({
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "raw_rows": raw_rows,
            "exact_duplicates_removed": raw_rows - totals.rows,
            "total": totals.to_dict(),
            "years": {str(year): audit.to_dict() for year, audit in sorted(yearly.items())},
            "output_files": [
                {"name": file.name, "bytes": file.stat().st_size, "sha256": sha256_file(file)}
                for file in sorted(publish.glob("*.parquet"))
            ],
        })
        (publish / "audit.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # Recheck to avoid intentionally replacing a directory created mid-run.
        if output.exists():
            raise ValueError(f"Output appeared during the run: {output}")
        publish.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="One CSV/CSV.GZ or a directory of exports")
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--source-record", type=Path, help="Archive a copy of the WRDS query and vintage notes")
    args = parser.parse_args()
    try:
        report = prepare(args.source, args.output, args.chunksize, args.source_record)
    except (ValueError, OSError, pd.errors.ParserError) as error:
        parser.exit(1, f"Preparation stopped: {error}\n")
    total = report["total"]
    print(f"Saved {total['rows']:,} rows to {args.output}")
    print(f"Exact duplicate rows removed: {report['exact_duplicates_removed']:,}")
    print(f"Missing returns retained: {total['missing_numeric']['DlyRet']:,}")
    print(f"Delisting observations retained: {total['delisting_rows']:,}")
    print(f"Coverage: {total['first_date']} to {total['last_date']}")
    print("Review audit.json before applying investment-universe rules.")


if __name__ == "__main__":
    main()
