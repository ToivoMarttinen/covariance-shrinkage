"""Configuration, provenance and safe output helpers."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile

import pandas as pd


DEFAULTS = {
    "start": "2015-01-01",
    "end": "2025-12-31",
    "universe_sizes": [50, 100, 150, 200],
    "lookbacks": [252],
    "long_only": False,
    "one_share_class_per_company": False,
    "information_lag_sessions": 1,
    "min_daily_variance": 0.0,
    "candidate_batch_size": 500,
    "bootstrap_repetitions": 5000,
    "bootstrap_block_length": 21,
    "seed": 200411,
    "synthetic_demo": False,
}


def read_config(path):
    supplied = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    config = DEFAULTS | supplied
    start, end = pd.Timestamp(config["start"]), pd.Timestamp(config["end"])
    if start > end or start.day != 1 or end != end + pd.offsets.MonthEnd(0):
        raise ValueError("Use full calendar months: start on day 1, end on the final day.")
    for field, minimum in [("universe_sizes", 2), ("lookbacks", 3)]:
        values = config[field]
        if not isinstance(values, list) or not values or any(
            type(x) is not int or x < minimum for x in values
        ):
            raise ValueError(f"{field} must be a nonempty list of integers >= {minimum}.")
        config[field] = sorted(set(values))
    for field in ["long_only", "one_share_class_per_company", "synthetic_demo"]:
        if type(config[field]) is not bool:
            raise ValueError(f"{field} must be true or false.")
    for field in ["information_lag_sessions", "candidate_batch_size",
                  "bootstrap_repetitions", "bootstrap_block_length"]:
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer.")
    floor = config["min_daily_variance"]
    if type(floor) not in (int, float) or not math.isfinite(floor) or floor < 0:
        raise ValueError("min_daily_variance must be finite and nonnegative.")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if config["bootstrap_repetitions"] < 2:
        raise ValueError("At least two bootstrap repetitions are required.")
    return config


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def provenance(config):
    root = Path(__file__).resolve().parents[1]
    git = {"commit": None, "working_tree_dirty": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        git = {"commit": commit, "working_tree_dirty": bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        pass
    code = sorted((root / "thesis_analysis").glob("*.py"))
    code += sorted((root / "scripts").glob("*.py"))
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "git": git,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in [
            "numpy", "pandas", "pyarrow", "scipy", "exchange-calendars", "matplotlib"
        ]},
        "code_sha256": {str(path.relative_to(root)): sha256(path) for path in code},
    }


@contextmanager
def new_output(path):
    """Publish a complete new directory; never overwrite existing results."""
    target = Path(path).resolve()
    if target.exists():
        raise ValueError(f"Output already exists: {target}. Choose a new run folder.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".analysis-", dir=target.parent) as temp:
        work = Path(temp) / "result"
        work.mkdir()
        yield work
        if target.exists():
            raise ValueError(f"Output appeared during the run: {target}")
        work.rename(target)


def verify_files(folder, records):
    for record in records:
        path = Path(folder) / record["name"]
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"Input changed or is missing: {path}")


def file_records(folder, pattern):
    return [{"name": p.name, "sha256": sha256(p)} for p in sorted(Path(folder).glob(pattern))]
