"""Run a synthetic example by default, or reproduce the thesis with local data."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RAW = "data/raw/crsp_daily_2013-2025.csv.gz"
FACTORS = "data/external/F-F_Research_Data_Factors_CSV.zip"
PREPARED = "data/processed/main"
SAMPLES = "data/samples/baseline"
RESULTS = "data/results/baseline"
SUMMARY = "data/summaries/baseline"
RATES = "data/external/monthly_rf.csv"
HALTS = "data/reconciled_halts.csv"

# Each script remains runnable on its own. New outputs never replace a prior run.
STEPS = {
    "prepare": ("prepare_crsp", RAW, "--output", PREPARED),
    "rates": ("prepare_rf", FACTORS),
    "halts": ("build_halt_file",),
    "samples": ("build_samples", "--config", "config/analysis_baseline.json",
                "--prepared", PREPARED, "--output", SAMPLES),
    "backtest": ("run_backtest", "--prepared", PREPARED, "--samples", SAMPLES,
                 "--confirmed-halts", HALTS, "--output", RESULTS),
    "summary": ("summarize_results", "--backtest", RESULTS, "--risk-free", RATES, "--output", SUMMARY),
    "check": ("check_performance",),
    "verify": ("check_baseline",),
    "comparisons": ("run_comparisons",),
    "export": ("export_paper_tables",),
}


def run(script, *args):
    print(f"\nRunning {script}.py", flush=True)
    env = os.environ.copy()
    # Many small matrix solves become slower if every call starts many BLAS threads.
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    command = [sys.executable, "-u", str(ROOT / "scripts" / f"{script}.py"), *args]
    status = subprocess.run(command, cwd=ROOT, env=env).returncode
    if status:
        raise SystemExit(status)


def demo():
    path = Path("data/demo")
    if (ROOT / path).exists():
        path = Path("data") / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f")
    run("run_analysis_demo", "--output", path)
    run("check_performance", "--backtest", path / "backtest", "--summary", path / "summary",
        "--risk-free", path / "synthetic_rf.csv")
    print(f"\nSynthetic example complete. See {path / 'summary' / 'performance.csv'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empirical", action="store_true", help="Run the full study using private inputs.")
    parser.add_argument("--start-at", choices=tuple(STEPS), help="Resume at this empirical step.")
    args = parser.parse_args()
    if not args.empirical:
        if args.start_at:
            parser.error("--start-at requires --empirical")
        demo()
        return
    first = args.start_at or "prepare"
    if first in ("prepare", "rates"):
        required = (RAW, FACTORS) if first == "prepare" else (FACTORS,)
        missing = [file for file in required if not (ROOT / file).is_file()]
        if missing:
            parser.error("Missing local inputs. See README.md for the schema and paths.\n" + "\n".join(missing))
    for label in list(STEPS)[list(STEPS).index(first):]:
        print(f"\nStudy step: {label}", flush=True)
        run(*STEPS[label])
    print("\nThesis outputs are in data/exports, data/summaries/baseline and data/comparisons.")


if __name__ == "__main__":
    main()
