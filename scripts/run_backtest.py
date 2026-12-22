"""Estimate three strategies and simulate monthly holdings."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.backtest import run_backtest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmed-halts", type=Path, help="CSV of independently documented single-session trading halts")
    args = parser.parse_args()
    run_backtest(args.prepared, args.samples, args.output, args.confirmed_halts)
    print(f"Backtest saved in {args.output}")

if __name__ == "__main__":
    main()
