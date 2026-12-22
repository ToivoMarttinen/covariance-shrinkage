"""Run the complete pipeline on synthetic data, clearly separate from CRSP."""
import argparse
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.demo import make_demo
from thesis_analysis.data import build_samples
from thesis_analysis.backtest import run_backtest
from thesis_analysis.reporting import summarize

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New demo directory (a dated folder is used if data/demo exists)")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("data/demo")
        if args.output.exists():
            args.output = Path("data") / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f")
    config = make_demo(args.output)
    prepared = args.output / "prepared"
    build_samples(prepared, args.output / "samples", config)
    run_backtest(prepared, args.output / "samples", args.output / "backtest")
    summarize(args.output / "backtest", args.output / "summary", args.output / "synthetic_rf.csv")
    print(f"SYNTHETIC DEMO finished in {args.output}. These are not thesis findings.")

if __name__ == "__main__":
    main()
