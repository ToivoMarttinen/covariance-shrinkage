"""Create performance tables, plots and paired bootstrap intervals."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.reporting import summarize

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--risk-free", type=Path,
                        help="US monthly Fama/French factors ZIP/CSV or month,rf decimal CSV")
    args = parser.parse_args()
    report = summarize(args.backtest, args.output, args.risk_free)
    print(f"Tables and figures saved in {args.output}")
    print(report["sharpe_status"])

if __name__ == "__main__":
    main()
