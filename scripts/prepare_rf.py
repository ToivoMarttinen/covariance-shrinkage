"""Convert the US monthly Fama/French factors file to decimal monthly risk-free rates."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.common import read_config
from thesis_analysis.reporting import load_risk_free


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Fama/French monthly factors CSV or ZIP")
    parser.add_argument("--config", type=Path, default=Path("config/analysis_baseline.json"))
    parser.add_argument("--output", type=Path, default=Path("data/external/monthly_rf.csv"))
    args = parser.parse_args()
    config = read_config(args.config)
    dates = pd.date_range(config["start"], config["end"], freq="MS")
    rates = load_risk_free(args.source, dates)
    if not isinstance(rates.index, pd.PeriodIndex):
        raise ValueError("Supply the monthly factors file.")
    frame = pd.DataFrame({"month": rates.index.astype(str), "rf": rates.to_numpy()})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False, lineterminator="\n")
    print(f"Saved {len(frame)} monthly risk-free rates in {args.output}.")


if __name__ == "__main__":
    main()
