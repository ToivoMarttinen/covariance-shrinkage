"""Reconstruct the three one-session trading halts from local CRSP files."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.backtest import confirmed_halt_marks
from thesis_analysis.common import read_config
from thesis_analysis.data import PreparedData, RETURN_COLUMNS, trading_sessions


# The dates are fixed in the study. Resolve identifiers in the user's data vintage.
EPISODES = (("VRTX", "2015-05-12"), ("REGN", "2015-06-09"), ("BIIB", "2020-11-06"))


def reconcile(store, sessions, episodes=EPISODES):
    rows = []
    for ticker, day in episodes:
        halt = pd.Timestamp(day)
        pos = sessions.get_indexer([halt])[0]
        if pos < 1 or pos + 1 >= len(sessions):
            raise ValueError(f"{day} must be bracketed by trading sessions.")
        before, reopen = sessions[pos - 1], sessions[pos + 1]
        snapshot = store.read(before, columns=["PERMNO", "Ticker", "DlyCalDt"])
        matches = snapshot.loc[snapshot.Ticker.eq(ticker), "PERMNO"]
        if len(matches) != 1:
            raise ValueError(f"Expected one security for {ticker} before {day}, found {len(matches)}.")
        identifier = matches.iloc[0]
        history = store.read(before, reopen, permnos=[identifier],
                             columns=RETURN_COLUMNS + ["DlyPrc", "DlyPrcFlg"])
        episode = {"PERMNO": identifier, "halt_date": halt, "reopen_date": reopen}
        confirmed_halt_marks(pd.DataFrame([episode]), history, sessions)
        rows.append(episode)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/processed/main"))
    parser.add_argument("--config", type=Path, default=Path("config/analysis_baseline.json"))
    parser.add_argument("--output", type=Path, default=Path("data/reconciled_halts.csv"))
    args = parser.parse_args()
    sessions = trading_sessions(read_config(args.config))
    frame = reconcile(PreparedData(args.prepared), sessions)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(f"Verified {len(frame)} halt and reopening pairs. Wrote {args.output}.")


if __name__ == "__main__":
    main()
