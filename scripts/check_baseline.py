"""Independent checks for the fixed 2015-2025 baseline.

Use cumulative security wealth, direct linear solves and sums of circular
blocks to cross-check the production backtest, eigensolver and bootstrap.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


SIZES = (50, 100, 150, 200)
CHECK_MONTHS = {"2015-01", "2018-12", "2020-03", "2022-06", "2025-12"}


def check_returns(daily, weights, prepared, samples, windows, halts):
    worst = 0.0
    for window in windows:
        ids = pd.read_parquet(samples / window["members_file"]).PERMNO.tolist()
        days = daily.loc[window["first_return_date"]:window["last_return_date"]].index
        year = ds.dataset(prepared / f"crsp_daily_{days[0].year}.parquet", format="parquet")
        date = ds.field("DlyCalDt")
        predicate = (ds.field("PERMNO").isin(ids) & (date >= days[0].to_pydatetime())
                     & (date <= days[-1].to_pydatetime()))
        raw = year.to_table(columns=["DlyCalDt", "PERMNO", "DlyRet", "DlyDelFlg"],
                            filter=predicate).to_pandas()
        returns = raw.pivot(index="DlyCalDt", columns="PERMNO", values="DlyRet").reindex(
            index=days, columns=ids
        )
        for h in halts.itertuples():
            if h.halt_date in days and h.PERMNO in ids:
                if pd.notna(returns.loc[h.halt_date, h.PERMNO]) or not np.isfinite(
                    returns.loc[h.reopen_date, h.PERMNO]
                ):
                    raise ValueError("Unexpected return coverage at a halt.")
                returns.loc[h.halt_date, h.PERMNO] = 0.0
        # The last observed payoff remains unchanged after each terminal return.
        for event in raw.loc[raw.DlyDelFlg.eq("Y")].itertuples():
            returns.loc[returns.index > event.DlyCalDt, event.PERMNO] = 0.0
        fills = weights.loc[weights.month.eq(window["month"])].pivot(
            index="PERMNO", columns=["n", "strategy"], values="filled_weight"
        ).reindex(columns=daily.columns).fillna(0.0)
        active = fills.index[fills.ne(0).any(axis=1) & (fills.index != "CASH")]
        r = returns.loc[:, active]
        if not np.isfinite(r.to_numpy()).all():
            raise ValueError("An active position has a missing return.")
        wealth = (1 + r).cumprod().to_numpy() @ fills.loc[active].to_numpy() + fills.loc["CASH"].to_numpy()
        previous = np.vstack([np.ones(wealth.shape[1]), wealth[:-1]])
        reconstructed = wealth / previous - 1
        reported = daily.loc[days].to_numpy()
        np.testing.assert_allclose(reconstructed, reported, rtol=1e-10, atol=1e-13)
        worst = max(worst, np.max(np.abs(reconstructed - reported)))
    print(f"Checked {daily.size:,} daily portfolio returns. Maximum absolute error {worst:.3g}.")


def direct_estimates(x):
    """Compute shrinkage moments one observation at a time."""
    x = x - x.mean(axis=0)
    t, n = x.shape
    sample = x.T @ x / t
    sd = np.sqrt(np.diag(sample))
    scales = np.outer(sd, sd)
    mean_corr = (sample / scales)[np.triu_indices(n, 1)].mean()
    target = mean_corr * scales
    np.fill_diagonal(target, np.diag(sample))
    pi = np.zeros_like(sample)
    theta = np.zeros_like(sample)
    for row in x:
        z = np.outer(row, row) - sample
        pi += z * z / t
        theta += (row ** 2 - sd ** 2)[:, None] * z / t
    term = theta * sd[None, :] / sd[:, None]
    rho = np.trace(pi) + mean_corr * (term.sum() - np.trace(term))
    intensity = np.clip((pi.sum() - rho) / (t * np.square(sample - target).sum()), 0., 1.)
    return {"sample": sample, "shrunk": (1 - intensity) * sample + intensity * target, "target": target}


def check_fits(samples, windows, weights, conditions):
    checked = set()
    for window in windows:
        month = window["month"]
        if month not in CHECK_MONTHS:
            continue
        checked.add(month)
        sample = pd.read_parquet(samples / window["returns_file"]).set_index("date")
        for n in SIZES:
            for key, matrix in direct_estimates(sample.iloc[:, :n].to_numpy()).items():
                recorded = conditions.loc[(month, n, key), "condition_number"]
                np.testing.assert_allclose(np.linalg.cond(matrix), recorded, rtol=1e-7)
                if key == "target":
                    continue
                strategy = "sample_gmv" if key == "sample" else "shrinkage_gmv"
                group = weights.loc[weights.month.eq(month) & weights.n.eq(n)
                                    & weights.strategy.eq(strategy)].set_index("PERMNO")
                vector = np.linalg.solve(matrix, np.ones(n))
                actual = group.loc[sample.columns[:n], "target_weight"].to_numpy()
                np.testing.assert_allclose(actual, vector / vector.sum(), atol=1e-8, rtol=1e-7)
    if checked != CHECK_MONTHS:
        raise ValueError("Missing selected dates for the independent estimation check.")
    print("Verified 60 condition numbers and 40 GMV weight vectors across five formation dates.")


def check_intervals(daily, summary):
    keys = [(n, strategy) for n in SIZES for strategy in ("sample_gmv", "shrinkage_gmv")]
    panel = daily.loc[:, keys].to_numpy()
    length, block = len(panel), 21
    blocks = (length + block - 1) // block
    last = length - (blocks - 1) * block
    extended = np.concatenate([panel, panel[:block]])
    moments = np.column_stack([extended, extended ** 2])
    cumulative = np.vstack([np.zeros(moments.shape[1]), np.cumsum(moments, axis=0)])
    start = np.arange(length)
    full = cumulative[start + block] - cumulative[start]
    tail = cumulative[start + last] - cumulative[start]
    rng = np.random.default_rng(200411)
    stats = []
    for _ in range(50):
        starts = rng.integers(0, length, size=(100, blocks))
        sums = full[starts[:, :-1]].sum(axis=1) + tail[starts[:, -1]]
        total, squares = np.split(sums, 2, axis=1)
        vols = np.sqrt(252 * (squares - total ** 2 / length) / (length - 1))
        advantage = 1 - vols[:, 1::2] / vols[:, ::2]
        stats.append(np.column_stack([100 * (vols[:, 2] - vols[:, 3]),
                                      100 * (advantage[:, -1] - advantage[:, 0])]))
    limits = np.quantile(np.vstack(stats), [.025, .975], axis=0)
    h1 = pd.read_csv(summary / "paired_volatility.csv").query(
        "n == 100 and comparison == 'sample_minus_shrinkage'"
    ).iloc[0]
    h2 = pd.read_csv(summary / "dimensionality_comparison.csv").iloc[0]
    reported = [[h1.ci_low_pp, 100 * h2.ci_low], [h1.ci_high_pp, 100 * h2.ci_high]]
    np.testing.assert_allclose(limits, reported, rtol=0, atol=1e-10)
    print("Reproduced both 95% intervals from 5,000 paired draws using block sums.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/processed/main"))
    parser.add_argument("--samples", type=Path, default=Path("data/samples/baseline"))
    parser.add_argument("--backtest", type=Path, default=Path("data/results/baseline"))
    parser.add_argument("--summary", type=Path, default=Path("data/summaries/baseline"))
    parser.add_argument("--confirmed-halts", type=Path, default=Path("data/reconciled_halts.csv"))
    args = parser.parse_args()
    windows = json.loads((args.samples / "manifest.json").read_text())["windows"]
    weights = pd.read_parquet(args.backtest / "weights.parquet")
    daily = pd.read_parquet(args.backtest / "daily_returns.parquet").pivot(
        index="date", columns=["n", "strategy"], values="return"
    ).sort_index()
    conditions = pd.read_csv(args.backtest / "condition_numbers.csv").set_index(
        ["month", "n", "matrix"]
    ).sort_index()
    if (len(windows) != 132 or daily.shape != (2766, 12) or len(conditions) != 1584
            or not conditions.index.is_unique or not np.isfinite(daily.to_numpy()).all()):
        raise ValueError("Expected the complete four-size 2015-2025 baseline.")
    halts = pd.read_csv(args.confirmed_halts, dtype={"PERMNO": str},
                        parse_dates=["halt_date", "reopen_date"])
    check_returns(daily, weights, args.prepared, args.samples, windows, halts)
    check_fits(args.samples, windows, weights, conditions)
    check_intervals(daily, args.summary)


if __name__ == "__main__":
    main()
