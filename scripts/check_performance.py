"""Recalculate the five thesis performance measures from the saved returns and weights."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["lookback", "n", "strategy"]
PROJECT = Path(__file__).resolve().parents[1]


def check_performance(backtest, summary, risk_free):
    recorded = pd.read_csv(summary / "performance.csv").set_index(KEY).sort_index()
    daily = pd.read_parquet(backtest / "daily_returns.parquet", columns=KEY + ["date", "return"])
    daily = daily.pivot(index="date", columns=KEY, values="return").sort_index().sort_index(axis=1)
    pd.testing.assert_index_equal(daily.columns, recorded.index)
    returns = daily.to_numpy()
    if not np.isfinite(returns).all():
        raise ValueError("Each portfolio must have a finite return on every trading date.")

    months = daily.index.to_period("M")
    gross = 1 + daily
    monthly = gross.groupby(months).prod() - 1
    rf = pd.read_csv(risk_free).set_index("month")["rf"]
    rf.index = pd.PeriodIndex(rf.index, freq="M")
    if not rf.index.is_unique:
        raise ValueError("The file contains multiple risk-free rates for the same month.")
    rf = rf.reindex(monthly.index)
    if not np.isfinite(rf.to_numpy()).all():
        raise ValueError("A monthly risk-free rate is required for each holding month.")
    excess = monthly.to_numpy() - rf.to_numpy()[:, None]
    wealth = np.vstack([np.ones(returns.shape[1]), np.cumprod(1 + returns, axis=0)])
    peak = np.maximum.accumulate(wealth, axis=0)

    # Include cash and both sides of a rebalance. The first month starts from cash.
    weight_fields = ["pretrade_weight", "filled_weight"]
    positions = pd.read_parquet(backtest / "weights.parquet", columns=KEY + ["month", "PERMNO", *weight_fields])
    if positions.duplicated(KEY + ["month", "PERMNO"]).any() or not np.isfinite(positions[weight_fields]).all().all():
        raise ValueError("The weights ledger contains a duplicate position or a missing weight.")
    positions["traded_weight"] = (positions["filled_weight"] - positions["pretrade_weight"]).abs()
    turnover = positions.groupby(["month", *KEY])["traded_weight"].sum().unstack(KEY) / 2
    turnover.index = pd.PeriodIndex(turnover.index, freq="M")
    pd.testing.assert_index_equal(turnover.index, monthly.index, check_names=False)
    pd.testing.assert_index_equal(turnover.columns, daily.columns)
    if not np.isfinite(turnover.to_numpy()).all():
        raise ValueError("The weights ledger is missing a portfolio formation.")

    np.testing.assert_array_equal(recorded["performance_days"], np.full(len(recorded), len(daily)))
    np.testing.assert_array_equal(recorded["performance_months"], np.full(len(recorded), len(monthly)))
    computed = pd.DataFrame({
        "annualized_volatility": returns.std(axis=0, ddof=1) * np.sqrt(252),
        "geometric_annualized_return_252_day_convention": wealth[-1] ** (252 / len(daily)) - 1,
        "maximum_drawdown": (wealth / peak - 1).min(axis=0),
        "annualized_sharpe_monthly_excess": excess.mean(axis=0) * np.sqrt(12) / excess.std(axis=0, ddof=1),
        "mean_recurring_one_way_turnover": turnover.iloc[1:].mean(),
    }, index=daily.columns)
    for field in computed:
        np.testing.assert_allclose(computed[field], recorded[field], rtol=1e-11, atol=1e-13, err_msg=field)

    labels = ["Volatility %", "Return %", "Drawdown %", "Sharpe", "Turnover %"]
    display = computed.mul([100, 100, 100, 1, 100], axis="columns")
    display.columns = labels
    print(display.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nAll five measures match performance.csv for {len(recorded)} portfolios, "
          f"{len(daily):,} sessions and {len(monthly)} months.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtest", type=Path, default=PROJECT / "data/results/baseline")
    parser.add_argument("--summary", type=Path, default=PROJECT / "data/summaries/baseline")
    parser.add_argument("--risk-free", type=Path, default=PROJECT / "data/external/monthly_rf.csv",
                        help="CSV with month and rf columns. Rates are monthly decimals.")
    args = parser.parse_args()
    check_performance(args.backtest, args.summary, args.risk_free)
