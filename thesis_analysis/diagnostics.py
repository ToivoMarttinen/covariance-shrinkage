"""Pair estimation-window diagnostics with volatility in the following holding month."""
import numpy as np
import pandas as pd


def formation_tables(panel, diagnostics, weights):
    keys = ["lookback", "n"]
    optimized = diagnostics.loc[diagnostics["strategy"].isin(["sample_gmv", "shrinkage_gmv"])].copy()
    months = panel.index.to_period("M")
    realized = panel.groupby(months).std(ddof=1) * np.sqrt(252)
    realized.index = realized.index.astype(str)
    realized_rows = []
    for (t, n, strategy), series in realized.items():
        realized_rows.append(pd.DataFrame({
            "month": series.index, "lookback": t, "n": n, "strategy": strategy,
            "realized_vol_pct": 100 * series.to_numpy(),
        }))
    join = [*keys, "strategy", "month"]
    fits = optimized.merge(pd.concat(realized_rows), on=join, validate="one_to_one", how="left")
    if fits["realized_vol_pct"].isna().any():
        raise ValueError("Every formation requires at least two matched daily holding returns.")
    fits["historical_vol_pct"] = 100 * np.sqrt(252 * fits["sample_daily_variance"])
    fit_keys = [*keys, "month", "information_date", "trade_date"]
    risk = fits.pivot(index=fit_keys, columns="strategy", values=["historical_vol_pct", "realized_vol_pct"])
    risk.columns = [f"{name}_{metric}" for metric, name in risk.columns]
    risk = risk.reset_index()
    risk["holding_days"] = risk["month"].map(pd.Series(months.astype(str)).value_counts())
    risk["historical_gap_pp"] = risk["sample_gmv_historical_vol_pct"] - risk["shrinkage_gmv_historical_vol_pct"]
    risk["realized_gap_pp"] = risk["sample_gmv_realized_vol_pct"] - risk["shrinkage_gmv_realized_vol_pct"]
    risk["historical_order_violation"] = risk["historical_gap_pp"] > (
        1e-8 * np.maximum(1., risk["shrinkage_gmv_historical_vol_pct"])
    )
    risk["shrinkage_lower"] = risk["realized_gap_pp"] > 0
    gaps = risk.groupby(keys, as_index=False).agg(
        months=("month", "size"), mean_historical_gap_pp=("historical_gap_pp", "mean"),
        mean_realized_gap_pp=("realized_gap_pp", "mean"), shrinkage_lower_pct=("shrinkage_lower", "mean"),
        historical_order_violations=("historical_order_violation", "sum"),
    )
    gaps["shrinkage_lower_pct"] *= 100

    condition_rows, exposure_rows = [], []
    for (t, n), group in fits.groupby(keys):
        pair = group.pivot(index="month", columns="strategy", values="condition_number")
        if pair.isna().any().any():
            raise ValueError("Missing condition number for a fitted covariance.")
        s, lw = pair["sample_gmv"], pair["shrinkage_gmv"]
        finite = np.isfinite(s) & np.isfinite(lw)
        condition_rows.append({
            "lookback": t, "n": n, "months": len(pair),
            "median_sample_condition": s[np.isfinite(s)].median(),
            "median_shrinkage_condition": lw[np.isfinite(lw)].median(),
            "jointly_finite_months": int(finite.sum()),
            "median_paired_sample_over_shrinkage": (s[finite] / lw[finite]).median(),
            "shrinkage_lower_pct": 100 * (lw < s).mean(),
            "singular_sample": int(np.isinf(s).sum()), "singular_shrinkage": int(np.isinf(lw).sum()),
        })
        sample = group.loc[group["strategy"].eq("sample_gmv")].sort_values("trade_date")
        extreme_date = sample.loc[sample["gross_exposure"].idxmax(), "trade_date"]
        exposure_rows.append(group.loc[group["trade_date"].eq(extreme_date), [
            *keys, "strategy", "trade_date", "month", "condition_number", "gross_exposure",
            "short_exposure", "realized_vol_pct",
        ]])
    tail = pd.concat(exposure_rows, ignore_index=True)
    tail["short_exposure_pct"] = 100 * tail.pop("short_exposure")

    stocks = weights.loc[weights["strategy"].isin(["sample_gmv", "shrinkage_gmv"])
                         & weights["PERMNO"].ne("CASH")].sort_values(["trade_date", "PERMNO"])
    extrema = []
    for (t, n, strategy), group in stocks.groupby([*keys, "strategy"]):
        for sign in ["long", "short"]:
            candidates = group.loc[group["filled_weight"].gt(0) if sign == "long" else group["filled_weight"].lt(0)]
            row = {"lookback": t, "n": n, "strategy": strategy, "position": sign,
                   "weight_pct": np.nan, "trade_date": None, "PERMNO": None}
            if not candidates.empty:
                selected = candidates.loc[candidates["filled_weight"].abs().idxmax()]
                row.update(weight_pct=100 * selected["filled_weight"], trade_date=selected["trade_date"],
                           PERMNO=selected["PERMNO"])
            extrema.append(row)
    return {
        "paired_monthly_risk.csv": risk, "historical_vs_realized.csv": gaps,
        "conditioning_summary.csv": pd.DataFrame(condition_rows),
        "extreme_positions.csv": pd.DataFrame(extrema), "peak_gross_exposure.csv": tail,
    }
