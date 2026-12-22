"""Baseline figures built from the completed backtest."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, pyplot as plt
import numpy as np
import pandas as pd

SIZES = np.array([50, 100, 150, 200])
STYLES = {
    "sample_gmv": ("Sample GMV", "#243f65", "-", "o"),
    "shrinkage_gmv": ("Shrinkage GMV", "#bb501f", "--", "s"),
    "equal_weight": ("Equal weighting", "#477568", ":", "^"),
}


def eigenvalue_ratios(ledger):
    by_matrix = ledger.pivot(index=["n", "trade_date"], columns="matrix",
                             values=["minimum_eigenvalue", "maximum_eigenvalue"])
    return pd.DataFrame({key: by_matrix[key]["shrunk"] / by_matrix[key]["sample"]
                         for key in ("minimum_eigenvalue", "maximum_eigenvalue")})


def style_axes(ax, ylabel, title=None, sizes=False):
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=7, fontweight="bold", fontsize=9)
    if sizes:
        ax.set_xticks(SIZES)
        ax.set_xlabel("Number of stocks")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d8dcdf", linewidth=0.55)
    ax.set_axisbelow(True)


def save(fig, output, key):
    fig.savefig(output / (key + ".pdf"), metadata={"Creator": "CovarianceShrinkage"})
    fig.savefig(output / (key + ".svg"), metadata={"Date": None})
    fig.savefig(output / (key + ".png"), dpi=220)
    plt.close(fig)


def quantiles(ax, frame, value, by, specifications, offsets):
    for (category, (name, color, _, marker)), offset in zip(specifications.items(), offsets):
        points = (frame.loc[frame[by].eq(category)].groupby("n")[value]
                  .quantile([0.1, 0.5, 0.9]).unstack().loc[SIZES])
        lo, med, hi = points[0.1], points[0.5], points[0.9]
        ax.errorbar(SIZES + offset, med, yerr=[med - lo, hi - med], fmt=marker, color=color,
                    label=name, markersize=4.3, capsize=2.5, linewidth=1.15)
    ax.set_xlim(34, 216)


def export_figures(summary, backtest, output, grid):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.3, "axes.labelsize": 8.5,
                         "legend.fontsize": 7.8, "axes.linewidth": 0.7, "pdf.fonttype": 42})
    daily = pd.read_parquet(backtest / "daily_returns.parquet").query("lookback == 252 and n == 100")
    returns = daily.pivot(index="date", columns="strategy", values="return").sort_index()
    if returns.shape != (2766, 3) or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Expected 2,766 complete sessions for all three baseline portfolios.")
    rolling = 100 * np.sqrt(252) * returns.rolling(63, min_periods=63).std(ddof=1)
    fig, ax = plt.subplots(figsize=(5.6, 2.65), layout="constrained")
    for key, (name, color, ls, _) in STYLES.items():
        ax.plot(pd.to_datetime(rolling.index), rolling[key], label=name, color=color, ls=ls, lw=1.2)
    style_axes(ax, "Annualized volatility (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    # Reserve headroom so the legend clears the highest 63-session estimate.
    ax.set_ylim(0, 1.24 * rolling.max().max())
    ax.legend(frameon=False, ncol=3, loc="upper center", handlelength=2.5, columnspacing=1.5)
    save(fig, output, "rolling")

    fig, (left, right) = plt.subplots(1, 2, figsize=(5.6, 2.55), layout="constrained")
    for key, metric in zip(STYLES, ["sample_gmv_vol_pct", "shrinkage_gmv_vol_pct", "equal_weight_vol_pct"]):
        name, color, ls, marker = STYLES[key]
        left.plot(SIZES, grid.loc[SIZES, metric], color=color, ls=ls, marker=marker, ms=4, label=name)
    style_axes(left, "Annualized volatility (%)", "A. Portfolio risk", sizes=True)
    left.set_ylim(11.3, 24.2)
    left.legend(frameon=False, loc="upper left", fontsize=6.9)
    values = grid.loc[SIZES]
    med = values.relative_volatility_advantage_pct
    right.errorbar(SIZES, med, yerr=[med-values.relative_ci_low_pct, values.relative_ci_high_pct-med],
                   color=STYLES["shrinkage_gmv"][1], fmt="s--", capsize=3, ms=4.3)
    right.axhline(0, color="#565656", lw=0.7)
    style_axes(right, "Relative reduction (%)", "B. Gain from shrinkage", sizes=True)
    right.set_ylim(-3, 50)
    save(fig, output, "dimension")

    ledger = pd.read_csv(backtest / "condition_numbers.csv").query("lookback == 252")
    ledger["trade_date"] = pd.to_datetime(ledger.trade_date)
    ratios = eigenvalue_ratios(ledger).groupby(level="n").median().loc[SIZES]
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.6, 2.55), layout="constrained")
    for key, matrix in [("sample_gmv", "sample"), ("shrinkage_gmv", "shrunk")]:
        name, color, ls, _ = STYLES[key]
        hist = ledger.loc[ledger.n.eq(100) & ledger.matrix.eq(matrix)].sort_values("trade_date")
        left.plot(hist.trade_date, hist.condition_number, color=color, ls=ls, lw=1.1, label=name)
    left.set_yscale("log")
    left.xaxis.set_major_locator(mdates.YearLocator(3))
    left.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    style_axes(left, "Condition number (log scale)", "A. Monthly estimates")
    left.set_ylim(top=ledger.loc[ledger.n.eq(100), "condition_number"].max() * 5)
    left.legend(frameon=False, loc="upper left", fontsize=6.9, handlelength=1.6)
    right.plot(SIZES, ratios.minimum_eigenvalue, "s--", color="#bb501f", ms=4, label="Smallest eigenvalue")
    right.plot(SIZES, ratios.maximum_eigenvalue, "o-", color="#243f65", ms=4, label="Largest eigenvalue")
    right.axhline(1, color="#626262", lw=.65)
    right.set_yscale("log")
    right.set_ylim(.56, 150)
    style_axes(right, "Shrinkage / sample (log scale)", "B. Extreme eigenvalues", sizes=True)
    right.legend(frameon=False, loc="center left", fontsize=6.8)
    save(fig, output, "spectrum")

    paired = pd.read_csv(summary / "paired_monthly_risk.csv").query("lookback == 252")
    long = paired.melt(id_vars=["n", "month"], value_vars=["historical_gap_pp", "realized_gap_pp"],
                       var_name="period", value_name="gap")
    fig, ax = plt.subplots(figsize=(5.6, 2.45), layout="constrained")
    ax.axhline(0, color="#555555", linewidth=.8)
    quantiles(ax, long, "gap", "period", {
        "historical_gap_pp": ("Estimation window", "#243f65", "-", "o"),
        "realized_gap_pp": ("Following month", "#bb501f", "--", "s")}, [-3.7, 3.7])
    style_axes(ax, "Volatility gap (pp)", sizes=True)
    ax.legend(frameon=False, loc="upper left")
    with plt.rc_context({"axes.unicode_minus": False}):
        save(fig, output, "fit")

    diag = pd.read_parquet(backtest / "diagnostics.parquet").query("lookback == 252")
    turn = pd.read_parquet(backtest / "turnover.parquet").query("lookback == 252 and not initial").copy()
    turn["turnover_pct"] = 100 * turn.one_way_turnover
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.6, 2.6), layout="constrained")
    quantiles(left, diag, "gross_exposure", "strategy", STYLES, [-5.4, 0, 5.4])
    quantiles(right, turn, "turnover_pct", "strategy", STYLES, [-5.4, 0, 5.4])
    style_axes(left, "Multiple of equity", "A. Gross stock exposure", sizes=True)
    style_axes(right, "Monthly turnover (% of equity)", "B. Recurring turnover", sizes=True)
    left.legend(frameon=False, loc="upper left", fontsize=7)
    left.set_ylim(bottom=0)
    right.set_ylim(bottom=0)
    save(fig, output, "exposure")

    export_intensity(diag, output)


def export_intensity(diagnostics, output):
    """Use one estimate per formation and label the execution close."""
    series = diagnostics.query("n == 100 and strategy == 'shrinkage_gmv'").copy()
    series["trade_date"] = pd.to_datetime(series["trade_date"])
    series = series.set_index("trade_date").sort_index()
    months = pd.period_range("2015-01", "2025-12", freq="M").astype(str)
    if not series.index.is_unique or list(series.month.astype(str)) != list(months):
        raise ValueError("Expected one intensity estimate for each of the 132 holding months.")
    if not series.shrinkage_intensity.between(0, 1).all():
        raise ValueError("Invalid shrinkage intensity.")
    y = 100 * series.shrinkage_intensity
    peak, maximum, median = y.idxmax(), y.max(), y.median()
    fig, ax = plt.subplots(figsize=(5.6, 2.52), layout="constrained")
    ink, orange = STYLES["sample_gmv"][1], STYLES["shrinkage_gmv"][1]
    style_axes(ax, "Shrinkage intensity (%)")
    ax.set_xlabel("Rebalance date")
    top = max(80, 20 * np.ceil((maximum + 2) / 20))
    ax.set_ylim(0, top)
    ax.set_yticks(np.arange(0, top + 1, 20))
    ax.set_xlim(pd.Timestamp("2014-10-15"), pd.Timestamp("2026-02-25"))
    ax.set_xticks(pd.to_datetime([f"{i}-01-01" for i in range(2015, 2026, 2)]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.axhline(median, lw=1, ls=(0, (4, 2)), color=ink, label=f"Median ({median:.1f}%)")
    ax.plot(y.index, y, color=orange, lw=1.2, zorder=3)
    ax.plot(peak, maximum, marker="o", ms=4, markeredgewidth=.5, markeredgecolor="white",
            color=orange, zorder=4)
    left = peak.year >= 2022
    ax.annotate(f"{peak.day} {peak:%B %Y} ({maximum:.1f}%)", xy=(peak, maximum),
                xytext=(-8 if left else 8, 0), textcoords="offset points", va="center",
                ha="right" if left else "left", color="#6F320F", fontsize=7.6)
    ax.legend(frameon=False, loc="upper left", labelcolor=ink, handlelength=2.5, borderaxespad=.55)
    save(fig, output, "shrinkage_intensity")
