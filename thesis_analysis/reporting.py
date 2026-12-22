"""Performance summaries and a paired circular-block percentile bootstrap."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .common import file_records, new_output, provenance, save_json, sha256, verify_files
from .backtest import STRATEGIES
from .data import trading_sessions
from .diagnostics import formation_tables


def return_panel(daily):
    panel = daily.pivot(index="date", columns=["lookback", "n", "strategy"], values="return").sort_index()
    if panel.empty or not np.isfinite(panel.to_numpy(dtype=float)).all():
        raise ValueError("All strategies must have the same complete finite daily performance dates.")
    if (panel.to_numpy() < -1).any():
        raise ValueError("Portfolio return below -100%.")
    return panel


def monthly_compound(panel):
    return (1 + panel).groupby(panel.index.to_period("M")).prod() - 1


def load_risk_free(path, dates):
    if path is None:
        return None
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError("Expected one monthly Fama/French factors CSV in the ZIP.")
            content = archive.read(members[0]).decode("utf-8-sig")
    else:
        content = path.read_text(encoding="utf-8-sig")
    rows = csv.reader(io.StringIO(content))
    header = next((h for h in rows if "RF" in [c.strip() for c in h]), None)
    if header is not None:
        position = [c.strip() for c in header].index("RF")
        observations = []
        for row in rows:
            if not row or len(row[0].strip()) != 6 or not row[0].strip().isdigit():
                break
            period, rate = row[0].strip(), float(row[position])
            if rate <= -99.99:
                raise ValueError(f"Missing Fama/French RF for {period}.")
            observations.append((f"{period[:4]}-{period[4:]}", rate / 100))
        frame = pd.DataFrame(observations, columns=["month", "rf"])
    else:
        frame = pd.read_csv(io.StringIO(content), dtype={"rf": float})
    if set(frame.columns) == {"month", "rf"}:
        if not frame["month"].astype(str).str.fullmatch(r"[0-9]{4}-[0-9]{2}").all():
            raise ValueError("Monthly RF dates must use YYYY-MM.")
        index = pd.PeriodIndex(frame["month"], freq="M")
        needed = dates.to_period("M").unique()
    elif set(frame.columns) == {"date", "rf"}:
        index = pd.DatetimeIndex(pd.to_datetime(frame["date"], format="%Y-%m-%d"))
        needed = dates
    else:
        raise ValueError("Use monthly French factors, month,rf decimal CSV or date,rf daily decimal CSV.")
    if index.has_duplicates:
        raise ValueError("Duplicate risk-free periods.")
    series = pd.Series(frame["rf"].to_numpy(dtype=float), index=index).reindex(needed)
    if not np.isfinite(series.to_numpy()).all() or (series <= -1).any():
        raise ValueError("Risk-free series must cover every performance period with a valid return.")
    return series


def performance_table(panel, turnover, risk_free=None):
    monthly = monthly_compound(panel)
    monthly_rf = risk_free
    if risk_free is not None and not isinstance(risk_free.index, pd.PeriodIndex):
        monthly_rf = monthly_compound(risk_free.to_frame("rf"))["rf"]
    rows = []
    for (lookback, n, strategy), returns in panel.items():
        records = turnover[
            turnover["lookback"].eq(lookback) & turnover["n"].eq(n)
            & turnover["strategy"].eq(strategy)
        ]
        recurring = records.loc[~records["initial"], "one_way_turnover"]
        wealth = (1 + returns).cumprod()
        # Include the initial wealth of one when calculating drawdown.
        running_peak = wealth.cummax().clip(lower=1)
        sharpe = np.nan
        if monthly_rf is not None:
            excess = monthly[(lookback, n, strategy)] - monthly_rf
            deviation = excess.std(ddof=1)
            if len(excess) >= 2 and deviation > 0:
                sharpe = float(np.sqrt(12) * excess.mean() / deviation)
        rows.append({
            "lookback": lookback, "n": n, "strategy": strategy,
            "performance_days": len(returns), "performance_months": len(monthly),
            "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(252)),
            "annualized_sharpe_monthly_excess": sharpe,
            "geometric_annualized_return_252_day_convention": float(wealth.iloc[-1] ** (252 / len(returns)) - 1),
            "maximum_drawdown": float((wealth / running_peak - 1).min()),
            "mean_recurring_one_way_turnover": float(recurring.mean()) if len(recurring) else np.nan,
            "initial_one_way_turnover": float(records.loc[records["initial"], "one_way_turnover"].iloc[0]),
        })
    return pd.DataFrame(rows), monthly


def circular_indices(length, block_length, generator):
    if length < 2 or not 1 <= block_length <= length:
        raise ValueError("Bootstrap block length must be between one and the sample length.")
    blocks = int(np.ceil(length / block_length))
    starts = generator.integers(0, length, size=blocks)
    return ((starts[:, None] + np.arange(block_length)) % length).ravel()[:length]


def paired_bootstrap(panel, repetitions, block_length, seed):
    if repetitions < 2:
        raise ValueError("At least two bootstrap repetitions are required.")
    if panel.empty or len(panel) < 2 or not panel.index.is_unique or not panel.index.is_monotonic_increasing:
        raise ValueError("Bootstrap requires at least two unique dates in chronological order.")
    if not panel.columns.is_unique or any(
        not isinstance(key, tuple) or len(key) != 3 for key in panel.columns
    ):
        raise ValueError("Expected unique (lookback, size, strategy) columns.")
    values = panel.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Bootstrap requires a complete panel of finite returns.")
    columns = list(panel.columns)
    pairs = sorted({(int(t), int(n)) for t, n, _ in columns})
    locations = {column: i for i, column in enumerate(columns)}
    if any((t, n, strategy) not in locations for t, n in pairs for strategy in STRATEGIES):
        raise ValueError("Each lookback and size requires all three strategy series.")
    observed_volatility = values.std(axis=0, ddof=1) * np.sqrt(252)
    sample_cols = [locations[t, n, "sample_gmv"] for t, n in pairs]
    if (observed_volatility[sample_cols] <= 0).any():
        raise ValueError("Relative comparisons require positive sample-GMV volatility.")
    observed, draws = {}, {}
    for t, n in pairs:
        i, j = locations[(t, n, "sample_gmv")], locations[(t, n, "shrinkage_gmv")]
        observed[(t, n)] = (observed_volatility[i] - observed_volatility[j],
                            1 - observed_volatility[j] / observed_volatility[i])
        draws[(t, n)] = np.empty((repetitions, 4))
    generator = np.random.default_rng(seed)
    for b in range(repetitions):
        indices = circular_indices(len(values), block_length, generator)
        vol = values[indices].std(axis=0, ddof=1) * np.sqrt(252)
        for t, n in pairs:
            i, j = locations[(t, n, "sample_gmv")], locations[(t, n, "shrinkage_gmv")]
            if vol[i] <= 0:
                raise ValueError("A bootstrap resample has zero sample-GMV volatility.")
            k = locations[t, n, "equal_weight"]
            draws[(t, n)][b] = [vol[i] - vol[j], 1 - vol[j] / vol[i], vol[k] - vol[j], vol[k] - vol[i]]
    comparisons = []
    for (t, n), samples in draws.items():
        limits = np.quantile(samples, [0.025, 0.975], axis=0)
        eq = observed_volatility[locations[t, n, "equal_weight"]]
        sample = observed_volatility[locations[t, n, "sample_gmv"]]
        shrunk = observed_volatility[locations[t, n, "shrinkage_gmv"]]
        comparisons.append({
            "lookback": t, "n": n,
            "volatility_difference_sample_minus_shrinkage": observed[(t, n)][0],
            "difference_ci_low": limits[0, 0], "difference_ci_high": limits[1, 0],
            "relative_volatility_advantage": observed[(t, n)][1],
            "relative_ci_low": limits[0, 1], "relative_ci_high": limits[1, 1],
            "equal_minus_shrinkage": eq - shrunk, "equal_shrinkage_low": limits[0, 2],
            "equal_shrinkage_high": limits[1, 2], "equal_minus_sample": eq - sample,
            "equal_sample_low": limits[0, 3], "equal_sample_high": limits[1, 3],
        })
    h2 = []
    for t in sorted({t for t, _ in pairs}):
        sizes = sorted(n for tt, n in pairs if tt == t)
        if len(sizes) < 2:
            continue
        low, high = sizes[0], sizes[-1]
        differences = draws[(t, high)][:, 1] - draws[(t, low)][:, 1]
        limits = np.quantile(differences, [0.025, 0.975])
        h2.append({
            "lookback": t, "low_n": low, "high_n": high,
            "relative_advantage_high_minus_low": observed[(t, high)][1] - observed[(t, low)][1],
            "ci_low": limits[0], "ci_high": limits[1],
        })
    return pd.DataFrame(comparisons), pd.DataFrame(
        h2, columns=["lookback", "low_n", "high_n", "relative_advantage_high_minus_low", "ci_low", "ci_high"]
    )


def make_figures(panel, comparison, destination, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prefix = "SYNTHETIC DEMO — " if synthetic else ""
    lookback = 252 if 252 in panel.columns.get_level_values(0) else min(panel.columns.get_level_values(0))
    sizes = sorted(set(panel[lookback].columns.get_level_values(0)))
    n = 100 if 100 in sizes else max(sizes)
    wealth = (1 + panel[lookback][n]).cumprod().rename(columns={
        "sample_gmv": "Sample GMV", "shrinkage_gmv": "Shrinkage GMV",
        "equal_weight": "Equal weighting",
    })
    ax = wealth.plot(figsize=(9, 5))
    ax.set(title=f"{prefix}Portfolio wealth: N={n}, T={lookback}", ylabel="Wealth from 1", xlabel="Date")
    ax.figure.tight_layout()
    ax.figure.savefig(destination / "wealth.png", dpi=180)
    plt.close(ax.figure)
    selected = comparison.loc[comparison["lookback"].eq(lookback)].sort_values("n")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(selected["n"], 100 * selected["relative_volatility_advantage"], marker="o")
    for _, row in selected.iterrows():
        ax.plot([row["n"], row["n"]], [100 * row["relative_ci_low"], 100 * row["relative_ci_high"]], color="C0")
    ax.axhline(0, color="0.5", linewidth=0.8)
    ax.set_xticks(selected["n"].to_numpy())
    ax.set(title=f"{prefix}Shrinkage volatility advantage, T={lookback}\n95% paired block-bootstrap intervals",
           xlabel="Number of securities", ylabel="Relative reduction in volatility (%)")
    fig.tight_layout()
    fig.savefig(destination / "volatility_advantage.png", dpi=180)
    plt.close(fig)


def summarize(backtest, output, risk_free_path=None):
    source = Path(backtest)
    manifest = json.loads((source / "manifest.json").read_text())
    config = manifest["config"]
    verify_files(source, manifest["output_files"])
    if not (source / "condition_numbers.csv").is_file():
        raise ValueError("Run the reviewed sample builder and backtest to generate the matrix ledger.")
    panel = return_panel(pd.read_parquet(source / "daily_returns.parquet"))
    sessions = trading_sessions(config)
    expected = sessions[(sessions >= config["start"]) & (sessions <= config["end"])]
    expected_columns = pd.MultiIndex.from_product([config["lookbacks"], config["universe_sizes"], STRATEGIES])
    if not panel.index.equals(expected) or set(panel.columns) != set(expected_columns):
        raise ValueError("Holding dates or strategies differ from the configured experiment.")
    months = expected.to_period("M").unique().astype(str)
    fit_keys = ["lookback", "n", "month", "matrix"]
    matrix_keys = pd.MultiIndex.from_product([
        config["lookbacks"], config["universe_sizes"], months, ["sample", "shrunk", "target"]
    ], names=fit_keys)
    conditions = pd.read_csv(source / "condition_numbers.csv").set_index(fit_keys)
    if conditions.index.has_duplicates or not conditions.index.sort_values().equals(matrix_keys.sort_values()):
        raise ValueError("Matrix ledger must contain a sample, shrinkage and target matrix for every formation.")
    if conditions["condition_number"].isna().any() or not np.array_equal(
        np.isinf(conditions["condition_number"]), conditions["numerically_singular"]
    ):
        raise ValueError("Matrix condition numbers and numerical singularity flags disagree.")
    risk_free = load_risk_free(risk_free_path, panel.index)
    performance, monthly = performance_table(
        panel, pd.read_parquet(source / "turnover.parquet"), risk_free
    )
    comparisons, h2 = paired_bootstrap(
        panel, config["bootstrap_repetitions"], config["bootstrap_block_length"], config["seed"]
    )
    diagnostics = pd.read_parquet(source / "diagnostics.parquet")
    portfolio_keys = pd.MultiIndex.from_product([config["lookbacks"], config["universe_sizes"], months, STRATEGIES])
    records = pd.MultiIndex.from_frame(diagnostics[["lookback", "n", "month", "strategy"]])
    if records.has_duplicates or set(records) != set(portfolio_keys):
        raise ValueError("Formation ledger is missing or duplicating portfolio diagnostics.")
    formations = formation_tables(panel, diagnostics, pd.read_parquet(source / "weights.parquet"))
    keys = ["lookback", "n", "strategy"]
    concentration = diagnostics.groupby(keys, as_index=False)["hhi"].mean().rename(columns={"hhi": "mean_hhi"})
    performance = performance.merge(concentration, on=keys, validate="one_to_one")
    with new_output(output) as work:
        performance.to_csv(work / "performance.csv", index=False)
        comparisons.to_csv(work / "volatility_comparisons.csv", index=False)
        h2.to_csv(work / "dimensionality_comparison.csv", index=False)
        for filename, table in formations.items():
            table.to_csv(work / filename, index=False)
        pairs = []
        for label, estimate, low, high in [
            ("sample_minus_shrinkage", "volatility_difference_sample_minus_shrinkage", "difference_ci_low", "difference_ci_high"),
            ("equal_minus_shrinkage", "equal_minus_shrinkage", "equal_shrinkage_low", "equal_shrinkage_high"),
            ("equal_minus_sample", "equal_minus_sample", "equal_sample_low", "equal_sample_high"),
        ]:
            pair = comparisons[["lookback", "n"]].copy()
            pair["comparison"] = label
            pair[["estimate_pp", "ci_low_pp", "ci_high_pp"]] = 100 * comparisons[[estimate, low, high]].to_numpy()
            pairs.append(pair)
        pd.concat(pairs, ignore_index=True).to_csv(work / "paired_volatility.csv", index=False)
        sizes = ["lookback", "n"]
        sensitivity = 100 * performance.pivot(index=sizes, columns="strategy", values="annualized_volatility")
        sensitivity = sensitivity.add_suffix("_vol_pct")
        sensitivity["median_eligible"] = diagnostics.groupby(sizes)["eligible_pool"].median()
        rel_cols = ["relative_volatility_advantage", "relative_ci_low", "relative_ci_high"]
        sensitivity = sensitivity.join((100 * comparisons.set_index(sizes)[rel_cols]).add_suffix("_pct"))
        sensitivity["n_over_t"] = sensitivity.index.get_level_values("n") / sensitivity.index.get_level_values("lookback")
        sensitivity.to_csv(work / "size_and_window_sensitivity.csv")
        monthly.index = monthly.index.astype(str)
        monthly.to_csv(work / "monthly_returns.csv")
        make_figures(panel, comparisons, work, config["synthetic_demo"])
        report = provenance(config) | {
            "stage": "performance_summary", "backtest_manifest_sha256": sha256(source / "manifest.json"),
            "risk_free_sha256": sha256(risk_free_path) if risk_free_path else None,
            "risk_free_file": Path(risk_free_path).name if risk_free_path else None,
            "sharpe_status": "computed from monthly excess returns" if risk_free is not None else "not computed: no risk-free series supplied",
            "inference": "paired circular-block bootstrap; 95% pointwise percentile intervals",
            "inference_scope": "resamples realized returns; does not rerun selection or estimation; not studentized",
            "units": "decimal fractions unless labelled _pct (percent) or _pp (percentage points)",
            "checks": {
                "first_performance_date": str(expected[0].date()), "last_performance_date": str(expected[-1].date()),
                "performance_sessions": len(expected), "holding_months": len(months),
                "strategy_day_rows": int(panel.size), "matrix_records": len(conditions),
                "singular_matrices": {str(k): int(v) for k, v in
                                      conditions.groupby(level="matrix")["numerically_singular"].sum().items()},
                "historical_order_violations": int(formations["paired_monthly_risk.csv"]["historical_order_violation"].sum()),
                "portfolio_formations_gross_above_3": int(diagnostics["gross_above_3"].sum()),
                "portfolio_formations_abs_weight_above_half": int(diagnostics["abs_weight_above_half"].sum()),
            },
            "output_files": file_records(work, "*.csv") + file_records(work, "*.png"),
        }
        save_json(work / "manifest.json", report)
    return report
