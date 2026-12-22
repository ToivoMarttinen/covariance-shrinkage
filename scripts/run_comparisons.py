"""Re-estimate the two alternative designs and run paired robustness checks."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.backtest import run_backtest
from thesis_analysis.common import (
    DEFAULTS, file_records, new_output, provenance, save_json, sha256, verify_files,
)
from thesis_analysis.comparisons import STRATEGIES, bootstrap_contrasts, omit_halt_sessions
from thesis_analysis.data import build_samples


SIZES = tuple(DEFAULTS["universe_sizes"])
KEYS = ["n", "month", "strategy"]
VARIANTS = {
    "unrestricted": {},
    "long_only": {"long_only": True},
    "one_class": {"one_share_class_per_company": True},
}


def manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def read_run(samples, results, halts, expected):
    """Check that the returns and portfolio diagnostics refer to these samples."""
    sample_info, info = manifest(samples), manifest(results)
    if sample_info["config"] != expected or info["config"] != expected:
        raise ValueError(f"Unexpected study settings in {results}.")
    if info["sample_manifest_sha256"] != sha256(samples / "manifest.json"):
        raise ValueError("This backtest used different formation samples.")
    if info["confirmed_halts_sha256"] != sha256(halts):
        raise ValueError("This backtest used a different halt file.")
    verify_files(samples, sample_info["sample_files"])
    verify_files(results, info["output_files"])
    daily = pd.read_parquet(results / "daily_returns.parquet")
    panel = daily.pivot(index="date", columns=["n", "strategy"], values="return").sort_index()
    if panel.shape != (2766, 12):
        raise ValueError("Expected 2,766 sessions and 12 portfolios.")
    diagnostics = pd.read_parquet(results / "diagnostics.parquet").set_index(KEYS).sort_index()
    if len(diagnostics) != 132 * 12 or not diagnostics.index.is_unique:
        raise ValueError("Expected one observation per portfolio and rebalance.")
    return panel, diagnostics


def universe(samples):
    """Reconstruct membership and count windows with a correlation above 0.95."""
    rows = []
    counts = dict.fromkeys(SIZES, 0)
    for window in manifest(samples)["windows"]:
        members = pd.read_parquet(samples / window["members_file"]).sort_values("rank")
        if members.PERMNO.nunique() != max(SIZES) or not members.DlyCap.is_monotonic_decreasing:
            raise ValueError("Inconsistent security ranking.")
        np.testing.assert_array_equal(members["rank"], np.arange(1, max(SIZES) + 1))
        rows.append(members.assign(month=window["month"]))
        securities = members.PERMNO.tolist()
        returns = pd.read_parquet(samples / window["returns_file"], columns=securities)
        if returns.shape != (252, max(SIZES)) or not np.isfinite(returns.to_numpy()).all():
            raise ValueError("Incomplete monthly estimation window.")
        corr = np.corrcoef(returns.to_numpy(), rowvar=False)
        np.fill_diagonal(corr, 0)
        for n in SIZES:
            counts[n] += int(np.any(corr[:n, :n] > 0.95))
    if len(rows) != 132:
        raise ValueError("Expected 132 monthly windows.")
    return pd.concat(rows, ignore_index=True), counts


def trading(design, folder):
    """Check both budgets and reconstruct turnover with the cash account."""
    weights = pd.read_parquet(folder / "weights.parquet")
    stocks = weights.loc[weights.PERMNO != "CASH"]
    if design == "long_only" and (stocks[["target_weight", "filled_weight"]] < 0).any().any():
        raise ValueError("A long-only allocation has a negative weight.")
    for frame, field in [(weights, "filled_weight"), (stocks, "target_weight")]:
        np.testing.assert_allclose(frame.groupby(KEYS)[field].sum(), 1, rtol=0, atol=1e-9)
    changes = (weights.filled_weight - weights.pretrade_weight).abs()
    totals = weights.assign(change=changes).groupby(KEYS).change.sum()
    trades = pd.read_parquet(folder / "turnover.parquet").query("not initial").set_index(KEYS)
    np.testing.assert_allclose(trades.one_way_turnover, totals.reindex(trades.index) / 2,
                               rtol=0, atol=1e-10)
    recurring = trades.groupby(level=["n", "strategy"]).one_way_turnover
    if len(recurring) != 12 or not recurring.size().eq(131).all():
        raise ValueError("Expected 131 recurring transitions per portfolio.")
    means = (100 * recurring.mean()).rename("turnover_pct").reset_index()
    means.insert(0, "design", design)
    return means


def describe(samples, results, diagnostics, baseline):
    """Universe composition, in-sample fit, realized risk and stock holdings."""
    original, pairs = universe(samples["unrestricted"])
    single, single_pairs = universe(samples["one_class"])
    if not single.groupby("month").PERMCO.nunique().eq(max(SIZES)).all():
        raise ValueError("The one-class design retained more than one class per company.")
    for month, group in original.groupby("month"):
        unique = group.drop_duplicates("PERMCO").PERMNO.tolist()
        if unique != single.loc[single.month == month, "PERMNO"].tolist()[:len(unique)]:
            raise ValueError(f"Mismatch among retained securities in {month}.")
    weights = pd.read_parquet(results["unrestricted"] / "weights.parquet")
    weights = weights.query("PERMNO != 'CASH' and strategy == 'sample_gmv'")
    rows = []
    for n in SIZES:
        selected = original.loc[original["rank"] <= n]
        # DlyCap is in thousands of USD. Report the cutoff in billions.
        cutoff = selected.groupby("month").DlyCap.min() / 1e6
        joined = weights.loc[weights.n == n].merge(
            selected, on=["month", "PERMNO"], how="left", validate="1:1"
        )
        if joined.loc[joined.PERMCO.isna(), "filled_weight"].abs().sum() != 0:
            raise ValueError("An active position has no matching company.")
        net = joined.groupby(["month", "PERMCO"]).filled_weight.sum().abs()
        gross = joined.filled_weight.abs().groupby(joined.month).sum()
        offsets = 100 * (1 - net.groupby("month").sum() / gross)

        def diagnostic(design, strategy="sample_gmv"):
            return diagnostics[design].xs((n, strategy), level=["n", "strategy"])

        sample = diagnostic("unrestricted")
        shrunk = diagnostic("unrestricted", "shrinkage_gmv")
        alternative = diagnostic("one_class")
        past_s = 100 * np.sqrt(252 * sample.sample_daily_variance)
        past_lw = 100 * np.sqrt(252 * shrunk.sample_daily_variance)
        monthly = baseline[n].groupby(baseline.index.to_period("M")).std(ddof=1) * (100 * np.sqrt(252))
        next_s, next_lw = monthly.sample_gmv, monthly.shrinkage_gmv
        if not (past_s <= past_lw + 1e-10).all() or len(monthly) != 132:
            raise ValueError("Check the estimation-window ordering or realized months.")
        rows.append({
            "n": n, "N_over_T": n / 252, "securities": selected.PERMNO.nunique(),
            "firms": selected.PERMCO.nunique(),
            "median_firms": selected.groupby("month").PERMCO.nunique().median(),
            "median_cutoff_bn": cutoff.median(),
            "median_avg_corr": sample.average_correlation.median(),
            "median_offset_pct": offsets.median(),
            "past_S": past_s.mean(), "past_LW": past_lw.mean(), "I": (past_s - past_lw).mean(),
            "next_S": next_s.mean(), "next_LW": next_lw.mean(), "O": (next_s - next_lw).mean(),
            "months": int((next_s > next_lw).sum()), "G_sample": sample.gross_exposure.median(),
            "G_one_class": alternative.gross_exposure.median(), "k_sample": sample.condition_number.median(),
            "k_one_class": alternative.condition_number.median(),
            "held_long_S": diagnostic("long_only").positive_positions.median(),
            "held_long_LW": diagnostic("long_only", "shrinkage_gmv").positive_positions.median(),
            "months_corr_gt_095": pairs[n], "months_corr_gt_095_one_class": single_pairs[n],
            "months_offsetting_classes": int((offsets > 1e-8).sum()),
        })
    return pd.DataFrame(rows)


def analyse(samples, results, halts, output):
    panels, diagnostics, trades = {}, {}, []
    for name, changes in VARIANTS.items():
        panels[name], diagnostics[name] = read_run(
            samples[name], results[name], halts, DEFAULTS | changes
        )
        trades.append(trading(name, results[name]))
    baseline = panels["unrestricted"]
    for name in ("long_only", "one_class"):
        pd.testing.assert_index_equal(baseline.index, panels[name].index)
        pd.testing.assert_index_equal(diagnostics["unrestricted"].index, diagnostics[name].index)
    np.testing.assert_allclose(baseline.xs("equal_weight", level="strategy", axis=1),
                               panels["long_only"].xs("equal_weight", level="strategy", axis=1),
                               rtol=0, atol=1e-12)
    constrained = diagnostics["long_only"]
    common = ["trade_date", "information_date", "eligible_pool", "average_correlation",
              "shrinkage_intensity"]
    pd.testing.assert_frame_equal(diagnostics["unrestricted"][common], constrained[common],
                                  check_exact=False, rtol=0, atol=1e-12)
    residual = constrained.scaled_kkt_residual.dropna()
    if len(residual) != 1056 or residual.max() > 5e-6 or constrained.gross_exposure.max() > 1 + 1e-10:
        raise ValueError("Check constrained weights and first-order optimality.")
    print(f"Checked {len(residual):,} long-only solutions. Maximum scaled KKT residual {residual.max():.3g}.")
    description = describe(samples, results, diagnostics, baseline)
    omitted = omit_halt_sessions(baseline, pd.read_csv(halts))
    risk = []
    for length in (21, 10, 42):
        print(f"Computing paired contrasts with {length}-session blocks.", flush=True)
        designs = panels if length == 21 else {"unrestricted": baseline}
        risk.append(bootstrap_contrasts(designs, DEFAULTS["bootstrap_repetitions"],
                                        length, DEFAULTS["seed"]))

    tables = {"risk": pd.concat(risk, ignore_index=True), "description": description,
              "trading": pd.concat(trades, ignore_index=True), "omit_halts": omitted}
    for key, frame in tables.items():
        frame.to_csv(output / f"{key}.csv", index=False)
    save_json(output / "manifest.json", provenance(DEFAULTS) | {
        "stage": "matched_comparisons", "design_overrides": VARIANTS,
        "blocks": [21, 10, 42], "max_scaled_kkt_residual": float(residual.max()),
        "backtests": {key: sha256(value / "manifest.json") for key, value in results.items()},
        "output_files": file_records(output, "*.csv"),
    })


def run(data):
    """Build fresh alternative samples from the same prepared CRSP history."""
    prepared = data / "processed/main"
    halts = data / "reconciled_halts.csv"
    samples = {"unrestricted": data / "samples/baseline"}
    results = {"unrestricted": data / "results/baseline"}
    if manifest(results["unrestricted"])["config"] != DEFAULTS:
        raise ValueError("Run the 2015–2025 baseline with the supplied configuration first.")
    with new_output(data / "comparisons") as output:
        for name in ("long_only", "one_class"):
            print(f"Estimating {name}.", flush=True)
            samples[name], results[name] = output / name / "samples", output / name / "results"
            build_samples(prepared, samples[name], DEFAULTS | VARIANTS[name])
            if name == "long_only":
                # A position constraint may change weights but never the input sample.
                if manifest(samples[name])["sample_files"] != manifest(samples["unrestricted"])["sample_files"]:
                    raise ValueError("Long-only and unrestricted estimation samples differ.")
            run_backtest(prepared, samples[name], results[name], halts)
        analyse(samples, results, halts, output)
    print(f"Comparison outputs written to {data / 'comparisons'}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    run(parser.parse_args().data)
