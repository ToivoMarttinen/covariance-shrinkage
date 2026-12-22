"""Recreate the eight numerical tables and six figures from the final analysis."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.common import DEFAULTS, new_output, sha256, verify_files

if __package__:
    from .export_paper_figures import eigenvalue_ratios, export_figures
else:
    from export_paper_figures import eigenvalue_ratios, export_figures


NAMES = {"sample_gmv": "Sample GMV", "shrinkage_gmv": "Shrinkage GMV",
         "equal_weight": "Equal weighting"}
SIZES = DEFAULTS["universe_sizes"]


def tabular(alignment, header, rows, group=None):
    """Produce a booktabs fragment. Plain strings within rows are panel headings."""
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + alignment + r"@{}}",
             r"\toprule"]
    if group:
        lines.extend(group)
    lines += [" & ".join(header) + r"\\", r"\midrule"]
    for row in rows:
        if isinstance(row, str):
            if lines[-1] != r"\midrule":
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{" + str(len(header)) + r"}{@{}l}{\textit{" + row + r"}}\\[2pt]")
        else:
            if len(row) != len(header):
                raise ValueError("Wrong number of table cells.")
            lines.append(" & ".join(map(str, row)) + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular*}", ""])


def interval(row):
    return rf"\([{row.low:.2f},\,{row.high:.2f}]\)"


def risk_rows(risk, design):
    rows = []
    for n in SIZES:
        group = risk.loc[(21, design, n)]
        rows.append([n, f"{group.at['sample_pct', 'estimate']:.2f}",
                     f"{group.at['shrinkage_pct', 'estimate']:.2f}",
                     f"{group.at['D_pp', 'estimate']:.2f}", interval(group.loc["D_pp"]),
                     f"{group.at['A_pct', 'estimate']:.2f}"])
    return rows


def verify_runs(summary, backtest, comparisons):
    def manifest(folder):
        record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        verify_files(folder, record["output_files"])
        return record

    base, report, checks = map(manifest, (backtest, summary, comparisons))
    if not base["config"] == report["config"] == checks["config"] == DEFAULTS:
        raise ValueError("Use the unrestricted baseline settings for the final tables.")
    if not (sha256(backtest / "manifest.json") == report["backtest_manifest_sha256"]
            == checks["backtests"]["unrestricted"]):
        raise ValueError("The summaries and comparisons must refer to the same baseline.")
    fields = report["checks"]
    if (fields["holding_months"] != 132 or fields["performance_sessions"] != 2766
            or fields["matrix_records"] != 1584 or fields["historical_order_violations"]):
        raise ValueError("Check the baseline coverage and sample GMV objective values.")


def export(summary, backtest, comparisons, output):
    verify_runs(summary, backtest, comparisons)
    desc = pd.read_csv(comparisons / "description.csv").set_index("n").loc[SIZES]
    risk = pd.read_csv(comparisons / "risk.csv").set_index(
        ["block", "design", "n", "metric"]
    ).sort_index()
    if not risk.index.is_unique:
        raise ValueError("Duplicate contrast in the risk comparison table.")
    perf = pd.read_csv(summary / "performance.csv").query("n == 100").set_index("strategy")
    grid = pd.read_csv(summary / "size_and_window_sensitivity.csv").set_index("n").loc[SIZES]
    conditions = pd.read_csv(summary / "conditioning_summary.csv").set_index("n").loc[SIZES]
    if not np.isfinite(perf.annualized_sharpe_monthly_excess).all():
        raise ValueError("A monthly risk-free series is required for Table 2.")
    for n in SIZES:
        paired = risk.loc[(21, "unrestricted", n, "A_pct")]
        np.testing.assert_allclose(
            [paired.estimate, paired.low, paired.high],
            grid.loc[n, ["relative_volatility_advantage_pct", "relative_ci_low_pct",
                         "relative_ci_high_pct"]].to_numpy(dtype=float), rtol=0, atol=1e-8
        )

    tables = {}
    tables["01_universes"] = tabular("rrrrrr",
        [r"\(N\)", r"\(N/T\)", "Securities", "Companies", r"Cutoff (\$bn)", "Mean correlation"],
        [[n, f"{r.N_over_T:.3f}", int(r.securities), int(r.median_firms),
          f"{r.median_cutoff_bn:.1f}", f"{r.median_avg_corr:.3f}"] for n, r in desc.iterrows()])

    fields = [
        ("Annualized realized volatility", "annualized_volatility", 100, 2),
        ("Geometric annualized return", "geometric_annualized_return_252_day_convention", 100, 2),
        ("Maximum drawdown", "maximum_drawdown", 100, 2),
        ("Excess-return Sharpe ratio", "annualized_sharpe_monthly_excess", 1, 2),
        ("Monthly turnover", "mean_recurring_one_way_turnover", 100, 1),
    ]
    tables["02_performance"] = tabular("lrrr", ["Measure", "Sample GMV", "Shrinkage GMV", "Equal weight"],
        [[label] + [rf"\({scale * perf.loc[key, field]:.{places}f}\)" for key in NAMES]
         for label, field, scale, places in fields])

    headings = [r"\(N\)", "Sample", "Shrinkage", "Gap (pp)", r"95\% interval", r"Reduction (\%)"]
    tables["03_one_class"] = tabular("rrrrrr", headings, risk_rows(risk, "one_class"))
    blocks = [10, 21, 42]
    tables["04_blocks"] = tabular("lrrr", ["Contrast (pp)"] + [f"{b} sessions" for b in blocks],
        [[label] + [interval(risk.loc[(b, "unrestricted", n, key)]) for b in blocks]
         for label, n, key in [(r"\(D_{100}\)", 100, "D_pp"),
                               (r"\(100(A_{200}-A_{50})\)", 0, "endpoint_pp")]])

    ledger = pd.read_csv(backtest / "condition_numbers.csv")
    ratios = eigenvalue_ratios(ledger).groupby(level="n").median()
    tables["05_conditioning"] = tabular("rrrrr",
        [r"\(N\)", r"\(\kappa_S\)", r"\(\kappa_{\mathrm{LW}}\)", r"\(\kappa_S/\kappa_{\mathrm{LW}}\)",
         r"\(\lambda_{\min,\mathrm{LW}}/\lambda_{\min,S}\)"],
        [[n, f"{r.median_sample_condition:,.0f}", f"{r.median_shrinkage_condition:,.0f}",
          f"{r.median_paired_sample_over_shrinkage:.1f}", f"{ratios.loc[n, 'minimum_eigenvalue']:.1f}"]
         for n, r in conditions.iterrows()])

    tables["06_fit"] = tabular("rrrrrrrr",
        [r"\(N\)", "Sample", "LW", r"\(I_m\)", "Sample", "LW", r"\(O_m\)", r"\(O_m>0\)"],
        [[n, f"{r.past_S:.2f}", f"{r.past_LW:.2f}", rf"\({r.I:.2f}\)", f"{r.next_S:.2f}",
          f"{r.next_LW:.2f}", f"{r.O:.2f}", f"{int(r.months)} / 132"] for n, r in desc.iterrows()],
        group=[r"&\multicolumn{3}{c}{Estimation window}&\multicolumn{3}{c}{Following month}&\\",
               r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"])

    diag = pd.read_parquet(backtest / "diagnostics.parquet")
    turnover = pd.read_parquet(backtest / "turnover.parquet").query("not initial")
    shorts = diag.groupby(["strategy", "n"])["short_exposure"].median()
    high = turnover.loc[turnover.one_way_turnover.gt(1)].groupby(["strategy", "n"]).size()
    optimized = ("sample_gmv", "shrinkage_gmv")
    rows = [[f"{NAMES[key]}, short exposure", *[f"{shorts.loc[key, n]:.2f}" for n in SIZES]]
            for key in optimized]
    rows.extend([[NAMES[key] + r", turnover \(>100\%\)", *[high.get((key, n), 0) for n in SIZES]]
                 for key in optimized])
    tables["07_trading"] = tabular("lrrrr", ["Measure", *[rf"\(N={n}\)" for n in SIZES]], rows)

    tables["08_constraints"] = tabular("rrrrrr", headings,
        ["A. Unrestricted weights", *risk_rows(risk, "unrestricted"),
         "B. Long-only weights", *risk_rows(risk, "long_only")])

    with new_output(output) as work:
        for name, source in tables.items():
            (work / f"table_{name}.tex").write_text(source, encoding="utf-8")
        export_figures(summary, backtest, work, grid)
    print(f"Eight table bodies and six figures saved in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("data/summaries/baseline"))
    parser.add_argument("--backtest", type=Path, default=Path("data/results/baseline"))
    parser.add_argument("--comparisons", type=Path, default=Path("data/comparisons"))
    parser.add_argument("--output", type=Path, default=Path("data/exports"))
    args = parser.parse_args()
    export(args.summary, args.backtest, args.comparisons, args.output)
