"""Paired risk contrasts for the baseline, long-only and one-class designs."""

import numpy as np
import pandas as pd

from .reporting import circular_indices


STRATEGIES = ("sample_gmv", "shrinkage_gmv", "equal_weight")


def aligned_returns(panels):
    """Match (size, strategy) columns and dates before drawing any blocks."""
    if not panels or next(iter(panels)) != "unrestricted":
        raise ValueError("Supply the unrestricted panel first.")
    base = panels["unrestricted"]
    dates = base.index
    if len(dates) < 2 or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Supply unique dates in chronological order.")
    sizes = sorted(base.columns.get_level_values("n").unique())
    columns = pd.MultiIndex.from_product([sizes, STRATEGIES], names=["n", "strategy"])
    values = []
    for name, panel in panels.items():
        if not dates.equals(panel.index):
            raise ValueError(f"{name} must use the same trading dates as the baseline.")
        if not panel.columns.is_unique or len(panel.columns) != len(columns):
            raise ValueError(f"{name} has missing or repeated portfolio series.")
        x = panel.reindex(columns=columns).to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"{name} has incomplete or nonfinite returns.")
        values.append(x)
    return sizes, np.ascontiguousarray(np.column_stack(values))


def bootstrap_contrasts(panels, repetitions, block_length, seed):
    """Use one date draw across all sizes, strategies and investment rules.

    Row zero is the observed estimate. Compute percentiles from the remaining
    rows only. A change is always unrestricted minus the named comparison.
    """
    if repetitions < 2:
        raise ValueError("At least two bootstrap replications are required.")
    sizes, values = aligned_returns(panels)
    rng = np.random.default_rng(seed)
    scale = 100 * np.sqrt(252)
    estimates = np.empty((repetitions + 1, values.shape[1]))
    estimates[0] = scale * values.std(axis=0, ddof=1)
    for i in range(1, repetitions + 1):
        ids = circular_indices(len(values), block_length, rng)
        estimates[i] = scale * values[ids].std(axis=0, ddof=1)

    # Axes are draw, design, size and strategy.
    volatility = estimates.reshape(repetitions + 1, len(panels), len(sizes), 3)
    sample, shrunk, equal = (volatility[..., j] for j in range(3))
    if (sample <= 0).any():
        raise ValueError("Relative reductions require positive sample GMV volatility.")
    gap = sample - shrunk
    relative = 100 * (1 - shrunk / sample)
    endpoint = relative[:, :, -1] - relative[:, :, 0]
    metrics = {
        "sample_pct": sample, "shrinkage_pct": shrunk, "equal_pct": equal,
        "D_pp": gap, "A_pct": relative, "sample_minus_equal_pp": sample - equal,
        "equal_minus_shrinkage_pp": equal - shrunk,
    }
    changes = {
        "D_change_pp": gap, "sample_change_pp": sample,
        "shrinkage_change_pp": shrunk, "A_change_pp": relative,
    }
    rows = []

    def record(metric, series, n, design):
        low, high = np.quantile(series[1:], [0.025, 0.975])
        rows.append((block_length, design, n, metric, series[0], low, high))

    for k, design in enumerate(panels):
        # n = 0 denotes a contrast between the two endpoint sizes.
        record("endpoint_pp", endpoint[:, k], 0, design)
        if k:
            record("endpoint_change_pp", endpoint[:, 0] - endpoint[:, k], 0, design)
        for j, n in enumerate(sizes):
            for label, x in metrics.items():
                record(label, x[:, k, j], n, design)
            if k:
                for label, x in changes.items():
                    record(label, x[:, 0, j] - x[:, k, j], n, design)
    return pd.DataFrame(rows, columns=["block", "design", "n", "metric", "estimate", "low", "high"])


def omit_halt_sessions(panel, cases):
    """Drop the same halt and reopening sessions from every realized series."""
    days = pd.to_datetime(cases[["halt_date", "reopen_date"]].to_numpy().ravel())
    if not len(days) or not days.is_unique or not days.isin(panel.index).all():
        raise ValueError("Expected distinct halt and reopening dates in the panel.")
    reduced = panel.drop(index=days)
    vol = reduced.std(ddof=1).unstack("strategy") * (100 * np.sqrt(252))
    gap = vol.sample_gmv - vol.shrinkage_gmv
    relative = 100 * gap / vol.sample_gmv
    return pd.DataFrame({
        "sessions": len(reduced), "D_100_pp": [gap.loc[100]],
        "endpoint_pp": [relative.loc[200] - relative.loc[50]],
    })
