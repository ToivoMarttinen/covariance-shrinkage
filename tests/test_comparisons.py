"""Tests for matched contrasts and portfolio constraints. All returns are synthetic."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from thesis_analysis.backtest import run_backtest
from thesis_analysis.comparisons import bootstrap_contrasts, omit_halt_sessions
from thesis_analysis.data import build_samples
from thesis_analysis.demo import make_demo
from thesis_analysis.reporting import paired_bootstrap


class PairedRisk(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2020-01-02", periods=48)
        rng = np.random.default_rng(42)
        self.panel = pd.DataFrame({
            (n, strategy): rng.normal(0, sd, len(dates))
            for n in (50, 100, 150, 200)
            for strategy, sd in [("sample_gmv", 0.012), ("shrinkage_gmv", 0.01), ("equal_weight", 0.016)]
        }, index=dates)
        self.panel.columns.names = ["n", "strategy"]

    def test_paired_draws_agree_with_baseline_implementation(self):
        panel = pd.concat({252: self.panel}, axis=1)
        for block in (10, 21, 42):
            result = bootstrap_contrasts({"unrestricted": self.panel}, 41, block, 8)
            result = result.set_index(["n", "metric"])[["estimate", "low", "high"]]
            by_size, endpoint = paired_bootstrap(panel, 41, block, 8)
            gap = by_size.set_index("n").loc[100]
            fields = ["volatility_difference_sample_minus_shrinkage", "difference_ci_low", "difference_ci_high"]
            np.testing.assert_allclose(result.loc[(100, "D_pp")], 100 * gap[fields])
            fields = ["relative_advantage_high_minus_low", "ci_low", "ci_high"]
            np.testing.assert_allclose(result.loc[(0, "endpoint_pp")], 100 * endpoint.iloc[0][fields])

    def test_identical_returns_have_zero_paired_changes_even_if_reordered(self):
        result = bootstrap_contrasts(
            {"unrestricted": self.panel, "long_only": self.panel.iloc[:, ::-1]}, 50, 7, 42
        )
        changes = result.loc[result.metric.str.endswith("_change_pp")]
        self.assertEqual(len(changes), 17)
        np.testing.assert_allclose(changes[["estimate", "low", "high"]], 0, atol=1e-12)

    def test_change_in_relative_gain_has_percentage_point_units(self):
        modified = self.panel.copy()
        modified[200, "shrinkage_gmv"] = 0.75 * modified[200, "sample_gmv"]
        modified[50, "shrinkage_gmv"] = 0.95 * modified[50, "sample_gmv"]
        result = bootstrap_contrasts({"unrestricted": modified}, 50, 7, 42)
        endpoint = result.loc[result.metric.eq("endpoint_pp")]
        np.testing.assert_allclose(endpoint[["estimate", "low", "high"]], 20, atol=1e-10)

    def test_unmatched_dates_fail_before_resampling(self):
        with self.assertRaisesRegex(ValueError, "same trading dates"):
            bootstrap_contrasts({"unrestricted": self.panel, "one_class": self.panel.iloc[1:]}, 20, 5, 1)

    def test_missing_portfolio_fails_before_resampling(self):
        with self.assertRaisesRegex(ValueError, "missing or repeated"):
            bootstrap_contrasts({"unrestricted": self.panel.iloc[:, :-1]}, 20, 5, 1)

    def test_halt_check_drops_six_days_together(self):
        dates = self.panel.index
        cases = pd.DataFrame({"halt_date": dates[0:6:2], "reopen_date": dates[1:6:2]})
        res = omit_halt_sessions(self.panel, cases).iloc[0]
        self.assertEqual(res.sessions, len(dates) - 6)
        vol = self.panel.iloc[6:].std() * np.sqrt(252)
        self.assertAlmostEqual(res.D_100_pp, 100 * (vol[100, "sample_gmv"] - vol[100, "shrinkage_gmv"]))
        cases.loc[0, "halt_date"] = dates[1]
        with self.assertRaisesRegex(ValueError, "distinct"):
            omit_halt_sessions(self.panel, cases)


class PortfolioDesigns(unittest.TestCase):
    def test_two_classes_and_constrained_solution(self):
        with TemporaryDirectory() as work, redirect_stdout(io.StringIO()):
            root = Path(work) / "demo"
            cfg = make_demo(root) | {"lookbacks": [40], "universe_sizes": [3, 5], "candidate_batch_size": 1}
            prepared = root / "prepared"
            # The second security becomes another share class of the first firm.
            for path in prepared.glob("*.parquet"):
                data = pd.read_parquet(path)
                data.loc[data.PERMNO.eq("10002"), "PERMCO"] = "9001"
                data.to_parquet(path, index=False)
            for name, changes in [
                ("base", {}), ("constrained", {"long_only": True}),
                ("single", {"one_share_class_per_company": True}),
            ]:
                build_samples(prepared, root / name, cfg | changes)
                run_backtest(prepared, root / name, root / f"{name}_run")
            sample = "T40_2015-01_members.parquet"
            original = pd.read_parquet(root / "base" / sample)
            constrained = pd.read_parquet(root / "constrained" / sample)
            single = pd.read_parquet(root / "single" / sample)
            pd.testing.assert_frame_equal(original, constrained)
            self.assertEqual(original.PERMCO.nunique(), 4)
            self.assertEqual(single.PERMNO.tolist(), ["10001", "10003", "10004", "10005", "10006"])
            w = pd.read_parquet(root / "constrained_run" / "weights.parquet")
            self.assertGreaterEqual(w.filled_weight.min(), 0)
            np.testing.assert_allclose(w.groupby(["n", "month", "strategy"]).filled_weight.sum(), 1)
            daily = [
                pd.read_parquet(root / f"{name}_run" / "daily_returns.parquet").query(
                    "strategy == 'equal_weight'"
                ) for name in ("base", "constrained")
            ]
            pd.testing.assert_frame_equal(*daily)


if __name__ == "__main__":
    unittest.main()
