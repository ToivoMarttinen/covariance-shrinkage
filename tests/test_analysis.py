"""Independent numerical and economic checks; all observations are synthetic."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.backtest import Portfolio, run_backtest, validate_execution
from thesis_analysis.common import DEFAULTS, read_config, save_json, verify_files
from thesis_analysis.data import (
    POINT_COLUMNS, RETURN_COLUMNS, PreparedData, build_samples, choose_universe,
    monthly_schedule, trading_sessions, return_matrix,
)
from thesis_analysis.demo import DEMO_CONFIG, make_demo
from thesis_analysis.estimators import centered_sample, constant_correlation, long_only_gmv
from thesis_analysis.reporting import (
    circular_indices, monthly_compound, paired_bootstrap, performance_table,
    return_panel, summarize,
)


def scalar_shrinkage(observations):
    """Independent scalar implementation of the paper's moment equations."""
    periods, count = observations.shape
    z = observations - observations.mean(axis=0)
    sample = np.zeros((count, count))
    for i in range(count):
        for j in range(count):
            sample[i, j] = sum(z[t, i] * z[t, j] for t in range(periods)) / periods
    mean_correlation = sum(
        sample[i, j] / np.sqrt(sample[i, i] * sample[j, j])
        for i in range(count) for j in range(i+1, count)
    ) / (count * (count-1) / 2)
    target = np.zeros_like(sample)
    pi, rho = 0.0, 0.0
    for i in range(count):
        for j in range(count):
            target[i, j] = sample[i, i] if i == j else (
                mean_correlation * np.sqrt(sample[i, i] * sample[j, j])
            )
            product_errors = [z[t, i] * z[t, j] - sample[i, j] for t in range(periods)]
            contribution = sum(v*v for v in product_errors) / periods
            pi += contribution
            if i == j:
                rho += contribution
            else:
                first = sum(
                    (z[t, i]**2 - sample[i, i]) * product_errors[t] for t in range(periods)
                ) / periods
                second = sum(
                    (z[t, j]**2 - sample[j, j]) * product_errors[t] for t in range(periods)
                ) / periods
                rho += mean_correlation / 2 * (
                    np.sqrt(sample[j, j] / sample[i, i]) * first
                    + np.sqrt(sample[i, i] / sample[j, j]) * second
                )
    gap = np.sum((sample-target)**2)
    intensity = np.clip((pi-rho) / (periods*gap), 0, 1)
    return sample, target, intensity, intensity*target+(1-intensity)*sample


class EstimatorTests(unittest.TestCase):
    def test_shrinkage_matches_independent_scalar_moments(self):
        rng = np.random.default_rng(183)
        x = rng.normal(size=(90, 5)) @ np.array([
            [1, .7, .1, .2, .1], [0, 1, .1, .3, -.1], [0, 0, .8, .1, -.5],
            [0, 0, 0, .7, .4], [0, 0, 0, 0, 1.2],
        ])
        expected = scalar_shrinkage(x)
        actual = constant_correlation(x)
        for result, reference in zip(
            [actual["sample"], actual["target"], actual["intensity"], actual["shrunk"]], expected
        ):
            np.testing.assert_allclose(result, reference, rtol=1e-11, atol=1e-12)
        self.assertGreater(actual["intensity"], 0)
        self.assertLess(actual["intensity"], 1)

    def test_normalization_target_diagonal_and_psd(self):
        x = np.random.default_rng(4).normal(size=(20, 6))
        result = constant_correlation(x)
        np.testing.assert_allclose(result["sample"], np.cov(x, rowvar=False, ddof=0))
        np.testing.assert_allclose(np.diag(result["target"]), np.diag(result["sample"]))
        self.assertGreaterEqual(np.linalg.eigvalsh(result["shrunk"]).min(), -1e-12)

    def test_scaling_and_column_permutation(self):
        x = np.random.default_rng(11).normal(size=(80, 5))
        original = constant_correlation(x)
        scaled = constant_correlation(x * 3)
        np.testing.assert_allclose(scaled["shrunk"], original["shrunk"] * 9)
        self.assertAlmostEqual(scaled["intensity"], original["intensity"])
        order = [4, 1, 0, 3, 2]
        other = constant_correlation(x[:, order])
        np.testing.assert_allclose(other["shrunk"], original["shrunk"][np.ix_(order, order)])

    def test_two_assets_degenerate_target(self):
        result = constant_correlation(np.random.default_rng(3).normal(size=(10, 2)))
        self.assertTrue(result["identical_sample_and_target"])
        np.testing.assert_allclose(result["sample"], result["shrunk"])

    def test_invalid_returns_are_rejected(self):
        for x in [np.ones((10, 3)), np.array([[1, 2], [np.nan, 3]])]:
            with self.assertRaises(ValueError):
                centered_sample(x)

    def test_gmv_matches_analytic_diagonal_solution(self):
        variances = np.array([1.0, 4.0, 9.0, 16.0])
        expected = (1/variances) / np.sum(1/variances)
        weights, _ = long_only_gmv(np.diag(variances))
        np.testing.assert_allclose(weights, expected, atol=1e-6)

    def test_long_only_boundary_and_singular_psd(self):
        weights, _ = long_only_gmv(np.array([[1., 2.], [2., 9.]]))
        np.testing.assert_allclose(weights, [1, 0], atol=1e-7)
        weights, _ = long_only_gmv(np.ones((3, 3)))
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertTrue((weights >= 0).all())
        with self.assertRaises(ValueError):
            long_only_gmv(np.array([[1., 2.], [2., 1.]]))


def quote(value, flag="NA", exit_flag="N", duration="D1"):
    return {"DlyRet": value, "DlyRetMissFlg": flag, "DlyRetDurFlg": duration, "DlyDelFlg": exit_flag}


class HoldingTests(unittest.TestCase):
    def test_weights_drift_and_turnover_uses_drifted_weights(self):
        portfolio = Portfolio()
        turnover, _ = portfolio.rebalance({"A": .5, "B": .5})
        self.assertEqual(turnover, 1)
        first, _ = portfolio.advance({"A": quote(.1), "B": quote(0)}, "day1")
        self.assertAlmostEqual(first, .05)
        self.assertAlmostEqual(portfolio.weights()["A"], .55/1.05)
        second, _ = portfolio.advance({"A": quote(0), "B": quote(.2)}, "day2")
        self.assertAlmostEqual(second, .10/1.05)
        self.assertAlmostEqual(portfolio.wealth, 1.15)
        turnover, _ = portfolio.rebalance({"A": .5, "B": .5})
        self.assertAlmostEqual(turnover, abs(.55/1.15-.5))

    def test_entering_and_exiting_positions_count_in_turnover(self):
        portfolio = Portfolio()
        portfolio.rebalance({"A": .5, "B": .5})
        turnover, _ = portfolio.rebalance({"C": .4, "D": .6})
        self.assertAlmostEqual(turnover, 1)

    def test_terminal_return_applied_once_then_proceeds_stay_in_cash(self):
        portfolio = Portfolio()
        portfolio.rebalance({"A": .5, "B": .5})
        realized, events = portfolio.advance(
            {"A": quote(-.5, exit_flag="Y"), "B": quote(0)}, "day1"
        )
        self.assertAlmostEqual(realized, -.25)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(portfolio.cash, .25)
        self.assertNotIn("A", portfolio.values)
        realized, _ = portfolio.advance({"B": quote(.1)}, "day2")
        self.assertAlmostEqual(realized, .05/.75)
        self.assertAlmostEqual(portfolio.cash, .25)
        self.assertAlmostEqual(portfolio.wealth, .8)

    def test_missing_held_and_missing_terminal_returns_stop(self):
        for quotes in [{}, {"A": quote(np.nan, "NT")}, {"A": quote(np.nan, "GP", "Y")}]:
            portfolio = Portfolio()
            portfolio.rebalance({"A": 1.0})
            with self.assertRaises(ValueError):
                portfolio.advance(quotes, "test-date")

    def test_zero_weight_stock_needs_no_future_record(self):
        portfolio = Portfolio()
        portfolio.rebalance({"A": 1.0, "B": 0.0})
        realized, _ = portfolio.advance({"A": quote(.02)}, "day1")
        self.assertAlmostEqual(realized, .02)

    def test_full_loss_is_retained(self):
        portfolio = Portfolio()
        portfolio.rebalance({"A": .5, "B": .5})
        realized, _ = portfolio.advance(
            {"A": quote(-1, exit_flag="Y"), "B": quote(.1)}, "day1"
        )
        self.assertAlmostEqual(realized, -.45)
        self.assertAlmostEqual(portfolio.wealth, .55)


def synthetic_rows():
    dates = pd.date_range("2014-12-23", periods=5, freq="D")
    rows = []
    for identifier in range(1, 7):
        for k, date in enumerate(dates):
            rows.append({
                "PERMNO": str(identifier), "PERMCO": str(100 + identifier),
                "Ticker": f"TEST{identifier}", "DlyCalDt": date,
                "DlyCap": float(1000-identifier*50), "DlyPrc": 10., "DlyPrcFlg": "TR",
                "SecInfoStartDt": "2010-01-01", "SecInfoEndDt": "2099-12-31",
                "SecurityType": "EQTY", "SecuritySubType": "COM", "ShareType": "NS",
                "USIncFlg": "Y", "IssuerType": "CORP", "PrimaryExch": "N",
                "ConditionalType": "RW", "TradingStatusFlg": "A", "DlyDelFlg": "N",
                "DlyRet": float((k-2)*(identifier+1)/100), "DlyRetMissFlg": "NA", "DlyRetDurFlg": "D1",
            })
    return pd.DataFrame(rows), dates


class MemoryData:
    def __init__(self, frame):
        self.frame = frame
        self.queries = []
    def read(self, start, end=None, permnos=None, columns=None):
        end = end if end is not None else start
        self.queries.append((pd.Timestamp(start), pd.Timestamp(end)))
        mask = self.frame["DlyCalDt"].between(start, end)
        if permnos is not None:
            mask &= self.frame["PERMNO"].isin(permnos)
        return self.frame.loc[mask, columns].copy()

    def return_history(self, dates, identifiers):
        raw = self.read(dates[0], dates[-1], identifiers, RETURN_COLUMNS)
        return return_matrix(raw).reindex(index=dates, columns=identifiers)


class SelectionTests(unittest.TestCase):
    def test_future_observations_cannot_change_selection_or_returns(self):
        frame, dates = synthetic_rows()
        original = choose_universe(MemoryData(frame), dates, 3, DEFAULTS)
        future = frame.loc[frame["DlyCalDt"].eq(dates[-1])].copy()
        future["DlyCalDt"] = dates[-1] + pd.Timedelta(days=20)
        future["DlyCap"] = [1, 2, 3, 1e12, 1e13, 1e14]
        future["DlyRet"] = np.nan
        future["SecurityType"] = "N/A"
        store = MemoryData(pd.concat([frame, future]))
        changed = choose_universe(store, dates, 3, DEFAULTS)
        pd.testing.assert_frame_equal(original[0], changed[0])
        pd.testing.assert_frame_equal(original[1], changed[1])
        self.assertTrue(all(end <= dates[-1] for _, end in store.queries))

    def test_history_requires_every_common_date(self):
        frame, dates = synthetic_rows()
        frame = frame.loc[~(frame["PERMNO"].eq("1") & frame["DlyCalDt"].eq(dates[2]))]
        matrix, members, audit = choose_universe(MemoryData(frame), dates, 3, DEFAULTS)
        self.assertEqual(members["PERMNO"].tolist(), ["2", "3", "4"])
        self.assertEqual(matrix.shape, (5, 3))
        self.assertEqual(audit["excluded_incomplete_history"], 1)
        self.assertEqual(audit["eligible_pool"], 5)

    def test_share_classes_are_selected_after_history_eligibility(self):
        frame, dates = synthetic_rows()
        frame.loc[frame["PERMNO"].eq("2"), "PERMCO"] = "101"
        _, members, _ = choose_universe(MemoryData(frame), dates, 3, DEFAULTS)
        self.assertEqual(members["PERMNO"].tolist(), ["1", "2", "3"])
        one_class = DEFAULTS | {"one_share_class_per_company": True}
        _, members, _ = choose_universe(MemoryData(frame), dates, 3, one_class)
        self.assertEqual(members["PERMNO"].tolist(), ["1", "3", "4"])
        frame.loc[frame["PERMNO"].eq("1") & frame["DlyCalDt"].eq(dates[0]), "DlyRet"] = np.nan
        _, members, _ = choose_universe(MemoryData(frame), dates, 3, one_class)
        self.assertEqual(members["PERMNO"].tolist(), ["2", "3", "4"])
        frame, dates = synthetic_rows()
        frame.loc[frame["PERMNO"].eq("1"), "PERMNO"] = "10"
        frame["DlyCap"] = 1000.
        _, members, counts = choose_universe(MemoryData(frame), dates, 3, DEFAULTS | {"candidate_batch_size": 2})
        self.assertEqual(members["PERMNO"].tolist(), ["2", "3", "4"])
        self.assertEqual(counts["eligible_pool"], 6)

    def test_funds_foreign_and_inactive_securities_are_excluded(self):
        frame, dates = synthetic_rows()
        frame.loc[frame["PERMNO"].eq("1"), "SecurityType"] = "FUND"
        frame.loc[frame["PERMNO"].eq("2"), "USIncFlg"] = "N"
        frame.loc[frame["PERMNO"].eq("3"), "TradingStatusFlg"] = "D"
        _, members, _ = choose_universe(MemoryData(frame), dates, 2, DEFAULTS)
        self.assertEqual(members["PERMNO"].tolist(), ["4", "5"])

    def test_metadata_must_be_effective_at_the_cutoff(self):
        frame, dates = synthetic_rows()
        frame.loc[frame["PERMNO"].eq("1"), "SecInfoStartDt"] = "2015-01-01"
        with self.assertRaisesRegex(ValueError, "not effective"):
            choose_universe(MemoryData(frame), dates, 3, DEFAULTS)

    def test_execution_failure_does_not_substitute_a_future_selected_stock(self):
        frame, dates = synthetic_rows()
        snapshot = frame.loc[frame["DlyCalDt"].eq(dates[-1])].copy()
        snapshot.loc[snapshot["PERMNO"].eq("1"), "TradingStatusFlg"] = "H"
        with self.assertRaisesRegex(ValueError, "not tradable"):
            validate_execution(snapshot, {"1", "2"}, str(dates[-1].date()))

    def test_calendar_and_information_trade_timing(self):
        config = DEFAULTS | {"lookbacks": [756]}
        sessions = trading_sessions(config)
        self.assertNotIn(pd.Timestamp("2012-10-29"), sessions)
        self.assertNotIn(pd.Timestamp("2012-10-30"), sessions)
        entry = monthly_schedule(config, sessions)[0]
        self.assertEqual(entry["information_date"], pd.Timestamp("2014-12-30"))
        self.assertEqual(entry["trade_date"], pd.Timestamp("2014-12-31"))
        self.assertEqual(entry["first_return_date"], pd.Timestamp("2015-01-02"))
        position = sessions.get_loc(entry["information_date"])
        self.assertEqual(sessions[position-755], pd.Timestamp("2011-12-28"))


class ReportingTests(unittest.TestCase):
    def make_panel(self):
        rng = np.random.default_rng(17)
        dates = pd.bdate_range("2015-01-01", periods=90)
        market = rng.normal(.001, .01, len(dates))
        data = {}
        for n in [3, 5]:
            data[(40, n, "sample_gmv")] = market * (1 + n/10)
            data[(40, n, "shrinkage_gmv")] = market * (1 + n/20)
            data[(40, n, "equal_weight")] = market * 1.2
        panel = pd.DataFrame(data, index=dates)
        panel.columns = pd.MultiIndex.from_tuples(panel.columns, names=["lookback", "n", "strategy"])
        return panel

    def test_compounding_is_not_summing_returns(self):
        data = pd.DataFrame({"x": [.1, -.1]}, index=pd.to_datetime(["2015-01-02", "2015-01-05"]))
        self.assertAlmostEqual(monthly_compound(data).iloc[0, 0], -.01)

    def test_bootstrap_is_paired_and_reproducible(self):
        panel = self.make_panel()
        first, h2 = paired_bootstrap(panel, 100, 5, 9)
        second, h2_second = paired_bootstrap(panel, 100, 5, 9)
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(h2, h2_second)
        for _, row in first.iterrows():
            expected = 1 - (1 + row["n"]/20)/(1 + row["n"]/10)
            self.assertAlmostEqual(row["relative_volatility_advantage"], expected)
            # Proportional returns imply a constant volatility ratio in EVERY paired resample.
            self.assertAlmostEqual(row["relative_ci_low"], expected)
            self.assertAlmostEqual(row["relative_ci_high"], expected)

    def test_circular_blocks_keep_consecutive_observations(self):
        indices = circular_indices(12, 3, np.random.default_rng(8))
        for block in indices.reshape(4, 3):
            np.testing.assert_array_equal(np.diff(block) % 12, [1, 1])

    def test_missing_strategy_day_is_rejected(self):
        records = [
            {"date": "2015-01-02", "lookback": 40, "n": 3, "strategy": "a", "return": .01},
            {"date": "2015-01-02", "lookback": 40, "n": 3, "strategy": "b", "return": .02},
            {"date": "2015-01-05", "lookback": 40, "n": 3, "strategy": "a", "return": .01},
        ]
        with self.assertRaisesRegex(ValueError, "complete"):
            return_panel(pd.DataFrame(records))

    def test_sharpe_requires_rf_and_initial_turnover_is_separate(self):
        panel = self.make_panel()
        records = []
        for t, n, name in panel.columns:
            records += [
                {"lookback": t, "n": n, "strategy": name, "initial": True, "one_way_turnover": 1.},
                {"lookback": t, "n": n, "strategy": name, "initial": False, "one_way_turnover": .2},
            ]
        table, _ = performance_table(panel, pd.DataFrame(records))
        self.assertTrue(table["annualized_sharpe_monthly_excess"].isna().all())
        np.testing.assert_allclose(table["mean_recurring_one_way_turnover"], .2)
        rf = pd.Series(.0001, index=panel.index)
        table, _ = performance_table(panel, pd.DataFrame(records), rf)
        monthly = monthly_compound(panel)[(40, 3, "sample_gmv")]
        monthly_rf = monthly_compound(rf.to_frame("rf"))["rf"]
        expected = np.sqrt(12)*(monthly-monthly_rf).mean()/(monthly-monthly_rf).std(ddof=1)
        self.assertAlmostEqual(table.iloc[0]["annualized_sharpe_monthly_excess"], expected)


class PipelineTests(unittest.TestCase):
    def test_full_synthetic_pipeline_and_integrity_checks(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary) / "demo"
            config = make_demo(root)
            config["bootstrap_repetitions"] = 30
            build_samples(root/"prepared", root/"samples", config)
            run_backtest(root/"prepared", root/"samples", root/"backtest")
            summarize(root/"backtest", root/"summary", root/"synthetic_rf.csv")
            daily = pd.read_parquet(root/"backtest"/"daily_returns.parquet")
            self.assertEqual(len(daily.groupby(["lookback", "n", "strategy"])), 12)
            counts = daily.groupby(["lookback", "n", "strategy"]).size()
            self.assertTrue(counts.eq(61).all())
            self.assertTrue((root/"summary"/"wealth.png").is_file())
            performance = pd.read_csv(root/"summary"/"performance.csv")
            self.assertTrue(performance["annualized_sharpe_monthly_excess"].notna().all())
            with self.assertRaisesRegex(ValueError, "already exists"):
                build_samples(root/"prepared", root/"samples", config)
            with self.assertRaisesRegex(ValueError, "marker"):
                PreparedData(root/"prepared", synthetic_demo=False)
            extra = root/"prepared"/"crsp_daily_extra.parquet"
            extra.write_bytes((root/"prepared"/"crsp_daily_2015.parquet").read_bytes())
            with self.assertRaisesRegex(ValueError, "file list changed"):
                run_backtest(root/"prepared", root/"samples", root/"unexpected-input-run")
            extra.unlink()
            manifest = json.loads((root/"samples"/"manifest.json").read_text())
            file = root/"samples"/manifest["sample_files"][0]["name"]
            with file.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_files(root/"samples", manifest["sample_files"])

    def test_missing_whole_market_day_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"demo"
            config = make_demo(root)
            file = root/"prepared"/"crsp_daily_2015.parquet"
            data = pd.read_parquet(file)
            data = data.loc[data["DlyCalDt"].ne(pd.Timestamp("2015-01-06"))]
            data.to_parquet(file, index=False)
            store = PreparedData(root/"prepared", synthetic_demo=True)
            sessions = trading_sessions(config)
            dates = sessions[(sessions >= "2015-01-02") & (sessions <= "2015-01-09")]
            with self.assertRaisesRegex(ValueError, "Missing dates"):
                store.check_calendar(dates)


if __name__ == "__main__":
    unittest.main()
