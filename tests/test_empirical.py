"""Numerical reference calculations and regression checks for timing and signed returns."""
from pathlib import Path
import sys
import contextlib
import io
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thesis_analysis.backtest import Portfolio, confirmed_halt_marks, run_backtest
from thesis_analysis.data import build_samples, monthly_schedule, return_matrix, trading_sessions
from thesis_analysis.demo import make_demo
from thesis_analysis.diagnostics import formation_tables
from thesis_analysis.estimators import constant_correlation, unrestricted_gmv
from thesis_analysis.reporting import load_risk_free, paired_bootstrap, summarize


class Estimators(unittest.TestCase):
    def test_intensity_against_observation_level_definition(self):
        rng = np.random.default_rng(487)
        x = rng.standard_t(7, (61, 8))
        x[:, 7] = .8 * x[:, 6] + .4 * x[:, 7]
        x *= np.arange(1, 9)
        x -= x.mean(0)
        t, n = x.shape
        s = sum(np.outer(row, row) for row in x) / t
        sd = np.sqrt(s.diagonal())
        correlation = np.mean([s[i, j] / (sd[i] * sd[j]) for i in range(n) for j in range(i)])
        f = correlation * np.outer(sd, sd)
        np.fill_diagonal(f, s.diagonal())
        errors = np.array([np.outer(row, row) - s for row in x])
        p = np.mean(errors ** 2, axis=0)
        rho = p.trace()
        for i in range(n):
            for j in range(n):
                if i != j:
                    theta_i = np.mean(errors[:, i, i] * errors[:, i, j])
                    theta_j = np.mean(errors[:, j, j] * errors[:, i, j])
                    rho += correlation / 2 * (sd[j] / sd[i] * theta_i + sd[i] / sd[j] * theta_j)
        delta = np.clip((p.sum() - rho) / (t * ((f - s) ** 2).sum()), 0, 1)
        info = constant_correlation(x)
        self.assertTrue(0 < delta < 1)
        assert_allclose(info["sample"], s, atol=1e-12)
        assert_allclose(info["intensity"], delta)
        assert_allclose(info["shrunk"], (1 - delta) * s + delta * f, atol=1e-12)
        assert_allclose(info["shrunk"].diagonal(), s.diagonal())

    def test_same_target_and_sample_for_two_stocks(self):
        x = np.array([[0., .02], [.01, -.03], [.02, .006], [0, .03]])
        info = constant_correlation(x)
        assert_allclose(info["sample"], info["shrunk"])
        self.assertTrue(info["identical_sample_and_target"])
        self.assertEqual(info["intensity"], 0)

    def test_signed_unbounded_gmv_and_scale(self):
        a = np.array([[1., 1.4], [1.4, 2.]])
        for scale in [1e-8, 1, 1e8]:
            w, d = unrestricted_gmv(a * scale)
            assert_allclose(w, [3, -2])
            self.assertGreater(abs(w).sum(), 3)
            self.assertAlmostEqual(d["condition_number"], np.linalg.cond(a))
            self.assertLess(d["scaled_kkt_residual"], 1e-12)

    def test_singular_range_and_nullspace(self):
        for matrix, expect, method in [(np.ones((2, 2)), [.5, .5], "range_min_norm"),
                (np.array([[1, 2], [2, 4]]), [2, -1], "nullspace_min_norm")]:
            w, diagnostic = unrestricted_gmv(matrix)
            assert_allclose(w, expect)
            self.assertEqual(diagnostic["method"], method)
            self.assertTrue(np.isinf(diagnostic["condition_number"]))
            self.assertEqual(diagnostic["numerical_rank"], 1)
        with self.assertRaises(ValueError):
            unrestricted_gmv(np.array([[1, 2], [2, 1]]))

    def test_rank_tolerance_and_condition_number(self):
        eps = np.finfo(float).eps
        for scale in [1e-12, 1., 1e12]:
            for small, rank in [(4 * eps, 2), (eps, 1), (-eps, 1)]:
                _, info = unrestricted_gmv(scale * np.diag([small, 1.]))
                self.assertEqual(info["numerical_rank"], rank)
                self.assertEqual(info["numerically_singular"], rank == 1)
                self.assertAlmostEqual(info["rank_tolerance"] / scale, 2 * eps)
                if rank == 2:
                    assert_allclose(info["condition_number"], 1 / small)
                else:
                    self.assertTrue(np.isinf(info["condition_number"]))
            with self.assertRaisesRegex(ValueError, "Indefinite"):
                unrestricted_gmv(scale * np.diag([-4 * eps, 1.]))

    def test_offsetting_positions_in_three_stock_example(self):
        sample = 1e-4 * np.array([[1., 1.4, 0], [1.4, 2, 0], [0, 0, 1]])
        sd = np.sqrt(sample.diagonal())
        target = 1.4 / (3 * np.sqrt(2)) * np.outer(sd, sd)
        np.fill_diagonal(target, sample.diagonal())
        w, s = unrestricted_gmv(sample)
        v, lw = unrestricted_gmv((sample + target) / 2)
        assert_allclose(w, [5/2, -5/3, 1/6])
        assert_allclose(v, [.5007, -.0007, .5001], atol=.0001)
        assert_allclose([s["condition_number"], lw["condition_number"]], [223, 5.93], rtol=.002)
        self.assertAlmostEqual(w @ sample @ w, 1e-4 / 6)
        self.assertAlmostEqual(v @ sample @ v - w @ sample @ w, (v - w) @ sample @ (v - w))


def quote(value, duration="D1", terminal=False):
    return {"DlyRet": value, "DlyRetMissFlg": "NA", "DlyRetDurFlg": duration,
            "DlyDelFlg": "Y" if terminal else "N"}


class HoldingAccounting(unittest.TestCase):
    def test_identified_halt_preserves_signed_position_and_books_reopening_once(self):
        dates = pd.DatetimeIndex(["2020-11-05", "2020-11-06", "2020-11-09"])
        cases = pd.DataFrame([{"PERMNO": "2", "halt_date": dates[1], "reopen_date": dates[2]}])
        obs = pd.DataFrame({"DlyCalDt": dates, "PERMNO": ["2"] * 3, "DlyDelFlg": ["N"] * 3,
                            "DlyPrc": [100., np.nan, 80.], "DlyPrcFlg": ["TR","MP","TR"],
                            "DlyRet": [0., np.nan, -.2], "DlyRetMissFlg": ["NA","MP","NA"],
                            "DlyRetDurFlg": ["D1","MR","P1"]})
        marks, ledger = confirmed_halt_marks(cases, obs, dates)
        self.assertEqual([row["action"] for row in ledger], ["last_close", "two_session_return"])
        portfolio = Portfolio()
        portfolio.rebalance({"1": 1.5, "2": -.5})
        for i, expected in [(1, 0.), (2, .1)]:
            daily, _ = portfolio.advance({"1": quote(0), "2": obs.iloc[i].to_dict()}, dates[i], marks[dates[i]])
            self.assertAlmostEqual(daily, expected)
        self.assertAlmostEqual(portfolio.wealth, 1.1)
        self.assertTrue(pd.isna(return_matrix(obs).loc[dates[1], "2"]))
        self.assertTrue(pd.isna(return_matrix(obs).loc[dates[2], "2"]))
        for field, value in [("DlyRetDurFlg", "P2"), ("DlyRet", .2), ("DlyDelFlg", "Y")]:
            changed = obs.copy()
            changed.loc[2, field] = value
            with self.assertRaisesRegex(ValueError, "evidence differs"):
                confirmed_halt_marks(cases, changed, dates)
        with self.assertRaisesRegex(ValueError, "bracketed"):
            confirmed_halt_marks(cases, obs, dates[1:])

    def test_drift_short_exit_and_cash(self):
        p = Portfolio()
        p.rebalance({"41": 1.5, "42": -.5})
        ret, events = p.advance({"41": quote(.1), "42": quote(-.2, "DD", True)}, "first")
        self.assertAlmostEqual(ret, .25)
        self.assertAlmostEqual(p.weights()["41"], 1.65 / 1.25)
        self.assertAlmostEqual(p.cash, -.4)
        self.assertAlmostEqual(events[0]["proceeds_fraction_of_start_wealth"], -.4)
        r2, _ = p.advance({"41": quote(.01)}, "second")
        self.assertAlmostEqual(r2, 1.65 / 1.25 * .01)
        self.assertAlmostEqual(sum(p.weights().values()), 1)

    def test_signed_turnover_and_execution_cash(self):
        p = Portfolio()
        turnover, ledger = p.rebalance({"1": 3., "2": -2.})
        self.assertEqual(turnover, 3)
        turnover, ledger = p.rebalance({"1": 1.4, "3": -.4}, terminal={"3"})
        self.assertAlmostEqual(turnover, (1.6 + 2 + .4) / 2)
        rows = {row["PERMNO"]: row for row in ledger}
        self.assertEqual(rows["3"]["target_weight"], -.4)
        self.assertEqual(rows["3"]["filled_weight"], 0)
        self.assertEqual(rows["CASH"]["filled_weight"], -.4)
        self.assertEqual(rows["2"]["pretrade_weight"], -2)

    def test_unresolved_returns_and_insolvency_preserve_pre_return_state(self):
        p = Portfolio()
        p.rebalance({"1": 2., "2": -1.})
        for obs, message in [(quote(np.nan), "Unresolved"), (quote(.1, "P1"), "Unresolved"),
                             (quote(1.5), "exhausted")]:
            before = p.weights()
            with self.assertRaisesRegex(ValueError, message):
                p.advance({"1": quote(.1), "2": obs}, "day")
            self.assertEqual(p.weights(), before)


class DataAndInference(unittest.TestCase):
    def test_condition_summary_uses_paired_ratios_and_counts_all_singular_months(self):
        condition_pairs = [(12., 4.), (100., 50.), (3., 1.), (np.inf, 4.), (np.inf, np.inf), (4., np.inf)]
        dates = pd.bdate_range("2020-01-01", "2020-06-30")
        strategies = ["sample_gmv", "shrinkage_gmv"]
        cols = pd.MultiIndex.from_product([[252], [3], strategies])
        panel = pd.DataFrame(np.random.default_rng(2).normal(size=(len(dates), 2)), index=dates, columns=cols)
        fits, weights = [], []
        for i, m in enumerate(dates.to_period("M").unique()):
            for j, name in enumerate(strategies):
                base = {"month": str(m), "lookback": 252, "n": 3, "strategy": name,
                        "information_date": str(m.start_time.date()), "trade_date": str(m.start_time.date())}
                fits.append(base | {"condition_number": condition_pairs[i][j], "sample_daily_variance": .0001 * (j+1),
                                    "gross_exposure": 2 if i in (1, 3) and j == 0 else 1, "short_exposure": 0})
                weights.append(base | {"PERMNO": "1", "filled_weight": 1.})
        tables = formation_tables(panel, pd.DataFrame(fits), pd.DataFrame(weights))
        row = tables["conditioning_summary.csv"].iloc[0]
        assert_allclose(row[["median_sample_condition", "median_shrinkage_condition",
                            "median_paired_sample_over_shrinkage"]].to_numpy(dtype=float), [8, 4, 3])
        self.assertAlmostEqual(row["shrinkage_lower_pct"], 100 * 4/6)
        self.assertEqual((row["singular_sample"], row["singular_shrinkage"]), (2, 2))
        self.assertEqual(set(tables["peak_gross_exposure.csv"]["month"]), {"2020-02"})
        self.assertTrue(tables["extreme_positions.csv"].query("position == 'short'")["PERMNO"].isna().all())

    def test_ciz_duration_missing_and_delisting_semantics(self):
        dates = pd.bdate_range("2020-01-01", periods=6)
        f = pd.DataFrame({
            "PERMNO": "123", "DlyCalDt": dates, "DlyRet": [0, .02, .04, np.nan, -.6, .1],
            "DlyRetMissFlg": ["NA", "NA", "NA", "MP", "NA", "NA"],
            "DlyRetDurFlg": ["D1", "D3", "P1", "MR", "DD", "DD"],
            "DlyDelFlg": ["N", "N", "N", "N", "Y", "N"],
        })
        assert_allclose(return_matrix(f)["123"], [0, .02, np.nan, np.nan, -.6, np.nan], equal_nan=True)

    def test_bootstrap_against_direct_joint_indexing(self):
        x = np.random.default_rng(5).normal(size=(33, 3))
        keys = pd.MultiIndex.from_product([[252], [50], ["sample_gmv", "shrinkage_gmv", "equal_weight"]])
        panel = pd.DataFrame(x, columns=keys)
        block, seed, draws = 4, 441, 77
        starts = np.random.default_rng(seed).integers(len(x), size=(draws, 9))
        independent = []
        for start in starts:
            idx = ((start[:, None] + np.arange(block)) % len(x)).ravel()[:len(x)]
            s, lw, eq = np.std(x[idx], axis=0, ddof=1) * np.sqrt(252)
            independent.append([s-lw, eq-lw, eq-s])
        table, _ = paired_bootstrap(panel, draws, block, seed)
        columns = [["difference_ci_low", "equal_shrinkage_low", "equal_sample_low"],
                   ["difference_ci_high", "equal_shrinkage_high", "equal_sample_high"]]
        for q, names in zip([.025, .975], columns):
            assert_allclose(table.loc[0, names].astype(float), np.quantile(independent, q, axis=0))

    def test_h2_is_paired_and_monthly_rf_units(self):
        x = np.random.default_rng(2).normal(size=32)
        panel = pd.DataFrame({(8, n, s): x * mult for n in [2, 3] for s, mult in
                              [("sample_gmv", 1), ("shrinkage_gmv", .9 if n == 2 else .8),
                               ("equal_weight", 1.1)]})
        _, h2 = paired_bootstrap(panel, 120, 3, 7)
        assert_allclose(h2.loc[0, ["relative_advantage_high_minus_low", "ci_low", "ci_high"]], .1)
        dates = pd.bdate_range("2020-01-01", "2020-02-28")
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "factors.zip"
            with zipfile.ZipFile(file, "w") as z:
                z.writestr("f.csv", "Prologue\n,Mkt-RF,SMB,HML,RF\n202001,1,2,3,0.12\n"
                           "202002,1,2,3,0.10\n\nAnnual Factors\n2020,1,2,3,1.5\n")
            assert_allclose(load_risk_free(file, dates), [.0012, .001])
            with self.assertRaisesRegex(ValueError, "cover"):
                load_risk_free(file, dates.append(pd.DatetimeIndex(["2020-03-01"])))

    def test_signal_trade_and_first_holding_day_through_public_pipeline(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "study"
            cfg = make_demo(root)
            cfg.update(lookbacks=[8], universe_sizes=[3], bootstrap_repetitions=30)
            calendar = trading_sessions(cfg)
            first = monthly_schedule(cfg, calendar)[0]
            # A future capitalization jump cannot promote a security at the signal date.
            path = root / "prepared" / "crsp_daily_2014.parquet"
            raw = pd.read_parquet(path)
            on_trade = raw["DlyCalDt"].eq(first["trade_date"])
            raw.loc[on_trade & raw["PERMNO"].eq("10009"), "DlyCap"] = 1e12
            raw.loc[on_trade, "DlyRet"] = .4
            raw.to_parquet(path, index=False)
            build_samples(root/"prepared", root/"samples", cfg)
            run_backtest(root/"prepared", root/"samples", root/"backtest")
            summarize(root/"backtest", root/"summary", root/"synthetic_rf.csv")
            ledger = pd.read_parquet(root/"backtest"/"weights.parquet")
            w = ledger.query("month == '2015-01' and strategy == 'sample_gmv' and PERMNO != 'CASH'")
            self.assertEqual(w.PERMNO.tolist(), ["10001", "10002", "10003"])
            self.assertEqual(w.eligible_pool.iloc[0], 9)
            ids = w.PERMNO.tolist()
            trailing = raw.loc[raw.DlyCalDt.le(first["information_date"])].pivot(
                index="DlyCalDt", columns="PERMNO", values="DlyRet").sort_index()
            cov = np.cov(trailing[ids].tail(8), rowvar=False, bias=True)
            direct = np.linalg.solve(cov, np.ones(3))
            direct /= direct.sum()
            assert_allclose(w.target_weight, direct)
            records = pd.read_parquet(root/"prepared"/"crsp_daily_2015.parquet")
            holding = records.pivot(index="DlyCalDt", columns="PERMNO", values="DlyRet")[ids].loc["2015-01"]
            daily = pd.read_parquet(root/"backtest"/"daily_returns.parquet").query("strategy == 'sample_gmv'")
            self.assertAlmostEqual(daily["return"].iloc[0], direct @ holding.iloc[0])
            dollars = direct * (1 + holding).prod().to_numpy()
            feb = ledger.query("month == '2015-02' and strategy == 'sample_gmv' and PERMNO != 'CASH'")
            assert_allclose(feb.pretrade_weight, dollars / dollars.sum())
            ledger_k = pd.read_csv(root/"backtest"/"condition_numbers.csv")
            self.assertEqual(set(ledger_k.matrix), {"sample", "shrunk", "target"})
            actual = ledger_k.query("month == '2015-01' and matrix == 'sample'").iloc[0]
            self.assertAlmostEqual(actual.condition_number, np.linalg.cond(cov))
            gaps = pd.read_csv(root/"summary"/"paired_monthly_risk.csv")
            self.assertTrue(gaps.historical_gap_pp.le(1e-8).all())
            self.assertTrue(gaps.holding_days.gt(1).all())

    def test_execution_failure_retains_positions_and_no_partial_results(self):
        import json
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)/"study"
            cfg = make_demo(root)
            cfg.update(lookbacks=[8], universe_sizes=[3])
            path = root/"prepared"/"crsp_daily_2014.parquet"
            raw = pd.read_parquet(path)
            mask = raw.DlyCalDt.eq("2014-12-31") & raw.PERMNO.eq("10001")
            raw.loc[mask, "DlyPrcFlg"] = "BA"
            raw.to_parquet(path, index=False)
            build_samples(root/"prepared", root/"samples", cfg)
            with self.assertRaisesRegex(ValueError, "Reconciliation record"):
                run_backtest(root/"prepared", root/"samples", root/"backtest")
            error = json.loads(next(root.glob("backtest-reconciliation-*.json")).read_text())
            self.assertEqual(error["date"], "2014-12-31")
            self.assertIn("10001", error["target"])
            partial = pd.read_csv(root / error["partial_condition_ledger"])
            self.assertEqual(set(partial.matrix), {"sample", "shrunk", "target"})
            self.assertFalse((root/"backtest").exists())
            raw.loc[mask, ["DlyDelFlg", "TradingStatusFlg"]] = ["Y", "D"]
            raw.to_parquet(path, index=False)
            build_samples(root/"prepared", root/"exit-samples", cfg)
            run_backtest(root/"prepared", root/"exit-samples", root/"exit-backtest")
            fills = pd.read_parquet(root/"exit-backtest"/"weights.parquet")
            first = fills.query("month == '2015-01' and strategy == 'sample_gmv'").set_index("PERMNO")
            self.assertTrue(first.loc["10001", "execution_exit"])
            self.assertEqual(first.loc["10001", "filled_weight"], 0)
            self.assertEqual(first.loc["CASH", "filled_weight"], first.loc["10001", "target_weight"])


if __name__ == "__main__":
    unittest.main()
