"""Boundary checks for input validation and local halt reconstruction."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.build_halt_file import reconcile
from thesis_analysis.common import read_config
from thesis_analysis.data import PreparedData
from thesis_analysis.demo import make_demo
from thesis_analysis.estimators import long_only_gmv
from thesis_analysis.reporting import paired_bootstrap


class BootstrapInputs(unittest.TestCase):
    def setUp(self):
        series = np.linspace(-0.02, 0.02, 15)
        self.panel = pd.DataFrame({
            (10, 4, name): series * scale
            for name, scale in (("sample_gmv", 1.0), ("shrinkage_gmv", 0.8), ("equal_weight", 1.1))
        })

    def test_out_of_order_dates(self):
        with self.assertRaisesRegex(ValueError, "chronological"):
            paired_bootstrap(self.panel.iloc[::-1], 10, 3, 5)

    def test_repeated_dates(self):
        repeated = pd.concat([self.panel, self.panel.tail(1)])
        with self.assertRaisesRegex(ValueError, "unique dates"):
            paired_bootstrap(repeated, 10, 3, 5)

    def test_duplicate_portfolio(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            paired_bootstrap(pd.concat([self.panel, self.panel], axis=1), 10, 3, 5)

    def test_incomplete_strategies(self):
        with self.assertRaisesRegex(ValueError, "three strategy"):
            paired_bootstrap(self.panel.iloc[:, :2], 10, 3, 5)

    def test_incomplete_returns(self):
        self.panel.iloc[3, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            paired_bootstrap(self.panel, 10, 3, 5)

    def test_single_row(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            paired_bootstrap(self.panel.head(1), 10, 1, 5)


class InputChecks(unittest.TestCase):
    def test_empty_matrix(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            long_only_gmv(np.empty((0, 0)))

    def test_invalid_variance_floor(self):
        with TemporaryDirectory() as work:
            config = Path(work) / "config.json"
            for value in (True, None, "small", -1):
                config.write_text(json.dumps({"min_daily_variance": value}))
                with self.assertRaisesRegex(ValueError, "min_daily_variance"):
                    read_config(config)

    def test_halt_lookup_checks_licensed_schema_on_synthetic_data(self):
        with TemporaryDirectory() as work:
            demo = Path(work) / "demo"
            make_demo(demo)
            prepared = demo / "prepared"
            file = prepared / "crsp_daily_2015.parquet"
            frame = pd.read_parquet(file)
            sessions = pd.DatetimeIndex(frame.DlyCalDt.unique()).sort_values()
            before, halt, reopen = sessions[:3]
            selected = frame.Ticker.eq("SYNTH0")
            frame.loc[selected & frame.DlyCalDt.eq(before), "DlyPrc"] = 20.
            frame.loc[selected & frame.DlyCalDt.eq(halt), [
                "DlyPrc", "DlyRet", "DlyPrcFlg", "DlyRetMissFlg", "DlyRetDurFlg"
            ]] = [np.nan, np.nan, "MP", "MP", "MR"]
            frame.loc[selected & frame.DlyCalDt.eq(reopen), [
                "DlyPrc", "DlyRet", "DlyRetDurFlg"
            ]] = [21., 0.05, "P1"]
            frame.to_parquet(file, index=False)
            store = PreparedData(prepared, synthetic_demo=True)
            result = reconcile(store, sessions, [("SYNTH0", halt)])
            self.assertEqual(result.iloc[0].to_dict(), {
                "PERMNO": "10001", "halt_date": halt, "reopen_date": reopen
            })
            with self.assertRaisesRegex(ValueError, "Expected one security"):
                reconcile(store, sessions, [("ABSENT", halt)])
            with self.assertRaisesRegex(ValueError, "evidence differs"):
                reconcile(store, sessions, [("SYNTH1", halt)])


if __name__ == "__main__":
    unittest.main()
