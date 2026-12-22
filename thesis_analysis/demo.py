"""Generate clearly labelled synthetic prepared data; no CRSP observations."""
from pathlib import Path
import numpy as np
import pandas as pd

from .common import DEFAULTS, new_output, save_json
from .data import trading_sessions


DEMO_CONFIG = DEFAULTS | {
    "start": "2015-01-01", "end": "2015-03-31",
    "universe_sizes": [3, 5], "lookbacks": [40, 60],
    "bootstrap_repetitions": 250, "bootstrap_block_length": 5,
    "synthetic_demo": True,
}


def make_demo(output):
    sessions = trading_sessions(DEMO_CONFIG)
    dates = sessions[(sessions >= "2014-08-01") & (sessions <= DEMO_CONFIG["end"])]
    generator = np.random.default_rng(DEMO_CONFIG["seed"])
    market = generator.normal(0.0003, 0.008, len(dates))
    rows = []
    for i in range(9):
        returns = (0.5 + i / 10) * market + generator.normal(0, 0.007 + i / 2000, len(dates))
        for date, ret in zip(dates, returns):
            rows.append({
                "PERMNO": str(10001 + i), "PERMCO": str(9001 + i),
                "Ticker": f"SYNTH{i}", "DlyCalDt": date,
                "DlyCap": float((10-i) * 100_000), "DlyPrc": 30.0, "DlyPrcFlg": "TR",
                "SecInfoStartDt": "2010-01-01", "SecInfoEndDt": "2099-12-31",
                "SecurityType": "EQTY", "SecuritySubType": "COM", "ShareType": "NS",
                "USIncFlg": "Y", "IssuerType": "CORP", "PrimaryExch": "N",
                "ConditionalType": "RW", "TradingStatusFlg": "A",
                "DlyRet": float(ret), "DlyRetMissFlg": "NA", "DlyRetDurFlg": "D1", "DlyDelFlg": "N",
            })
    data = pd.DataFrame(rows)
    with new_output(output) as work:
        prepared = work / "prepared"
        prepared.mkdir()
        for year, group in data.groupby(data["DlyCalDt"].dt.year):
            group.to_parquet(prepared / f"crsp_daily_{year}.parquet", index=False)
        save_json(prepared / "SYNTHETIC_DATA.json", {"synthetic": True, "seed": DEMO_CONFIG["seed"]})
        save_json(work / "demo.json", DEMO_CONFIG)
        months = pd.period_range(DEMO_CONFIG["start"], DEMO_CONFIG["end"], freq="M")
        pd.DataFrame({"month": months.astype(str), "rf": 0.001}).to_csv(work / "synthetic_rf.csv", index=False)
    return DEMO_CONFIG
