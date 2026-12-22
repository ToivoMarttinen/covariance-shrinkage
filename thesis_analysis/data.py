"""Point-in-time universe selection and aligned estimation matrices."""
from functools import lru_cache
import json
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from .common import file_records, new_output, provenance, save_json, sha256, verify_files


POINT_COLUMNS = [
    "PERMNO", "PERMCO", "Ticker", "DlyCalDt", "DlyCap", "DlyPrc", "DlyPrcFlg",
    "SecInfoStartDt", "SecInfoEndDt", "SecurityType", "SecuritySubType",
    "ShareType", "USIncFlg", "IssuerType", "PrimaryExch",
    "ConditionalType", "TradingStatusFlg", "DlyDelFlg",
]
RETURN_COLUMNS = ["PERMNO", "DlyCalDt", "DlyRet", "DlyRetMissFlg", "DlyRetDurFlg", "DlyDelFlg"]
SINGLE_SESSION = frozenset({"D1", "D2", "D3", "D4", "DU"})


def return_matrix(history):
    single = history["DlyRetDurFlg"].isin(SINGLE_SESSION)
    terminal = history["DlyDelFlg"].eq("Y") & history["DlyRetDurFlg"].eq("DD")
    valid = history["DlyRetMissFlg"].eq("NA") & history["DlyDelFlg"].isin(["N", "Y"]) & (single | terminal)
    values = history[["DlyCalDt", "PERMNO", "DlyRet"]].copy()
    values["DlyRet"] = values["DlyRet"].where(valid).astype("float64")
    return values.pivot(index="DlyCalDt", columns="PERMNO", values="DlyRet")


class PreparedData:
    def __init__(self, directory, synthetic_demo=False):
        self.directory = Path(directory)
        self.files = sorted(self.directory.glob("crsp_daily_*.parquet"))
        if not self.files:
            raise ValueError(f"No prepared CRSP yearly Parquet files in {directory}")
        marker = self.directory / "SYNTHETIC_DATA.json"
        if marker.exists() != synthetic_demo:
            raise ValueError("Synthetic-data marker and synthetic_demo setting disagree.")
        self.dataset = ds.dataset([str(p) for p in self.files], format="parquet")
        required = set(POINT_COLUMNS + RETURN_COLUMNS)
        missing = required - set(self.dataset.schema.names)
        if missing:
            raise ValueError(f"Prepared data columns missing: {sorted(missing)}")
        if not pa.types.is_timestamp(self.dataset.schema.field("DlyCalDt").type):
            raise ValueError("DlyCalDt must be a timestamp; use the preparation output.")
        self.year_returns = lru_cache(maxsize=4)(self._year_returns)

    def _year_returns(self, year):
        # Cache compact numeric matrices, not millions of rows of repeated string flags.
        return return_matrix(self.read(f"{year}-01-01", f"{year}-12-31", columns=RETURN_COLUMNS))

    def return_history(self, dates, identifiers):
        blocks = []
        for year in dates.year.unique():
            block_dates = dates[dates.year == year]
            blocks.append(self.year_returns(year).reindex(index=block_dates, columns=identifiers))
        return pd.concat(blocks)

    def read(self, start, end=None, permnos=None, columns=None):
        start, end = pd.Timestamp(start), pd.Timestamp(end if end is not None else start)
        expression = (ds.field("DlyCalDt") >= start.to_pydatetime()) & (
            ds.field("DlyCalDt") <= end.to_pydatetime()
        )
        if permnos is not None:
            expression = expression & ds.field("PERMNO").isin(list(permnos))
        result = self.dataset.to_table(
            columns=columns or POINT_COLUMNS, filter=expression
        ).to_pandas()
        result["DlyCalDt"] = pd.to_datetime(result["DlyCalDt"]).astype("datetime64[ns]")
        if "PERMNO" in result:
            result["PERMNO"] = result["PERMNO"].astype(str)
            if result.duplicated(["PERMNO", "DlyCalDt"]).any():
                raise ValueError("Prepared input contains duplicate security-date keys.")
        return result

    def check_calendar(self, sessions):
        """Reject missing whole-market dates and unexpected dates in the needed range."""
        expression = (
            (ds.field("DlyCalDt") >= sessions[0].to_pydatetime())
            & (ds.field("DlyCalDt") <= sessions[-1].to_pydatetime())
        )
        observed = set()
        scanner = self.dataset.scanner(columns=["DlyCalDt"], filter=expression, batch_size=100_000)
        for batch in scanner.to_batches():
            observed.update(pd.DatetimeIndex(batch.column(0).unique().to_pandas()))
        expected = set(sessions)
        missing, extra = sorted(expected - observed), sorted(observed - expected)
        if missing or extra:
            raise ValueError(
                "Market-calendar mismatch. Missing dates (first 5): "
                f"{[str(x.date()) for x in missing[:5]]}; unexpected dates: "
                f"{[str(x.date()) for x in extra[:5]]}. Check extract coverage."
            )


def trading_sessions(config):
    # Generous calendar history is cheap; the actual input requirement is
    # determined from the chosen lookback, never from 252 calendar-day offsets.
    start = pd.Timestamp(config["start"]) - pd.DateOffset(
        years=int(np.ceil(max(config["lookbacks"]) / 240)) + 2
    )
    end = pd.Timestamp(config["end"]) + pd.offsets.MonthEnd(1)
    calendar = xcals.get_calendar("XNYS", start=start, end=end)
    return pd.DatetimeIndex(calendar.sessions).tz_localize(None).astype("datetime64[ns]")


def monthly_schedule(config, sessions):
    result = []
    for month in pd.period_range(config["start"], config["end"], freq="M"):
        holding = sessions[(sessions >= month.start_time) & (sessions <= month.end_time)]
        if holding.empty:
            raise ValueError(f"No market sessions in {month}")
        first_position = sessions.get_loc(holding[0])
        trade_position = first_position - 1
        info_position = trade_position - config["information_lag_sessions"]
        if info_position - max(config["lookbacks"]) + 1 < 0:
            raise ValueError("Calendar has insufficient estimation history.")
        result.append({
            "month": str(month),
            "information_date": sessions[info_position],
            "trade_date": sessions[trade_position],
            "first_return_date": holding[0],
            "last_return_date": holding[-1],
        })
    return result


def point_candidates(snapshot, date):
    """WRDS mapping equivalent to legacy share codes 10/11, exchanges 1/2/3."""
    data = snapshot.reset_index(drop=True).copy()
    counts = {"snapshot_rows": len(data)}
    rules = [
        ("common_share", data["SecurityType"].eq("EQTY") & data["SecuritySubType"].eq("COM")
         & data["ShareType"].eq("NS") & data["USIncFlg"].eq("Y")
         & data["IssuerType"].isin(["ACOR", "CORP"])),
        ("exchange_and_trading", data["PrimaryExch"].isin(["N", "A", "Q"])
         & data["ConditionalType"].eq("RW") & data["TradingStatusFlg"].eq("A")
         & data["DlyDelFlg"].eq("N")),
        ("positive_capitalization", np.isfinite(data["DlyCap"].astype(float))
         & data["DlyCap"].gt(0)),
    ]
    keep = pd.Series(True, index=data.index)
    for label, mask in rules:
        mask = mask.fillna(False)
        counts["excluded_" + label] = int((keep & ~mask).sum())
        keep &= mask
    data = data.loc[keep].copy()
    if not data.empty:
        starts = pd.to_datetime(data["SecInfoStartDt"], format="%Y-%m-%d", errors="raise")
        ends = pd.to_datetime(data["SecInfoEndDt"].replace("9999-12-31", "2262-04-11"),
                              format="%Y-%m-%d", errors="raise")
        if starts.isna().any() or ends.isna().any() or not (
            starts.le(date) & ends.ge(date)
        ).all():
            raise ValueError(f"Security metadata is not effective on {date.date()}.")
        if not data["PERMCO"].astype(str).str.fullmatch(r"[1-9][0-9]*").all():
            raise ValueError("Missing or invalid PERMCO in eligible candidates.")
    data["_tie_break"] = pd.to_numeric(data["PERMNO"])
    data = data.sort_values(["DlyCap", "_tie_break"], ascending=[False, True])
    counts["point_eligible"] = len(data)
    return data.drop(columns="_tie_break"), counts


def choose_universe(store, dates, max_n, config):
    """Read ONLY information available through dates[-1]."""
    snapshot = store.read(dates[-1], columns=POINT_COLUMNS)
    candidates, counts = point_candidates(snapshot, dates[-1])
    counts.update(eligible_pool=0, excluded_incomplete_history=0,
                  excluded_constant_or_low_variance=0, excluded_additional_share_class=0)
    selected, vectors, companies = [], {}, set()
    step = config["candidate_batch_size"]
    for offset in range(0, len(candidates), step):
        block = candidates.iloc[offset:offset + step]
        values = store.return_history(dates, block["PERMNO"].tolist())
        array = values.to_numpy(dtype=float)
        complete = np.isfinite(array).all(axis=0)
        counts["excluded_incomplete_history"] += int((~complete).sum())
        if (array < -1).any():
            r, c = np.argwhere(array < -1)[0]
            raise ValueError(f"Return below -100% for {values.columns[c]} on {dates[r].date()}")
        variable = np.ptp(array, axis=0) > 0
        if config["min_daily_variance"] > 0:
            variable &= np.var(array, axis=0) > config["min_daily_variance"]
        counts["excluded_constant_or_low_variance"] += int((complete & ~variable).sum())
        eligible = block.loc[complete & variable]
        if config["one_share_class_per_company"]:
            extra = eligible["PERMCO"].isin(companies) | eligible["PERMCO"].duplicated()
            counts["excluded_additional_share_class"] += int(extra.sum())
            eligible = eligible.loc[~extra]
            companies.update(eligible["PERMCO"])
        counts["eligible_pool"] += len(eligible)
        top = eligible.iloc[:max_n - len(selected)]
        selected.extend(top.index)
        for identifier in top["PERMNO"]:
            vectors[identifier] = values[identifier].to_numpy(copy=True)
    counts["accepted"] = len(selected)
    counts["examined"] = len(candidates)
    if len(selected) != max_n:
        raise ValueError(f"Only {len(selected)} eligible stocks at {dates[-1].date()}; need {max_n}. "
                         f"Selection counts: {counts}")
    membership = candidates.loc[selected, ["PERMNO", "PERMCO", "Ticker", "DlyCap"]].copy()
    membership.insert(0, "rank", np.arange(1, max_n + 1))
    returns = pd.DataFrame(vectors, index=dates)
    returns.index.name = "date"
    return returns, membership, counts


def build_samples(prepared, output, config):
    store = PreparedData(prepared, config["synthetic_demo"])
    sessions = trading_sessions(config)
    schedule = monthly_schedule(config, sessions)
    start_position = sessions.get_loc(schedule[0]["information_date"]) - max(config["lookbacks"]) + 1
    required = sessions[
        (sessions >= sessions[start_position]) & (sessions <= schedule[-1]["last_return_date"])
    ]
    print(f"Required prepared-data history starts {required[0].date()}", flush=True)
    store.check_calendar(required)
    sources = file_records(prepared, "crsp_daily_*.parquet")
    report = provenance(config) | {
        "stage": "estimation_samples", "source_files": sources,
        "calendar": "exchange_calendars XNYS",
        "normalization": "covariances use 1/T after demeaning",
        "selection_audit": [], "windows": [],
    }
    audit = Path(prepared) / "audit.json"
    if audit.is_file():
        original = json.loads(audit.read_text())
        expected = [{"name": f["name"], "sha256": f["sha256"]} for f in original["output_files"]]
        if sources != sorted(expected, key=lambda f: f["name"]):
            raise ValueError("Prepared files differ from the preparation audit.")
        report["preparation_audit_sha256"] = sha256(audit)
        report["raw_source_files"] = original["source_files"]
        if "source_record" in original:
            verify_files(prepared, [original["source_record"]])
            report["source_record"] = original["source_record"]
    with new_output(output) as work:
        pd.DataFrame({"date": sessions}).to_csv(work / "calendar.csv", index=False)
        for window in config["lookbacks"]:
            for item in schedule:
                info = item["information_date"]
                position = sessions.get_loc(info)
                dates = sessions[position-window+1:position+1]
                matrix, members, counts = choose_universe(
                    store, dates, max(config["universe_sizes"]), config
                )
                stem = f"T{window}_{item['month']}"
                matrix.reset_index().to_parquet(work / f"{stem}_returns.parquet", index=False)
                members.to_parquet(work / f"{stem}_members.parquet", index=False)
                entry = {key: str(value.date()) if isinstance(value, pd.Timestamp) else value
                         for key, value in item.items()}
                entry.update({"lookback": window, "eligible_pool": counts["eligible_pool"],
                              "returns_file": f"{stem}_returns.parquet",
                              "members_file": f"{stem}_members.parquet"})
                report["windows"].append(entry)
                report["selection_audit"].append(entry | counts)
                print(f"Built {stem}: {matrix.shape}", flush=True)
        report["sample_files"] = file_records(work, "*.parquet") + file_records(work, "calendar.csv")
        save_json(work / "manifest.json", report)
    return report
