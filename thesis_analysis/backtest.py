"""Monthly trading, daily wealth evolution, exits and turnover."""
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .common import file_records, new_output, provenance, save_json, sha256, verify_files
from .data import POINT_COLUMNS, RETURN_COLUMNS, SINGLE_SESSION, PreparedData
from .estimators import constant_correlation, covariance_diagnostics, long_only_gmv, unrestricted_gmv


STRATEGIES = ["sample_gmv", "shrinkage_gmv", "equal_weight"]


class ReconciliationError(ValueError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


class Portfolio:
    def __init__(self):
        self.values = {}
        self.cash = 1.0

    @property
    def wealth(self):
        return math.fsum([self.cash, *self.values.values()])

    def weights(self):
        total = self.wealth
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Portfolio wealth is nonpositive or nonfinite.")
        return {key: value / total for key, value in self.values.items()} | {
            "CASH": self.cash / total
        }

    def rebalance(self, target, terminal=(), execution=None, date=None):
        before = self.weights()
        if "CASH" in target or not np.isfinite(list(target.values())).all() or abs(math.fsum(target.values()) - 1) > 1e-9:
            raise ValueError("Stock targets must be finite signed weights summing to one.")
        after = {i: 0. if i in terminal else w for i, w in target.items()}
        after["CASH"] = math.fsum(w for i, w in target.items() if i in terminal)
        identifiers = sorted(set(before) | set(after))
        if execution is not None:
            required = [i for i in identifiers if i != "CASH" and after.get(i, 0) != before.get(i, 0)]
            validate_execution(execution, required, date)
        turnover = 0.5 * sum(abs(after.get(i, 0) - before.get(i, 0)) for i in identifiers)
        total = self.wealth
        self.values = {i: float(w * total) for i, w in after.items() if i != "CASH" and w != 0}
        self.cash = after["CASH"] * total
        changes = [{"PERMNO": i, "pretrade_weight": before.get(i, 0.0),
                    "target_weight": target.get(i, 0.0), "filled_weight": after.get(i, 0.0),
                    "execution_exit": i in terminal and i in target} for i in identifiers]
        return turnover, changes

    def advance(self, quotes, date, marked_returns=None):
        start = self.wealth
        events = []
        next_values = {}
        next_cash = self.cash
        for identifier, previous_value in self.values.items():
            observation = quotes.get(identifier)
            if observation is None:
                raise ValueError(f"Missing held-security row: PERMNO={identifier}, date={date}")
            value = observation["DlyRet"]
            flag = observation["DlyRetMissFlg"]
            duration, exit_flag = observation["DlyRetDurFlg"], observation["DlyDelFlg"]
            valid_duration = duration in SINGLE_SESSION or (exit_flag == "Y" and duration == "DD")
            if marked_returns is not None and identifier in marked_returns:
                value = marked_returns[identifier]
            elif pd.isna(value) or not np.isfinite(value) or flag != "NA" or not valid_duration:
                raise ValueError(
                    f"Unresolved held return: PERMNO={identifier}, date={date}, flag={flag}, duration={duration}"
                )
            if value < -1:
                raise ValueError(f"Return below -100%: PERMNO={identifier}, date={date}")
            if exit_flag not in ("Y", "N"):
                raise ValueError(f"Unknown delisting flag: {identifier}, {date}, {exit_flag}")
            closing_value = previous_value * (1 + float(value))
            if exit_flag == "Y":
                next_cash += closing_value
                events.append({"date": date, "PERMNO": identifier,
                               "pre_return_weight": previous_value / start, "terminal_return": float(value),
                               "proceeds_fraction_of_start_wealth": closing_value / start})
            elif closing_value != 0:
                next_values[identifier] = closing_value
        end = math.fsum([next_cash, *next_values.values()])
        if not np.isfinite(end) or end <= 0:
            raise ValueError(f"Portfolio exhausted or nonfinite on {date}.")
        self.values, self.cash = next_values, next_cash
        return end / start - 1, events


def validate_execution(snapshot, identifiers, date):
    lookup = snapshot.set_index("PERMNO")
    for identifier in identifiers:
        if identifier not in lookup.index:
            raise ValueError(f"Cannot execute at {date}: missing PERMNO={identifier}")
        item = lookup.loc[identifier]
        price = item["DlyPrc"]
        if (item["TradingStatusFlg"] != "A" or item["ConditionalType"] != "RW"
                or item["DlyDelFlg"] != "N" or item["DlyPrcFlg"] != "TR" or pd.isna(price)
                or not np.isfinite(price) or price <= 0):
            raise ValueError(f"Cannot execute at {date}: PERMNO={identifier} is not tradable.")
    # This check can stop a run, but never replaces a stock with a future-informed alternative.


def confirmed_halt_marks(cases, observations, sessions):
    """Reconcile a single unpriced close and the subsequent two-session CRSP return."""
    lookup = observations.set_index(["PERMNO", "DlyCalDt"])
    marks, records = {}, []
    for case in cases.itertuples(index=False):
        identifier, halt, reopen = case.PERMNO, case.halt_date, case.reopen_date
        index = sessions.get_indexer([halt])[0]
        if index < 1 or index + 1 >= len(sessions) or reopen != sessions[index + 1]:
            raise ValueError(f"Halt for {identifier} at {halt.date()} must be bracketed by consecutive holding sessions.")
        dates = [sessions[index - 1], halt, reopen]
        if not all((identifier, date) in lookup.index for date in dates):
            raise ValueError(f"Missing price evidence for {identifier} at {halt.date()}.")
        before, missing, after = (lookup.loc[(identifier, date)] for date in dates)
        if not (before.DlyPrcFlg == after.DlyPrcFlg == "TR" and before.DlyPrc > 0 and after.DlyPrc > 0
                and before.DlyDelFlg == missing.DlyDelFlg == after.DlyDelFlg == "N"
                and missing.DlyPrcFlg == missing.DlyRetMissFlg == "MP" and missing.DlyRetDurFlg == "MR"
                and pd.isna(missing.DlyPrc) and pd.isna(missing.DlyRet)
                and after.DlyRetMissFlg == "NA" and after.DlyRetDurFlg == "P1"
                and np.isfinite(after.DlyRet) and after.DlyRet >= -1
                and abs(after.DlyPrc / before.DlyPrc - 1 - after.DlyRet) <= 1e-6):
            raise ValueError(f"CRSP evidence differs from the confirmed halt for {identifier} at {halt.date()}.")
        for date, action, value in [(halt, "last_close", 0.0), (reopen, "two_session_return", float(after.DlyRet))]:
            if identifier in marks.setdefault(date, {}):
                raise ValueError(f"Overlapping reconciliations for {identifier} at {date.date()}.")
            marks[date][identifier] = value
            records.append({"PERMNO": identifier, "halt_date": halt.date(), "reopen_date": reopen.date(),
                            "date": date.date(), "action": action, "mark_return": value,
                            "last_trade_price": before.DlyPrc, "reopen_trade_price": after.DlyPrc})
    return marks, records


def run_backtest(prepared, samples, output, confirmed_halts=None):
    conditions = []
    try:
        return _run_backtest(prepared, samples, output, conditions, confirmed_halts)
    except ReconciliationError as error:
        target = Path(output)
        with tempfile.NamedTemporaryFile(mode="w", prefix=target.name + "-reconciliation-",
                                         suffix=".json", dir=target.parent, delete=False,
                                         encoding="utf-8") as file:
            evidence = {"reason": str(error), **error.details}
            if conditions:
                partial = Path(file.name).with_suffix(".conditions.csv")
                pd.DataFrame(conditions).to_csv(partial, index=False)
                evidence["partial_condition_ledger"] = partial.name
            json.dump(evidence, file, indent=2, allow_nan=False)
        raise ValueError(f"{error}. Reconciliation record: {file.name}") from error


def _run_backtest(prepared, samples, output, conditions, confirmed_halts):
    samples = Path(samples)
    manifest = json.loads((samples / "manifest.json").read_text())
    config = manifest["config"]
    if any("eligible_pool" not in e for e in manifest["windows"]):
        raise ValueError("Rebuild the estimation samples with the reviewed selection rules.")
    verify_files(prepared, manifest["source_files"])
    verify_files(samples, manifest["sample_files"])
    store = PreparedData(prepared, config["synthetic_demo"])
    if {p.name for p in store.files} != {item["name"] for item in manifest["source_files"]}:
        raise ValueError("Prepared file list changed after sample construction. Rebuild the samples.")
    sessions = pd.DatetimeIndex(pd.read_csv(samples / "calendar.csv", parse_dates=["date"])["date"])
    halts = pd.DataFrame(columns=["PERMNO", "halt_date", "reopen_date"])
    if confirmed_halts is not None:
        halts = pd.read_csv(confirmed_halts, dtype={"PERMNO": str}, parse_dates=["halt_date", "reopen_date"])
        if (list(halts.columns) != ["PERMNO", "halt_date", "reopen_date"] or halts.isna().any().any()
                or halts.duplicated(["PERMNO", "halt_date"]).any()
                or not halts.PERMNO.str.fullmatch(r"[1-9][0-9]*").all()):
            raise ValueError("Invalid identified halt episodes.")
    daily, trades, weights_log, diagnostics, exits, halt_log = [], [], [], [], [], []
    with new_output(output) as work:
        for lookback in config["lookbacks"]:
            states = {(n, name): Portfolio() for n in config["universe_sizes"] for name in STRATEGIES}
            entries = sorted(
                [entry for entry in manifest["windows"] if entry["lookback"] == lookback],
                key=lambda item: item["trade_date"],
            )
            previous_last_date = None
            for month_number, entry in enumerate(entries):
                trade_date = pd.Timestamp(entry["trade_date"])
                if previous_last_date is not None and trade_date != previous_last_date:
                    raise ValueError("Holding periods are not contiguous at the rebalance.")
                frame = pd.read_parquet(samples / entry["returns_file"]).set_index("date")
                members = pd.read_parquet(samples / entry["members_file"])
                identifiers = members["PERMNO"].astype(str).tolist()
                if list(frame.columns) != identifiers or len(frame) != lookback:
                    raise ValueError("Sample columns or window length do not match membership.")
                if pd.Timestamp(frame.index[-1]) != pd.Timestamp(entry["information_date"]):
                    raise ValueError("Estimation window does not end at the information cutoff.")
                if pd.Timestamp(entry["information_date"]) >= trade_date:
                    raise ValueError("Information cutoff must precede trade date.")
                to_trade = set(identifiers)
                for state in states.values():
                    to_trade.update(state.values)
                execution = store.read(trade_date, permnos=to_trade, columns=POINT_COLUMNS)
                terminal = set(execution.loc[execution["DlyDelFlg"].eq("Y"), "PERMNO"])

                for n in config["universe_sizes"]:
                    selected = identifiers[:n]
                    x = frame[selected].to_numpy(dtype=float)
                    estimates = constant_correlation(x)
                    centered = x - x.mean(axis=0)
                    context = {"lookback": lookback, "n": n, "month": entry["month"],
                               "eligible_pool": entry["eligible_pool"], "trade_date": entry["trade_date"],
                               "information_date": entry["information_date"]}
                    targets, solvers = {}, {}
                    for name, key in [("sample_gmv", "sample"), ("shrinkage_gmv", "shrunk")]:
                        matrix = estimates[key]
                        try:
                            if config["long_only"]:
                                vector, checks = long_only_gmv(matrix)
                                solver = covariance_diagnostics(matrix) | checks | {"method": "long_only"}
                            else:
                                vector, solver = unrestricted_gmv(matrix)
                        except ValueError as error:
                            raise ReconciliationError(str(error), **context, strategy=name, identifiers=selected) from error
                        targets[name], solvers[name] = vector, solver
                        conditions.append(context | {"matrix": key} | solver)
                    conditions.append(context | {"matrix": "target"} | covariance_diagnostics(estimates["target"]))
                    targets["equal_weight"] = np.full(n, 1 / n)
                    for name, vector in targets.items():
                        state = states[(n, name)]
                        base = context | {"strategy": name}
                        target = dict(zip(selected, vector))
                        try:
                            turnover, changes = state.rebalance(target, terminal, execution, entry["trade_date"])
                        except ValueError as error:
                            raise ReconciliationError(str(error), **base, date=entry["trade_date"],
                                                      pretrade=state.weights(), target=target) from error
                        trades.append(base | {"one_way_turnover": turnover, "initial": month_number == 0})
                        weights_log.extend(base | row for row in changes)
                        filled = np.array([row["filled_weight"] for row in changes if row["PERMNO"] != "CASH"])
                        gross, max_abs = float(np.abs(filled).sum()), float(np.abs(filled).max())
                        historical = float(np.mean((centered @ vector) ** 2))
                        fitted = historical
                        if name == "shrinkage_gmv":
                            # The blended PSD quadratic form keeps the small sample component accurate.
                            target_variance = float(vector @ estimates["target"] @ vector)
                            fitted = (1 - estimates["intensity"]) * historical + estimates["intensity"] * target_variance
                        diagnostics.append(base | {
                            "shrinkage_intensity": estimates["intensity"] if name == "shrinkage_gmv" else None,
                            "average_correlation": estimates["average_correlation"],
                            "hhi": float(filled @ filled), "max_weight": float(filled.max()),
                            "positive_positions": int((filled > 0).sum()), "gross_exposure": gross,
                            "short_exposure": float(-filled[filled < 0].sum()), "max_abs_weight": max_abs,
                            "gross_above_3": gross > 3, "abs_weight_above_half": max_abs > .5,
                            "estimated_daily_variance": fitted if name != "equal_weight" else None,
                            "sample_daily_variance": historical, **solvers.get(name, {}),
                        })

                start, end = pd.Timestamp(entry["first_return_date"]), pd.Timestamp(entry["last_return_date"])
                period_dates = sessions[(sessions >= start) & (sessions <= end)]
                cases = halts[halts.halt_date.between(start, end) & halts.PERMNO.isin(identifiers)] if not halts.empty else halts
                columns = RETURN_COLUMNS + (["DlyPrc", "DlyPrcFlg"] if not cases.empty else [])
                observations = store.read(start, end, identifiers, columns)
                marks = {}
                if not cases.empty:
                    try:
                        marks, records = confirmed_halt_marks(cases, observations, period_dates)
                    except ValueError as error:
                        raise ReconciliationError(str(error), month=entry["month"], lookback=lookback) from error
                    halt_log.extend(dict(row, lookback=lookback, month=entry["month"],
                                         rank=identifiers.index(row["PERMNO"]) + 1) for row in records)
                by_date = {
                    date: block.set_index("PERMNO").to_dict(orient="index")
                    for date, block in observations.groupby("DlyCalDt")
                }
                for date in period_dates:
                    quotes = by_date.get(date, {})
                    for (n, name), state in states.items():
                        try:
                            realized, events = state.advance(quotes, str(date.date()), marks.get(date))
                        except ValueError as error:
                            raise ReconciliationError(str(error), lookback=lookback, n=n, strategy=name,
                                                      date=str(date.date()), month=entry["month"],
                                                      trade_date=entry["trade_date"], pre_return=state.weights()) from error
                        base = {"lookback": lookback, "n": n, "strategy": name}
                        daily.append(base | {"date": date, "return": realized,
                                             "wealth": state.wealth,
                                             "cash_weight": state.cash / state.wealth})
                        exits.extend(base | event for event in events)
                previous_last_date = end
                print(f"Backtested T={lookback}, {entry['month']}", flush=True)
        pd.DataFrame(daily).to_parquet(work / "daily_returns.parquet", index=False)
        pd.DataFrame(trades).to_parquet(work / "turnover.parquet", index=False)
        pd.DataFrame(weights_log).to_parquet(work / "weights.parquet", index=False)
        pd.DataFrame(diagnostics).to_parquet(work / "diagnostics.parquet", index=False)
        pd.DataFrame(conditions).to_csv(work / "condition_numbers.csv", index=False)
        pd.DataFrame(halt_log, columns=["lookback", "month", "rank", "PERMNO", "halt_date", "reopen_date",
            "date", "action", "mark_return", "last_trade_price", "reopen_trade_price"]).to_csv(
            work / "halt_valuations.csv", index=False)
        pd.DataFrame(exits, columns=[
            "lookback", "n", "strategy", "date", "PERMNO", "pre_return_weight",
            "terminal_return", "proceeds_fraction_of_start_wealth",
        ]).to_csv(work / "delisting_events.csv", index=False)
        expected = sessions[(sessions >= config["start"]) & (sessions <= config["end"])]
        for key, block in pd.DataFrame(daily).groupby(["lookback", "n", "strategy"]):
            if not pd.DatetimeIndex(block["date"]).equals(expected):
                raise ValueError(f"Performance dates are incomplete for {key}.")
        report = provenance(config) | {
            "stage": "backtest",
            "sample_manifest_sha256": sha256(samples / "manifest.json"),
            "source_files": manifest["source_files"],
            "return_convention": "gross of transaction costs; monthly rebalance; daily drift",
            "cash_convention": "terminal proceeds credited on the CIZ terminal row; zero cash interest",
            "missing_held_return_policy": ("Confirmed one-session halts marked at the last close; apply the "
                "full CRSP P1 return on reopening. Stop on all other unresolved held returns."
                if confirmed_halts is not None else "Stop on unresolved held returns."),
            "confirmed_halts_sha256": sha256(confirmed_halts) if confirmed_halts is not None else None,
            "output_files": file_records(work, "*.parquet") + file_records(work, "*.csv"),
        }
        save_json(work / "manifest.json", report)
    return report
