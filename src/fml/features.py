"""Futures-roll features on Databento DataFrames (as returned by ``DBNStore.to_df()``).

Pure pandas/numpy, no network access, so everything here is unit-tested on synthetic data.
Inputs are ``ohlcv-1d`` bars and ``definition`` records requested with parent symbology
(``ES.FUT``), which returns every contract month and calendar spread under a root.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

MONTH_CODES = "FGHJKMNQUVXZ"


def is_outright(symbols: Iterable[str], root: str = "ES") -> np.ndarray:
    """True for single-month outrights like ``ESZ6``; False for spreads like ``ESZ6-ESH7``."""
    pattern = re.compile(rf"^{re.escape(root)}[{MONTH_CODES}]\d{{1,2}}$")
    return np.array([bool(pattern.match(s)) for s in symbols])


def contract_info(definitions: pd.DataFrame, root: str) -> pd.DataFrame:
    """One row per outright futures contract, indexed by ``instrument_id``.

    Adds a ``contract`` label with a two-digit year (``ESZ26``), because CME's raw
    symbols reuse one digit per decade (``ESZ6`` was also the 2016 contract).
    """
    fut = definitions.loc[is_outright(definitions["raw_symbol"], root)]
    info = fut.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")
    info = info[["raw_symbol", "expiration", "min_price_increment"]].copy()
    info["contract"] = info["raw_symbol"].str[:-1] + info["expiration"].dt.strftime("%y")
    return info


def daily_by_contract(
    bars: pd.DataFrame, info: pd.DataFrame, field: str = "volume"
) -> pd.DataFrame:
    """Daily ``field`` (volume or close), one column per outright, weekdays only.

    Spreads drop out because they are not in ``info``. Weekend rows (the short Sunday
    evening session in a UTC-dated bar) are removed so they cannot flip the front month.
    """
    bars = bars.loc[bars["instrument_id"].isin(info.index)]
    bars = bars.loc[bars.index.dayofweek < 5]
    contract = bars["instrument_id"].map(info["contract"])
    wide = bars.assign(contract=contract).pivot_table(
        index=bars.index.normalize(), columns="contract", values=field, aggfunc="last"
    )
    expiry = info.set_index("contract")["expiration"]
    wide = wide[sorted(wide.columns, key=expiry.get)]
    return wide.fillna(0).astype("int64") if field == "volume" else wide


def front_schedule(volume: pd.DataFrame, expiry: pd.Series, confirm_days: int = 3) -> pd.Series:
    """The front contract each day by volume, only ever rolling forward.

    A later-expiring contract becomes the front once it has led volume for
    ``confirm_days`` sessions in a row; the switch is dated to the first of them.
    This ignores one-day flips (holidays, half days) and never rolls back.
    """
    leader = volume.idxmax(axis=1)
    current = leader.iloc[0]
    out = []
    for i, (day, lead) in enumerate(leader.items()):
        later = expiry[lead] > expiry[current]
        if later and (leader.iloc[i : i + confirm_days] == lead).all():
            current = lead
        if expiry[current].normalize() < day:  # expired without a confirmed successor
            current = lead
        out.append(current)
    return pd.Series(out, index=volume.index, name="front")


def roll_events(schedule: pd.Series, expiry: pd.Series) -> pd.DataFrame:
    """One row per roll: date, old and new contract, weekdays left before the old one expires.

    ``sessions_left`` counts weekdays from the roll date up to (not including) expiry day;
    exchange holidays are not removed, so it can be one session high around them.
    """
    changed = schedule.ne(schedule.shift()) & schedule.shift().notna()
    days = schedule.index
    rows = []
    for day in days[changed]:
        old = schedule.shift()[day]
        exp = expiry[old].tz_convert(None).normalize()
        left = int(np.busday_count(day.tz_convert(None).date(), exp.date()))
        rows.append({"date": day, "from": old, "to": schedule[day], "sessions_left": left})
    return pd.DataFrame(rows)


def continuous_roll_dates(mappings: dict, symbol: str, contracts: pd.Series) -> pd.Series:
    """Dates on which a Databento continuous symbol (e.g. ``ES.v.0``) switches contract.

    Read from ``DBNStore.mappings`` rather than from the DataFrame's ``symbol`` column:
    when two continuous symbols resolve to the same contract on a day, the data holds one
    bar for that instrument and the column can name only one of them.
    ``contracts`` maps instrument_id to a contract label (``contract_info(...)["contract"]``).
    """
    spans = mappings[symbol]
    dates = [pd.Timestamp(m["start_date"], tz="UTC") for m in spans[1:]]
    labels = [contracts.get(int(m["symbol"])) for m in spans[1:]]
    return pd.Series(dates, index=labels, name=symbol)


def _pick(wide: pd.DataFrame, cols: pd.Series) -> np.ndarray:
    """Value of ``wide`` in column ``cols[t]`` on each row ``t`` (NaN if missing)."""
    pos = wide.columns.get_indexer(cols.fillna(""))
    vals = wide.to_numpy(dtype=float)
    out = np.full(len(wide), np.nan)
    ok = pos >= 0
    out[ok] = vals[np.flatnonzero(ok), pos[ok]]
    return out


def stitched_returns(closes: pd.DataFrame, held: pd.Series) -> pd.DataFrame:
    """Daily returns of a rolled futures position, done right and done naively.

    ``held[t]`` is the contract held over day ``t`` (bought at the close of ``t - 1``).

    * ``true_ret``: the held contract's own change, ``close[held_t, t] / close[held_t, t-1]``.
    * ``naive_ret``: what a series spliced from raw front-month closes shows,
      ``close[held_t, t] / close[held_(t-1), t-1]``. On roll days it includes the price
      gap between the two contracts, which no position ever earned.
    * ``gap``: that gap in price points (new minus old, both at the ``t - 1`` close).
    """
    closes = closes.loc[held.index]
    prev = closes.shift(1)
    cur = _pick(closes, held)
    prev_same = _pick(prev, held)
    prev_held = _pick(prev, held.shift(1))
    rolled = held.ne(held.shift()) & held.shift().notna()
    return pd.DataFrame(
        {
            "held": held,
            "rolled": rolled,
            "true_ret": cur / prev_same - 1,
            "naive_ret": cur / prev_held - 1,
            "gap": np.where(rolled, prev_same - prev_held, 0.0),
        },
        index=held.index,
    )
