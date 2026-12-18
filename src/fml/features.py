"""Feature functions on Databento DataFrames (as returned by ``DBNStore.to_df()``).

Pure pandas/numpy, no network access, so everything here is unit-tested on synthetic data.
Column names follow Databento's schemas: ``bid_px_00``, ``ask_px_00``, ``bid_sz_00``,
``ask_sz_00`` for top of book, ``volume`` and ``symbol`` for OHLCV bars.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

ES_TICK = 0.25
MONTH_CODES = "FGHJKMNQUVXZ"


# --- top of book -----------------------------------------------------------------------------


def clean_top_of_book(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with an empty, locked or crossed top of book."""
    ok = (
        df["bid_px_00"].notna()
        & df["ask_px_00"].notna()
        & (df["ask_px_00"] > df["bid_px_00"])
        & (df["bid_sz_00"] > 0)
        & (df["ask_sz_00"] > 0)
    )
    return df.loc[ok]


def mid_price(df: pd.DataFrame) -> pd.Series:
    """Midpoint of best bid and best ask."""
    return ((df["bid_px_00"] + df["ask_px_00"]) / 2).rename("mid")


def spread_ticks(df: pd.DataFrame, tick_size: float = ES_TICK) -> pd.Series:
    """Quoted spread in ticks."""
    return ((df["ask_px_00"] - df["bid_px_00"]) / tick_size).rename("spread_ticks")


def book_imbalance(df: pd.DataFrame) -> pd.Series:
    """Top-of-book imbalance ``(bid_sz - ask_sz) / (bid_sz + ask_sz)``, in [-1, 1]."""
    bid = df["bid_sz_00"].astype(float)
    ask = df["ask_sz_00"].astype(float)
    total = bid + ask
    return ((bid - ask) / total).where(total > 0).rename("imbalance")


def sample_on_grid(df: pd.DataFrame, freq: str = "1s") -> pd.DataFrame:
    """State of the book at each clock tick: the last update at or before that time.

    Sampling on a clock (rather than on every update) stops busy moments from dominating
    the statistics. ``df`` must have a sorted DatetimeIndex.
    """
    grid = pd.date_range(df.index[0].ceil(freq), df.index[-1].floor(freq), freq=freq)
    pos = df.index.searchsorted(grid, side="right") - 1
    out = df.iloc[pos].copy()
    out.index = grid
    return out


def forward_change(series: pd.Series, horizon: str | pd.Timedelta) -> pd.Series:
    """``series(t + h) - series(t)``, using the last value at or before ``t + h``.

    NaN where ``t + h`` falls after the last observation, so the end of the sample is
    never filled with a stale value. Apply per session to avoid crossing overnight gaps.
    """
    h = pd.Timedelta(horizon)
    idx = series.index
    target = idx + h
    pos = idx.searchsorted(target, side="right") - 1
    values = series.to_numpy(dtype=float)
    fwd = np.where(target > idx[-1], np.nan, values[pos])
    return pd.Series(fwd - values, index=idx, name=f"fwd_{horizon}")


def decile_table(signal: pd.Series, outcomes: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Mean and standard error of each outcome column by signal decile.

    Deciles are formed on the rank of the signal, so heavy ties (common for imbalance on
    a thick book) still give equal-sized bins.
    """
    bins = pd.qcut(signal.rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    grouped = outcomes.groupby(bins, observed=True)
    table = pd.DataFrame(
        {"signal_mean": signal.groupby(bins, observed=True).mean(), "n": grouped.size()}
    )
    for col in outcomes.columns:
        table[f"{col}_mean"] = grouped[col].mean()
        table[f"{col}_se"] = grouped[col].sem()
    table.index.name = "decile"
    return table


# --- futures roll ----------------------------------------------------------------------------


def is_outright(symbols: Iterable[str], root: str = "ES") -> np.ndarray:
    """True for single-month outrights like ``ESZ6``; False for spreads like ``ESZ6-ESH7``."""
    pattern = re.compile(rf"^{re.escape(root)}[{MONTH_CODES}]\d{{1,2}}$")
    return np.array([bool(pattern.match(s)) for s in symbols])


def daily_volume_by_contract(bars: pd.DataFrame, root: str = "ES") -> pd.DataFrame:
    """Daily volume, one column per outright contract month (spreads removed)."""
    outrights = bars.loc[is_outright(bars["symbol"], root)]
    wide = outrights.pivot_table(
        index=outrights.index.normalize(), columns="symbol", values="volume", aggfunc="sum"
    )
    return wide.fillna(0).astype("int64")


def front_by_volume(volume: pd.DataFrame) -> pd.Series:
    """The contract with the most volume each day."""
    return volume.idxmax(axis=1).rename("front")


def volume_roll_dates(volume: pd.DataFrame) -> pd.DataFrame:
    """Days on which the most-traded contract changes, with the old and new contract."""
    front = front_by_volume(volume)
    changed = front.ne(front.shift()) & front.shift().notna()
    return pd.DataFrame({"from": front.shift()[changed], "to": front[changed]})
