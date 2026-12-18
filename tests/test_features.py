"""Tests for fml.features on small synthetic DataFrames (no API calls)."""

import numpy as np
import pandas as pd
import pytest

from fml import features as f

T0 = pd.Timestamp("2026-12-01 14:30:00", tz="UTC")


def book(rows: list[tuple[float, float, int, int]], seconds: list[float]) -> pd.DataFrame:
    idx = T0 + pd.to_timedelta(seconds, unit="s")
    return pd.DataFrame(
        rows, columns=["bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"], index=idx
    )


def test_mid_spread_imbalance():
    df = book([(100.00, 100.25, 30, 10), (100.00, 100.50, 0, 0)], [0, 1])
    assert f.mid_price(df).tolist() == [100.125, 100.25]
    assert f.spread_ticks(df).tolist() == [1.0, 2.0]
    imb = f.book_imbalance(df)
    assert imb.iloc[0] == pytest.approx(0.5)
    assert np.isnan(imb.iloc[1])  # empty book -> undefined, not zero


def test_clean_drops_crossed_locked_and_empty():
    df = book(
        [
            (100.0, 100.25, 5, 5),
            (100.0, 100.0, 5, 5),
            (100.25, 100.0, 5, 5),
            (np.nan, 100.25, 5, 5),
            (100.0, 100.25, 0, 5),
        ],
        [0, 1, 2, 3, 4],
    )
    assert len(f.clean_top_of_book(df)) == 1


def test_sample_on_grid_uses_last_state_before_tick():
    df = book([(1, 2, 1, 1), (3, 4, 1, 1), (5, 6, 1, 1)], [0.0, 0.4, 1.7])
    out = f.sample_on_grid(df, "1s")
    assert out.index.tolist() == [T0, T0 + pd.Timedelta("1s")]
    assert out["bid_px_00"].tolist() == [1, 3]


def test_forward_change_is_asof_and_nan_past_end():
    s = pd.Series([10.0, 11.0, 13.0], index=T0 + pd.to_timedelta([0, 1, 3], unit="s"))
    fwd = f.forward_change(s, "2s")
    # t=0 -> value at 2s is the 1s print (11); t=1 -> value at 3s (13); t=3 -> past the end
    assert fwd.iloc[0] == 1.0
    assert fwd.iloc[1] == 2.0
    assert np.isnan(fwd.iloc[2])


def test_decile_table_monotone_signal():
    rng = np.random.default_rng(0)
    signal = pd.Series(rng.uniform(-1, 1, 1000))
    outcome = pd.DataFrame({"y": signal * 2 + rng.normal(0, 0.1, 1000)})
    table = f.decile_table(signal, outcome)
    assert len(table) == 10
    assert table["n"].sum() == 1000
    assert table["y_mean"].is_monotonic_increasing


def test_decile_table_handles_ties():
    signal = pd.Series([0.0] * 50 + [1.0] * 50)
    table = f.decile_table(signal, pd.DataFrame({"y": np.arange(100.0)}))
    assert (table["n"] == 10).all()


def test_is_outright():
    mask = f.is_outright(["ESZ6", "ESH7", "ESZ6-ESH7", "ESZ26", "NQZ6"])
    assert mask.tolist() == [True, True, False, True, False]


def test_volume_roll_dates():
    days = pd.date_range("2026-12-08", periods=4, tz="UTC")
    bars = pd.DataFrame(
        {
            "symbol": ["ESZ6", "ESH7", "ESZ6-ESH7"] * 4,
            "volume": [900, 100, 50, 600, 400, 80, 300, 700, 90, 100, 900, 10],
        },
        index=days.repeat(3),
    )
    vol = f.daily_volume_by_contract(bars)
    assert list(vol.columns) == ["ESH7", "ESZ6"]
    rolls = f.volume_roll_dates(vol)
    assert len(rolls) == 1
    assert rolls.index[0] == days[2]
    assert (rolls.iloc[0]["from"], rolls.iloc[0]["to"]) == ("ESZ6", "ESH7")
