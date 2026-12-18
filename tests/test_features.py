"""Tests for fml.features on small synthetic DataFrames (no API calls)."""

import datetime as dt

import pandas as pd
import pytest

from fml import features as f


def test_is_outright():
    mask = f.is_outright(["ESZ6", "ESH7", "ESZ6-ESH7", "ESZ26", "NQZ6"])
    assert mask.tolist() == [True, True, False, True, False]


def _roll_fixture():
    defs = pd.DataFrame(
        {
            "raw_symbol": ["ESZ6", "ESH7", "ESZ6-ESH7"],
            "instrument_id": [1, 2, 3],
            "expiration": pd.to_datetime(["2026-12-18", "2027-03-19", "2026-12-18"], utc=True),
            "min_price_increment": [0.25, 0.25, 0.05],
        }
    )
    days = pd.bdate_range("2026-12-07", periods=6, tz="UTC")  # Mon 7 .. Mon 14 Dec
    vol = {1: [900, 800, 300, 900, 200, 100], 2: [100, 200, 700, 100, 800, 900], 3: [5] * 6}
    close = {1: [100.0, 101, 102, 103, 104, 105], 2: [110.0, 111, 112, 113, 114, 115], 3: [9] * 6}
    rows = [
        {"instrument_id": i, "volume": vol[i][k], "close": close[i][k], "ts": d}
        for k, d in enumerate(days)
        for i in (1, 2, 3)
    ]
    bars = pd.DataFrame(rows).set_index("ts")
    return f.contract_info(defs, "ES"), bars, days


def test_contract_info_labels_and_drops_spreads():
    info, _, _ = _roll_fixture()
    assert info["contract"].tolist() == ["ESZ26", "ESH27"]


def test_front_schedule_ignores_one_day_flip_and_never_rolls_back():
    info, bars, days = _roll_fixture()
    vol = f.daily_by_contract(bars, info)
    assert list(vol.columns) == ["ESZ26", "ESH27"]
    expiry = info.set_index("contract")["expiration"]
    sched = f.front_schedule(vol, expiry, confirm_days=2)
    # ESH27 leads on day 3 for one day only, then for good from day 5
    assert sched.tolist() == ["ESZ26"] * 4 + ["ESH27"] * 2
    ev = f.roll_events(sched, expiry)
    assert ev.loc[0, "date"] == days[4]
    assert ev.loc[0, "sessions_left"] == 5  # Fri 11 Dec roll, Fri 18 Dec expiry: 11, 14-17 Dec


def test_stitched_returns_separate_gap_from_return():
    info, bars, days = _roll_fixture()
    closes = f.daily_by_contract(bars, info, "close")
    held = pd.Series(["ESZ26"] * 3 + ["ESH27"] * 3, index=closes.index)
    out = f.stitched_returns(closes, held)
    roll_day = out.iloc[3]
    assert bool(roll_day["rolled"])
    assert roll_day["gap"] == pytest.approx(112 - 102)
    assert roll_day["true_ret"] == pytest.approx(113 / 112 - 1)
    assert roll_day["naive_ret"] == pytest.approx(113 / 102 - 1)
    assert out["gap"].iloc[[1, 2, 4, 5]].eq(0).all()


def test_continuous_roll_dates_reads_mappings():
    mappings = {
        "ES.v.0": [
            {"start_date": dt.date(2026, 9, 1), "end_date": dt.date(2026, 12, 16), "symbol": "1"},
            {"start_date": dt.date(2026, 12, 16), "end_date": dt.date(2026, 12, 18), "symbol": "2"},
        ]
    }
    contracts = pd.Series({1: "ESZ26", 2: "ESH27"})
    out = f.continuous_roll_dates(mappings, "ES.v.0", contracts)
    assert out.to_dict() == {"ESH27": pd.Timestamp("2026-12-16", tz="UTC")}
