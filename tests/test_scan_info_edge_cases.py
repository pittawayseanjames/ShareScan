import sqlite3
import numpy as np
import pandas as pd
import pytest

import scan_info as si


def _hist(close, volume=None, ret1=None, sma50=None):
    n = len(close)
    return pd.DataFrame({
        "ts": [f"2026-01-01+{i}" for i in range(n)],
        "close": np.asarray(close, dtype=float),
        "volume": np.full(n, 1000.0) if volume is None else np.asarray(volume, dtype=float),
        "Ret1": np.full(n, 0.01) if ret1 is None else np.asarray(ret1, dtype=float),
        "SMA50": np.full(n, 100.0) if sma50 is None else np.asarray(sma50, dtype=float),
    })


def test_rows_since_newlow_requires_40_rows():
    r = si.compute({}, None, _hist(np.linspace(10, 12, 25)))
    assert r["i_rows_since_newlow"] == 25.0
    assert "i_higher_low10" in r
    assert "i_sma50_falling10" in r


def test_rebound_giveback_skips_non_finite_close():
    c = np.linspace(100, 120, 252)
    c[-5] = np.nan
    r = si.compute({}, None, _hist(c))
    assert "i_rebound_giveback" not in r


def test_max_ret_z60_zero_prior_std_omitted():
    ret = np.full(150, 0.01)
    r = si.compute({}, None, _hist(np.full(150, 10.0), ret1=ret))
    assert "i_max_ret_z60" not in r


def test_load_history_respects_as_of_and_scan_multiplier():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE bars (ticker TEXT, interval TEXT, ts TEXT, row_codes TEXT, close REAL, volume REAL, Ret1 REAL, SMA50 REAL)")
    rows = [
        ("AAA", "1d", "2026-12-01", "", 10.0, 100.0, 0.0, 10.0),
        ("AAA", "1d", "2026-12-02", "INVALID_OHLC", 999.0, 100.0, 9.0, 10.0),
        ("AAA", "1d", "2026-12-03", "", 11.0, 200.0, 0.1, 10.5),
        ("AAA", "1d", "2026-12-04", "", 12.0, 300.0, 0.09, 11.0),
    ]
    conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)", rows)

    hist = si.load_history(conn, "AAA", Rows=2, AsOf="2026-12-03", ScanMultiplier=3)
    assert list(hist["ts"]) == ["2026-12-01", "2026-12-03"]
    assert list(hist["close"]) == [10.0, 11.0]
