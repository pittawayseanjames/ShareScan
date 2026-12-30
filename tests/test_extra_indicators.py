"""Step 4 tests: RSI14, Bollinger, DMI/ADX, MACD, volume ratio, move severity (informational only).
Reference values are computed here with plain Python loops, independent of pandas and of dl_calc."""
import math
import statistics
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dl_calc
import dl_db
import dl_indicators
from test_calc_bars import DAYS, N, add_columns, prices

EXTRA = list(dl_calc.EXTRA_COLS)
ABS = 1e-7
# 1-based usable row of the first non-NULL value, from the catalogue
FIRST = dict(RSI14=15, BBMid20=20, BBUpper20=20, BBLower20=20, BBPctB20=20, BBWidth20=20, PlusDI14=15,
             MinusDI14=15, ADX14=28, MACD=26, MACDSignal=34, MACDHist=34, VolRatio20=20, MoveSev20=22)


def make(n=120, seed=1):
    r = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(r.normal(0, 0.02, n)))
    high = close * (1 + np.abs(r.normal(0, 0.01, n)))
    low = close * (1 - np.abs(r.normal(0, 0.01, n)))
    vol = r.integers(1000, 5000, n).astype(float)
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame(dict(close=close, high=high, low=low, volume=vol), index=idx)


def extra(df):
    return dl_calc.build_extra(df)


def ewm_ref(xs, alpha, n):
    out, state, cnt = [], None, 0
    for x in xs:
        if x is None:
            out.append(None)
            continue
        state = x if state is None else (1 - alpha) * state + alpha * x
        cnt += 1
        out.append(state if cnt >= n else None)
    return out


def rsi_ref(c):
    g = [None] + [max(c[i] - c[i - 1], 0.0) for i in range(1, len(c))]
    l = [None] + [max(c[i - 1] - c[i], 0.0) for i in range(1, len(c))]
    ag, al = ewm_ref(g, 1 / 14, 14), ewm_ref(l, 1 / 14, 14)
    out = []
    for a, b in zip(ag, al):
        if a is None:
            out.append(None)
        elif b == 0 and a == 0:
            out.append(None)
        elif b == 0:
            out.append(100.0)
        else:
            out.append(100 - 100 / (1 + a / b))
    return out


def dmi_ref(h, l, c):
    n = len(c)
    tr, pdm, mdm = [None], [None], [None]
    for i in range(1, n):
        tr.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
        up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
        pdm.append(up if up > dn and up > 0 else 0.0)
        mdm.append(dn if dn > up and dn > 0 else 0.0)
    wt, wp, wm = (ewm_ref(x, 1 / 14, 14) for x in (tr, pdm, mdm))
    pdi = [None if t is None or t == 0 else 100 * p / t for p, t in zip(wp, wt)]
    mdi = [None if t is None or t == 0 else 100 * m / t for m, t in zip(wm, wt)]
    dx = [None if p is None or m is None or p + m == 0 else 100 * abs(p - m) / (p + m) for p, m in zip(pdi, mdi)]
    return pdi, mdi, ewm_ref(dx, 1 / 14, 14)


def macd_ref(c):
    f, s = ewm_ref(c, 2 / 13, 12), ewm_ref(c, 2 / 27, 26)
    m = [None if a is None or b is None else a - b for a, b in zip(f, s)]
    sig = ewm_ref(m, 2 / 10, 9)
    return m, sig, [None if a is None or b is None else a - b for a, b in zip(m, sig)]


def close_to(got, want, i, name):
    if want is None:
        assert math.isnan(got), f"{name}[{i}] should be NULL, got {got}"
    else:
        assert got == pytest.approx(want, abs=ABS), f"{name}[{i}]"


@pytest.fixture(scope="module")
def df():
    return make()


def test_rsi_matches_reference(df):
    X, ref = extra(df), rsi_ref(df["close"].tolist())
    for i in range(len(df)):
        close_to(X["RSI14"].iat[i], ref[i], i, "RSI14")
    assert X["RSI14"].dropna().between(0, 100).all()


def test_bollinger_matches_reference(df):
    X, c = extra(df), df["close"].tolist()
    for i in range(len(c)):
        if i < 19:
            for k in ("BBMid20", "BBUpper20", "BBLower20", "BBPctB20", "BBWidth20"):
                assert math.isnan(X[k].iat[i])
            continue
        w = c[i - 19:i + 1]
        m, s = sum(w) / 20, statistics.pstdev(w)
        assert X["BBMid20"].iat[i] == pytest.approx(m, abs=ABS)
        assert X["BBUpper20"].iat[i] == pytest.approx(m + 2 * s, abs=ABS)
        assert X["BBLower20"].iat[i] == pytest.approx(m - 2 * s, abs=ABS)
        assert X["BBPctB20"].iat[i] == pytest.approx((c[i] - (m - 2 * s)) / (4 * s), abs=ABS)
        assert X["BBWidth20"].iat[i] == pytest.approx(4 * s / m, abs=ABS)


def test_bollinger_known_example():
    c = [10.0] * 19 + [20.0]
    df = pd.DataFrame(dict(close=c, high=c, low=c, volume=[1.0] * 20), index=pd.bdate_range("2025-01-01", periods=20))
    X = extra(df)
    # mean 10.5; population variance = (19 * 0.5**2 + 9.5**2) / 20 = 4.75, sd = 2.179449
    assert X["BBMid20"].iat[19] == pytest.approx(10.5)
    sd = math.sqrt((19 * 0.5 ** 2 + 9.5 ** 2) / 20)
    assert sd == pytest.approx(2.179449, abs=1e-6)
    assert X["BBPctB20"].iat[19] == pytest.approx((20 - (10.5 - 2 * sd)) / (4 * sd))


def test_dmi_adx_matches_reference(df):
    X = extra(df)
    pdi, mdi, adx = dmi_ref(*(df[k].tolist() for k in ("high", "low", "close")))
    for i in range(len(df)):
        close_to(X["PlusDI14"].iat[i], pdi[i], i, "PlusDI14")
        close_to(X["MinusDI14"].iat[i], mdi[i], i, "MinusDI14")
        close_to(X["ADX14"].iat[i], adx[i], i, "ADX14")
    assert X["ADX14"].dropna().between(0, 100).all()


def test_macd_matches_reference(df):
    X = extra(df)
    m, s, h = macd_ref(df["close"].tolist())
    for i in range(len(df)):
        close_to(X["MACD"].iat[i], m[i], i, "MACD")
        close_to(X["MACDSignal"].iat[i], s[i], i, "MACDSignal")
        close_to(X["MACDHist"].iat[i], h[i], i, "MACDHist")


def test_volume_ratio_and_move_severity_match_reference(df):
    X, c, v = extra(df), df["close"].tolist(), df["volume"].tolist()
    ret = [None] + [c[i] / c[i - 1] - 1 for i in range(1, len(c))]
    for i in range(len(c)):
        if i >= 19:
            assert X["VolRatio20"].iat[i] == pytest.approx(v[i] / (sum(v[i - 19:i + 1]) / 20), abs=ABS)
        else:
            assert math.isnan(X["VolRatio20"].iat[i])
        if i >= 21:
            s = statistics.stdev(ret[i - 20:i])
            assert X["MoveSev20"].iat[i] == pytest.approx(ret[i] / s, abs=1e-6)
        else:
            assert math.isnan(X["MoveSev20"].iat[i])


def test_move_severity_excludes_today_from_its_own_sigma():
    r = [0.01 if i % 2 else -0.01 for i in range(25)]
    c = [100.0]
    for x in r:
        c.append(c[-1] * (1 + x))
    c.append(c[-1] * 1.5)
    df = pd.DataFrame(dict(close=c, high=c, low=c, volume=[1.0] * len(c)), index=pd.bdate_range("2025-01-01", periods=len(c)))
    sev = extra(df)["MoveSev20"].iat[-1]
    prev = [c[i] / c[i - 1] - 1 for i in range(len(c) - 21, len(c) - 1)]
    assert sev == pytest.approx(0.5 / statistics.stdev(prev), abs=1e-6)
    assert sev > 20


def test_first_value_row_matches_catalogue(df):
    X = extra(df)
    for k, row in FIRST.items():
        assert X[k].iloc[:row - 1].isna().all(), k
        assert not math.isnan(X[k].iat[row - 1]), k
        assert dl_indicators.BY_COLUMN[k].min_history == row, k


def test_short_history_is_all_null():
    X = extra(make(10))
    assert X.isna().all().all()
    assert extra(make(1)).isna().all().all()


def test_constant_prices():
    n = 80
    df = pd.DataFrame(dict(close=[50.0] * n, high=[50.0] * n, low=[50.0] * n, volume=[100.0] * n),
                      index=pd.bdate_range("2025-01-01", periods=n))
    X = extra(df)
    assert X["BBUpper20"].iat[-1] == 50.0 and X["BBLower20"].iat[-1] == 50.0
    assert X["BBWidth20"].iat[-1] == 0.0
    assert X["BBPctB20"].isna().all()
    for k in ("RSI14", "PlusDI14", "MinusDI14", "ADX14", "MoveSev20"):
        assert X[k].isna().all(), k
    assert X["MACD"].iloc[25:].eq(0).all() and X["MACDHist"].iloc[33:].eq(0).all()
    assert X["VolRatio20"].iloc[19:].eq(1.0).all()


def test_flat_window_uses_exact_zero_not_rounding_noise():
    c = [0.1 + 0.2] * 30 + [7.3] * 30
    df = pd.DataFrame(dict(close=c, high=c, low=c, volume=[1.0] * 60), index=pd.bdate_range("2025-01-01", periods=60))
    X = extra(df)
    assert X["BBPctB20"].iloc[49:].isna().all()
    assert X["BBWidth20"].iloc[49:].eq(0).all()


def test_rsi_one_sided_series():
    up = [100.0 + i for i in range(40)]
    down = [200.0 - i for i in range(40)]
    for c, want in ((up, 100.0), (down, 0.0)):
        df = pd.DataFrame(dict(close=c, high=c, low=c, volume=[1.0] * 40), index=pd.bdate_range("2025-01-01", periods=40))
        assert extra(df)["RSI14"].iloc[14:].eq(want).all()


def test_zero_volume():
    df = make(60)
    df["volume"] = 0.0
    assert extra(df)["VolRatio20"].isna().all()
    df = make(60)
    df.iloc[40, df.columns.get_loc("volume")] = 0.0
    X = extra(df)
    assert X["VolRatio20"].iat[40] == 0.0
    df["volume"] = 0.0
    df.iloc[59, df.columns.get_loc("volume")] = 500.0
    assert extra(df)["VolRatio20"].iat[59] == pytest.approx(20.0)


def test_missing_data_stays_null_and_finite():
    df = make(100)
    df.iloc[50, df.columns.get_loc("high")] = np.nan
    df.iloc[70, df.columns.get_loc("low")] = np.nan
    df.iloc[60, df.columns.get_loc("volume")] = np.nan
    X = extra(df)
    assert not np.isinf(X.to_numpy(float)).any()
    assert X["VolRatio20"].iloc[60:80].isna().all() and not math.isnan(X["VolRatio20"].iat[80])
    pdi, mdi, adx = dmi_ref(*(make(100)[k].tolist() for k in ("high", "low", "close")))
    assert X["PlusDI14"].iat[40] == pytest.approx(pdi[40], abs=ABS)
    for k in ("RSI14", "BBMid20", "MACD", "MoveSev20"):
        assert X[k].iloc[-1] == pytest.approx(extra(make(100))[k].iat[-1], abs=ABS)


def test_extreme_move_and_split_like_jump_are_finite_and_deterministic():
    df = make(200)
    for factor in (0.5, 1e-3, 1e4):
        d = df.copy()
        for col in ("close", "high", "low"):
            d.iloc[100:, d.columns.get_loc(col)] *= factor
        X1, X2 = extra(d), extra(d)
        pd.testing.assert_frame_equal(X1, X2)
        assert np.isfinite(X1.to_numpy(float)[~np.isnan(X1.to_numpy(float))]).all()
        assert X1["RSI14"].dropna().between(0, 100).all() and X1["ADX14"].dropna().between(0, 100).all()
        sev = X1["MoveSev20"].iat[100]
        assert (sev < -5) if factor < 1 else (sev > 5)
        pdi, mdi, adx = dmi_ref(*(d[k].tolist() for k in ("high", "low", "close")))
        assert X1["ADX14"].iat[-1] == pytest.approx(adx[-1], abs=1e-6)
        assert X1["RSI14"].iat[-1] == pytest.approx(rsi_ref(d["close"].tolist())[-1], abs=1e-6)


def test_no_future_leakage(df):
    full, part = extra(df), extra(df.iloc[:90])
    pd.testing.assert_frame_equal(full.iloc[:90], part, check_exact=False, atol=1e-9)


# ------------------------------------------------------------------ database level
@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        add_columns(c)
        c.execute("INSERT OR REPLACE INTO tickers (ticker, benchmark, category) VALUES ('AAA', 'AAA', 'Benchmark')")
        c.commit()
        f = prices()
        f["volume"] = [1000.0 + (i * 37) % 500 for i in range(N)]
        dl_db.replace_bars(c, "AAA", "1d", f)
        yield c
        c.close()


def stored(conn, ts):
    r = conn.execute("SELECT " + ",".join(EXTRA) + " FROM bars WHERE ticker='AAA' AND interval='1d' AND ts=?", (ts,)).fetchone()
    return dict(zip(EXTRA, tuple(r)))


def test_write_core_fills_step4_columns_and_leaves_ohlcv_alone(db):
    cols = ",".join(dl_db.BAR_COLUMNS)
    before = [tuple(r) for r in db.execute(f"SELECT ticker,interval,ts,{cols} FROM bars ORDER BY ts")]
    assert dl_calc.write_core(db, "AAA") == N
    after = [tuple(r) for r in db.execute(f"SELECT ticker,interval,ts,{cols} FROM bars ORDER BY ts")]
    assert before == after
    ref = rsi_ref([float(r[0]) for r in db.execute("SELECT close FROM bars ORDER BY ts")])
    assert stored(db, DAYS[200])["RSI14"] == pytest.approx(ref[200], abs=1e-6)
    assert stored(db, DAYS[5])["RSI14"] is None
    assert dl_calc.write_core(db, "AAA") == 0


def test_quarantined_row_is_skipped_and_gets_null(db):
    bad = 250
    db.execute("UPDATE bars SET row_codes='QUARANTINED' WHERE ts=?", (DAYS[bad],))
    db.commit()
    dl_calc.write_core(db, "AAA")
    assert all(v is None for v in stored(db, DAYS[bad]).values())
    kept = [float(r[0]) for r in db.execute("SELECT close FROM bars WHERE row_codes IS NULL OR row_codes='' ORDER BY ts")]
    assert stored(db, DAYS[299])["RSI14"] == pytest.approx(rsi_ref(kept)[-1], abs=1e-6)


def test_no_nan_or_inf_reaches_the_database(db):
    dl_calc.write_core(db, "AAA")
    for k in EXTRA:
        for (v,) in db.execute(f'SELECT "{k}" FROM bars'):
            assert v is None or math.isfinite(v)


def test_missing_bars_column_is_reported(db):
    db2 = dl_db.connect(Path(tempfile.mkdtemp()) / "x.sqlite")
    add_columns(db2, dl_calc.COLS)
    with pytest.raises(RuntimeError, match="RSI14"):
        dl_calc.write_core(db2, "AAA")
    db2.close()
