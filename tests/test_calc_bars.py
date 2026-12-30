"""Step 3 tests: core indicators written into bars. Offline, disposable SQLite.
Reference values are computed here in plain Python, independent of pandas and of dl_calc."""
import math
import statistics
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dl_calc
import dl_db
import sys
from pathlib import Path
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from test_downloader_regressions import frame

N = 300
DAYS = list(pd.bdate_range("2025-01-01", periods=N).strftime("%Y-%m-%d"))
CLOSES = [100 + 0.4 * i + 6 * math.sin(i / 7.0) for i in range(N)]
TOL = dict(abs=1e-6)


def prices(days=DAYS, closes=CLOSES, **kw):
    f = frame(days, **kw)
    for d, c in zip(days, closes):
        for col, k in (("close", 1.0), ("close_raw", 1.0), ("open", 1.0), ("open_raw", 1.0),
                       ("adj_close", 1.0), ("adj_close_raw", 1.0), ("high", 1.01), ("high_raw", 1.01),
                       ("low", 0.99), ("low_raw", 0.99)):
            f.at[d, col] = c * k
    return f


def add_columns(conn, cols=dl_calc.BARS_COLS):
    for c in cols:
        conn.execute(f'ALTER TABLE bars ADD COLUMN "{c}" REAL')
    conn.commit()


@pytest.fixture
def db(monkeypatch):
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        add_columns(c)
        c.execute("INSERT OR REPLACE INTO tickers (ticker, benchmark, category) VALUES ('AAA', 'AAA', 'Benchmark')")
        c.commit()
        dl_db.replace_bars(c, "AAA", "1d", prices())
        yield c
        c.close()


def row(conn, ts, ticker="AAA"):
    r = conn.execute("SELECT " + ",".join(dl_calc.COLS) + " FROM bars WHERE ticker=? AND interval='1d' AND ts=?",
                     (ticker, ts)).fetchone()
    return dict(zip(dl_calc.COLS, tuple(r)))


def ref(closes, i):
    c = closes[: i + 1]
    out = {}
    out["Ret1"] = c[-1] / c[-2] - 1 if i >= 1 else None
    for w in (50, 200):
        out[f"SMA{w}"] = sum(c[-w:]) / w if i + 1 >= w else None
    for w in (20, 60, 120):
        out[f"Mom{w}"] = c[-1] / c[-1 - w] - 1 if i >= w else None
    rets = [c[k] / c[k - 1] - 1 for k in range(1, len(c))]
    for w in (20, 60):
        out[f"Vol{w}"] = statistics.stdev(rets[-w:]) * math.sqrt(252) if len(rets) >= w else None
    tr = [c[0] * 0.02]
    for k in range(1, len(c)):
        tr.append(max(c[k] * 0.02, abs(c[k] * 1.01 - c[k - 1]), abs(c[k] * 0.99 - c[k - 1])))
    atr = tr[0]
    for k in range(1, len(tr)):
        atr = atr * (13 / 14) + tr[k] / 14
    out["ATR14"] = atr if len(c) >= 14 else None
    if len(c) >= 252:
        hi, lo = max(c[-252:]), min(c[-252:])
        out.update(HighRange=hi, LowRange=lo, Drawdown=c[-1] / hi - 1, RangePos=(c[-1] - lo) / (hi - lo))
    else:
        out.update(HighRange=None, LowRange=None, Drawdown=None, RangePos=None)
    out["LowKnife20"] = min(c[-20:]) if len(c) >= 20 else None
    return out


def same(got, want):
    for k, v in want.items():
        if v is None:
            assert got[k] is None, k
        else:
            assert got[k] == pytest.approx(v, **TOL), k


@pytest.mark.parametrize("i", [5, 19, 20, 49, 60, 130, 199, 220, 251, 299])
def test_core_values_match_independent_reference(db, i):
    dl_calc.write_core(db, "AAA")
    got = row(db, DAYS[i])
    same(got, ref(CLOSES, i))
    assert got["BenchClose"] == pytest.approx(CLOSES[i])
    if i >= 126:
        assert got["Beta252"] == pytest.approx(1.0, abs=1e-9)
    else:
        assert got["Beta252"] is None


def test_insufficient_history_is_null_not_zero(db):
    dl_calc.write_core(db, "AAA")
    assert row(db, DAYS[0])["Ret1"] is None
    assert row(db, DAYS[48])["SMA50"] is None and row(db, DAYS[49])["SMA50"] is not None
    assert row(db, DAYS[198])["SMA200"] is None and row(db, DAYS[199])["SMA200"] is not None
    assert row(db, DAYS[250])["HighRange"] is None and row(db, DAYS[251])["HighRange"] is not None
    assert row(db, DAYS[12])["ATR14"] is None and row(db, DAYS[13])["ATR14"] is not None


def test_ohlcv_and_metadata_are_not_modified(db):
    cols = ",".join(dl_db.BAR_COLUMNS)
    before = db.execute(f"SELECT ticker,interval,ts,{cols} FROM bars ORDER BY ts").fetchall()
    dl_calc.write_core(db, "AAA")
    after = db.execute(f"SELECT ticker,interval,ts,{cols} FROM bars ORDER BY ts").fetchall()
    assert [tuple(r) for r in before] == [tuple(r) for r in after]
    assert len(after) == N


def test_quarantined_row_gets_null_and_is_skipped_by_neighbours(db):
    bad = 250
    db.execute("UPDATE bars SET row_codes='QUARANTINED' WHERE ts=?", (DAYS[bad],))
    db.commit()
    dl_calc.write_core(db, "AAA")
    assert all(v is None for v in row(db, DAYS[bad]).values())
    kept = [c for k, c in enumerate(CLOSES) if k != bad]
    same(row(db, DAYS[bad + 1]), ref(kept, bad))
    same(row(db, DAYS[299]), ref(kept, len(kept) - 1))


def test_no_future_leakage(db):
    dl_calc.write_core(db, "AAA")
    full = [row(db, d) for d in DAYS[:200]]
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "short.sqlite")
        add_columns(c)
        c.execute("INSERT OR REPLACE INTO tickers (ticker, benchmark, category) VALUES ('AAA', 'AAA', 'Benchmark')")
        c.commit()
        dl_db.replace_bars(c, "AAA", "1d", prices(DAYS[:200], CLOSES[:200]))
        dl_calc.write_core(c, "AAA")
        short = [row(c, d) for d in DAYS[:200]]
        c.close()
    for a, b in zip(full, short):
        for k in dl_calc.COLS:
            assert (a[k] is None and b[k] is None) or a[k] == pytest.approx(b[k], **TOL), k


def test_rerun_is_idempotent_and_correction_clears_stale_values(db):
    assert dl_calc.write_core(db, "AAA") == N
    assert dl_calc.write_core(db, "AAA") == 0
    db.execute("UPDATE bars SET close=close*1.5, close_raw=close_raw*1.5, high=high*1.5, high_raw=high_raw*1.5, low=low*1.5, low_raw=low_raw*1.5 WHERE ts=?", (DAYS[100],))
    db.commit()
    changed = dl_calc.write_core(db, "AAA")
    assert changed > 0
    fixed = CLOSES[:]
    fixed[100] *= 1.5
    same(row(db, DAYS[299]), ref(fixed, 299))
    same(row(db, DAYS[100]), ref(fixed, 100))
    db.execute("UPDATE bars SET row_codes='QUARANTINED' WHERE ts=?", (DAYS[200],))
    db.commit()
    dl_calc.write_core(db, "AAA")
    assert all(v is None for v in row(db, DAYS[200]).values())


def test_dry_run_writes_nothing(db):
    assert dl_calc.write_core(db, "AAA", DryRun=True) == N
    assert db.execute("SELECT COUNT(*) FROM bars WHERE SMA50 IS NOT NULL").fetchone()[0] == 0


def test_missing_columns_fail_before_any_write():
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "old.sqlite")
        dl_db.replace_bars(c, "AAA", "1d", prices())
        with pytest.raises(RuntimeError, match="dl_migrate"):
            dl_calc.write_core(c, "AAA")
        c.close()


def test_intraday_rows_are_left_alone(db):
    days = [f"{d} 10:00:00" for d in DAYS[:30]]
    dl_db.replace_bars(db, "AAA", "15m", prices(days, CLOSES[:30]))
    dl_calc.write_all(db, Log=lambda _: None)
    assert db.execute("SELECT COUNT(*) FROM bars WHERE interval='15m' AND SMA50 IS NOT NULL").fetchone()[0] == 0
    with pytest.raises(ValueError):
        dl_calc.write_core(db, "AAA", "15m")


def test_non_finite_results_are_stored_as_null():
    flat = [100.0] * N
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "flat.sqlite")
        add_columns(c)
        dl_db.replace_bars(c, "FLAT", "1d", prices(closes=flat))
        dl_calc.write_core(c, "FLAT")
        r = row(c, DAYS[299], "FLAT")
        assert r["RangePos"] is None
        assert r["HighRange"] == 100.0 and r["Drawdown"] == 0.0
        assert all(v is None or math.isfinite(v) for v in r.values())
        c.close()


def test_benchmark_map_reads_tickers_table(db):
    db.executemany("INSERT OR REPLACE INTO tickers (ticker, benchmark, category) VALUES (?,?,?)",
                   [("BBB", "AAA", "Stock"), ("CCC", "", "Benchmark"), ("DDD", "", "Stock"), ("EEE", None, None)])
    db.commit()
    m = dl_calc.benchmark_map(db)
    assert m["BBB"] == "AAA"
    assert m["CCC"] == "CCC"
    assert m["AAA"] == "AAA"
    assert "DDD" not in m and "EEE" not in m
