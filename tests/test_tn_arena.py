"""Synthetic tests for tn_arena: snapshot load, flags, folds, padding, missing_rate."""
from __future__ import annotations

import datetime as dt
import sqlite3

import numpy as np
import pytest

import tn_arena as v2


SCHEMA = """
CREATE TABLE tickers (ticker TEXT PRIMARY KEY, name TEXT, category TEXT, currency TEXT, price_unit TEXT,
    instrument_type TEXT, sector TEXT, benchmark TEXT, peer_group TEXT, excluded INTEGER NOT NULL DEFAULT 0, isin TEXT NOT NULL DEFAULT '');
CREATE TABLE bars (ticker TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL,
    volume REAL, price_unit TEXT NOT NULL DEFAULT '', row_codes TEXT NOT NULL DEFAULT '', PRIMARY KEY (ticker, interval, ts));
"""


def _business_days(Start: dt.date, Count: int) -> list[dt.date]:
    Out, D = [], Start
    while len(Out) < Count:
        if D.weekday() < 5:
            Out.append(D)
        D += dt.timedelta(days=1)
    return Out


def _make_db(Path_):
    Days = _business_days(dt.date(2015, 1, 1), 400)
    Conn = sqlite3.connect(Path_)
    Conn.executescript(SCHEMA)
    Conn.execute("INSERT INTO tickers (ticker, category, currency, price_unit, instrument_type) VALUES ('AAA', 'Equity', 'USD', 'USD', 'stock')")
    Conn.execute("INSERT INTO tickers (ticker, category, currency, price_unit, instrument_type) VALUES ('BBB.L', 'Equity', 'GBP', 'GBP', 'stock')")
    Conn.execute("INSERT INTO tickers (ticker, category, currency) VALUES ('OFF', 'Equity', 'USD')")
    Conn.execute("UPDATE tickers SET excluded=1 WHERE ticker='OFF'")
    for I, Day in enumerate(Days):
        Ts = Day.isoformat()
        Codes = ""
        if I == 100:
            Codes = "MANUAL;ZERO_VOLUME"       # allowed flags -> usable
        if I == 200:
            Codes = "BAD_TICK"                  # not allowed -> quarantined
        if I == 300:
            Codes = "FAULT_DATE"
        Close = 10.0 + I * 0.05
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, ?)",
                     ("AAA", Ts, Close, Close + 1, Close - 1, Close, Codes))
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, '')",
                     ("BBB.L", Ts, Close, Close + 1, Close - 1, Close))
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, '')",
                     ("OFF", Ts, Close, Close + 1, Close - 1, Close))
    # AAA delists early: drop its last 30 rows.
    Conn.execute("DELETE FROM bars WHERE ticker='AAA' AND ts > ?", (Days[-31].isoformat(),))
    Conn.commit()
    Conn.close()
    return Days


@pytest.fixture()
def Arena_(tmp_path):
    Db = tmp_path / "t.sqlite"
    _make_db(Db)
    return v2.load_snapshot(Db, ValidatedFrom="2015-06-01")


def test_missing_db_raises_and_is_not_created(tmp_path):
    Db = tmp_path / "nope.sqlite"
    with pytest.raises(FileNotFoundError):
        v2.load_snapshot(Db)
    assert not Db.exists()


def test_load_reads_tickers_venues_and_excludes(Arena_):
    Arena = Arena_
    assert set(Arena.tickers) == {"AAA", "BBB.L"}
    assert "OFF" not in Arena.tickers
    assert Arena.tickers["AAA"].venue == "US"
    assert Arena.tickers["AAA"].currency == "USD"
    assert Arena.tickers["BBB.L"].venue == "UK"
    assert Arena.tickers["BBB.L"].currency == "GBP"
    assert Arena.venues() == ("UK", "US")
    assert len(Arena.dates) == 400
    assert len(Arena.tickers["BBB.L"]) == 400
    assert len(Arena.tickers["AAA"]) == 370


def test_usable_and_quarantine_flags(Arena_):
    S = Arena_.tickers["AAA"]
    assert S.usable[100] and not S.quarantine[100]      # allowed flags stay usable
    assert not S.usable[200] and S.quarantine[200]      # BAD_TICK quarantined
    assert not S.usable[300] and S.quarantine[300]      # FAULT_DATE quarantined
    assert Arena_.quarantine_summary()["quarantined"] == 2


def test_pre_validation_era_flag(Arena_):
    S = Arena_.tickers["AAA"]
    Cut = v2.to_day("2015-06-01")
    assert S.pre_validation[S.day < Cut].all()
    assert not S.pre_validation[S.day >= Cut].any()
    assert set(S.era.tolist()) == {2010}


def test_right_censored_exit_flag(Arena_, ):
    S = Arena_.tickers["AAA"]
    assert S.right_censored[-1]
    assert S.right_censored.sum() == 1
    assert not Arena_.tickers["BBB.L"].right_censored.any()


def test_snapshot_survives_db_removal(tmp_path):
    Db = tmp_path / "t.sqlite"
    _make_db(Db)
    Arena = v2.load_snapshot(Db)
    Db.unlink()
    assert len(Arena.tickers["AAA"]) > 0      # read once, closed, arrays in memory


def test_folds_are_purged_embargoed_and_sealed(Arena_):
    Dates = Arena_.dates
    Folds = v2.make_folds(Dates, NFolds=3, HorizonDays=28, EmbargoDays=5, SealedYears=1.0, MinTrainDays=60)
    assert len(Folds) >= 1
    Sealed = v2.sealed_range(Dates, 1.0)
    assert Sealed is not None
    for F in Folds:
        assert F.train[0] <= F.train[1]
        assert F.train[1] <= F.test[0] - 28                 # purge gap
        assert F.test[0] <= F.test[1]
        assert F.test[1] < Sealed[0]                        # never selects on sealed data
    for A, B in zip(Folds, Folds[1:]):
        assert B.index == A.index + 1
        assert B.test[0] > A.test[1]                        # walk-forward
        assert B.train[1] <= B.test[0] - 28
    # embargo window follows the previous test block
    Second = Folds[1]
    assert Second.embargo is not None
    assert Second.embargo[0] == Folds[0].test[1] + 1
    assert Second.embargo[1] <= Second.embargo[0] + 4


def test_too_few_dates_gives_no_folds():
    assert v2.make_folds(np.array([], dtype=np.int64)) == []
    Dates = np.arange(v2.to_day("2020-01-01"), v2.to_day("2020-02-01"), dtype=np.int64)
    assert v2.make_folds(Dates, NFolds=3, MinTrainDays=252) == []


def test_slice_pads_before_test_and_missing_rate_ignores_padding(Arena_):
    Dates = Arena_.dates
    Folds = v2.make_folds(Dates, NFolds=2, HorizonDays=10, EmbargoDays=0, SealedYears=0.2, MinTrainDays=40)
    Fold = Folds[0]
    Sl = v2.slice_fold(Arena_, "AAA", Fold, PadBars=20)
    assert Sl.pad_len == 20
    assert len(Sl.positions) == Sl.pad_len + len(Sl.signal_positions)
    if Sl.pad_len:
        assert Sl.positions[:Sl.pad_len][-1] < v2.to_day(v2.to_iso(Fold.test[0]))
    # test block of BBB.L has every row usable -> no missing rate, even if padding short
    Sl2 = v2.slice_fold(Arena_, "BBB.L", Fold, PadBars=20)
    assert Sl2.missing_rate == 0.0
    assert Sl2.pad_len == 20


def test_benchmark_series_loaded_aligned_and_fallback(tmp_path):
    Db = tmp_path / "b.sqlite"
    Days = _business_days(dt.date(2015, 1, 1), 20)
    Conn = sqlite3.connect(Db)
    Conn.executescript(SCHEMA)
    Conn.execute("INSERT INTO tickers (ticker, benchmark, excluded) VALUES ('BMK', 'BMK', 1)")
    Conn.execute("INSERT INTO tickers (ticker, benchmark, excluded) VALUES ('AAA', 'BMK', 0)")
    Conn.execute("INSERT INTO tickers (ticker, benchmark, excluded) VALUES ('BBB', '', 0)")
    for I, Day in enumerate(Days):
        Ts = Day.isoformat()
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, '')",
                     ("BMK", Ts, 10 + I, 10 + I, 10 + I, 10 + I))
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, '')",
                     ("AAA", Ts, 20 + I, 20 + I, 20 + I, 20 + I))
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, '')",
                     ("BBB", Ts, 30 + I, 30 + I, 30 + I, 30 + I))
    Conn.commit()
    Conn.close()
    Ar = v2.load_snapshot(Db)
    assert "BMK" in Ar.tickers and "AAA" in Ar.tickers
    assert v2.benchmark_name(Ar, "AAA") == "BMK"
    assert v2.benchmark_name(Ar, "BBB") is None
    Cl = v2.benchmark_close(Ar, "AAA", Ar.tickers["AAA"].day)
    assert Cl is not None and np.allclose(Cl, Ar.tickers["BMK"].close)
    assert v2.benchmark_close(Ar, "BBB", Ar.tickers["BBB"].day) is None
    Ar2 = v2.load_snapshot(Db, Tickers=["AAA"], BenchmarkTicker="BMK")
    assert set(Ar2.tickers) == {"AAA", "BMK"}
    assert v2.benchmark_name(Ar2, "AAA") == "BMK"
    # fallback to a ticker itself never self-benchmarks
    Ar3 = v2.load_snapshot(Db, Tickers=["AAA"], BenchmarkTicker="AAA")
    assert v2.benchmark_name(Ar3, "AAA") == "BMK"      # own field still wins
    Ar4 = v2.load_snapshot(Db, Tickers=["BBB"], BenchmarkTicker="BBB")
    assert v2.benchmark_name(Ar4, "BBB") is None
    assert v2.benchmark_available(Ar4, "BBB") is False
    assert v2.benchmark_usable_bars(Ar, "BMK") == 20
    assert v2.benchmark_usable_bars(Ar, "NOPE") == 0
    Cov = v2.benchmark_coverage(Ar)
    assert Cov["tickers"] == 3 and Cov["resolved"] == 1 and Cov["nan"] == 2
    assert Cov["fallback"] is None and set(Cov["missing"]) == {"BBB", "BMK"}


def test_slice_missing_rate_counts_only_test_block(Arena_):
    S = Arena_.tickers["BBB.L"]
    Fold = v2.Fold(index=0, train=(int(S.day[0]), int(S.day[9])), test=(int(S.day[10]), int(S.day[19])))
    S.usable[12] = False
    S.usable[15] = False
    Sl = v2.slice_fold(Arena_, "BBB.L", Fold, PadBars=50)
    assert Sl.missing_rate == pytest.approx(0.2)
    # padding is capped before the test start and does not add missing days
    assert Sl.pad_len == 10
    assert len(Sl.signal_positions) == 10
