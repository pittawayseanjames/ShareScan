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
        if I == 150:
            Codes = "MANUAL;ZERO_VOLUME"       # allowed flags -> usable (validated era)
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
    assert S.usable[150] and not S.quarantine[150]      # allowed flags stay usable
    assert not S.usable[200] and S.quarantine[200]      # BAD_TICK quarantined
    assert not S.usable[300] and S.quarantine[300]      # FAULT_DATE quarantined
    Summary = Arena_.quarantine_summary()
    assert Summary["quarantined"] == 2
    assert Summary["right_censored"] == 1
    assert Summary["codes_nonempty"] == 3


def test_pre_validation_era_flag(Arena_):
    S = Arena_.tickers["AAA"]
    Cut = v2.to_day("2015-06-01")
    assert S.pre_validation[S.day < Cut].all()
    assert not S.pre_validation[S.day >= Cut].any()
    assert not S.usable[S.day < Cut].any()          # pre-validation is never usable
    assert not (S.usable & S.quarantine).any()
    assert not (S.usable & S.pre_validation).any()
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
    Sl = v2.slice_fold(Arena_, "AAA", Fold, PadBars=5)
    assert Sl.pad_len == 5
    assert len(Sl.positions) == Sl.pad_len + len(Sl.signal_positions)
    if Sl.pad_len:
        assert Sl.positions[:Sl.pad_len][-1] < v2.to_day(v2.to_iso(Fold.test[0]))
    # test block of BBB.L has every row usable -> no missing rate, even if padding short
    Sl2 = v2.slice_fold(Arena_, "BBB.L", Fold, PadBars=5)
    assert Sl2.missing_rate == 0.0
    assert Sl2.pad_len == 5


def _direct_arena(Tickers: dict, Days: np.ndarray, **Kw) -> v2.Arena:
    Series = {}
    for T, Spec in Tickers.items():
        Close = np.asarray(Spec.get("close", np.full(Days.size, 10.0)), dtype=np.float64)
        Usable = np.asarray(Spec.get("usable", np.ones(Days.size, dtype=bool)), dtype=bool)
        Series[T] = v2.TickerSeries(
            ticker=T, venue="US", currency="USD", benchmark=Spec.get("benchmark", ""),
            day=np.asarray(Spec.get("day", Days), dtype=np.int64),
            open=Close, high=Close, low=Close, close=Close,
            volume=np.full(Close.size, 1000.0), usable=Usable,
            quarantine=np.asarray(Spec.get("quarantine", ~Usable), dtype=bool),
            pre_validation=np.asarray(Spec.get("pre_validation", np.zeros(Close.size, dtype=bool)), dtype=bool),
            right_censored=np.asarray(Spec.get("right_censored", np.zeros(Close.size, dtype=bool)), dtype=bool),
            era=np.full(Close.size, 2010, dtype=np.int64),
            codes=np.full(Close.size, "", dtype=object),
        )
    return v2.Arena(dates=np.asarray(Days, dtype=np.int64), tickers=Series, **Kw)


def test_validate_arena_flags_detects_usable_overlaps():
    Days = _business_days(dt.date(2020, 1, 1), 5)
    Days = np.array([D.toordinal() for D in Days], dtype=np.int64)
    Quar = np.zeros(5, dtype=bool); Quar[2] = True
    A = _direct_arena({"AAA": {"quarantine": Quar}}, Days)
    with pytest.raises(ValueError, match="usable overlaps quarantine: ticker=AAA"):
        v2.validate_arena_flags(A)
    Pre = np.zeros(5, dtype=bool); Pre[1] = True
    A2 = _direct_arena({"BBB": {"pre_validation": Pre}}, Days)
    with pytest.raises(ValueError, match="usable overlaps pre_validation: ticker=BBB"):
        v2.validate_arena_flags(A2)
    v2.validate_arena_flags(_direct_arena({"OK": {}}, Days))


def test_benchmark_failure_reasons_and_fallback_status():
    Days = np.array([D.toordinal() for D in _business_days(dt.date(2020, 1, 1), 40)], dtype=np.int64)
    Usable = np.ones(40, dtype=bool)
    OldUsable = np.zeros(40, dtype=bool); OldUsable[:2] = True
    A = _direct_arena({
        "SHARE": {"benchmark": "IDX"}, "IDX": {},
        "NOLOAD": {"benchmark": "MISSING"},
        "ZERO": {"benchmark": "ZERO_B"}, "ZERO_B": {"usable": np.zeros(40, dtype=bool), "quarantine": np.ones(40, dtype=bool)},
        "STALE": {"benchmark": "OLD"}, "OLD": {"usable": OldUsable, "quarantine": ~OldUsable},
        "SKIP": {"benchmark": "SK"}, "SK": {},
    }, Days, delist_gap_days=5, scan_skipped={"SK": "quarantined"})
    v2.validate_arena_flags(A)
    Cov = v2.benchmark_coverage(A)
    assert "SHARE" not in Cov["failure_reasons"]
    assert Cov["failure_reasons"]["NOLOAD"] == v2.BENCHMARK_REASON_ABSENT
    assert Cov["failure_reasons"]["ZERO"] == v2.BENCHMARK_REASON_ZERO
    assert Cov["failure_reasons"]["STALE"] == v2.BENCHMARK_REASON_STALE
    assert Cov["failure_reasons"]["SKIP"] == v2.BENCHMARK_REASON_SCAN_SKIPPED
    assert Cov["reason_counts"][v2.BENCHMARK_REASON_ABSENT] >= 1
    assert Cov["fallback_status"] == "none" and Cov["fallback_resolved"] is None
    # fallback configured to a missing ticker: unresolved, not a real proxy
    A_none = _direct_arena({"S": {}}, Days, benchmark_ticker="ACWI")
    Cov2 = v2.benchmark_coverage(A_none)
    assert Cov2["fallback_requested"] == "ACWI"
    assert Cov2["fallback_resolved"] is None
    assert Cov2["fallback_status"] == "configured_absent_in_arena"
    assert Cov2["fallback_reason"] == v2.BENCHMARK_REASON_ABSENT
    assert Cov2["failure_reasons"]["S"] == v2.BENCHMARK_REASON_ABSENT
    # fallback configured to a usable ticker: real proxy
    A_proxy = _direct_arena({"S": {}, "ACWI": {}}, Days, benchmark_ticker="ACWI")
    Cov3 = v2.benchmark_coverage(A_proxy)
    assert Cov3["fallback_resolved"] == "ACWI"
    assert Cov3["fallback_status"] == "configured_usable"
    assert Cov3["failure_reasons"]["ACWI"] == v2.BENCHMARK_REASON_ABSENT       # self-benchmark guard
    # fallback ticker loaded but zero usable bars
    A_zero = _direct_arena({"S": {}, "ACWI": {"usable": np.zeros(40, dtype=bool), "quarantine": np.ones(40, dtype=bool)}},
                           Days, benchmark_ticker="ACWI")
    Cov4 = v2.benchmark_coverage(A_zero)
    assert Cov4["fallback_status"] == "configured_zero_usable_bars"
    assert Cov4["fallback_resolved"] is None


def test_benchmark_close_and_outcome_return_agree_on_fallback():
    from tn_outcomes import _benchmark_return
    Days = np.array([D.toordinal() for D in _business_days(dt.date(2020, 1, 1), 20)], dtype=np.int64)
    Close = np.arange(100.0, 120.0)
    A = _direct_arena({"SHARE": {"close": np.arange(50.0, 70.0), "benchmark": ""},
                       "BMK": {"close": Close}}, Days, benchmark_ticker="BMK")
    S = A.tickers["SHARE"]
    assert v2.benchmark_diagnostics(A, "SHARE")["source"] == "fallback"
    Cl = v2.benchmark_close(A, "SHARE", S.day[[0, 5]])
    assert Cl is not None and np.isfinite(Cl).all()
    Expected = float(Cl[1] / Cl[0] - 1.0)
    assert _benchmark_return(A, S, int(S.day[0]), int(S.day[5])) == pytest.approx(Expected)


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
    # use validated-era days so usable rows are not pre-validation flags
    Fold = v2.Fold(index=0, train=(int(S.day[140]), int(S.day[149])), test=(int(S.day[150]), int(S.day[159])))
    S.usable[152] = False
    S.usable[155] = False
    Sl = v2.slice_fold(Arena_, "BBB.L", Fold, PadBars=10)
    assert Sl.missing_rate == pytest.approx(0.2)
    # padding is capped before the test start and does not add missing days
    assert Sl.pad_len == 10
    assert len(Sl.signal_positions) == 10
