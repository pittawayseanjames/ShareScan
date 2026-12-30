"""Tests of scan_guard (report-only pre-scan guard)."""
import sqlite3

import pytest

import scan_guard as g

DATES = ["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"]
DATA = {"group_dates": {".L": DATES},
        "info": [{"ticker": T, "status": S} for T, S in
                 (("AAA.L", "ok"), ("BBB.L", "ok"), ("CCC.L", "ok"), ("DDD.L", "ok"), ("EEE.L", "ok"), ("FFF.L", "excluded"), ("GGG", "ok"))]}


def make(Rows):
    C = sqlite3.connect(":memory:")
    C.execute("CREATE TABLE bars (ticker TEXT, interval TEXT, ts TEXT, row_codes TEXT)")
    C.executemany("INSERT INTO bars VALUES (?, '1d', ?, ?)", Rows)
    return C


@pytest.mark.parametrize("Codes, Kind", [
    ("", None), (None, None), ("ZERO_VOLUME", None), ("MANUAL", None), ("LARGE_MOVE", None), ("VOLUME_SPIKE", None),
    ("NO_TRADING", None), ("WEEKEND;NO_TRADING", None),
    ("INVALID_OHLC", "unusable"), ("DAILY_15M_RANGE;INVALID_OHLC", "unusable"), ("NO_DOWNLOAD", "unusable"),
    ("REPAIR_FAILED", "unusable"), ("NO_TRADING;INVALID_OHLC", "unusable"),
    ("DAILY_15M_RANGE", "suspect"), ("DAILY_15M_RANGE;LARGE_MOVE", "suspect"),
    ("MANUAL_EXCLUDED", "excluded")])
def test_classify(Codes, Kind):
    assert g.classify(Codes) == Kind


def test_recent_bad_bars():
    C = make([("AAA.L", "2026-12-21", "DAILY_15M_RANGE;INVALID_OHLC"), ("BBB.L", "2026-12-22", "DAILY_15M_RANGE"),
              ("CCC.L", "2026-12-21", "MANUAL_EXCLUDED"), ("DDD.L", "2026-12-22", "ZERO_VOLUME"), ("DDD.L", "2026-12-23", "WEEKEND;NO_TRADING"),
              ("EEE.L", "2026-12-17", "INVALID_OHLC"), ("FFF.L", "2026-12-22", "INVALID_OHLC"), ("GGG", "2026-12-22", "INVALID_OHLC"),
              ("AAA.L", "2026-12-25", "INVALID_OHLC")])
    F = g.recent_bad_bars(C, DATA, "2026-12-25")
    assert {T: [K for _, K, _ in L] for T, L in F.items()} == {"AAA.L": ["unusable"], "BBB.L": ["suspect"], "CCC.L": ["excluded"]}


def test_sessions_window():
    C = make([("EEE.L", "2026-12-17", "INVALID_OHLC")])
    assert g.recent_bad_bars(C, DATA, "2026-12-25") == {}
    assert list(g.recent_bad_bars(C, DATA, "2026-12-25", Sessions=6)) == ["EEE.L"]


def test_no_groups():
    assert g.recent_bad_bars(make([]), {"group_dates": {}, "info": []}, "2026-12-25") == {}


def test_report_clean_and_dirty():
    Out = []
    g.report({}, Out.append)
    assert len(Out) == 1 and "no unusable" in Out[0]
    Out = []
    g.report({"AAA.L": [("2026-12-21", "unusable", "INVALID_OHLC")], "BBB.L": [("2026-12-22", "suspect", "DAILY_15M_RANGE")]}, Out.append)
    Text = "\n".join(Out)
    assert "1 unusable bars in 1 tickers" in Text and "1 suspect bars in 1 tickers" in Text and "AAA.L" in Text
    assert Text.index("AAA.L") < Text.index("BBB.L")


def test_report_top():
    Out = []
    g.report({f"T{N:02d}.L": [("2026-12-21", "unusable", "INVALID_OHLC")] for N in range(20)}, Out.append, Top=5)
    assert Out[-1].strip() == "... and 15 more tickers"
