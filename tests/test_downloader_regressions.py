"""Offline, disposable-SQLite regression suite for the FinScan download layer."""
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import dl_calc
import dl_db
import dl_fetch
import dl_gaps
import dl_ops
import dl_sessions
import dl_ticks

NOW = datetime(2026, 12, 24, 22, 0, tzinfo=timezone.utc)


def frame(days, *, source="YAHOO", codes="", ticker=None):
    """Built column by column: cell-by-cell writes dominated the suite's run time."""
    empty = dl_db.empty_bars()
    days = list(days)
    step = np.arange(len(days), dtype=np.float64)
    data = {c: np.full(len(days), np.nan) for c in dl_db.BAR_COLUMNS}
    for raw_col, norm, k in (("open_raw", "open", 1.0), ("high_raw", "high", 1.01), ("low_raw", "low", 0.99),
                             ("close_raw", "close", 1.0), ("adj_close_raw", "adj_close", 1.0)):
        data[raw_col] = data[norm] = (100.0 + step) * k
    for col, val in (("dividends_raw", 0.0), ("dividends", 0.0), ("volume", 1000), ("stock_splits", 0.0),
                     ("source", source), ("row_codes", codes), ("price_unit", "USD"),
                     ("downloaded_utc", "2026-12-24 22:00:00"), ("retry_after_utc", ""), ("repair_attempts", 0)):
        data[col] = [val] * len(days)
    a = pd.DataFrame(data, index=pd.Index(days, name=empty.index.name))
    return a[dl_db.BAR_COLUMNS].sort_index()


def raw(days):
    out = pd.DataFrame(index=pd.Index(days, name="ts"))
    for n, v in (("Open", 100.), ("High", 101.), ("Low", 99.), ("Close", 100.),
                 ("Adj Close", 100.), ("Volume", 1000.), ("Dividends", 0.), ("Stock Splits", 0.)):
        out[n] = v
    return out


@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "test.sqlite")
        yield c
        c.close()


def test_partial_refresh_keeps_unmentioned_and_manual_prices(db):
    old = frame(["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"])
    old.at["2026-12-18", "source"] = "MANUAL"
    old.at["2026-12-18", "row_codes"] = "MANUAL"
    new = frame(["2026-12-17", "2026-12-18", "2026-12-22"])
    new["close"] *= 2
    merged = dl_fetch.merge_new(old, new, "2026-12-17")
    assert list(merged.index) == list(old.index)
    assert merged.at["2026-12-21", "close"] == old.at["2026-12-21", "close"]
    assert merged.at["2026-12-18", "source"] == "MANUAL"
    assert merged.at["2026-12-22", "close"] != old.at["2026-12-22", "close"]
    dl_db.replace_bars(db, "ABC", "1d", old)
    dl_db.replace_bars(db, "ABC", "1d", merged, ArchiveFrom="2026-12-17", Reason="refresh", NowText=NOW.strftime(dl_db.FMT))
    assert len(dl_db.load_bars(db, "ABC", "1d")) == 4
    assert db.execute("SELECT COUNT(*) FROM bars_archive").fetchone()[0] == 4


def test_quarantine_pragmatic_release_without_100_percent_coverage(db):
    days = [f"2026-12-{i:02d}" for i in range(1, 10)]
    old = frame(days, source="STOOQ", codes="QUARANTINED")
    old.at[days[-1], "source"] = "FT"
    new = old.loc[days[:5]].copy()
    s = dl_db.load_settings(db)
    out = dl_fetch.release_quarantine(old, new, s)
    assert all(out.loc[days[:8], "row_codes"] == "")
    assert out.at[days[-1], "row_codes"] == ""
    bad = new.copy()
    bad.at[days[1], "close"] *= 1.3
    assert (dl_fetch.release_quarantine(old, bad, s)["row_codes"] == "QUARANTINED").all()


def test_placeholder_peers_do_not_invent_session(db):
    s = dl_db.load_settings(db)
    s.d.update({"min_group_size": "2", "session_quorum": "0.5"})
    for ticker in ("AAA", "BBB", "CCC", "DDD"):
        actual = frame(["2026-12-21", "2026-12-23"])
        if ticker == "AAA":
            actual = pd.concat([actual, frame(["2026-12-22"])]).sort_index()
        else:
            placeholder = dl_db.empty_bars()
            placeholder.loc["2026-12-22", "price_unit"] = "USD"
            placeholder.loc["2026-12-22", "row_codes"] = "NO_DOWNLOAD"
            placeholder.loc["2026-12-22", "source"] = ""
            placeholder.loc["2026-12-22", "downloaded_utc"] = NOW.strftime(dl_db.FMT)
            placeholder.loc["2026-12-22", "retry_after_utc"] = ""
            placeholder.loc["2026-12-22", "repair_attempts"] = 0
            actual = pd.concat([actual, placeholder]).sort_index()
        dl_db.replace_bars(db, ticker, "1d", actual)
    assert dl_sessions.missing_sessions_pass(db, s, {"AAA", "BBB", "CCC", "DDD"}, NOW) == []
    assert db.execute("SELECT COUNT(*) FROM bars WHERE ts='2026-12-22'").fetchone()[0] == 4


def test_null_ticks_and_entire_gaps_use_real_quotes(db):
    days = ["2026-12-22 10:00:00", "2026-12-22 10:15:00", "2026-12-22 10:30:00"]
    for ticker in ("AAA", "BBB", "CCC"):
        t = frame(days if ticker != "AAA" else [days[0], days[2]])
        dl_db.replace_bars(db, ticker, "15m", t)
    missing, _ = dl_ticks.plan(db, 3, min_group=3)
    assert ("AAA", days[1]) in missing
    assert dl_gaps.find_gaps(db) == []


def test_gaps_release_never_deletes_history(db, monkeypatch):
    # Regression: old --release deleted *everything* after first missing day.
    import sys
    t = frame(["2026-12-21 10:00:00", "2026-12-23 10:00:00"])
    dl_db.replace_bars(db, "AAA", "15m", t)
    with patch.object(dl_gaps, "find_gaps", return_value=[("AAA", "2026-12-22")]):
        filename = db.execute("PRAGMA database_list").fetchone()[2]
        monkeypatch.setattr(sys, "argv", ["dl_gaps.py", "--db", filename, "--release"])
        with patch("dl_providers.YahooProvider", return_value=type("Fake", (), {"name": "YAHOO"})()), \
             patch("dl_fetch.repair_intraday_gaps", return_value=0):
            assert dl_gaps.main() == 0
    assert len(dl_db.load_bars(db, "AAA", "15m")) == 2


def test_targeted_intraday_repair_keeps_existing_prices(db, monkeypatch):
    d = "2026-12-23"
    stamps = [f"{d} 10:0{i}:00" for i in (0,)]  # 10:00; 10:15 missing
    for ticker in ("AAA", "BBB", "CCC"):
        ts = [f"{d} 10:00:00", f"{d} 10:15:00", f"{d} 10:30:00"]
        existing = frame(ts if ticker != "AAA" else [ts[0], ts[2]])
        dl_db.replace_bars(db, ticker, "15m", existing)
    s = dl_db.load_settings(db)
    s.d["intraday_gap_repair_max_requests"] = "10"
    class Fake:
        name = "YAHOO"
        def history(self, ticker, interval, Start=None, End=None, Days=None):
            return raw([f"{d} 10:00:00", f"{d} 10:15:00", f"{d} 10:30:00"]), "USD"
    p = dl_fetch.Pacer(s, Sleep=lambda sec: None, Clock=lambda: 0)
    with patch.object(dl_fetch, "_call", side_effect=lambda *a, **kw: (Fake().history(*a[2:4], Start=kw.get('Start'), End=kw.get('End'))[0], "USD", "")):
        count = dl_fetch.repair_intraday_gaps(db, [Fake()], ["AAA"], s, p, NOW)
    assert count == 1
    fixed = dl_db.load_bars(db, "AAA", "15m")
    assert len(fixed) == 3
    assert fixed.loc[f"{d} 10:00:00", "close"] == 100
    assert fixed.loc[f"{d} 10:15:00", "close"] == 100


def test_lock_does_not_replace_living_process_even_if_stale(tmp_path):
    lock = tmp_path / "download.lock"
    import socket
    lock.write_text(f"host {socket.gethostname()} pid {os.getpid()} started 2026-12-01 00:00:00 UTC\n")
    os.utime(lock, (0, 0))
    with pytest.raises(dl_ops.LockError):
        with dl_ops.run_lock(lock, StaleHours=0.01):
            pass
    assert lock.exists()


def test_fetch_ticker_full_refresh_preserves_omitted_manual_and_missing_days(db):
    days = ["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"]
    previous = frame(days)
    previous.at[days[1], "source"] = "MANUAL"
    previous.at[days[1], "row_codes"] = "MANUAL"
    dl_db.replace_bars(db, "ABC", "1d", previous)
    s = dl_db.load_settings(db)
    class Fake:
        name = "YAHOO"
        def __init__(self):
            self.calls = 0
        def history(self, *args, **kwargs):
            self.calls += 1
            dates = ["2026-12-21", "2026-12-22"] if self.calls == 1 else ["2026-12-17", "2026-12-21", "2026-12-22"]
            result = raw(dates)
            result.loc["2026-12-22", ["Open", "High", "Low", "Close", "Adj Close"]] *= 2
            return result, "USD"
    provider = Fake()
    pacer = dl_fetch.Pacer(s, Sleep=lambda _: None, Clock=lambda: 0)
    result = dl_fetch.fetch_ticker(db, [provider], "ABC", "1d", s, pacer, Force=True, Now=NOW)
    actual = dl_db.load_bars(db, "ABC", "1d")
    assert result.status == "OK", result.message
    assert provider.calls == 2
    assert len(actual) == 4
    assert actual.at["2026-12-18", "source"] == "MANUAL"
    assert actual.at["2026-12-22", "close"] == 200
    assert db.execute("SELECT COUNT(*) FROM bars_archive").fetchone()[0] == 4


def test_gaps_diagnostic_stays_read_only(db, monkeypatch):
    import sys
    bars = frame(["2026-12-21 10:00:00", "2026-12-23 10:00:00"])
    dl_db.replace_bars(db, "AAA", "15m", bars)
    path = db.execute("PRAGMA database_list").fetchone()[2]
    with patch.object(dl_gaps, "find_gaps", return_value=[("AAA", "2026-12-22")]):
        monkeypatch.setattr(sys, "argv", ["dl_gaps.py", "--db", path])
        assert dl_gaps.main() == 0
    assert len(dl_db.load_bars(db, "AAA", "15m")) == 2
