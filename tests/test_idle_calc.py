"""Step 6 tests: indicator calculation in the downloader's request waits. Offline; the network side is stubbed."""
import pytest

import dl_calc
import dl_db
import dl_fetch
from test_incremental import assert_matches_full, db, dirty  # noqa: F401  (db is a fixture)

TICKERS = ["AAA", "BMK", "CCC"]
PRICE_SQL = "SELECT ticker, ts, " + ",".join(dl_db.PRICE_COLS) + ", volume, row_codes FROM bars ORDER BY ticker, ts"


def run(db, monkeypatch, pending=()):
    sleeps, calls = [], []
    def fake_fetch(Conn, Providers, Ticker, Interval, S, Pacer_, **kw):
        calls.append(Ticker)
        Pacer_.next = Pacer_.clock() + 5.0
        Pacer_.wait()
        return dl_fetch.FetchResult(Ticker, Interval, "OK")
    monkeypatch.setattr(dl_fetch, "fetch_ticker", fake_fetch)
    monkeypatch.setattr(dl_fetch, "missing_sessions_pass", lambda *a, **k: [])
    monkeypatch.setattr(dl_fetch, "repair_due_pairs", lambda *a, **k: [])
    monkeypatch.setattr(dl_fetch, "pending_jobs", lambda *a, **k: list(pending))
    monkeypatch.setattr(dl_fetch, "needs_job", lambda *a, **k: False)
    s = dl_db.load_settings(db)
    out = dl_fetch._download_all(db, [type("P", (), {"name": "YAHOO"})()], TICKERS, ["1d"], s, Force=True,
                                 Log=lambda *a, **k: None, Sleep=sleeps.append)
    return out, sleeps, calls


def test_indicators_are_calculated_in_the_waits(db, monkeypatch):
    (_, stats), sleeps, calls = run(db, monkeypatch)
    assert stats["calc_units"] == 3 and stats["calc_errors"] == 0 and stats["calc_max_s"] > 0
    assert dl_calc.outstanding(db) == [] and all(dirty(db, t) == "" for t in TICKERS)
    assert_matches_full(db)
    assert calls == TICKERS and len(sleeps) == 3   # no extra requests, one pacing sleep per wait, none added


def test_failed_calculation_is_isolated_and_prices_are_untouched(db, monkeypatch):
    before = [tuple(r) for r in db.execute(PRICE_SQL)]
    real = dl_calc.write_from
    def flaky(conn, t, *a, **k):
        if t == "AAA":
            raise RuntimeError("boom")
        return real(conn, t, *a, **k)
    monkeypatch.setattr(dl_calc, "write_from", flaky)
    (_, stats), _, _ = run(db, monkeypatch)
    assert stats["calc_units"] == 2 and stats["calc_errors"] == 1
    assert [t for t, _ in dl_calc.outstanding(db)] == ["AAA"]
    assert db.execute("SELECT COUNT(*) FROM issues WHERE rule='INDICATOR_CALC_FAILED' AND ticker='AAA'").fetchone()[0] == 1
    assert [tuple(r) for r in db.execute(PRICE_SQL)] == before


def test_failing_ticker_is_not_retried_in_the_same_run(db, monkeypatch):
    n = {"AAA": 0}
    real = dl_calc.write_from
    def flaky(conn, t, *a, **k):
        if t == "AAA":
            n["AAA"] += 1
            raise RuntimeError("boom")
        return real(conn, t, *a, **k)
    monkeypatch.setattr(dl_calc, "write_from", flaky)
    run(db, monkeypatch)
    assert n["AAA"] == 1


def test_validation_and_calc_take_turns(db, monkeypatch):
    order = []
    monkeypatch.setattr(dl_fetch, "run_validation_job",
                        lambda *a, **k: order.append("validation") or type("R", (), {"full": False, "seconds": 0.0, "flagged": False})())
    real = dl_calc.write_from
    monkeypatch.setattr(dl_calc, "write_from", lambda *a, **k: order.append("calc") or real(*a, **k))
    run(db, monkeypatch, pending=[("AAA", "1d"), ("CCC", "1d")])
    assert order[:4] == ["validation", "calc", "validation", "calc"] and order.count("calc") == 3


def test_version_changes_wait_for_the_final_pass(db, monkeypatch):
    dl_calc.incremental(db, Log=lambda _: None)
    monkeypatch.setattr(dl_calc, "BARS_CALC_VERSION", dl_calc.BARS_CALC_VERSION + 1)
    (_, stats), _, _ = run(db, monkeypatch)
    assert stats["calc_units"] == 0
    dl_calc.after_download(db, lambda _: None)
    assert dl_calc.outstanding(db) == []


def test_progress_line_shows_api_and_idle_time():
    import dl_ops
    assert dl_ops.progress_line(290, 418, "FGEN.L", "YAHOO", 0.3, 129.1, Api=0.04, Idle=0.0, Sleep=0.0) == \
        "290/418 FGEN.L, YAHOO, API: 0.0s, Idle Work: 0.0s, Sleep: 0.0s, Tick: 0.3 s, Est. Left: 57s"
    assert "Tick Time: 0.3 s" in dl_ops.progress_line(1, 2, "A", "YAHOO", 0.3, 1.0)


def test_progress_line_shows_idle_work_and_db_time():
    import dl_ops
    assert dl_ops.progress_line(98, 100, "BBY.L", "YAHOO", 0.6, 60.0, Api=0.2, Idle=0.2, Sleep=0.1, Db=0.1) == \
        "98/100 BBY.L, YAHOO, API: 0.2s, Idle Work: 0.2s, Sleep: 0.1s, DB: 0.1s, Tick: 0.6 s, Est. Left: 1s"
