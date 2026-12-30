"""Step 8 tests: end-to-end offline regression for Delivery 1.
Chains migrate -> calculate -> incremental -> parameters -> idle hook -> final pass on disposable databases.
No network (sockets are blocked) and the real datalayer.sqlite can never be opened (sqlite3.connect is guarded)."""
import socket
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import pytest

import dl_calc
import dl_db
import dl_migrate as mg
import dl_params as dp
from test_calc_bars import DAYS, prices
from test_idle_calc import TICKERS, run
from test_idle_calc import db as idle_db  # noqa: F401  (fixture)
from test_incremental import assert_matches_full, closes, dirty, settle
from test_params import make_default

PRICE_SQL = ("SELECT ticker, interval, ts, " + ",".join(dl_db.BAR_COLUMNS)
             + " FROM bars WHERE ticker=? ORDER BY interval, ts")
IND_SQL = "SELECT ticker, ts, " + ",".join(f'"{c}"' for c in dl_calc.BARS_COLS) + " FROM bars ORDER BY ticker, ts"


@pytest.fixture(autouse=True)
def offline_and_disposable(monkeypatch):
    def no_net(*a, **k):
        raise AssertionError("network access attempted in an offline test")
    for name in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, no_net)
    real = sqlite3.connect
    def guarded(database, *a, **k):
        assert not str(database).endswith("datalayer.sqlite"), f"real database opened: {database}"
        return real(database, *a, **k)
    monkeypatch.setattr(sqlite3, "connect", guarded)


@pytest.fixture
def fresh():
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        for t, b, cat in (("BMK", "BMK", "Benchmark"), ("AAA", "BMK", "Stock"), ("CCC", "BMK", "Stock")):
            c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES (?,?,?)", (t, b, cat))
        c.commit()
        dl_db.replace_bars(c, "BMK", "1d", prices(closes=closes(0)))
        dl_db.replace_bars(c, "AAA", "1d", prices(closes=closes(1)))
        dl_db.replace_bars(c, "CCC", "1d", prices(closes=closes(2)))
        yield c
        c.close()


def rows(c, sql, *a):
    return [tuple(r) for r in c.execute(sql, a)]


def snap(c, t):
    return rows(c, PRICE_SQL, t)


def validation(c):
    return rows(c, "SELECT * FROM validation_state WHERE ticker IN ('BMK','CCC') ORDER BY 1,2")


def test_network_and_real_database_are_blocked(tmp_path):
    with pytest.raises(AssertionError, match="network"):
        socket.socket()
    with pytest.raises(AssertionError, match="real database"):
        sqlite3.connect(tmp_path / "datalayer.sqlite")


def test_full_lifecycle_from_a_fresh_database(fresh, monkeypatch):
    c = fresh
    cc0, bm0 = snap(c, "CCC"), snap(c, "BMK")
    v0 = validation(c)

    # migrate to the Step 6 state (default v1 only), then calculate everything
    with monkeypatch.context() as m:
        m.setattr(dp, "migrate_step7", lambda conn: {})
        mg.migrate(c, Log=lambda _: None)
    assert dl_calc.parameter_set_label(c) == "default v1"
    assert {t for t, _ in dl_calc.outstanding(c)} == {"AAA", "BMK", "CCC"}
    assert settle(c)["failed"] == []
    assert dl_calc.outstanding(c) == [] and all(dirty(c, t) == "" for t in ("AAA", "BMK", "CCC"))
    assert_matches_full(c)
    assert snap(c, "CCC") == cc0 and snap(c, "BMK") == bm0 and validation(c) == v0

    # new bars arrive
    more = list(pd.bdate_range(DAYS[-1], periods=8)[1:].strftime("%Y-%m-%d"))
    days = DAYS + more
    dl_db.replace_bars(c, "AAA", "1d", prices(days, closes(1, len(days))))
    assert dirty(c, "AAA") == more[0] and dirty(c, "CCC") == ""
    assert settle(c)["rows"] == len(more)
    assert_matches_full(c)

    # a historical price is corrected; every later row is recalculated, nothing stale survives
    cl = closes(1, len(days))
    cl[120] *= 1.5
    before_other = [r for r in snap(c, "AAA") if r[2] != days[120]]
    dl_db.replace_bars(c, "AAA", "1d", prices(days, cl))
    assert dirty(c, "AAA") == days[120]
    settle(c)
    assert_matches_full(c)
    assert [r for r in snap(c, "AAA") if r[2] != days[120]] == before_other
    assert snap(c, "CCC") == cc0 and snap(c, "BMK") == bm0

    # a bar is deleted and another is invalidated
    f = prices(days, cl).drop(index=days[200])
    f.loc[days[150], "row_codes"] = "BAD_PRICE"
    dl_db.replace_bars(c, "AAA", "1d", f)
    assert dirty(c, "AAA") == days[150]
    settle(c)
    assert_matches_full(c)
    assert c.execute('SELECT "RSI14" FROM bars WHERE ticker=\'AAA\' AND ts=?', (days[150],)).fetchone()[0] is None
    assert c.execute("SELECT COUNT(*) FROM bars WHERE ticker='AAA' AND ts=?", (days[200],)).fetchone()[0] == 0

    # an interrupted run leaves the work dirty and prices intact; the next run finishes it
    cl2 = list(cl)
    cl2[60] *= 0.8
    dl_db.replace_bars(c, "AAA", "1d", prices(days, cl2).drop(index=days[200]))
    prices_now = snap(c, "AAA")
    real = dl_calc.core_values
    def flaky(conn, t, i="1d", P=None):
        if t == "AAA":
            raise RuntimeError("boom")
        return real(conn, t, i, P)
    with monkeypatch.context() as m:
        m.setattr(dl_calc, "core_values", flaky)
        res = settle(c)
        assert res["failed"] == ["AAA"] and [t for t, _ in dl_calc.outstanding(c)] == ["AAA"]
        assert snap(c, "AAA") == prices_now
    settle(c)
    assert dl_calc.outstanding(c) == []
    assert_matches_full(c)

    # Step 7 migration: v2 becomes the default, one recalculation, identical numbers, prices untouched
    ind_before, a_before = rows(c, IND_SQL), snap(c, "AAA")
    out = mg.migrate(c, Log=lambda _: None)
    assert out["step7"]["v2_default"] is True and dl_calc.parameter_set_label(c) == "default v2"
    assert {t for t, _ in dl_calc.outstanding(c)} == {"AAA", "BMK", "CCC"}
    settle(c)
    assert rows(c, IND_SQL) == ind_before and snap(c, "AAA") == a_before and snap(c, "CCC") == cc0
    assert validation(c) == v0
    assert dl_calc.outstanding(c) == []


def test_parameter_set_changes_through_the_whole_chain(fresh):
    c = fresh
    mg.migrate(c, Log=lambda _: None)
    settle(c)
    assert_matches_full(c)
    good = rows(c, IND_SQL)
    prices_all = {t: snap(c, t) for t in ("AAA", "BMK", "CCC")}

    # a set whose window differs from the fixed column is refused; nothing is written, prices untouched
    make_default(c, atr_period=10)
    assert dl_calc.parameter_set_label(c) == "default v3"
    logs = []
    assert dl_calc.after_download(c, logs.append) is None
    assert any("ParameterMismatch" in m for m in logs)
    assert rows(c, IND_SQL) == good
    assert {t: snap(c, t) for t in prices_all} == prices_all
    with pytest.raises(dp.ParameterMismatch):
        dl_calc.core_values(c, "AAA")

    # a corrected set with a changed free value is accepted and recalculated; windows and prices are unchanged
    make_default(c, atr_period=14, days_per_year=260)
    assert dl_calc.active_params(c)["days_per_year"] == 260
    res = dl_calc.after_download(c, lambda _: None)
    assert res["failed"] == [] and dl_calc.outstanding(c) == []
    assert_matches_full(c)
    assert {t: snap(c, t) for t in prices_all} == prices_all
    new = rows(c, IND_SQL)
    names = ["ticker", "ts"] + list(dl_calc.BARS_COLS)
    vol, sma = names.index("Vol20"), names.index("SMA50")
    assert [r[sma] for r in new] == [r[sma] for r in good]
    assert any(a[vol] != b[vol] for a, b in zip(new, good) if a[vol] is not None)

    # a saved version stays immutable
    with pytest.raises(sqlite3.DatabaseError):
        c.execute("UPDATE scan_parameters SET value='5' WHERE name='sma_short_window' AND set_id="
                  "(SELECT id FROM parameter_sets WHERE name='default' AND version=1)")


def test_idle_hook_then_final_pass_matches_full_calculation(idle_db, monkeypatch):
    c = idle_db
    settle(c)
    cl = closes(1)
    cl[100] *= 1.4
    dl_db.replace_bars(c, "AAA", "1d", prices(closes=cl))
    assert dirty(c, "AAA") == DAYS[100]
    before = {t: snap(c, t) for t in TICKERS}
    before["AAA"] = [r for r in before["AAA"] if r[2] != DAYS[100]]
    (_, stats), sleeps, calls = run(c, monkeypatch)
    assert sorted(calls) == sorted(TICKERS)  # one fetch per ticker: idle work adds no requests
    assert stats["calc_units"] == 1 and stats["calc_errors"] == 0
    assert all(s <= 5.0 + 1e-6 for s in sleeps)  # no wait is longer than the configured gap
    res = dl_calc.after_download(c, lambda _: None)
    assert res is not None and res["failed"] == [] and dl_calc.outstanding(c) == []
    assert_matches_full(c)
    for t in TICKERS:
        now = snap(c, t)
        if t == "AAA":
            now = [r for r in now if r[2] != DAYS[100]]
        assert now == before[t]


def test_idle_hook_with_a_refused_parameter_set_keeps_prices_and_the_download_going(idle_db, monkeypatch):
    c = idle_db
    settle(c)
    cl = closes(1)
    cl[100] *= 1.4
    dl_db.replace_bars(c, "AAA", "1d", prices(closes=cl))  # AAA is dirty, so idle work is attempted
    make_default(c, bb_window=30)
    before, ind = {t: snap(c, t) for t in TICKERS}, rows(c, IND_SQL)
    (_, stats), sleeps, calls = run(c, monkeypatch)
    assert sorted(calls) == sorted(TICKERS)  # the download itself is unaffected
    assert stats["calc_units"] == 0 and stats["calc_errors"] == 1  # refused once, not once per wait
    assert rows(c, "SELECT ticker, rule, detail FROM issues WHERE rule='INDICATOR_CALC_FAILED'")[0][:2] == ("(all)", "INDICATOR_CALC_FAILED")
    assert "ParameterMismatch" in rows(c, "SELECT detail FROM issues WHERE rule='INDICATOR_CALC_FAILED'")[0][0]
    assert {t: snap(c, t) for t in TICKERS} == before and rows(c, IND_SQL) == ind
    logs = []
    assert dl_calc.after_download(c, logs.append) is None
    assert any("Indicators failed: ParameterMismatch" in m for m in logs)
    assert {t: snap(c, t) for t in TICKERS} == before and rows(c, IND_SQL) == ind
