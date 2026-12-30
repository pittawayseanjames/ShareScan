"""Step 5 tests: incremental recalculation against full recalculation. Offline, disposable SQLite."""
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

import dl_calc
import dl_db
import dl_migrate
import dl_params
from test_calc_bars import DAYS, N, prices

TOL = 1e-5


def closes(seed, n=N):
    return [100 + 0.3 * i + 5 * math.sin(i / 6.0 + seed) + seed for i in range(n)]


def full_values(conn, ticker):
    return dl_calc.core_values(conn, ticker, "1d")


def assert_matches_full(conn):
    """Every stored indicator equals a fresh full recalculation (1e-5); non-usable rows are NULL."""
    names = ",".join(f'"{c}"' for c in dl_calc.BARS_COLS)
    for (t,) in conn.execute("SELECT DISTINCT ticker FROM bars WHERE interval='1d'").fetchall():
        want = full_values(conn, t)
        blank = (None,) * len(dl_calc.BARS_COLS)
        for r in conn.execute(f"SELECT ts, {names} FROM bars WHERE ticker=? AND interval='1d'", (t,)).fetchall():
            w = want.get(r[0], blank)
            for c, x, y in zip(dl_calc.BARS_COLS, tuple(r)[1:], w):
                assert (x is None) == (y is None), (t, r[0], c, x, y)
                if x is not None:
                    assert math.isclose(x, y, rel_tol=TOL, abs_tol=TOL), (t, r[0], c, x, y)


def dirty(conn, t):
    return conn.execute("SELECT dirty_from FROM indicator_state WHERE ticker=?", (t,)).fetchone()[0]


@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('BMK','BMK','Benchmark')")
        c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('AAA','BMK','Stock')")
        c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('CCC','BMK','Stock')")
        c.commit()
        dl_db.replace_bars(c, "BMK", "1d", prices(closes=closes(0)))
        dl_db.replace_bars(c, "AAA", "1d", prices(closes=closes(1)))
        dl_db.replace_bars(c, "CCC", "1d", prices(closes=closes(2)))
        dl_migrate.migrate(c, Log=lambda _: None)
        yield c
        c.close()


def settle(conn, **kw):
    return dl_calc.incremental(conn, Log=lambda _: None, **kw)


def test_first_run_calculates_everything_and_matches_full(db):
    assert [t for t, _ in dl_calc.outstanding(db)] == ["AAA", "BMK", "CCC"]
    r = settle(db)
    assert r["tickers"] == 3 and r["rows"] > 0 and not r["failed"]
    assert_matches_full(db)
    assert dl_calc.outstanding(db) == []
    assert settle(db) == {"outstanding": 0, "tickers": 0, "rows": 0, "failed": [], "stored": 0, "market": 0}


def test_clean_tickers_are_not_even_loaded(db, monkeypatch):
    settle(db)
    monkeypatch.setattr(dl_calc, "core_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded")))
    assert settle(db)["tickers"] == 0


def test_dry_run_writes_nothing(db):
    before = db.execute("SELECT COUNT(*) FROM bars WHERE \"RSI14\" IS NOT NULL").fetchone()[0]
    r = settle(db, DryRun=True)
    assert r["rows"] > 0
    assert db.execute("SELECT COUNT(*) FROM bars WHERE \"RSI14\" IS NOT NULL").fetchone()[0] == before == 0
    assert len(dl_calc.outstanding(db)) == 3


def test_new_bars_appended(db):
    settle(db)
    more = list(__import__("pandas").bdate_range(DAYS[-1], periods=8)[1:].strftime("%Y-%m-%d"))
    days = DAYS + more
    dl_db.replace_bars(db, "AAA", "1d", prices(days, closes(1, len(days))))
    assert dirty(db, "AAA") == more[0] and dirty(db, "CCC") == ""
    r = settle(db)
    assert r["tickers"] == 1 and r["rows"] == len(more)
    assert_matches_full(db)


def test_corrected_historical_price_leaves_nothing_stale(db):
    settle(db)
    c = closes(1)
    c[120] *= 1.5
    dl_db.replace_bars(db, "AAA", "1d", prices(closes=c))
    assert dirty(db, "AAA") == DAYS[120]
    settle(db)
    assert_matches_full(db)


def test_deleted_bar(db):
    settle(db)
    f = prices(closes=closes(1)).drop(index=DAYS[200])
    dl_db.replace_bars(db, "AAA", "1d", f)
    assert dirty(db, "AAA") == DAYS[200]
    settle(db)
    assert_matches_full(db)


def test_invalidated_bar_gets_null_and_later_rows_recalculated(db):
    settle(db)
    f = prices(closes=closes(1))
    f.loc[DAYS[150], "row_codes"] = "BAD_PRICE"
    dl_db.replace_bars(db, "AAA", "1d", f)
    settle(db)
    assert db.execute('SELECT "RSI14" FROM bars WHERE ticker=\'AAA\' AND ts=?', (DAYS[150],)).fetchone()[0] is None
    assert_matches_full(db)


def test_full_refresh_with_identical_data_changes_nothing(db):
    settle(db)
    snap = db.execute("SELECT * FROM bars ORDER BY ticker, ts").fetchall()
    dl_db.replace_bars(db, "AAA", "1d", dl_db.load_bars(db, "AAA", "1d"), ArchiveFrom=DAYS[0], Reason="refresh", NowText="x")
    assert dirty(db, "AAA") == "" and dl_calc.outstanding(db) == []
    assert [tuple(r) for r in db.execute("SELECT * FROM bars ORDER BY ticker, ts")] == [tuple(r) for r in snap]


def test_full_refresh_with_all_prices_changed(db):
    settle(db)
    dl_db.replace_bars(db, "AAA", "1d", prices(closes=[x * 0.5 for x in closes(1)]), ArchiveFrom=DAYS[0], Reason="refresh", NowText="x")
    assert dirty(db, "AAA") == DAYS[0]
    settle(db)
    assert_matches_full(db)


def test_benchmark_change_marks_dependents_and_beta_follows(db):
    settle(db)
    c = closes(0)
    c[260] *= 1.2
    dl_db.replace_bars(db, "BMK", "1d", prices(closes=c))
    assert {t: dirty(db, t) for t in ("AAA", "BMK", "CCC")} == {t: DAYS[260] for t in ("AAA", "BMK", "CCC")}
    settle(db)
    assert_matches_full(db)


def test_calc_version_change_recalculates_every_ticker(db, monkeypatch):
    settle(db)
    monkeypatch.setattr(dl_calc, "BARS_CALC_VERSION", dl_calc.BARS_CALC_VERSION + 1)
    assert [t for t, s in dl_calc.outstanding(db)] == ["AAA", "BMK", "CCC"] and all(s == "" for _, s in dl_calc.outstanding(db))
    settle(db)
    assert dl_calc.outstanding(db) == []


def test_parameter_set_or_benchmark_change_is_a_version_change(db):
    settle(db)
    new = dl_params.create_draft(db, "default", CopyFrom=("default", 2))   # saved sets are immutable: a change is a new version
    dl_params.save_set(db, new)
    dl_params.set_default(db, "default", 3)
    assert len(dl_calc.outstanding(db)) == 3
    settle(db)
    db.execute("UPDATE tickers SET benchmark='CCC' WHERE ticker='AAA'")
    db.commit()
    assert [t for t, _ in dl_calc.outstanding(db)] == ["AAA"]


def test_interrupted_run_resumes(db, monkeypatch):
    real = dl_calc.core_values
    def flaky(conn, t, i="1d"):
        if t == "AAA":
            raise RuntimeError("boom")
        return real(conn, t, i)
    monkeypatch.setattr(dl_calc, "core_values", flaky)
    r = settle(db)
    assert r["failed"] == ["AAA"] and r["tickers"] == 2
    assert [t for t, _ in dl_calc.outstanding(db)] == ["AAA"]
    monkeypatch.setattr(dl_calc, "core_values", real)
    settle(db)
    assert dl_calc.outstanding(db) == []
    assert_matches_full(db)


def test_halt_stops_between_tickers(db):
    n = {"k": 0}
    def halt():
        n["k"] += 1
        return n["k"] > 1
    r = dl_calc.incremental(db, Halt=halt, Log=lambda _: None)
    assert r["tickers"] == 1 and len(dl_calc.outstanding(db)) == 2


def test_dirty_moved_during_calculation_is_not_lost(db, monkeypatch):
    settle(db)
    c = closes(1)
    c[100] *= 1.3
    dl_db.replace_bars(db, "AAA", "1d", prices(closes=c))
    real = dl_calc.core_values
    def racing(conn, t, i="1d"):
        out = real(conn, t, i)
        with conn:
            dl_db.mark_indicators_dirty(conn, "AAA", "1d", DAYS[50])
        return out
    monkeypatch.setattr(dl_calc, "core_values", racing)
    dl_calc.write_from(db, "AAA", DAYS[100])
    assert dirty(db, "AAA") == DAYS[50]
    monkeypatch.setattr(dl_calc, "core_values", real)
    settle(db)
    assert_matches_full(db)


def test_only_rows_from_dirty_from_are_written(db):
    settle(db)
    db.execute('UPDATE bars SET "RSI14"=-5 WHERE ticker=\'AAA\' AND ts=?', (DAYS[10],))
    db.execute("UPDATE indicator_state SET dirty_from=? WHERE ticker='AAA'", (DAYS[100],))
    db.commit()
    settle(db)
    assert db.execute('SELECT "RSI14" FROM bars WHERE ticker=\'AAA\' AND ts=?', (DAYS[10],)).fetchone()[0] == -5


@pytest.mark.parametrize("words", [[], ["--incremental"], ["--to-bars"]])
def test_command_line_never_makes_the_old_calc_tables(db, monkeypatch, capsys, words):
    file = db.execute("PRAGMA database_list").fetchone()[2]
    db.commit()
    monkeypatch.setattr("sys.argv", ["dl_calc.py", "--db", file, "--dry-run"] + words)
    dl_calc.main()
    assert "Would change" in capsys.readouterr().out and len(dl_calc.outstanding(db)) == 3
    monkeypatch.setattr("sys.argv", ["dl_calc.py", "--db", file] + words)
    dl_calc.main()
    assert dl_calc.outstanding(db) == []
    assert_matches_full(db)
    assert not {"calc", "calc_state"} & {r[0] for r in db.execute("SELECT name FROM sqlite_master")}


@pytest.mark.parametrize("words", [["--all"], ["--stats"], ["--show", "AAA"]])
def test_removed_options_are_refused(monkeypatch, words):
    monkeypatch.setattr("sys.argv", ["dl_calc.py"] + words)
    with pytest.raises(SystemExit):
        dl_calc.main()


def test_to_bars_marks_state_clean(db):
    dl_calc.write_all(db, Log=lambda _: None)
    assert dl_calc.outstanding(db) == []
    assert_matches_full(db)


def test_other_intervals_never_touch_indicator_state(db):
    settle(db)
    dl_db.replace_bars(db, "AAA", "15m", prices(days=["2026-12-15 10:00:00", "2026-12-15 10:15:00"], closes=[1.0, 2.0]))
    assert db.execute("SELECT COUNT(*) FROM indicator_state WHERE interval NOT IN ('1d','market')").fetchone()[0] == 0
    assert dirty(db, "AAA") == ""


def test_after_download_is_final_step_and_never_raises(db, monkeypatch):
    lines = []
    res = dl_calc.after_download(db, lines.append)
    assert res["tickers"] == 3 and lines[-1].startswith("Indicators: 3 of 3 ticker(s) recalculated")
    assert_matches_full(db)
    lines.clear()
    dl_calc.after_download(db, lines.append)
    assert lines == ["Indicators: up to date"]
    monkeypatch.setattr(dl_calc, "outstanding", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    assert dl_calc.after_download(db, lines.append) is None and lines[-1].startswith("Indicators failed")


def test_after_download_without_migration_is_skipped():
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        dl_db.replace_bars(c, "AAA", "1d", prices(closes=closes(1)))
        lines = []
        assert dl_calc.after_download(c, lines.append) is None and lines[0].startswith("Indicators skipped")
        c.close()


def _run_download(monkeypatch, root, *extra):
    import sys
    import download
    monkeypatch.setattr(sys, "argv", ["download.py", "--root", str(root), "--db", "t.sqlite", "--no-download",
                                      "--no-backup", "--tickers", "AAA", *extra])
    return download.main()


def test_download_run_ends_with_indicator_step(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        dl_db.replace_bars(c, "AAA", "1d", prices(closes=closes(1)))
        dl_migrate.migrate(c, Log=lambda _: None)
        c.close()
        assert _run_download(monkeypatch, path) == 0
        out = capsys.readouterr().out
        assert "Indicators: 1 of 1 ticker(s) recalculated" in out and out.index("Indicators:") < out.index("Housekeeping:")
        c = dl_db.connect(Path(path) / "t.sqlite")
        assert dl_calc.outstanding(c) == []
        c.close()
