"""Offline tests for the Step 2 migration. Disposable SQLite databases only."""
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dl_calc
import dl_db
import dl_indicators as ind
import dl_migrate as mg

BASE = ["ticker", "interval", "ts"] + dl_db.BAR_COLUMNS
OTHER = ["bars_archive", "validation_state", "tickers", "settings", "issues", "fetch_log", "calc", "calc_state"]


def frame(days, start=100.0, codes=""):
    a = dl_db.empty_bars()
    for i, d in enumerate(days):
        a.loc[d, dl_db.BAR_COLUMNS] = np.nan
        v = start + i
        for c in ("open_raw", "open", "close_raw", "close", "adj_close_raw", "adj_close"):
            a.at[d, c] = v
        for c in ("high_raw", "high"):
            a.at[d, c] = v * 1.01
        for c in ("low_raw", "low"):
            a.at[d, c] = v * 0.99
        a.at[d, "dividends_raw"] = a.at[d, "dividends"] = 0.0
        a.at[d, "volume"] = 1000.0
        a.at[d, "stock_splits"] = 0.0
        a.at[d, "source"] = "YAHOO"
        a.at[d, "row_codes"] = codes
        a.at[d, "price_unit"] = "USD"
        a.at[d, "downloaded_utc"] = "2026-12-24 22:00:00"
        a.at[d, "retry_after_utc"] = ""
        a.at[d, "repair_attempts"] = 0
    return a[dl_db.BAR_COLUMNS].sort_index()


@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as p:
        c = dl_db.connect(Path(p) / "t.sqlite")
        days = ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
        dl_db.replace_bars(c, "AAA", "1d", frame(days))
        dl_db.replace_bars(c, "BBB", "1d", frame(days, 50.0, codes="MANUAL"))
        dl_db.replace_bars(c, "AAA", "15m", frame(["2026-12-18 09:00:00", "2026-12-18 09:15:00"]))
        dl_db.mark_dirty(c, "AAA", "1d", "2026-12-16")
        c.execute("INSERT INTO bars_archive (ticker,interval,ts,replaced_utc,reason) VALUES ('AAA','1d','2026-12-01','x','y')")
        c.execute("INSERT OR IGNORE INTO tickers (ticker,name,benchmark) VALUES ('AAA','Alpha','BBB')")
        c.execute("CREATE TABLE calc (ticker TEXT, interval TEXT, ts TEXT, Ret1 REAL, PRIMARY KEY (ticker, interval, ts))")
        c.execute("CREATE TABLE calc_state (ticker TEXT, interval TEXT, sig TEXT, PRIMARY KEY (ticker, interval))")
        c.execute("INSERT INTO calc (ticker,interval,ts,Ret1) VALUES ('AAA','1d','2026-12-16',0.01)")
        c.execute("INSERT INTO calc_state VALUES ('AAA','1d','sig')")
        c.commit()
        yield c
        c.close()


def snapshot(c):
    out = {"bars": c.execute("SELECT " + ",".join(BASE) + " FROM bars ORDER BY ticker,interval,ts").fetchall()}
    for t in OTHER:
        out[t] = [tuple(r) for r in c.execute(f"SELECT * FROM {t} ORDER BY 1,2")]
    return {k: [tuple(r) for r in v] for k, v in out.items()}


def test_adds_catalogue_columns_and_keeps_table_shape(db):
    mg.migrate(db, Log=lambda _: None)
    cols = mg.table_columns(db, "bars")
    for c in ind.ALL_COLUMNS:
        assert cols[c.lower()][1] == "REAL"
    sql = db.execute("SELECT sql FROM sqlite_master WHERE name='bars'").fetchone()[0]
    assert "WITHOUT ROWID" in sql
    pk = [r[1] for r in db.execute("PRAGMA table_info(bars)") if r[5]]
    assert pk == ["ticker", "interval", "ts"]
    assert not any(db.execute(f'SELECT 1 FROM bars WHERE "{c}" IS NOT NULL LIMIT 1').fetchone() for c in ind.ALL_COLUMNS)


def test_existing_data_unchanged(db):
    before = snapshot(db)
    mg.migrate(db, Log=lambda _: None)
    after = snapshot(db)
    assert after == before
    assert db.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 10


def test_repeat_is_idempotent(db):
    first = mg.migrate(db, Log=lambda _: None)
    state = [tuple(r) for r in db.execute("SELECT * FROM indicator_state ORDER BY 1,2")]
    db.execute("UPDATE indicator_state SET dirty_from='', last_calculated_ts='2026-12-18', calc_version='v' WHERE ticker='AAA'")
    db.commit()
    second = mg.migrate(db, Log=lambda _: None)
    assert first["columns_added"] == len(ind.ALL_COLUMNS) and second["columns_added"] == 0
    assert second["state_rows_seeded"] == 0 and second["parameters_seeded"] == 0 and second["tables_created"] == []
    assert db.execute("SELECT COUNT(*) FROM schema_migrations WHERE id=?", (mg.MIGRATION_ID,)).fetchone()[0] == 1
    kept = db.execute("SELECT dirty_from, last_calculated_ts, calc_version FROM indicator_state WHERE ticker='AAA'").fetchone()
    assert tuple(kept) == ("", "2026-12-18", "v")
    assert len(state) == 2


def test_failure_rolls_everything_back(db, monkeypatch):
    before = snapshot(db)
    cols_before = set(mg.table_columns(db, "bars"))
    monkeypatch.setattr(mg, "_seed_parameters", lambda c: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        mg.migrate(db, Log=lambda _: None)
    assert not db.in_transaction
    assert set(mg.table_columns(db, "bars")) == cols_before
    assert not set(mg.NEW_TABLES) & mg.table_names(db)
    assert snapshot(db) == before
    monkeypatch.undo()
    assert mg.migrate(db, Log=lambda _: None)["columns_added"] == len(ind.ALL_COLUMNS)


def test_restarts_after_partial_state(db):
    db.execute('ALTER TABLE bars ADD COLUMN "SMA50" REAL')
    db.execute('ALTER TABLE bars ADD COLUMN "Ret1" REAL')
    db.commit()
    out = mg.migrate(db, Log=lambda _: None)
    assert out["columns_added"] == len(ind.ALL_COLUMNS) - 2


def test_refuses_conflicting_column_type(db):
    db.execute('ALTER TABLE bars ADD COLUMN "SMA50" TEXT')
    db.commit()
    with pytest.raises(mg.MigrationError):
        mg.migrate(db, Log=lambda _: None)
    assert "schema_migrations" not in mg.table_names(db)


def test_plan_is_read_only(db):
    before = snapshot(db)
    p = mg.plan(db)
    assert len(p["columns_to_add"]) == len(ind.ALL_COLUMNS) and not p["already_applied"]
    assert snapshot(db) == before and "indicator_state" not in mg.table_names(db)


def test_default_parameters_match_dl_calc_and_nothing_else(db):
    mg.migrate(db, Log=lambda _: None)
    got = {r[0]: (r[1], r[2]) for r in db.execute(
        "SELECT p.name, p.value, p.value_type FROM scan_parameters p JOIN parameter_sets s ON s.id = p.set_id "
        "WHERE s.name='default' AND s.version=1")}
    want = {
        "sma_short_window": dl_calc.TREND[0], "sma_long_window": dl_calc.TREND[1],
        "mom_window_1": dl_calc.MOM[0], "mom_window_2": dl_calc.MOM[1], "mom_window_3": dl_calc.MOM[2],
        "vol_window_1": dl_calc.VOL[0], "vol_window_2": dl_calc.VOL[1], "atr_period": dl_calc.ATR,
        "range_window": dl_calc.RANGE, "beta_min_periods": dl_calc.RANGE // 2, "low_knife_window": dl_calc.KNIFE,
        "days_per_year": dl_calc.DAYS_PER_YEAR, "bench_tolerance_days": dl_calc.BENCH_TOLERANCE_DAYS,
        "benchmark_category": dl_calc.BENCH_CATEGORY,
    }
    assert {k: v[0] for k, v in got.items()} == {k: str(v) for k, v in want.items()}
    assert db.execute("SELECT COUNT(*) FROM parameter_sets WHERE is_default=1").fetchone()[0] == 1
    assert tuple(db.execute("SELECT name, version FROM parameter_sets WHERE is_default=1").fetchone()) == ("default", 2)


def test_state_seeded_for_daily_tickers_only(db):
    mg.migrate(db, Log=lambda _: None)
    rows = {tuple(r)[:3] for r in db.execute("SELECT ticker, interval, dirty_from FROM indicator_state")}
    assert rows == {("AAA", "1d", "2026-12-15"), ("BBB", "1d", "2026-12-15")}


def test_rewrite_of_identical_bars_keeps_indicators_and_prices(db):
    mg.migrate(db, Log=lambda _: None)
    db.execute('UPDATE bars SET "SMA50"=1.5 WHERE ticker=\'AAA\' AND interval=\'1d\'')
    db.execute("UPDATE indicator_state SET dirty_from=''")
    db.commit()
    old = dl_db.load_bars(db, "AAA", "1d")
    dl_db.replace_bars(db, "AAA", "1d", old, ArchiveFrom="2026-12-17", Reason="t", NowText="2026-12-24 22:00:00")
    assert db.execute('SELECT COUNT(*) FROM bars WHERE ticker=\'AAA\' AND interval=\'1d\' AND "SMA50" IS NOT NULL').fetchone()[0] == 4
    assert db.execute("SELECT dirty_from FROM indicator_state WHERE ticker='AAA'").fetchone()[0] == ""
    pd.testing.assert_frame_equal(dl_db.load_bars(db, "AAA", "1d"), old)
    assert db.execute("SELECT COUNT(*) FROM bars_archive WHERE reason='t'").fetchone()[0] == 2


def test_changed_bar_resets_indicators_from_that_bar_and_marks_dirty(db):
    mg.migrate(db, Log=lambda _: None)
    db.execute('UPDATE bars SET "SMA50"=1.5 WHERE ticker=\'AAA\' AND interval=\'1d\'')
    db.execute("UPDATE indicator_state SET dirty_from=''")
    db.commit()
    new = dl_db.load_bars(db, "AAA", "1d")
    new.loc["2026-12-17", "close"] = 123.0
    dl_db.replace_bars(db, "AAA", "1d", new)
    got = {r[0]: r[1] for r in db.execute('SELECT ts, "SMA50" FROM bars WHERE ticker=\'AAA\' AND interval=\'1d\'')}
    assert got == {"2026-12-15": 1.5, "2026-12-16": 1.5, "2026-12-17": None, "2026-12-18": None}
    assert db.execute("SELECT dirty_from FROM indicator_state WHERE ticker='AAA'").fetchone()[0] == "2026-12-17"


def test_drop_legacy_is_explicit_and_leaves_bars(db):
    with pytest.raises(mg.MigrationError):
        mg.drop_legacy_calc(db, Confirm=True, Log=lambda _: None)
    mg.migrate(db, Log=lambda _: None)
    assert mg.plan(db)["legacy_present"] == ["calc", "calc_state"]
    with pytest.raises(mg.MigrationError):
        mg.drop_legacy_calc(db, Log=lambda _: None)
    before = db.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    mg.drop_legacy_calc(db, Confirm=True, Log=lambda _: None)
    tables = mg.table_names(db)
    assert "calc" not in tables and "calc_state" not in tables and "indicator_state" in tables
    assert db.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == before
    mg.drop_legacy_calc(db, Confirm=True, Log=lambda _: None)
