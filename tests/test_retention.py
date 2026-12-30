from contextlib import closing
from datetime import datetime, timezone
import sqlite3

import pytest

import dl_db
import dl_retention
from dl_fetch import Pacer, idle_quota

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def conn(tmp_path):
    with closing(dl_db.connect(tmp_path / "test.sqlite")) as db:
        yield db


def setting(db, name, value):
    with db:
        db.execute("UPDATE settings SET value=? WHERE name=?", (str(value), name))


def test_zero_and_backfill_do_not_purge(conn):
    conn.execute("INSERT INTO bars(ticker,interval,ts) VALUES ('A','1d','1980-01-01')")
    conn.commit()
    assert dl_retention.apply(conn, NOW) == []
    dl_db.extend_daily_history(conn, 20000)
    assert dl_db.load_settings(conn).i("max_history_1d") == 0
    assert conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 1


def test_preview_clamp_and_purge(conn):
    setting(conn, "full_days_1d", 100)
    setting(conn, "max_history_1d", 50)
    with conn:
        conn.executemany("INSERT INTO bars(ticker,interval,ts) VALUES (?,?,?)",
                         [("A", "1d", "1980-01-01"), ("A", "1d", "2025-12-01"),
                          ("A", "15m", "1980-01-01 12:00:00")])
    p = dl_retention.plan(conn, NOW)
    assert p[0]["limit"] == 200 and p[0]["rows"] == 1
    assert dl_db.load_settings(conn).i("max_history_1d") == 50
    dl_retention.apply(conn, NOW)
    assert dl_db.load_settings(conn).i("max_history_1d") == 200
    assert [tuple(r) for r in conn.execute("SELECT interval,ts FROM bars ORDER BY interval")] == [
        ("15m", "1980-01-01 12:00:00"), ("1d", "2025-12-01")]
    assert conn.execute("SELECT dirty_from FROM validation_state WHERE ticker='A'").fetchone()[0] == "2025-12-01"


def test_invalid_settings_do_not_delete(conn):
    setting(conn, "max_history_1d", 10)
    setting(conn, "max_history_15m", -1)
    with conn:
        conn.execute("INSERT INTO bars(ticker,interval,ts) VALUES ('A','1d','1980-01-01')")
    with pytest.raises(ValueError):
        dl_retention.apply(conn, NOW)
    assert conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 1


def test_interval_delay(conn):
    setting(conn, "request_delay_1d", 1.5)
    setting(conn, "request_delay_15m", 0.2)
    p = Pacer(dl_db.load_settings(conn), Sleep=lambda _: None, Clock=lambda: 100.0)
    p.finished(False, Interval="1d")
    assert p.next == pytest.approx(101.5)
    p.finished(False, Interval="15m")
    assert p.next == pytest.approx(100.2)


def test_idle_quota():
    assert idle_quota(1875, 1472) == 2
    assert idle_quota(1069, 1069) == 1
    assert idle_quota(0, 0) == 0


def test_legacy_delays_migrate(tmp_path):
    path = tmp_path / "old.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE settings(name TEXT PRIMARY KEY,value TEXT NOT NULL,note TEXT NOT NULL DEFAULT '')")
        db.executemany("INSERT INTO settings(name,value) VALUES (?,?)",
                       [("request_delay_s", "0.5"), ("request_delay_usd_s", "1.5")])
        db.commit()
    with closing(dl_db.connect(path)) as db:
        settings = dl_db.load_settings(db)
        assert settings.f("request_delay_1d") == 1.5
        assert settings.f("request_delay_15m") == 1.5
        assert db.execute("SELECT 1 FROM settings WHERE name='request_delay_usd_s'").fetchone() is None
