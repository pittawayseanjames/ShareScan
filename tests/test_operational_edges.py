import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import dl_calendar
import dl_ops
import scan_data


def test_lock_excludes_another_process_and_releases(tmp_path):
    lock = tmp_path / 'download.lock'
    code = '''
import sys
from pathlib import Path
from dl_ops import run_lock, LockError
try:
    with run_lock(Path(sys.argv[1])):
        pass
except LockError:
    sys.exit(3)
'''
    with dl_ops.run_lock(lock):
        child = subprocess.run([sys.executable, '-c', code, str(lock)], check=False)
        assert child.returncode == 3
    assert not lock.exists()
    assert subprocess.run([sys.executable, '-c', code, str(lock)], check=False).returncode == 0
    assert not lock.exists()


def test_backup_uses_utc_and_never_overwrites_same_second(tmp_path):
    conn = sqlite3.connect(':memory:')
    try:
        conn.execute('CREATE TABLE t (v)')
        conn.execute('INSERT INTO t VALUES (1)')
        conn.commit()
        now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=2)))
        a = dl_ops.backup_db(conn, tmp_path, Keep=5, Now=now)
        b = dl_ops.backup_db(conn, tmp_path, Keep=5, Now=now)
        assert a.name == 'datalayer_backup_20260102_010405.sqlite'
        assert b != a and a.exists() and b.exists()
    finally:
        conn.close()


def test_history_streams_past_flagged_rows():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE bars(ticker, interval, ts, row_codes, close)')
    conn.executemany('INSERT INTO bars VALUES (?,?,?,?,?)',
                     [('ABC', '1d', f'2026-01-{i:02d}', 'INVALID_OHLC', 1) for i in range(10, 20)] +
                     [('ABC', '1d', '2026-01-01', '', 10), ('ABC', '1d', '2026-01-02', '', 20)])
    rows = scan_data.latest_rows(conn, 'ABC', '2026-02-01', 2, ['close'])
    assert [r['close'] for r in rows] == [20, 10]
    assert scan_data.latest_rows(conn, 'ABC', '2026-02-01', 0, ['close']) == []
    conn.close()


def test_next_ready_skips_holiday_and_weekend(monkeypatch):
    class Calendar:
        def is_session(self, day):
            d = datetime.fromisoformat(day)
            return d.weekday() < 5 and day != '2026-12-25'

    monkeypatch.setattr(dl_calendar, '_calendar', lambda *args: Calendar())
    now = datetime(2026, 12, 24, 22)
    ready, known = dl_calendar.next_ready('XNYS', 21.5, False, now)
    assert ready == datetime(2026, 12, 28, 21, 30) and known


def test_next_ready_fallback_and_24x7(monkeypatch):
    monkeypatch.setattr(dl_calendar, '_calendar', lambda *args: None)
    now = datetime(2026, 12, 24, 22)
    ready, known = dl_calendar.next_ready('XNYS', 21.5, False, now, ['2026-12-25'])
    assert ready == datetime(2026, 12, 28, 21, 30) and not known
    ready, known = dl_calendar.next_ready(None, 21.5, True, now)
    assert ready == datetime(2026, 12, 25, 21, 30) and known


def test_real_exchange_calendars_when_installed():
    import pytest
    pytest.importorskip('exchange_calendars')
    now = datetime(2026, 12, 24, 22)
    for name, hour, expected in [('XNYS', 21.5, '2026-12-28'), ('XLON', 17.0, '2026-12-29')]:
        ready, known = dl_calendar.next_ready(name, hour, False, now)
        assert known and ready.date().isoformat() == expected
