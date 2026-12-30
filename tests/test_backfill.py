"""Offline tests for daily backfill planning and protected merges."""
from datetime import datetime, timezone
from types import SimpleNamespace

import dl_db
import dl_fetch
from test_downloader_regressions import db, frame

NOW = datetime(2026, 12, 24, 22, tzinfo=timezone.utc)


def test_fresh_ticker_is_due_for_backfill(db):
    dl_db.replace_bars(db, 'ABC', '1d', frame(['2026-12-22', '2026-12-23', '2026-12-24']))
    settings = dl_db.load_settings(db)
    assert dl_fetch.backfill_target('1d', 30, NOW) == '2026-11-24'
    assert dl_fetch.backfill_target('15m', 30, NOW) is None
    assert dl_fetch.due_tickers(db, ['ABC'], '1d', settings, NOW, BackfillDays=30) == ['ABC']
    assert dl_fetch.due_tickers(db, ['ABC'], '1d', settings, NOW, BackfillDays=1) == []


def test_backfill_preserves_locked_and_kept_rows():
    codes = ['MANUAL', 'MANUAL_EXCLUDED', 'REPAIR_FAILED', 'NULL_15M', 'GAP_ACCEPTED',
             'UNIT_ERROR', 'QUARANTINED', '']
    dates = [f'2026-12-{n:02d}' for n in range(1, 9)]
    old = frame(dates)
    old['row_codes'] = codes
    new = frame(dates + ['2026-11-30'])
    new['close'] *= 2
    merged = dl_fetch.merge_new(old, new, None, PreserveKept=True)
    for ts in dates[:-1]:
        assert merged.at[ts, 'close'] == old.at[ts, 'close']
        assert merged.at[ts, 'row_codes'] == old.at[ts, 'row_codes']
    assert merged.at[dates[-1], 'close'] == new.at[dates[-1], 'close']
    assert '2026-11-30' in merged.index


def test_fallback_history_limits():
    compact = SimpleNamespace(max_history_rows=100)
    short = SimpleNamespace(max_age_days=30)
    assert dl_fetch._too_old(compact, '2026-01-01', NOW)
    assert not dl_fetch._too_old(compact, '2026-12-01', NOW)
    assert dl_fetch._too_old(short, '2026-11-01', NOW)
    assert not dl_fetch._too_old(short, '2026-12-01', NOW)


def test_backfill_extends_only_daily_settings(db):
    original = dl_db.load_settings(db)
    assert original.i('full_days_15m') == 60
    assert original.i('max_history_15m') == 0
    assert original.i('max_history_1d') == 0
    with db:
        db.execute("UPDATE settings SET value='1826' WHERE name='max_history_15m'")
        db.execute("UPDATE settings SET value='3653' WHERE name='max_history_1d'")
    assert dl_db.extend_daily_history(db, 3000) == ['full_days_1d: 2922 -> 3000']
    assert dl_db.extend_daily_history(db, 4000) == [
        'full_days_1d: 3000 -> 4000', 'max_history_1d: 3653 -> 4100']
    assert dl_db.extend_daily_history(db, 100) == []
    settings = dl_db.load_settings(db)
    assert settings.i('full_days_15m') == 60
    assert settings.i('max_history_15m') == 1826


def test_daily_settings_update_rolls_back_on_invalid_limit(db):
    import pytest
    with db:
        db.execute("UPDATE settings SET value='bad' WHERE name='max_history_1d'")
    with pytest.raises(ValueError, match='max_history_1d'):
        dl_db.extend_daily_history(db, 4000)
    assert dl_db.load_settings(db).i('full_days_1d') == 2922


def test_backfill_requests_older_rows_and_marks_dirty(db, monkeypatch):
    from test_downloader_regressions import raw
    dl_db.replace_bars(db, 'ABC', '1d', frame(['2026-12-22', '2026-12-23']))
    settings = dl_db.load_settings(db)
    starts = []

    def request(provider, pacer, ticker, interval, settings, Start=None, **kwargs):
        starts.append(Start)
        return raw(['2026-12-01', '2026-12-22']), 'USD', ''

    monkeypatch.setattr(dl_fetch, '_call', request)
    monkeypatch.setattr(dl_fetch, 'check_overlap', lambda *args: 'ok')
    result = dl_fetch.fetch_ticker(db, [SimpleNamespace(name='YAHOO')], 'ABC', '1d', settings,
                                   dl_fetch.Pacer(settings), Now=NOW, BackfillDays=30)
    assert starts == ['2026-11-24']
    assert result.status == 'OK'
    assert '2026-12-01' in dl_db.load_bars(db, 'ABC', '1d').index
    assert dl_db.get_state(db, 'ABC', '1d')['dirty_from'] <= '2026-12-01'


def test_backfill_keeps_new_validation_flags_on_protected_and_adjacent_rows(db, monkeypatch):
    from test_downloader_regressions import raw
    old = frame(['2026-12-22', '2026-12-23', '2026-12-24'])
    old.at['2026-12-22', 'row_codes'] = 'GAP_ACCEPTED'
    old.loc[['2026-12-22', '2026-12-23'], 'high'] = 1.0
    dl_db.replace_bars(db, 'ABC', '1d', old)
    settings = dl_db.load_settings(db)
    monkeypatch.setattr(dl_fetch, '_call', lambda *a, **k: (raw(['2026-12-21']), 'USD', ''))
    monkeypatch.setattr(dl_fetch, 'check_overlap', lambda *a: 'ok')
    dl_fetch.fetch_ticker(db, [SimpleNamespace(name='YAHOO')], 'ABC', '1d', settings,
                          dl_fetch.Pacer(settings), Now=NOW, BackfillDays=30)
    stored = dl_db.load_bars(db, 'ABC', '1d')
    assert stored.at['2026-12-22', 'high'] == 1.0
    assert {'GAP_ACCEPTED', 'INVALID_OHLC'} <= set(dl_fetch.split_codes(stored.at['2026-12-22', 'row_codes']))
    assert 'INVALID_OHLC' in dl_fetch.split_codes(stored.at['2026-12-23', 'row_codes'])


def test_restated_refresh_reaches_oldest_cached_date_without_backfill(db, monkeypatch):
    from test_downloader_regressions import raw
    dl_db.replace_bars(db, 'ABC', '1d', frame(['2000-01-03', '2026-12-23', '2026-12-24']))
    settings = dl_db.load_settings(db)
    starts = []

    def request(*args, Start=None, **kwargs):
        starts.append(Start)
        return raw(['2026-12-23', '2026-12-24']), 'USD', ''

    monkeypatch.setattr(dl_fetch, '_call', request)
    monkeypatch.setattr(dl_fetch, 'check_overlap', lambda *args: 'price_changed')
    dl_fetch.fetch_ticker(db, [SimpleNamespace(name='YAHOO')], 'ABC', '1d', settings,
                          dl_fetch.Pacer(settings), Now=NOW, Force=True)
    assert len(starts) == 2 and starts[1] == '2000-01-03'
    assert '2000-01-03' in dl_db.load_bars(db, 'ABC', '1d').index
