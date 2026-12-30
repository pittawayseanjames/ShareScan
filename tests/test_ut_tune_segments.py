"""Offline checks for historical rolling folds."""
import json
from types import SimpleNamespace

import pytest
import dl_db
import ut_tune as t
import ut_tune_segments as segments
from test_ut_tune import project_db


def test_fold_boundaries_and_purging():
    folds = list(segments.folds(1990, 2001, 8, 2))
    assert folds == [('1990-01-01', '1997-12-31', '1999-12-31'),
                     ('1992-01-01', '1999-12-31', '2001-12-31')]
    assert t.historical_block('1997-12-26', folds[0]) == ('select', '1997-12-31')
    assert t.historical_block('1998-01-02', folds[0]) == ('confirm', '1999-12-31')
    with pytest.raises(ValueError):
        t.historical_block('1998-01-01', folds[0])
    with pytest.raises(ValueError):
        list(segments.folds(1990, 2019, 8, 2))
    early = list(segments.folds(1975, 1980, 4, 2))
    assert early == [('1975-01-01', '1978-12-31', '1980-12-31')]
    assert t.historical_block('1975-01-03', early[0]) == ('select', '1978-12-31')



def test_fold_modes_without_confirmation_and_train_only():
    assert list(segments.folds(1975, 1980, None, None)) == [
        ('1975-01-01', '1980-12-31', None)]
    assert list(segments.folds(1975, 1985, 6, None)) == [
        ('1975-01-01', '1980-12-31', '1985-12-31')]
    with pytest.raises(ValueError, match='requires --train-years'):
        list(segments.folds(1975, 1985, None, 2))
    with pytest.raises(ValueError, match='leave at least one year'):
        list(segments.folds(1975, 1980, 6, None))
    assert t.historical_block('1978-01-06', ('1975-01-01', '1980-12-31', None)) == (
        'select', '1980-12-31')


def test_historical_compute_does_not_read_main_tuning_cache(project_db):
    segment = ('1990-01-01', '1997-12-31', '1999-12-31')
    day, rows, _, _ = t.compute_week('1995-01-06', 'recovery_score', 1, t.FROZEN_DB, segment=segment)
    assert day == '1995-01-06' and rows == []
    with pytest.raises(ValueError):
        t.compute_week('1995-01-06', 'recovery_score', 1, t.FROZEN_DB, segment=segment, final_test=True)


def test_historical_compute_with_scored_and_forward_bars(project_db):
    conn = dl_db.connect(t.FROZEN_DB)
    with conn:
        conn.execute("UPDATE bars SET ts=date(ts,'-30 years')")
    conn.close()
    segment = ('1990-01-01', '1991-12-31', '1992-12-31')
    _, rows, _, _ = t.compute_week('1991-01-04', 'recovery_score', 1, t.FROZEN_DB, segment=segment)
    assert rows and all(r[2] == 'select' and r[3] <= '1991-12-31' for r in rows)


def test_segment_report_is_separate_and_exclusive(project_db, monkeypatch):
    def fake_week(t, day, profile, db, segment, candidates):
        return day, {(name, v): (0.01 if v > current else 0.0)
                     for name, (current, grid) in candidates.items() for v in grid}

    monkeypatch.setattr(segments, 'week_deltas', fake_week)
    conn = dl_db.connect(t.FROZEN_DB)
    with conn:
        conn.execute("UPDATE bars SET ts=date(ts,'-30 years')")
    conn.close()
    args = SimpleNamespace(threads=2, step_pct=20, step_count=3, start_year=1990, end_year=1993,
                           train_years=2, confirm_years=2, db=t.TUNING_DB,
                           set_name=None, set_version=None, param=['p_mom20_win_n'],
                           all_params=False, output='reports/test.json')
    segments.run(t, args)
    report = json.loads((project_db / 'reports/test.json').read_text())
    assert len(report['folds']) == 1
    result = report['folds'][0]['parameters']['p_mom20_win_n']
    assert result['selection_weeks'] >= 16 and result['confirm_weeks'] >= 16
    assert len(result['candidates']) == 7
    assert report['step_count'] == 3
    assert result['chosen'] > result['current']
    assert t.TUNING_DB.is_file()  # created from the frozen source before segment work
    with pytest.raises(ValueError, match='new .json'):
        segments.run(t, args)


def test_segment_run_fails_when_requested_period_has_no_data(project_db):
    args = SimpleNamespace(threads=1, step_pct=20, start_year=1800, end_year=1801,
                           train_years=1, confirm_years=1, db=t.TUNING_DB,
                           set_name=None, set_version=None, param=['p_mom20_win_n'],
                           all_params=False, output='reports/no_data.json')
    with pytest.raises(ValueError, match='No daily bar data found.*Tuning not started'):
        segments.run(t, args)
    assert not (project_db / 'reports/no_data.json').exists()


def test_train_only_uses_remaining_years_for_confirmation_and_can_auto_save(project_db, monkeypatch):
    def fake_week(t, day, profile, db, segment, candidates):
        return day, {(name, value): (0.01 if value > current else 0.0)
                     for name, (current, grid) in candidates.items() for value in grid}

    monkeypatch.setattr(segments, 'week_deltas', fake_week)
    conn = dl_db.connect(t.FROZEN_DB)
    with conn:
        conn.execute("UPDATE bars SET ts=date(ts,'-30 years')")
    conn.close()
    args = SimpleNamespace(threads=2, step_pct=20, step_count=2, start_year=1990, end_year=1993,
                           train_years=2, confirm_years=None, db=t.TUNING_DB,
                           set_name=None, set_version=None, param=['p_mom20_win_n'],
                           all_params=False, output='reports/train_only.json',
                           auto_save_as='train_only_confirmed_profile')
    segments.run(t, args)
    report = json.loads((project_db / 'reports/train_only.json').read_text())
    assert report['confirmation_performed'] is True
    assert report['folds'][0]['segment'] == ['1990-01-01', '1991-12-31', '1993-12-31']
    result = report['folds'][0]['parameters']['p_mom20_win_n']
    assert result['selection_weeks'] >= 16
    assert result['confirm_weeks'] >= 16
    assert report['auto_saved_profile']['name'] == 'train_only_confirmed_profile'


def test_no_year_options_tunes_full_period_without_confirmation(project_db, monkeypatch):
    def fake_week(t, day, profile, db, segment, candidates):
        return day, {(name, value): (0.01 if value > current else 0.0)
                     for name, (current, grid) in candidates.items() for value in grid}

    monkeypatch.setattr(segments, 'week_deltas', fake_week)
    conn = dl_db.connect(t.FROZEN_DB)
    with conn:
        conn.execute("UPDATE bars SET ts=date(ts,'-30 years')")
    conn.close()
    args = SimpleNamespace(threads=2, step_pct=20, step_count=2, start_year=1990, end_year=1993,
                           train_years=None, confirm_years=None, db=t.TUNING_DB,
                           set_name=None, set_version=None, param=['p_mom20_win_n'],
                           all_params=False, output='reports/no_confirmation.json', auto_save_as=None)
    segments.run(t, args)
    report = json.loads((project_db / 'reports/no_confirmation.json').read_text())
    assert report['confirmation_performed'] is False
    assert report['folds'][0]['segment'] == ['1990-01-01', '1993-12-31', None]
    result = report['folds'][0]['parameters']['p_mom20_win_n']
    assert result['selection_weeks'] >= 16
    assert 'confirm_weeks' not in result
    assert 'confirm_delta' not in result


def test_no_confirmation_save_best_as_creates_provisional_profile(project_db, monkeypatch):
    def fake_week(t, day, profile, db, segment, candidates):
        return day, {(name, value): (0.02 if value > current else 0.0)
                     for name, (current, grid) in candidates.items() for value in grid}

    monkeypatch.setattr(segments, 'week_deltas', fake_week)
    conn = dl_db.connect(t.FROZEN_DB)
    with conn:
        conn.execute("UPDATE bars SET ts=date(ts,'-30 years')")
    conn.close()
    args = SimpleNamespace(threads=2, step_pct=20, step_count=2, start_year=1990, end_year=1993,
                           train_years=None, confirm_years=None, db=t.TUNING_DB,
                           set_name=None, set_version=None, param=['p_mom20_win_n'],
                           all_params=False, output='reports/provisional.json', auto_save_as=None,
                           save_best_as='COARSE_1975')
    segments.run(t, args)
    report = json.loads((project_db / 'reports/provisional.json').read_text())
    saved = report['best_saved_profile']
    assert saved['name'] == 'COARSE_1975'
    assert saved['provisional'] is True
    assert 'p_mom20_win_n' in saved['accepted_parameters']
    with dl_db.connect(t.TUNING_DB) as conn:
        profile = __import__('dl_params').load_set(conn, 'COARSE_1975', 1)
    assert profile.get_int('p_mom20_win_n') > 20


def test_save_best_as_rejects_confirmation_mode(project_db):
    args = SimpleNamespace(threads=1, step_pct=20, step_count=2, start_year=1990, end_year=1993,
                           train_years=2, confirm_years=2, db=t.TUNING_DB,
                           set_name=None, set_version=None, param=['p_mom20_win_n'],
                           all_params=False, output='reports/reject_best.json', auto_save_as=None,
                           save_best_as='COARSE_BAD')
    with pytest.raises(ValueError, match='for exploratory runs'):
        segments.run(t, args)
