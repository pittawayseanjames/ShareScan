"""Offline integration checks for the tuning harness."""
import json
import sqlite3
import subprocess
import sys
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

import dl_calc
import dl_db
import dl_migrate
import dl_params
import scan
import scan_store
import ut_tune as t
import ut_tune_research as research


@pytest.fixture
def project_db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t.FROZEN_DB.parent.mkdir()
    c = dl_db.connect(t.FROZEN_DB)
    dl_migrate.migrate(c, Log=lambda _: None)
    scan_store.migrate_scan(c, Log=lambda _: None)
    days, d = [], date(2020, 10, 1)
    while d <= date(2021, 5, 31):
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += timedelta(days=1)
    for i in range(12):
        tk = f'T{i:02}'
        c.execute("INSERT INTO tickers(ticker,category,instrument_type,price_unit,currency) "
                  "VALUES (?,'Stock','Stock','USD','USD')", (tk,))
        rows = []
        for j, day in enumerate(days):
            price = 100 + i + j * (i + 1) / 100
            rows.append((tk, day, price, price * 1.01, price * .99, price,
                         .01, -.5 if i == 0 else -.25, i / 100, -.05, 50, 100, 2, .2, 90, .001))
        c.executemany("""INSERT INTO bars(ticker,interval,ts,open,high,low,close,Ret1,
                        Drawdown,Mom20,Mom60,RSI14,SMA50,ATR14,Vol60,Support,MarketAvg)
                        VALUES (?,'1d',?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
        dl_calc._set_state(c, tk, '1d', None, dl_calc.calc_version(c, tk))
    c.commit()
    c.close()
    return tmp_path


def options(**changes):
    data = dict(date='2021-01-04', wks=2, threads=2, processes=False,
                set_name=None, set_version=None, restart=False, reset=False,
                verbose=False, checkpoint_every=2, heartbeat_sec=45)
    data.update(changes)
    return SimpleNamespace(**data)


def test_build_restart_and_scanner_parity(project_db):
    t.build(options())
    t.build(options(restart=True))
    c = sqlite3.connect(t.TUNING_DB)
    assert c.execute("SELECT COUNT(*) FROM tuning_meta WHERE key LIKE 'week:%'").fetchone()[0] == 2
    assert c.execute('SELECT COUNT(*) FROM tuning_outcomes').fetchone()[0] == 24
    cached = c.execute('SELECT COUNT(*) FROM tuning_walkforward').fetchone()[0]
    c.close()
    sid = scan.run_scan(t.TUNING_DB, SetName='recovery_score', SetVersion=1,
                        AsOf='2021-01-08', Log=lambda _: None, Force=True)
    c = sqlite3.connect(t.TUNING_DB)
    ranked = [r[0] for r in c.execute('SELECT ticker FROM scan_results WHERE snapshot_id=? ORDER BY rank', (sid,))]
    scores = {tk: json.loads(f)['baseline'] for tk, f in c.execute(
        "SELECT ticker,features FROM tuning_outcomes WHERE signal='2021-01-08'")}
    assert sorted(scores, key=scores.get, reverse=True) == ranked
    c.close()
    t.build(options(reset=True))
    c = sqlite3.connect(t.TUNING_DB)
    assert c.execute('SELECT COUNT(*) FROM tuning_walkforward').fetchone()[0] == cached
    c.close()


def test_gates_and_bounded_bootstrap():
    assert not any(t.block(d) == 'holdout' for d in t.signal_window())
    with pytest.raises(ValueError):
        t.signal_window('2025-01-03', 1)
    with pytest.raises(ValueError):
        t.compute_week('2025-01-03', 'x', 1, 'missing.sqlite')
    assert len(t.holdout_days()) == 92
    assert t.block_interval([1.] * 20) == [1., 1.]
    gaps = [(date(2020, 1, 3) + timedelta(weeks=2*i)).isoformat() for i in range(20)]
    assert t.block_interval([1.] * 20, gaps) is None


def test_grid_and_profile_override(project_db):
    t.ensure_tuning_db()
    c = sqlite3.connect(t.TUNING_DB)
    p = dl_params.load_set(c, 'recovery_score', 1)
    current, values = research.parameter_grid(c, p, 'p_mom20_win_n', 2, None)
    assert current == 20 and values == [16, 18, 20, 22, 24]
    changed = t.override_profile(p, {'p_mom20_win_n': 22})
    assert changed.get_int('p_mom20_win_n') == 22
    assert 'p_mom20_win_n' not in p
    t.init_tables(c)
    _, rows, _, count = t.compute_week('2021-01-08', 'recovery_score', 1, t.TUNING_DB,
                                        overrides={'p_mom20_win_n': 22})
    assert count == len(rows) == 12
    c.close()


def test_nonwindow_overrides_reach_scoring_and_keep_types(project_db):
    import scan_rules as sr
    t.ensure_tuning_db()
    with sqlite3.connect(t.TUNING_DB) as c:
        p = dl_params.load_set(c, 'recovery_score', 1)
    low = t.override_profile(p, {'p_mom20_threshold': -1.0, 'share_primary': .2})
    high = t.override_profile(p, {'p_mom20_threshold': 1.0})
    assert low.types['p_mom20_threshold'] == 'float'
    assert sr.evaluate(low, {'Mom20': .1})['points']['p_mom20'] == 1
    assert sr.evaluate(high, {'Mom20': .1})['points']['p_mom20'] == 0
    assert scan.ranked_settings(low)['shares']['primary'] == .2
    with pytest.raises(ValueError, match='Unknown parameter'):
        t.override_profile(p, {'not_a_parameter': 2})
    with pytest.raises(ValueError):
        t.override_profile(p, {'p_mom20_threshold': float('nan')})


def test_nonfinite_trade_is_rejected():
    trade = {'horizons': [.01, .02, .03], 'exit_net': .01}
    assert t.valid_trade(trade)
    assert not t.valid_trade(dict(trade, horizons=[.01, float('nan'), .03]))
    assert not t.valid_trade(dict(trade, extra={'bad': float('inf')}))


def test_percentage_grids_and_optional_windows(project_db):
    import scan_rules as sr
    t.ensure_tuning_db()
    with sqlite3.connect(t.TUNING_DB) as c:
        p = dl_params.load_set(c, 'recovery_score', 1)
        current, grid = research.parameter_grid(c, p, 'p_mom20_win_n', 1, None, 10)
        assert current == 20 and grid == [16, 18, 20, 22, 24]
        _, grid = research.parameter_grid(c, p, 'p_rsi_low', 1, None, 100)
        assert all(v < p.get_float('p_rsi_high') for v in grid)
        fast = next(n for n, pair in sr.WINDOW_PARAMS.items() if pair == ('p_macdhist', 'fast'))
        _, grid = research.parameter_grid(c, p, fast, 1, None, 500)
        assert all(sr.WINDOW_MIN <= v < 26 for v in grid)
        assert research.step_overrides(['p_mom20_win_n=5'], p) == {'p_mom20_win_n': 5}
        with pytest.raises(ValueError):
            research.step_overrides(['p_mom20_win_n=nan'], p)
        with pytest.raises(ValueError):
            research.parameter_grid(c, p, 'p_mom20_win_n', 1, None, float('inf'))
        assert 'p_mom20_win_n' in research.eligible_names(p)


def test_missing_forward_rows_are_counted(project_db):
    c = sqlite3.connect(t.FROZEN_DB)
    c.execute("DELETE FROM bars WHERE ticker='T11' AND ts>'2021-01-08'")
    c.commit()
    c.close()
    t.build(options(wks=1))
    c = sqlite3.connect(t.TUNING_DB)
    coverage = json.loads(c.execute("SELECT value FROM tuning_meta WHERE key='coverage:2021-01-08'").fetchone()[0])
    assert coverage == {'scored':12, 'stored':11, 'missing_outcomes':1}
    c.close()


def test_cli_process_pool(project_db):
    from pathlib import Path
    script = Path(t.__file__).resolve()
    result = subprocess.run([sys.executable, str(script), '--build', '--date', '2021-01-04', '--wks', '2',
                             '--threads', '2'], cwd=project_db, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert 'processes' in result.stdout
    c = sqlite3.connect(t.TUNING_DB)
    assert c.execute('SELECT COUNT(*) FROM tuning_outcomes').fetchone()[0] == 24
    c.close()


def test_final_ledger_and_sync(project_db, monkeypatch):
    t.ensure_tuning_db()
    c = sqlite3.connect(t.TUNING_DB)
    t.init_tables(c)
    sid = dl_params.create_draft(c, 'candidate', CopyFrom=('recovery_score', 1))
    dl_params.set_value(c, sid, 'p_mom20_threshold', .01)
    dl_params.save_set(c, sid)
    p = dl_params.load_set(c, 'candidate', 1)
    c.execute('INSERT INTO tuning_outcomes VALUES (?,?,?,?,?,?,?,?,?,?)',
              ('2021-01-08', 'A', 'select', '2021-03-01', .5, '{}', 0, 0, 0, '{}'))
    meta = {'run_key':'r', 'input_hash':'i', 'code_hash':'c'}
    monkeypatch.setattr(research, 'verified_build', lambda _: (meta, p))
    manifest = {'run_key':'r', 'input_hash':'i', 'code_hash':'c',
                'profile_name':p.name, 'profile_version':p.version,
                'profile_hash':research.digest(dict(p.values))}
    c.execute('INSERT INTO tuning_final_runs VALUES (1,?,?,NULL)', ('frozen', research.encoded(manifest)))
    c.commit()
    c.close()
    with pytest.raises(ValueError, match='confirm'):
        research.final_test(t, SimpleNamespace(confirm=False))
    def fake_week(day, *args, **kwargs):
        rows = [(day, str(i), 'holdout', day, i / 10, json.dumps({'baseline':i}),
                 0, i / 100, 0, json.dumps({'exit_net':.1, 'market_net':.01})) for i in range(10)]
        return day, rows, [], 10
    monkeypatch.setattr(t, 'compute_week', fake_week)
    research.final_test(t, SimpleNamespace(confirm=True))
    with pytest.raises(ValueError, match='unused'):
        research.final_test(t, SimpleNamespace(confirm=True))
    args = SimpleNamespace(set_name=p.name, set_version=p.version, master_db=t.FROZEN_DB,
                           backup_dir='backups', dry_run=False, yes=True, set_default=True)
    research.sync(t, args)
    c = sqlite3.connect(t.FROZEN_DB)
    assert dl_params.load_set(c).name == p.name
    c.close()


def test_search_selects_then_confirms(project_db, monkeypatch):
    t.ensure_tuning_db()
    c = sqlite3.connect(t.TUNING_DB)
    t.init_tables(c)
    p = dl_params.load_set(c, 'recovery_score', 1)
    days = [d for d in t.fridays() if '2022-07-01' <= d <= '2023-06-30']
    for day in days:
        for i in range(10):
            c.execute('INSERT INTO tuning_outcomes VALUES (?,?,?,?,?,?,?,?,?,?)',
                      (day, str(i), t.block(day), day, .5, json.dumps({'baseline':-i}),
                       0, i/100, 0, '{}'))
    c.commit()
    c.close()
    meta = {'signal_start':days[0], 'signal_end':days[-1]}
    monkeypatch.setattr(research, 'verified_build', lambda _: (meta, p))
    calls = []
    def week(day, name, version, path, overrides=None, **kwargs):
        calls.append((t.block(day), overrides))
        rows = [(day, str(i), t.block(day), day, .5, json.dumps({'baseline':i}),
                 0, i/100, 0, '{}') for i in range(10)]
        return day, rows, [], 10
    monkeypatch.setattr(t, 'compute_week', week)
    research.search(t, SimpleNamespace(param='p_mom20_threshold', param_step=1,
                                       values='0.01', save_as='searched'))
    assert any(b == 'select' for b, _ in calls)
    assert any(b == 'confirm' for b, _ in calls)
    c = sqlite3.connect(t.TUNING_DB)
    assert dl_params.load_set(c, 'searched', 1).get_float('p_mom20_threshold') == .01
    c.close()
    calls.clear()
    monkeypatch.setattr(research, 'eligible_names', lambda _: ['p_mom20_threshold', 'p_mom20_win_n'])
    result = research.search(t, SimpleNamespace(param=None, param_step=1, values=None,
                             save_as=None, step_pct=10, step_pct_for=['p_mom20_win_n=5']))
    assert len(result['results']) == 2
    assert all(block in ('select', 'confirm') for block, _ in calls)
    assert 'no multiplicity correction' in result['note']
    with sqlite3.connect(t.TUNING_DB) as c:
        saved = [json.loads(row[0]) for row in c.execute(
            "SELECT result FROM tuning_league WHERE name LIKE 'search:%'")]
    assert {'p_mom20_threshold', 'p_mom20_win_n'} <= {r['parameter'] for r in saved}


def test_search_workers_and_reset(project_db, monkeypatch):
    t.ensure_tuning_db()
    with sqlite3.connect(t.TUNING_DB) as c:
        t.init_tables(c)
        p = dl_params.load_set(c, 'recovery_score', 1)
        days = ['2021-01-08', '2021-01-15']
        for day in days:
            for i in range(10):
                c.execute('INSERT INTO tuning_outcomes VALUES (?,?,?,?,?,?,?,?,?,?)',
                          (day, str(i), 'select', day, .5, json.dumps({'baseline': i}),
                           0, i / 100, 0, '{}'))
        def week(day, *args, **kwargs):
            rows = [(day, str(i), 'select', day, .5, json.dumps({'baseline': -i}),
                     0, i / 100, 0, '{}') for i in range(10)]
            return day, rows, [], 10
        monkeypatch.setattr(t, 'compute_week', week)
        serial = list(research.evaluate_days(t, c, p, days, 'p_mom20_threshold', [0, .01], 0, 1))
        parallel = list(research.evaluate_days(t, c, p, days, 'p_mom20_threshold', [0, .01], 0, 2))
        assert serial == parallel
        c.executemany('INSERT INTO tuning_meta VALUES (?,?)',
                      [('profile_name', p.name), ('profile_version', str(p.version))])
    calls = []
    monkeypatch.setattr(t, 'build', lambda args: calls.append(args))
    research.reset_for_search(t, 3)
    assert len(calls) == 1
    assert calls[0].reset and not calls[0].restart
    assert calls[0].date is None and calls[0].wks is None
    assert calls[0].threads == 3 and calls[0].set_name == p.name


def test_search_reset_rejects_invalid_options_before_build(project_db, monkeypatch):
    calls = []
    monkeypatch.setattr(t, 'build', lambda args: calls.append(args))
    args = dict(param='p_mom20_win_n', param_step=1, values=None, save_as=None,
                threads=2, reset=True, step_pct=20, step_pct_for=['unknown=5'])
    with pytest.raises(ValueError, match='step-pct-for'):
        research.search(t, SimpleNamespace(**args))
    args.update(step_pct_for=[], param='unknown')
    with pytest.raises(ValueError, match='Only scanner'):
        research.search(t, SimpleNamespace(**args))
    args.update(param='p_mom20_win_n', step_pct=0)
    with pytest.raises(ValueError, match='Percentage step'):
        research.search(t, SimpleNamespace(**args))
    args.update(step_pct=20, param_step=2)
    with pytest.raises(ValueError, match='cannot be combined'):
        research.search(t, SimpleNamespace(**args))
    assert not calls
    assert not t.TUNING_DB.exists()


def test_freeze_checks_candidate_and_blocks_contamination(project_db, monkeypatch):
    t.ensure_tuning_db()
    c = sqlite3.connect(t.TUNING_DB)
    t.init_tables(c)
    sid = dl_params.create_draft(c, 'candidate', CopyFrom=('recovery_score', 1))
    dl_params.set_value(c, sid, 'p_mom20_threshold', .01)
    dl_params.save_set(c, sid)
    p = dl_params.load_set(c, 'candidate', 1)
    days = [d for d in t.fridays() if '2023-01-01' <= d][:20]
    for day in days:
        c.execute('INSERT INTO tuning_meta VALUES (?,?)', ('week:'+day, '1'))
        for i in range(10):
            c.execute('INSERT INTO tuning_outcomes VALUES (?,?,?,?,?,?,?,?,?,?)',
                      (day, str(i), 'confirm', day, .5, json.dumps({'baseline':i}),
                       0, i/100, 0, '{}'))
    c.commit()
    c.close()
    monkeypatch.setattr(t, 'fridays', lambda: iter(days))
    monkeypatch.setattr(research, 'verified_build', lambda _: (
        {'run_key':'r', 'input_hash':'i', 'code_hash':'c'}, p))
    def baseline(day, *args, **kwargs):
        rows = [(day, str(i), 'confirm', day, .5, json.dumps({'baseline':-i}),
                 0, i/100, 0, '{}') for i in range(10)]
        return day, rows, [], 10
    monkeypatch.setattr(t, 'compute_week', baseline)
    args = SimpleNamespace(baseline_name='recovery_score', baseline_version=1)
    research.freeze(t, args)
    c = sqlite3.connect(t.TUNING_DB)
    assert c.execute('SELECT status FROM tuning_final_runs').fetchone()[0] == 'frozen'
    c.execute("UPDATE tuning_final_runs SET status='contaminated'")
    c.commit()
    c.close()
    with pytest.raises(ValueError, match='contaminated'):
        research.freeze(t, args)
def test_build_progress_prints_dots_and_eta(capsys):
    import time
    progress = t.BuildProgress(10, '2021-01-08', .08, dot_sec=.01)
    progress.start()
    try:
        progress.update('2021-01-15', 2)
        time.sleep(.2)
    finally:
        progress.stop()
    output = capsys.readouterr().out
    assert '.' in output
    assert '2021-01-15 completed=2/10, elapsed=' in output
    assert 'Est. remaining:' in output

