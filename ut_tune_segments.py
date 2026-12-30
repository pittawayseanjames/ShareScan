"""Exploratory rolling historical tuning, isolated from the main tuning database."""
from __future__ import annotations

import concurrent.futures
import json
import statistics
import hashlib
import os
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import ut_tune_research as research


def folds(start_year, end_year, train_years=None, confirm_years=None):
    if not (1 <= start_year <= end_year <= 2018):
        raise ValueError('Use valid ordered years ending no later than 2018.')
    if train_years is None and confirm_years is None:
        # One exploratory tuning pass across the complete requested period.
        yield (f'{start_year:04d}-01-01', f'{end_year:04d}-12-31', None)
        return
    if train_years is None:
        raise ValueError('--confirm-years requires --train-years.')
    if train_years < 1:
        raise ValueError('--train-years must be positive.')
    if confirm_years is None:
        select_end = start_year + train_years - 1
        if select_end >= end_year:
            raise ValueError('--train-years must leave at least one year for confirmation before --end-year.')
        yield (f'{start_year:04d}-01-01', f'{select_end:04d}-12-31', f'{end_year:04d}-12-31')
        return
    if confirm_years < 1:
        raise ValueError('--confirm-years must be positive.')
    year = start_year
    while year + train_years + confirm_years - 1 <= end_year:
        yield (f'{year:04d}-01-01', f'{year + train_years - 1:04d}-12-31',
               f'{year + train_years + confirm_years - 1:04d}-12-31')
        year += confirm_years


def fridays(start, end):
    day, last = date.fromisoformat(start), date.fromisoformat(end)
    day += timedelta(days=(4 - day.weekday()) % 7)
    while day <= last:
        yield day.isoformat()
        day += timedelta(days=7)


def week_deltas(t, day, profile, db, segment, candidates):
    _, rows, _, _ = t.compute_week(day, profile.name, profile.version, db, segment=segment)
    base = research.row_map(rows)
    result = {}
    for name, values in candidates.items():
        current, grid = values
        for value in grid:
            if value == current:
                delta = research.paired_spread(t, base, base)
            else:
                _, rows, _, _ = t.compute_week(day, profile.name, profile.version, db,
                                               overrides={name: value}, segment=segment)
                delta = research.paired_spread(t, base, research.row_map(rows))
            result[name, value] = delta
    return day, result


def choose(t, observations, current, grid):
    if not grid or current not in grid:
        raise ValueError('The current parameter value must be in the valid candidate grid.')
    common = set.intersection(*(set(observations[v]) for v in grid))
    if len(common) < 16:
        return current, {}, len(common)
    days = sorted(common)
    stats = {}
    for v in grid:
        vals = [observations[v][d] for d in days]
        samples = t.bootstrap_means(vals, days)
        stats[v] = {'mean_delta': statistics.mean(vals),
                    'se': float(samples.std(ddof=1)) if samples is not None else None}
    eligible = [v for v in grid if stats[v]['se'] is not None and stats[v]['mean_delta'] > stats[v]['se']]
    return (max(eligible, key=lambda v: stats[v]['mean_delta']) if eligible else current), stats, len(common)


def run(t, args):
    # Also protect direct callers that invoke this module without ut_tune.main().
    t.ensure_tuning_db()
    import dl_params
    import scan_rules as sr

    if args.threads < 1:
        raise ValueError('--threads must be positive.')
    path = Path(args.output) if args.output else Path('reports') / f'historical_tune_{uuid4().hex}.json'
    if path.suffix.lower() != '.json' or path.exists():
        raise ValueError('--output must be a new .json file.')
    checkpoint = Path(str(path) + '.checkpoint.json')
    if getattr(args, 'restart', False):
        checkpoint.unlink(missing_ok=True)
    elif checkpoint.exists() and not getattr(args, 'resume', False):
        raise ValueError(f'Checkpoint exists: {checkpoint}. Use --resume to continue or --restart to discard it.')
    elif getattr(args, 'resume', False) and not checkpoint.exists():
        raise ValueError(f'No checkpoint found to resume: {checkpoint}')
    pct = research.percentage_step(args.step_pct)
    train_years = getattr(args, 'train_years', None)
    confirm_years = getattr(args, 'confirm_years', None)
    auto_save_as = getattr(args, 'auto_save_as', None)
    save_best_as = getattr(args, 'save_best_as', None)
    if auto_save_as and train_years is None:
        raise ValueError('--auto-save-as requires a confirmation period; supply --train-years (with or without --confirm-years).')
    if save_best_as and (train_years is not None or confirm_years is not None):
        raise ValueError('--save-best-as is for exploratory runs without --train-years or --confirm-years.')
    if auto_save_as and save_best_as:
        raise ValueError('Use either --auto-save-as or --save-best-as, not both.')
    windows = list(folds(args.start_year, args.end_year, train_years, confirm_years))
    if not windows:
        raise ValueError('No complete historical folds fit the requested years.')
    db = Path(args.db).resolve(strict=True)
    code_hash = t.code_fingerprint()
    conn = research.readonly(db)
    try:
        conn.execute('BEGIN')
        requested_start = f'{args.start_year:04d}-01-01'
        requested_end = f'{args.end_year:04d}-12-31'
        coverage = conn.execute("""SELECT MIN(substr(ts,1,10)), MAX(substr(ts,1,10)), COUNT(*)
            FROM bars WHERE interval='1d' AND substr(ts,1,10) BETWEEN ? AND ?""",
            (requested_start, requested_end)).fetchone()
        if not coverage or not coverage[2]:
            raise ValueError(f'No daily bar data found in requested period {requested_start} to {requested_end}. Tuning not started.')
        print(f'Data available in requested period: {coverage[0]} to {coverage[1]} ({coverage[2]} daily bars).', flush=True)
        before = t.input_fingerprint(conn)[0]
        profile = dl_params.load_set(conn, args.set_name or sr.SET_NAME, args.set_version)
        sr.check_set(profile)
        names = research.eligible_names(profile) if args.all_params else list(dict.fromkeys(args.param))
        candidates = {n: research.parameter_grid(conn, profile, n, 1, None, pct, getattr(args, 'step_count', 2)) for n in names}
        if any(not grid or current not in grid for current, grid in candidates.values()):
            raise ValueError('A current parameter value is outside its valid candidate grid.')
    finally:
        conn.close()
    if not candidates:
        raise ValueError('No eligible parameters selected.')
    signature_data = {'db': str(db), 'profile': profile.label, 'input_hash': before, 'code_hash': code_hash,
                      'start_year': args.start_year, 'end_year': args.end_year, 'windows': windows,
                      'step_pct': pct, 'step_count': getattr(args, 'step_count', 2),
                      'candidates': {n: [cur, grid] for n, (cur, grid) in candidates.items()}}
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True, default=str).encode()).hexdigest()
    state = {'signature': signature, 'fold_index': 0, 'observations': None, 'completed_days': [], 'results': []}
    if getattr(args, 'resume', False):
        try:
            loaded = json.loads(checkpoint.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f'Cannot read checkpoint {checkpoint}: {exc}') from exc
        if loaded.get('signature') != signature:
            raise ValueError('Checkpoint does not match this database, profile, date range, or search settings. Use --restart for a fresh run.')
        state = loaded
    def save_checkpoint():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(str(checkpoint) + '.tmp')
        temp.write_text(json.dumps(state, allow_nan=False), encoding='utf-8')
        os.replace(temp, checkpoint)

    results = list(state.get('results', []))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as pool:
        for fold_index in range(int(state.get('fold_index', 0)), len(windows)):
            segment = windows[fold_index]
            start, select_end, end = segment
            if end is None:
                print(f'Historical tuning period {start} to {select_end}; no confirmation period', flush=True)
            else:
                print(f'Historical fold {start} to {select_end}; confirm to {end}', flush=True)
            observations = {n: {v: {} for v in grid} for n, (_, grid) in candidates.items()}
            completed_days = set()
            if fold_index == int(state.get('fold_index', 0)) and state.get('observations') is not None:
                raw = state['observations']
                observations = {n: {v: dict(raw[n][str(v)]) for v in grid} for n, (_, grid) in candidates.items()}
                completed_days = set(state.get('completed_days', []))
            for day, values in pool.map(lambda d: week_deltas(t, d, profile, db, segment, candidates),
                                        (d for d in fridays(start, select_end) if d not in completed_days)):
                for (name, value), delta in values.items():
                    if delta is not None:
                        observations[name][value][day] = delta
                completed_days.add(day)
                state.update({'fold_index': fold_index, 'completed_days': sorted(completed_days),
                              'observations': {n: {str(v): obs for v, obs in by_value.items()}
                                               for n, by_value in observations.items()}, 'results': results})
                save_checkpoint()
            choices = {}
            for name, (current, grid) in candidates.items():
                value, stats, weeks = choose(t, observations[name], current, grid)
                choices[name] = {'current': current, 'candidates': grid, 'chosen': value, 'selection_weeks': weeks,
                                 'selection': stats}
            if end is not None:
                chosen = {n: (candidates[n][0], [c['chosen']]) for n, c in choices.items()
                          if c['selection_weeks'] >= 16}
                confirmation = {n: [] for n in chosen}
                if chosen:
                    for day, values in pool.map(lambda d: week_deltas(t, d, profile, db, segment, chosen),
                                                fridays((date.fromisoformat(select_end) + timedelta(days=1)).isoformat(), end)):
                        for (name, _), delta in values.items():
                            if delta is not None:
                                confirmation[name].append(delta)
                for name, values in confirmation.items():
                    choices[name]['confirm_weeks'] = len(values)
                    choices[name]['confirm_delta'] = statistics.mean(values) if len(values) >= 16 else None
            results.append({'segment': segment, 'parameters': choices})
            state.update({'fold_index': fold_index + 1, 'observations': None, 'completed_days': [], 'results': results})
            save_checkpoint()
    conn = research.readonly(db)
    try:
        conn.execute('BEGIN')
        if t.input_fingerprint(conn)[0] != before or t.code_fingerprint() != code_hash:
            raise ValueError('Inputs or code changed during the run; no report was written.')
    finally:
        conn.close()
    saved_profile = None
    if save_best_as:
        # Exploratory winner carry-forward: only adopt parameter winners that
        # passed the selection significance gate in choose() (mean_delta > SE).
        pooled_best = {}
        for fold in results:
            for name, item in fold['parameters'].items():
                value = item.get('chosen')
                if value is None or value == item.get('current'):
                    continue
                stat = (item.get('selection') or {}).get(value)
                if not stat or stat.get('mean_delta') is None or stat.get('se') is None:
                    continue
                if stat['mean_delta'] <= stat['se']:
                    continue
                pooled_best.setdefault(name, {}).setdefault(value, []).append(float(stat['mean_delta']))
        accepted_best = {}
        for name, by_value in pooled_best.items():
            value, deltas = max(by_value.items(), key=lambda pair: statistics.mean(pair[1]))
            accepted_best[name] = {'value': value, 'mean_selection_delta': statistics.mean(deltas),
                                   'selection_folds': len(deltas)}
        if accepted_best:
            import sqlite3
            tuning_path = Path(t.TUNING_DB).resolve(strict=True)
            if tuning_path != Path(args.db).resolve() or tuning_path == Path('database/datalayer.sqlite').resolve():
                raise ValueError('Profile saving is restricted to the tuning database.')
            save_conn = sqlite3.connect(tuning_path)
            try:
                source = save_conn.execute('SELECT id FROM parameter_sets WHERE name=? AND version=?',
                                           (profile.name, profile.version)).fetchone()
                if source is None:
                    raise ValueError(f'Starting profile {profile.label} is not present in the tuning database; cannot save.')
                if save_conn.execute('SELECT 1 FROM parameter_sets WHERE name=?', (save_best_as,)).fetchone():
                    raise ValueError(f'--save-best-as must be a new profile name: {save_best_as!r}.')
                with save_conn:
                    sid = dl_params.create_draft(save_conn, save_best_as,
                                                 CopyFrom=(profile.name, profile.version),
                                                 Description=f'Provisional historical tuning winners from {path.name}')
                    for name, item in accepted_best.items():
                        if name in profile.values:
                            dl_params.set_value(save_conn, sid, name, item['value'])
                        elif name in sr.WINDOW_PARAMS:
                            dl_params.define_param(save_conn, sid, name, item['value'], 'int', 'window',
                                                   Min=sr.WINDOW_MIN, Max=sr.WINDOW_MAX,
                                                   Source='provisional historical tuning')
                        else:
                            raise ValueError(f'Cannot save tuned parameter {name!r}: it is not in the starting profile.')
                    dl_params.save_set(save_conn, sid)
                saved_profile = {'name': save_best_as, 'version': 1,
                                 'accepted_parameters': accepted_best, 'provisional': True}
            finally:
                save_conn.close()
        else:
            print(f'No statistically eligible parameter improvements; profile {save_best_as!r} was not created.', flush=True)

    if auto_save_as:
        # Pool the independently selected fold winners by value. A value is eligible
        # only when its confirmation result is available and positive. The strongest
        # mean confirmed value per parameter is copied into one new profile.
        pooled = {}
        for fold in results:
            for name, item in fold['parameters'].items():
                value = item.get('chosen')
                delta = item.get('confirm_delta')
                weeks = item.get('confirm_weeks', 0)
                if value is None or value == item.get('current') or delta is None or weeks < 16 or delta <= 0:
                    continue
                pooled.setdefault(name, {}).setdefault(value, []).append(float(delta))
        accepted = {}
        for name, by_value in pooled.items():
            value, deltas = max(by_value.items(), key=lambda pair: statistics.mean(pair[1]))
            mean_delta = statistics.mean(deltas)
            if mean_delta > 0:
                accepted[name] = {'value': value, 'mean_confirm_delta': mean_delta,
                                  'confirm_folds': len(deltas)}

        if accepted:
            import sqlite3
            tuning_path = Path(t.TUNING_DB).resolve(strict=True)
            if tuning_path != Path(args.db).resolve() or tuning_path == Path('database/datalayer.sqlite').resolve():
                raise ValueError('Automatic profile saving is restricted to the tuning database.')
            save_conn = sqlite3.connect(tuning_path)
            try:
                source = save_conn.execute('SELECT id FROM parameter_sets WHERE name=? AND version=?',
                                           (profile.name, profile.version)).fetchone()
                if source is None:
                    raise ValueError(f'Starting profile {profile.label} is not present in the tuning database; cannot auto-save.')
                if save_conn.execute('SELECT 1 FROM parameter_sets WHERE name=?', (args.auto_save_as,)).fetchone():
                    raise ValueError(f'--auto-save-as must be a new profile name: {args.auto_save_as!r}.')
                with save_conn:
                    sid = dl_params.create_draft(save_conn, args.auto_save_as,
                                                 CopyFrom=(profile.name, profile.version),
                                                 Description=f'Automatic historical tuning improvements from {path.name}')
                    for name, item in accepted.items():
                        if name in profile.values:
                            dl_params.set_value(save_conn, sid, name, item['value'])
                        elif name in sr.WINDOW_PARAMS:
                            # Scanner window parameters can be implicit defaults rather
                            # than stored rows in the starting profile. Persist them as
                            # explicit window settings in the new profile.
                            dl_params.define_param(save_conn, sid, name, item['value'], 'int', 'window',
                                                   Min=sr.WINDOW_MIN, Max=sr.WINDOW_MAX,
                                                   Source='historical tuning')
                        else:
                            raise ValueError(f'Cannot save tuned parameter {name!r}: it is not in the starting profile.')
                    dl_params.save_set(save_conn, sid)
                saved_profile = {'name': args.auto_save_as, 'version': 1,
                                 'accepted_parameters': accepted}
            finally:
                save_conn.close()

    report = {'profile': profile.label, 'input_hash': before, 'code_hash': code_hash,
              'step_pct': pct, 'step_count': getattr(args, 'step_count', 2), 'folds': results,
              'auto_saved_profile': saved_profile if auto_save_as else None,
              'best_saved_profile': saved_profile if save_best_as else None,
              'note': 'Independent coordinate searches; no multiplicity correction. --save-best-as stores '
                      'provisional selection winners only (mean selection delta greater than its bootstrap SE); '
                      '--auto-save-as stores independently confirmed improvements. Historical metadata and prices may be revised.',
              'confirmation_performed': all(fold['segment'][2] is not None for fold in results)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    checkpoint.unlink(missing_ok=True)
    print(f'Historical research report: {path}', flush=True)
