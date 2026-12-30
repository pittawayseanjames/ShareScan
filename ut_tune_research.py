"""Parameter search, frozen final test and profile promotion for ut_tune."""
from __future__ import annotations

import hashlib
import concurrent.futures
import itertools
import json
import math
import sqlite3
import statistics
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def readonly(path):
    return sqlite3.connect(Path(path).resolve(strict=True).as_uri() + '?mode=ro', uri=True)


def verified_build(t):
    import dl_params
    conn = readonly(t.TUNING_DB)
    try:
        conn.execute('BEGIN')
        meta = dict(conn.execute('SELECT key,value FROM tuning_meta'))
        if meta.get('complete') != '1' or meta.get('version') != '3':
            raise ValueError('A completed v3 build is required. Run build --reset first.')
        if meta.get('code_hash') != t.code_fingerprint():
            raise ValueError('Code changed since build. Run build --reset.')
        if t.input_fingerprint(conn)[0] != meta.get('input_hash'):
            raise ValueError('Inputs changed since build. Run build --reset.')
        profile = dl_params.load_set(conn, meta['profile_name'], int(meta['profile_version']))
        if dict(profile.values) != json.loads(meta['profile_values']):
            raise ValueError('Profile differs from the built profile.')
        return meta, profile
    finally:
        conn.close()


def eligible_names(profile):
    import scan_rules as sr
    names = set(sr.WINDOW_PARAMS) | {f'{i}_threshold' for i in sr.ORDER}
    names |= {'p_rsi_low', 'p_rsi_high'} | {f'{i}_weight' for i in sr.ORDER}
    names |= {sr.pid(i) + '_weight' for i in sr.BY_ID}
    names |= {f'share_{tier}' for tier in sr.TIERS}
    return sorted(n for n in names if n in profile or n in sr.WINDOW_PARAMS)


def percentage_step(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Percentage step must be finite and positive.')
    return value


def step_overrides(items, profile):
    allowed = set(eligible_names(profile))
    result = {}
    for item in items:
        name, sep, pct = item.partition('=')
        if not sep or name not in allowed or name in result:
            raise ValueError(f'Invalid or duplicate --step-pct-for {item!r}; use NAME=PCT.')
        result[name] = percentage_step(pct)
    return result


def parameter_grid(conn, profile, name, step, explicit, pct=None, step_count=2):
    import dl_params
    import scan_rules as sr
    if step < 1:
        raise ValueError('--param-step must be positive.')
    if not isinstance(step_count, int) or isinstance(step_count, bool) or not 1 <= step_count <= 50:
        raise ValueError('--step-count must be an integer from 1 to 50 (at most 101 candidates).')
    window = sr.WINDOW_PARAMS.get(name)
    allowed_name = (window or name in {f'{i}_threshold' for i in sr.ORDER}
                    or name in {'p_rsi_low', 'p_rsi_high'}
                    or name in {f'{i}_weight' for i in sr.ORDER}
                    or name in {sr.pid(i) + '_weight' for i in sr.BY_ID}
                    or name in {f'share_{tier}' for tier in sr.TIERS})
    if not allowed_name:
        raise ValueError('Only scanner windows, primary thresholds and score weights may be searched.')
    if name in profile:
        current = profile.get(name)
        row = conn.execute(
            'SELECT value_type,allowed,min_value,max_value FROM scan_parameters WHERE set_id=? AND name=?',
            (profile.set_id, name)).fetchone()
        if row is None:
            raise ValueError(f'Missing parameter metadata for {name}.')
        typ, allowed, lo, hi = row
    elif window:
        current = sr.WINDOWS[window[0]][window[1]]
        typ, allowed, lo, hi = 'int', '', sr.WINDOW_MIN, sr.WINDOW_MAX
    else:
        raise ValueError('Parameter is not in this profile.')
    if typ not in ('int', 'float'):
        raise ValueError('Search requires a numeric parameter.')
    if window:
        lo = max(sr.WINDOW_MIN, lo) if lo is not None else sr.WINDOW_MIN
        hi = min(sr.WINDOW_MAX, hi) if hi is not None else sr.WINDOW_MAX
    if pct is not None and explicit:
        raise ValueError('--values and percentage spacing cannot be combined.')
    if pct is not None:
        pct = percentage_step(pct)
        # Zero-valued thresholds need a scale. Use 0.01 for thresholds,
        # 1 for weights/shares, and one row for integer windows.
        scale = abs(current) or (1 if typ == 'int' or 'weight' in name or name.startswith('share_') else .01)
        spacing = scale * (pct / 100)
        if not math.isfinite(spacing):
            raise ValueError('Percentage spacing is too large.')
        if typ == 'int':
            spacing = max(1, round(spacing))
        values = []
        for offset in range(-step_count, step_count + 1):
            v = current + offset * spacing
            if not math.isfinite(v):
                continue
            if lo is not None:
                v = max(v, lo)
            if hi is not None:
                v = min(v, hi)
            if typ == 'int':
                v = int(v)
            values.append(v)
    elif explicit:
        values = [int(v) if typ == 'int' else float(v) for v in explicit.split(',')]
    elif typ == 'int' and window:
        values = [v for v in range(current - step_count * step, current + step_count * step + 1, step)
                  if (lo is None or v >= lo) and (hi is None or v <= hi)]
    else:
        raise ValueError('Supply --values for non-window parameters.')
    values = sorted(set(values + [current]))
    if len(values) > 101:
        raise ValueError('Limit a search to 101 candidate values.')
    valid = []
    for v in values:
        try:
            if not math.isfinite(v):
                raise ValueError('Candidate values must be finite.')
            dl_params.format_value(typ, v, allowed or '', lo, hi)
            p = t_override(profile, {name: v})
            sr.check_set(p)
            if p.get_float('p_rsi_low') >= p.get_float('p_rsi_high'):
                raise ValueError('RSI lower bound must be below its upper bound.')
        except ValueError:
            if pct is None:
                raise
            continue
        valid.append(v)
    return current, valid


def t_override(profile, changes):
    import ut_tune
    return ut_tune.override_profile(profile, changes)


def paired_spread(t, base, candidate):
    """Compare on the same tickers and dates, with scanner ordering."""
    keys = base.keys() & candidate.keys()
    if len(keys) < 10:
        return None
    a = [{'x': base[k][0], 'r4': base[k][1]} for k in keys]
    b = [{'x': candidate[k][0], 'r4': base[k][1]} for k in keys]
    sa, sb = t.spread(a, 'x'), t.spread(b, 'x')
    return None if sa is None or sb is None else sb - sa


def row_map(rows):
    return {r[1]: (json.loads(r[5])['baseline'], r[7]) for r in rows}


def stored_week(conn, day):
    return {tk: (json.loads(f).get('baseline', score), r4)
            for tk, score, f, r4 in conn.execute(
                'SELECT ticker,score,features,r4 FROM tuning_outcomes WHERE signal=?', (day,))}


def writable_tuning_path(t):
    path = Path(t.TUNING_DB).resolve(strict=True)
    for protected in (t.FROZEN_DB, Path('database/datalayer.sqlite')):
        protected = Path(protected)
        if path == protected.resolve() or (protected.exists() and path.samefile(protected)):
            raise ValueError('Search may only write to the tuning database.')
    return path


def evaluate_days(t, conn, profile, days, name, values, current, threads):
    """Evaluate weeks concurrently. The caller owns the SQLite connection."""
    def evaluate(job):
        day, base = job
        diffs = []
        for value in values:
            if value == current:
                diff = 0.0
            else:
                _, rows, _, _ = t.compute_week(day, profile.name, profile.version, t.TUNING_DB,
                                                overrides={name: value})
                diff = paired_spread(t, base, row_map(rows))
            diffs.append((value, diff))
        return day, diffs

    jobs = ((day, stored_week(conn, day)) for day in days)
    if threads == 1:
        yield from map(evaluate, jobs)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        while batch := list(itertools.islice(jobs, 2 * threads)):
            yield from pool.map(evaluate, batch)


def reset_for_search(t, threads):
    """Rebuild the full eligible window, retaining the existing profile."""
    from types import SimpleNamespace
    name = version = None
    if Path(t.TUNING_DB).exists():
        writable_tuning_path(t)
        conn = readonly(t.TUNING_DB)
        try:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='tuning_meta'").fetchone():
                meta = dict(conn.execute('SELECT key,value FROM tuning_meta'))
                name = meta.get('profile_name')
                version = int(meta['profile_version']) if name and meta.get('profile_version') else None
        finally:
            conn.close()
    print('Search reset: backing up and rebuilding the full selection/confirmation window.', flush=True)
    t.build(SimpleNamespace(date=None, wks=None, threads=threads, processes=True,
                            set_name=name, set_version=version, reset=True, restart=False,
                            verbose=False, checkpoint_every=4, heartbeat_sec=45.0))


def preflight_reset(t, args):
    """Validate search options against the profile before starting a rebuild."""
    import dl_params
    import scan_rules as sr
    path = Path(t.TUNING_DB)
    if path.exists():
        writable_tuning_path(t)
    else:
        path = Path(t.FROZEN_DB)
    conn = readonly(path)
    try:
        has_meta = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tuning_meta'").fetchone()
        meta = dict(conn.execute('SELECT key,value FROM tuning_meta')) if has_meta else {}
        name = meta.get('profile_name')
        version = int(meta['profile_version']) if name and meta.get('profile_version') else None
        profile = dl_params.load_set(conn, name or sr.SET_NAME, version)
        sr.check_set(profile)
        overrides = step_overrides(getattr(args, 'step_pct_for', []), profile)
        if args.param:
            if set(overrides) - {args.param}:
                raise ValueError('--step-pct-for names must match --param in single-parameter mode.')
            pct = overrides.get(args.param, getattr(args, 'step_pct', None))
            parameter_grid(conn, profile, args.param, args.param_step, args.values, pct, getattr(args, 'step_count', 2))
        elif args.param_step != 1:
            raise ValueError('--param-step requires a single --param.')
    finally:
        conn.close()


def search(t, args, _build=None, _quiet=False):
    import dl_params
    from types import SimpleNamespace
    threads = getattr(args, 'threads', 1)
    if threads < 1:
        raise ValueError('--threads must be positive.')
    if args.param_step < 1:
        raise ValueError('--param-step must be positive.')
    if not args.param and args.param_step != 1:
        raise ValueError('--param-step requires a single --param.')
    if args.param_step != 1 and (getattr(args, 'step_pct', None) is not None
                                 or getattr(args, 'step_pct_for', [])):
        raise ValueError('--param-step and percentage spacing cannot be combined.')
    if getattr(args, 'step_pct', None) is not None:
        percentage_step(args.step_pct)
    if not args.param and (args.values or args.save_as):
        raise ValueError('--values and --save-as require a single --param.')
    if args.values and (getattr(args, 'step_pct', None) is not None or getattr(args, 'step_pct_for', [])):
        raise ValueError('--values and percentage spacing cannot be combined.')
    if getattr(args, 'reset', False) and _build is None:
        preflight_reset(t, args)
        reset_for_search(t, threads)
    writable_tuning_path(t)
    meta, profile = _build or verified_build(t)
    pct = getattr(args, 'step_pct', None)
    overrides = step_overrides(getattr(args, 'step_pct_for', []), profile)
    if pct is not None:
        pct = percentage_step(pct)
    if not args.param:
        if args.values or args.save_as:
            raise ValueError('--values and --save-as require a single --param.')
        pct = 10.0 if pct is None else pct
        results = []
        for name in eligible_names(profile):
            child = SimpleNamespace(param=name, param_step=1, step_count=getattr(args, 'step_count', 2), values=None, save_as=None,
                                    step_pct=overrides.get(name, pct), step_pct_for=[],
                                    threads=threads, reset=False)
            try:
                results.append(search(t, child, _build=(meta, profile), _quiet=True))
            except ValueError as exc:
                results.append({'parameter': name, 'skipped': str(exc)})
        result = {'profile': profile.label, 'step_pct': pct, 'results': results,
                  'note': 'Exploratory independent coordinate sweep against the original profile; '
                          'no multiplicity correction. No combined profile is saved.'}
        print(json.dumps(result, indent=2, allow_nan=False))
        return result
    if set(overrides) - {args.param}:
        raise ValueError('--step-pct-for names must match --param in single-parameter mode.')
    pct = overrides.get(args.param, pct)
    conn = sqlite3.connect(t.TUNING_DB)
    try:
        current, values = parameter_grid(conn, profile, args.param, args.param_step, args.values, pct, getattr(args, 'step_count', 2))
        days = [d for d in t.fridays() if meta['signal_start'] <= d <= meta['signal_end']]
        select = [d for d in days if t.block(d) == 'select']
        confirm = [d for d in days if t.block(d) == 'confirm']
        if len(select) < 16 or len(confirm) < 16:
            raise ValueError('Search needs at least 16 selection and 16 confirmation weeks.')
        deltas = {v: [] for v in values}
        for day, diffs in evaluate_days(t, conn, profile, select, args.param, values, current, threads):
            for value, diff in diffs:
                if diff is not None:
                    deltas[value].append((day, diff))
        stats = {}
        # Require equal week coverage across candidates to avoid choosing on different samples.
        common = set(d for d, _ in deltas[current])
        for obs in deltas.values():
            common &= {d for d, _ in obs}
        if len(common) < 16:
            raise ValueError('Insufficient common selection weeks.')
        for value in values:
            obs = [(d, v) for d, v in deltas[value] if d in common]
            means = t.bootstrap_means([v for _, v in obs], [d for d, _ in obs])
            stats[value] = {'weeks': len(obs), 'mean_delta': statistics.mean(v for _, v in obs),
                            'se': float(means.std(ddof=1)) if means is not None else None}
        eligible = [v for v in values if stats[v]['se'] is not None
                    and stats[v]['mean_delta'] > stats[v]['se']]
        chosen = max(eligible, key=lambda v: stats[v]['mean_delta']) if eligible else current
        confirmation = []
        for day, diffs in evaluate_days(t, conn, profile, confirm, args.param, [chosen], current, threads):
            _, diff = diffs[0]
            if diff is not None:
                confirmation.append((day, diff))
        confirm_mean = statistics.mean(v for _, v in confirmation) if confirmation else None
        result = {'profile': profile.label, 'parameter': args.param, 'current': current, 'chosen': chosen,
                  'selection': stats, 'confirm_weeks': len(confirmation), 'confirm_delta': confirm_mean,
                  'note': 'One-parameter exploratory search; one-SE heuristic, no multiplicity correction.'}
        with conn:
            conn.execute('INSERT OR REPLACE INTO tuning_league VALUES (?,?)',
                         ('search:' + digest(result), encoded(result)))
        if args.save_as:
            if chosen == current or confirm_mean is None or confirm_mean <= 0:
                raise ValueError('No confirmed improvement to save.')
            if conn.execute('SELECT 1 FROM parameter_sets WHERE name=?', (args.save_as,)).fetchone():
                raise ValueError('--save-as must be a new profile name.')
            with conn:
                conn.execute('BEGIN IMMEDIATE')
                sid = dl_params.create_draft(conn, args.save_as, CopyFrom=(profile.name, profile.version))
                if args.param in profile:
                    dl_params.set_value(conn, sid, args.param, chosen)
                else:
                    dl_params.define_param(conn, sid, args.param, chosen, 'int', 'window',
                                           dl_params.WINDOW_MIN if hasattr(dl_params, 'WINDOW_MIN') else 2, 1500)
                dl_params.save_set(conn, sid)
            result['saved_profile'] = args.save_as
            result['saved_version'] = 1
        if not _quiet:
            print(json.dumps(result, indent=2, allow_nan=False))
        return result
    finally:
        conn.close()


def final_table(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS tuning_final_runs (
        id INTEGER PRIMARY KEY CHECK(id=1), status TEXT NOT NULL,
        manifest TEXT NOT NULL, result TEXT)""")


def freeze(t, args):
    import dl_params
    meta, profile = verified_build(t)
    conn = sqlite3.connect(t.TUNING_DB)
    try:
        done = {r[0][5:] for r in conn.execute("SELECT key FROM tuning_meta WHERE key LIKE 'week:%'")}
        if done != set(t.fridays()):
            raise ValueError('Freeze requires a complete full selection/confirmation build.')
        prior = conn.execute('SELECT status FROM tuning_final_runs WHERE id=1').fetchone()
        if prior and prior[0] != 'frozen':
            raise ValueError('The holdout is already used or marked contaminated.')
        baseline = dl_params.load_set(conn, args.baseline_name, args.baseline_version)
        if dict(baseline.values) == dict(profile.values):
            raise ValueError('Freeze requires a candidate different from the baseline.')
        differences = []
        dates = []
        for day in t.fridays():
            if t.block(day) != 'confirm':
                continue
            _, rows, _, _ = t.compute_week(day, baseline.name, baseline.version, t.TUNING_DB)
            delta = paired_spread(t, row_map(rows), stored_week(conn, day))
            if delta is not None:
                dates.append(day)
                differences.append(delta)
        if len(differences) < 16 or statistics.mean(differences) <= 0:
            raise ValueError('Candidate must beat the baseline on at least 16 paired confirmation weeks.')
        with conn:
            final_table(conn)
            prior = conn.execute('SELECT status FROM tuning_final_runs WHERE id=1').fetchone()
            if prior and prior[0] != 'frozen':
                raise ValueError('A final test has already started. This holdout cannot be reused.')
            manifest = {'run_key': meta['run_key'], 'input_hash': meta['input_hash'],
                        'code_hash': meta['code_hash'], 'profile_name': profile.name,
                        'profile_version': profile.version, 'profile_hash': digest(dict(profile.values)),
                        'baseline': [baseline.name, baseline.version, digest(dict(baseline.values))],
                        'confirm_weeks': len(differences), 'confirm_delta': statistics.mean(differences),
                        'confirm_interval': t.block_interval(differences, dates),
                        'exit': 'support-atr-stop, volatility-limit, day-39-time',
                        'benchmark': 'compounded daily MarketAvg less same round-trip cost',
                        'prior_exposure': 'Earlier baseline scans covered 2019–December 2026. '
                                          'This period is not fully blind.',
                        'pass': {'r4_spread': .01, 'lower_95_above': 0, 'exit_excess_above': 0},
                        'holdout': [t.HOLDOUT_START, t.HOLDOUT_END]}
            conn.execute('INSERT OR REPLACE INTO tuning_final_runs VALUES (1,?,?,NULL)',
                         ('frozen', encoded(manifest)))
        print('Frozen:', digest(manifest))
    finally:
        conn.close()


def final_test(t, args):
    if not args.confirm:
        raise ValueError('Final test requires --confirm. It consumes the holdout once.')
    meta, profile = verified_build(t)
    conn = sqlite3.connect(t.TUNING_DB)
    try:
        final_table(conn)
        row = conn.execute('SELECT status,manifest FROM tuning_final_runs WHERE id=1').fetchone()
        if not row or row[0] != 'frozen':
            raise ValueError('A frozen, unused manifest is required.')
        manifest = json.loads(row[1])
        if (manifest['run_key'] != meta['run_key'] or manifest['profile_hash'] != digest(dict(profile.values))
                or manifest['input_hash'] != meta['input_hash'] or manifest['code_hash'] != meta['code_hash']):
            raise ValueError('Frozen manifest no longer matches the build.')
        with conn:
            changed = conn.execute("UPDATE tuning_final_runs SET status='started' WHERE id=1 AND status='frozen'").rowcount
            if changed != 1:
                raise ValueError('Final test already started.')
        try:
            observations, excess, missing = [], [], 0
            other_horizons = {'r2': [], 'r8': []}
            for day in t.holdout_days():
                _, rows, _, _ = t.compute_week(day, profile.name, profile.version, t.TUNING_DB, final_test=True)
                vals = [{'x': json.loads(r[5])['baseline'], 'r2': r[6], 'r4': r[7], 'r8': r[8],
                         'trade': json.loads(r[9])} for r in rows]
                spread = t.spread(vals, 'x')
                if spread is None:
                    missing += 1
                    continue
                observations.append((day, spread))
                for horizon in other_horizons:
                    value = t.spread(vals, 'x', horizon)
                    if value is not None:
                        other_horizons[horizon].append(value)
                top = sorted(vals, key=lambda r: r['x'], reverse=True)[:len(vals)//5]
                if any(r['trade'].get('market_net') is None for r in top):
                    missing += 1
                else:
                    excess.append(statistics.mean(r['trade']['exit_net'] - r['trade']['market_net'] for r in top))
            ci = t.block_interval([v for _, v in observations], [d for d, _ in observations])
            mean = statistics.mean(v for _, v in observations) if observations else None
            market = statistics.mean(excess) if excess else None
            dev_weeks = conn.execute('SELECT COUNT(DISTINCT signal) FROM tuning_outcomes').fetchone()[0]
            fraction = len(observations) / (dev_weeks + len(observations)) if dev_weeks else 0
            passed = (missing == 0 and fraction >= .20 and len(observations) >= 16 and ci is not None
                      and mean >= .01 and ci[0] > 0 and market is not None and market > 0)
            result = {'passed': passed, 'r4_spread': mean, 'interval': ci, 'exit_excess': market,
                      'r2_spread': statistics.mean(other_horizons['r2']) if other_horizons['r2'] else None,
                      'r8_spread': statistics.mean(other_horizons['r8']) if other_horizons['r8'] else None,
                      'weeks': len(observations), 'missing_weeks_or_benchmarks': missing,
                      'eligible_holdout_fraction': fraction,
                      'manifest_hash': digest(manifest),
                      'benchmark_note': 'Daily MarketAvg proxy includes entry-day close-to-close return and exit-day close.'}
            with conn:
                conn.execute("UPDATE tuning_final_runs SET status='complete',result=? WHERE id=1", (encoded(result),))
            print(json.dumps(result, indent=2, allow_nan=False))
        except BaseException:
            with conn:
                conn.execute("UPDATE tuning_final_runs SET status='failed' WHERE id=1")
            raise
    finally:
        conn.close()


def sync(t, args):
    import dl_params
    meta, _ = verified_build(t)
    source = readonly(t.TUNING_DB)
    try:
        row = source.execute('SELECT status,manifest,result FROM tuning_final_runs WHERE id=1').fetchone()
        if not row or row[0] != 'complete' or not json.loads(row[2]).get('passed'):
            raise ValueError('A passed frozen final test is required for sync.')
        manifest = json.loads(row[1])
        if manifest['run_key'] != meta['run_key']:
            raise ValueError('Final test does not match the current build.')
        if (args.set_name, args.set_version) != (manifest['profile_name'], manifest['profile_version']):
            raise ValueError('Requested profile is not the final-tested profile.')
        profile = dl_params.load_set(source, args.set_name, args.set_version)
        if digest(dict(profile.values)) != manifest['profile_hash']:
            raise ValueError('Profile changed after final testing.')
        params = source.execute("""SELECT name,value_type,category,min_value,max_value,allowed,source,note
                                 FROM scan_parameters WHERE set_id=? ORDER BY name""",
                                (profile.set_id,)).fetchall()
    finally:
        source.close()
    master = Path(args.master_db)
    ro = readonly(master)
    try:
        existing = ro.execute('SELECT id FROM parameter_sets WHERE name=? AND version=?',
                              (args.set_name, args.set_version)).fetchone()
        if existing:
            other = dl_params.load_set(ro, args.set_name, args.set_version)
            other_params = ro.execute("""SELECT name,value_type,category,min_value,max_value,allowed,source,note
                                        FROM scan_parameters WHERE set_id=? ORDER BY name""",
                                      (other.set_id,)).fetchall()
            if dict(other.values) != dict(profile.values) or other_params != params:
                raise ValueError('Master has a conflicting profile version.')
    finally:
        ro.close()
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'exists': bool(existing), 'profile': profile.label}))
        return
    if not args.yes and input(f'Sync {profile.label} to {master}? [yes/NO] ').strip().lower() != 'yes':
        print('Sync cancelled.')
        return
    backup_dir = Path(args.backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f'datalayer_pre_sync_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid4().hex}.sqlite'
    with backup.open('xb'):
        pass
    src, dst = readonly(master), sqlite3.connect(backup)
    try:
        src.backup(dst)
    finally:
        src.close()
        dst.close()
    conn = sqlite3.connect(master)
    try:
        with conn:
            conn.execute('BEGIN IMMEDIATE')
            # Recheck under the write transaction before copying.
            found = conn.execute('SELECT id FROM parameter_sets WHERE name=? AND version=?',
                                 (args.set_name, args.set_version)).fetchone()
            if found:
                p = dl_params.load_set(conn, args.set_name, args.set_version)
                if dict(p.values) != dict(profile.values):
                    raise ValueError('Master profile changed during sync.')
            else:
                sid = dl_params.create_draft(conn, args.set_name, args.set_version)
                for name, typ, cat, lo, hi, allowed, origin, note in params:
                    dl_params.define_param(conn, sid, name, profile.get(name), typ, cat, lo, hi,
                                           allowed, Source=origin, Note=note)
                dl_params.save_set(conn, sid)
            if args.set_default:
                dl_params.set_default(conn, args.set_name, args.set_version)
        print(f'Synced {profile.label}. Backup: {backup}')
    finally:
        conn.close()
