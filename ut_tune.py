"""ShareScan tuning harness. Run from the ShareScan root. See docs/_ut_tune.md."""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import sqlite3
import statistics as stat
import sys
import threading
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

SELECT_END = '2022-12-31'
CONFIRM_START = '2023-01-01'
CONFIRM_END = '2024-11-01'
CONFIRM_LABEL_END = '2024-12-31'
HOLDOUT_START = '2025-01-03'
HOLDOUT_END = '2026-10-02'
HOLDOUT_LABEL_END = '2026-12-31'
EXCLUDED = {'CLDN.L'}
TUNING_DB = Path('database/datalayer_tuning.sqlite')
FROZEN_DB = Path('database/datalayer_frozen.sqlite')
MASTER_DB = Path('database/datalayer.sqlite')
BACKUP_DIR = Path('backups')
HORIZONS = ((10, 12), (19, 21), (37, 39))


def configure_sqlite(
    conn: sqlite3.Connection,
    *,
    cache_kb: int = 16384,
    busy_timeout_ms: int = 60000,
    synchronous: str = 'NORMAL',
    wal: bool = True,
    checkpoint_truncate: bool = False,
) -> None:
    """Apply conservative SQLite PRAGMAs suited for memory-constrained Termux runs."""
    cur = conn.cursor()
    try:
        if wal:
            cur.execute('PRAGMA journal_mode = WAL;')
        cur.execute(f'PRAGMA synchronous = {synchronous};')
        cur.execute(f'PRAGMA cache_size = -{int(cache_kb)};')
        cur.execute('PRAGMA temp_store = FILE;')
        cur.execute(f'PRAGMA busy_timeout = {int(busy_timeout_ms)};')
        if checkpoint_truncate:
            cur.execute('PRAGMA wal_checkpoint(TRUNCATE);')
    finally:
        cur.close()


class BoundedHeartbeat:
    """Emits periodic progress heartbeats so slow weeks are distinguishable from hangs."""

    def __init__(self, interval_sec: float = 45.0, get_status=None) -> None:
        self.interval_sec = float(interval_sec)
        self.get_status = get_status or (lambda: 'working')
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='ut-tune-heartbeat', daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            try:
                msg = self.get_status()
            except Exception as exc:
                msg = f'status-error: {exc}'
            print(f'[heartbeat] {msg}', flush=True)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


class BuildProgress:
    """Show activity between periodic build progress lines."""
    def __init__(self, total, first_day, heartbeat_sec, dot_sec=2.0):
        self.total = total
        self.day = first_day
        self.completed = 0
        self.started = time.monotonic()
        self.heartbeat_sec = heartbeat_sec
        self.dot_sec = min(dot_sec, heartbeat_sec)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._dots = False
        self._thread = threading.Thread(target=self._run, name='ut-tune-progress', daemon=True)

    def start(self):
        if self.total:
            self._thread.start()

    def update(self, day, completed):
        with self._lock:
            self.day, self.completed = day, completed

    def message(self, message):
        with self._lock:
            if self._dots:
                print(flush=True)
                self._dots = False
            print(message, flush=True)

    def _run(self):
        next_status = self.started + self.heartbeat_sec
        while not self._stop.wait(self.dot_sec):
            now = time.monotonic()
            with self._lock:
                if now >= next_status:
                    elapsed = now - self.started
                    eta = (_fmt_eta(elapsed * (self.total - self.completed) / self.completed)
                           if self.completed else 'calculating')
                    if self._dots:
                        print(flush=True)
                        self._dots = False
                    print(f'{self.day} completed={self.completed}/{self.total}, '
                          f'elapsed={_fmt_eta(elapsed)}, Est. remaining: {eta}', flush=True)
                    next_status = now + self.heartbeat_sec
                else:
                    print('.', end='', flush=True)
                    self._dots = True

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        with self._lock:
            if self._dots:
                print(flush=True)
                self._dots = False


def block(day: str) -> str:
    d = date.fromisoformat(day)
    if d.weekday() != 4:
        raise ValueError('Signals must be Fridays')
    if '2019-01-01' <= day <= SELECT_END:
        return 'select'
    if CONFIRM_START <= day <= CONFIRM_END:
        return 'confirm'
    if HOLDOUT_START <= day <= HOLDOUT_END:
        return 'holdout'
    raise ValueError('Date outside selection, confirmation, and holdout blocks')


def label_end(day: str) -> str:
    b = block(day)
    if b == 'select':
        return SELECT_END
    if b == 'confirm':
        return CONFIRM_LABEL_END
    return HOLDOUT_LABEL_END


def historical_block(day, segment):
    """Classify a Friday in a historical research segment, with optional confirmation."""
    start = date.fromisoformat(segment[0])
    select_end = date.fromisoformat(segment[1])
    confirm_end = date.fromisoformat(segment[2]) if segment[2] is not None else None
    d = date.fromisoformat(day)
    if (not start <= select_end < date(2019, 1, 1)
            or (confirm_end is not None and not select_end < confirm_end < date(2019, 1, 1))):
        raise ValueError('Historical segments must be ordered and end no later than 2018-12-31.')
    last = confirm_end or select_end
    if d.weekday() != 4 or not start <= d <= last:
        raise ValueError('Signal must be a Friday inside the historical segment.')
    if confirm_end is None:
        return 'select', last.isoformat()
    return ('select', select_end.isoformat()) if d <= select_end else ('confirm', confirm_end.isoformat())


def fridays():
    d = date(2019, 1, 1)
    while d.weekday() != 4:
        d += timedelta(days=1)
    while d.isoformat() <= CONFIRM_END:
        if not CONFIRM_END < d.isoformat() < HOLDOUT_START:
            yield d.isoformat()
        d += timedelta(days=7)


def signal_window(start=None, weeks=None):
    if start is None and weeks is None:
        return list(fridays())
    if start is None or weeks is None or weeks < 1:
        raise ValueError('Provide both --date and a positive --wks')
    first = date.fromisoformat(start)
    if first < date(2019, 1, 1):
        raise ValueError('Start date must be on or after 2019-01-01')
    first += timedelta(days=(4 - first.weekday()) % 7)
    last = first + timedelta(weeks=weeks - 1)
    if last > date.fromisoformat(CONFIRM_END):
        raise ValueError('Build signals must end by 2024-11-01. Use final-test for the holdout.')
    days = [(first + timedelta(weeks=i)).isoformat() for i in range(weeks)]
    if any(CONFIRM_END < d < HOLDOUT_START for d in days):
        raise ValueError('Requested signal window includes the purged gap.')
    return days


def holdout_days():
    d = date.fromisoformat(HOLDOUT_START)
    out = []
    while d.isoformat() <= HOLDOUT_END:
        out.append(d.isoformat())
        d += timedelta(weeks=1)
    return out


def positive(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def valid_trade(trade):
    """Only finite, complete outcomes may enter the tuning database."""
    valid = (isinstance(trade, dict) and isinstance(trade.get('horizons'), (list, tuple))
            and len(trade['horizons']) == len(HORIZONS)
            and all(finite_number(v) for v in trade['horizons'])
            and finite_number(trade.get('exit_net'))
            and all(finite_number(trade[k]) for k in ('entry', 'stop', 'limit', 'exit_price', 'exit_day')
                    if k in trade))
    if not valid:
        return False
    try:
        json.dumps(trade, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


def simulate(bars, support, atr, target, cost):
    """39 consecutive supplied daily bars after signal, chronological OHLC tuples."""
    if len(bars) != 39 or not all(all(positive(v) for v in row) for row in bars):
        return None
    if any(h < max(o, c, l) or l > min(o, c, h) for o, h, l, c in bars):
        return None
    if not positive(atr) or not positive(target) or not finite_number(cost) or cost < 0:
        return None
    entry = bars[0][0]
    distance = entry - support if positive(support) and 0 < entry - support <= .05 * entry else .035 * entry
    stop = entry - max(distance, atr)
    limit = entry * (1 + target)
    if stop <= 0:
        return None
    exit_day, price, reason = 39, bars[-1][3], 'time'
    for n, (o, h, l, c) in enumerate(bars, 1):
        if o <= stop or o >= limit:
            exit_day, price, reason = n, o, 'gap_stop' if o <= stop else 'gap_limit'
            break
        if l <= stop:
            exit_day, price, reason = n, stop, 'stop'
            break
        if h >= limit:
            exit_day, price, reason = n, limit, 'limit'
            break
    windows = [stat.mean(row[3] for row in bars[a - 1:b]) / entry - 1 - cost
               for a, b in HORIZONS]
    return dict(entry=entry, stop=stop, limit=limit, exit_day=exit_day,
                exit_price=price, reason=reason, exit_net=price / entry - 1 - cost,
                horizons=windows)


def spread(rows, feature, outcome='r4'):
    """Equal-weight date spread. Ties at cutoffs can reduce group sizes."""
    pairs = [(r[feature], r[outcome]) for r in rows
             if finite_number(r.get(feature)) and finite_number(r.get(outcome))]
    if len(pairs) < 10:
        return None
    pairs.sort(key=lambda p: p[0])
    k = len(pairs) // 5
    lo, hi = pairs[k - 1][0], pairs[-k][0]
    if lo >= hi:
        return None
    bottom = [v for x, v in pairs if x <= lo]
    top = [v for x, v in pairs if x >= hi]
    return stat.mean(top) - stat.mean(bottom)


def bootstrap_means(values, dates=None, draws=1000, seed=42, length=8):
    """Sample contiguous weekly blocks without bridging missing calendar weeks."""
    import numpy as np
    n = len(values)
    if n < 2 * length:
        return None
    starts = list(range(n - length + 1))
    if dates is not None:
        days = [date.fromisoformat(d) for d in dates]
        starts = [i for i in starts if (days[i + length - 1] - days[i]).days == 7 * (length - 1)]
    if not starts:
        return None
    rng = np.random.default_rng(seed)
    picks = rng.choice(starts, size=(draws, (n + length - 1) // length))
    indices = (picks[..., None] + np.arange(length)).reshape(draws, -1)[:, :n]
    return np.asarray(values, dtype=float)[indices].mean(axis=1)


def block_interval(values, dates=None, draws=1000, seed=42, length=8):
    samples = bootstrap_means(values, dates, draws, seed, length)
    if samples is None:
        return None
    import numpy as np
    return np.quantile(samples, [.025, .975]).tolist()


def _fmt_eta(seconds: float) -> str:
    if seconds <= 0 or not math.isfinite(seconds):
        return '0s'
    secs = int(round(seconds))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f'{hrs}h {mins}m {rem}s'
    if mins:
        return f'{mins}m {rem}s'
    return f'{rem}s'


def _pct_improvement(mean, start):
    if mean is None or start is None:
        return None
    if not (math.isfinite(mean) and math.isfinite(start)) or abs(start) < 1e-9:
        return None
    return (mean - start) / abs(start) * 100.0


def ensure_tuning_db():
    if TUNING_DB.exists():
        return
    if not FROZEN_DB.is_file():
        raise FileNotFoundError(f'Missing {FROZEN_DB}; run from the ShareScan root')
    TUNING_DB.parent.mkdir(parents=True, exist_ok=True)
    with TUNING_DB.open('xb'):
        pass
    src = sqlite3.connect(FROZEN_DB.resolve().as_uri() + '?mode=ro', uri=True)
    dst = sqlite3.connect(TUNING_DB)
    try:
        configure_sqlite(dst)
        src.backup(dst)
    except BaseException:
        dst.close()
        TUNING_DB.unlink(missing_ok=True)
        raise
    finally:
        src.close()
        dst.close()
    print(f'Cloned {FROZEN_DB} to {TUNING_DB}', flush=True)


def backup_tuning():
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    path = BACKUP_DIR / f'datalayer_tuning_pre_reset_{stamp}_{uuid4().hex}.sqlite'
    with path.open('xb'):
        pass
    src = sqlite3.connect(TUNING_DB.resolve().as_uri() + '?mode=ro', uri=True)
    dst = sqlite3.connect(path)
    try:
        src.backup(dst)
    finally:
        src.close()
        dst.close()
    print(f'Backed up tuning database to {path}', flush=True)


def input_fingerprint(conn):
    """Hash every input row. Of bars only the daily ones: tuning reads no others, and 15-minute bars are most of the table."""
    hashes = {}
    tables = ('bars', 'tickers', 'indicator_state', 'settings', 'parameter_sets', 'scan_parameters')
    for table in tables:
        info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        if not info:
            hashes[table] = hashlib.sha256(table.encode()).hexdigest()
            continue
        keys = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]] or [r[1] for r in info]
        order = ','.join('"' + k.replace('"', '""') + '"' for k in keys)
        where = "WHERE interval='1d'" if table == 'bars' and any(r[1] == 'interval' for r in info) else ''
        cur = conn.execute(f'SELECT * FROM "{table}" {where} ORDER BY {order}')
        h = hashlib.sha256()
        while batch := cur.fetchmany(5000):
            h.update(repr([tuple(row) for row in batch]).encode())
        hashes[table] = h.hexdigest()
    full = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    trade = hashlib.sha256(
        json.dumps({k: hashes[k] for k in ('bars', 'tickers')}, sort_keys=True).encode()
    ).hexdigest()
    return full, trade


def code_fingerprint():
    h = hashlib.sha256()
    for path in sorted(Path('.').glob('*.py')):
        h.update(path.name.encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def init_tables(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS tuning_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tuning_outcomes (
            signal TEXT NOT NULL, ticker TEXT NOT NULL, block TEXT NOT NULL,
            label_end TEXT NOT NULL, score REAL NOT NULL, features TEXT NOT NULL,
            r2 REAL NOT NULL, r4 REAL NOT NULL, r8 REAL NOT NULL, trade TEXT NOT NULL,
            PRIMARY KEY(signal,ticker));
        CREATE TABLE IF NOT EXISTS tuning_league (name TEXT PRIMARY KEY, result TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tuning_walkforward (
            signal TEXT NOT NULL, ticker TEXT NOT NULL, label_end TEXT NOT NULL,
            trade TEXT NOT NULL, PRIMARY KEY(signal,ticker));
        CREATE TABLE IF NOT EXISTS tuning_final_runs (
            id INTEGER PRIMARY KEY CHECK(id=1), status TEXT NOT NULL,
            manifest TEXT NOT NULL, result TEXT);
    """)
    prior = conn.execute("SELECT 1 FROM tuning_outcomes WHERE block='holdout' OR signal>=? LIMIT 1",
                         (HOLDOUT_START,)).fetchone()
    prior = prior or conn.execute('SELECT 1 FROM tuning_walkforward WHERE signal>=? LIMIT 1',
                                  (HOLDOUT_START,)).fetchone()
    if prior:
        conn.execute("INSERT OR IGNORE INTO tuning_final_runs VALUES (1,'contaminated','{}',NULL)")
        conn.commit()


def override_profile(profile, overrides):
    if not overrides:
        return profile
    import dl_params
    import scan_rules as sr
    values, types, categories = dict(profile.values), dict(profile.types), dict(profile.categories)
    for name, value in overrides.items():
        if name not in values:
            if name not in sr.WINDOW_PARAMS:
                raise ValueError(f'Unknown parameter override: {name}')
            dl_params.format_value('int', value, Min=sr.WINDOW_MIN, Max=sr.WINDOW_MAX)
            types[name], categories[name] = 'int', 'window'
        else:
            if types[name] not in ('int', 'float'):
                raise ValueError(f'Override must be numeric: {name}')
            dl_params.format_value(types[name], value)
        values[name] = value
    return dataclasses.replace(profile, values=MappingProxyType(values),
                               types=MappingProxyType(types), categories=MappingProxyType(categories))


def compute_week(day: str, profile_name: str, profile_version: int, db_path: Path,
                 overrides=None, final_test=False, segment=None):
    import scan
    import scan_data
    import scan_rules as sr
    import scan_tests as st
    import dl_validate

    if segment is not None:
        if final_test:
            raise ValueError('Historical research cannot run a final test.')
        b, end = historical_block(day, segment)
    else:
        if (block(day) == 'holdout') != bool(final_test):
            raise ValueError('Holdout requires explicit final-test mode.')
        b, end = block(day), label_end(day)
    ro = scan_data.open_readonly(db_path)
    configure_sqlite(ro, cache_kb=8192, wal=False)
    try:
        ro.execute('BEGIN')
        profile = override_profile(__import__('dl_params').load_set(ro, profile_name, profile_version), overrides)
        sr.check_set(profile)
        ticker_meta = {
            r['ticker']: (r['instrument_type'], r['price_unit'], r['currency'])
            for r in ro.execute('SELECT ticker, instrument_type, price_unit, currency FROM tickers')
        }
        cache = {} if final_test or segment is not None else {
            r['ticker']: (r['label_end'], r['trade'])
            for r in ro.execute(
                'SELECT ticker, label_end, trade FROM tuning_walkforward WHERE signal=?',
                (day,),
            )
        }
        limit = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        data = scan_data.collect(ro, day)
        moved = {i: w for i, w in sr.changed_windows(profile).items() if i in sr.ORDER}
        depth = max([scan.DEPTH] + [scan.rows_needed(w) for w in moved.values()])
        scored = []
        for item in data['info']:
            tk = item['ticker']
            if tk in EXCLUDED or item['status'] != 'ok' or not item['clean']:
                continue
            tab = scan.build_table(ro, tk, limit, 0., depth) if moved else None
            other = {i: sr.point_value(tab, i, w) for i, w in moved.items()} if moved and tab is not None else {}
            ev = sr.evaluate(profile, item['values'], other)
            ev['flags'] = [sr.SKIP_TO_FLAG[x] for x in ev['skip'] if x in sr.SKIP_TO_FLAG]
            if item['values'].get('Drawdown') is None:
                ev['flags'].append('NO_DRAWDOWN')
            if any(x not in sr.SKIP_TO_FLAG for x in ev['skip']):
                continue
            scored.append((item, ev))
        ranked, testrows = scan.score_ranked(ro, profile, scored, limit, lambda _: None, Meta=ticker_meta)
        ordered = sorted((i['ticker'] for i, _ in scored),
                         key=lambda tk: scan.order_key(ranked[tk], tk))
        order_score = {tk: 1 - i / max(1, len(ordered) - 1) for i, tk in enumerate(ordered)}
        features = defaultdict(dict)
        for tk, name, value, pct in testrows:
            if not name.startswith('_') and pct is not None and math.isfinite(pct):
                features[tk][name] = float(pct)
        rows, fresh = [], []
        for item, ev in scored:
            tk = item['ticker']
            for name, point in ev['points'].items():
                if point is not None:
                    features[tk][name] = float(point)
            if tk in cache:
                last, encoded = cache[tk]
                try:
                    trade = json.loads(encoded)
                except (TypeError, ValueError):
                    continue
            else:
                raw = ro.execute("""SELECT ts,open,high,low,close,row_codes,MarketAvg FROM bars
                    WHERE ticker=? AND interval='1d' AND ts>=? AND ts<? ORDER BY ts LIMIT 39""",
                    (tk, limit, (date.fromisoformat(end) + timedelta(days=1)).isoformat())).fetchall()
                if len(raw) != 39 or not all(dl_validate.is_full_row(r['row_codes']) for r in raw):
                    continue
                vals = item['values']
                vol = vals.get('Vol60')
                if not positive(vol):
                    continue
                target = min(max(st.TargetSigmas * vol / st.TradingDaysPerYear ** .5 * st.TargetRows ** .5,
                               st.TargetMin), st.TargetMax)
                meta = ticker_meta.get(tk, ('', '', ''))
                cost = scan.round_trip_cost(tk, *meta)
                trade = simulate([tuple(r[k] for k in ('open', 'high', 'low', 'close')) for r in raw],
                                 vals.get('Support'), vals.get('ATR14'), target, cost)
                if trade is None:
                    continue
                last = raw[-1]['ts'][:10]
                trade['entry_date'], trade['last_label_date'] = raw[0]['ts'][:10], last
                if final_test:
                    market = [r['MarketAvg'] for r in raw[:trade['exit_day']]]
                    market_net = (math.prod(1 + x for x in market) - 1 - cost
                        if all(finite_number(x) and x > -1 for x in market) else None)
                    trade['market_net'] = market_net if finite_number(market_net) else None
                    trade['cost'] = cost
                if not valid_trade(trade):
                    continue
                encoded = json.dumps(trade, allow_nan=False)
                fresh.append((day, tk, last, encoded))
            if not valid_trade(trade) or not finite_number(ranked[tk]['score']):
                continue
            features[tk]['baseline'] = order_score[tk]
            rows.append((day, tk, b, last, float(ranked[tk]['score']),
                         json.dumps(features[tk], allow_nan=False), *trade['horizons'], encoded))
        scored_count = len(scored)
        del data, scored, ranked, testrows, features, cache, ticker_meta
        return day, rows, fresh, scored_count
    finally:
        ro.close()


def make_pool(workers, processes):
    """Processes use every core; threads share one, so they are only the fallback."""
    if processes and workers > 1:
        try:
            return concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context('spawn')), 'processes'
        except (ImportError, NotImplementedError, OSError) as exc:
            print(f'Processes unavailable ({exc}); using threads.', flush=True)
    return concurrent.futures.ThreadPoolExecutor(max_workers=workers), 'threads'


def bounded_results(pool, jobs, limit):
    """Yield completed results while retaining at most limit futures."""
    jobs = iter(jobs)
    pending = {}
    def fill():
        while len(pending) < limit:
            try:
                job = next(jobs)
            except StopIteration:
                break
            pending[pool.submit(compute_week, *job)] = job[0]
    fill()
    try:
        while pending:
            finished, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                pending.pop(future)
                yield future.result()
            finished.clear()
            fill()
    finally:
        for future in pending:
            future.cancel()


def build(args):
    days = signal_window(args.date, args.wks)
    if args.threads < 1:
        raise ValueError('--threads must be positive')
    verbose = bool(getattr(args, 'verbose', False))
    checkpoint_every = max(1, int(getattr(args, 'checkpoint_every', 4) or 4))
    heartbeat_sec = float(getattr(args, 'heartbeat_sec', 45.0) or 45.0)

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path('.').resolve()))
    import scan
    import dl_params
    import scan_rules as sr
    import scan_data
    ensure_tuning_db()
    conn = sqlite3.connect(TUNING_DB, timeout=60)
    try:
        configure_sqlite(conn, cache_kb=16384, wal=True)
        init_tables(conn)
        old = dict(conn.execute('SELECT key,value FROM tuning_meta'))
        print('Fingerprinting inputs (runs again at the end)...', flush=True)
        fingerprint_start = time.monotonic()
        ro = scan_data.open_readonly(TUNING_DB)
        configure_sqlite(ro, cache_kb=8192, wal=False)
        try:
            ro.execute('BEGIN')
            profile = dl_params.load_set(ro, args.set_name or sr.SET_NAME, args.set_version)
            sr.check_set(profile)
            data_hash, trade_hash = input_fingerprint(ro)
        finally:
            ro.close()
        print(f'Input fingerprint: {_fmt_eta(time.monotonic() - fingerprint_start)}', flush=True)
        profile_name, profile_version = profile.name, profile.version
        code_hash = code_fingerprint()
        cache_key = hashlib.sha256(json.dumps([trade_hash, code_hash]).encode()).hexdigest()
        run_key = hashlib.sha256(json.dumps(
            [cache_key, data_hash, dict(profile.values), days], sort_keys=True).encode()).hexdigest()
        existing = conn.execute('SELECT 1 FROM tuning_outcomes LIMIT 1').fetchone()
        if args.restart and old.get('run_key') != run_key:
            raise ValueError('Cannot restart: inputs, code, profile, step, or signal window changed. Use --reset.')
        if not args.reset and not args.restart and (old or existing):
            raise ValueError('Tuning results already exist. Use --restart or --reset.')
        if args.reset:
            if old or existing:
                backup_tuning()
            conn.execute('DELETE FROM tuning_outcomes')
            conn.execute('DELETE FROM tuning_league')
            conn.execute('DELETE FROM tuning_meta')
            if old.get('cache_key') != cache_key:
                conn.execute('DELETE FROM tuning_walkforward')
                print('Walk-forward cache invalidated by changed inputs or code.', flush=True)
            else:
                print('Keeping compatible walk-forward cache.', flush=True)
            old = {}
        elif not args.restart and old.get('cache_key') != cache_key:
            conn.execute('DELETE FROM tuning_walkforward')
        meta = dict(version='3', complete='0', run_key=run_key, cache_key=cache_key,
                    signal_start=days[0], signal_end=days[-1], signal_weeks=str(len(days)),
                    profile=profile.label, profile_name=profile_name, profile_version=str(profile_version),
                    scan_version=scan.SCAN_VERSION,
                    code_hash=code_hash, input_hash=data_hash,
                    profile_values=json.dumps(dict(profile.values), sort_keys=True))
        conn.executemany('INSERT OR REPLACE INTO tuning_meta VALUES (?,?)', meta.items())
        conn.commit()
        done = {k[5:]: old[k] for k in old if k.startswith('week:')} if args.restart else set()
        pending = [d for d in days if d not in done]
        total_pending = len(pending)
        pool, kind = make_pool(args.threads, getattr(args, 'processes', False))
        print(f'{len(done)}/{len(days)} weeks already complete; {args.threads} {kind}.', flush=True)
        started = time.monotonic()
        completed = 0
        current_day = pending[0] if pending else 'done'
        progress = BuildProgress(total_pending, current_day, heartbeat_sec)
        progress.start()
        try:
            jobs = ((d, profile_name, profile_version, TUNING_DB) for d in pending)
            for day, rows, fresh, scored in bounded_results(pool, jobs, 2 * args.threads):
                current_day = day
                with conn:
                    conn.executemany('INSERT OR REPLACE INTO tuning_walkforward VALUES (?,?,?,?)', fresh)
                    conn.executemany('INSERT OR REPLACE INTO tuning_outcomes VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
                    conn.execute('INSERT OR REPLACE INTO tuning_meta VALUES (?,?)', ('week:' + day, '1'))
                    conn.execute('INSERT OR REPLACE INTO tuning_meta VALUES (?,?)',
                                 ('coverage:' + day, json.dumps({'scored': scored, 'stored': len(rows),
                                                                 'missing_outcomes': scored - len(rows)})))
                completed += 1
                progress.update(day, completed)
                if completed % checkpoint_every == 0:
                    conn.execute('PRAGMA wal_checkpoint(PASSIVE);')
                del rows, fresh
                if verbose:
                    elapsed = time.monotonic() - started
                    remaining = total_pending - completed
                    eta = _fmt_eta((elapsed / completed) * remaining) if remaining > 0 else '0s'
                    progress.message(
                        f'Testing day {day}, Est time remaining {eta} '
                        f'[{completed}/{total_pending}] scored={scored} [commit]'
                    )
        finally:
            progress.stop()
            pool.shutdown(wait=True, cancel_futures=True)
        ro = scan_data.open_readonly(TUNING_DB)
        configure_sqlite(ro, cache_kb=8192, wal=False)
        try:
            ro.execute('BEGIN')
            if input_fingerprint(ro)[0] != data_hash:
                raise ValueError('Scanner inputs changed during the run. Use --reset.')
        finally:
            ro.close()
        conn.execute("UPDATE tuning_meta SET value='1' WHERE key='complete'")
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE);')
        print(f'Complete: {TUNING_DB}', flush=True)
    finally:
        conn.close()


def _compute_report_payload(conn) -> dict:
    meta = dict(conn.execute('SELECT key,value FROM tuning_meta'))
    if meta.get('complete') != '1':
        raise ValueError('Incomplete build; rebuild into a new output file')
    grouped = defaultdict(list)
    for day, tk, b, _label_end, score, f, r2, r4, r8 in conn.execute(
        """SELECT signal,ticker,block,label_end,score,features,r2,r4,r8
           FROM tuning_outcomes
           WHERE block != 'holdout'
           ORDER BY signal,ticker"""
    ):
        if block(day) != b or b == 'holdout':
            raise ValueError('Invalid or disallowed holdout block in report()')
        features = json.loads(f)
        features.setdefault('baseline', score)
        grouped[b, day].append(dict(features, r2=r2, r4=r4, r8=r8))
    names = sorted({k for rows in grouped.values() for r in rows for k in r if k not in ('r2', 'r4', 'r8')})
    by_block = {b: [(d, rows) for (bb, d), rows in sorted(grouped.items()) if bb == b]
                for b in ('select', 'confirm')}
    results = []
    for name in names:
        item = {'name': name, 'selected': False, 'provisional': False}
        for b in ('select', 'confirm'):
            if b == 'confirm' and name != 'baseline' and not item['selected']:
                continue
            for horizon in ('r2', 'r4', 'r8'):
                observations = [(d, spread(rows, name, horizon)) for d, rows in by_block[b]]
                observations = [(d, v) for d, v in observations if v is not None]
                vals = [v for _, v in observations]
                years = defaultdict(list)
                for d, v in observations:
                    years[d[:4]].append(v)
                item[b + '_' + horizon] = dict(
                    weeks=len(vals),
                    mean=stat.mean(vals) if vals else None,
                    interval=block_interval(vals, [d for d, _ in observations]),
                    years={y: stat.mean(v) for y, v in years.items()},
                )
            if b == 'select':
                s = item['select_r4']
                item['selected'] = (
                    name != 'baseline'
                    and len(s['years']) == 4
                    and sum(v > 0 for v in s['years'].values()) >= 3
                )
        c = item.get('confirm_r4', {})
        item['provisional'] = bool(item['selected'] and c.get('mean') is not None and c['mean'] > 0)
        results.append(item)

    base = next((r for r in results if r['name'] == 'baseline'), None)
    if base:
        for r in results:
            for key, block_stats in list(r.items()):
                if not isinstance(block_stats, dict) or 'mean' not in block_stats:
                    continue
                base_stats = base.get(key)
                start = base_stats.get('mean') if isinstance(base_stats, dict) else None
                mean = block_stats['mean']
                block_stats['start'] = start
                block_stats['delta'] = (mean - start) if (mean is not None and start is not None) else None
                block_stats['pct_improvement'] = _pct_improvement(mean, start)

    window = {
        'signal_start': meta.get('signal_start'),
        'signal_end': meta.get('signal_end'),
        'signal_weeks': int(meta['signal_weeks']) if meta.get('signal_weeks') is not None else None,
        'param_step': int(meta['param_step']) if meta.get('param_step') is not None else None,
        'profile': meta.get('profile'),
    }
    coverage = {k[9:]: json.loads(v) for k, v in meta.items() if k.startswith('coverage:')}
    return {
        'note': 'Exploratory only; no holdout or multiple-testing adjustment',
        'window': window,
        'coverage': coverage,
        'results': results,
    }


def report(args):
    path = TUNING_DB.resolve(strict=True)
    conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        payload = _compute_report_payload(conn)
        print(json.dumps(payload, indent=2, allow_nan=False))
    finally:
        conn.close()


def main():
    import ut_tune_research as research
    t = sys.modules[__name__]
    p = HelpParser(description=__doc__, examples="""  python ut_tune.py --build --threads 4
  python ut_tune.py --report
  python ut_tune.py --search --param p_mom20_win_n --step-pct 20 --step-count 3 --threads 4
  python ut_tune.py --segments --all-params --start-year 1975 --end-year 1978 --step-pct 30 --step-count 25 --threads 4
  python ut_tune.py --segments --all-params --start-year 1975 --end-year 1978 --step-pct 30 --step-count 25 --threads 4 --resume
  python ut_tune.py --segments --all-params --start-year 1975 --end-year 1985 --train-years 6 --step-pct 20 --step-count 3 --threads 4
  python ut_tune.py --segments --all-params --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 20 --step-count 3 --threads 4
  python ut_tune.py --segments --all-params --start-year 1980 --end-year 1989 --train-years 6 --confirm-years 4 --step-pct 10 --step-count 3 --threads 4
  python ut_tune.py --freeze --baseline-name BASELINE --baseline-version 1
  python ut_tune.py --final-test --confirm
""")
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='Build selection and confirmation outcomes', examples='  python ut_tune.py --build --threads 4\n  python ut_tune.py --build --reset --set-name candidate --set-version 1 --threads 4')
    b.add_argument('--set-name')
    b.add_argument('--set-version', type=int)
    b.add_argument('--date', help='First signal date, rounded forward to Friday')
    b.add_argument('--wks', type=int)
    b.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 1),
                   help='Worker count, using processes by default')
    b.add_argument('--no-processes', dest='processes', action='store_false')
    b.add_argument('--verbose', action='store_true')
    b.add_argument('--heartbeat-sec', type=float, default=45.0)
    b.add_argument('--checkpoint-every', type=int, default=4, help='Passive checkpoint interval in weeks')
    mode = b.add_mutually_exclusive_group()
    mode.add_argument('--restart', action='store_true')
    mode.add_argument('--reset', action='store_true')
    sub.add_parser('report', help='Report selection and confirmation results', examples='  python ut_tune.py --report')
    search_parser = sub.add_parser('search', help='Search one parameter or sweep eligible parameters independently', examples='  python ut_tune.py --search --param p_mom20_win_n --step-pct 20 --step-count 3 --threads 4\n'
                              '  python ut_tune.py --search --step-pct 10 --step-count 2 --threads 4')
    search_parser.add_argument('--param', help='Parameter name; omit for an exploratory coordinate sweep')
    search_parser.add_argument('--param-step', type=int, default=1, help='Integer window grid spacing')
    search_parser.add_argument('--values', help='Comma-separated candidates for a single parameter')
    search_parser.add_argument('--step-pct', type=float, default=None, help='Percentage grid spacing between adjacent candidates (default 10 for sweeps)')
    search_parser.add_argument('--step-count', type=int, default=2,
                   help='Number of steps either side of the current value (default 2; up to 101 candidates total)')
    search_parser.add_argument('--step-pct-for', action='append', default=[], metavar='NAME=PCT',
                   help='Override percentage spacing for one parameter; repeat as needed')
    search_parser.add_argument('--save-as', help='Save a confirmed improvement under a new profile name')
    search_parser.add_argument('--threads', type=int, default=1, help='Concurrent search week workers (default 1)')
    search_parser.add_argument('--reset', action='store_true',
                   help='Back up and rebuild the full selection/confirmation dataset, then search')
    seg = sub.add_parser('segments', help='Historical parameter tuning over a specified period (ending by 2018); omit both year-split options to tune the full period without confirmation', examples='  python ut_tune.py --segments --all-params --start-year 1975 --end-year 1978 --step-pct 30 --step-count 25 --threads 4\n'
                              '  python ut_tune.py --segments --all-params --start-year 1975 --end-year 1978 --step-pct 30 --step-count 25 --threads 4 --save-best-as COARSE_1975\n'
                              '  python ut_tune.py --segments --all-params --set-name COARSE_1975 --set-version 1 --start-year 1978 --end-year 1980 --step-pct 25 --step-count 15 --threads 4 --save-best-as COARSE_1980\n'
                              '  python ut_tune.py --segments --all-params --start-year 1975 --end-year 1978 --step-pct 30 --step-count 25 --threads 4 --resume\n'                              '  python ut_tune.py --segments --param p_mom20_win_n --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 10 --step-count 2 --threads 4')
    seg.add_argument('--db', default=str(TUNING_DB), help='Read-only tuning database (created from frozen database if missing)')
    seg.add_argument('--set-name')
    seg.add_argument('--set-version', type=int)
    seg.add_argument('--start-year', type=int, default=1990, help='First year in the historical tuning period')
    seg.add_argument('--end-year', type=int, default=2018, help='Last year in the historical tuning period (maximum 2018)')
    seg.add_argument('--train-years', type=int, help='Training years from --start-year; if supplied alone, the remaining years through --end-year are confirmation')
    seg.add_argument('--confirm-years', type=int, help='Confirmation years per rolling fold; requires --train-years')
    seg.add_argument('--step-pct', type=float, default=20, help='Percentage spacing between adjacent candidates (default 20)')
    seg.add_argument('--step-count', type=int, default=2,
                     help='Number of steps either side of the current value (default 2; up to 101 candidates total)')
    seg.add_argument('--threads', type=int, default=1)
    seg.add_argument('--output', help='New JSON report path (default reports/historical_tune_<id>.json)')
    checkpoint_mode = seg.add_mutually_exclusive_group()
    checkpoint_mode.add_argument('--resume', action='store_true', help='Resume this run from its checkpoint beside --output')
    checkpoint_mode.add_argument('--restart', action='store_true', help='Discard this run checkpoint and start from the beginning')
    save_group = seg.add_mutually_exclusive_group()
    save_group.add_argument('--auto-save-as', help='Save one combined profile containing only independently confirmed improvements; requires --train-years')
    save_group.add_argument('--save-best-as', help='Save provisional selection winners that beat the current value by more than bootstrap SE; only for runs without confirmation')
    sg = seg.add_mutually_exclusive_group(required=True)
    sg.add_argument('--param', action='append', help='Parameter to search; repeat for more')
    sg.add_argument('--all-params', action='store_true', help='Search all eligible parameters independently (not parameter combinations)')
    fz = sub.add_parser('freeze', help='Freeze the completed full build and its exact profile', examples='  python ut_tune.py --freeze --baseline-name BASELINE --baseline-version 1')
    fz.add_argument('--baseline-name', required=True, help='Explicit comparison profile name')
    fz.add_argument('--baseline-version', type=int, required=True, help='Explicit comparison profile version')
    f = sub.add_parser('final-test', help='Consume the frozen holdout once', examples='  python ut_tune.py --final-test --confirm')
    f.add_argument('--confirm', action='store_true', help='Confirm this consumes the holdout')
    sync_parser = sub.add_parser('sync', help='Copy the exact passed profile to the master', examples='  python ut_tune.py --sync --set-name candidate --set-version 1 --dry-run')
    sync_parser.add_argument('--set-name', required=True)
    sync_parser.add_argument('--set-version', type=int, required=True)
    sync_parser.add_argument('--master-db', default=str(MASTER_DB))
    sync_parser.add_argument('--backup-dir', default=str(BACKUP_DIR))
    sync_parser.add_argument('--set-default', action='store_true')
    sync_parser.add_argument('--dry-run', action='store_true')
    sync_parser.add_argument('--yes', action='store_true')
    v2 = sub.add_parser('v2', help='V2 independent per-test research on historical folds (no profile is saved or promoted)', examples='  python ut_tune.py --v2 --list-tests\n'
                              '  python ut_tune.py --v2 --test Mom_20 --start-year 1975 --end-year 1980 --budget 9 --output reports/v2_mom20.json\n'
                              '  python ut_tune.py --v2 --all-tests --start-year 1975 --end-year 1985 --train-years 6 --confirm-years 4 --budget 16')
    v2.add_argument('--list-tests', action='store_true', help='List the 106 registry tests with their V2 purpose')
    v2.add_argument('--test', action='append', help='Registry test ID to research; repeat for more')
    v2.add_argument('--all-tests', action='store_true', help='Research every registry test independently')
    v2.add_argument('--start-year', type=int, default=1990, help='First year in the historical period')
    v2.add_argument('--end-year', type=int, default=2018, help='Last year in the historical period (maximum 2018)')
    v2.add_argument('--train-years', type=int, help='Selection years per fold starting at --start-year')
    v2.add_argument('--confirm-years', type=int, help='Confirmation years per fold; requires --train-years')
    v2.add_argument('--budget', type=int, default=16, help='Maximum candidate configurations for one test (default 16)')
    v2.add_argument('--seed', type=int, default=0, help='Seed for deterministic Sobol scrambling (default 0)')
    v2.add_argument('--step-pct', type=float, default=20.0, help='Grid spacing around the default for one-window tests')
    v2.add_argument('--resume', action='store_true', help='Continue a stored research run and skip finished evidence')
    v2.add_argument('--db', default=str(TUNING_DB), help='Read-only source database')
    v2.add_argument('--research-db', default='database/datalayer_test_research.sqlite', help='Isolated research storage database')
    v2.add_argument('--set-name')
    v2.add_argument('--set-version', type=int)
    v2.add_argument('--output', help='New JSON report path')
    v2.add_argument('--threads', type=int, default=1, help='Accepted for consistency; V2 research runs in one process')
    argv = sys.argv[1:]
    if argv and argv[0].startswith('-') and argv[0] not in ('-h', '--help', '--build', '--report', '--search', '--segments', '--freeze', '--final-test', '--sync', '--v2'):
        argv = ['build', *argv]
    args = p.parse_args(argv)
    if args.cmd == 'build':
        if args.set_version is not None and args.set_name is None:
            p.error('--set-version requires --set-name')
        if args.heartbeat_sec <= 0 or not math.isfinite(args.heartbeat_sec) or args.checkpoint_every < 1:
            p.error('Heartbeat and checkpoint intervals must be positive.')
    if args.cmd in ('search', 'segments') and not 1 <= args.step_count <= 50:
        p.error('--step-count must be an integer from 1 to 50 (at most 101 candidates).')
    if args.cmd == 'segments' and args.set_version is not None and args.set_name is None:
        p.error('--set-version requires --set-name.')
    try:
        if args.cmd == 'v2' and getattr(args, 'list_tests', False):
            import ut_tune_v2
            ut_tune_v2.run(t, args)
            return 0
        # Every tuning command starts from the same isolated working database.
        # Create it from the frozen snapshot only when it does not already exist;
        # never use or modify the live master database here.
        ensure_tuning_db()
        if args.cmd == 'build':
            build(args)
        elif args.cmd == 'report':
            report(args)
        elif args.cmd == 'search':
            research.search(t, args)
        elif args.cmd == 'segments':
            import ut_tune_segments
            ut_tune_segments.run(t, args)
        elif args.cmd == 'freeze':
            research.freeze(t, args)
        elif args.cmd == 'final-test':
            research.final_test(t, args)
        elif args.cmd == 'sync':
            research.sync(t, args)
        elif args.cmd == 'v2':
            import ut_tune_v2
            ut_tune_v2.run(t, args)
    except KeyboardInterrupt:
        print('Stopped. For builds, resume with --restart and the same options.', file=sys.stderr)
        return 130
    except (ValueError, OSError, sqlite3.Error) as exc:
        p.error(str(exc))
    return 0


if __name__ == '__main__':
    sys.exit(main())
