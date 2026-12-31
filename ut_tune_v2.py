"""ut_tune_v2.py - independent per-test parameter research (V2) on historical data.

V2 treats each of the 106 scan_tests.REGISTRY tests as its own predictive entity:

  * scan_test_purpose.py gives each exact test ID a purpose (RECOVERY, FAILURE_RISK, CONTEXT, MIXED).
  * The search space of ONE test is built from its REGISTRY windows and typed parameter bounds
    (one window: a bounded grid around the default; 2-4 windows: deterministic Sobol points).
    The default configuration is always included as the baseline.
  * For each historical Friday the raw signal of the test is calculated at each candidate
    configuration, with window-specific recalculation (scan.build_table + the test formula).
  * Forward outcomes come only from bars AFTER the signal day: net return after costs (r2, r4, r8),
    market-relative return, maximum adverse excursion, stop-out, severe loss and time to recovery.
    All eligible tickers on the day are kept, not only good or selected ones. Tickers that left
    the market are not in the database: that survivorship limit stays (see docs/_reference.txt).
  * Each candidate configuration is analysed on its own: outcome separation by signal quintile,
    rank correlation, bad-trade discrimination (AUC), sample size, missingness, uncertainty
    (block bootstrap CI over weeks) and stability across folds and years.
  * Evidence is stored in a separate research database (database/datalayer_test_research.sqlite
    by default), never in the master, frozen or tuning database. No profile is saved or promoted,
    the 0-1 scanner score is untouched and info-only tests stay info-only. Cross-test redundancy,
    weight optimisation and combined calibration belong to V3.

Run it through ut_tune.py:
  python ut_tune.py --v2 --list-tests
  python ut_tune.py --v2 --test Mom_20 --start-year 1975 --end-year 1980 --budget 9 --output reports/v2_mom20.json
  python ut_tune.py --v2 --all-tests --start-year 1975 --end-year 1985 --train-years 6 --confirm-years 4 --budget 16 --threads 1
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
import statistics
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

import scan_test_purpose as purposes
import ut_tune_research as research
import ut_tune_segments as segments

RESEARCH_DB = Path("database/datalayer_test_research.sqlite")
SEVERE_LOSS = -0.10
CONT_MEASURES = ("r4", "r2", "r8", "market_rel", "mae", "recovery_days")
BAD_MEASURES = ("stop_out", "severe_loss")
SOBOL_BITS = 32
_PURPOSE_NOTE = ("Independent per-test research only. No profile is saved or promoted, the 0-1 scanner "
                 "score is unchanged and no holdout is read. Historical years end at 2018.")


# ---------------------------------------------------------------- Sobol (Joe-Kuo direction numbers)
# (degree, coefficient bits, initial m values); dim 0 is the Van der Corput bit reversal.
_JOE_KUO = (
    (1, 0, (1,)),
    (2, 1, (1, 1)),
    (3, 1, (1, 3, 1)),
    (3, 2, (1, 3, 3)),
)


def _direction_ints(dim_index):
    if dim_index == 0:
        return [1 << (SOBOL_BITS - 1 - i) for i in range(SOBOL_BITS)]
    s, a, m_init = _JOE_KUO[dim_index]
    v = [0] * SOBOL_BITS
    for i in range(min(s, SOBOL_BITS)):
        v[i] = m_init[i] << (SOBOL_BITS - 1 - i)
    for i in range(s, SOBOL_BITS):
        v[i] = v[i - s] ^ (v[i - s] >> s)
        for j in range(1, s):
            if (a >> (s - 1 - j)) & 1:
                v[i] ^= v[i - j]
    return v


def _rightmost_zero_bit(n):
    pos = 0
    while n & 1:
        n >>= 1
        pos += 1
    return pos


def sobol_points(count, dims, seed=0):
    """Deterministic scrambled Sobol points in [0, 1)^dims. Same count, dims and seed -> same points."""
    if not 1 <= dims <= len(_JOE_KUO):
        raise ValueError(f"Sobol search supports 1 to {len(_JOE_KUO)} dimensions, got {dims}.")
    if count < 1:
        return []
    dirs = [_direction_ints(d) for d in range(dims)]
    rng = random.Random(seed)
    shifts = [rng.randint(0, (1 << SOBOL_BITS) - 1) for _ in range(dims)]
    x = [0] * dims
    out = []
    scale = float(1 << SOBOL_BITS)
    for i in range(count):
        if i:
            c = _rightmost_zero_bit(i - 1)
            for d in range(dims):
                x[d] ^= dirs[d][c]
        out.append([((x[d] + shifts[d]) % (1 << SOBOL_BITS)) / scale for d in range(dims)])
    return out


# ---------------------------------------------------------------- search space
def _registry_entry(test_id):
    import scan_tests as st
    entry = {T["ID"]: T for T in st.REGISTRY}.get(test_id)
    if entry is None:
        raise ValueError(f"Unknown registry test ID: {test_id}")
    purposes.validate()
    return entry


def order_constraints(win_names):
    """Window order rules that are genuinely applicable: short < mid < long, short < long, fast < slow."""
    names = set(win_names)
    out = []
    if {"short", "mid", "long"} <= names:
        out += [("short", "mid"), ("mid", "long")]
    elif {"short", "long"} <= names:
        out += [("short", "long")]
    if {"fast", "slow", "signal"} <= names:
        out += [("fast", "slow"), ("slow", "signal")]
    elif {"fast", "slow"} <= names:
        out += [("fast", "slow")]
    return out


def config_valid(config, constraints):
    return all(config[a] < config[b] for a, b in constraints)


def window_bounds(conn, profile, test_id, win, default):
    """Typed bounds of one registry window: the profile's scan_parameters row when present, else the window limits."""
    import scan_rules as sr
    if isinstance(default, bool) or not isinstance(default, int):
        raise ValueError(f"{test_id}.{win}: only integer windows can be searched (got {default!r}).")
    lo, hi = sr.WINDOW_MIN, sr.WINDOW_MAX
    name = sr.window_param(test_id, win)
    if profile is not None and name in profile:
        row = conn.execute("SELECT value_type, min_value, max_value FROM scan_parameters WHERE set_id=? AND name=?",
                           (profile.set_id, name)).fetchone()
        if row is not None:
            typ, rlo, rhi = row
            if typ != "int":
                raise ValueError(f"{name} is {typ}; only integer windows can be searched.")
            if rlo is not None:
                lo = max(lo, int(rlo))
            if rhi is not None:
                hi = min(hi, int(rhi))
    if lo > hi:
        raise ValueError(f"{test_id}.{win}: bounds are inverted ({lo} > {hi}).")
    return lo, hi


def _single_grid(default, lo, hi, budget, step_pct):
    step = max(1, int(round(abs(default) * step_pct / 100.0)))
    vals = {default}
    k = 1
    while len(vals) < budget and k <= 500:
        added = False
        for sign in (-1, 1):
            v = default + sign * k * step
            if lo <= v <= hi and v not in vals:
                vals.add(v)
                added = True
                if len(vals) >= budget:
                    break
        if not added and default - k * step < lo and default + k * step > hi:
            break
        k += 1
    return sorted(vals)


def _map_window(u, lo, hi):
    """Map [0,1) to an integer window on a log scale (wide ranges cover small and large windows evenly)."""
    a, b = math.log(lo), math.log(hi + 1)
    v = int(round(math.exp(a + u * (b - a))))
    return min(hi, max(lo, v))


def search_space(test_id, conn, profile=None, budget=16, seed=0, step_pct=20.0):
    """Candidate configurations of ONE test, baseline (default windows) first. Deterministic for a given seed."""
    import scan_tests as st
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("--budget must be a positive integer.")
    if not math.isfinite(step_pct) or step_pct <= 0:
        raise ValueError("--step-pct must be finite and positive.")
    entry = _registry_entry(test_id)
    defaults = dict(entry["Windows"])
    if not defaults:
        return [dict(defaults)]
    if len(defaults) > 4:
        raise ValueError(f"{test_id} has {len(defaults)} windows; V2 search supports 1 to 4.")
    names = list(defaults)
    bounds = {w: window_bounds(conn, profile, test_id, w, defaults[w]) for w in names}
    constraints = order_constraints(names)
    baseline = dict(defaults)
    if not config_valid(baseline, constraints):
        raise ValueError(f"{test_id}: default windows break the order constraint {constraints}.")
    configs, seen = [baseline], {tuple(baseline[w] for w in names)}
    if len(names) == 1:
        w = names[0]
        lo, hi = bounds[w]
        for v in _single_grid(defaults[w], lo, hi, budget, step_pct):
            if v == defaults[w]:
                continue
            key = (v,)
            if key not in seen:
                seen.add(key)
                configs.append({w: v})
    else:
        limit = max(budget * 64, 512)
        for point in sobol_points(limit, len(names), seed):
            if len(configs) >= budget:
                break
            cfg = {w: _map_window(u, *bounds[w]) for w, u in zip(names, point)}
            if not config_valid(cfg, constraints):
                continue
            key = tuple(cfg[w] for w in names)
            if key in seen:
                continue
            seen.add(key)
            configs.append(cfg)
    return configs


def config_id(test_id, config):
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((test_id + "|" + text).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- forward outcomes (after the signal day)
def load_outcome(conn, ticker, day, label_end, cost):
    """Forward outcome of one ticker from the bars strictly AFTER the signal day, capped at the fold block end."""
    import dl_validate
    import scan_data
    import scan_tests as st
    import ut_tune as t
    limit = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    upper = (date.fromisoformat(label_end) + timedelta(days=1)).isoformat()
    raw = conn.execute("SELECT ts, open, high, low, close, row_codes, MarketAvg FROM bars "
                       "WHERE ticker=? AND interval='1d' AND ts>=? AND ts<? ORDER BY ts LIMIT 39",
                       (ticker, limit, upper)).fetchall()
    if len(raw) != 39 or not all(dl_validate.is_full_row(r["row_codes"]) for r in raw):
        return None
    ind = scan_data.latest_rows(conn, ticker, limit, 1, ["close", "Support", "ATR14", "Vol60"])
    if not ind:
        return None
    row = ind[0]
    vol, support, atr = row["Vol60"], row["Support"], row["ATR14"]
    if vol is None or not vol > 0:
        return None
    target = min(max(st.TargetSigmas * vol / st.TradingDaysPerYear ** 0.5 * st.TargetRows ** 0.5,
                     st.TargetMin), st.TargetMax)
    bars = [(r["open"], r["high"], r["low"], r["close"]) for r in raw]
    trade = t.simulate(bars, support, atr, target, cost)
    if trade is None or not t.valid_trade(trade):
        return None
    entry = float(trade["entry"])
    bench = [r["MarketAvg"] for r in raw[18:21]]
    market_rel = None
    if all(t.finite_number(x) and x > -1 for x in bench):
        market_rel = (statistics.mean(r["close"] for r in raw[18:21]) / entry - 1) - (math.prod(1 + x for x in bench) - 1)
    recovery_days = None
    for n, r in enumerate(raw, 1):
        if r["close"] >= entry * (1 + cost):
            recovery_days = n
            break
    return {"r2": float(trade["horizons"][0]), "r4": float(trade["horizons"][1]), "r8": float(trade["horizons"][2]),
            "exit_net": float(trade["exit_net"]), "mae": float(min(r["low"] for r in raw) / entry - 1),
            "stop_out": bool(trade["reason"] in ("stop", "gap_stop")),
            "severe_loss": bool(trade["exit_net"] <= SEVERE_LOSS),
            "recovery_days": recovery_days, "market_rel": market_rel}


def day_observations(conn, entry, configs, day, label_end, meta):
    """Raw signals of every candidate configuration and the forward outcome of every eligible ticker on one day."""
    import scan
    import scan_data
    import ut_tune as t
    limit = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    data = scan_data.collect(conn, day)
    depth = max([scan.DEPTH] + [scan.rows_needed(cfg) for cfg in configs])
    func = entry["Func"]
    rows = []
    for item in data["info"]:
        tk = item["ticker"]
        if tk in t.EXCLUDED or item["status"] != "ok" or not item["clean"]:
            continue
        cost = scan.round_trip_cost(tk, *meta.get(tk, ("", "", "")))
        table = scan.build_table(conn, tk, limit, cost, depth)
        if table is None or not len(table):
            continue
        signals = []
        for cfg in configs:
            try:
                with np.errstate(all="ignore"):
                    value = float(func(table, **cfg))
            except Exception:
                value = float("nan")
            signals.append(value if math.isfinite(value) else None)
        rows.append({"day": day, "ticker": tk, "signals": signals,
                     "outcome": load_outcome(conn, tk, day, label_end, cost)})
    return rows


# ---------------------------------------------------------------- evidence per candidate configuration
def _rank(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x, y):
    n = len(x)
    if n < 10:
        return None
    rx, ry = _rank(x), _rank(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else None


def auc(signals, bad):
    """Probability that a bad outcome has a higher raw signal than a good one (0.5 = no discrimination)."""
    pairs = list(zip(signals, bad))
    n_bad = sum(1 for _, b in pairs if b)
    n_good = len(pairs) - n_bad
    if n_bad < 2 or n_good < 2:
        return None
    ordered = sorted(pairs, key=lambda p: p[0])
    ranks = _rank([p[0] for p in ordered])
    rank_sum = sum(r for (_, b), r in zip(ordered, ranks) if b)
    return (rank_sum - n_bad * (n_bad + 1) / 2.0) / (n_bad * n_good)


def _quintile_ends(pairs):
    ordered = sorted(pairs, key=lambda p: p[0])
    k = len(ordered) // 5
    if k < 1:
        return None
    lo_x, hi_x = ordered[k - 1][0], ordered[-k][0]
    if lo_x >= hi_x:
        return None
    bottom = [y for x, y in ordered if x <= lo_x]
    top = [y for x, y in ordered if x >= hi_x]
    groups = [statistics.mean(y for _, y in ordered[i * k:(i + 1) * k]) for i in range(5)]
    return statistics.mean(top) - statistics.mean(bottom), groups


class BlockAccumulator:
    """Per-day cross-sectional evidence of one candidate configuration, accumulated over the weeks of one block."""

    def __init__(self):
        self.weeks = 0
        self.rows_with_signal = 0
        self.signal_missing = 0
        self.outcome_missing = 0
        self.cont = {name: {"dates": [], "spreads": [], "corrs": [], "quints": [[] for _ in range(5)],
                            "years": defaultdict(list)} for name in CONT_MEASURES}
        self.bad = {name: {"dates": [], "aucs": [], "diffs": [], "top": [], "bottom": [],
                           "years": defaultdict(list)} for name in BAD_MEASURES}

    def add_day(self, day, pairs, signal_missing, outcome_missing):
        self.rows_with_signal += len(pairs) + outcome_missing
        self.signal_missing += signal_missing
        self.outcome_missing += outcome_missing
        if not pairs:
            return
        self.weeks += 1
        year = day[:4]
        for name in CONT_MEASURES:
            vals = [(s, o[name]) for s, o in pairs
                    if s is not None and o.get(name) is not None and math.isfinite(o[name])]
            if len(vals) < 10:
                continue
            ends = _quintile_ends(vals)
            corr = spearman([x for x, _ in vals], [y for _, y in vals])
            if ends is not None:
                spread, groups = ends
                self.cont[name]["dates"].append(day)
                self.cont[name]["spreads"].append(spread)
                self.cont[name]["years"][year].append(spread)
                for i in range(5):
                    self.cont[name]["quints"][i].append(groups[i])
            if corr is not None:
                self.cont[name]["corrs"].append(corr)
        for name in BAD_MEASURES:
            vals = [(s, 1 if o.get(name) else 0) for s, o in pairs if s is not None and o.get(name) is not None]
            if len(vals) < 10:
                continue
            ends = _quintile_ends(vals)
            if ends is not None:
                diff, groups = ends
                self.bad[name]["dates"].append(day)
                self.bad[name]["diffs"].append(diff)
                self.bad[name]["top"].append(groups[-1])
                self.bad[name]["bottom"].append(groups[0])
                self.bad[name]["years"][year].append(diff)
            a = auc([x for x, _ in vals], [y for _, y in vals])
            if a is not None:
                self.bad[name]["aucs"].append(a)

    def metrics(self):
        out = {"weeks": self.weeks, "rows_with_signal": self.rows_with_signal,
               "signal_missing": self.signal_missing, "outcome_missing": self.outcome_missing}
        for name in CONT_MEASURES:
            item = self.cont[name]
            spreads, dates = item["spreads"], item["dates"]
            n = len(spreads)
            out[name] = {
                "weeks": n,
                "spread_mean": statistics.mean(spreads) if n else None,
                "spread_ci": research_t_interval(spreads, dates),
                "spearman_mean": statistics.mean(item["corrs"]) if item["corrs"] else None,
                "quintile_means": [statistics.mean(g) if g else None for g in item["quints"]],
                "years": {y: statistics.mean(v) for y, v in sorted(item["years"].items())},
            }
        for name in BAD_MEASURES:
            item = self.bad[name]
            n = len(item["diffs"])
            out[name] = {
                "weeks": n,
                "auc_mean": statistics.mean(item["aucs"]) if item["aucs"] else None,
                "top_bad_rate": statistics.mean(item["top"]) if item["top"] else None,
                "bottom_bad_rate": statistics.mean(item["bottom"]) if item["bottom"] else None,
                "rate_diff_mean": statistics.mean(item["diffs"]) if n else None,
                "rate_diff_ci": research_t_interval(item["diffs"], item["dates"]),
                "years": {y: statistics.mean(v) for y, v in sorted(item["years"].items())},
            }
        return out


def research_t_interval(values, dates):
    """Block bootstrap CI over weekly spreads (needs >= 16 contiguous weeks), else None."""
    import ut_tune as t
    if len(values) < 16:
        return None
    ci = t.block_interval(values, dates)
    if ci is None:
        return None
    return [float(ci[0]), float(ci[1])]


# ---------------------------------------------------------------- isolated research storage
def _protected_paths(t):
    return (Path(t.MASTER_DB), Path(t.FROZEN_DB), Path(t.TUNING_DB))


def check_research_path(path, t):
    """The research database must be separate from the master, frozen and tuning databases."""
    p = Path(path)
    for protected in _protected_paths(t):
        if p.resolve() == protected.resolve() or (p.exists() and protected.exists() and p.samefile(protected)):
            raise ValueError(f"Research storage must be separate from {protected}.")
    return p


def init_tables(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS v2_runs (
            run_key TEXT PRIMARY KEY, signature TEXT NOT NULL, meta TEXT NOT NULL, updated_utc TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS v2_configs (
            config_id TEXT PRIMARY KEY, test_id TEXT NOT NULL, purpose TEXT NOT NULL, config TEXT NOT NULL,
            baseline INTEGER NOT NULL, created_utc TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS v2_evidence (
            run_key TEXT NOT NULL, config_id TEXT NOT NULL, test_id TEXT NOT NULL, fold_index INTEGER NOT NULL,
            block TEXT NOT NULL, evidence TEXT NOT NULL, updated_utc TEXT NOT NULL,
            PRIMARY KEY (run_key, config_id, fold_index, block));
    """)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- summary of stored evidence
def _mean_or_none(values):
    vals = [v for v in values if v is not None]
    return statistics.mean(vals) if vals else None


def summarise_config(test_id, entry, config, cid, baseline, fold_rows):
    """Ranking record of one candidate configuration from its stored fold evidence."""
    purpose = purposes.purpose_of(test_id)
    sign = 1 if entry["Direction"] == 1 else -1
    select_r4 = [r["select"]["r4"]["spread_mean"] for _, r in fold_rows if r.get("select") and r["select"]["r4"]["spread_mean"] is not None]
    confirm_r4 = [r["confirm"]["r4"]["spread_mean"] for _, r in fold_rows if r.get("confirm") and r["confirm"]["r4"]["spread_mean"] is not None]
    select_auc = [r["select"]["stop_out"]["auc_mean"] for _, r in fold_rows if r.get("select") and r["select"]["stop_out"]["auc_mean"] is not None]
    confirm_auc = [r["confirm"]["stop_out"]["auc_mean"] for _, r in fold_rows if r.get("confirm") and r["confirm"]["stop_out"]["auc_mean"] is not None]
    select_weeks = sum(r["select"]["weeks"] for _, r in fold_rows if r.get("select"))
    confirm_weeks = sum(r["confirm"]["weeks"] for _, r in fold_rows if r.get("confirm"))
    sel_ci = [(r["select"]["r4"]["spread_ci"], 1) for _, r in fold_rows if r.get("select") and r["select"]["r4"]["spread_ci"]]
    conf = _mean_or_none(confirm_r4)
    sel = _mean_or_none(select_r4)
    sel_auc = _mean_or_none(select_auc)
    conf_auc = _mean_or_none(confirm_auc)
    has_confirm = confirm_weeks > 0
    aligned_sel = sel * sign if sel is not None else None
    aligned_conf = conf * sign if conf is not None else None
    ci_support = None
    if sel_ci:
        ci_support = sum(1 for (lo, hi), _ in sel_ci if (lo * sign > 0)) >= (len(sel_ci) + 1) // 2
    positive_folds = (sum(1 for v in select_r4 if v * sign > 0) >= (len(select_r4) + 1) // 2) if select_r4 else False
    if purpose == "FAILURE_RISK":
        robust = (sel_auc is not None and sel_auc >= 0.55 and positive_folds
                  and (not has_confirm or (conf_auc is not None and conf_auc >= 0.55)))
        score = sel_auc if sel_auc is not None else -1.0
    elif purpose in ("RECOVERY", "MIXED", "CONTEXT"):
        if purpose == "RECOVERY":
            ok_sign = sel is not None and aligned_sel > 0
        else:
            ok_sign = sel is not None and sel != 0 and (sum(1 for v in select_r4 if (v > 0) == (sel > 0)) >= (len(select_r4) + 1) // 2)
        robust = bool(ok_sign and positive_folds
                      and (not has_confirm or (aligned_conf is not None and aligned_conf > 0)))
        score = (aligned_sel if purpose == "RECOVERY" else abs(sel)) if sel is not None else -1.0
    else:
        raise ValueError(f"Unknown purpose {purpose}")
    quints = [r["select"]["r4"]["quintile_means"] for _, r in fold_rows if r.get("select") and r["select"]["r4"]["quintile_means"]]
    pooled_quints = []
    for i in range(5):
        vals = [q[i] for q in quints if len(q) == 5 and q[i] is not None]
        pooled_quints.append(statistics.mean(vals) if vals else None)
    empirical = None if sel is None or sel == 0 else (1 if sel > 0 else -1)
    return {
        "config_id": cid, "config": config, "baseline": bool(baseline), "purpose": purpose,
        "intended_direction": entry["Direction"], "high_value": purposes.high_value(test_id),
        "empirical_direction": empirical,
        "selection": {"weeks": select_weeks, "r4_spread_mean": sel, "aligned_r4_spread": aligned_sel,
                      "r4_spread_ci_support": ci_support, "stop_out_auc": sel_auc,
                      "severe_loss_auc": _mean_or_none([r["select"]["severe_loss"]["auc_mean"] for _, r in fold_rows
                                                        if r.get("select") and r["select"]["severe_loss"]["auc_mean"] is not None])},
        "confirm": {"weeks": confirm_weeks, "r4_spread_mean": conf, "aligned_r4_spread": aligned_conf,
                    "stop_out_auc": conf_auc}, 
        "folds": len(fold_rows),
        "quintile_means_r4": pooled_quints,
        "direction_agreement": (None if sel is None else bool((sel > 0) == (entry["Direction"] == 1))),
        "robust": bool(robust), "score": score,
        "evidence": [{"fold_index": fi, "segment": r.get("segment"), "select": r.get("select"), "confirm": r.get("confirm")}
                     for fi, r in fold_rows],
    }


def build_report(conn, run_key):
    rows = conn.execute("SELECT config_id, test_id, fold_index, block, evidence FROM v2_evidence "
                        "WHERE run_key=? ORDER BY test_id, config_id, fold_index, block", (run_key,)).fetchall()
    configs = {cid: (test_id, purpose, json.loads(cfg), bool(base)) for cid, test_id, purpose, cfg, base in
               conn.execute("SELECT c.config_id, c.test_id, c.purpose, c.config, c.baseline FROM v2_configs c "
                            "JOIN (SELECT DISTINCT config_id FROM v2_evidence WHERE run_key=?) e ON e.config_id=c.config_id",
                            (run_key,))}
    import scan_tests as st
    registry = {T["ID"]: T for T in st.REGISTRY}
    by_test = defaultdict(lambda: defaultdict(dict))
    for cid, test_id, fold_index, block, text in rows:
        by_test[test_id][cid].setdefault(fold_index, {"segment": None})[block] = json.loads(text)
    segments_by_fold = {}
    for cid, test_id, fold_index, block, text in rows:
        if block == "select":
            item = json.loads(text)
            if "segment" in item:
                segments_by_fold[fold_index] = item["segment"]
    tests_out = {}
    for test_id in sorted(by_test):
        entry = registry[test_id]
        records = []
        for cid, folds in by_test[test_id].items():
            t_id, purpose, cfg, base = configs[cid]
            fold_rows = []
            for fi in sorted(folds):
                item = folds[fi]
                seg = item.get("segment") or segments_by_fold.get(fi)
                sel = item.get("select")
                if sel is not None:
                    sel = dict(sel, segment=seg)
                con = item.get("confirm")
                if con is not None:
                    con = dict(con, segment=seg)
                fold_rows.append((fi, {"segment": seg, "select": sel, "confirm": con}))
            records.append(summarise_config(test_id, entry, cfg, cid, base, fold_rows))
        records.sort(key=lambda r: (r["robust"], r["score"], not r["baseline"]), reverse=True)
        tests_out[test_id] = {
            "purpose": purposes.purpose_of(test_id), "group": entry["Group"], "role": entry["Role"],
            "registry_direction": entry["Direction"], "default_windows": entry["Windows"],
            "robust_candidates": [r for r in records if r["robust"]],
            "configs": records,
        }
    meta = conn.execute("SELECT meta FROM v2_runs WHERE run_key=?", (run_key,)).fetchone()
    return {"run_key": run_key, "note": _PURPOSE_NOTE,
            "run": json.loads(meta[0]) if meta else {}, "tests": tests_out}


# ---------------------------------------------------------------- entry point
def run(t, args):
    import dl_params
    import scan_rules as sr
    import scan_tests as st
    import scan_data

    if getattr(args, "list_tests", False):
        for row in purposes.annotated_registry():
            print(f"{row['ID']:<32} {row['purpose']:<13} role={row['Role']:<8} dir={row['Direction']:+d}  {row['high_value']}")
        return {"listed": len(st.REGISTRY)}

    purposes.validate()
    if args.set_version is not None and args.set_name is None:
        raise ValueError("--set-version requires --set-name.")
    if args.start_year > args.end_year:
        raise ValueError("--start-year must not be after --end-year.")
    budget = int(args.budget)
    if budget < 1:
        raise ValueError("--budget must be a positive integer.")
    if not math.isfinite(args.step_pct) or args.step_pct <= 0:
        raise ValueError("--step-pct must be finite and positive.")
    seed = int(args.seed)
    if seed < 0:
        raise ValueError("--seed must be zero or positive.")
    registry_ids = [T["ID"] for T in st.REGISTRY]
    if args.all_tests:
        tests = registry_ids
    else:
        tests = [x for x in dict.fromkeys(args.test or [])]
    if not tests:
        raise ValueError("Give at least one --test ID or --all-tests.")
    unknown = [x for x in tests if x not in registry_ids]
    if unknown:
        raise ValueError("Unknown registry test ID(s): " + ", ".join(unknown))
    folds = list(segments.folds(args.start_year, args.end_year, getattr(args, "train_years", None),
                                getattr(args, "confirm_years", None)))
    if not folds:
        raise ValueError("No historical folds fit the requested years.")

    t.ensure_tuning_db()
    db = Path(args.db).resolve(strict=True)
    research_path = check_research_path(getattr(args, "research_db", RESEARCH_DB), t)
    conn = scan_data.open_readonly(db)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        profile = dl_params.load_set(conn, args.set_name or sr.SET_NAME, args.set_version)
        sr.check_set(profile)
        input_hash = t.input_fingerprint(conn)[0]
        code_hash = t.code_fingerprint()
        meta = {r["ticker"]: (r["instrument_type"], r["price_unit"], r["currency"])
                for r in conn.execute("SELECT ticker, COALESCE(instrument_type,'') instrument_type, "
                                      "COALESCE(price_unit,'') price_unit, COALESCE(currency,'') currency FROM tickers")}
        configs_by_test = {test_id: search_space(test_id, conn, profile, budget, seed, args.step_pct)
                           for test_id in tests}
        for test_id in tests:
            entry = _registry_entry(test_id)
            if any(not config_valid(cfg, order_constraints(entry["Windows"])) for cfg in configs_by_test[test_id]):
                raise ValueError(f"{test_id}: candidate configuration breaks a window order constraint.")
    finally:
        conn.close()

    signature = {"db": str(db), "input_hash": input_hash, "code_hash": code_hash, "profile": profile.label,
                 "tests": tests, "folds": folds, "budget": budget, "seed": seed, "step_pct": args.step_pct,
                 "configs": {k: v for k, v in configs_by_test.items()}, "purpose_catalogue": True}
    run_key = hashlib.sha256(research.encoded(signature).encode()).hexdigest()
    run_meta = {"status": "running", "created_utc": _now(), "profile": profile.label, "tests": tests,
                "folds": folds, "budget": budget, "seed": seed, "step_pct": args.step_pct,
                "note": _PURPOSE_NOTE}

    research_path.parent.mkdir(parents=True, exist_ok=True)
    rconn = sqlite3.connect(research_path)
    try:
        init_tables(rconn)
        stored = rconn.execute("SELECT 1 FROM v2_evidence WHERE run_key=? LIMIT 1", (run_key,)).fetchone()
        if stored and not getattr(args, "resume", False):
            raise ValueError("This V2 research run is already stored; use --resume to continue or change the tests, "
                             "years, budget or seed.")
        done = set(rconn.execute("SELECT config_id, fold_index, block FROM v2_evidence WHERE run_key=?", (run_key,)).fetchall())
        with rconn:
            rconn.execute("INSERT OR REPLACE INTO v2_runs VALUES (?,?,?,?)",
                          (run_key, research.encoded(signature), research.encoded(run_meta), _now()))
            for test_id in tests:
                for i, cfg in enumerate(configs_by_test[test_id]):
                    rconn.execute("INSERT OR IGNORE INTO v2_configs VALUES (?,?,?,?,?,?)",
                                  (config_id(test_id, cfg), test_id, purposes.purpose_of(test_id),
                                   research.encoded(cfg), 1 if i == 0 else 0, _now()))

        rconn.commit()
        dbconn = scan_data.open_readonly(db)
        try:
            dbconn.row_factory = sqlite3.Row
            for test_id in tests:
                entry = _registry_entry(test_id)
                configs = configs_by_test[test_id]
                cids = [config_id(test_id, cfg) for cfg in configs]
                for fold_index, segment in enumerate(folds):
                    start, select_end, end = segment
                    blocks = [("select", list(segments.fridays(start, select_end)), select_end)]
                    if end is not None:
                        confirm_start = (date.fromisoformat(select_end) + timedelta(days=1)).isoformat()
                        blocks.append(("confirm", list(segments.fridays(confirm_start, end)), end))
                    for block, days, label_end in blocks:
                        pending = [i for i, cid in enumerate(cids) if (cid, fold_index, block) not in done]
                        if not pending:
                            continue
                        accs = {i: BlockAccumulator() for i in pending}
                        for day in days:
                            obs = day_observations(dbconn, entry, configs, day, label_end, meta)
                            for i, acc in accs.items():
                                pairs = []
                                sig_missing = out_missing = 0
                                for row in obs:
                                    sig = row["signals"][i]
                                    if sig is None:
                                        sig_missing += 1
                                        continue
                                    out = row["outcome"]
                                    if out is None:
                                        out_missing += 1
                                        continue
                                    pairs.append((sig, out))
                                acc.add_day(day, pairs, sig_missing, out_missing)
                        with rconn:
                            for i, acc in accs.items():
                                metrics = acc.metrics()
                                metrics["segment"] = list(segment)
                                rconn.execute("INSERT OR REPLACE INTO v2_evidence VALUES (?,?,?,?,?,?,?)",
                                              (run_key, cids[i], test_id, fold_index, block,
                                               research.encoded(metrics), _now()))
                        print(f"V2 {test_id} fold {fold_index} {block}: {len(pending)} configuration(s) analysed "
                              f"over {len(days)} weeks", flush=True)
        finally:
            dbconn.close()

        run_meta["status"] = "complete"
        run_meta["completed_utc"] = _now()
        with rconn:
            rconn.execute("UPDATE v2_runs SET meta=?, updated_utc=? WHERE run_key=?",
                          (research.encoded(run_meta), _now(), run_key))
        report = build_report(rconn, run_key)
    finally:
        rconn.close()

    for test_id, item in report["tests"].items():
        robust = item["robust_candidates"]
        best = item["configs"][0] if item["configs"] else None
        if best is not None:
            sel = best["selection"]["r4_spread_mean"]
            auc_ = best["selection"]["stop_out_auc"]
            print(f"{test_id:<32} purpose={item['purpose']:<13} robust={len(robust)}/{len(item['configs'])} "
                  f"best={json.dumps(best['config'], sort_keys=True)} r4_spread={sel} stop_auc={auc_}")
    if getattr(args, "output", None):
        path = Path(args.output)
        if path.suffix.lower() != ".json" or path.exists():
            raise ValueError("--output must be a new .json file.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, allow_nan=False)
        print(f"V2 report: {path}")
    return report
