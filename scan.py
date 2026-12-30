"""scan.py - the recovery scanner (Delivery 2). SCAN_VERSION below. Reads stored indicators, writes only its own scan_* tables. Never writes bars.

  python scan.py --init                         backup, then create the scan tables and the 'recovery_score' v1 profile (once)
  python scan.py --run [--as-of YYYY-MM-DD] [--top N] [--exclude A,B] [--exclude-file F] [--set NAME [--set-version V]] [--note TEXT]
  python scan.py --view [ID] [--top N]          the watchlist of stored scan ID (no ID = the last one): best N (default 30), flagged shares left out (read-only)
  python scan.py --view [ID] --full [--info]    the full report of that scan: score parts, flagged and skipped shares
  python scan.py --look TICKER [--as-of DATE]    one share: its last 5 days and a chart of the newest day in 15-minute steps (read-only)
  python scan.py --tests [--set NAME]            list the 99 scored tests, their weights and windows
  python scan.py --clone --set recovery_score --weight ID=W --tier ID=T --direction ID=D --share TIER=X --window ID=N   save a new profile version
  python scan.py --list                         stored snapshots
Pinning and pruning old snapshots is housekeeping: python ut_scan.py --pin ID | --unpin ID | --prune --older-than 90d (it asks first).

A run scans the newest usable daily bar of every ticker (all categories in one list). Skipped, with a stored reason:
  db_excluded (tickers.excluded=1), run_excluded (your --exclude list, added to the database exclusions), stale (more than 1 session
  behind its suffix group), no_daily_bars, indicators_not_current (dirty or old calc version), and the hard exclusions of the profile
  (drawdown_crash, too_volatile, no_price_move). Every other ticker is scored and stored, not only the top N.
The watchlist of --run and --view is followed by a second pass (scan_day.py): candle and course of the last day. Never stored, never scored.
Info-only tests (scan_info.py, 16 candidate measures) are stored per scored ticker and never change score, rank or skips; --info prints them.
Score = one number, 0-1 (tier scores combined by their shares; no point penalties). Order: score, then [Poor Data] last, then net potential, then ticker A-Z.
Reuses scan_data.collect for the universe, stale rule and latest-bar values. No threshold lives in this file: see scan_rules.py.
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd

import dl_calc
import dl_db
import dl_ops
import dl_params
import scan_info as si
import scan_rules as sr
import scan_tests as st
import scan_store as ss
import scan_data
import scan_day
import scan_guard


SCAN_VERSION = "4.0"   # raise when scoring behaviour changes; stored in every snapshot (scan_snapshots.scan_version)


class ScanError(RuntimeError):
    pass


def parse_exclude(Texts=(), FilePath: str | None = None) -> tuple:
    """-> (sorted unique upper-case tickers, source text)."""
    Out, Src = set(), []
    for T in Texts or ():
        Out |= {X.upper() for X in re.split(r"[,\s]+", T) if X}
        Src.append("cli")
    if FilePath:
        P = Path(FilePath)
        if not P.is_file():
            raise ScanError(f"exclude file not found: {P}")
        for Line in P.read_text(encoding="utf-8").splitlines():
            Line = Line.split("#", 1)[0]
            Out |= {X.upper() for X in re.split(r"[,\s]+", Line) if X}
        Src.append(f"file:{P.name}")
    return sorted(Out), "+".join(Src)


# ---------------------------------------------------------------- scoring (profile recovery_score)
# Score (0-1 scale):
#   primary tier   = (weights of the seven rules passed) / (sum of the weights of the rules that could be calculated);
#                    a rule that cannot be calculated ('?') does not count against the ticker; less than MIN_PRESENT of the seven weights calculable -> [Poor Data]
#   rank tier      = weighted average of the percentile ranks (0-1, same-date scored pool, minimum MIN_POOL values) of its enabled tests;
#                    an absent rank is dropped; if less than MIN_PRESENT of the tier's weight is present the ticker is flagged [Poor Data]
#   final          = sum(share x tier score) / sum(share) over the tiers that have a score; no penalties, so it stays within 0-1
#   Score_Shadow   = plain average of the percentiles of all enabled rank tests (equal weights); stored, never ranks
#   order          = score as a percentage rounded to TIE_DECIMALS (so 0.001 on the 0-1 scale), then [Poor Data] last, then Net_Potential (largest first), then exact score, then ticker
# Weight 0 = the test is bypassed (not computed, not stored, not scored, no [Poor Data]). The values of the profile are in scan_rules.py
# (guessed start values by test group). MIN_POOL, MIN_PRESENT, TIE_DECIMALS, the target move and the cost model are those of RecoveryScan.py 72.8.
MIN_POOL, MIN_PRESENT, TIE_DECIMALS, DEPTH = 5, 0.70, 1, 900
COMMISSION_BPS, STAMP_DUTY, STAMP_SUFFIXES, STAMP_EXEMPT_TYPES = 5.0, 0.005, (".L",), ("ETF", "ETC")
FX_FEE, BASE_CCY = 0.0058, "GBP"
UNIT_CCY = {"GBp": "GBP", "GBP": "GBP", "USD": "USD", "EUR": "EUR"}
NaN = float("nan")
MAP = {"Ret_1": "Ret1", "Mom_20": "Mom20", "Mom_60": "Mom60", "Mom_120": "Mom120", "SMA_50": "SMA50", "SMA_200": "SMA200",
       "Vol_20": "Vol20", "Vol_60": "Vol60", "ATR_14": "ATR14", "High_Range": "HighRange", "Low_Range": "LowRange",
       "Drawdown": "Drawdown", "Range_Pos": "RangePos", "Beta_252": "Beta252", "Bench_Close": "BenchClose"}
COLS = ["open", "high", "low", "close", "volume"] + sorted(set(MAP.values()))


def check_profile(P) -> None:
    sr.check_set(P)


def ranked_settings(P) -> dict:
    Rew = []
    for T in sr.SCORED:
        W = P.get_float(sr.pid(T["ID"]) + "_weight")
        if W <= 0:
            continue
        Dir = 1 if P.get_text(sr.pid(T["ID"]) + "_direction") == "higher" else -1
        Rew.append((T["ID"], W, P.get_text(sr.pid(T["ID"]) + "_tier"), Dir))
    return {"shares": {Tier: P.get_float(f"share_{Tier}") for Tier in sr.TIERS}, "rewards": Rew,
            "primary_weight": sum(P.get_float(f"{I}_weight") for I in sr.ORDER)}


# ---------------------------------------------------------------- cost and target (RecoveryScan.py 72.8)
def round_trip_cost(Ticker: str, InstrumentType: str, PriceUnit: str, Currency: str = "") -> float:
    """Commission both ways; stamp duty on a .L ticker unless it is an ETF/ETC (blank or unknown type pays it);
    FX fee both ways when the currency is not GBP. Currency: price_unit, else the currency column, else the suffix (.L = GBP, other = USD)."""
    Ccy = UNIT_CCY.get(str(PriceUnit), "") or str(Currency or "").strip().upper() or ("GBP" if str(Ticker).upper().endswith(".L") else "USD")
    Cost = 2.0 * COMMISSION_BPS / 10000.0
    if str(Ticker).upper().endswith(STAMP_SUFFIXES) and str(InstrumentType or "").strip().upper() not in STAMP_EXEMPT_TYPES:
        Cost += STAMP_DUTY
    if Ccy != BASE_CCY:
        Cost += 2.0 * FX_FEE
    return Cost


def net_potential(Vol60, Cost: float) -> float:
    if Vol60 is None or not Vol60 > 0:
        return NaN
    Move = st.TargetSigmas * (Vol60 / st.TradingDaysPerYear ** 0.5) * st.TargetRows ** 0.5
    return min(max(Move, st.TargetMin), st.TargetMax) - Cost


# ---------------------------------------------------------------- one ticker's old-style table
def build_table(Ro, Ticker: str, Limit: str, Cost: float, Depth: int = DEPTH):
    """Newest Depth usable daily rows before Limit (exclusive), old column names; None when there is no usable row."""
    Rows = scan_data.latest_rows(Ro, Ticker, Limit, Depth, COLS)
    if not Rows:
        return None
    n = len(Rows)
    ncols = len(COLS)
    pick = itemgetter(*COLS)
    arr = np.array([pick(R) for R in reversed(Rows)], dtype=np.float64).reshape(n, ncols)   # None becomes NaN
    col_idx = {C: j for j, C in enumerate(COLS)}
    bench = arr[:, col_idx["BenchClose"]]
    bench_ret = np.empty(n, dtype=np.float64)
    bench_ret[0] = NaN
    if n > 1:
        prev = bench[:-1]
        curr = bench[1:]
        valid = (prev != 0.0) & np.isfinite(prev) & np.isfinite(curr)
        bench_ret[1:] = np.where(valid, curr / prev - 1.0, NaN)
    data = {
        "Open": arr[:, col_idx["open"]],
        "High": arr[:, col_idx["high"]],
        "Low": arr[:, col_idx["low"]],
        "Close": arr[:, col_idx["close"]],
        "Volume": arr[:, col_idx["volume"]],
    }
    for New, Old in MAP.items():
        data[New] = arr[:, col_idx[Old]]
    data["Bench_Ret_1"] = bench_ret
    data["Trade_Cost"] = np.full(n, float(Cost), dtype=np.float64)
    return pd.DataFrame(data, copy=False)



def rows_needed(Win: dict | None) -> int:
    """Rows a test reads: DEPTH at its default windows, more when changed windows are long."""
    return DEPTH if not Win else max(DEPTH, 3 * sum(Win.values()) + 10)


def run_tests(Table, Ids, Windows: dict | None = None) -> dict:
    """Windows {test: its windows} holds only the tests whose windows differ from the defaults. Every other test sees the same newest DEPTH rows
    as always, so changing one test's window never moves another test."""
    Out, Usual = {}, Table
    if len(Table) > DEPTH:
        Usual = Table.tail(DEPTH).copy()
        if "Bench_Ret_1" in Usual:
            Usual.iloc[0, Usual.columns.get_loc("Bench_Ret_1")] = NaN           # as in a table read with DEPTH rows: its first row has no row before it
    for I in Ids:
        Win = (Windows or {}).get(I)
        try:
            with np.errstate(all="ignore"):
                V = float(sr.BY_ID[I]["Func"](Table, **Win) if Win else sr.BY_ID[I]["Func"](Usual))
        except Exception:
            V = NaN
        Out[I] = V if math.isfinite(V) else NaN
    return Out


# ---------------------------------------------------------------- scoring pieces
def _np_rank_average(arr: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) for finite 1D float64 array, matching pandas rank(method='average')."""
    n = arr.size
    order = np.argsort(arr, kind='mergesort')
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def percentiles(Vals: dict, Rewards: list, Outside: dict | None = None) -> dict:
    # --- SPEEDUP_PATCH_V1 ---
    """Vals {ticker: {test: value}} (the pool) -> {ticker: {test: percentile 0-1}}; a test with fewer than MIN_POOL values has none.
    Outside {ticker: {test: value}} (flagged tickers, not in the pool) are placed on the pool's scale, clipped to 0..1; they never move the pool."""
    pool_keys = list(Vals.keys())
    out_keys = pool_keys + [k for k in (Outside or {}) if k not in Vals]
    Out = {T: {} for T in out_keys}
    if not pool_keys:
        return Out
    for Id, _, _, Dir in Rewards:
        raw = np.array([Vals[T].get(Id, NaN) for T in pool_keys], dtype=np.float64)
        mask = np.isfinite(raw)
        N = int(mask.sum())
        if N < MIN_POOL:
            continue
        vals_finite = raw[mask] * Dir
        if N == 1:
            pcts = np.array([0.0], dtype=np.float64)
        else:
            ranks = _np_rank_average(vals_finite)
            pcts = (ranks - 1.0) / (N - 1)
        k = 0
        for idx, T in enumerate(pool_keys):
            if mask[idx]:
                Out[T][Id] = float(pcts[k])
                k += 1
        if Outside:
            A = np.sort(vals_finite)
            for T, Vs in Outside.items():
                V = Vs.get(Id, NaN)
                if V is not None and math.isfinite(V):
                    X = V * Dir
                    left = int(np.searchsorted(A, X, side='left'))
                    right = int(np.searchsorted(A, X, side='right'))
                    pct = (left + 0.5 * (right - left)) / N
                    Out[T][Id] = float(min(max(pct, 0.0), 1.0))
    return Out


def tier_score(Pct: dict, Group: list):
    """Group [(test, weight)] -> (weighted average of the present percentiles or None, flag: less than MIN_PRESENT of the weight present)."""
    Total = sum(W for _, W in Group)
    Have = [(I, W) for I, W in Group if I in Pct]
    Present = sum(W for _, W in Have)
    if Present <= 0:
        return None, True
    return sum(Pct[I] * W for I, W in Have) / Present, Present / Total < MIN_PRESENT


def combine(Shares: dict, Tiers: dict) -> float:
    Use = {T: S for T, S in Tiers.items() if Shares.get(T, 0) > 0}
    Den = sum(Shares[T] for T in Use)
    Base = sum(Shares[T] * S for T, S in Use.items()) / Den if Den > 0 else 0.0
    return round(min(1.0, max(0.0, Base)), 8)


def order_key(R: dict, Ticker: str) -> tuple:
    Net = R["net"]
    return (1 if R.get("flags") else 0, -round(round(R["score"] * 100, 6), TIE_DECIMALS), 1 if R["poor"] else 0, -Net if math.isfinite(Net) else math.inf, -R["score"], Ticker)


def score_ranked(Ro, P, Scored: list, Limit: str, Log=print, Meta: dict | None = None) -> tuple:
    """Scored = [(info dict, rule evaluation)] of the tickers that passed the skips. -> ({ticker: result}, test rows (ticker, id, value, pct))."""
    S = ranked_settings(P)
    Rew = S["rewards"]
    Windows = sr.changed_windows(P)
    Ids = [R[0] for R in Rew]
    Depth = max([DEPTH] + [rows_needed(Windows.get(I)) for I in Ids])
    if Meta is None:
        Meta = {R[0]: (R[1], R[2], R[3]) for R in Ro.execute("SELECT ticker, COALESCE(instrument_type,''), COALESCE(price_unit,''), COALESCE(currency,'') FROM tickers")}
    T0 = time.perf_counter()
    Vals, Net = {}, {}
    for I, _ in Scored:
        Tk = I["ticker"]
        Cost = round_trip_cost(Tk, *Meta.get(Tk, ("", "", "")))
        Net[Tk] = net_potential(I["values"].get("Vol60"), Cost)
        Tab = build_table(Ro, Tk, Limit, Cost, Depth) if Ids else None
        Vals[Tk] = run_tests(Tab, Ids, Windows) if Tab is not None and len(Tab) else {X: NaN for X in Ids}
    Flagged = {I["ticker"] for I, E in Scored if set(E.get("flags", ())) & {"CRASH", "VOLATILE", "NO_MOVE"}}      # crash / volatile / no-move names are scored against the clean pool
    Pct = percentiles({T: V for T, V in Vals.items() if T not in Flagged}, Rew, {T: V for T, V in Vals.items() if T in Flagged})
    Out, Rows = {}, []
    for I, E in Scored:
        Tk = I["ticker"]
        V0 = I["values"]
        Poor = V0.get("Drawdown") is None or V0.get("ATR_pct") is None or (P.get_bool("ex_no_move") and V0.get("Ret1") is None)   # exclusion inputs missing
        Tiers = {}
        if S["primary_weight"] > 0:
            # a primary rule that cannot be calculated (None) does not count against the ticker: scored on the weight that could be judged
            Have = sum(P.get_float(f"{R}_weight") for R in sr.ORDER if E["points"].get(R) is not None)
            if Have > 0:
                Tiers["primary"] = E["score"] / Have
                Poor = Poor or Have / S["primary_weight"] < MIN_PRESENT
            else:
                Poor = True
        for Tier in sr.RANK_TIERS:
            G = [(Id, W) for Id, W, Tr, _ in Rew if Tr == Tier]
            if not G:
                continue
            Sc, Low = tier_score(Pct[Tk], G)
            if Sc is None:
                Poor = True
            else:
                Tiers[Tier] = Sc
                Poor = Poor or Low
        Have = [Pct[Tk][Id] for Id, *_ in Rew if Id in Pct[Tk]]
        Shadow = sum(Have) / len(Have) if Rew and len(Have) / len(Rew) >= MIN_PRESENT else None
        Out[Tk] = {"score": combine(S["shares"], Tiers), "poor": bool(Poor), "net": Net[Tk], "tiers": Tiers, "flags": E.get("flags", []), "shadow": Shadow}
        for Id in Ids:
            V = Vals[Tk][Id]
            Rows.append((Tk, Id, None if math.isnan(V) else V, Pct[Tk].get(Id)))
        for Name, V in (("_primary", Tiers.get("primary")), ("_secondary", Tiers.get("secondary")),
                        ("_speculative", Tiers.get("speculative")),
                        ("_shadow", Shadow), ("_net_potential", None if math.isnan(Net[Tk]) else Net[Tk])):
            Rows.append((Tk, Name, V, None))
    Log(f"Ranked scoring: {len(Rew)} rank tests enabled, {len(Scored)} tickers, "
        f"{time.perf_counter() - T0:.1f}s")
    return Out, Rows


def run_scan(Db, SetName: str = sr.SET_NAME, SetVersion: int | None = None, Exclude=(), ExcludeSource: str = "",
             Note: str = "", Log=print, AsOf: str | None = None, Force: bool = False) -> int:
    """Scan the newest bars (AsOf = ISO date: only bars up to and including that day) and store a snapshot. Returns the snapshot id.
    A run identical to the newest snapshot of the same profile (see scan_store.find_identical) is not stored again: that snapshot's id is returned
    and Log says so; Force=True stores it anyway."""
    if AsOf:
        try:
            Limit = (date.fromisoformat(AsOf) + timedelta(days=1)).isoformat()
        except ValueError:
            raise ScanError(f"--as-of must be a date like 2026-10-15, got {AsOf!r}") from None
    else:
        Limit = "9999-12-31"
    Ro = scan_data.open_readonly(Db)
    try:
        if not ss.ready(Ro):
            raise ScanError("scan tables are missing; run: python scan.py --init")
        try:
            P = dl_params.load_set(Ro, SetName, SetVersion)
            check_profile(P)
        except (dl_params.ParameterError, sr.RuleError) as Exc:
            raise ScanError(str(Exc)) from None
        Data = scan_data.collect(Ro, AsOf)
        try:
            scan_guard.report(scan_guard.recent_bad_bars(Ro, Data, Limit), Log)
        except Exception as Exc:                # report-only: a guard problem never stops a scan
            Log(f"Data guard skipped: {Exc}")
        Bench = dl_calc.benchmark_map(Ro)
        Moved = {I: W for I, W in sr.changed_windows(P).items() if I in sr.ORDER}       # primary rules on another window: not a stored indicator
        MovedDepth = max([DEPTH] + [rows_needed(W) for W in Moved.values()])
        Byt = {I["ticker"]: I for I in Data["info"]}
        Info = []
        Pending = []
        Scored, Skipped = [], []
        ExSet = {T.upper() for T in Exclude}
        for I in Data["info"]:
            Why = []
            if I["status"] == "excluded":
                Why.append("db_excluded")
            elif I["status"] != "ok":
                Why.append(I["status"])
            if I["ticker"].upper() in ExSet:
                Why.append("run_excluded")
            if not Why and not I["clean"]:
                Why.append("indicators_not_current")
            Ev = None
            if not Why:
                Tab = build_table(Ro, I["ticker"], Limit, 0.0, MovedDepth) if Moved else None
                Ev = sr.evaluate(P, I["values"], {Id: sr.point_value(Tab, Id, W) for Id, W in Moved.items()} if Moved else None)
                # crash, volatile and no-move names are flagged and ranked in block 2, not skipped
                Ev["flags"] = [sr.SKIP_TO_FLAG[X] for X in Ev["skip"] if X in sr.SKIP_TO_FLAG]
                if I["values"].get("Drawdown") is None:
                    Ev["flags"].append("NO_DRAWDOWN")
                Why += [X for X in Ev["skip"] if X not in sr.SKIP_TO_FLAG]
            if Why:
                Skipped.append((I["ticker"], ",".join(Why)))
            else:
                Scored.append((I, Ev))
                B = Bench.get(I["ticker"], "")
                BV = Byt[B]["values"] if B and B != I["ticker"] and B in Byt else None
                Info.extend((I["ticker"], K, V) for K, V in si.compute(
                    I["values"], BV, si.load_history(Ro, I["ticker"], AsOf=AsOf)).items())
        RV, TestRows = score_ranked(Ro, P, Scored, Limit, Log)
    finally:
        Ro.close()
    Known = {I["ticker"].upper() for I in Data["info"]}
    Unknown = sorted(ExSet - Known)
    Scored.sort(key=lambda X: order_key(RV[X[0]["ticker"]], X[0]["ticker"]))
    Results = [{"ticker": I["ticker"], "rank": N, "score": RV[I["ticker"]]["score"],
                "poor": RV[I["ticker"]]["poor"], "category": I["category"],
                "flags": ",".join(E.get("flags", [])),
                "bar_date": I["date"], "close": I["values"].get("close"),
                "rules": E["points"]} for N, (I, E) in enumerate(Scored, 1)]
    Dates = [I["date"] for I in Data["info"] if I["date"]]
    Meta = {"created_utc": datetime.now(timezone.utc).strftime(dl_db.FMT), "as_of_date": max(Dates) if Dates else "",
            "set_name": P.name, "set_version": P.version, "values_json": json.dumps(dict(P.values), sort_keys=True),
            "calc_label": Data["label"], "tickers_total": len(Data["info"]), "scored": len(Results), "skipped": len(Skipped),
            "poor_data": sum(1 for R in Results if R["poor"]), "exclude_list": ",".join(sorted(ExSet)),
            "exclude_source": ExcludeSource, "exclude_unknown": ",".join(Unknown), "scan_version": SCAN_VERSION}
    if not Dates:
        raise ScanError("no daily bars found; nothing to scan")
    W = dl_db.connect(Db)
    try:
        Same = None if Force else ss.find_identical(W, Meta, Results, Skipped, Info, TestRows)
        if Same is not None:
            Log(f"Identical to snapshot {Same} (same profile, engine, as-of date, exclusions, results and test values): nothing stored. Use --force to store it anyway.")
            return Same
        Sid = ss.write_snapshot(W, Meta, Results, Skipped, Info, TestRows)
        Full = (f"as-of requested {AsOf}" + (" | " + Note if Note else "")) if AsOf else Note
        if Full:
            with W:
                W.execute("UPDATE scan_snapshots SET note=? WHERE id=?", (Full, Sid))
    finally:
        W.close()
    return Sid


def _pairs(Items, What: str) -> dict:
    Out = {}
    for Text in Items or ():
        for X in re.split(r"[,\s]+", Text):
            if not X:
                continue
            if "=" not in X:
                raise ScanError(f"{What} needs NAME=VALUE, got {X!r}")
            K, V = X.split("=", 1)
            Out[K.strip()] = V.strip()
    return Out


def _test_param(Key: str, Suffix: str) -> str:
    Hit = [T for T in sr.SCORED if Key.lower() in (T["ID"].lower(), sr.pid(T["ID"]))]
    if not Hit:
        raise ScanError(f"unknown test {Key!r}; see: python scan.py --tests")
    return sr.pid(Hit[0]["ID"]) + Suffix, Hit[0]


def _window_param(Key: str, Value) -> tuple:
    """'M4_Higher_Low' or 'M2_Down_Volume_Dryup.base' and a number of rows -> (setting name, int)."""
    Id, _, Win = Key.partition(".")
    Hit = [I for I in sr.WINDOWS if Id.lower() in (I.lower(), sr.pid(I))]
    if not Hit:
        raise ScanError(f"unknown rule or test {Id!r}; see: python scan.py --tests")
    Have = sr.WINDOWS[Hit[0]]
    if not Have:
        raise ScanError(f"{Hit[0]} has no window")
    if not Win and len(Have) == 1:
        Win = next(iter(Have))
    if Win not in Have:
        raise ScanError(f"{Hit[0]} has the windows {', '.join(Have)}; write --window {Hit[0]}.{next(iter(Have))}=N")
    try:
        return sr.window_param(Hit[0], Win), int(Value)
    except ValueError:
        raise ScanError(f"window of {Key} must be a whole number of rows, got {Value!r}") from None


def clone_profile(Root: Path, DbName: str, SetName: str, SetVersion, Weights: dict, Tiers: dict, Dirs: dict, Shares: dict,
                  Log=print, Windows: dict | None = None) -> int:
    """Save a NEW version of a ranked profile with the given changes (saved sets never change). Backup first. Returns the version."""
    Changes = []
    for K, V in Weights.items():
        Name, _ = _test_param(K, "_weight")
        try:
            W = float(V)
        except ValueError:
            raise ScanError(f"weight of {K} must be a number, got {V!r}") from None
        Changes.append((Name, W))
    for K, V in Tiers.items():
        Name, T = _test_param(K, "_tier")
        if V not in sr.RANK_TIERS:
            raise ScanError(f"tier of {K}: one of {', '.join(sr.RANK_TIERS)}")
        Changes.append((Name, V))
    for K, V in Dirs.items():
        Name, T = _test_param(K, "_direction")
        if V not in ("higher", "lower"):
            raise ScanError(f"direction of {K}: higher or lower")
        Changes.append((Name, V))
    for K, V in Shares.items():
        if K not in sr.TIERS:
            raise ScanError(f"share of {K!r}: one of {', '.join(sr.TIERS)}")
        try:
            Changes.append((f"share_{K}", float(V)))
        except ValueError:
            raise ScanError(f"share of {K} must be a number, got {V!r}") from None
    Wins = [_window_param(K, V) for K, V in (Windows or {}).items()]
    if not Changes and not Wins:
        raise ScanError("nothing to change: give --weight, --tier, --direction, --share or --window")
    Conn = dl_db.connect(Root / DbName)
    try:
        with dl_ops.run_lock(Root / "download.lock", 12.0, print):
            try:
                P = dl_params.load_set(Conn, SetName, SetVersion)
                check_profile(P)
                Print = dl_ops.backup_db(Conn, Root / "backups", Path(DbName).stem, 999)
                Log("Backup:", Print)
                SetId = dl_params.create_draft(Conn, P.name, None, CopyFrom=(P.name, P.version),
                                               Description=f"copy of {P.label} with {len(Changes) + len(Wins)} change(s)")
                for Name, V in Changes:
                    dl_params.set_value(Conn, SetId, Name, V)
                for Name, V in Wins:
                    if Name in P:
                        dl_params.set_value(Conn, SetId, Name, V)
                    else:
                        dl_params.define_param(Conn, SetId, Name, V, "int", "window", sr.WINDOW_MIN, sr.WINDOW_MAX, Source="scan.py --clone",
                                               Note=f"rows; default {sr.WINDOWS[sr.WINDOW_PARAMS[Name][0]][sr.WINDOW_PARAMS[Name][1]]}")
                check_profile(dl_params.load_set(Conn, P.name, dl_params._set_row(Conn, SetId)[2], AllowDraft=True))
                dl_params.save_set(Conn, SetId)
            except (dl_params.ParameterError, sr.RuleError) as Exc:
                raise ScanError(str(Exc)) from None
            Ver = Conn.execute("SELECT version FROM parameter_sets WHERE id=?", (SetId,)).fetchone()[0]
    finally:
        Conn.close()
    Log(f"Saved {P.name} v{Ver} (from v{P.version}): " + ", ".join(f"{N}={V}" for N, V in Changes + Wins))
    return Ver


def list_tests(Db: Path, SetName: str, SetVersion, Out=print) -> None:
    Weights, Moved = {}, {}
    if Db.exists():
        Ro = scan_data.open_readonly(Db)
        try:
            P = dl_params.load_set(Ro, SetName, SetVersion)
            check_profile(P)
            Weights = {T["ID"]: (P.get_float(sr.pid(T["ID"]) + "_weight"), P.get_text(sr.pid(T["ID"]) + "_tier"),
                                 P.get_text(sr.pid(T["ID"]) + "_direction")) for T in sr.SCORED}
            Moved = sr.changed_windows(P)
            Out(f"Weights from {P.label}")
        except (dl_params.ParameterError, sr.RuleError, sqlite3.Error) as Exc:
            Out(f"No weights ({Exc}); showing the catalogue only")
        finally:
            Ro.close()
    Out(f"{'test':32}{'role':9}{'group':14}{'model':14}{'dir':>4}  weight  tier / direction    windows (rows; * = changed)")

    def Win(Id):
        Now = Moved.get(Id, sr.WINDOWS[Id])
        return " ".join(f"{K}={V}" + ("*" if V != sr.WINDOWS[Id][K] else "") for K, V in Now.items()) or "-"

    for Id in sr.ORDER:
        Out(f"{Id:32}{'Primary':9}{sr.COLUMN[Id]:14}{'':54}{Win(Id)}")
    for T in sr.SCORED:
        W = Weights.get(T["ID"])
        Out(f"{T['ID']:32}{T['Role']:9}{T['Group'][:13]:14}{T['Model'][:13]:14}{T['Direction']:>4}  "
            + (f"{W[0]:6g}  {W[1]} {W[2]}" if W else "     -").ljust(28) + Win(T["ID"]))
    Out(f"{len(sr.SCORED)} scored tests ({sum(1 for T in sr.SCORED if T['Role'] == 'Reward')} reward, "
        f"{sum(1 for T in sr.SCORED if T['Role'] == 'Penalty')} former penalty); all are rank tests; the 7 Info tests are not scored in this profile.")


def format_report(Snap: dict, Top: int = 30, Out=print, ShowInfo: bool = False) -> None:
    Res, Sk = Snap["results"], Snap["skipped_rows"]
    Out(f"FinScan scan - snapshot {Snap['id']}   as-of {Snap['as_of_date']}   profile {Snap['set_name']} v{Snap['set_version']}"
        f"   engine {Snap.get('scan_version') or '?'}   created {Snap['created_utc']} UTC" + ("   PINNED" if Snap["pinned"] else ""))
    Flg = sum(1 for R in Res if R.get("flags"))
    Out(f"Tickers {Snap['tickers_total']}: scored {Snap['scored']} (all stored" + (f"; {Snap['scored'] - Flg} main, {Flg} flagged" if Flg else "")
        + f"), skipped {Snap['skipped']}, {sr.FLAG} {Snap['poor_data']}")
    if Snap.get("converted"):
        Out("This older scan was stored on a 0-100 scale; it is shown here as 0-1.")
    if Snap["exclude_list"]:
        Out(f"Run exclude list ({Snap['exclude_source']}): {Snap['exclude_list']}")
    if Snap["exclude_unknown"]:
        Out(f"  not in the universe (ignored): {Snap['exclude_unknown']}")
    By = defaultdict(list)
    for T, Why in Sk:
        for W in Why.split(","):
            By[W].append(T)
    if By:
        Out("Skipped by reason:")
        for W in sorted(By):
            L = By[W]
            Out(f"  {W:24} {len(L):4}  " + ", ".join(L[:40]) + (f" ... (+{len(L) - 40})" if len(L) > 40 else ""))
    Main = [R for R in Res if not R.get("flags")]
    Side = [R for R in Res if R.get("flags")]
    Out("")
    Out("Rules: " + ", ".join(f"{sr.CODES[I]}={sr.COLUMN[I]}" for I in sr.ORDER) + "; . failed, ? missing")
    Rk = bool(Snap.get("tests"))
    Ext = f"{'prim':>6}{'sec':>6}{'spec':>6}{'shadow':>7}{'netpot':>8}  " if Rk else ""

    def Num(V, W, F):
        return f"{'-':>{W}}" if V is None else f"{V:{W}{F}}"

    def Block(Rows, Title):
        Show = Rows if Top <= 0 else Rows[:Top]
        Out(Title.format(n=len(Show), t=len(Rows)))
        Out(f"{'rank':>5}  {'ticker':10}{'score':>6}  {Ext}{'rules':9}{'category':26}{'date':11}{'close':>10}  flag")
        for R in Show:
            Close = "" if R["close"] is None else f"{R['close']:.4g}"
            Parts = Snap["tests"].get(R["ticker"], {}) if Rk else {}
            Cols = (Num(Parts.get("_primary", (None,))[0], 6, ".3f") + Num(Parts.get("_secondary", (None,))[0], 6, ".3f")
                    + Num(Parts.get("_speculative", (None,))[0], 6, ".3f")
                    + Num(Parts.get("_shadow", (None,))[0], 7, ".3f") + Num(Parts.get("_net_potential", (None,))[0], 8, ".3f") + "  ") if Rk else ""
            Marks = " ".join([sr.FLAG_TEXT.get(X, X) for X in R["flags"].split(",") if X] + ([sr.FLAG] if R["poor_data"] else []))
            Out(f"{R['rank']:5}  {R['ticker']:10}{R['score']:6.4f}  {Cols}{sr.marks(R['rules']):9}"
                f"{(R['category'] or '')[:25]:26}{R['bar_date']:11}{Close:>10}  {Marks}")
    Block(Main, "Top {n} of {t}:")
    if Side:
        Out("")
        Block(Side, "Flagged block - top {n} of {t} (crash, volatile, no move or no drawdown; scored against the clean pool, ranked among themselves):")
    if Rk:
        Out("prim = seven rules on a 0-1 scale; sec/spec = weighted percentile of the enabled tests; "
            "shadow = plain average percentile (never ranks); netpot = target move minus round-trip cost. '-' = none.")
    N = sum(len(V) for V in Snap.get("info", {}).values())
    Out(f"Info-only tests stored: {N} values for {len(Snap.get('info', {}))} tickers (no effect on score or rank).")
    if ShowInfo:
        Out("")
        Out("Info values of the rows above (not scored):")
        for R in (Main if Top <= 0 else Main[:Top]) + (Side if Top <= 0 else Side[:Top]):
            Vals = Snap.get("info", {}).get(R["ticker"], {})
            Out(f"{R['rank']:5}  {R['ticker']:10}" + " ".join(f"{si.SHORT[K]}={Vals[K]:.3g}" for K in si.IDS if K in Vals))


def format_view(Snap: dict, Names: dict, Top: int = 30, Out=print) -> None:
    """The watchlist: the best Top rows of one stored scan. Flagged shares (crash, volatile, no move, no drawdown) are left out."""
    Main = [R for R in Snap["results"] if not R.get("flags")]
    Show = Main if Top <= 0 else Main[:Top]
    Out(f"WATCHLIST - top {len(Show)} of {len(Main)}   data up to {Snap['as_of_date']}   scan {Snap['id']}, made {Snap['created_utc'][:16].replace('T', ' ')} UTC"
        + (f"   note: {Snap['note']}" if Snap["note"] else ""))
    if Snap.get("converted"):
        Out("This older scan was stored on a 0-100 scale; it is shown here as 0-1.")
    Out("")
    Out(f"{'#':>4}  {'ticker':10}{'name':30}{'score':>7}  {'rules':9}{'last bar':12}{'close':>10}  {'category':22}note")
    for R in Show:
        Close = "" if R["close"] is None else f"{R['close']:.4g}"
        Out(f"{R['rank']:4}  {R['ticker']:10}{(Names.get(R['ticker']) or '')[:28]:30}{R['score']:7.4f}  {sr.marks(R['rules']):9}{R['bar_date']:12}{Close:>10}  "
            f"{(R['category'] or '')[:20]:22}{sr.FLAG if R['poor_data'] else ''}".rstrip())
    Out("")
    Out("Rules passed: " + ", ".join(f"{sr.CODES[I]}={sr.COLUMN[I]}" for I in sr.ORDER) + "; . failed, ? missing")
    Out(f"Left out: {len(Snap['results']) - len(Main)} flagged, {Snap['skipped']} not scored. Full report: python scan.py --view {Snap['id']} --full")


def show_second_pass(Ro, Snap: dict, Top: int, Out=print) -> None:
    """Extra information only: a problem here never hides the watchlist or fails the scan."""
    try:
        scan_day.second_pass(Ro, Snap, Top, Out)
    except Exception as Exc:
        Out(f"Second pass skipped: {Exc}")


LAST = -1          # --view without a number


def main(Argv=None) -> int:
    Here = Path(__file__).resolve().parent
    A = HelpParser(description="FinScan recovery scanner (writes only the scan_* tables)", examples="""  python scan.py --run
  python scan.py --run --top 50 --as-of 2026-12-24
  python scan.py --view
  python scan.py --view 34 --full --info
  python scan.py --look BP.L
  python scan.py --tests
  python scan.py --clone --window p_mom20=10 --weight Mom_20=0.5
""")
    G = A.add_mutually_exclusive_group(required=True)
    G.add_argument("--init", action="store_true")
    G.add_argument("--run", action="store_true")
    G.add_argument("--view", type=int, nargs="?", const=LAST, metavar="ID", help="show the watchlist of a stored scan (no ID = the last one), flagged shares left out (read-only)")
    G.add_argument("--look", metavar="TICKER", help="one share: its last 5 days and a chart of the newest day in 15-minute steps (read-only)")
    G.add_argument("--list", action="store_true")
    G.add_argument("--tests", action="store_true", help="list the 99 scored ported tests with their weights in --set (read-only)")
    G.add_argument("--clone", action="store_true", help="save a NEW version of --set with the --weight/--tier/--direction/--share changes (backup first)")
    A.add_argument("--root", default=str(Here))
    A.add_argument("--db", default=dl_db.DB_NAME)
    A.add_argument("--top", type=int, default=30, help="rows shown in the report (0 = all); storage is never capped")
    A.add_argument("--set", dest="set_name", default=None, help=f"profile name (default and only profile: {sr.SET_NAME})")
    A.add_argument("--set-version", type=int, default=None)
    A.add_argument("--note", default="")
    A.add_argument("--force", action="store_true", help="with --run: store the snapshot even if it is identical to the newest one of the same profile")
    A.add_argument("--full", action="store_true", help="with --view: the full report, with score parts, flagged and skipped shares")
    A.add_argument("--info", action="store_true", help="with --run or --view: full report plus the Info-only test values of the rows shown")
    A.add_argument("--exclude", action="append", default=[], help="tickers to skip in this run, comma separated; repeatable")
    A.add_argument("--as-of", default=None, metavar="DATE", help="with --run or --look: only bars up to and including this date (YYYY-MM-DD)")
    A.add_argument("--weight", action="append", default=[], metavar="TEST=W", help="with --clone: new weight of a test (0 = bypass); repeatable")
    A.add_argument("--tier", action="append", default=[], metavar="TEST=TIER", help="with --clone: secondary or speculative")
    A.add_argument("--direction", action="append", default=[], metavar="TEST=DIR", help="with --clone: higher or lower")
    A.add_argument("--share", action="append", default=[], metavar="TIER=X", help="with --clone: primary, secondary or speculative share")
    A.add_argument("--window", action="append", default=[], metavar="TEST=N", help="with --clone: window in rows, TEST=N or TEST.NAME=N; --tests lists them")
    A.add_argument("--exclude-file", default=None, help="file with tickers to skip in this run (one or more per line, # comments)")
    Args = A.parse_args(Argv)
    Root = Path(Args.root)
    Db = Root / Args.db
    if Args.tests and not Db.exists():
        list_tests(Db, sr.SET_NAME, None)
        return 0
    if not Db.exists():
        print(f"No database at {Db}")
        return 1
    try:
        if Args.init:
            Conn = dl_db.connect(Db)
            try:
                with dl_ops.run_lock(Root / "download.lock", 12.0, print):
                    print("Backup:", dl_ops.backup_db(Conn, Root / "backups", Path(Args.db).stem, 999))
                    ss.migrate_scan(Conn)
            finally:
                Conn.close()
            return 0
        if Args.run:
            Ex, Src = parse_exclude(Args.exclude, Args.exclude_file)
            Sid = run_scan(Db, Args.set_name or sr.SET_NAME, Args.set_version, Ex, Src, Args.note, AsOf=Args.as_of, Force=Args.force)
            Ro = scan_data.open_readonly(Db)
            try:
                Snap = ss.load_snapshot(Ro, Sid)
                format_report(Snap, Args.top, ShowInfo=Args.info)
                show_second_pass(Ro, Snap, Args.top)
            finally:
                Ro.close()
            print(f"\nSnapshot {Sid}. See it again: python scan.py --view {Sid}")
            return 0
        if Args.look:
            if Args.as_of:
                try:
                    date.fromisoformat(Args.as_of)
                except ValueError:
                    raise ScanError(f"--as-of must be a date like 2026-10-15, got {Args.as_of!r}") from None
            Ro = scan_data.open_readonly(Db)
            try:
                if not scan_day.look(Ro, Args.look.strip().upper(), Args.as_of):
                    raise ScanError(f"no usable daily prices for {Args.look.strip().upper()}")
            finally:
                Ro.close()
            return 0
        if Args.tests:
            list_tests(Db, Args.set_name or sr.SET_NAME, Args.set_version)
            return 0
        if Args.clone:
            clone_profile(Root, Args.db, Args.set_name or sr.SET_NAME, Args.set_version, _pairs(Args.weight, "--weight"), _pairs(Args.tier, "--tier"),
                          _pairs(Args.direction, "--direction"), _pairs(Args.share, "--share"), Windows=_pairs(Args.window, "--window"))
            return 0
        if Args.list or Args.view is not None:
            Ro = scan_data.open_readonly(Db)
            try:
                if not ss.ready(Ro):
                    raise ScanError("scan tables are missing; run: python scan.py --init")
                if Args.view is not None:
                    Sid = ss.latest_id(Ro) if Args.view == LAST else Args.view
                    if Sid is None:
                        raise ScanError("no scan stored yet; run: python scan.py --run")
                    Snap = ss.load_snapshot(Ro, Sid)
                    if Args.full or Args.info:
                        format_report(Snap, Args.top, ShowInfo=Args.info)
                    else:
                        format_view(Snap, {R[0]: R[1] for R in Ro.execute("SELECT ticker, name FROM tickers")}, Args.top)
                    show_second_pass(Ro, Snap, Args.top)
                else:
                    for S in ss.list_snapshots(Ro):
                        print(f"{S['id']:4}  as-of {S['as_of_date']}  {S['set_name']} v{S['set_version']}  scored {S['scored']}  "
                              f"skipped {S['skipped']}  poor {S['poor_data']}  engine {S['scan_version'] or '?'}  {'PINNED' if S['pinned'] else ''}  {S['note']}")
            finally:
                Ro.close()
            return 0
    except ScanError as Exc:
        A.error(str(Exc))
    except (ss.ScanStoreError, scan_data.ExploreError, dl_ops.LockError,
            dl_params.ParameterError, sr.RuleError, ValueError) as Exc:
        A.error(str(Exc))


if __name__ == "__main__":
    sys.exit(main())
