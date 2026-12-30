"""scan_data.py - library: read-only access to the stored indicators, shared by scan.py and ut_scan.py (Delivery 2).

Nothing here writes. collect() opens nothing itself: it takes a read-only connection and returns a plain dict with one entry per ticker:
status (ok / excluded / stale / no_daily_bars), the newest usable daily bar, its indicator values plus the ratio measures (DERIVED), the
stale distance and whether its stored indicators are current.

Usable row = every row code in dl_validate.ALLOWED_FLAGS and close not NULL (same definition as the indicators).
Stale = more than STALE_SESSIONS sessions behind the newest bar of its group; group = ticker suffix (".L" = London, none = no suffix).
A session in a group = a distinct date among the last `depth` usable rows of its tickers.
Ratio measures are computed here from stored values; they are not stored and change no stored formula.
"""
from __future__ import annotations

import re
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import dl_calc
import dl_indicators
import dl_validate

STALE_SESSIONS = 1
# name -> (numerator, denominator, subtract 1?)   value = numerator / denominator (- 1); NULL if either is NULL or the denominator is 0
DERIVED = {
    "C_SMA50": ("close", "SMA50", True),            # close vs 50-day average
    "C_SMA200": ("close", "SMA200", True),          # close vs 200-day average
    "SMA50_SMA200": ("SMA50", "SMA200", True),      # 50-day vs 200-day average
    "C_LowKnife20": ("close", "LowKnife20", True),  # bounce above the 20-day lowest close
    "C_LowRange": ("close", "LowRange", True),      # distance above the 252-day lowest close
    "ATR_pct": ("ATR14", "close", False),           # ATR14 as a fraction of close
    "MACD_pct": ("MACD", "close", False),
    "MACDHist_pct": ("MACDHist", "close", False),
}


class ExploreError(RuntimeError):
    pass


def open_readonly(Path_: str | Path) -> sqlite3.Connection:
    P = Path(Path_)
    if not P.is_file():
        raise ExploreError(f"database not found: {P}")
    Conn = sqlite3.connect(f"file:{P.resolve().as_posix()}?mode=ro", uri=True, timeout=30)
    Conn.row_factory = sqlite3.Row
    Conn.execute("PRAGMA query_only=ON")
    return Conn


def group_of(Ticker: str) -> str:
    M = re.search(r"\.([A-Za-z]{1,3})$", Ticker.strip())
    return "." + M.group(1).upper() if M else "(none)"


def latest_rows(Conn, Ticker: str, AsOfExclusive: str, Depth: int, Cols: list, FullCache=None) -> list:
    """Stream newest usable rows until Depth is reached or the history is exhausted."""
    if Depth <= 0:
        return []
    Sel = ",".join(["ts", "row_codes"] + [f'"{C}"' for C in Cols])
    Out = []
    cache = {} if FullCache is None else FullCache
    is_full = dl_validate.is_full_row
    for R in Conn.execute(
        f"SELECT {Sel} FROM bars WHERE ticker=? AND interval='1d' AND ts<? ORDER BY ts DESC",
        (Ticker, AsOfExclusive),
    ):
        rc = R["row_codes"]
        ok = cache.get(rc)
        if ok is None:
            ok = bool(is_full(rc))
            if len(cache) < 4096:
                cache[rc] = ok
        if ok and R["close"] is not None:
            Out.append(R)
        if len(Out) >= Depth:
            break
    return Out




def add_derived(Values: dict) -> dict:
    for Name, (Num, Den, Minus) in DERIVED.items():
        A, B = Values.get(Num), Values.get(Den)
        Values[Name] = None if A is None or B is None or B == 0 else A / B - (1 if Minus else 0)
    return Values


def collect(Conn, AsOf: str | None = None, Depth: int = 10) -> dict:
    """Read everything needed; returns a plain dict (no database object)."""
    Tables = {R[0] for R in Conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for N in ("bars", "tickers", "indicator_state"):
        if N not in Tables:
            raise ExploreError(f"table {N} is missing; run the Delivery 1 migration first")
    Have = {R[1] for R in Conn.execute("PRAGMA table_xinfo(bars)")}
    Missing = [C for C in dl_indicators.ALL_COLUMNS if C not in Have]
    if Missing:
        raise ExploreError("indicator columns missing from bars: " + ", ".join(Missing))
    Cols = ["close"] + list(dl_indicators.ALL_COLUMNS)
    Names = Cols + list(DERIVED)
    Limit = (date.fromisoformat(AsOf) + timedelta(days=1)).isoformat() if AsOf else "9999-12-31"
    Meta = {R["ticker"]: dict(R) for R in Conn.execute(
        "SELECT ticker, COALESCE(category,'') category, COALESCE(excluded,0) excluded, COALESCE(benchmark,'') benchmark FROM tickers")}
    BarTickers = [R[0] for R in Conn.execute("SELECT DISTINCT ticker FROM bars WHERE interval='1d' ORDER BY ticker")]
    Label, Bench = dl_calc.parameter_set_label(Conn), dl_calc.benchmark_map(Conn)
    State = {R[0]: (R[1], R[2]) for R in Conn.execute("SELECT ticker, dirty_from, calc_version FROM indicator_state WHERE interval='1d'")}
    Rows, Dates, FullCache, Coverage = {}, {}, {}, {}
    for T in BarTickers:
        L = latest_rows(Conn, T, Limit, Depth, Cols, FullCache)
        Coverage[T] = len(L)
        if L:
            Rows[T] = L[0]
            Dates.setdefault(group_of(T), set()).update(R["ts"][:10] for R in L)
    Universe = sorted(set(BarTickers) | set(Meta))
    Info = []
    for T in Universe:
        M = Meta.get(T, {"category": "(not in tickers table)", "excluded": 0, "benchmark": ""})
        G = group_of(T)
        Row = Rows.get(T)
        Status, Behind = "ok", 0
        if int(M["excluded"]) == 1:
            Status = "excluded"
        elif Row is None:
            Status = "no_daily_bars"
        else:
            Behind = sum(1 for D in Dates[G] if D > Row["ts"][:10])
            if Behind > STALE_SESSIONS:
                Status = "stale"
        Dirty, Ver = State.get(T, ("", ""))
        Clean = bool(Row is not None and not Dirty and Ver == dl_calc.calc_version(Conn, T, Bench, Label))
        Info.append({"ticker": T, "category": M["category"], "group": G, "status": Status, "behind": Behind,
                     "history_rows": Coverage.get(T, 0), "history_complete": Coverage.get(T, 0) >= Depth,
                     "date": Row["ts"][:10] if Row else "", "clean": Clean,
                     "bench_blank": (T not in Bench) or Bench.get(T) == T,
                     "values": add_derived({C: Row[C] for C in Cols}) if Row else {}})
    return {"label": Label, "as_of": AsOf or "latest", "columns": Names, "info": Info,
            "group_dates": {G: sorted(D) for G, D in Dates.items()}}
