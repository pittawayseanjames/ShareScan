"""dl_calc.py - works out the 33 indicators and stores them on each daily bar (definitions: dl_indicators.py).

Runs in the request waits of download.py and once after the last request.
  python dl_calc.py              recalculate only tickers marked dirty or with an outdated calc_version (--incremental means the same)
  python dl_calc.py --to-bars    recalculate every ticker
  both take --ticker X (one ticker only) and --dry-run (count the changes, write nothing)
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import hashlib
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

import dl_db
import dl_indicators
import dl_params
from dl_sessions import group_of
from dl_validate import is_full_row

BARS_CALC_VERSION = 1   # bump by hand whenever a formula or parameter in this file changes
INTERVALS = ("1d",)
TREND, MOM, VOL = (50, 200), (20, 60, 120), (20, 60)
ATR, RANGE, KNIFE, DAYS_PER_YEAR = 14, 252, 20, 252
BENCH_TOLERANCE_DAYS = 5
BENCH_CATEGORY = "Benchmark"
HERE = Path(__file__).resolve().parent
DB_FILE = Path(dl_db.DEFAULT_DB)

COLS = (["Ret1", "BenchClose", "Beta252"] + [f"SMA{W}" for W in TREND] + [f"Mom{W}" for W in MOM]
        + [f"Vol{W}" for W in VOL] + [f"ATR{ATR}", "HighRange", "LowRange", "Drawdown", "RangePos",
                                      f"LowKnife{KNIFE}"])
EXTRA_COLS = tuple(dl_indicators.PROPOSED_COLUMNS)   # Step 4, informational only
TUNING_COLS = tuple(dl_indicators.TUNING_COLUMNS)      # BenchOpen, Support: for tuning, no score reads them
BARS_COLS = COLS + list(EXTRA_COLS) + list(TUNING_COLS)   # worked out one ticker at a time
MARKET_COL = "MarketAvg"                               # worked out over all tickers of a day, after them (write_market)
SUPPORT_ROWS, SUPPORT_SKIP = 20, 2
MARKET_LIMIT, MARKET_MIN, SHARE_TYPES = 0.25, 50, ("STOCK", "INVESTMENT TRUST")
RSI_N, BB_N, BB_K, DMI_N, MACD_FAST, MACD_SLOW, MACD_SIG, VOLR_N, SEV_N = 14, 20, 2.0, 14, 12, 26, 9, 20, 20

# Step 7 (parameters from the default set). The windows are part of the stored column names (SMA50, Mom20, RSI14, BBMid20 ...),
# so a stored window that differs from the constant is REFUSED (ParameterMismatch); it would put a differently calculated
# value under the old name. The four FREE values are not in any column name and are taken from the set.
LOCKED = {"sma_short_window": TREND[0], "sma_long_window": TREND[1],
          "mom_window_1": MOM[0], "mom_window_2": MOM[1], "mom_window_3": MOM[2],
          "vol_window_1": VOL[0], "vol_window_2": VOL[1], "atr_period": ATR, "range_window": RANGE,
          "low_knife_window": KNIFE, "rsi_period": RSI_N, "bb_window": BB_N, "bb_k": BB_K, "adx_period": DMI_N,
          "macd_fast": MACD_FAST, "macd_slow": MACD_SLOW, "macd_signal": MACD_SIG,
          "vol_ratio_window": VOLR_N, "move_sev_window": SEV_N}
FREE_DEFAULTS = {"beta_min_periods": RANGE // 2, "days_per_year": DAYS_PER_YEAR,
                 "bench_tolerance_days": BENCH_TOLERANCE_DAYS, "benchmark_category": BENCH_CATEGORY}


def active_params(Conn: sqlite3.Connection) -> dict:
    """The four free values (beta_min_periods, days_per_year, bench_tolerance_days, benchmark_category) from the default
    parameter set; the constants when there is no Step 7 set. Raises dl_params.ParameterMismatch when a stored window
    differs from the fixed column names, or beta_min_periods exceeds range_window."""
    Ps = dl_params.load_default(Conn)
    Out = dict(FREE_DEFAULTS)
    if Ps is None:
        return Out
    for Name, Want in LOCKED.items():
        if Name in Ps and Ps.values[Name] != Want:
            raise dl_params.ParameterMismatch(
                f"{Ps.label}: {Name} = {Ps.values[Name]!r}, but the indicator columns are fixed at {Want!r}; "
                "a window can only change together with a new indicator catalogue")
    for Name in ("beta_min_periods", "days_per_year", "bench_tolerance_days"):
        if Name in Ps:
            Out[Name] = Ps.get_int(Name)
    if "benchmark_category" in Ps:
        Out["benchmark_category"] = Ps.get_text("benchmark_category")
    if Out["beta_min_periods"] > RANGE:
        raise dl_params.ParameterMismatch(f"{Ps.label}: beta_min_periods {Out['beta_min_periods']} is above range_window {RANGE}")
    return Out


def benchmark_map(Conn: sqlite3.Connection, Category: str | None = None) -> dict:
    """ticker -> benchmark ticker, read from the tickers table (loaded from universe.csv). Category = the category that maps
    a ticker to itself (default: benchmark_category of the default parameter set)."""
    Category = active_params(Conn)["benchmark_category"] if Category is None else Category
    Map: dict = {}
    for T, B, K in Conn.execute("SELECT ticker, COALESCE(benchmark,''), COALESCE(category,'') FROM tickers"):
        T, B, K = T.strip(), B.strip(), K.strip()
        if T and B and B != T:
            Map[T] = B
        elif T and K == Category:
            Map[T] = T
    return Map


def series_of(Bars: pd.DataFrame):
    if Bars is None or Bars.empty:
        return None
    Ok = np.array([bool(is_full_row(V)) for V in Bars["row_codes"]]) & Bars["close"].notna().to_numpy()
    S = Bars.loc[Ok].copy()
    S["ts"] = [str(X) for X in S.index]
    S.index = pd.to_datetime([X[:10] for X in S["ts"]], errors="coerce")
    S = S[S.index.notna()]
    S = S[~S.index.duplicated(keep="last")].sort_index()
    return None if S.empty else S


def build_table(S: pd.DataFrame, BenchClose, P: dict | None = None) -> pd.DataFrame:
    P = FREE_DEFAULTS if P is None else P
    Close = pd.to_numeric(S["close"], errors="coerce")
    High = pd.to_numeric(S["high"], errors="coerce")
    Low = pd.to_numeric(S["low"], errors="coerce")
    T = pd.DataFrame(index=S.index)
    T["Ret1"] = Close.pct_change(fill_method=None)
    T["BenchClose"] = BenchClose.reindex(T.index) if BenchClose is not None else np.nan
    BenchRet = T["BenchClose"].pct_change(fill_method=None)
    Half = P["beta_min_periods"]
    T["Beta252"] = (T["Ret1"].rolling(RANGE, min_periods=Half).cov(BenchRet)
                    / BenchRet.rolling(RANGE, min_periods=Half).var())
    for W in TREND:
        T[f"SMA{W}"] = Close.rolling(W).mean()
    for W in MOM:
        T[f"Mom{W}"] = Close / Close.shift(W) - 1
    for W in VOL:
        T[f"Vol{W}"] = T["Ret1"].rolling(W).std() * P["days_per_year"] ** 0.5
    Prev = Close.shift(1)
    TrueRange = pd.concat([High - Low, (High - Prev).abs(), (Low - Prev).abs()], axis=1).max(axis=1)
    T[f"ATR{ATR}"] = TrueRange.ewm(alpha=1 / ATR, adjust=False, min_periods=ATR).mean()
    T["HighRange"] = Close.rolling(RANGE).max()
    T["LowRange"] = Close.rolling(RANGE).min()
    T["Drawdown"] = Close / T["HighRange"] - 1
    T["RangePos"] = (Close - T["LowRange"]) / (T["HighRange"] - T["LowRange"])
    T[f"LowKnife{KNIFE}"] = Close.rolling(KNIFE).min()
    return T[COLS]


def _windows(A: np.ndarray, W: int) -> np.ndarray:
    """Rolling windows of length W as rows, ending at each position; NaN-padded rows before the first full window."""
    N = len(A)
    Out = np.full((N, W), np.nan)
    if N >= W:
        Out[W - 1:] = np.lib.stride_tricks.sliding_window_view(A, W)
    return Out


def _roll_mean(A: np.ndarray, W: int) -> np.ndarray:
    with np.errstate(all="ignore"):
        return _windows(A, W).mean(axis=1)


def _roll_std(A: np.ndarray, W: int, Ddof: int) -> np.ndarray:
    """Rolling standard deviation computed afresh in every window (no running sums, so no drift after a jump).
    A window whose values are all equal gives exactly 0. Any NaN in the window gives NaN."""
    X = _windows(A, W)
    with np.errstate(all="ignore"):
        Sd = X.std(axis=1, ddof=Ddof)
        Flat = X.max(axis=1) == X.min(axis=1)
    return np.where(Flat, 0.0, Sd)


def _ratio(Num, Den) -> np.ndarray:
    """Num / Den, NaN when the denominator is zero or either side is NaN. Never inf."""
    Num, Den = np.asarray(Num, float), np.asarray(Den, float)
    with np.errstate(all="ignore"):
        return np.where((Den == 0) | np.isnan(Den) | np.isnan(Num), np.nan, Num / Den)


def _wilder(X: pd.Series, N: int) -> pd.Series:
    return X.ewm(alpha=1 / N, adjust=False, min_periods=N).mean()


def build_extra(S: pd.DataFrame) -> pd.DataFrame:
    """Step 4 informational indicators on the usable series S. Definitions: dl_indicators.INDICATORS."""
    Close = pd.to_numeric(S["close"], errors="coerce")
    High = pd.to_numeric(S["high"], errors="coerce")
    Low = pd.to_numeric(S["low"], errors="coerce")
    Volume = pd.to_numeric(S["volume"], errors="coerce")
    C, V = Close.to_numpy(float), Volume.to_numpy(float)
    X = pd.DataFrame(index=S.index)
    # RSI14: Wilder smoothing of gains and losses; both zero (flat) -> NULL
    D = Close.diff()
    Gain, Loss = _wilder(D.clip(lower=0), RSI_N), _wilder((-D).clip(lower=0), RSI_N)
    Rs = _ratio(Gain, Loss)
    Rsi = 100 - 100 / (1 + Rs)
    Rsi = np.where((Loss == 0) & (Gain > 0), 100.0, Rsi)
    X["RSI14"] = np.where((Loss == 0) & (Gain == 0), np.nan, Rsi)
    # Bollinger 20, 2 (population standard deviation)
    Mid, Sd = _roll_mean(C, BB_N), _roll_std(C, BB_N, 0)
    Up, Lo = Mid + BB_K * Sd, Mid - BB_K * Sd
    X["BBMid20"], X["BBUpper20"], X["BBLower20"] = Mid, Up, Lo
    X["BBPctB20"] = _ratio(C - Lo, Up - Lo)
    X["BBWidth20"] = _ratio(Up - Lo, Mid)
    # DMI / ADX 14: Wilder smoothing; TR and DM are NULL on row 1 and wherever High, Low or the previous Close is missing
    Prev = Close.shift(1)
    Tr = pd.concat([High - Low, (High - Prev).abs(), (Low - Prev).abs()], axis=1).max(axis=1, skipna=False)
    Up_, Down_ = High.diff(), -Low.diff()
    Bad = Up_.isna() | Down_.isna()
    Pdm = pd.Series(np.where(Bad, np.nan, np.where((Up_ > Down_) & (Up_ > 0), Up_, 0.0)), index=S.index)
    Mdm = pd.Series(np.where(Bad, np.nan, np.where((Down_ > Up_) & (Down_ > 0), Down_, 0.0)), index=S.index)
    Wtr = _wilder(Tr, DMI_N)
    Pdi, Mdi = 100 * _ratio(_wilder(Pdm, DMI_N), Wtr), 100 * _ratio(_wilder(Mdm, DMI_N), Wtr)
    X["PlusDI14"], X["MinusDI14"] = Pdi, Mdi
    Dx = pd.Series(100 * _ratio(np.abs(Pdi - Mdi), Pdi + Mdi), index=S.index)
    X["ADX14"] = _wilder(Dx, DMI_N)
    # MACD 12, 26, 9: EMAs seeded with the first Close
    Fast = Close.ewm(span=MACD_FAST, adjust=False, min_periods=MACD_FAST).mean()
    Slow = Close.ewm(span=MACD_SLOW, adjust=False, min_periods=MACD_SLOW).mean()
    Macd = Fast - Slow
    Sig = Macd.ewm(span=MACD_SIG, adjust=False, min_periods=MACD_SIG).mean()
    X["MACD"], X["MACDSignal"], X["MACDHist"] = Macd, Sig, Macd - Sig
    # Volume ratio: today's volume over the mean of the last 20 volumes including today
    X["VolRatio20"] = _ratio(V, _roll_mean(V, VOLR_N))
    # Move severity: today's return over the sample std of the PREVIOUS 20 returns (excludes today)
    Ret = Close.pct_change(fill_method=None).to_numpy(float)
    Sigma = pd.Series(_roll_std(Ret, SEV_N, 1), index=S.index).shift(1).to_numpy(float)
    X["MoveSev20"] = _ratio(Ret, Sigma)
    return X[list(EXTRA_COLS)]


def build_tuning(S: pd.DataFrame, BenchOpen) -> pd.DataFrame:
    """BenchOpen and Support. Definitions: dl_indicators.INDICATORS."""
    X = pd.DataFrame(index=S.index)
    X["BenchOpen"] = np.nan if BenchOpen is None else BenchOpen
    X["Support"] = pd.to_numeric(S["close"], errors="coerce").shift(SUPPORT_SKIP).rolling(SUPPORT_ROWS - SUPPORT_SKIP).min()
    return X[list(TUNING_COLS)]


def bench_close(B, Index: pd.DatetimeIndex, Tolerance: int = BENCH_TOLERANCE_DAYS):
    """Close of the benchmark series B (series_of) for each date of Index; an earlier one when it did not trade, at most Tolerance days old."""
    L = pd.DataFrame({"d": Index})
    R = pd.DataFrame({"d": B.index, "b": pd.to_numeric(B["close"], errors="coerce").to_numpy()})
    M = pd.merge_asof(L.sort_values("d"), R.sort_values("d"), on="d", direction="backward",
                      tolerance=pd.Timedelta(days=Tolerance))
    return pd.Series(M["b"].to_numpy(), index=M["d"])


def bars_missing_columns(Conn: sqlite3.Connection) -> list:
    Have = {R[1] for R in Conn.execute("PRAGMA table_xinfo(bars)")}
    return [C for C in BARS_COLS if C not in Have]


def _finite(V):
    return None if V is None or not np.isfinite(V) else float(V)


def core_values(Conn: sqlite3.Connection, Ticker: str, Interval: str = "1d", P: dict | None = None) -> dict:
    """ts -> tuple of BARS_COLS values (core, then Step 4) for every valid, full row. Core maths: build_table."""
    P = active_params(Conn) if P is None else P
    S = series_of(dl_db.load_bars(Conn, Ticker, Interval))
    if S is None:
        return {}
    Bench = benchmark_map(Conn, P["benchmark_category"]).get(Ticker)
    BClose = BOpen = None
    B = S if Bench == Ticker else (series_of(dl_db.load_bars(Conn, Bench, INTERVALS[0])) if Bench else None)
    if B is not None:
        BClose = pd.to_numeric(S["close"], errors="coerce") if B is S else bench_close(B, S.index, P["bench_tolerance_days"])
        BOpen = pd.to_numeric(B["open"], errors="coerce").reindex(S.index)
    New = pd.concat([build_table(S, BClose, P), build_extra(S), build_tuning(S, BOpen)], axis=1)[BARS_COLS]
    return {Ts: tuple(_finite(V) for V in Row) for Ts, Row in zip(S["ts"], New.to_numpy(float))}


def _same(A: tuple, B: tuple) -> bool:
    return all((X is None and Y is None) or (X is not None and Y is not None
                                              and math.isclose(X, Y, rel_tol=1e-9, abs_tol=1e-12))
               for X, Y in zip(A, B))


def write_core(Conn: sqlite3.Connection, Ticker: str, Interval: str = "1d", DryRun: bool = False) -> int:
    """Full recalculation of one ticker into bars (core + Step 4 columns). Only the indicator columns are written, and only where
    the stored value differs; rows that are not valid full rows get NULL. Returns rows changed."""
    if Interval not in INTERVALS:
        raise ValueError(f"indicators are calculated for {INTERVALS} only, not {Interval!r}")
    Missing = bars_missing_columns(Conn)
    if Missing:
        raise RuntimeError(f"bars lacks indicator columns {Missing}; run dl_migrate.py first")
    Want = core_values(Conn, Ticker, Interval)
    Names = ",".join(chr(34) + C + chr(34) for C in BARS_COLS)
    Blank = (None,) * len(BARS_COLS)
    Todo = []
    for R in Conn.execute(f"SELECT ts, {Names} FROM bars WHERE ticker=? AND interval=?", (Ticker, Interval)).fetchall():
        Ts, Cur = R[0], tuple(R)[1:]
        New = Want.get(Ts, Blank)
        if not _same(Cur, New):
            Todo.append(New + (Ticker, Interval, Ts))
    if not DryRun:
        Sets = ",".join(f'"{C}"=?' for C in BARS_COLS)
        with Conn:
            if Todo:
                Conn.executemany(f"UPDATE bars SET {Sets} WHERE ticker=? AND interval=? AND ts=?", Todo)
            if dl_db._has_table(Conn, "indicator_state"):
                _set_state(Conn, Ticker, Interval, None, calc_version(Conn, Ticker))
                if Todo:
                    dl_db.mark_indicators_dirty(Conn, *dl_db.MARKET_KEY, min(R[-1] for R in Todo))
    return len(Todo)


def write_all(Conn: sqlite3.Connection, Tickers=None, Interval: str = "1d", DryRun: bool = False,
              Log=print, Halt=lambda: False) -> dict:
    """One transaction per ticker, so an interrupted run can simply be started again."""
    if Tickers is None:
        Tickers = [R[0] for R in Conn.execute("SELECT DISTINCT ticker FROM bars WHERE interval=? ORDER BY ticker",
                                              (Interval,))]
    Jobs, Rows = 0, 0
    for T in Tickers:
        if Halt():
            break
        Rows += write_core(Conn, T, Interval, DryRun)
        Jobs += 1
        if Jobs % 50 == 0:
            Log(f"  {Jobs}/{len(Tickers)} ticker(s), {Rows} row(s) {'to change' if DryRun else 'written'}")
    return {"tickers": Jobs, "rows": Rows}


def parameter_set_label(Conn) -> str:
    R = Conn.execute("SELECT name, version FROM parameter_sets WHERE is_default=1 ORDER BY id LIMIT 1").fetchone() \
        if dl_db._has_table(Conn, "parameter_sets") else None
    return f"{R[0]} v{R[1]}" if R else "none"


def calc_version(Conn: sqlite3.Connection, Ticker: str, Bench: dict | None = None, Label: str | None = None) -> str:
    """Anything that makes stored indicators of this ticker stale as a whole: catalogue, formulas, parameter set, benchmark.
    Bench (benchmark_map) and Label (parameter_set_label) can be passed in when many tickers are checked in a row."""
    Bench = benchmark_map(Conn) if Bench is None else Bench
    Label = parameter_set_label(Conn) if Label is None else Label
    return (f"{dl_indicators.CATALOGUE_VERSION}.{dl_indicators.catalogue_hash()}|calc{BARS_CALC_VERSION}"
            f"|{Label}|bench={Bench.get(Ticker, '')}")


def _set_state(Conn, Ticker: str, Interval: str, SeenDirty, Version: str) -> None:
    """Mark a ticker calculated. SeenDirty is the dirty_from read before calculating (None = forced full write, clear anyway);
    if a download moved dirty_from meanwhile it is left alone so that nothing is lost."""
    Last = (Conn.execute("SELECT MAX(ts) FROM bars WHERE ticker=? AND interval=?", (Ticker, Interval)).fetchone()[0]) or ""
    Conn.execute("INSERT OR IGNORE INTO indicator_state (ticker, interval) VALUES (?,?)", (Ticker, Interval))
    if SeenDirty is None:
        Conn.execute("UPDATE indicator_state SET dirty_from='', last_calculated_ts=?, calc_version=? WHERE ticker=? AND interval=?",
                     (Last, Version, Ticker, Interval))
    else:
        Conn.execute("UPDATE indicator_state SET dirty_from='', last_calculated_ts=?, calc_version=? "
                     "WHERE ticker=? AND interval=? AND dirty_from=?", (Last, Version, Ticker, Interval, SeenDirty))


def outstanding(Conn: sqlite3.Connection, Interval: str = "1d") -> list:
    """(ticker, start_ts) for every ticker whose indicators need work. start_ts '' = from the first bar."""
    if not dl_db._has_table(Conn, "indicator_state"):
        raise RuntimeError("indicator_state is missing; run dl_migrate.py first")
    State = {R[0]: (R[1], R[2]) for R in Conn.execute(
        "SELECT ticker, dirty_from, calc_version FROM indicator_state WHERE interval=?", (Interval,))}
    Out = []
    Bench, Label = benchmark_map(Conn), parameter_set_label(Conn)
    for T in [R[0] for R in Conn.execute("SELECT DISTINCT ticker FROM bars WHERE interval=? ORDER BY ticker", (Interval,))]:
        Dirty, Version = State.get(T, ("", ""))
        if Version != calc_version(Conn, T, Bench, Label):
            Out.append((T, ""))
        elif Dirty:
            Out.append((T, Dirty))
        elif T not in State:
            Out.append((T, ""))
    return Out


def next_unit(Conn: sqlite3.Connection, Skip=(), Interval: str = "1d"):
    """One unit of idle-time work: (ticker, start_ts) of the next ticker marked dirty, or None. Cheap (reads indicator_state
    only). Version changes and tickers without a state row are left to the final pass. Skip = tickers that failed this run."""
    if not dl_db._has_table(Conn, "indicator_state"):
        return None
    for T, Dirty, Version in Conn.execute("SELECT ticker, dirty_from, calc_version FROM indicator_state "
                                          "WHERE interval=? AND dirty_from<>'' ORDER BY ticker", (Interval,)).fetchall():
        if T not in Skip:
            return T, ("" if Version != calc_version(Conn, T) else Dirty)
    return None


def write_from(Conn: sqlite3.Connection, Ticker: str, Start: str, Interval: str = "1d", DryRun: bool = False,
               Count: dict | None = None) -> int:
    """Recalculate the whole series of one ticker in memory (recursive indicators need all history) and write only rows
    with ts >= Start where the stored value differs. One transaction: values and state change together or not at all.
    Count["stored"] goes up by the rows where a value that was already there changes (filling a blank does not count)."""
    if Interval not in INTERVALS:
        raise ValueError(f"indicators are calculated for {INTERVALS} only, not {Interval!r}")
    Missing = bars_missing_columns(Conn)
    if Missing:
        raise RuntimeError(f"bars lacks indicator columns {Missing}; run dl_migrate.py first")
    Seen = (Conn.execute("SELECT dirty_from FROM indicator_state WHERE ticker=? AND interval=?", (Ticker, Interval)).fetchone() or [""])[0]
    Version = calc_version(Conn, Ticker)
    Want = core_values(Conn, Ticker, Interval)
    Names = ",".join(chr(34) + C + chr(34) for C in BARS_COLS)
    Blank = (None,) * len(BARS_COLS)
    Todo = []
    for R in Conn.execute(f"SELECT ts, {Names} FROM bars WHERE ticker=? AND interval=? AND ts>=? ORDER BY ts", (Ticker, Interval, Start)).fetchall():
        Ts, Cur = R[0], tuple(R)[1:]
        New = Want.get(Ts, Blank)
        if not _same(Cur, New):
            Todo.append(New + (Ticker, Interval, Ts))
            if Count is not None and not _same(*zip(*[(X, Y) for X, Y in zip(Cur, New) if X is not None] or [(None, None)])):
                Count["stored"] = Count.get("stored", 0) + 1
    if not DryRun:
        Sets = ",".join(f'"{C}"=?' for C in BARS_COLS)
        with Conn:
            if Todo:
                Conn.executemany(f"UPDATE bars SET {Sets} WHERE ticker=? AND interval=? AND ts=?", Todo)
            _set_state(Conn, Ticker, Interval, Seen, Version)
            if Todo:
                dl_db.mark_indicators_dirty(Conn, *dl_db.MARKET_KEY, min(R[-1] for R in Todo))
    return len(Todo)


def market_groups(Conn: sqlite3.Connection, Tickers) -> dict:
    """ticker -> (its market, its category or '', counts as a share of the market, counts at all). See MarketAvg in dl_indicators."""
    Category = active_params(Conn)["benchmark_category"]
    Meta = {R[0].strip(): (R[1].strip(), R[2].strip().upper(), R[3]) for R in Conn.execute(
        "SELECT ticker, COALESCE(category,''), COALESCE(instrument_type,''), COALESCE(excluded,0) FROM tickers")}
    Out = {}
    for T in Tickers:
        Cat, Type, Excluded = Meta.get(T, ("", "", 0))
        Own = "" if Cat == Category else Cat
        Out[T] = (group_of(T), Own, Type in SHARE_TYPES and Cat != Category, not Excluded)
    return Out


def market_work(Conn: sqlite3.Connection) -> tuple:
    """(first date to redo or None when up to date, stored dirty_from, version, groups) of MarketAvg."""
    if MARKET_COL not in {R[1] for R in Conn.execute("PRAGMA table_xinfo(bars)")}:
        raise RuntimeError(f"bars lacks indicator columns ['{MARKET_COL}']; run dl_migrate.py first")
    Groups = market_groups(Conn, [R[0] for R in Conn.execute("SELECT DISTINCT ticker FROM bars WHERE interval='1d' ORDER BY ticker")])
    Version = (f"{dl_indicators.CATALOGUE_VERSION}.{dl_indicators.catalogue_hash()}|calc{BARS_CALC_VERSION}"
               f"|groups={hashlib.md5(repr(sorted(Groups.items())).encode()).hexdigest()[:8]}")
    R = Conn.execute("SELECT dirty_from, calc_version FROM indicator_state WHERE ticker=? AND interval=?", dl_db.MARKET_KEY).fetchone()
    Dirty, Old = (R[0], R[1]) if R else ("", "")
    return ("" if Old != Version else (Dirty[:10] or None)), Dirty, Version, Groups


def _market_rows(Conn, Ticker: str, From: str) -> list:
    """[(ts, date or None when the row is not usable, Ret1, MarketAvg)] from the date From on. Of two usable rows on one date the last one counts."""
    Rows = Conn.execute(f'SELECT ts, row_codes, close, Ret1, "{MARKET_COL}" FROM bars WHERE ticker=? AND interval=? AND ts>=? ORDER BY ts',
                        (Ticker, INTERVALS[0], From)).fetchall()
    Last = {R[0][:10]: R[0] for R in Rows if R[2] is not None and (not R[1] or is_full_row(R[1]))}
    return [(R[0], R[0][:10] if Last.get(R[0][:10]) == R[0] else None, R[3], R[4]) for R in Rows]


def write_market(Conn: sqlite3.Connection, DryRun: bool = False, Log=print, Halt=lambda: False) -> int:
    """Bring MarketAvg up to date from the first changed day on, using the stored Ret1. Returns the rows changed (or that would be).
    One transaction per ticker; the state is only cleared at the end, so an interrupted run is simply done again."""
    From, Seen, Version, Groups = market_work(Conn)
    if From is None:
        return 0
    Sums: dict = {}                                     # (market, category or None for all its shares) -> {date: [sum, tickers]}
    for T, (Market, Cat, Share, Counts) in Groups.items():
        Into = [Sums.setdefault(K, {}) for K in ([(Market, Cat)] if Cat else []) + ([(Market, None)] if Share else [])] if Counts else []
        if not Into:
            continue
        for _, Day, Ret, _ in _market_rows(Conn, T, From):
            if Day is None or Ret is None:
                continue
            Ret = min(max(Ret, -MARKET_LIMIT), MARKET_LIMIT)
            for D in Into:
                E = D.setdefault(Day, [0.0, 0])
                E[0] += Ret
                E[1] += 1
    Avg = {K: {Day: S / N for Day, (S, N) in D.items() if N >= MARKET_MIN} for K, D in Sums.items()}
    Rows = 0
    for N, (T, (Market, Cat, _, _)) in enumerate(Groups.items(), 1):
        if Halt():
            return Rows
        Own, All = Avg.get((Market, Cat), {}) if Cat else {}, Avg.get((Market, None), {})
        Todo = []
        for Ts, Day, _, Cur in _market_rows(Conn, T, From):
            New = None if Day is None else Own.get(Day, All.get(Day))
            if not _same((Cur,), (New,)):
                Todo.append((New, T, INTERVALS[0], Ts))
        Rows += len(Todo)
        if Todo and not DryRun:
            with Conn:
                Conn.executemany(f'UPDATE bars SET "{MARKET_COL}"=? WHERE ticker=? AND interval=? AND ts=?', Todo)
        if N % 200 == 0:
            Log(f"  {MARKET_COL}: {N}/{len(Groups)} ticker(s), {Rows} row(s) {'to change' if DryRun else 'written'}")
    if not DryRun:
        with Conn:
            Conn.execute("INSERT OR IGNORE INTO indicator_state (ticker, interval) VALUES (?,?)", dl_db.MARKET_KEY)
            Conn.execute("UPDATE indicator_state SET dirty_from='', calc_version=? WHERE ticker=? AND interval=? AND dirty_from=?",
                         (Version, *dl_db.MARKET_KEY, Seen))
    return Rows


def incremental(Conn: sqlite3.Connection, Tickers=None, Interval: str = "1d", DryRun: bool = False,
                Log=print, Halt=lambda: False) -> dict:
    """Recalculate what is outstanding, then MarketAvg (not when only some Tickers are asked for: it covers all of them).
    A failing ticker is logged and stays dirty; the others carry on."""
    Work = [W for W in outstanding(Conn, Interval) if Tickers is None or W[0] in Tickers]
    Done, Rows, Failed, Count = 0, 0, [], {"stored": 0}
    for T, Start in Work:
        if Halt():
            break
        try:
            Rows += write_from(Conn, T, Start, Interval, DryRun, Count)
        except Exception as Exc:
            Failed.append(T)
            Log(f"  {T}: {type(Exc).__name__}: {Exc}")
            continue
        Done += 1
        if Done % 50 == 0:
            Log(f"  {Done}/{len(Work)} ticker(s), {Rows} row(s) {'to change' if DryRun else 'written'}")
    Market = write_market(Conn, DryRun, Log, Halt) if Tickers is None and not Halt() else 0
    return {"outstanding": len(Work), "tickers": Done, "rows": Rows, "failed": Failed, "stored": Count["stored"], "market": Market}


def after_download(Conn: sqlite3.Connection, Log=print) -> dict | None:
    """Final step of a download run: bring outstanding indicators up to date. Never raises, so a calculation problem
    can not fail or hide a download; whatever is left stays dirty and the next run continues."""
    try:
        Start = time.time()
        Res = incremental(Conn, Log=Log)
    except RuntimeError as Exc:
        Log(f"Indicators skipped: {Exc}")
        return None
    except Exception as Exc:
        Log(f"Indicators failed: {type(Exc).__name__}: {Exc}")
        return None
    if Res["outstanding"]:
        Log(f"Indicators: {Res['tickers']} of {Res['outstanding']} ticker(s) recalculated, {Res['rows']} row(s) written ({time.time() - Start:.1f}s)"
            + (f"; FAILED and left dirty: {', '.join(Res['failed'][:20])}" if Res["failed"] else ""))
    elif not Res["market"]:
        Log("Indicators: up to date")
    if Res["market"]:
        Log(f"Indicators: {MARKET_COL} written on {Res['market']} row(s)")
    return Res


def main() -> None:
    P = HelpParser(description="Work out the indicators stored on the daily bars. Without options: only what is out of date.", examples="""\
  python dl_calc.py --dry-run
  python dl_calc.py --ticker BP.L
  python dl_calc.py --to-bars
""")
    P.add_argument("--db", default=str(DB_FILE))
    P.add_argument("--to-bars", action="store_true", help="recalculate every ticker")
    P.add_argument("--incremental", action="store_true", help="recalculate only dirty or outdated tickers (this is also what happens without options)")
    P.add_argument("--ticker", help="one ticker only")
    P.add_argument("--dry-run", action="store_true", help="count changes, write nothing")
    A = P.parse_args()
    Conn = sqlite3.connect(dl_db.need_db(A.db))
    try:
        Conn.row_factory = sqlite3.Row
        Conn.execute("PRAGMA busy_timeout=30000")
        if A.to_bars:
            Res = write_all(Conn, [A.ticker] if A.ticker else None, DryRun=A.dry_run)
            print(f"{'Would change' if A.dry_run else 'Wrote'} {Res['rows']} bars row(s) across {Res['tickers']} ticker(s).")
            if not A.ticker:
                print(f"{MARKET_COL}: {'would change' if A.dry_run else 'wrote'} {write_market(Conn, A.dry_run)} row(s).")
            return
        Res = incremental(Conn, {A.ticker} if A.ticker else None, DryRun=A.dry_run)
        print(f"{'Would change' if A.dry_run else 'Wrote'} {Res['rows']} bars row(s); {Res['tickers']} of {Res['outstanding']} outstanding ticker(s) done"
              + (f"; FAILED and left dirty: {', '.join(Res['failed'])}" if Res["failed"] else "."))
        print(f"Values already stored that {'would change' if A.dry_run else 'changed'}: {Res['stored']} row(s). The rest only fills blanks.")
        if A.ticker:
            print(f"{MARKET_COL} covers every ticker, so it waits for a run without --ticker.")
        else:
            print(f"{MARKET_COL}: {'would change' if A.dry_run else 'wrote'} {Res['market']} row(s).")
    finally:
        Conn.close()


if __name__ == "__main__":
    main()
