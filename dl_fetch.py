"""dl_fetch.py - the generic fetch: one function for daily and intraday bars.
fetch_ticker(): due check -> download (incremental or full) -> overlap check (split / unit / dividend
restatement) -> fallback providers -> merge -> validate -> gap flags -> repair pass -> save to SQLite.
"""
from __future__ import annotations
import collections
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import dl_crosscheck
import dl_db
from dl_db import (
    BAR_COLUMNS, FMT, empty_bars, get_state, load_bars, mark_dirty, note_issue, replace_bars, set_clean,
)
from dl_providers import classify_error
from dl_sessions import missing_sessions_pass
from dl_validate import (
    KEPT_STATES, LOCKED, REPAIRABLE, flag_gaps, is_24x7, is_full_row, join_codes, mechanical_pass, ohlc_valid,
    ohlc_tolerance, rules_hash, settle, split_codes, statistical_pass, valid_mask, widen_ohlc,
)
INTERVAL_MINUTES = {"1m": 1, "2m": 2, "5m": 5, "15m": 15, "30m": 30, "60m": 60, "90m": 90, "1h": 60}
class UnitError(Exception):
    pass
@dataclass
class FetchResult:
    ticker: str
    interval: str
    status: str  # OK, SKIPPED_FRESH, FALLBACK, FAILED, UNIT_UNKNOWN, VALIDATED_ONLY
    new_rows: int = 0
    source: str = ""
    message: str = ""
def fmt_secs(S: float) -> str:
    S = int(round(S))
    return f"{S // 3600}h{S % 3600 // 60:02d}m{S % 60:02d}s" if S >= 3600 else (f"{S // 60}m{S % 60:02d}s" if S >= 60 else f"{S}s")
def progress_line(*A, **K):
    from dl_ops import progress_line as P
    return P(*A, **K)
CURRENCY_GROUP = {"USD": "usd", "EUR": "eur", "GBP": "gbp", "GBp": "gbp"}
def market_group(Unit: str | None) -> str:
    """Delay group from the ticker's price currency: 'usd', 'eur', 'gbp' (GBp and GBP), else 'other'."""
    return CURRENCY_GROUP.get(str(Unit or "").strip(), "other")
EMPTY_RUN = 5  # this many empty Yahoo answers in a row are treated like a failure (a possible silent throttle)
def idle_quota(pending: int, remaining: int) -> int:
    """Ceiling of outstanding work divided by remaining ticker jobs."""
    remaining = max(1, remaining)
    return (max(0, pending) + remaining - 1) // remaining


class Pacer:
    """Minimum delay between requests: short after a success, longer after a failure.
    The waiting time can be used for queued work (idle)."""
    def __init__(self, S, Sleep=time.sleep, Clock=time.monotonic):
        self.S, self.sleep, self.clock, self.next, self.requests = S, Sleep, Clock, 0.0, 0
        self.fails = 0  # failed requests in a row: the delay doubles up to max_error_delay_s
        self.idle = None  # callable: do one unit of queued work, return True if it did
        self.avg = 0.0  # smoothed seconds a request takes: slow answers mean the server is struggling
        self.extra = 0.0  # extra delay added because requests are slow (latest group)
        self.unit_of = None  # callable: ticker -> price currency ('' if not known yet)
        self.avgs: dict[str, float] = {}
        self.extras: dict[str, float] = {}
        self.outcomes: dict[tuple[str, str], int] = {}  # (provider, OK/NO_DATA/THROTTLED/NETWORK/API_ERROR) -> requests
        self.empties = 0  # empty Yahoo answers in a row
        self.reset_trace()
    def outcome_text(self) -> str:
        Names = sorted({N for N, _ in self.outcomes})
        Parts = []
        for N in Names:
            Row = ", ".join(f"{K.lower().replace('_', ' ')} {self.outcomes[(N, K)]}"
                            for K in ("OK", "NO_DATA", "THROTTLED", "NETWORK", "API_ERROR") if (N, K) in self.outcomes)
            Parts.append(f"{N}: {Row}")
        return "; ".join(Parts) or "no requests"
    def reset_trace(self) -> None:
        """Per-ticker timing record: every request (provider, full/part, seconds, rows, error) and the time spent
        sleeping or doing queued validation work in the waits. Used by the slow-ticker log line."""
        self.trace: list[tuple[str, str, float, int, str]] = []
        self.sleep_s = 0.0
        self.planned_s = 0.0  # what the pacer meant to sleep: a big gap to sleep_s means the process itself stalled
        self.work_s = 0.0
        self.db_s = 0.0
    def breakdown(self, Total: float) -> str:
        Req = sum(T[2] for T in self.trace)
        Parts = []
        for Name, Kind, Took, Rows, Err in self.trace:
            P = f"{Name} {Kind} {Took:.1f}s {Rows} rows"
            Parts.append(P + (f" ERR {Err[:60]}" if Err else ""))
        Other = max(Total - Req - self.sleep_s - self.work_s - self.db_s, 0.0)
        return (f"{len(self.trace)} request(s) {Req:.1f}s [{'; '.join(Parts) or 'none'}]; pacing sleep {self.sleep_s:.1f}s (planned {self.planned_s:.1f}s); "
                f"queued validation in waits {self.work_s:.1f}s; database {self.db_s:.1f}s; other {Other:.1f}s")
    def extra_for(self, Ticker: str, Interval: str = "1d") -> float:
        return self.extras.get(Interval, 0.0)
    def wait(self) -> None:
        """A unit of work that runs past the deadline just delays the next request a little
        (the API gets throttled slightly more, nothing is lost)."""
        while True:
            Left = self.next - self.clock()
            if Left <= 0:
                return
            if self.idle is not None:
                T = self.clock()
                Did = self.idle()
                self.work_s += self.clock() - T
                if Did:
                    continue
            T = self.clock()
            self.planned_s += Left
            self.sleep(Left)
            self.sleep_s += self.clock() - T
            return
    def finished(self, Failed: bool, Took: float | None = None, Ticker: str | None = None, Interval: str = "1d") -> None:
        """Failed requests double the delay. Slow requests add an extra delay on top, kept separately for each
        interval. The extra delay shrinks as requests speed up. adapt_factor = 0 turns it off.
        The base delay comes from request_delay_1d or request_delay_15m."""
        self.requests += 1
        Group = Interval
        if Took is not None and Took <= 20.0:  # OUTLIER_SKIP: a stall is not Yahoo getting slower
            Old = self.avgs.get(Group, 0.0)
            self.avgs[Group] = Took if Old == 0.0 else 0.7 * Old + 0.3 * Took
            self.extras[Group] = min(max(self.avgs[Group] - self.S.f("adapt_slow_s"), 0.0) * self.S.f("adapt_factor"),
                                     self.S.f("adapt_max_delay_s"))
            self.avg, self.extra = self.avgs[Group], self.extras[Group]
        if Failed:
            self.fails += 1
            Delay = min(self.S.f("error_delay_s") * 2 ** (self.fails - 1), self.S.f("max_error_delay_s"))
        else:
            self.fails = 0
            Delay = self.S.f("request_delay_" + Interval)
        FromReply = self.S.f("pace_from_reply") >= 1
        self.next = self.clock() - (0.0 if FromReply else (Took if (not Failed and Took) else 0.0))  # PACE_FROM_START unless pace_from_reply
        self.next += Delay + self.extras.get(Group, 0.0)
# ---------------------------------------------------------------- helpers
def day_of(Ts: str) -> datetime:
    return datetime.strptime(str(Ts)[:10], "%Y-%m-%d")
def expected_session(Now: datetime, Ticker: str, S) -> str:
    """Newest daily session that should be final at Now (ticker's exchange group)."""
    Day = Now.date()
    if Now.hour + Now.minute / 60.0 < S.ready_hour(Ticker):
        Day -= timedelta(days=1)
    if not is_24x7(Ticker, S):
        while Day.weekday() >= 5:
            Day -= timedelta(days=1)
    return Day.isoformat()
MARKET_HOURS_UTC = {"": (14.5, 21.0), ".L": (8.0, 16.5), ".DE": (8.0, 16.5), ".PA": (8.0, 16.5), ".AS": (8.0, 16.5),
                    ".MI": (8.0, 16.5), ".MC": (8.0, 16.5), ".BR": (8.0, 16.5), ".SW": (8.0, 16.5), ".F": (8.0, 16.5)}
def market_idle(Latest: str, Ticker: str, S, Now: datetime) -> bool:
    """MARKET_IDLE: exchange closed (nominal hours, 1.5h margin) and the newest bar is within 30 min of the last
    close. Errs on the safe side: unknown exchanges, 24x7 tickers and DST mismatches are never skipped."""
    if is_24x7(Ticker, S):
        return False
    Hrs = MARKET_HOURS_UTC.get(Ticker[Ticker.rfind("."):] if "." in Ticker else "")
    if Hrs is None:
        return False
    Open, Close = Hrs
    H = Now.hour + Now.minute / 60.0
    if Now.weekday() < 5 and Open - 1.5 <= H <= Close + 1.5:
        return False
    D = Now.date()
    for _ in range(10):
        Cl = datetime(D.year, D.month, D.day, tzinfo=timezone.utc) + timedelta(hours=Close)
        if D.weekday() < 5 and Cl <= Now:
            break
        D -= timedelta(days=1)
    return datetime.strptime(Latest, FMT).replace(tzinfo=timezone.utc) >= Cl - timedelta(minutes=30)
def is_due(Latest: str | None, Interval: str, Ticker: str, S, Now: datetime) -> bool:
    if Latest is None:
        return True
    if Interval == "1d":
        return str(Latest)[:10] < expected_session(Now, Ticker, S)
    if market_idle(Latest, Ticker, S, Now):
        return False
    Last = datetime.strptime(Latest, FMT).replace(tzinfo=timezone.utc)
    return (Now - Last).total_seconds() / 60.0 > S.f("intraday_due_minutes")
def checked_since_ready(Conn, Ticker: str, Interval: str, S, Now: datetime) -> bool:
    """True when this ticker was already asked after its newest expected session became final
    (plus a grace period). Stops a holiday or a delisted ticker from costing a request every run."""
    if Interval != "1d":  # intraday asked recently
        Cut = (Now - timedelta(minutes=float(S.f("intraday_due_minutes")))).strftime(FMT)
        return Conn.execute("SELECT 1 FROM fetch_log WHERE ticker=? AND interval=? AND status='OK' "
                            "AND run_utc>=? LIMIT 1", (Ticker, Interval, Cut)).fetchone() is not None
    Day = datetime.strptime(expected_session(Now, Ticker, S), "%Y-%m-%d")
    Ready = Day + timedelta(hours=S.ready_hour(Ticker), minutes=S.i("recheck_grace_minutes"))
    return Conn.execute(
        "SELECT 1 FROM fetch_log WHERE ticker=? AND interval=? AND status='OK' AND run_utc>=? LIMIT 1",
        (Ticker, Interval, Ready.strftime(FMT))).fetchone() is not None
def dormant_wait(Conn, Ticker: str, Interval: str, Latest: str | None, S, Now: datetime) -> bool:
    """A ticker with no new rows for dormant_after_days (delisted, halted) is asked once per
    dormant_recheck_days instead of every session."""
    if Interval != "1d" or Latest is None:
        return False
    if (Now.date() - day_of(Latest).date()).days < S.i("dormant_after_days"):
        return False
    Cut = (Now - timedelta(days=S.i("dormant_recheck_days"))).strftime(FMT)
    return Conn.execute("SELECT 1 FROM fetch_log WHERE ticker=? AND interval=? AND run_utc>=? LIMIT 1",
                        (Ticker, Interval, Cut)).fetchone() is not None
def staleness_order(Conn, Tickers: list[str], Interval: str) -> list[str]:
    """Never-downloaded first, then the most out-of-date, so a time-limited run does the most useful work."""
    Latest = {R[0]: R[1] for R in Conn.execute(
        "SELECT ticker, MAX(ts) FROM bars WHERE interval=? AND row_codes='' GROUP BY ticker", (Interval,))}
    return sorted(Tickers, key=lambda T: (Latest.get(T, ""), T))
def backfill_target(Interval: str, Days: int, Now: datetime) -> str | None:
    return (Now - timedelta(days=Days)).date().isoformat() if Interval == "1d" and Days > 0 else None

def needs_backfill(First: str | None, Target: str | None) -> bool:
    return bool(First and Target and First[:10] > Target)

def due_tickers(Conn, Tickers: list[str], Interval: str, S, Now: datetime, Force: bool = False,
                BackfillDays: int = 0) -> list[str]:
    """Tickers whose download is needed now: the same test fetch_ticker applies, answered from a few rows per
    ticker so a run that has nothing to do does not walk all of them. Anything unclear counts as due."""
    if Force:
        return list(Tickers)
    Due = []
    Target = backfill_target(Interval, BackfillDays, Now)
    for T in Tickers:
        if Target:
            First = Conn.execute("SELECT MIN(ts) FROM bars WHERE ticker=? AND interval=?", (T, Interval)).fetchone()[0]
            if needs_backfill(First, Target):
                Due.append(T)
                continue
        Rows = Conn.execute("SELECT ts, row_codes FROM bars WHERE ticker=? AND interval=? ORDER BY ts DESC LIMIT 60",
                            (T, Interval)).fetchall()
        if not Rows:
            Due.append(T)
            continue
        Latest = next((R[0] for R in Rows if is_full_row(R[1])), None)
        if Latest is None:
            Due.append(T)
        elif (is_due(Latest, Interval, T, S, Now) and not checked_since_ready(Conn, T, Interval, S, Now)
              and not dormant_wait(Conn, T, Interval, Latest, S, Now)):
            Due.append(T)
    return Due
def wrap_list(Items: list[str], Width: int = 78, Limit: int = 300) -> list[str]:
    Shown = Items[:Limit]
    Lines, Line = [], ""
    for I in Shown:
        if Line and len(Line) + len(I) + 2 > Width:
            Lines.append(Line.rstrip(","))
            Line = ""
        Line += I + ", "
    if Line:
        Lines.append(Line.rstrip(", "))
    if len(Items) > Limit:
        Lines.append(f"... and {len(Items) - Limit} more")
    return Lines
def full_days(Interval: str, S) -> int:
    return int(float(S.get_interval("full_days", Interval, "59")))
def start_from(Latest: str, Interval: str, S, Now: datetime) -> str:
    Over = int(float(S.get_interval("overlap_days", Interval, "1")))
    Start = day_of(Latest) - timedelta(days=Over)
    Floor = (Now - timedelta(days=full_days(Interval, S))).replace(tzinfo=None)
    return max(Start, Floor.replace(hour=0, minute=0, second=0, microsecond=0)).strftime("%Y-%m-%d")
def stored_unit(Cached: pd.DataFrame) -> str:
    if Cached.empty:
        return ""
    Units = {U for U in Cached["price_unit"].unique() if U not in ("", "UNKNOWN", "nan")}
    return next(iter(Units)) if len(Units) == 1 else ("MIXED" if Units else "")
def resolve_unit(Detected: str, UniverseUnit: str, Stored: str, S) -> tuple[str, list[str]]:
    Allowed, Notes = S.tup("allowed_units"), []
    if UniverseUnit:
        Unit = UniverseUnit
        if Detected and Detected != UniverseUnit:
            raise UnitError(f"Source reports {Detected} but universe.csv specifies {UniverseUnit}.")
    elif Detected in Allowed:
        Unit = Detected
    elif Detected:
        raise UnitError(f"Unsupported price unit '{Detected}'. Allowed: {Allowed}")
    elif Stored in Allowed:
        Unit = Stored
        Notes.append(f"No currency from the source; using cached unit {Stored}")
    else:
        raise UnitError("No currency from the source. Set Price_Unit in universe.csv.")
    if Unit not in Allowed:
        raise UnitError(f"Unit '{Unit}' is not allowed: {Allowed}")
    if Stored and Stored != Unit:
        raise UnitError(f"Stored unit {Stored} differs from source unit {Unit}; reconcile the stored series first.")
    return Unit, Notes
def raw_to_bars(Raw: pd.DataFrame, Unit: str, Source: str, NowText: str) -> pd.DataFrame:
    """Provider frame -> bars frame: raw columns as delivered, unified columns (GBp / 100)."""
    Scale = 100.0 if Unit == "GBp" else 1.0
    B = pd.DataFrame(index=Raw.index)
    B.index.name = "ts"
    Map = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "adj_close": "Adj Close", "dividends": "Dividends"}
    for Low, Cap in Map.items():
        B[f"{Low}_raw"] = pd.to_numeric(Raw[Cap], errors="coerce").astype(float)
    for Low in Map:
        B[Low] = B[f"{Low}_raw"] / Scale
    B["volume"] = pd.to_numeric(Raw["Volume"], errors="coerce").astype(float)
    B["stock_splits"] = pd.to_numeric(Raw["Stock Splits"], errors="coerce").fillna(0.0).astype(float)
    B["price_unit"] = Unit
    B["row_codes"] = ""
    B["source"] = Source
    B["downloaded_utc"] = NowText
    B["retry_after_utc"] = ""
    B["repair_attempts"] = 0
    return B[BAR_COLUMNS]
def clean_raw(Raw: pd.DataFrame, Ticker: str, Interval: str, S, Now: datetime,
              KeepInvalid: bool, Note) -> pd.DataFrame:
    """Widen small High/Low breaks, drop weekend rows, drop unfinished bars, and (for repair and
    fallback downloads) drop invalid rows so a bad row cannot be 'repaired' with itself."""
    if Raw is None or Raw.empty:
        return pd.DataFrame()
    W = widen_ohlc(Raw.copy(), S)
    if not KeepInvalid:
        O, H, L, C, V = (pd.to_numeric(W[X], errors="coerce") for X in ("Open", "High", "Low", "Close", "Volume"))
        Ok = (ohlc_valid(O, H, L, C, ohlc_tolerance(S)) & np.isfinite(V) & (V >= 0)).to_numpy()
        if (~Ok).any():
            Note("INVALID_ROW", f"{int((~Ok).sum())} invalid row(s) dropped on download")
        W = W.loc[Ok]
    if not is_24x7(Ticker, S) and len(W):
        Wk = pd.DatetimeIndex(pd.to_datetime([str(I)[:10] for I in W.index])).day_of_week.to_numpy() >= 5
        if Wk.any():
            Note("WEEKEND_ROW", f"{int(Wk.sum())} weekend-dated row(s) dropped on download")
            W = W.loc[~Wk]
    if len(W):
        if Interval == "1d":
            W = W.loc[W.index <= expected_session(Now, Ticker, S)]
        else:
            Mins = INTERVAL_MINUTES.get(Interval, 15)
            Cut = (Now - timedelta(minutes=Mins)).replace(tzinfo=None).strftime(FMT)
            W = W.loc[W.index <= Cut]
    return W
def protected_index(Cached: pd.DataFrame, PreserveKept=False) -> pd.Index:
    Codes = set(LOCKED) | set(KEPT_STATES) if PreserveKept else {"MANUAL", "MANUAL_EXCLUDED"}
    return Cached.index[(Cached["source"] == "MANUAL") |
                        Cached["row_codes"].fillna("").map(lambda V: bool(set(split_codes(V)) & Codes))]

def merge_new(Cached: pd.DataFrame, New: pd.DataFrame, RefreshFrom: str | None, *, PreserveKept=False) -> pd.DataFrame:
    """Upsert returned timestamps; never infer deletion from an incomplete provider response.

    A full refresh changes prices and adjustments on overlapping dates, but must not erase
    dates the provider omitted. Manual FIX/ACCEPT/EXCLUDE decisions always win.
    """
    Base = Cached
    if New is not None and len(New) and len(Cached):
        Protected = protected_index(Cached, PreserveKept)
        New = New[~New.index.isin(Protected)]
    if New is None or New.empty:
        return Base.copy()
    if not Base.empty:
        # Keep unresolved repair state until the new bar has passed both
        # mechanical and neighbour validation. settle() clears fixed rows.
        New = New.copy()
        for ts in New.index.intersection(Base.index):
            prior = Base.loc[ts]
            codes = [c for c in split_codes(prior["row_codes"]) if c in REPAIRABLE]
            if codes:
                New.at[ts, "row_codes"] = join_codes(split_codes(New.at[ts, "row_codes"]) + codes)
                New.at[ts, "repair_attempts"] = max(int(prior["repair_attempts"]),
                                                    int(New.at[ts, "repair_attempts"]))
                New.at[ts, "retry_after_utc"] = max(str(prior["retry_after_utc"]),
                                                   str(New.at[ts, "retry_after_utc"]))
    if Base.empty:
        Merged = New.copy()
    else:
        Merged = pd.concat([Base, New])
    Merged = Merged[~Merged.index.duplicated(keep="last")].sort_index()
    Merged.index.name = "ts"
    return Merged[BAR_COLUMNS]
def check_overlap(Full: pd.DataFrame, New: pd.DataFrame, S) -> str:
    """'ok', 'price_changed' (split / unit change) or 'adj_changed' (Adj Close restated)."""
    Common = New.index.intersection(Full.index)
    if len(Common) == 0:
        return "ok"
    A, B = Full.loc[Common], New.loc[Common]
    Valid = B["close"].notna() & (B["close"] > 0) & A["close"].notna() & (A["close"] > 0)
    if not Valid.any():
        return "ok"
    A, B = A[Valid], B[Valid]
    if ((B["close"] / A["close"] - 1).abs() > S.f("overlap_tolerance")).any():
        return "price_changed"
    Ra, Rb = A["adj_close"] / A["close"], B["adj_close"] / B["close"]
    Ok = Ra.notna() & Rb.notna() & (Ra > 0)
    if Ok.any() and ((Rb[Ok] / Ra[Ok] - 1).abs() > S.f("adj_ratio_tolerance")).any():
        return "adj_changed"
    return "ok"
def _same(A: pd.DataFrame, B: pd.DataFrame) -> bool:
    if len(A) != len(B) or not A.index.equals(B.index):
        return False
    for C in BAR_COLUMNS:
        X, Y = A[C], B[C]
        if X.dtype.kind in "fi" and Y.dtype.kind in "fi":
            if not np.allclose(X.to_numpy(float), Y.to_numpy(float), rtol=1e-9, atol=0, equal_nan=True):
                return False
        elif not X.astype(str).equals(Y.astype(str)):
            return False
    return True
def _timed(Pacer_, Fn, *Args, **Kw):
    """Run a database call and add its time to the ticker's breakdown."""
    T = time.perf_counter()
    try:
        return Fn(*Args, **Kw)
    finally:
        Pacer_.db_s += time.perf_counter() - T
def _call(Provider, Pacer_, Ticker, Interval, S, Start=None, End=None, Retries=None):
    """One request with retries and pacing. Returns (frame, unit, error text)."""
    Last = ""
    for _ in range(max(1, Retries or S.i("retries"))):
        Pacer_.wait()
        Failed, Rows, Err, Raised, Kind = True, 0, "", False, "NO_DATA"
        Before = getattr(Provider, "calls", None)
        Before = Before if isinstance(Before, int) else None
        T0 = Pacer_.clock()
        try:
            Raw, Unit = Provider.history(Ticker, Interval, Start=Start, End=End, Days=full_days(Interval, S))
            Failed = Raw is None or Raw.empty
            Rows = 0 if Raw is None else len(Raw)
            if not Failed:
                Kind = "OK"
                return Raw, Unit, ""
            Last = "no data"
        except Exception as Exc:
            Raised = True
            Kind = classify_error(Exc)
            Last = Err = f"{Kind}: {type(Exc).__name__}: {Exc}"
        finally:
            Took = Pacer_.clock() - T0
            # a fallback that returned at once without calling out (no key, not its market, stopped) made no
            # request: it is not logged and does not touch the pacing. An empty answer from a fallback is
            # not throttling either, so only Yahoo's empty answers and any exception count as failures.
            Real = Raised or Before is None or getattr(Provider, "calls", None) != Before
            if Real:
                Key = (getattr(Provider, "name", "?"), Kind)
                Pacer_.outcomes[Key] = Pacer_.outcomes.get(Key, 0) + 1
                Pacer_.trace.append((getattr(Provider, "name", "?"), "full" if Start is None else "part", Took, Rows, Err))
                Primary = getattr(Provider, "backoff_on_empty", True)  # Yahoo; fallbacks are not the throttle's concern
                if Kind == "OK":
                    Back = False
                    if Primary:
                        Pacer_.empties = 0
                elif Kind == "NO_DATA":  # delisted or unknown symbol: only a long run of empty answers looks like throttling
                    Pacer_.empties += 1 if Primary else 0
                    Back = Primary and Pacer_.empties >= EMPTY_RUN
                else:  # THROTTLED, NETWORK, API_ERROR
                    Back = True
                Pacer_.finished(Back, Took if Primary else None, Ticker, Interval)
    return pd.DataFrame(), "", Last
def _rescale_fallback(Raw: pd.DataFrame, Full: pd.DataFrame, S) -> pd.DataFrame:
    """A fallback quoting pence against pounds is rescaled when EVERY overlapping close is that
    factor away (within tolerance). Other currencies are never converted: they fail the overlap check."""
    Common = Raw.index.intersection(Full.index)
    if len(Common) == 0:
        return Raw
    Ratio = (pd.to_numeric(Raw.loc[Common, "Close"], errors="coerce") / Full.loc[Common, "close_raw"]).dropna()
    if Ratio.empty:
        return Raw
    Tol = S.f("overlap_tolerance")
    for F in (float(X) for X in S.tup("fallback_rescale_factors")):
        for Mult in (1.0 / F, F):  # fallback is F times smaller / larger than cached
            if ((Ratio / Mult - 1).abs() <= Tol).all() and abs(Mult - 1) > 1e-9:
                W = Raw.copy()
                for C in ("Open", "High", "Low", "Close", "Adj Close", "Dividends"):
                    W[C] = pd.to_numeric(W[C], errors="coerce") / Mult
                return W
    return Raw
def ordered_fallbacks(Fallbacks, Ticker: str, S) -> list:
    """Providers for this ticker's market in the order of the fallback_order_<market> setting.
    Known names (STOOQ, FT) not listed for the market are skipped; other names keep their given order."""
    from dl_fallback import market_of
    Order = [N.strip().upper() for N in S.s(f"fallback_order_{market_of(Ticker)}").split(",") if N.strip()]
    Listed = sorted((F for F in Fallbacks if F.name in Order), key=lambda F: Order.index(F.name))
    return Listed + [F for F in Fallbacks if F not in Listed and F.name not in ("STOOQ", "FT", "ALPHAVANTAGE", "AKSHARE", "SPARCERO")]
def _too_old(Fb, NeedDate: str, Now: datetime) -> bool:
    """Skip providers whose declared history limit cannot reach the requested date."""
    Max = getattr(Fb, "max_age_days", None)
    Rows = getattr(Fb, "max_history_rows", None)
    Age = (Now.date() - day_of(NeedDate).date()).days
    return (bool(Max) and Age > Max) or (bool(Rows) and np.busday_count(day_of(NeedDate).date(), Now.date()) >= Rows)
def _fallback_bars(Fb, Pacer_, Ticker, Interval, S, Full, Unit, Start, End, Now, NowText, Note, Trail=None):
    """One fallback request -> (bars frame, verdict, text). Verdict: MATCH, MISMATCH (contradicts the
    stored Yahoo closes) or NOOVERLAP (too few shared dates to judge). (None, '', '') when it gave nothing.
    Every failure is logged with its reason (FALLBACK_FAILED) and added to Trail. A response whose rows all
    fail validation counts as a failure of the provider (Fb.fail(): two in a row stop it for the run)."""
    def Say(Text: str) -> None:
        if Trail is not None:
            Trail.append(f"{Fb.name}: {Text}")
    if Interval != "1d":
        Say("SKIP: daily bars only")
        return None, "", ""
    Raw, Detected, Err = _call(Fb, Pacer_, Ticker, Interval, S, Start=Start, End=End, Retries=1)
    if Raw is None or Raw.empty:
        Why = getattr(Fb, "reason", "") or f"FAIL: empty answer ({Err or 'no reason given'})"
        Say(Why)
        if Why.startswith("FAIL"):
            Note("FALLBACK_FAILED", f"{Fb.name}: {Why}")
        return None, "", ""
    if Detected and Detected != Unit:
        if {Detected, Unit} <= {"GBP", "GBp"}:
            Factor = 100.0 if Detected == "GBP" else 0.01
            Raw = Raw.copy()
            for Col in ("Open", "High", "Low", "Close", "Adj Close", "Dividends"):
                Raw[Col] = pd.to_numeric(Raw[Col], errors="coerce") * Factor
        else:
            Why = f"FAIL: source unit {Detected} differs from stored unit {Unit}"
            Say(Why)
            Note("FALLBACK_UNIT_MISMATCH", f"{Fb.name}: {Why}")
            return None, "", ""
    Rows = len(Raw)
    Raw = clean_raw(Raw, Ticker, Interval, S, Now, False, Note)
    if Raw.empty:
        Why = f"FAIL: all {Rows} row(s) failed validation (invalid OHLC or volume, weekend or unfinished bar)"
        Say(Why)
        Note("FALLBACK_FAILED", f"{Fb.name}: {Why}")
        if hasattr(Fb, "fail"):
            Fb.fail()
        return None, "", ""
    Raw = _rescale_fallback(Raw, Full, S)
    New = raw_to_bars(Raw, Unit, Fb.name, NowText)
    Common = New.index.intersection(Full.index)
    if len(Common) < S.i("fallback_min_overlap_rows"):
        Why = f"only {len(Common)} overlap day(s)"
        Say(f"NOOVERLAP: {Why}")
        return New, "NOOVERLAP", Why
    Dev = (New.loc[Common, "close"] / Full.loc[Common, "close"] - 1).abs()
    Bad = int((Dev > S.f("overlap_tolerance")).sum())
    Why = f"{Bad} of {len(Common)} overlap closes differ"
    Say(f"{'MATCH' if Bad == 0 else 'FAIL: MISMATCH'}: {Why}")
    return New, ("MATCH" if Bad == 0 else "MISMATCH"), Why
def _try_fallbacks(Providers, Pacer_, Ticker, Interval, S, Cached, Full, Unit, Now, NowText, Note,
                   BackfillStart=None, PreserveKept=False):
    """Rows come from a fallback only after Yahoo failed, and only for tickers with full rows cached to
    check them against. Providers are walked in fallback_order_<market>. The first provider that MATCHES wins;
    one that contradicts the cache is dropped; with too little overlap the first such rows are kept as
    QUARANTINED (excluded until Yahoo confirms). The walk is logged as FALLBACK_TRAIL."""
    if Full.empty or not Unit:
        return None
    Latest = Full.index.max()
    Start = (day_of(Latest) - timedelta(days=S.i("fallback_overlap_days"))).strftime("%Y-%m-%d")
    if BackfillStart:
        Start = min(Start, BackfillStart)
    Quarantine, Trail, Result = None, [], None
    for Fb in ordered_fallbacks(Providers[1:], Ticker, S):
        if _too_old(Fb, BackfillStart or Latest, Now):
            Trail.append(f"{Fb.name}: SKIP: requested history exceeds provider limit")
            continue
        New, Verdict, Why = _fallback_bars(Fb, Pacer_, Ticker, Interval, S, Full, Unit, Start, None, Now, NowText, Note, Trail)
        if New is None:
            continue
        Take = New.index > Latest
        if BackfillStart:
            Take |= (New.index >= BackfillStart) & ~New.index.isin(Cached.index)
        Newer = New[Take].copy()
        if Newer.empty:
            Trail.append(f"{Fb.name}: FAIL: no rows after {Latest}")
            continue
        if Verdict == "MATCH":
            Result = (merge_new(Cached, Newer, None, PreserveKept=PreserveKept), len(Newer), Fb.name, Newer.index.min())
            break
        if Verdict == "MISMATCH":
            Note("FALLBACK_REJECTED", f"{Fb.name}: {Why}")
        elif Quarantine is None:
            Quarantine = (Fb, Newer, Why)
    if Result is None and Quarantine is not None:
        Fb, Newer, Why = Quarantine
        Newer["row_codes"] = "QUARANTINED"
        Note("FALLBACK_QUARANTINED", f"{Fb.name}: {len(Newer)} row(s) kept, {Why}")
        Result = (merge_new(Cached, Newer, None, PreserveKept=PreserveKept), len(Newer), Fb.name, Newer.index.min())
    if Trail:
        Note("FALLBACK_TRAIL", " | ".join(Trail) + (f" => {Result[2]}" if Result else " => no provider used"))
    return Result
def _repair_from_fallbacks(Providers, Pacer_, Ticker, Interval, S, Bars, Need, Unit, Start, End, Now, NowText, Note):
    """Yahoo could not fix these dates: try the fallbacks for them and for missing dates in the window,
    in fallback_order_<market>. MATCH: rows accepted. NOOVERLAP: rows added as QUARANTINED, but a BAD_TICK
    or FLAT_ZERO_VOL row is never replaced by an unchecked value. MISMATCH: dropped.
    The walk is logged as FALLBACK_TRAIL. Returns (bars, rows added)."""
    Full = Bars[[is_full_row(V) for V in Bars["row_codes"]]]
    if Full.empty or not Need:
        return Bars, 0
    NeedMin = min(Need)
    FStart = (day_of(NeedMin) - timedelta(days=S.i("fallback_overlap_days"))).strftime("%Y-%m-%d")
    Bad = {T for T in Need if any(C in ("BAD_TICK", "FLAT_ZERO_VOL") for C in split_codes(Bars.at[T, "row_codes"]))}
    Quarantine, Trail, Out = None, [], None
    for Fb in ordered_fallbacks(Providers[1:], Ticker, S):
        if _too_old(Fb, NeedMin, Now):
            Trail.append(f"{Fb.name}: SKIP: rows older than {getattr(Fb, 'max_age_days', '?')} days")
            continue
        New, Verdict, Why = _fallback_bars(Fb, Pacer_, Ticker, Interval, S, Full, Unit, FStart, End, Now, NowText, Note, Trail)
        if New is None:
            continue
        Take = New[New.index.isin(Need) | (~New.index.isin(Bars.index) & (New.index >= Start) & (New.index < End))]
        Take = Take[~Take.index.isin(Bars.index[Bars["source"] == "MANUAL"])]
        if Take.empty:
            Trail.append(f"{Fb.name}: FAIL: response has none of the {len(Need)} needed date(s)")
            continue
        if Verdict == "MATCH":
            Added = int((~Take.index.isin(Bars.index)).sum())
            Out = (merge_new(Bars, Take, None), Added, Fb.name)
            break
        if Verdict == "MISMATCH":
            Note("FALLBACK_REJECTED", f"{Fb.name}: {Why}")
        elif Quarantine is None:
            Quarantine = (Fb, Take, Why)
    if Out is None and Quarantine is not None:
        Fb, Take, Why = Quarantine
        Take = Take[~Take.index.isin(Bad)].copy()
        if not Take.empty:
            Take["row_codes"] = "QUARANTINED"
            Note("FALLBACK_QUARANTINED", f"{Fb.name}: {len(Take)} repair row(s) kept, {Why}")
            Out = (merge_new(Bars, Take, None), int((~Take.index.isin(Bars.index)).sum()), Fb.name)
        else:
            Trail.append(f"{Fb.name}: FAIL: unchecked rows are not allowed to replace flagged bars")
    if Trail:
        Note("FALLBACK_TRAIL", f"{Ticker} {min(Need)}..{max(Need)}: " + " | ".join(Trail) + (f" => {Out[2]}" if Out else " => no provider used"))
    return (Out[0], Out[1]) if Out else (Bars, 0)
def release_quarantine(Cached: pd.DataFrame, New: pd.DataFrame, S) -> pd.DataFrame:
    """Quarantined fallback rows are cleared when fresh Yahoo rows overlap them on enough dates and
    all of those closes match. Then every quarantined row of the ticker is cleared."""
    if Cached.empty or New is None or New.empty:
        return Cached
    Q = [T for T, V in zip(Cached.index, Cached["row_codes"]) if "QUARANTINED" in split_codes(V)]
    Common = [T for T in Q if T in New.index]
    if len(Common) < S.i("fallback_min_overlap_rows"):
        return Cached
    Dev = (New.loc[Common, "close"] / Cached.loc[Common, "close"] - 1).abs()
    if not (Dev <= S.f("overlap_tolerance")).all():
        return Cached
    W = Cached.copy()
    for T in Q:
        W.at[T, "row_codes"] = join_codes([C for C in split_codes(W.at[T, "row_codes"]) if C != "QUARANTINED"])
    return W
def repair_pass(Providers, Pacer_, Ticker, Interval, S, Bars, Unit, Now, NowText, Note):
    """Re-pull problem rows (NO_DOWNLOAD, INVALID_*, BAD_TICK). A failed attempt waits
    repair_retry_days; after repair_max_attempts a row becomes REPAIR_FAILED (no data) or
    GAP_ACCEPTED (a hole that could not be filled; the row itself has data)."""
    Provider = Providers[0]
    Max = S.i("repair_max_attempts")
    Due = [
        I for I, V in enumerate(Bars["row_codes"])
        if any(C in REPAIRABLE for C in split_codes(V))
        and int(Bars["repair_attempts"].iloc[I]) < Max
        and (Bars["retry_after_utc"].iloc[I] == "" or Bars["retry_after_utc"].iloc[I] <= NowText)
    ]
    if not Due:
        return Bars, 0, None
    Before = {Bars.index[I]: int(Bars["repair_attempts"].iloc[I]) for I in Due}
    Clusters, Cur = [], [Due[0]]
    for I in Due[1:]:
        if (day_of(Bars.index[I]) - day_of(Bars.index[Cur[-1]])).days > 30:
            Clusters.append(Cur)
            Cur = []
        Cur.append(I)
    Clusters.append(Cur)
    Floor = (Now - timedelta(days=full_days(Interval, S))).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    Handled: set[str] = set()
    ChangedFrom = None
    Filled = 0
    for Cl in Clusters[: S.i("repair_max_requests")]:
        for I in Cl:
            Handled.add(Bars.index[I])
        Start = max(day_of(Bars.index[Cl[0]]) - timedelta(days=1), Floor)
        Last = Cl[-1]
        Nxt = day_of(Bars.index[Last + 1]) if Last + 1 < len(Bars) else day_of(Bars.index[Last]) + timedelta(days=5)
        End = Nxt + timedelta(days=1)
        if Start >= End:
            continue  # older than the source serves: counts as a failed attempt
        Raw, Detected, _ = _call(Provider, Pacer_, Ticker, Interval, S, Start=Start.strftime("%Y-%m-%d"),
                                  End=End.strftime("%Y-%m-%d"), Retries=S.i("repair_request_retries"))
        try:
            resolve_unit(Detected, Unit, Unit, S)
        except UnitError as Exc:
            Note("REPAIR_UNIT_MISMATCH", str(Exc))
            Raw = pd.DataFrame()
        Raw = clean_raw(Raw, Ticker, Interval, S, Now, False, Note)
        DueTs = {Bars.index[I] for I in Cl}
        Fixed: set[str] = set()
        if not Raw.empty:
            New = raw_to_bars(Raw, Unit, Provider.name, NowText)
            New = New[New.index.isin(DueTs) | ~New.index.isin(Bars.index)]
            # Yahoo returning the identical BAD_TICK price is not a repair. Preserve
            # its flagged row rather than silently replacing it with a clean one.
            Unchanged = [Ts for Ts in New.index if Ts in DueTs
                         and any(C in ("BAD_TICK", "FLAT_ZERO_VOL") for C in split_codes(Bars.at[Ts, "row_codes"]))
                         and pd.notna(Bars.at[Ts, "close"]) and pd.notna(New.at[Ts, "close"])
                         and abs(New.at[Ts, "close"] / Bars.at[Ts, "close"] - 1) < 1e-9]
            New = New.drop(index=Unchanged)
            for Ts in New.index:  # a BAD_TICK row that Yahoo returns unchanged is not fixed
                Fixed.add(Ts)
            Filled += int((~New.index.isin(Bars.index)).sum())
            Bars = merge_new(Bars, New, None)
        Need = set(DueTs - Fixed)
        if len(Providers) > 1 and DueTs:  # also: rows Yahoo returned but that are still problems (a hole it cannot fill)
            Probe = flag_gaps(mechanical_pass(Bars, Ticker, Interval, S, From=min(DueTs)), S)
            Need |= {Ts for Ts in DueTs if Ts in Probe.index
                     and any(C in REPAIRABLE for C in split_codes(Probe.at[Ts, "row_codes"]))}
        if Need and len(Providers) > 1:
            old_index = Bars.index
            Bars, Extra = _repair_from_fallbacks(Providers, Pacer_, Ticker, Interval, S, Bars, Need, Unit,
                                                 Start.strftime("%Y-%m-%d"), End.strftime("%Y-%m-%d"), Now, NowText, Note)
            added = Bars.index.difference(old_index)
            if len(added):
                earliest = added.min()
                ChangedFrom = earliest if ChangedFrom is None else min(ChangedFrom, earliest)
            Filled += Extra
    if Handled:
        ChangedFrom = min(Handled) if ChangedFrom is None else min(ChangedFrom, min(Handled))
    Bars = mechanical_pass(Bars, Ticker, Interval, S, From=ChangedFrom)
    Bars = flag_gaps(Bars, S)
    Bars = statistical_pass(Bars, Ticker, Interval, S, From=ChangedFrom, Note=Note)
    Ok = valid_mask(Bars, S)
    Retry = (Now + timedelta(days=S.i("repair_retry_days"))).strftime(FMT)
    Final = False
    for Ts in Handled:
        if Ts not in Bars.index:
            continue
        Codes = split_codes(Bars.at[Ts, "row_codes"])
        if not any(C in REPAIRABLE for C in Codes):
            continue
        N = Before[Ts] + 1
        Bars.at[Ts, "repair_attempts"] = N
        if N >= Max:
            Gap = bool(Ok.loc[Ts]) and Codes == ["NO_DOWNLOAD"]
            Codes = [C for C in Codes if C not in REPAIRABLE] + ["GAP_ACCEPTED" if Gap else "REPAIR_FAILED"]
            Bars.at[Ts, "row_codes"] = join_codes(Codes)
            Bars.at[Ts, "retry_after_utc"] = ""
            Final = True
        else:
            Bars.at[Ts, "retry_after_utc"] = Retry
    if Final:
        Bars = settle(flag_gaps(Bars, S))
    else:
        Bars = settle(Bars)
    return Bars, Filled, ChangedFrom
# ---------------------------------------------------------------- one ticker (pull stage)
def fetch_ticker(Conn, Providers, Ticker: str, Interval: str, S, Pacer_: Pacer, *,
                 Force: bool = False, Now: datetime | None = None, BackfillDays: int = 0) -> FetchResult:
    """Pull stage: download, overlap check, fallbacks, mechanical checks on the new rows, gap flags,
    repair pass, save. The neighbour checks are queued (validation_state.dirty_from), not run here."""
    Now = Now or datetime.now(timezone.utc)
    NowText = Now.strftime(FMT)
    def Note(Rule: str, Detail: str) -> None:
        note_issue(Conn, Ticker, Interval, Rule, Detail, NowText)
    Cached = _timed(Pacer_, load_bars, Conn, Ticker, Interval)
    Info = dl_db.get_ticker(Conn, Ticker)
    UniUnit = (Info["price_unit"] if Info else "") or ""
    Stored = stored_unit(Cached)
    Full = Cached[[is_full_row(V) for V in Cached["row_codes"]]] if len(Cached) else Cached
    Latest = Full.index.max() if len(Full) else None
    Target = backfill_target(Interval, BackfillDays, Now)
    BackfillStart = Target if len(Cached) and needs_backfill(Cached.index.min(), Target) else None
    Unit = Stored if Stored in S.tup("allowed_units") else ""
    Merged, NewRows, Source, Msgs, Status = Cached, 0, "", [], "OK"
    RefreshFrom, ChangedFrom = None, None
    Due = Latest is None or (is_due(Latest, Interval, Ticker, S, Now)
                             and not checked_since_ready(Conn, Ticker, Interval, S, Now)
                             and not dormant_wait(Conn, Ticker, Interval, Latest, S, Now))
    DoDownload = bool(Providers) and (Force or Due or BackfillStart is not None)
    if DoDownload:
        Primary = Providers[0]
        Start = None if Latest is None else start_from(Latest, Interval, S, Now)
        if BackfillStart:
            Start = min(Start, BackfillStart) if Start else BackfillStart
        Quar = [T for T, V in zip(Cached.index, Cached["row_codes"]) if "QUARANTINED" in split_codes(V)]
        if Start is not None and Quar and Quar[0] < Start:  # fresh Yahoo rows must reach the quarantined ones
            Start = max(Quar[0], start_from(Quar[0], Interval, S, Now))
        Raw, Detected, Err = _call(Primary, Pacer_, Ticker, Interval, S, Start=Start)
        if Raw.empty:
            Fb = _try_fallbacks(Providers, Pacer_, Ticker, Interval, S, Cached, Full, Unit, Now, NowText, Note,
                                BackfillStart, BackfillDays > 0 and Interval == "1d")
            if Fb is None:
                Status = "FAILED"
                Msgs.append(f"download failed: {Err}")
                Note("DOWNLOAD_FAILED", Err)
            else:
                Merged, NewRows, Source, ChangedFrom = Fb
                Status = "FALLBACK"
                Msgs.append(f"{Source} rows used")
        else:
            try:
                Unit, UNotes = resolve_unit(Detected, UniUnit, Stored, S)
            except UnitError as Exc:
                Note("UNIT_ERROR_SOURCE", str(Exc))
                return FetchResult(Ticker, Interval, "UNIT_UNKNOWN", 0, "", str(Exc))
            for N in UNotes:
                Note("UNIT_NOTE", N)
            New = raw_to_bars(clean_raw(Raw, Ticker, Interval, S, Now, True, Note), Unit, Primary.name, NowText)
            if Start is not None and len(New):
                Verdict = check_overlap(Full, New, S)
                if Verdict != "ok":
                    # A restatement must reach the oldest stored bar, including history
                    # downloaded before the current full_days setting was increased.
                    FullStart = (Now - timedelta(days=full_days(Interval, S))).date().isoformat()
                    RefreshStart = min(FullStart, Cached.index.min()[:10], BackfillStart or FullStart)
                    Raw2, Detected2, Err2 = _call(Primary, Pacer_, Ticker, Interval, S, Start=RefreshStart)
                    try:
                        resolve_unit(Detected2, Unit, Unit, S)
                    except UnitError as Exc:
                        Note("REFRESH_UNIT_MISMATCH", str(Exc))
                        Raw2, Err2 = pd.DataFrame(), str(Exc)
                    if Raw2.empty:
                        Status = "FAILED"
                        Msgs.append(f"overlap check ({Verdict}) wants a full refresh, which failed: {Err2}")
                        Note("REFRESH_FAILED", f"{Verdict}: {Err2}")
                        New = New.iloc[0:0]
                    else:
                        New = raw_to_bars(clean_raw(Raw2, Ticker, Interval, S, Now, True, Note), Unit, Primary.name, NowText)
                        RefreshFrom = New.index.min() if len(New) else None
                        Hand = int(((Cached["source"] == "MANUAL") & Cached.index.isin(New.index)).sum())
                        if Hand:
                            Note("MANUAL_ROWS_PRESERVED", f"{Hand} manually fixed row(s) retained during refresh")
                        Missing = len(Cached.index[Cached.index >= (RefreshFrom or "9")].difference(New.index))
                        if Missing:
                            Note("PARTIAL_REFRESH", f"{Missing} previously stored timestamp(s) omitted by full response and preserved")
                        Msgs.append(f"full refresh ({Verdict}); unmatched and manual rows kept")
                        Note("REFRESH", f"{Verdict}: overlapping rows from {RefreshFrom} updated; old rows archived")
            NewRows = int((~New.index.isin(Cached.index)).sum())
            Preserve = BackfillDays > 0 and Interval == "1d"
            Base = release_quarantine(Cached, New, S) if RefreshFrom is None and not Preserve else Cached
            Merged = merge_new(Base, New, RefreshFrom, PreserveKept=Preserve)
            ChangedFrom = New.index.min() if len(New) else None
            if Status != "FAILED":
                Msgs.append(f"{NewRows} new row(s)")
    elif not Providers:
        Status = "VALIDATED_ONLY"
    else:
        Status = "SKIPPED_FRESH"
    if Merged.empty:
        return FetchResult(Ticker, Interval, Status if Status != "OK" else "FAILED", 0, Source, "; ".join(Msgs) or "no data")
    # mechanical checks: only the rows just pulled (they look at one row each)
    Final = mechanical_pass(Merged, Ticker, Interval, S, From=ChangedFrom) if ChangedFrom is not None else Merged
    Final = flag_gaps(Final, S)
    Final = settle(Final)
    if BackfillDays > 0 and Interval == "1d" and len(Cached):
        # Validation helpers may otherwise clear an accepted gap while filling its neighbours.
        Protected = protected_index(Cached, True).intersection(Final.index)
        if len(Protected):
            Final = Final.copy()
            # Keep the stored bar and prior decision, while retaining any new
            # validation findings (for example INVALID_OHLC on GAP_ACCEPTED).
            Codes = {T: join_codes(split_codes(Cached.at[T, "row_codes"]) +
                                   split_codes(Final.at[T, "row_codes"])) for T in Protected}
            Final.loc[Protected, BAR_COLUMNS] = Cached.loc[Protected, BAR_COLUMNS]
            for T, V in Codes.items():
                Final.at[T, "row_codes"] = V
    DirtyFrom = ChangedFrom
    if RefreshFrom is not None or not _same(Cached, Final):
        mark_dirty(Conn, Ticker, Interval, DirtyFrom)  # first: a stop between the two writes cannot lose it
        _timed(Pacer_, dl_db.replace_bars_delta, Conn, Ticker, Interval, Final, Cached,
               ArchiveFrom=RefreshFrom, Reason="refresh", NowText=NowText)
    return FetchResult(Ticker, Interval, Status, NewRows, Source or (Providers[0].name if Providers else ""), "; ".join(Msgs))
# ---------------------------------------------------------------- neighbour checks (second stage)
@dataclass
class JobResult:
    ticker: str
    interval: str
    seconds: float
    full: bool
    flagged: bool  # a new BAD_TICK appeared: worth a repair attempt in this run
def needs_job(Conn, Ticker: str, Interval: str, S) -> bool:
    if Conn.execute("SELECT 1 FROM bars WHERE ticker=? AND interval=? LIMIT 1", (Ticker, Interval)).fetchone() is None:
        return False
    St = get_state(Conn, Ticker, Interval)
    return St is None or St["rules_hash"] != rules_hash(S) or St["dirty_from"] != ""
def pending_jobs(Conn, S) -> list[tuple[str, str]]:
    """Every ticker/interval in the database whose neighbour checks are outstanding: dirty, rules
    changed since the last check, or never checked (for example rows imported from prices.csv)."""
    Rows = Conn.execute(
        "SELECT b.ticker, b.interval FROM (SELECT DISTINCT ticker, interval FROM bars) b "
        "LEFT JOIN validation_state v ON v.ticker = b.ticker AND v.interval = b.interval "
        "WHERE v.ticker IS NULL OR v.rules_hash <> ? OR v.dirty_from <> '' ORDER BY b.interval, b.ticker",
        (rules_hash(S),)).fetchall()
    return [(R[0], R[1]) for R in Rows]
def run_validation_job(Conn, Ticker: str, Interval: str, S) -> JobResult:
    """Neighbour-dependent checks for one ticker. A full pass when the ticker has no validation
    state (imported rows) or the rules changed; otherwise only rows from dirty_from on (plus the margin)."""
    T0 = time.perf_counter()
    St = get_state(Conn, Ticker, Interval)
    Hash = rules_hash(S)
    Full = St is None or St["rules_hash"] != Hash
    Dirty = "" if St is None else St["dirty_from"]
    Bars = load_bars(Conn, Ticker, Interval)
    def Note(Rule: str, Detail: str) -> None:
        note_issue(Conn, Ticker, Interval, Rule, Detail)
    Flagged = False
    if not Bars.empty:
        W = Bars
        if Full:
            W = mechanical_pass(W, Ticker, Interval, S, None)
            W = flag_gaps(W, S)
            W = statistical_pass(W, Ticker, Interval, S, None, Note)
        elif Dirty:
            W = statistical_pass(W, Ticker, Interval, S, Dirty, Note)
        if Interval == "1d":  # flag only: daily close vs that day's 15m range
            W = dl_crosscheck.crosscheck_pass(W, load_bars(Conn, Ticker, "15m"), Ticker, S, None if Full else Dirty, Note)
        W = settle(W)
        Was = {T for T, V in zip(Bars.index, Bars["row_codes"]) if any(C in ("BAD_TICK", "FLAT_ZERO_VOL") for C in split_codes(V))}
        Flagged = any(any(C in ("BAD_TICK", "FLAT_ZERO_VOL") for C in split_codes(V)) and T not in Was for T, V in zip(W.index, W["row_codes"]))
        if not _same(Bars, W):
            replace_bars(Conn, Ticker, Interval, W)
    set_clean(Conn, Ticker, Interval, Hash)
    return JobResult(Ticker, Interval, time.perf_counter() - T0, bool(Full), Flagged)
def repair_due_pairs(Conn, S, Tickers, Intervals, NowText: str) -> list[tuple[str, str]]:
    """Ticker/interval pairs that hold problem rows whose repair is due (attempts left, retry date reached)."""
    Cond = " OR ".join("row_codes LIKE ?" for _ in REPAIRABLE)
    Rows = Conn.execute(
        f"SELECT DISTINCT ticker, interval FROM bars WHERE ({Cond}) AND repair_attempts < ? "
        "AND (retry_after_utc='' OR retry_after_utc <= ?) ORDER BY ticker, interval",
        [f"%{C}%" for C in REPAIRABLE] + [S.i("repair_max_attempts"), NowText]).fetchall()
    Want, Ivs = set(Tickers), set(Intervals)
    return [(R[0], R[1]) for R in Rows if R[0] in Want and R[1] in Ivs]
def repair_only(Conn, Providers, Ticker: str, Interval: str, S, Pacer_: Pacer, Now: datetime) -> None:
    """Same-run repair of rows the second stage just flagged (BAD_TICK)."""
    Bars = _timed(Pacer_, load_bars, Conn, Ticker, Interval)
    Unit = stored_unit(Bars)
    if Bars.empty or Unit not in S.tup("allowed_units"):
        return
    NowText = Now.strftime(FMT)
    Final, _, From = repair_pass(Providers, Pacer_, Ticker, Interval, S, Bars, Unit, Now, NowText,
                                 lambda R, D: note_issue(Conn, Ticker, Interval, R, D, NowText))
    if not _same(Bars, Final):
        mark_dirty(Conn, Ticker, Interval, From)
        _timed(Pacer_, replace_bars, Conn, Ticker, Interval, Final)

def repair_intraday_gaps(Conn, Providers, Tickers, S, Pacer_, Now, Log=print, Halt=lambda: False):
    """Best-effort, targeted 15m gap recovery. Never delete an existing price bar.

    Peer calendars identify both completely absent sessions and omitted individual
    timestamps. A single Yahoo query per ticker/day can fill either kind of gap;
    dates beyond the provider retention window are reported, not erased.
    """
    from dl_gaps import find_gaps
    from dl_ticks import plan
    from collections import defaultdict

    Limit = S.i("intraday_gap_repair_max_requests")
    if not Providers or Limit <= 0 or not Tickers:
        return 0
    Want = set(Tickers)
    Session = {(T, D) for T, D in find_gaps(Conn, days=full_days("15m", S)) if T in Want}
    Ticks, _ = plan(Conn, S.i("null_check_days_15m"))
    PerDay = defaultdict(set)
    for T, D in Session:
        PerDay[(T, D)]  # an entirely missing day
    for T, Ts in Ticks:
        if T in Want:
            PerDay[(T, Ts[:10])].add(Ts)
    Floor = (Now - timedelta(days=full_days("15m", S))).date()
    Changed, Requests, Expired = 0, 0, 0
    for (T, Day), Missing in sorted(PerDay.items(), key=lambda P: P[0][1], reverse=True):
        if Requests >= Limit or Halt():
            break
        if day_of(Day).date() < Floor:
            Expired += 1
            continue
        Start = Day
        End = (day_of(Day) + timedelta(days=1)).strftime("%Y-%m-%d")
        Raw, Detected, Error = _call(Providers[0], Pacer_, T, "15m", S, Start=Start, End=End, Retries=1)
        Requests += 1
        if Raw.empty:
            note_issue(Conn, T, "15m", "INTRADAY_GAP_REPAIR", f"{Day}: {Error or 'no bars returned'}")
            continue
        Cached = load_bars(Conn, T, "15m")
        Unit = stored_unit(Cached)
        if Unit not in S.tup("allowed_units"):
            continue
        # Avoid mixing providers with inconsistent currencies.
        try:
            resolve_unit(Detected, Unit, Unit, S)
        except UnitError:
            note_issue(Conn, T, "15m", "INTRADAY_GAP_UNIT", f"{Day}: incompatible source currency {Detected}")
            continue
        Clean = clean_raw(Raw, T, "15m", S, Now, False,
                          lambda R, D: note_issue(Conn, T, "15m", R, D))
        if Clean.empty:
            continue
        New = raw_to_bars(Clean, Unit, Providers[0].name, Now.strftime(FMT))
        if New.empty:
            continue
        # Only fill missing timestamps or NULL_15M placeholders: untouched good
        # and manually corrected records keep their values and provenance.
        # Whole-session gaps need not depend on peer detection after the request:
        # every returned bar on that requested day is a candidate fill.
        Empty = ~New.index.isin(Cached.index)
        Null = New.index.isin(Cached.index[Cached["row_codes"].map(
            lambda C: "NULL_15M" in split_codes(C))])
        Take = New.loc[Empty | Null]
        if Take.empty:
            continue
        WithNew = merge_new(Cached, Take, None)
        mark_dirty(Conn, T, "15m", Take.index.min())
        replace_bars(Conn, T, "15m", WithNew)
        Changed += len(Take)
    if PerDay:
        Log(f"Intraday gap repair: {Requests} targeted request(s), {Changed} bar(s) filled, "
            f"{Expired} expired day(s), {max(len(PerDay) - Requests - Expired, 0)} deferred.")
    return Changed
# ---------------------------------------------------------------- whole universe
def download_all(*Args, **Kw):
    """Run _download_all with a gentle Ctrl+C: the first press finishes the ticker in progress and stops
    (saved work is kept, the checks that were left wait for the next run); a second press stops at once."""
    import signal
    Log = Kw.get("Log", print)
    Hit = {"n": 0}
    def Handler(Sig, Frame):
        Hit["n"] += 1
        signal.signal(signal.SIGINT, signal.default_int_handler)  # the next Ctrl+C is the hard stop
        Log("Ctrl+C: finishing the current ticker, then stopping. Press Ctrl+C again to stop at once.")
    try:
        Old = signal.signal(signal.SIGINT, Handler)
    except ValueError:  # not the main thread
        Old = None
    try:
        return _download_all(*Args, Halt=lambda: Hit["n"] > 0, **Kw)
    finally:
        if Old is not None:
            signal.signal(signal.SIGINT, Old)
def _download_all(Conn, Providers, Tickers: list[str], Intervals: list[str], S, *, Force=False, BackfillDays: int = 0,
                  Log=print, Sleep=time.sleep, Now: datetime | None = None, Every: int = 0,
                  MaxSeconds: float | None = None, Order: bool = True, Halt=lambda: False):
    """Pull every ticker; neighbour checks run in the waiting time between requests, the rest after
    the last request. Returns (results, stats)."""
    Pacer_ = Pacer(S, Sleep)
    Results: list[FetchResult] = []
    Queue: collections.deque = collections.deque()
    Flagged: list[tuple[str, str]] = []
    Stats = {"stopped_early": False, "missing_session_rows": 0, "jobs": 0, "full_jobs": 0, "in_wait_s": 0.0, "after_s": 0.0, "job_errors": 0, "wall_s": 0.0}
    Phase = {"where": "in_wait_s"}
    Queued: set[tuple[str, str]] = set()
    def Enqueue(T: str, I: str) -> None:
        if (T, I) not in Queued:
            Queued.add((T, I))
            Queue.append((T, I))
    CalcSkip: set[str] = set()
    CalcRefused: list = []
    Stats.update({"calc_units": 0, "calc_s": 0.0, "calc_max_s": 0.0, "calc_errors": 0})
    def IdleCalc() -> bool:
        """One dirty ticker's indicators per call (takes turns with validation jobs). A unit that outlasts the wait just
        delays the next request a little, as validation jobs do. A failing ticker stays dirty and is not retried this run."""
        import dl_calc
        if CalcRefused:
            return False
        try:
            Unit = dl_calc.next_unit(Conn, CalcSkip)
        except Exception as Exc:  # e.g. a refused parameter set: no ticker can be calculated this run
            CalcRefused.append(Exc)
            Stats["calc_errors"] += 1
            try:
                note_issue(Conn, "(all)", "1d", "INDICATOR_CALC_FAILED", f"{type(Exc).__name__}: {Exc}")
            except Exception:
                pass
            return False
        if Unit is None:
            return False
        T, Start = Unit
        T0 = time.monotonic()
        try:
            dl_calc.write_from(Conn, T, Start)
            Stats["calc_units"] += 1
        except Exception as Exc:
            CalcSkip.add(T)
            Stats["calc_errors"] += 1
            note_issue(Conn, T, "1d", "INDICATOR_CALC_FAILED", f"{type(Exc).__name__}: {Exc}")
        Took = time.monotonic() - T0
        Stats["calc_s"] += Took
        Stats["calc_max_s"] = max(Stats["calc_max_s"], Took)
        return True
    def IdleValidation() -> bool:
        if not Queue:
            return False
        T, I = Queue.popleft()
        Queued.discard((T, I))
        try:
            R = run_validation_job(Conn, T, I, S)
            Stats["jobs"] += 1
            Stats["full_jobs"] += int(R.full)
            Stats[Phase["where"]] += R.seconds
            if R.flagged:
                Flagged.append((T, I))
        except Exception as Exc:  # the ticker stays dirty and is retried next run
            Stats["job_errors"] += 1
            note_issue(Conn, T, I, "VALIDATION_JOB_FAILED", f"{type(Exc).__name__}: {Exc}")
        return True
    Turn = {"calc": False}
    Slice = {"left": 0, "started": None}
    def Idle() -> bool:
        """Share a per-ticker budget between validation and indicator jobs."""
        if Slice["left"] <= 0:
            return False
        limit = S.f("idle_work_soft_s")
        if Slice["started"] is None:
            Slice["started"] = time.monotonic()
        if limit > 0 and time.monotonic() - Slice["started"] >= limit:
            return False
        Order = (IdleCalc, IdleValidation) if Turn["calc"] else (IdleValidation, IdleCalc)
        for Fn in Order:
            if Fn():
                Slice["left"] -= 1
                Turn["calc"] = not Turn["calc"]
                return True
        return False
    Pacer_.idle = Idle
    for Fb in Providers[1:]:
        if hasattr(Fb, "begin_run"):
            Fb.begin_run()  # per-run call caps and stops start fresh
    for T, I in pending_jobs(Conn, S):  # startup: outstanding work from earlier runs goes the same route
        Enqueue(T, I)
    Stats["startup_jobs"] = len(Queue)
    if Queue:
        Log(f"Startup: {len(Queue)} validation job(s) outstanding from earlier runs; they run in the request waits.")
    Consecutive, Start = 0, time.time()
    RunNow = Now or datetime.now(timezone.utc)
    Stamp = RunNow.strftime(FMT)
    Stop = False
    Plan: dict[str, list[str]] = {}
    for Interval in Intervals:
        Due = due_tickers(Conn, Tickers, Interval, S, RunNow, Force, BackfillDays) if Providers else list(Tickers)
        Plan[Interval] = staleness_order(Conn, Due, Interval) if Order else Due
        DueSet = set(Due)
        Fresh = [T for T in Tickers if T not in DueSet]
        Results.extend(FetchResult(T, Interval, "SKIPPED_FRESH") for T in Fresh)  # up to date: not logged, not shown
        Log(f"{Interval}: {len(Due)} of {len(Tickers)} ticker(s) need a download; {len(Fresh)} up to date")
    Total = sum(len(V) for V in Plan.values())
    Done, LastDraw = 0, 0.0
    Stats["skipped_fresh"] = len(Results)
    for Interval in Intervals:
        for Ticker in Plan[Interval]:
            if Halt():
                Log(f"Stopped by Ctrl+C after {Done} of {Total} ticker/interval jobs; everything pulled so far is saved. Run again to continue.")
                Stats["stopped_early"] = True
                Stats["interrupted"] = True
                Stop = True
                break
            if MaxSeconds is not None and time.time() - Start > MaxSeconds:
                Log(f"Time limit reached after {Done} of {Total} ticker/interval jobs; the rest wait for the next run.")
                Stats["stopped_early"] = True
                Stop = True
                break
            if Consecutive >= S.i("max_consecutive_failures"):
                Log(f"Stopping: {Consecutive} tickers in a row failed (probably throttled). Cached data is kept.")
                Stop = True
                break
            Began = time.time()
            pending_calc = 0
            if dl_db._has_table(Conn, "indicator_state"):
                pending_calc = Conn.execute(
                    "SELECT COUNT(*) FROM indicator_state WHERE interval='1d' AND dirty_from<>'' AND ticker<>'(all)'"
                ).fetchone()[0]
            Slice["left"] = idle_quota(len(Queue) + pending_calc, Total - Done)
            Slice["started"] = None
            Pacer_.reset_trace()
            CalcBefore = Stats["calc_s"]
            try:
                R = fetch_ticker(Conn, Providers, Ticker, Interval, S, Pacer_, Force=Force, Now=RunNow, BackfillDays=BackfillDays)
            except Exception as Exc:  # one bad ticker must not stop the run
                R = FetchResult(Ticker, Interval, "FAILED", 0, "", f"{type(Exc).__name__}: {Exc}")
            Results.append(R)
            Done += 1
            if R.status == "FAILED":
                Consecutive += 1
            elif R.status not in ("SKIPPED_FRESH", "UNIT_UNKNOWN", "VALIDATED_ONLY"):
                Consecutive = 0
            if needs_job(Conn, Ticker, Interval, S):
                Enqueue(Ticker, Interval)
            Spent = time.time() - Began
            Msg = R.message
            if Spent >= S.f("log_slow_ticker_s"):
                Detail = Pacer_.breakdown(Spent)
                Msg = f"{R.message} | slow {Spent:.1f}s: {Detail}"
                Log(f"  slow: {R.ticker} {R.interval} {Spent:.1f}s [{R.status}] {R.message} | {Detail}")
            with Conn:
                Conn.execute(
                    "INSERT INTO fetch_log (run_utc,ticker,interval,status,new_rows,source,message) VALUES (?,?,?,?,?,?,?)",
                    (Stamp, R.ticker, R.interval, R.status, R.new_rows, R.source, Msg))
            N = Done
            Bar = getattr(Log, "bar", None)
            if Bar and (time.time() - LastDraw >= 0.15 or N == Total):  # a slow terminal must not set the pace
                LastDraw = time.time()
                Bar(progress_line(N, Total, R.ticker, R.source or R.status, time.time() - Began, time.time() - Start,
                                  Api=sum(X[2] for X in Pacer_.trace), Idle=Pacer_.work_s, Sleep=Pacer_.sleep_s, Db=Pacer_.db_s)
                    + (f"  (slow, +{Pacer_.extra_for(R.ticker, R.interval):.1f} s wait)" if Pacer_.extra_for(R.ticker, R.interval) >= 0.1 else ""))
            if Every and (N % Every == 0 or N == Total):
                Log(f"  {N}/{Total} pulled, {time.time() - Start:.0f}s, {len(Queue)} validation job(s) waiting")
        if Stop:
            break
    Pacer_.idle = None
    if Providers:
        Log(f"Download pass completed (time taken: {fmt_secs(time.time() - Start)}) - {Done} ticker/interval job(s) downloaded, {Stats['skipped_fresh']} already up to date")
    else:
        Log(f"Download pass skipped (validate only, time taken: {fmt_secs(time.time() - Start)}) - no requests made")
    if Stats.get("interrupted"):
        Stats["wall_s"] = time.time() - Start
        Stats["outcomes"], Stats["requests"], Stats["due"], Stats["downloaded"] = Pacer_.outcome_text(), Pacer_.requests, Total, Done
        Log(f"Request outcomes - {Pacer_.outcome_text()}")
        Log(f"Requests made: {Pacer_.requests} for {Done} ticker/interval jobs. Validation and repair checks that were left run next time.")
        return Results, Stats
    Mark = time.time()
    Phase["where"] = "after_s"
    Pacer_.idle = IdleValidation
    Left = len(Queue)
    Tick = time.time()
    while IdleValidation():
        if time.time() - Tick >= 10:
            Tick = time.time()
            Log(f"  Validation {Left - len(Queue)}/{Left} job(s), {time.time() - Mark:.0f}s")
    Pacer_.idle = None
    Log(f"Validation pass completed (time taken: {fmt_secs(time.time() - Mark)}) - {Left} job(s) left after the downloads")
    Repair = list(Flagged)
    if Providers:  # repairs run here, after every download, not inside each ticker
        Repair += [P for P in repair_due_pairs(Conn, S, Tickers, Intervals, RunNow.strftime(FMT)) if P not in Repair]
    Mark = time.time()
    if Providers:
        Ok = {R.ticker for R in Results if R.interval == "1d" and R.status in ("OK", "FALLBACK", "SKIPPED_FRESH")}
        try:
            Missing = missing_sessions_pass(Conn, S, Ok, RunNow, Log)
        except Exception as Exc:
            Missing = []
            Log(f"Missing-session check failed: {type(Exc).__name__}: {Exc}")
        Stats["missing_session_rows"] = len(Missing)
        Repair += [P for P in Missing if P not in Repair]
        Log(f"Missing-session pass completed (time taken: {fmt_secs(time.time() - Mark)}) - {len(Missing)} ticker/interval(s) with missing sessions")
    Mark = time.time()
    if Providers and Repair:
        for T, I in Repair:
            if Halt():
                Log("Stopped by Ctrl+C during the repair pass; the repairs left run next time.")
                Stats["interrupted"] = True
                break
            Pacer_.reset_trace()
            Began = time.time()
            try:
                repair_only(Conn, Providers, T, I, S, Pacer_, RunNow)
                if time.time() - Began >= S.f("log_slow_ticker_s"):
                    Log(f"  slow repair: {T} {I} {time.time() - Began:.1f}s | {Pacer_.breakdown(time.time() - Began)}")
                if needs_job(Conn, T, I, S):
                    R = run_validation_job(Conn, T, I, S)
                    Stats["jobs"] += 1
                    Stats["after_s"] += R.seconds
            except Exception as Exc:
                note_issue(Conn, T, I, "REPAIR_FAILED_RUN", f"{type(Exc).__name__}: {Exc}")
    if Providers and Repair:
        Log(f"Repair pass completed (time taken: {fmt_secs(time.time() - Mark)}) - {len(Repair)} ticker/interval(s) checked")
    if Providers and "15m" in Intervals and not Stop and not Halt():
        try:
            Stats["intraday_gap_rows"] = repair_intraday_gaps(
                Conn, Providers, Tickers, S, Pacer_, RunNow, Log, Halt)
        except Exception as Exc:
            Stats["intraday_gap_error"] = str(Exc)
            Log(f"Intraday gap repair failed: {type(Exc).__name__}: {Exc}")
    Stats["wall_s"] = time.time() - Start
    Stats["outcomes"], Stats["requests"], Stats["due"], Stats["downloaded"] = Pacer_.outcome_text(), Pacer_.requests, Total, Done
    Log(f"Request outcomes - {Pacer_.outcome_text()}")
    Log(f"Requests made: {Pacer_.requests} for {Done} ticker/interval jobs.")
    Log(f"Validation: {Stats['jobs']} job(s) ({Stats['full_jobs']} full), {Stats['in_wait_s']:.1f}s inside request waits, "
        f"{Stats['after_s']:.1f}s after the last request, {Stats['job_errors']} error(s); run took {Stats['wall_s']:.0f}s")
    Log(f"Indicators in request waits: {Stats['calc_units']} ticker(s), {Stats['calc_s']:.1f}s in total, longest {Stats['calc_max_s']:.1f}s, {Stats['calc_errors']} error(s)")
    return Results, Stats
