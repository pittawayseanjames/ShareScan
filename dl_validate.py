"""dl_validate.py - row rules, split by what they need to look at.

MECHANICAL (row-local, run when the row is pulled):
  NO_DOWNLOAD / NO_TRADING (placeholder), INVALID_OHLC, INVALID_VOLUME, ZERO_VOLUME, WEEKEND
STRUCTURAL (calendar holes, run on the whole ticker, cheap):
  NO_DOWNLOAD on the row before a hole, GAP_ACCEPTED
NEIGHBOUR (need the rows around, run after the pull, new rows plus a margin):
  BAD_TICK, UNIT_ERROR, LARGE_MOVE, STALE_PRICE, FLAT_ZERO_VOL (daily bars only)
KEPT (never recomputed): REPAIR_FAILED, GAP_ACCEPTED, QUARANTINED, MANUAL (fixed or accepted by hand), MANUAL_EXCLUDED

All thresholds come from the settings table. rules_hash(S) changes when any of them changes.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

RULES_VERSION = "4"
RULE_KEYS = ("ohlc_tolerance", "ohlc_widen_max", "bad_tick_threshold", "large_move_threshold",
             "unit_error_ratio", "stale_run_length", "max_gap_days", "weekend_tickers", "non_trading_dates",
             "flat_zero_vol_move", "flat_zero_vol_lookback", "flat_zero_vol_max_prior",
             "volume_spike_ratio", "volume_spike_window", "fault_dates")

MECH_CODES = ("NO_DOWNLOAD", "NO_TRADING", "INVALID_OHLC", "INVALID_VOLUME", "ZERO_VOLUME", "WEEKEND")
STAT_CODES = ("BAD_TICK", "LARGE_MOVE", "STALE_PRICE", "UNIT_ERROR", "FLAT_ZERO_VOL", "VOLUME_SPIKE", "FAULT_DATE")
KEPT_STATES = ("REPAIR_FAILED", "GAP_ACCEPTED", "UNIT_ERROR", "QUARANTINED")
FINAL_STATES = ("REPAIR_FAILED", "GAP_ACCEPTED", "UNIT_ERROR")
REPAIRABLE = ("NO_DOWNLOAD", "INVALID_OHLC", "INVALID_VOLUME", "BAD_TICK", "FLAT_ZERO_VOL")
BASELINE_SKIP = ("MANUAL_EXCLUDED", "QUARANTINED", "REPAIR_FAILED", "FAULT_DATE")  # never the "last valid close"
ALLOWED_FLAGS = ("ZERO_VOLUME", "GAP_ACCEPTED", "LARGE_MOVE", "STALE_PRICE", "MANUAL", "DAILY_15M_RANGE",
                "ZERO_VOL_15M", "VOLUME_SPIKE")
LOCKED = ("REPAIR_FAILED", "MANUAL", "MANUAL_EXCLUDED", "NULL_15M")  # rules never rewrite these rows
PRICE_FIELDS = ("open", "high", "low", "close", "volume")


def fault_days(S, Ticker: str) -> frozenset:
    """Confirmed fault dates for this ticker from the setting fault_dates, e.g. "L:2025-10-24,L:2026-12-21" (L = tickers ending .L; ALL = every ticker)."""
    Out = set()
    for Item in str(S.d.get("fault_dates", "")).split(","):
        Market, _, Day = Item.strip().partition(":")
        Market, Day = Market.strip().upper(), Day.strip()
        if Day and (Market == "ALL" or (Market == "L" and Ticker.upper().endswith(".L"))):
            Out.add(Day)
    return frozenset(Out)


def rules_hash(S) -> str:
    Text = "|".join(f"{K}={S.d.get(K, '')}" for K in RULE_KEYS) + f"|v{RULES_VERSION}"
    return hashlib.md5(Text.encode()).hexdigest()[:12]


def split_codes(Value: object) -> list[str]:
    if Value is None:
        return []
    Text = str(Value).strip()
    if not Text or Text.lower() == "nan":
        return []
    return [P.strip() for P in Text.split(";") if P.strip()]


def join_codes(Codes: list[str]) -> str:
    Out: list[str] = []
    for C in Codes:
        if C and C not in Out:
            Out.append(C)
    return ";".join(Out)


def is_full_row(Value: object) -> bool:
    return all(C in ALLOWED_FLAGS for C in split_codes(Value))


def is_24x7(Ticker: str, S) -> bool:
    return str(Ticker).upper().endswith(S.tup("weekend_tickers"))


def finite_tolerance(value) -> float:
    """Reject missing, nonnumeric and non-finite OHLC tolerances."""
    try:
        tol = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("ohlc_tolerance must be a finite non-negative number.") from None
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("ohlc_tolerance must be a finite non-negative number.")
    return tol


def ohlc_tolerance(S) -> float:
    return finite_tolerance(S.d.get("ohlc_tolerance"))


def ohlc_valid(O, H, L, C, Tol: float) -> pd.Series:
    Tol = finite_tolerance(Tol)
    return (
        np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C)
        & (O > 0) & (H > 0) & (L > 0) & (C > 0)
        & (H * (1 + Tol) >= L) & (H * (1 + Tol) >= O) & (H * (1 + Tol) >= C)
        & (L * (1 - Tol) <= O) & (L * (1 - Tol) <= C)
    )


def widen_ohlc(Raw: pd.DataFrame, S) -> pd.DataFrame:
    """Provider frame (Open/High/Low/Close). A small break of High/Low by Open or Close is widened
    (Yahoo's London High/Low often leave out the closing auction). No price is invented."""
    Max, Tol = S.f("ohlc_widen_max"), ohlc_tolerance(S)
    if Max <= 0 or Raw is None or Raw.empty:
        return Raw
    O, H, L, C = (pd.to_numeric(Raw[X], errors="coerce") for X in ("Open", "High", "Low", "Close"))
    Top, Bot = np.maximum(O, C), np.minimum(O, C)
    Fix = (
        np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C)
        & (O > 0) & (H > 0) & (L > 0) & (C > 0)
        & (H * (1 + Tol) >= L) & ((Top > H * (1 + Tol)) | (Bot < L * (1 - Tol)))
        & (np.maximum(Top / H - 1, 1 - Bot / L) <= Max)
    ).to_numpy()
    if not Fix.any():
        return Raw
    Both = pd.concat([O, H, L, C], axis=1)
    W = Raw.copy()
    W.loc[Fix, "High"] = Both.max(axis=1).to_numpy()[Fix]
    W.loc[Fix, "Low"] = Both.min(axis=1).to_numpy()[Fix]
    return W


def valid_mask(Bars: pd.DataFrame, S) -> pd.Series:
    O, H, L, C, V = (pd.to_numeric(Bars[X], errors="coerce") for X in PRICE_FIELDS)
    return ohlc_valid(O, H, L, C, ohlc_tolerance(S)) & np.isfinite(V) & (V >= 0)


def _placeholder(W: pd.DataFrame) -> np.ndarray:
    return W[list(PRICE_FIELDS)].isna().all(axis=1).to_numpy()


# ------------------------------------------------------------------ mechanical
def mechanical_pass(Df: pd.DataFrame, Ticker: str, Interval: str, S, From: str | None = None) -> pd.DataFrame:
    """Row-local checks for rows with ts >= From (None = every row). Only MECH_CODES are rewritten."""
    if Df is None or Df.empty:
        return Df
    W = Df.sort_index().copy()
    P = 0 if From is None else int(W.index.searchsorted(From))
    if P >= len(W):
        return W
    O, H, L, C, V = (pd.to_numeric(W[X], errors="coerce") for X in PRICE_FIELDS)
    Placeholder = _placeholder(W)
    OkOhlc = ohlc_valid(O, H, L, C, ohlc_tolerance(S)).to_numpy()
    OkVol = (np.isfinite(V) & (V >= 0)).to_numpy()
    ZeroVol = ((V == 0) & (not Ticker.startswith("^"))).to_numpy()
    Dates = [str(I)[:10] for I in W.index]
    WeekendDay = (pd.DatetimeIndex(pd.to_datetime(Dates)).day_of_week.to_numpy() >= 5) & (not is_24x7(Ticker, S))
    Holidays = set(S.tup("non_trading_dates"))
    Codes = W["row_codes"].tolist()
    for I in range(P, len(W)):
        Prior = split_codes(Codes[I])
        if any(X in LOCKED for X in Prior):
            continue
        New = [X for X in Prior if X not in MECH_CODES]
        if Placeholder[I]:
            New.append("NO_TRADING" if (WeekendDay[I] or Dates[I] in Holidays) else "NO_DOWNLOAD")
        else:
            if not OkOhlc[I]:
                New.append("INVALID_OHLC")
            if not OkVol[I]:
                New.append("INVALID_VOLUME")
            if ZeroVol[I]:
                New.append("ZERO_VOLUME")
            if WeekendDay[I]:
                New.append("WEEKEND")
        Codes[I] = join_codes(New)
    W["row_codes"] = Codes
    return W


# ------------------------------------------------------------------ structural
def flag_gaps(W: pd.DataFrame, S) -> pd.DataFrame:
    """Calendar-day holes above max_gap_days: the row before the hole gets NO_DOWNLOAD (unless
    GAP_ACCEPTED). A filled hole clears NO_DOWNLOAD / GAP_ACCEPTED on that row."""
    if W is None or len(W) < 2:
        return W
    Day = pd.Series(pd.to_datetime([str(I)[:10] for I in W.index]), index=W.index)
    Gap = ((Day.shift(-1) - Day).dt.days > S.i("max_gap_days")).to_numpy()
    Codes = [set(split_codes(c)) for c in W["row_codes"]]
    HasNd = np.array(["NO_DOWNLOAD" in c for c in Codes], dtype=bool)
    HasGa = np.array(["GAP_ACCEPTED" in c for c in Codes], dtype=bool)
    Place = _placeholder(W)
    Need = Gap | (HasNd & ~Place) | (HasGa & ~Gap)
    if not Need.any():
        return W
    W = W.copy()
    List = W["row_codes"].tolist()
    for I in np.flatnonzero(Need):
        Cs = split_codes(List[I])
        if any(C in LOCKED for C in Cs):
            continue
        if Gap[I]:
            if "GAP_ACCEPTED" not in Cs and "REPAIR_FAILED" not in Cs:
                Cs.append("NO_DOWNLOAD")
        else:
            Cs = [X for X in Cs if X != "GAP_ACCEPTED"]
            if not Place[I]:
                Cs = [X for X in Cs if X != "NO_DOWNLOAD"]
        List[I] = join_codes(Cs)
    W["row_codes"] = List
    return W


def settle(W: pd.DataFrame) -> pd.DataFrame:
    """Rows with no repairable code and no final state are settled: clear repair counters."""
    if W is None or W.empty:
        return W
    Done = np.array([not any(X in REPAIRABLE or X in FINAL_STATES for X in split_codes(V)) for V in W["row_codes"]])
    Left = Done & ((W["repair_attempts"].to_numpy() > 0) | (W["retry_after_utc"].astype(str).to_numpy() != ""))
    if not Left.any():
        return W
    W = W.copy()
    W.loc[Left, "repair_attempts"] = 0
    W.loc[Left, "retry_after_utc"] = ""
    return W


# ------------------------------------------------------------------ neighbour checks
def statistical_pass(Df: pd.DataFrame, Ticker: str, Interval: str, S, From: str | None = None, Note=None) -> pd.DataFrame:
    """BAD_TICK, UNIT_ERROR, LARGE_MOVE, STALE_PRICE (daily bars). Rows from ts >= From are
    re-checked, plus the row before (its next-day move changed). The window starts
    validation_margin_rows earlier so those rows have their neighbours. Only STAT_CODES are rewritten."""
    if Df is None or Df.empty or Interval != "1d":
        return Df
    W = Df.sort_index().copy()
    N = len(W)
    P = 0 if From is None else int(W.index.searchsorted(From))
    if P >= N:
        return W
    Lookback = S.i("flat_zero_vol_lookback") if "flat_zero_vol_lookback" in S.d else 20
    SpikeWin = S.i("volume_spike_window") if "volume_spike_window" in S.d else 250
    Margin = max(2, S.i("validation_margin_rows"), Lookback + 1, SpikeWin + 1)
    Start = max(0, P - Margin)
    Write = max(P - 1, 0) if Start == 0 else max(P - 1, Start + 1)
    Win = W.iloc[Start:]
    Close = pd.to_numeric(Win["close"], errors="coerce").astype(float)
    Place = _placeholder(Win)
    O, H, L, Vol = (pd.to_numeric(Win[X], errors="coerce").astype(float) for X in ("open", "high", "low", "volume"))
    # Flat OHLC with zero volume: never a baseline for its neighbours.
    Flat = ((O == H) & (H == L) & (L == Close) & Close.notna() & (Close > 0) & (Vol == 0)
            & (not Ticker.startswith("^"))).to_numpy()
    # Baseline = last VALID close: not a null placeholder, an invalid, excluded or flat zero-volume row.
    Faults = fault_days(S, Ticker)
    FaultRow = np.array([str(X)[:10] in Faults for X in Win.index], dtype=bool)
    Skip = np.array([any(X in BASELINE_SKIP for X in split_codes(C)) for C in Win["row_codes"]]) | FaultRow
    Good = ohlc_valid(O, H, L, Close, ohlc_tolerance(S)).to_numpy() & ~Place & ~Skip & ~Flat
    Anchor = Close.where(pd.Series(Good, index=Win.index))
    Prev = Anchor.ffill().shift(1)
    Nxt = Anchor.bfill().shift(-1)
    Adj = Close.shift(1)  # adjacent row: only for the stale-price run
    Ret, NextRet = Close / Prev - 1.0, Nxt / Close - 1.0
    Bt, Lm, Ur = S.f("bad_tick_threshold"), S.f("large_move_threshold"), S.f("unit_error_ratio")
    Reverted = (Nxt / Prev - 1.0).abs() <= Lm / 2.0
    BtS = (Ret.abs() > Bt) & (NextRet.abs() > Bt / 2.0) & (Ret * NextRet < 0) & Reverted
    After = BtS.shift(1, fill_value=False)
    Bad = BtS.to_numpy()
    Unit = (((Close / Prev >= Ur) | (Close / Prev <= 1.0 / Ur)) & ~BtS & ~After).to_numpy()
    Large = ((Ret.abs() > Lm) & ~BtS & ~After).to_numpy()
    Same = Close.eq(Adj) & Close.notna()
    Run = Same.groupby((~Same).cumsum()).cumsum() + 1
    Stale = ((Run >= S.i("stale_run_length")) & ~pd.Series(Place, index=Win.index)).to_numpy()
    # FLAT_ZERO_VOL: flat zero-volume bar far from the last valid close, on a ticker that rarely has zero volume.
    MoveMin = S.f("flat_zero_vol_move") if "flat_zero_vol_move" in S.d else 0.10
    MaxPrior = S.i("flat_zero_vol_max_prior") if "flat_zero_vol_max_prior" in S.d else 2
    Zero = pd.Series((Vol == 0).to_numpy(), index=Win.index).astype(int)
    PriorZero = Zero.shift(1).rolling(Lookback, min_periods=1).sum().fillna(0).to_numpy()
    FlatZ = Flat & ((Close / Prev - 1.0).abs() > MoveMin).to_numpy() & (PriorZero <= MaxPrior)

    SpikeX = S.f("volume_spike_ratio") if "volume_spike_ratio" in S.d else 12.0
    Med = Vol.where(Vol > 0).shift(1).rolling(SpikeWin, min_periods=min(60, SpikeWin)).median()
    Spike = ((Vol > SpikeX * Med) & Med.notna()).to_numpy()

    Codes = W["row_codes"].tolist()
    for I in range(Write - Start, len(Win)):
        Pos = Start + I
        Prior = split_codes(Codes[Pos])
        if any(X in LOCKED for X in Prior):
            continue
        New = [X for X in Prior if X not in STAT_CODES]
        if not Place[I]:
            if Unit[I]:
                New.append("UNIT_ERROR")
                if Note:
                    Note("UNIT_ERROR", f"{W.index[Pos]} close jump about {Ur:g}x or its inverse")
            if FlatZ[I]:
                New.append("FLAT_ZERO_VOL")
                if Note:
                    Note("FLAT_ZERO_VOL", f"{W.index[Pos]} flat zero-volume bar {Close.iloc[I]:g} vs last valid close {Prev.iloc[I]:g}")
            if Bad[I]:
                New.append("BAD_TICK")
            elif Large[I]:
                New.append("LARGE_MOVE")
            if Stale[I]:
                New.append("STALE_PRICE")
            if Spike[I]:
                New.append("VOLUME_SPIKE")
            if FaultRow[I]:
                New.append("FAULT_DATE")
        Codes[Pos] = join_codes(New)
    W["row_codes"] = Codes
    return W


def validate_bars(Df: pd.DataFrame, Ticker: str, Interval: str, S, Note=None) -> pd.DataFrame:
    """Everything, over every row (used after a rule change, for imported rows, and in tests)."""
    if Df is None or Df.empty:
        return Df
    W = mechanical_pass(Df, Ticker, Interval, S, None)
    W = flag_gaps(W, S)
    W = statistical_pass(W, Ticker, Interval, S, None, Note)
    return settle(W)
