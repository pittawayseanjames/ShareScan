"""tn_signals.py - V2-native (builtin) signal engine for all 106 registry IDs.

No legacy imports. Every handler is a pure, causal (strictly trailing)
pandas/numpy expression on a per-ticker frame built once from the read-only
arena arrays:

  * no Python row loops in the handlers; rolling/window maths uses pandas
    rolling/ewm or numpy sliding windows and cumulative sums;
  * no future data: a value at usable row i uses rows <= i only. Tests whose
    legacy form reads forward bars (AB5, M7, N12, N17) shift the result so the
    value is the last one known at the anchor bar;
  * the input frame is never mutated; handlers return new Series/arrays.

Bench_Close and Bench_Ret_1 come from the real benchmark ticker series in the
arena (the share's benchmark field, or Arena.benchmark_ticker as fallback),
aligned by trading date with a trailing as-of join (zero lookahead). When no
usable benchmark exists both columns are NaN; benchmark-relative tests then
return NaN and are recorded as no_signal, never a fabricated self-benchmark.

Common trailing series (Ret_1, true range, rolling vol, SMA cache, volume,
zero-return mask) are shared per (arena, ticker). Per-test series and frames
live in bounded LRU caches guarded by a lock. clear_signal_caches() evicts
entries for one finished arena (or all arenas).
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd

import tn_purpose as stp
from tn_arena import Arena, benchmark_close, fakedata_mask

NaN = float("nan")
RANGE_WINDOW = 252
ATR_WINDOW = 14
TRADING_DAYS = 252
TARGET_SIGMAS, TARGET_ROWS, TARGET_MIN, TARGET_MAX, TARGET_VOL_WINDOW = 1.5, 10, 0.04, 0.25, 60

# IDs that already had a builtin signal before this batch.
PRIOR_BUILTIN: tuple[str, ...] = (
    "Mom_20", "Rel_Mom_60", "Drawdown_252", "Range_Pos_252", "Vol_Ratio", "Dist_SMA_50", "ATR_Pct",
)

FAMILIES = ("Base", "M", "N", "O", "AB", "AG", "AE", "U", "T", "W", "AC", "AD", "Z")


def family_of(TestID: str) -> str:
    if TestID in PRIOR_BUILTIN or TestID in ("Trend_SMA50_Falling", "T3_Close_Location_Weak", "T_Open_Close_Fade"):
        return "Base"
    for Prefix in ("AB", "AG", "AE", "AC", "AD"):
        if TestID.startswith(Prefix):
            return Prefix
    if TestID.startswith(("M", "N", "O", "U", "T", "W", "Z")):
        return TestID[0]
    return "Base"


# ------------------------------------------------------------ shared helpers --

def _last(S: pd.Series) -> float:
    V = float(S.iloc[-1])
    return V if np.isfinite(V) else NaN


def _mom(T: pd.DataFrame, N: int) -> pd.Series:
    return T["Close"] / T["Close"].shift(N) - 1.0


def _sma(T: pd.DataFrame, N: int) -> pd.Series:
    return T["Close"].rolling(N).mean()


def _vol(T: pd.DataFrame, N: int) -> pd.Series:
    return T["Ret_1"].rolling(N).std() * TRADING_DAYS ** 0.5


def _true_range(T: pd.DataFrame) -> pd.Series:
    """True range, first row = High - Low (pandas max(axis=1) skips NaN)."""
    Prev = T["Close"].shift(1)
    Parts = pd.concat([(T["High"] - T["Low"]), (T["High"] - Prev).abs(), (T["Low"] - Prev).abs()], axis=1)
    return Parts.max(axis=1)


def _atr(T: pd.DataFrame, N: int) -> pd.Series:
    Tr =  _true_range(T)
    return Tr.ewm(alpha=1.0 / N, adjust=False, min_periods=N).mean()


def _drawdown(T: pd.DataFrame, N: int) -> pd.Series:
    return T["Close"] / T["Close"].rolling(N).max() - 1.0


def _rangepos(T: pd.DataFrame, N: int) -> pd.Series:
    Roll = T["Close"].rolling(N)
    Low, High = Roll.min(), Roll.max()
    return (T["Close"] - Low) / (High - Low)


def _bench_change(T: pd.DataFrame, N: int) -> pd.Series:
    B = T["Bench_Close"]
    return B / B.shift(N) - 1.0


def _beta(T: pd.DataFrame, N: int) -> pd.Series:
    B = T["Bench_Ret_1"]
    Mp = max(N // 2, 2)
    return T["Ret_1"].rolling(N, min_periods=Mp).cov(B) / B.rolling(N, min_periods=Mp).var()


def _cycle(T: pd.DataFrame, Cycle: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """GetCycle vectorised: K (bars since trough), Trough (min close), Pos."""
    C = T["Close"].to_numpy(dtype=float)
    N = C.size
    W = int(max(2, Cycle))
    Pad = np.concatenate([np.full(W - 1, np.inf), C]) if W > 1 else C
    Win = np.lib.stride_tricks.sliding_window_view(Pad, W)          # rows 0..N-1, window ends at row i
    Rev = Win[:, ::-1]
    RevPos = np.argmin(Rev, axis=1).astype(float)
    Trough = np.nanmin(np.where(np.isfinite(Win), Win, np.nan), axis=1)
    Avail = np.minimum(np.arange(N), W - 1).astype(float)
    Pos = Avail - RevPos
    K = RevPos.copy()
    K[~np.isfinite(Trough)] = np.nan
    return pd.Series(K, index=T.index), pd.Series(Trough, index=T.index), pd.Series(Pos, index=T.index)


def _tail_compare(S: pd.Series, N: int, Mode: str) -> pd.Series:
    """Share of the last N values (< or >) the current value. NaN when fewer than N."""
    V = S.to_numpy(dtype=float)
    N = int(max(1, N))
    Out = np.full(V.size, np.nan)
    if V.size >= N:
        Win = np.lib.stride_tricks.sliding_window_view(V, N)       # row i -> window ending at i
        Cur = Win[:, -1:]
        Count = (Win < Cur).sum(axis=1) if Mode == "lt" else (Win > Cur).sum(axis=1)
        Out[N - 1:] = Count / float(N)
    return pd.Series(Out, index=S.index)


def _run_length_true(Flag: np.ndarray) -> np.ndarray:
    """Length of the trailing run of True values at each row (vectorised by cumsum)."""
    F = np.asarray(Flag, dtype=bool)
    N = F.size
    Out = np.zeros(N, dtype=float)
    if N == 0:
        return Out
    Idx = np.arange(N)
    LastFalse = np.maximum.accumulate(np.where(F, -1, Idx))
    Run = Idx - LastFalse
    Out = Run.astype(float)
    return Out


# ------------------------------------------------------------ handlers --------
# Every handler: (T, P) -> pd.Series of the same length as T, trailing only.

def h_drawdown(T, P):
    return -_drawdown(T, int(P["n"]))


def h_rangepos(T, P):
    return _rangepos(T, int(P["n"]))


def h_mom(T, P):
    return _mom(T, int(P["n"]))


def h_rel_mom(T, P):
    N = int(P["n"])
    return _mom(T, N) - _bench_change(T, N)


def h_dist_sma(T, P):
    return T["Close"] / _sma(T, int(P["n"])) - 1.0


def h_vol_ratio(T, P):
    return _vol(T, int(P["short"])) / _vol(T, int(P["long"]))


def h_atr_pct(T, P):
    return _atr(T, int(P["atr"])) / T["Close"]


def h_sma50_falling(T, P):
    S = _sma(T, int(P["sma"]))
    return -(S / S.shift(int(P["n"])) - 1.0)


def h_t3_weak(T, P):
    N = int(P["n"])
    Rng = (T["High"] - T["Low"]).rolling(N).sum()
    Loc = ((T["Close"] - T["Low"]) / (T["High"] - T["Low"]).where(T["High"] > T["Low"])).rolling(N).mean()
    Cnt = ((T["High"] > T["Low"]) & T["Close"].notna()).rolling(N).sum()
    Out = 1.0 - Loc
    return Out.where(Cnt >= N // 2 + 1)


def h_ocf(T, P):
    N = int(P["n"])
    Ret = T["Close"] / T["Open"].where(T["Open"] > 0) - 1.0
    Mean = Ret.rolling(N).mean()
    Out = -Mean
    return Out.where(Ret.rolling(N).count() >= N // 2 + 1)


# ---- M: recovery quality ----

def h_m1(T, P):
    N = int(P["n"])
    Rn = T["Ret_1"].where(T["Ret_1"] < 0)
    Rec = Rn.rolling(N, min_periods=1).mean()
    Pri = Rn.shift(N).rolling(N, min_periods=1).mean()
    return Rec.abs() / Pri.abs()


def h_m2(T, P):
    N, B = int(P["n"]), int(P["base"])
    Vd = T["Volume"].where(T["Ret_1"] < 0)
    return Vd.rolling(N, min_periods=1).mean() / Vd.rolling(B, min_periods=1).mean()


def h_m4(T, P):
    N = int(P["n"])
    C = T["Close"]
    return C.rolling(N).min() / C.shift(N).rolling(N).min() - 1.0


def h_m5(T, P):
    N, B = int(P["n"]), int(P["base"])
    C = T["Close"]
    Prior = C.shift(N).rolling(B).min()
    Low = C.rolling(N).min()
    Out = (C / Prior - 1.0).where(Low < Prior, 0.0)
    return Out.where(Prior.notna() & Low.notna())


def h_m6(T, P):
    N = int(P["n"])
    C = T["Close"].to_numpy(dtype=float)
    Out = np.full(C.size, np.nan)
    if C.size >= N:
        Win = np.lib.stride_tricks.sliding_window_view(C, N)        # rows N-1.., window ending at row i
        Near = Win <= (np.nanmin(Win, axis=1, keepdims=True) * 1.03)
        Count = (Near[:, 1:] & ~Near[:, :-1]).sum(axis=1) + Near[:, 0].astype(int)
        Out[N - 1:] = Count.astype(float)
    return pd.Series(Out, index=T.index)


def h_m7(T, P):
    return _m7_n12(T, P, Mode="m7")


def h_m8(T, P):
    Cycle = int(P["cycle"])
    K, Trough, _ = _cycle(T, Cycle)
    High = T["Close"].rolling(Cycle).max()
    return (T["Close"] - Trough) / (High - Trough) / K.clip(lower=1)


def h_m9(T, P):
    N = int(P["n"])
    C = T["Close"].to_numpy(dtype=float)
    Out = np.full(C.size, np.nan)
    if C.size >= N:
        Win = np.lib.stride_tricks.sliding_window_view(C, N)
        Out[N - 1:] = np.argmax(Win[:, ::-1], axis=1).astype(float)
    return pd.Series(Out, index=T.index)


def h_m10(T, P):
    Vol_, N = int(P["vol"]), int(P["n"])
    V = _vol(T, Vol_)
    return V / V.rolling(N).max()


def h_m11(T, P):
    N, M = int(P["n"]), int(P["mom"])
    C = T["Close"]
    Chg = C / C.shift(M) - 1.0
    LowNow = C.rolling(N).min()
    LowPri = C.shift(N).rolling(N).min()
    Out = (Chg.rolling(N).min() - Chg.shift(N).rolling(N).min()).where(LowNow < LowPri, 0.0)
    return Out.where(LowNow.notna() & LowPri.notna())


def _shift_by_series(S: pd.Series, Steps: np.ndarray) -> pd.Series:
    """Shift each row of S back by a per-row integer step (NaN when out of range)."""
    V = S.to_numpy(dtype=float)
    K = np.asarray(Steps, dtype=float)
    Idx = np.arange(V.size, dtype=float) - K
    Ok = np.isfinite(K) & (K >= 0) & (Idx >= 0)
    Out = np.full(V.size, np.nan)
    Out[Ok] = V[Idx[Ok].astype(int)]
    return pd.Series(Out, index=S.index)


def _mean_last_w(Hit: np.ndarray, W: np.ndarray, N: int) -> np.ndarray:
    """Mean of the last W[i] values of Hit (1 <= W <= N), NaN before N rows."""
    Out = np.full(Hit.size, np.nan)
    if Hit.size >= N:
        Win = np.lib.stride_tricks.sliding_window_view(Hit, N)
        Cols = np.arange(N)[None, :]
        Take = Cols >= (N - W[N - 1:][:, None])
        Out[N - 1:] = (Win * Take).sum(axis=1) / np.maximum(Take.sum(axis=1), 1)
    return Out


def h_m12(T, P):
    Cycle, N = int(P["cycle"]), int(P["n"])
    K, Trough, _ = _cycle(T, Cycle)
    C = T["Close"]
    W = np.maximum(np.minimum(np.nan_to_num(K.to_numpy(dtype=float), nan=1.0), float(N)).astype(int), 1)
    Hit = (C >= Trough * 1.02).to_numpy(dtype=float)
    Out = _mean_last_w(Hit, W, N)
    return pd.Series(np.where(K.to_numpy(dtype=float) != 0, Out, np.nan), index=T.index)


def h_m13(T, P):
    N, B = int(P["n"]), int(P["base"])
    V, R = T["Volume"], T["Ret_1"]
    Ratio = V / V.rolling(B).median()
    Down = Ratio.where(R < 0).to_numpy(dtype=float)
    All = Ratio.to_numpy(dtype=float)
    Peak = pd.Series(Down).rolling(N, min_periods=1).apply(lambda X: np.nanmax(X) if np.isfinite(X).any() else NaN, raw=True)
    PeakV = Peak.to_numpy(dtype=float)
    # after-max mean within the trailing window, vectorised on cumulative sums
    AllS = np.where(np.isfinite(All), All, 0.0)
    AllC = np.isfinite(All).astype(float)
    CS = np.concatenate([[0.0], np.cumsum(AllS)])
    CC = np.concatenate([[0.0], np.cumsum(AllC)])
    DW = np.where(np.isfinite(Down), Down, -np.inf)
    Idx = np.arange(N - 1, Down.size)
    Out = np.full(Down.size, np.nan)
    if Idx.size:
        Win = np.lib.stride_tricks.sliding_window_view(DW, N)          # rows N-1..: window ending at i
        Pos = np.argmax(Win, axis=1)                                    # first max in window
        Any = ~np.all(Win == -np.inf, axis=1)
        AbsPos = (Idx - N + 1) + Pos
        Count = CC[Idx + 1] - CC[AbsPos + 1]
        Total = CS[Idx + 1] - CS[AbsPos + 1]
        MeanAfter = np.where(Count > 0, Total / np.where(Count > 0, Count, 1.0), np.nan)
        Ok = Any & (Count >= 3) & np.isfinite(PeakV[Idx])
        Out[Idx] = np.where(Ok, PeakV[Idx] / np.maximum(MeanAfter, 0.1), np.nan)
    return pd.Series(Out, index=T.index)


def h_m14(T, P):
    N, A = int(P["n"]), int(P["atr"])
    C = T["Close"]
    return (C.rolling(N).min() - C.shift(N).rolling(N).min()) / _atr(T, A)


def h_m15(T, P):
    Cycle = int(P["cycle"])
    K, Trough, _ = _cycle(T, Cycle)
    C = T["Close"].to_numpy(dtype=float)
    W = int(max(2, Cycle))
    Pad = np.concatenate([np.full(W - 1, np.nan), C])
    Win = np.lib.stride_tricks.sliding_window_view(Pad, W)
    RevCumMax = np.maximum.accumulate(Win[:, ::-1], axis=1)            # RevCumMax[i, k] = max of last k+1 values
    KArr = np.nan_to_num(K.to_numpy(dtype=float), nan=0.0).astype(int)
    Peak = RevCumMax[np.arange(C.size), np.clip(KArr, 0, W - 1)]
    Out = np.where(KArr > 0, (Peak - C) / (Peak - Trough.to_numpy(dtype=float)), np.nan)
    return pd.Series(Out, index=T.index)


def h_m17(T, P):
    Cycle, N = int(P["cycle"]), int(P["n"])
    K, _, _ = _cycle(T, Cycle)
    Up = (T["Ret_1"] > 0).to_numpy(dtype=float)
    W = np.maximum(np.minimum(np.nan_to_num(K.to_numpy(dtype=float), nan=1.0), float(N)).astype(int), 1)
    Out = _mean_last_w(Up, W, N)
    return pd.Series(np.where(K.to_numpy(dtype=float) != 0, Out, np.nan), index=T.index)


def h_m18c(T, P):
    N, Low = int(P["n"]), int(P["low"])
    C = T["Close"]
    NewLow = C < C.rolling(Low).min().shift(1)
    return NewLow.rolling(N).sum()


def h_m18s(T, P):
    N, Low = int(P["n"]), int(P["low"])
    C = T["Close"]
    Prior = C.rolling(Low).min().shift(1)
    return ((Prior - C) / Prior).clip(lower=0).rolling(N).max()


def h_m20(T, P):
    K, _, _ = _cycle(T, int(P["cycle"]))
    return K


def h_m21(T, P):
    Cycle = int(P["cycle"])
    K, Trough, Pos = _cycle(T, Cycle)
    C = T["Close"].to_numpy(dtype=float)
    W = int(max(2, Cycle))
    Pad = np.concatenate([np.full(W - 1, np.nan), C])
    Win = np.lib.stride_tricks.sliding_window_view(Pad, W)
    PosArr = Pos.to_numpy(dtype=float)
    KArr = K.to_numpy(dtype=float)
    TroughV = Trough.to_numpy(dtype=float)
    Cols = np.arange(W)[None, :]
    Mask = np.isfinite(Win) & (Cols <= PosArr[:, None])
    HiPos = np.argmax(np.where(Mask, Win, -np.inf), axis=1)
    HiVal = np.take_along_axis(np.where(Mask, Win, -np.inf), HiPos[:, None], axis=1)[:, 0]
    Fall = (HiVal - TroughV) / np.where(np.isfinite(HiVal), HiVal, np.nan)
    Rise = C / TroughV - 1.0
    With = (PosArr > 0) & (KArr > 0) & (Fall > 0)
    Out = np.where(With, (Rise / np.maximum(KArr, 1.0)) / (Fall / np.maximum(PosArr - HiPos, 1)), np.nan)
    return pd.Series(Out, index=T.index)


def h_m23(T, P):
    N, Low = int(P["n"]), int(P["low"])
    C = T["Close"]
    Flag = (C < C.rolling(Low).min().shift(1)).to_numpy(dtype=bool)
    Idx = np.arange(C.size)
    Last = np.maximum.accumulate(np.where(Flag, Idx, -1))
    Out = np.where(Last >= Idx - N + 1, Idx - Last, float(N)).astype(float)
    Out[: N - 1] = np.nan
    return pd.Series(Out, index=T.index)


# ---- N: take-off ----

def h_n1(T, P):
    M = _mom(T, int(P["mom"]))
    return M - M.shift(int(P["n"]))


def h_n2(T, P):
    M = int(P["mom"])
    C, B = T["Close"], T["Bench_Close"]
    Rel = (C / C.shift(M) - 1.0) - (B / B.shift(M) - 1.0)
    return Rel - Rel.shift(int(P["n"]))


def h_n3(T, P):
    A = _atr(T, int(P["atr"]))
    return A / A.shift(int(P["n"]))


def h_n4(T, P):
    N, B = int(P["n"]), int(P["base"])
    V = T["Volume"]
    return V.rolling(N).mean() / V.rolling(B).mean()


def h_n5(T, P):
    N, B = int(P["n"]), int(P["base"])
    C = T["Close"]
    Level = C.shift(N).rolling(B).max()
    Out = (C / Level - 1.0).where(C.rolling(N).max() > Level, 0.0)
    return Out.where(Level.notna() & C.rolling(N).max().notna())


def h_n6(T, P):
    N, A = int(P["n"]), int(P["atr"])
    C = T["Close"]
    PriorHigh = C.shift(1).rolling(N).max()
    return (C - PriorHigh) / _atr(T, A)


def h_n7(T, P):
    Short, Mid, Long = int(P["short"]), int(P["mid"]), int(P["long"])
    Parts = [(_mom(T, W) > 0).astype(float) for W in (Short, Mid, Long)]
    Out = sum(Parts) / 3.0
    return Out.where(pd.concat(Parts, axis=1).notna().all(axis=1))


def h_n8(T, P):
    Up = (T["Ret_1"] > 0).to_numpy(dtype=bool)
    RunAll = _run_length_true(Up)
    N = int(P["n"])
    Out = np.full(Up.size, np.nan)
    if Up.size >= N:
        Out[N - 1:] = np.minimum(RunAll[N - 1:], float(N))
    return pd.Series(Out, index=T.index)


def h_n9(T, P):
    N = int(P["n"])
    C = T["Close"]
    Move = (C - C.shift(N)).abs()
    Path = C.diff().abs().rolling(N).sum()
    return Move / Path


def h_n11(T, P):
    Short, Long = int(P["short"]), int(P["long"])
    C = T["Close"]
    Move = C / C.shift(Long) - 1.0
    return (C / C.shift(Short) - 1.0) / Move.where(Move > 0)


def h_n12(T, P):
    return _m7_n12(T, P, Mode="n12")


def h_n15(T, P):
    return (T["Ret_1"] > 0).astype(float).rolling(int(P["n"])).mean()


def h_n16(T, P):
    Sma_, N = int(P["sma"]), int(P["n"])
    Above = (T["Close"] > _sma(T, Sma_)).to_numpy(dtype=bool)
    RunAll = _run_length_true(Above)
    Out = np.full(Above.size, np.nan)
    if Above.size >= N:
        Out[N - 1:] = np.minimum(RunAll[N - 1:], float(N))
    return pd.Series(Out, index=T.index)


def h_n17(T, P):
    N, H = int(P["n"]), int(P["hist"])
    C = T["Close"]
    m = _mom(T, N)
    X = m.shift(N)                                    # momentum known N rows back
    Y = C / C.shift(N) - 1.0                          # return from that row to now
    Width = max(1, H - N)
    MinP = min(60, Width)
    Cov = X.rolling(Width, min_periods=MinP).cov(Y)
    Sx = X.rolling(Width, min_periods=MinP).std()
    Sy = Y.rolling(Width, min_periods=MinP).std()
    return Cov / (Sx * Sy)


def h_n19(T, P):
    N = int(P["n"])
    return _mom(T, N) / (_vol(T, N) * (N / TRADING_DAYS) ** 0.5)


def h_n20(T, P):
    S = _sma(T, int(P["sma"]))
    N = int(P["n"])
    return (S / S.shift(N) - 1.0) - (S.shift(N) / S.shift(2 * N) - 1.0)


def h_n21(T, P):
    S = _sma(T, int(P["sma"]))
    N = int(P["n"])
    Now = S / S.shift(N) - 1.0
    Then = S.shift(2 * N) / S.shift(3 * N) - 1.0
    Out = Now.where((Then < 0) & (Now > 0), 0.0)
    return Out.where(Now.notna() & Then.notna())


def h_n22(T, P):
    return _mom(T, int(P["short"])) - _mom(T, int(P["long"]))


# ---- O: market-relative (placeholder benchmark as in the legacy adapter) ----

def h_beta(T, P):
    return _beta(T, int(P["beta"]))


def h_o1(T, P):
    Cycle, Beta = int(P["cycle"]), int(P["beta"])
    K, Trough, _ = _cycle(T, Cycle)
    B = T["Bench_Close"]
    Bchg = B / _shift_by_series(B, K.to_numpy(dtype=float)) - 1.0
    Out = T["Close"] / Trough - 1.0 - _beta(T, Beta) * Bchg
    return Out.where(K != 0)


def h_o2(T, P):
    N, Beta = int(P["n"]), int(P["beta"])
    return _mom(T, N) - _beta(T, Beta) * _bench_change(T, N)


def h_o3(T, P):
    B = T["Bench_Close"]
    return B / B.rolling(int(P["n"])).mean() - 1.0


def h_o4(T, P):
    return T["Bench_Ret_1"].rolling(int(P["n"])).std() * TRADING_DAYS ** 0.5


def h_o5(T, P):
    N = int(P["n"])
    B = T["Bench_Close"]
    return -_drawdown(T, N) - (1.0 - B / B.rolling(N).max())


def h_o6(T, P):
    Cycle = int(P["cycle"])
    K, Trough, _ = _cycle(T, Cycle)
    B = T["Bench_Close"]
    Prior = _shift_by_series(B, K.to_numpy(dtype=float))
    Bchg = B / Prior - 1.0
    Out = (T["Close"] / Trough - 1.0 - Bchg) / K.clip(lower=1)
    return Out.where(K != 0)


def h_o10(T, P):
    N = int(P["n"])
    Bench = T["Bench_Ret_1"]
    Std = Bench.rolling(N).std()
    Shock = (Bench < -2.0 * Std)
    B = Bench.where(Shock)
    R = T["Ret_1"].where(Shock)
    Cnt = Shock.rolling(N).sum()
    Out = R.rolling(N, min_periods=1).mean() - B.rolling(N, min_periods=1).mean()
    return Out.where(Cnt >= 3)


def h_o13(T, P):
    N, H = int(P["n"]), int(P["hist"])
    C, B = T["Close"], T["Bench_Close"]
    Rel = (C / C.shift(N) - 1.0) - (B / B.shift(N) - 1.0)
    Pos = (Rel > 0).astype(float).where(Rel.notna())
    Out = Pos.rolling(H, min_periods=1).mean()
    return Out.where(Pos.rolling(H, min_periods=1).count() > 0)


def h_o14(T, P):
    Mom, N = int(P["mom"]), int(P["n"])
    C, B = T["Close"], T["Bench_Close"]
    Rel = (C / C.shift(Mom) - 1.0) - (B / B.shift(Mom) - 1.0)
    Was = Rel.shift(N)
    Out = Rel.where((Was < 0) & (Rel > 0), 0.0)
    return Out.where(Rel.notna() & Was.notna())


def h_o15a(T, P):
    N, Beta = int(P["n"]), int(P["beta"])
    BetaNow = _beta(T, Beta)
    Resid = T["Ret_1"] - BetaNow * T["Bench_Ret_1"]
    return Resid.rolling(N).std() * TRADING_DAYS ** 0.5


def h_o15b(T, P):
    N = int(P["n"])
    return _vol(T, N) / (T["Bench_Ret_1"].rolling(N).std() * TRADING_DAYS ** 0.5)


def h_o16(T, P):
    N = int(P["n"])
    R, B = T["Ret_1"], T["Bench_Ret_1"]
    Mp = 30
    Now = R.rolling(N, min_periods=Mp).cov(B) / B.rolling(N, min_periods=Mp).var()
    Pri = R.shift(N).rolling(N, min_periods=Mp).cov(B.shift(N)) / B.shift(N).rolling(N, min_periods=Mp).var()
    return (Now - Pri).abs()


# ---- AB: fall diagnostics ----

def h_ab1(T, P):
    N, Beta, H = int(P["n"]), int(P["beta"]), int(P["hist"])
    Bn = _beta(T, Beta)
    Resid = (T["Ret_1"] - Bn * T["Bench_Ret_1"]).rolling(H).std()
    Fall = _mom(T, N) - Bn * _bench_change(T, N)
    return Fall / (Resid * N ** 0.5)


def h_ab2(T, P):
    N, H = int(P["n"]), int(P["hist"])
    C = T["Close"]
    Dd = C / C.rolling(N, min_periods=1).max() - 1.0
    return _tail_compare(Dd, H, "gt")


def h_ab3(T, P):
    N, Recent = int(P["n"]), int(P["recent"])
    R = T["Ret_1"]
    Now = R.rolling(Recent).mean()
    Old = R.shift(Recent).rolling(N - Recent).mean()
    Std = R.rolling(N).std()
    return (Now - Old) / (Std / Recent ** 0.5)


def h_ab4a(T, P):
    return T["Close"] / _sma(T, int(P["sma"])) - 1.0


def h_ab4b(T, P):
    S = _sma(T, int(P["sma"]))
    return S / S.shift(int(P["n"])) - 1.0


def h_ab5(T, P):
    H, N, Fwd = int(P["hist"]), int(P["n"]), int(P["fwd"])
    C, R = T["Close"], T["Ret_1"]
    Drop = R < -2.0 * R.rolling(N).std().shift(1)
    FwdRet = C.shift(-Fwd) / C - 1.0
    E = (Drop & FwdRet.notna()).astype(float).shift(Fwd)
    W = (FwdRet.fillna(0.0) * Drop.astype(float)).shift(Fwd)
    Width = max(1, H - Fwd)
    Cnt = E.rolling(Width, min_periods=5).sum()
    Out = W.rolling(Width, min_periods=5).sum() / Cnt
    return Out.where(Cnt >= 5)


def h_ab6(T, P):
    return -_drawdown(T, int(P["n"])) / _vol(T, int(P["vol"]))


def h_ab11(T, P):
    N, H = int(P["n"]), int(P["hist"])
    P_ = _rangepos(T, N)
    return _tail_compare(P_, H, "lt")


# ---- AG: volume ----

def h_ag1a(T, P):
    N = int(P["n"])
    Dv = (T["Close"] * T["Volume"]).where(T["Volume"] > 0)
    return (T["Ret_1"].abs() / Dv).rolling(N).mean() * 1e6


def h_ag1b(T, P):
    N, B = int(P["n"]), int(P["base"])
    Dv = (T["Close"] * T["Volume"]).where(T["Volume"] > 0)
    A = T["Ret_1"].abs() / Dv
    return A.rolling(N).mean() / A.shift(N).rolling(B).mean()


def h_ag2a(T, P):
    N = int(P["n"])
    V = T["Volume"]
    return V.where(T["Ret_1"] > 0).rolling(N, min_periods=1).sum() / V.where(T["Ret_1"] < 0).rolling(N, min_periods=1).sum()


def h_ag2b(T, P):
    N = int(P["n"])
    V, R = T["Volume"], T["Ret_1"]
    Now = V.where(R > 0).rolling(N, min_periods=1).sum() / V.where(R < 0).rolling(N, min_periods=1).sum()
    Pri = Now.shift(N)
    return Now / Pri


def h_ag5(T, P):
    N = int(P["n"])
    V, R = T["Volume"], T["Ret_1"]
    Num = (np.sign(R) * V).rolling(N, min_periods=1).sum()
    Den = V.rolling(N, min_periods=1).sum()
    return Num / Den


# ---- AE: behaviour ----

def h_ae1a(T, P):
    N = int(P["n"])
    R = T["Ret_1"]
    return R.rolling(N - 1).corr(R.shift(1))


def h_ae1b(T, P):
    N, K = int(P["n"]), int(P["k"])
    C = T["Close"]
    Rk = C / C.shift(K) - 1.0
    V1 = T["Ret_1"].rolling(N + K - 1).var()
    Vk = Rk.rolling(N).var()
    return Vk / (K * V1)


def h_ae1c(T, P):
    N = int(P["n"])
    S = np.sign(T["Ret_1"].to_numpy(dtype=float))

    def _z(Win: np.ndarray) -> float:
        Seg = Win[np.isfinite(Win)]
        Seg = Seg[Seg != 0]
        Up, Down = int((Seg > 0).sum()), int((Seg < 0).sum())
        if Up < 5 or Down < 5:
            return NaN
        Runs = 1 + int(np.sum(Seg[1:] != Seg[:-1]))
        M = Up + Down
        Mean = 2.0 * Up * Down / M + 1.0
        Var = (Mean - 1.0) * (Mean - 2.0) / (M - 1)
        return (Runs - Mean) / Var ** 0.5 if Var > 0 else NaN

    return pd.Series(S).rolling(N).apply(_z, raw=True)


def h_ae3(T, P):
    R = T["Ret_1"]
    N = int(P["n"])
    Down = np.sqrt((R.clip(upper=0) ** 2).rolling(N).mean())
    Up = np.sqrt((R.clip(lower=0) ** 2).rolling(N).mean())
    return Down / Up


def h_ae10a(T, P):
    N = int(P["n"])
    R = T["Ret_1"]
    return R / R.shift(1).rolling(N).std()


def h_ae10b(T, P):
    N = int(P["n"])
    R = T["Ret_1"]
    Std = R.rolling(N).std()
    return (R < -2.0 * Std).astype(float).rolling(N).mean()


# ---- U: overhead supply ----

def h_u2(T, P):
    N = int(P["n"])
    C, V = T["Close"], T["Volume"]

    def _share(Win: np.ndarray) -> float:
        Close = Win[:, 0]
        Vol = Win[:, 1]
        Total = np.nansum(Vol)
        return float(np.nansum(Vol[Close > Close[-1]]) / Total) if Total != 0 else NaN

    Mat = np.column_stack([C.to_numpy(dtype=float), V.to_numpy(dtype=float)])
    return _rolling_2d(Mat, N, _share, T.index)


def h_u3(T, P):
    X = T["Close"].to_numpy(dtype=float)
    E = np.floor(np.log10(X))
    Levels = np.stack([M * 10.0 ** P_ for P_ in (E - 1, E, E + 1) for M in (1, 2, 5)], axis=1)
    return pd.Series(np.min(np.abs(X[:, None] - Levels), axis=1) / X, index=T.index)


def h_u5(T, P):
    N = int(P["n"])
    C = T["Close"]

    def _away(Win: np.ndarray) -> float:
        Flag = np.abs(Win / Win[-1] - 1.0) > 0.05
        if not Flag.any():
            return float(Win.size)
        return float(Win.size - 1 - int(np.flatnonzero(Flag)[-1]))

    return C.rolling(N).apply(_away, raw=True)


def h_u6(T, P):
    N = int(P["n"])
    C = T["Close"]
    return _tail_compare(C, N, "lt")


# ---- T: session structure ----

def h_t1(T, P):
    N = int(P["n"])
    Gap = T["Open"] / T["Close"].shift(1) - 1.0
    return (Gap > 0.002).astype(float).rolling(N).mean() - (Gap < -0.002).astype(float).rolling(N).mean()


def h_t2(T, P):
    N = int(P["n"])
    O, C = T["Open"], T["Close"]
    Gap = O / C.shift(1) - 1.0
    Day = C - O
    Big = Gap.abs() > 0.005
    Agree = (np.sign(Gap) != np.sign(Day)).astype(float).where(Big)
    Cnt = Big.astype(float).rolling(N).sum()
    Out = Agree.rolling(N, min_periods=1).mean()
    return Out.where(Cnt >= 5)


def h_t3(T, P):
    N = int(P["n"])
    H, L, C = T["High"], T["Low"], T["Close"]
    Rng = (H - L).where(H > L)
    return (((C - L) - (H - C)) / Rng).rolling(N).mean()


def h_t4(T, P):
    N, B = int(P["n"]), int(P["base"])
    Rng = (T["High"] - T["Low"]) / T["Close"]
    return Rng.rolling(N).mean() / Rng.rolling(B).mean()


def h_t6(T, P):
    N = int(P["n"])
    O, H, L, C = T["Open"], T["High"], T["Low"], T["Close"]
    Rng = (H - L)
    Valid = Rng > 0
    BodyHi = np.maximum(O, C)
    BodyLo = np.minimum(O, C)
    Upper = ((H - BodyHi) / Rng).where(Valid)
    Lower = ((BodyLo - L) / Rng).where(Valid)
    return (Upper - Lower).rolling(N).mean()


def h_t8(T, P):
    N = int(P["n"])
    S = np.sign(T["Ret_1"].to_numpy(dtype=float))
    Changed = np.concatenate([[np.nan], (S[1:] != S[:-1]).astype(float)])
    return pd.Series(Changed, index=T.index).rolling(N).mean()


def h_t9a(T, P):
    N = int(P["n"])
    R = T["Ret_1"]
    return R.where(R > 0).rolling(N, min_periods=1).mean() / R.where(R < 0).rolling(N, min_periods=1).mean().abs()


def h_t9b(T, P):
    return T["Ret_1"].rolling(int(P["n"])).skew()


def h_t10(T, P):
    N = int(P["n"])
    R = T["Ret_1"]
    Up = R.where(R > 0).to_numpy(dtype=float)
    Pos = np.where(np.isfinite(Up), Up, 0.0)
    Out = np.full(Pos.size, np.nan)
    if Pos.size >= N:
        Win = np.lib.stride_tricks.sliding_window_view(Pos, N)
        Top3 = np.sort(Win, axis=1)[:, -3:].sum(axis=1)
        Tot = Win.sum(axis=1)
        Out[N - 1:] = np.where(Tot > 0, Top3 / np.where(Tot > 0, Tot, 1.0), np.nan)
    return pd.Series(Out, index=T.index)


# ---- W, AC, AD, Z ----

def h_w1(T, P):
    Vol_, N = int(P["vol"]), int(P["n"])
    V = _vol(T, Vol_)
    return _tail_compare(V, N, "lt")


def h_w1b(T, P):
    Vol_, N = int(P["vol"]), int(P["n"])
    V = T["Bench_Ret_1"].rolling(Vol_).std()
    return _tail_compare(V, N, "lt").where(V.notna())


def h_ac3(T, P):
    N = int(P["n"])
    D = T["Close"].diff()
    Cov = D.rolling(N).cov(D.shift(1))
    return 2.0 * np.sqrt((-Cov).clip(lower=0)) / T["Close"]


def h_ac12(T, P):
    Vol_ = int(P["vol"])
    Annual = _vol(T, Vol_)
    Daily = Annual / TRADING_DAYS ** 0.5
    Target = (TARGET_SIGMAS * Daily * TARGET_ROWS ** 0.5).clip(lower=TARGET_MIN, upper=TARGET_MAX)
    return T["Trade_Cost"] / Target


def h_ac12b(T, P):
    return T["Trade_Cost"].astype(float)


def h_ac7a(T, P):
    V = T["Volume"]
    return V.rolling(int(P["n"])).mean() / V.rolling(int(P["base"])).median()


def h_ac7b(T, P):
    N, B = int(P["n"]), int(P["base"])
    V = T["Volume"]
    Med = V.rolling(B).median()
    # median over last B rows at each row; compare last N rows against it
    Hit = (V > 1.5 * Med).astype(float)
    return Hit.rolling(N, min_periods=1).mean()


def h_ac9(T, P):
    N, B = int(P["n"]), int(P["base"])
    Dv = T["Close"] * T["Volume"]
    return Dv.rolling(N).median() / Dv.rolling(B).median()


def h_ad1(T, P):
    N, B = int(P["n"]), int(P["base"])
    R = T["Ret_1"]
    Z = (R / R.rolling(B).std().shift(1)).abs()
    return Z.rolling(N).max()


def h_ad8(T, P):
    return (T["Volume"] == 0).astype(float).rolling(int(P["n"])).mean()


def h_ad11(T, P):
    Zero = (T["Ret_1"] == 0).astype(float).where(T["Ret_1"].notna())
    return Zero.rolling(int(P["n"])).mean()


def h_z3(T, P):
    return (T["Close"] * T["Volume"]).rolling(int(P["n"])).median()


def _rolling_2d(Mat: np.ndarray, N: int, Func, Index) -> pd.Series:
    """Trailing window of N rows of a 2-D array, reduced by Func(window) -> float."""
    Out = np.full(Mat.shape[0], np.nan)
    if Mat.shape[0] >= N:
        Win = np.lib.stride_tricks.sliding_window_view(Mat, N, axis=0)   # (rows-N+1, cols, N)
        for I in range(Win.shape[0]):
            Out[N - 1 + I] = Func(Win[I].T)
    return pd.Series(Out, index=Index)


def _m7_n12(T, P, Mode: str) -> pd.Series:
    """Vectorised M7_Bounce_Failure_Freq / N12_False_Breakout_Freq (trailing).

    Events are aligned to the row where they become known (event row + forward
    window) so no value reads a bar after the anchor.
    """
    C = T["Close"]
    if Mode == "m7":
        Hist, Low, Fwd = int(P["hist"]), int(P["low"]), int(P["fwd"])
        RollLow = C.rolling(Low + 1).min()
        Up = (C >= 1.08 * RollLow).where(RollLow.notna()).astype(float)
        Event = (Up > 0) & (Up.shift(1) == 0)
        Event = Event.where(Up.notna() & Up.shift(1).notna(), False).astype(bool)
        FwdMin = C.rolling(Fwd).min().shift(-(Fwd + 1))        # min C[t+2 .. t+1+Fwd]
        Hit = Event & (FwdMin < RollLow.shift(-1))
        Lag = 1 + Fwd
        Width = max(1, Hist - Lag)
        Ev = Event.astype(float)
        Ht = Hit.astype(float)
        Cnt = Ev.rolling(Width, min_periods=1).sum()
        Out = (Ht.rolling(Width, min_periods=1).sum() / Cnt.where(Cnt > 0)).shift(Lag)
        CntShift = Cnt.shift(Lag)
        return Out.where(CntShift >= 3)
    Hist, Nw, Fwd = int(P["hist"]), int(P["n"]), int(P["fwd"])
    PrevMax = C.rolling(Nw).max().shift(1)                       # max C[t-n .. t-1]
    Over = (C > PrevMax).where(PrevMax.notna()).astype(float)
    Event = (Over > 0) & (Over.shift(1) == 0)
    Event = Event.where(Over.notna() & Over.shift(1).notna(), False).astype(bool)
    Ahead = C.rolling(Fwd).min().shift(-Fwd)                     # min C[t+1 .. t+Fwd]
    Hit = Event & (Ahead < PrevMax)                              # max C[t-n+1 .. t-1]
    Width = max(1, Hist - Fwd)
    Ev = Event.astype(float)
    Ht = Hit.astype(float)
    Cnt = Ev.rolling(Width, min_periods=1).sum()
    Out = (Ht.rolling(Width, min_periods=1).sum() / Cnt.where(Cnt > 0)).shift(Fwd)
    CntShift = Cnt.shift(Fwd)
    return Out.where(CntShift >= 3)


# ------------------------------------------------------------ registry --------

# TestID -> (handler, legacy symbol name in scan_tests.py)
HANDLERS: dict[str, tuple] = {
    "Drawdown_252": (h_drawdown, "t_dd"),
    "Range_Pos_252": (h_rangepos, "t_rp"),
    "Mom_20": (h_mom, "t_m20"),
    "Rel_Mom_60": (h_rel_mom, "t_rm60"),
    "Dist_SMA_50": (h_dist_sma, "t_ds50"),
    "Vol_Ratio": (h_vol_ratio, "t_vr"),
    "ATR_Pct": (h_atr_pct, "t_atrp"),
    "Trend_SMA50_Falling": (h_sma50_falling, "t_s50f"),
    "T3_Close_Location_Weak": (h_t3_weak, "t_t3w"),
    "T_Open_Close_Fade": (h_ocf, "t_ocf"),
    "M1_Selling_Exhaustion": (h_m1, "t_m1"),
    "M2_Down_Volume_Dryup": (h_m2, "t_m2"),
    "M4_Higher_Low": (h_m4, "t_m4"),
    "M5_Failed_Breakdown": (h_m5, "t_m5"),
    "M6_Support_Touches": (h_m6, "t_m6"),
    "M7_Bounce_Failure_Freq": (h_m7, "t_m7"),
    "M8_Recovery_Speed": (h_m8, "t_m8"),
    "M9_Drawdown_Duration": (h_m9, "t_m9"),
    "M10_Vol_Compression": (h_m10, "t_m10"),
    "M11_Downside_Mom_Divergence": (h_m11, "t_m11"),
    "M12_Recovery_Persistence": (h_m12, "t_m12"),
    "M13_Capitulation": (h_m13, "t_m13"),
    "M14_ATR_Floor": (h_m14, "t_m14"),
    "M15_Rebound_Giveback": (h_m15, "t_m15"),
    "M17_Recovery_Consistency": (h_m17, "t_m17"),
    "M18_New_Low_Count": (h_m18c, "t_m18c"),
    "M18_New_Low_Severity": (h_m18s, "t_m18s"),
    "M20_Recovery_Age": (h_m20, "t_m20"),
    "M21_Fall_Recovery_Asymmetry": (h_m21, "t_m21"),
    "M23_Stabilisation": (h_m23, "t_m23"),
    "N1_Mom_Acceleration": (h_n1, "t_n1"),
    "N2_RelStrength_Accel": (h_n2, "t_n2"),
    "N3_Range_Compression": (h_n3, "t_n3"),
    "N4_Breakout_Volume": (h_n4, "t_n4"),
    "N5_Breakout_Retention": (h_n5, "t_n5"),
    "N6_Dist_Breakout_ATR": (h_n6, "t_n6"),
    "N7_Timeframe_Agreement": (h_n7, "t_n7"),
    "N8_Consecutive_Up": (h_n8, "t_n8"),
    "N9_Trend_Efficiency": (h_n9, "t_n9"),
    "N11_Accel_Exhaustion": (h_n11, "t_n11"),
    "N12_False_Breakout_Freq": (h_n12, "t_n12"),
    "N15_Positive_Share_20": (h_n15, "t_n15a"),
    "N15_Positive_Share_60": (h_n15, "t_n15b"),
    "N16_Rows_Above_SMA50": (h_n16, "t_n16"),
    "N17_Momentum_Persistence": (h_n17, "t_n17"),
    "N19_Vol_Adj_Mom": (h_n19, "t_n19"),
    "N20_SMA_Slope_Accel": (h_n20, "t_n20"),
    "N21_Trend_Reversal": (h_n21, "t_n21"),
    "N22_ShortLong_Divergence": (h_n22, "t_n22"),
    "Beta_252": (h_beta, "t_beta"),
    "O1_Market_Adj_Recovery": (h_o1, "t_o1"),
    "O2_Beta_Adj_Mom": (h_o2, "t_o2"),
    "O3_Bench_Trend": (h_o3, "t_o3"),
    "O4_Bench_Vol": (h_o4, "t_o4"),
    "O5_Rel_Drawdown": (h_o5, "t_o5"),
    "O6_Rel_Recovery_Speed": (h_o6, "t_o6"),
    "O10_Shock_Resilience": (h_o10, "t_o10"),
    "O13_RS_Persistence": (h_o13, "t_o13"),
    "O14_RS_Reversal": (h_o14, "t_o14"),
    "O15_Residual_Vol": (h_o15a, "t_o15a"),
    "O15_Rel_Vol": (h_o15b, "t_o15b"),
    "O16_Beta_Stability": (h_o16, "t_o16"),
    "AB1_Idiosyncratic_Fall": (h_ab1, "t_ab1"),
    "AB2_Drawdown_Percentile": (h_ab2, "t_ab2"),
    "AB3_Drift_Shift": (h_ab3, "t_ab3"),
    "AB4_Dist_SMA200": (h_ab4a, "t_ab4a"),
    "AB4_SMA200_Slope": (h_ab4b, "t_ab4b"),
    "AB5_Post_Drop_Bounce": (h_ab5, "t_ab5"),
    "AB6_Vol_Norm_Drawdown": (h_ab6, "t_ab6"),
    "AB11_Recovery_Percentile": (h_ab11, "t_ab11"),
    "AG1_Amihud_20": (h_ag1a, "t_ag1a"),
    "AG1_Amihud_Change": (h_ag1b, "t_ag1b"),
    "AG2_UpDown_Volume_20": (h_ag2a, "t_ag2a"),
    "AG2_UpDown_Change": (h_ag2b, "t_ag2b"),
    "AG5_OBV_Flow_20": (h_ag5, "t_ag5"),
    "AE1_Autocorr_1": (h_ae1a, "t_ae1a"),
    "AE1_Variance_Ratio_5": (h_ae1b, "t_ae1b"),
    "AE1_Runs_Z": (h_ae1c, "t_ae1c"),
    "AE3_Downside_Upside_Vol": (h_ae3, "t_ae3"),
    "AE10_Return_Z": (h_ae10a, "t_ae10a"),
    "AE10_Downside_Tail_Freq": (h_ae10b, "t_ae10b"),
    "U2_Overhead_Volume_Share": (h_u2, "t_u2"),
    "U3_Round_Number_Dist": (h_u3, "t_u3"),
    "U5_Time_At_Level": (h_u5, "t_u5"),
    "U6_Share_Below_Price": (h_u6, "t_u6"),
    "T1_Gap_Direction": (h_t1, "t_t1"),
    "T2_Gap_Fade": (h_t2, "t_t2"),
    "T3_Close_Location": (h_t3, "t_t3"),
    "T4_Range_Expansion": (h_t4, "t_t4"),
    "T6_Shadow_Asymmetry": (h_t6, "t_t6"),
    "T8_Reversal_Freq": (h_t8, "t_t8"),
    "T9_Up_Down_Size": (h_t9a, "t_t9a"),
    "T9_Skew_60": (h_t9b, "t_t9b"),
    "T10_Gain_Concentration": (h_t10, "t_t10"),
    "W1_Vol_Percentile": (h_w1, "t_w1a"),
    "W1_Bench_Vol_Percentile": (h_w1b, "t_w1b"),
    "AC3_Roll_Spread": (h_ac3, "t_ac3"),
    "AC12_Cost_Share": (h_ac12, "t_ac12"),
    "AC7_Turnover_Ratio": (h_ac7a, "t_ac7a"),
    "AC7_Turnover_Persistence": (h_ac7b, "t_ac7b"),
    "AC9_Liquidity_Change": (h_ac9, "t_ac9"),
    "AD1_Max_Return_Z_60": (h_ad1, "t_ad1"),
    "AD8_Zero_Volume_Share": (h_ad8, "t_ad8"),
    "AD11_Zero_Return_Share": (h_ad11, "t_ad11"),
    "Z3_Median_Traded_Value": (h_z3, "t_z3"),
    "AC12b_Round_Trip_Cost": (h_ac12b, "t_ac12b"),
}

# Handler that is the same formula as another ID (shared implementation family).
SHARED_HANDLER_ALIAS: dict[str, str] = {
    "N15_Positive_Share_60": "N15_Positive_Share_20",
    "W1_Bench_Vol_Percentile": "W1_Vol_Percentile",
    "T3_Close_Location_Weak": "T3_Close_Location",
}

# IDs whose formula reads Bench_Close or Bench_Ret_1.
BENCHMARK_FUNCS = (
    h_rel_mom, h_n2, h_beta, h_o1, h_o2, h_o3, h_o4, h_o5, h_o6,
    h_o10, h_o13, h_o14, h_o15a, h_o15b, h_o16, h_ab1, h_w1b,
)
BENCHMARK_IDS: tuple[str, ...] = tuple(
    ID for ID, (Func, _Sym) in HANDLERS.items() if Func in BENCHMARK_FUNCS
)

SUPPORTED_IDS: tuple[str, ...] = tuple(stp.ALL_IDS)


def coverage_status(TestID: str) -> str:
    """'mapped', 'alias' or 'missing' for one registry ID."""
    Entry = HANDLERS.get(TestID)
    if Entry is None:
        return "missing"
    if TestID in PRIOR_BUILTIN or TestID in SHARED_HANDLER_ALIAS:
        return "mapped"
    Func, Symbol = Entry
    if Symbol == "t_" + TestID.lower():
        return "mapped"
    # renamed legacy symbol (t_* differs from the registry ID) -> alias mapping
    return "alias"


def registry_report() -> dict:
    """Compact per-family coverage report: mapped / alias / missing counts."""
    Fam: dict[str, dict] = {F: {"mapped": 0, "alias": 0, "missing": 0, "ids": []} for F in FAMILIES}
    Detail: dict[str, dict] = {}
    for TestID in stp.ALL_IDS:
        F = family_of(TestID)
        Status = coverage_status(TestID)
        Fam[F][Status] += 1
        Fam[F]["ids"].append(TestID)
        Detail[TestID] = {
            "family": F, "status": Status, "handler": getattr(HANDLERS.get(TestID, (None,))[0], "__name__", None),
            "legacy_symbol": HANDLERS.get(TestID, (None, None))[1],
            "prior_builtin": TestID in PRIOR_BUILTIN,
        }
    Totals = {"mapped": sum(F["mapped"] for F in Fam.values()),
              "alias": sum(F["alias"] for F in Fam.values()),
              "missing": sum(F["missing"] for F in Fam.values()),
              "total": len(stp.ALL_IDS), "scored": len(stp.SCORED_IDS), "info": len(stp.INFO_IDS)}
    return {"schema": "sharescan_v2_registry_coverage_v1", "families": Fam, "totals": Totals, "ids": Detail}


# ------------------------------------------------------------ frame cache -----

_LOCK = threading.Lock()
_FRAMES: OrderedDict[tuple, pd.DataFrame] = OrderedDict()
_SHARED: OrderedDict[tuple, dict] = OrderedDict()
_SERIES_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_MAX_ARENA_CACHES = 32
_MAX_SERIES_CACHES = 4096


def _lru_get(Cache: OrderedDict, Key: tuple):
    with _LOCK:
        if Key not in Cache:
            return None
        Cache.move_to_end(Key)
        return Cache[Key]


def _lru_put(Cache: OrderedDict, Key: tuple, Val, Cap: int) -> None:
    with _LOCK:
        Cache[Key] = Val
        Cache.move_to_end(Key)
        while len(Cache) > Cap:
            Cache.popitem(last=False)


def _frame(Arena_: Arena, Ticker: str) -> pd.DataFrame | None:
    Key = (Arena_.cache_key, Ticker)
    Cached = _lru_get(_FRAMES, Key)
    if Cached is not None:
        return Cached
    S = Arena_.tickers.get(Ticker)
    if S is None:
        return None
    # Scanner guard: mask FAKEDATA before reading any numeric slot, regardless
    # of any tuning opt-in flag on the arena.
    U = np.where(S.usable & ~fakedata_mask(S))[0]
    if U.size == 0:
        return None
    Close = S.close[U].astype(float)
    T = pd.DataFrame({
        "Open": S.open[U].astype(float), "High": S.high[U].astype(float),
        "Low": S.low[U].astype(float), "Close": Close, "Volume": S.volume[U].astype(float),
    })
    T["Ret_1"] = T["Close"].pct_change()
    Bench = benchmark_close(Arena_, Ticker, S.day[U], AllowFakeData=False)
    if Bench is None:
        T["Bench_Close"] = np.full(U.size, np.nan)
        T["Bench_Ret_1"] = np.full(U.size, np.nan)
    else:
        T["Bench_Close"] = Bench
        T["Bench_Ret_1"] = pd.Series(Bench).pct_change().to_numpy()
    from tn_outcomes import Costs
    T["Trade_Cost"] = float(Costs().round_trip(S))
    _lru_put(_FRAMES, Key, T, _MAX_ARENA_CACHES)
    return T


def shared_series(Arena_: Arena, Ticker: str) -> dict:
    """Common trailing series computed once per ticker (diagnostics and reuse)."""
    Key = (Arena_.cache_key, Ticker)
    Cached = _lru_get(_SHARED, Key)
    if Cached is not None:
        return Cached
    T = _frame(Arena_, Ticker)
    if T is None:
        return {}
    Out = {
        "ret_1": T["Ret_1"].to_numpy(dtype=float),
        "true_range": _true_range(T).to_numpy(dtype=float),
        "vol_20": _vol(T, 20).to_numpy(dtype=float),
        "sma_50": _sma(T, 50).to_numpy(dtype=float),
        "zero_return": (T["Ret_1"] == 0).to_numpy(dtype=bool),
    }
    _lru_put(_SHARED, Key, Out, _MAX_ARENA_CACHES)
    return Out


def series_for(Arena_: Arena, Ticker: str, TestID: str, Params: dict) -> np.ndarray | None:
    """Full trailing series for one (ticker, test, params), cached."""
    Entry = HANDLERS.get(TestID)
    if Entry is None:
        return None
    P = {str(K): int(V) for K, V in sorted((Params or {}).items())}
    ParamsHash = hashlib.sha256(json.dumps(P, sort_keys=True).encode("utf-8")).hexdigest()
    Key = (Arena_.cache_key, Ticker, TestID, ParamsHash)
    Cached = _lru_get(_SERIES_CACHE, Key)
    if Cached is not None:
        return Cached
    T = _frame(Arena_, Ticker)
    if T is None:
        return None
    with np.errstate(all="ignore"):
        try:
            Val = Entry[0](T, P)
        except Exception:
            return None
    Arr = np.asarray(Val, dtype=float)
    if Arr.size != T.shape[0]:
        return None
    _lru_put(_SERIES_CACHE, Key, Arr, _MAX_SERIES_CACHES)
    return Arr


def signal_at(Arena_: Arena, Ticker: str, Pos: int, TestID: str, Params: dict) -> float:
    """Trailing signal value at one anchor bar; NaN when not computable."""
    S = Arena_.tickers.get(Ticker)
    if S is None or Pos < 0 or Pos >= len(S) or not S.usable[Pos]:
        return NaN
    if bool(fakedata_mask(S)[Pos]):
        return NaN                       # scanner path always masks FAKEDATA
    if TestID not in HANDLERS:
        raise KeyError(f"no builtin signal for {TestID}")
    Arr = series_for(Arena_, Ticker, TestID, Params)
    if Arr is None:
        return NaN
    K = int(np.count_nonzero(S.usable[: int(Pos) + 1])) - 1
    if K < 0 or K >= Arr.size:
        return NaN
    V = float(Arr[K])
    return V if np.isfinite(V) else NaN


def clear_signal_caches(cache_key: str | None = None) -> None:
    """Evict cached frames/series for one arena key, or all arenas when None."""
    with _LOCK:
        if cache_key is None:
            _FRAMES.clear()
            _SHARED.clear()
            _SERIES_CACHE.clear()
            return
        for Cache in (_FRAMES, _SHARED, _SERIES_CACHE):
            for Key in [K for K in Cache if K and K[0] == cache_key]:
                del Cache[Key]


def clear_cache() -> None:
    clear_signal_caches()
