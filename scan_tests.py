"""scan_tests.py - the 106 RecoveryScan tests ported to the FinScan daily table (Delivery 2).

DEFINITIONS ONLY: each test reads one ticker's daily table and returns one number (NaN when it cannot be computed). Formulas are copied from
RecoveryScan.py 72.8 unchanged; only the table is new. Weights live in the profile (dl_params), not here. A test with weight 0 is bypassed.
Table columns (old names): Open High Low Close Volume Ret_1 Mom_20 Mom_60 Mom_120 SMA_50 SMA_200 Vol_20 Vol_60 ATR_14 High_Range Low_Range
Drawdown Range_Pos Beta_252 Bench_Close Bench_Ret_1 Trade_Cost. build_table() maps the bars columns onto these names.

WINDOWS: every lookback (in rows) is a keyword argument of its test; the default is the original value and is what runs unless the profile says
otherwise. reg() reads the defaults into REGISTRY["Windows"]. A profile overrides one with the setting rt_<test>_win_<name> (scan.py --clone --window).
At a stored window (Mom_20, SMA_50, ...) the stored column is used; any other window is calculated here from the bars of the same table.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

NaN = float("nan")
RangeWindow = 252
AtrWindow = 14
TradingDaysPerYear = 252
TargetSigmas, TargetRows, TargetMin, TargetMax, TargetVolWindow = 1.5, 10, 0.04, 0.25, 60

REGISTRY: list = []


def reg(TestID, Group, Model, Direction, Role="Reward", PenaltyStart=NaN, PenaltyFull=NaN, PenaltyMax=NaN):
    def Wrap(Func):
        REGISTRY.append({"ID": TestID, "Group": Group, "Model": Model, "Direction": Direction, "Role": Role,
                         "PenaltyStart": PenaltyStart, "PenaltyFull": PenaltyFull, "PenaltyMax": PenaltyMax, "Func": Func,
                         "Windows": {K: V.default for K, V in inspect.signature(Func).parameters.items() if V.default is not V.empty}})
        return Func
    return Wrap


def pen(S, F, M):
    return dict(Role="Penalty", PenaltyStart=S, PenaltyFull=F, PenaltyMax=M)


def LastValue(T, C):
    return np.float64(T[C].iloc[-1])


def _stored(T, Name, Window):
    """The stored column Name_Window when the table has it, else None."""
    Col = f"{Name}_{Window}"
    return T[Col] if Col in T.columns else None


def Mom(T, N):
    S = _stored(T, "Mom", N)
    return T["Close"] / T["Close"].shift(N) - 1 if S is None else S


def Sma(T, N):
    S = _stored(T, "SMA", N)
    return T["Close"].rolling(N).mean() if S is None else S


def Vol(T, N):
    S = _stored(T, "Vol", N)
    return T["Ret_1"].rolling(N).std() * TradingDaysPerYear ** 0.5 if S is None else S


def Atr(T, N):
    S = _stored(T, "ATR", N)
    if S is not None:
        return S
    Prev = T["Close"].shift(1)
    Tr = pd.concat([T["High"] - T["Low"], (T["High"] - Prev).abs(), (T["Low"] - Prev).abs()], axis=1).max(axis=1)
    return Tr.ewm(alpha=1 / N, adjust=False, min_periods=N).mean()


def HighRange(T, N):
    return T["High_Range"] if N == RangeWindow else T["Close"].rolling(N).max()


def Drawdown(T, N):
    return T["Drawdown"] if N == RangeWindow else T["Close"] / T["Close"].rolling(N).max() - 1


def RangePos(T, N):
    if N == RangeWindow:
        return T["Range_Pos"]
    Roll = T["Close"].rolling(N)
    Low, High = Roll.min(), Roll.max()
    return (T["Close"] - Low) / (High - Low)


def Beta(T, N):
    S = _stored(T, "Beta", N)
    if S is not None:
        return S
    B = T["Bench_Ret_1"]
    return T["Ret_1"].rolling(N, min_periods=max(N // 2, 2)).cov(B) / B.rolling(N, min_periods=max(N // 2, 2)).var()


def Rsi(T, N):
    """Wilder RSI, as dl_calc.build_extra."""
    D = T["Close"].diff()
    Gain = D.clip(lower=0).ewm(alpha=1 / N, adjust=False, min_periods=N).mean()
    Loss = (-D).clip(lower=0).ewm(alpha=1 / N, adjust=False, min_periods=N).mean()
    R = 100 - 100 / (1 + Gain / Loss.where(Loss != 0))
    return R.mask((Loss == 0) & (Gain > 0), 100.0)


def MacdHist(T, Fast, Slow, Signal):
    C = T["Close"]
    M = C.ewm(span=Fast, adjust=False, min_periods=Fast).mean() - C.ewm(span=Slow, adjust=False, min_periods=Slow).mean()
    return M - M.ewm(span=Signal, adjust=False, min_periods=Signal).mean()


def Last(S):
    return np.float64(S.iloc[-1])


def GetCycle(T, N=RangeWindow):
    V = np.asarray(T["Close"].iloc[-N:] if len(T) > N else T["Close"], dtype=np.float64)
    n = V.size
    if n == 0:
        return 0, NaN, 0
    rev_pos = int(np.argmin(V[::-1]))
    pos = n - 1 - rev_pos
    return rev_pos, float(V[pos]), pos



def GetBeta(X, Y):
    if isinstance(X, pd.Series) and isinstance(Y, pd.Series) and X.index.equals(Y.index):
        x = X.to_numpy(dtype=np.float64, copy=False)
        y = Y.to_numpy(dtype=np.float64, copy=False)
        mask = np.isfinite(x) & np.isfinite(y)
        n = int(mask.sum())
        if n < 30:
            return NaN
        xm = x[mask]
        ym = y[mask]
        xm = xm - xm.mean()
        ym = ym - ym.mean()
        denom = float(np.dot(ym, ym))
        if denom == 0.0:
            return NaN
        return float(np.dot(xm, ym) / denom)
    Both = pd.concat([X, Y], axis=1).dropna()
    if len(Both) < 30:
        return NaN
    return float(Both.iloc[:, 0].cov(Both.iloc[:, 1]) / Both.iloc[:, 1].var())



def BenchChange(T, Rows):
    B = T["Bench_Close"]
    return np.float64(B.iloc[-1]) / np.float64(B.iloc[-1 - Rows]) - 1


def GetTargetMove(T, N=TargetVolWindow):
    if T is None or T.empty:
        return NaN
    Annual = float(Vol(T, N).iloc[-1])
    if not Annual > 0:
        return NaN
    Daily = Annual / TradingDaysPerYear ** 0.5
    return min(max(TargetSigmas * Daily * TargetRows ** 0.5, TargetMin), TargetMax)


# ---- starters ----
@reg("Drawdown_252", "Recovery", "Recovery", 1)
def t_dd(T, n=252): return -Last(Drawdown(T, n))
@reg("Range_Pos_252", "Recovery", "Recovery", -1)
def t_rp(T, n=252): return Last(RangePos(T, n))
@reg("Mom_20", "Turn", "Recovery", 1)
def t_m20(T, n=20): return Last(Mom(T, n))
@reg("Rel_Mom_60", "Turn", "Recovery", 1)
def t_rm60(T, n=60): return Last(Mom(T, n)) - BenchChange(T, n)
@reg("Dist_SMA_50", "Trend", "Recovery", -1)
def t_ds50(T, n=50): return LastValue(T, "Close") / Last(Sma(T, n)) - 1
@reg("Vol_Ratio", "Risk", "Recovery", -1)
def t_vr(T, short=20, long=60): return Last(Vol(T, short)) / Last(Vol(T, long))
@reg("ATR_Pct", "Risk", "Recovery", -1)
def t_atrp(T, atr=14): return Last(Atr(T, atr)) / LastValue(T, "Close")


# ---- bar-pattern penalties ----
@reg("Trend_SMA50_Falling", "BarPattern", "Recovery", -1, **pen(0.0, 0.04, 10))
def t_s50f(T, sma=50, n=10):
    S = Sma(T, sma)
    if len(S) < n + 1:
        return NaN
    return float(-(S.iloc[-1] / S.iloc[-1 - n] - 1))


@reg("T3_Close_Location_Weak", "BarPattern", "Recovery", -1, **pen(0.4, 0.8, 5))
def t_t3w(T, n=5):
    Rng = (T["High"] - T["Low"]).tail(n)
    Loc = ((T["Close"] - T["Low"]).tail(n) / Rng.where(Rng > 0))
    if Loc.notna().sum() < n // 2 + 1:
        return NaN
    return float(1 - Loc.mean())


@reg("T_Open_Close_Fade", "BarPattern", "Recovery", -1, **pen(0.003, 0.015, 5))
def t_ocf(T, n=3):
    O = T["Open"].tail(n)
    C = T["Close"].tail(n)
    Ret = (C / O.where(O > 0) - 1)
    if Ret.notna().sum() < n // 2 + 1:
        return NaN
    return float(-Ret.mean())


# ---- M: recovery quality ----
@reg("M1_Selling_Exhaustion", "RecoveryQuality", "Recovery", -1)
def t_m1(T, n=10):
    R = T["Ret_1"].tail(2 * n); Recent = R.tail(n); Prior = R.head(n)
    return abs(Recent[Recent < 0].mean()) / abs(Prior[Prior < 0].mean())
@reg("M2_Down_Volume_Dryup", "RecoveryQuality", "Recovery", -1)
def t_m2(T, n=10, base=60):
    V, R = T["Volume"], T["Ret_1"]
    return V.tail(n)[R.tail(n) < 0].mean() / V.tail(base)[R.tail(base) < 0].mean()
@reg("M4_Higher_Low", "RecoveryQuality", "Recovery", 1)
def t_m4(T, n=10):
    C = T["Close"]
    return C.tail(n).min() / C.iloc[-2 * n:-n].min() - 1
@reg("M5_Failed_Breakdown", "RecoveryQuality", "Recovery", 1)
def t_m5(T, n=20, base=60):
    C = T["Close"]; Prior = C.iloc[-n - base:-n].min()
    if C.tail(n).min() < Prior:
        return C.iloc[-1] / Prior - 1
    return 0.0
@reg("M6_Support_Touches", "RecoveryQuality", "Recovery", 1)
def t_m6(T, n=120):
    C = T["Close"].tail(n)
    Near = (C <= C.min() * 1.03).to_numpy()
    return float(np.sum(Near[1:] & ~Near[:-1]) + (1 if Near[0] else 0))
@reg("M7_Bounce_Failure_Freq", "RecoveryQuality", "Recovery", -1, **pen(0.3, 0.7, 10))
def t_m7(T, hist=756, low=10, fwd=20):
    C = np.asarray(T["Close"].iloc[-hist:] if len(T) > hist else T["Close"], dtype=np.float64)
    n = C.size
    if n <= low + 1 + fwd:
        return NaN
    # Compute rolling mins via contiguous 2D copy only when needed, matching original windowing
    low_win = np.minimum.reduce([C[i : n - low + i] for i in range(low + 1)])
    up = (C[low:] / low_win) >= 1.08
    event = up[1:-fwd] & ~up[: -(1 + fwd)]
    events = int(np.count_nonzero(event))
    if events < 3:
        return NaN
    fwd_end = n - fwd + 1
    if fwd_end <= low + 2:
        return NaN
    ahead_all = np.minimum.reduce([C[i : fwd_end - fwd + i] for i in range(fwd)])
    ahead = ahead_all[low + 2 :]
    m = min(event.size, ahead.size, low_win[1:-fwd].size)
    if m == 0:
        return NaN
    ev = event[:m]
    ev_cnt = int(np.count_nonzero(ev))
    if ev_cnt < 3:
        return NaN
    hits = int(np.count_nonzero(ev & (ahead[:m] < low_win[1 : 1 + m])))
    return hits / ev_cnt

@reg("M8_Recovery_Speed", "RecoveryQuality", "Recovery", 1)
def t_m8(T, cycle=252):
    K, Trough, _ = GetCycle(T, cycle); High = Last(HighRange(T, cycle))
    return (LastValue(T, "Close") - Trough) / (High - Trough) / max(K, 1)
@reg("M9_Drawdown_Duration", "RecoveryQuality", "Recovery", 1)
def t_m9(T, n=252):
    C = T["Close"].tail(n)
    return float(int(np.argmax(C.to_numpy()[::-1])))
@reg("M10_Vol_Compression", "RecoveryQuality", "Recovery", -1)
def t_m10(T, vol=20, n=120):
    V = Vol(T, vol)
    return V.iloc[-1] / V.tail(n).max()
@reg("M11_Downside_Mom_Divergence", "RecoveryQuality", "Recovery", 1)
def t_m11(T, n=20, mom=10):
    C = T["Close"]; Chg = C / C.shift(mom) - 1
    if C.tail(n).min() < C.iloc[-2 * n:-n].min():
        return Chg.tail(n).min() - Chg.iloc[-2 * n:-n].min()
    return 0.0
@reg("M12_Recovery_Persistence", "RecoveryQuality", "Recovery", 1)
def t_m12(T, cycle=252, n=20):
    K, Trough, _ = GetCycle(T, cycle)
    if K == 0:
        return NaN
    return float((T["Close"].tail(min(K, n)) >= Trough * 1.02).mean())
@reg("M13_Capitulation", "RecoveryQuality", "Recovery", 1)
def t_m13(T, n=30, base=60):
    V, R = T["Volume"], T["Ret_1"]
    Ratio = V / V.rolling(base).median()
    Down = Ratio.tail(n)[R.tail(n) < 0].dropna()
    if Down.empty:
        return NaN
    Day = Down.idxmax(); After = Ratio.loc[Day:].iloc[1:]
    if len(After) < 3:
        return NaN
    return Down.max() / max(After.mean(), 0.1)
@reg("M14_ATR_Floor", "RecoveryQuality", "Recovery", 1)
def t_m14(T, n=20, atr=14):
    C = T["Close"]
    return (C.tail(n).min() - C.iloc[-2 * n:-n].min()) / Last(Atr(T, atr))
@reg("M15_Rebound_Giveback", "RecoveryQuality", "Recovery", -1, **pen(0.3, 0.8, 10))
def t_m15(T, cycle=252):
    K, Trough, _ = GetCycle(T, cycle)
    if K == 0:
        return NaN
    Peak = T["Close"].iloc[-K - 1:].max()
    return (Peak - T["Close"].iloc[-1]) / (Peak - Trough)
@reg("M17_Recovery_Consistency", "RecoveryQuality", "Recovery", 1)
def t_m17(T, cycle=252, n=20):
    K, _, _ = GetCycle(T, cycle)
    if K == 0:
        return NaN
    return float((T["Ret_1"].tail(min(K, n)) > 0).mean())
@reg("M18_New_Low_Count", "RecoveryQuality", "Recovery", -1, **pen(2, 6, 10))
def t_m18c(T, n=20, low=20):
    C = T["Close"]
    return float((C < C.rolling(low).min().shift(1)).tail(n).sum())
@reg("M18_New_Low_Severity", "RecoveryQuality", "Recovery", -1, **pen(0.03, 0.1, 10))
def t_m18s(T, n=20, low=20):
    C = T["Close"]; Prior = C.rolling(low).min().shift(1)
    return ((Prior - C) / Prior).tail(n).clip(lower=0).max()
@reg("M20_Recovery_Age", "RecoveryQuality", "Recovery", -1)
def t_m20(T, cycle=252): return float(GetCycle(T, cycle)[0])
@reg("M21_Fall_Recovery_Asymmetry", "RecoveryQuality", "Recovery", 1)
def t_m21(T, cycle=252):
    K, Trough, Pos = GetCycle(T, cycle); C = T["Close"].tail(cycle)
    if Pos == 0:
        return NaN
    HighPos = int(np.argmax(C.iloc[:Pos + 1].to_numpy()))
    Fall = (C.iloc[HighPos] - Trough) / C.iloc[HighPos]
    if Fall <= 0:
        return NaN
    Rise = C.iloc[-1] / Trough - 1
    return (Rise / max(K, 1)) / (Fall / max(Pos - HighPos, 1))
@reg("M23_Stabilisation", "RecoveryQuality", "Recovery", 1)
def t_m23(T, n=252, low=20):
    Full = T["Close"]
    Flag = (Full < Full.rolling(low).min().shift(1)).tail(n).to_numpy()
    C = Full.tail(n)
    if not Flag.any():
        return float(len(C))
    return float(len(C) - 1 - np.flatnonzero(Flag)[-1])


# ---- N: take-off ----
@reg("N1_Mom_Acceleration", "TakeOff", "Momentum", 1)
def t_n1(T, mom=20, n=20):
    M = Mom(T, mom)
    return M.iloc[-1] - M.iloc[-1 - n]
@reg("N2_RelStrength_Accel", "TakeOff", "Momentum", 1)
def t_n2(T, mom=20, n=20):
    C, B = T["Close"], T["Bench_Close"]
    Rel = (C / C.shift(mom) - 1) - (B / B.shift(mom) - 1)
    return Rel.iloc[-1] - Rel.iloc[-1 - n]
@reg("N3_Range_Compression", "TakeOff", "Momentum", -1)
def t_n3(T, atr=14, n=60):
    A = Atr(T, atr)
    return A.iloc[-1] / A.iloc[-1 - n]
@reg("N4_Breakout_Volume", "TakeOff", "Momentum", 1)
def t_n4(T, n=5, base=60):
    V = T["Volume"]
    return V.tail(n).mean() / V.tail(base).mean()
@reg("N5_Breakout_Retention", "TakeOff", "Momentum", 1)
def t_n5(T, n=10, base=60):
    C = T["Close"]; Level = C.iloc[-n - base:-n].max()
    if C.tail(n).max() > Level:
        return C.iloc[-1] / Level - 1
    return 0.0
@reg("N6_Dist_Breakout_ATR", "TakeOff", "Momentum", -1)
def t_n6(T, n=60, atr=14):
    C = T["Close"]
    return (C.iloc[-1] - C.iloc[-1 - n:-1].max()) / Last(Atr(T, atr))
@reg("N7_Timeframe_Agreement", "TakeOff", "Momentum", 1)
def t_n7(T, short=20, mid=60, long=120): return float(np.mean([Last(Mom(T, W)) > 0 for W in (short, mid, long)]))
@reg("N8_Consecutive_Up", "TakeOff", "Momentum", 1)
def t_n8(T, n=60):
    Up = (T["Ret_1"].tail(n) > 0).to_numpy(); Run = 0
    for Flag in Up[::-1]:
        if not Flag:
            break
        Run += 1
    return float(Run)
@reg("N9_Trend_Efficiency", "TakeOff", "Momentum", 1)
def t_n9(T, n=20):
    C = T["Close"].tail(n + 1)
    return abs(C.iloc[-1] - C.iloc[0]) / C.diff().abs().sum()
@reg("N11_Accel_Exhaustion", "TakeOff", "Momentum", -1, **pen(0.5, 1.0, 5))
def t_n11(T, short=5, long=20):
    C = T["Close"]; Move = C.iloc[-1] / C.iloc[-1 - long] - 1
    if Move <= 0:
        return NaN
    return (C.iloc[-1] / C.iloc[-1 - short] - 1) / Move
@reg("N12_False_Breakout_Freq", "TakeOff", "Momentum", -1, **pen(0.3, 0.7, 10))
def t_n12(T, hist=504, n=60, fwd=5):
    C = T["Close"].tail(hist).to_numpy()
    if len(C) <= n + 1 + fwd:
        return NaN
    Level = sliding_window_view(C, n).max(axis=1)[:-1]                 # Level[i] = highest close of the n rows before row n + i
    Over = C[n:] > Level
    Event = Over[1:-fwd] & ~Over[:-1 - fwd]                            # rows n + 1 .. len - fwd - 1
    Ahead = sliding_window_view(C, fwd).min(axis=1)[n + 2:]
    Events = int(Event.sum())
    return int((Event & (Ahead < Level[1:-fwd])).sum()) / Events if Events >= 3 else NaN
@reg("N15_Positive_Share_20", "TakeOff", "Momentum", 1)
def t_n15a(T, n=20): return float((T["Ret_1"].tail(n) > 0).mean())
@reg("N15_Positive_Share_60", "TakeOff", "Momentum", 1)
def t_n15b(T, n=60): return float((T["Ret_1"].tail(n) > 0).mean())
@reg("N16_Rows_Above_SMA50", "TakeOff", "Momentum", -1)
def t_n16(T, sma=50, n=252):
    Above = (T["Close"] > Sma(T, sma)).tail(n).to_numpy(); Run = 0
    for Flag in Above[::-1]:
        if not Flag:
            break
        Run += 1
    return float(Run)
@reg("N17_Momentum_Persistence", "TakeOff", "Momentum", 1)
def t_n17(T, n=20, hist=756):
    m = Mom(T, n).to_numpy(dtype=np.float64, copy=False)
    c = T["Close"].to_numpy(dtype=np.float64, copy=False)
    if c.size <= n:
        return NaN
    fwd = np.empty_like(c)
    fwd[:-n] = c[n:] / c[:-n] - 1.0
    fwd[-n:] = np.nan
    x = m[-hist:] if m.size > hist else m
    y = fwd[-hist:] if fwd.size > hist else fwd
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.count_nonzero(mask)) < 60:
        return NaN
    xm = x[mask]
    ym = y[mask]
    dx = xm - xm.mean()
    dy = ym - ym.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom == 0.0:
        return NaN
    return float(np.dot(dx, dy) / denom)

@reg("N19_Vol_Adj_Mom", "TakeOff", "Momentum", 1)
def t_n19(T, n=60): return Last(Mom(T, n)) / (Last(Vol(T, n)) * (n / TradingDaysPerYear) ** 0.5)
@reg("N20_SMA_Slope_Accel", "TakeOff", "Momentum", 1)
def t_n20(T, sma=50, n=10):
    S = Sma(T, sma)
    return (S.iloc[-1] / S.iloc[-1 - n] - 1) - (S.iloc[-1 - n] / S.iloc[-1 - 2 * n] - 1)
@reg("N21_Trend_Reversal", "TakeOff", "Momentum", 1)
def t_n21(T, sma=50, n=10):
    S = Sma(T, sma); Now = S.iloc[-1] / S.iloc[-1 - n] - 1; Then = S.iloc[-1 - 2 * n] / S.iloc[-1 - 3 * n] - 1
    return Now if (Then < 0 and Now > 0) else 0.0
@reg("N22_ShortLong_Divergence", "TakeOff", "Momentum", 1)
def t_n22(T, short=20, long=120): return Last(Mom(T, short)) - Last(Mom(T, long))


# ---- O: market-relative ----
@reg("Beta_252", "Market", "Shared", -1, Role="Info")
def t_beta(T, beta=252): return Last(Beta(T, beta))
@reg("O1_Market_Adj_Recovery", "Market", "Shared", 1)
def t_o1(T, cycle=252, beta=252):
    K, Trough, _ = GetCycle(T, cycle)
    if K == 0:
        return NaN
    return T["Close"].iloc[-1] / Trough - 1 - Last(Beta(T, beta)) * BenchChange(T, K)
@reg("O2_Beta_Adj_Mom", "Market", "Shared", 1)
def t_o2(T, n=120, beta=252): return Last(Mom(T, n)) - Last(Beta(T, beta)) * BenchChange(T, n)
@reg("O3_Bench_Trend", "Market", "Shared", 1, Role="Info")
def t_o3(T, n=200):
    B = T["Bench_Close"].dropna()
    if B.empty:
        return NaN
    return B.iloc[-1] / B.tail(n).mean() - 1
@reg("O4_Bench_Vol", "Market", "Shared", -1, Role="Info")
def t_o4(T, n=20): return T["Bench_Ret_1"].tail(n).std() * TradingDaysPerYear ** 0.5
@reg("O5_Rel_Drawdown", "Market", "Shared", 1)
def t_o5(T, n=252):
    B = T["Bench_Close"].dropna()
    if B.empty:
        return NaN
    return -Last(Drawdown(T, n)) - (1 - B.iloc[-1] / B.tail(n).max())
@reg("O6_Rel_Recovery_Speed", "Market", "Shared", 1)
def t_o6(T, cycle=252):
    K, Trough, _ = GetCycle(T, cycle)
    if K == 0:
        return NaN
    return (T["Close"].iloc[-1] / Trough - 1 - BenchChange(T, K)) / K
@reg("O10_Shock_Resilience", "Market", "Shared", 1)
def t_o10(T, n=504):
    Bench = T["Bench_Ret_1"].tail(n); Days = Bench < -2 * Bench.std()
    if Days.sum() < 3:
        return NaN
    return T["Ret_1"].tail(n)[Days].mean() - Bench[Days].mean()
@reg("O13_RS_Persistence", "Market", "Shared", 1)
def t_o13(T, n=5, hist=60):
    C, B = T["Close"], T["Bench_Close"]
    Rel = ((C / C.shift(n) - 1) - (B / B.shift(n) - 1)).tail(hist)
    if Rel.isna().all():
        return NaN
    return float((Rel.dropna() > 0).mean())
@reg("O14_RS_Reversal", "Market", "Shared", 1)
def t_o14(T, mom=20, n=20):
    C, B = T["Close"], T["Bench_Close"]
    Rel = (C / C.shift(mom) - 1) - (B / B.shift(mom) - 1)
    if pd.isna(Rel.iloc[-1]) or pd.isna(Rel.iloc[-1 - n]):
        return NaN
    return Rel.iloc[-1] if (Rel.iloc[-1 - n] < 0 and Rel.iloc[-1] > 0) else 0.0
@reg("O15_Residual_Vol", "Market", "Shared", -1)
def t_o15a(T, n=60, beta=252):
    Resid = T["Ret_1"] - Last(Beta(T, beta)) * T["Bench_Ret_1"]
    return Resid.tail(n).std() * TradingDaysPerYear ** 0.5
@reg("O15_Rel_Vol", "Market", "Shared", -1)
def t_o15b(T, n=60): return Last(Vol(T, n)) / (T["Bench_Ret_1"].tail(n).std() * TradingDaysPerYear ** 0.5)
@reg("O16_Beta_Stability", "Market", "Shared", -1, **pen(0.2, 0.6, 5))
def t_o16(T, n=126):
    R, B = T["Ret_1"], T["Bench_Ret_1"]
    return abs(GetBeta(R.tail(n), B.tail(n)) - GetBeta(R.iloc[-2 * n:-n], B.iloc[-2 * n:-n]))


# ---- AB: fall diagnostics ----
@reg("AB1_Idiosyncratic_Fall", "Fall", "Recovery", 1)
def t_ab1(T, n=60, beta=252, hist=252):
    B = Last(Beta(T, beta))
    Resid = (T["Ret_1"] - B * T["Bench_Ret_1"]).tail(hist)
    Fall = Last(Mom(T, n)) - B * BenchChange(T, n)
    return Fall / (Resid.std() * n ** 0.5)
@reg("AB2_Drawdown_Percentile", "Fall", "Recovery", 1)
def t_ab2(T, n=252, hist=756):
    C = T["Close"]
    Dd = (C / C.rolling(n, min_periods=1).max() - 1).tail(hist)
    return float((Dd > Dd.iloc[-1]).mean())
@reg("AB3_Drift_Shift", "Fall", "Recovery", 1)
def t_ab3(T, n=60, recent=20):
    R = T["Ret_1"].tail(n)
    return (R.tail(recent).mean() - R.head(n - recent).mean()) / (R.std() / recent ** 0.5)
@reg("AB4_Dist_SMA200", "Fall", "Recovery", 1)
def t_ab4a(T, sma=200): return LastValue(T, "Close") / Last(Sma(T, sma)) - 1
@reg("AB4_SMA200_Slope", "Fall", "Recovery", 1)
def t_ab4b(T, sma=200, n=20):
    S = Sma(T, sma)
    return S.iloc[-1] / S.iloc[-1 - n] - 1
@reg("AB5_Post_Drop_Bounce", "Fall", "Recovery", 1)
def t_ab5(T, hist=756, n=60, fwd=5):
    C, R = T["Close"], T["Ret_1"]
    Drop = R < -2 * R.rolling(n).std().shift(1)
    Fwd = C.shift(-fwd) / C - 1
    Pick = (Drop & Fwd.notna()).tail(hist)
    if Pick.sum() < 5:
        return NaN
    return Fwd.tail(hist)[Pick].mean()
@reg("AB6_Vol_Norm_Drawdown", "Fall", "Recovery", 1)
def t_ab6(T, n=252, vol=60): return -Last(Drawdown(T, n)) / Last(Vol(T, vol))
@reg("AB11_Recovery_Percentile", "Fall", "Recovery", 1)
def t_ab11(T, n=252, hist=756):
    P = RangePos(T, n).tail(hist).dropna()
    if P.empty:
        return NaN
    return float((P < P.iloc[-1]).mean())


# ---- AG: volume ----
def _dv(T): return (T["Close"] * T["Volume"]).where(T["Volume"] > 0)
@reg("AG1_Amihud_20", "Volume", "Recovery", -1)
def t_ag1a(T, n=20): return (T["Ret_1"].abs() / _dv(T)).tail(n).mean() * 1e6
@reg("AG1_Amihud_Change", "Volume", "Recovery", -1)
def t_ag1b(T, n=20, base=60):
    A = T["Ret_1"].abs() / _dv(T)
    return A.tail(n).mean() / A.iloc[-n - base:-n].mean()
@reg("AG2_UpDown_Volume_20", "Volume", "Recovery", 1)
def t_ag2a(T, n=20):
    V, R = T["Volume"].tail(n), T["Ret_1"].tail(n)
    return V[R > 0].sum() / V[R < 0].sum()
@reg("AG2_UpDown_Change", "Volume", "Recovery", 1)
def t_ag2b(T, n=20):
    v = T["Volume"].to_numpy(dtype=np.float64, copy=False)
    r = T["Ret_1"].to_numpy(dtype=np.float64, copy=False)
    if v.size < 2 * n or r.size < 2 * n:
        return NaN
    v_now, r_now = v[-n:], r[-n:]
    v_prev, r_prev = v[-2 * n : -n], r[-2 * n : -n]
    dn_now = float(np.nansum(v_now[r_now < 0.0]))
    dn_prev = float(np.nansum(v_prev[r_prev < 0.0]))
    if dn_now == 0.0 or dn_prev == 0.0:
        return NaN
    now = float(np.nansum(v_now[r_now > 0.0])) / dn_now
    prev = float(np.nansum(v_prev[r_prev > 0.0])) / dn_prev
    if prev == 0.0:
        return NaN
    return now / prev

@reg("AG5_OBV_Flow_20", "Volume", "Recovery", 1)
def t_ag5(T, n=20):
    V, R = T["Volume"].tail(n), T["Ret_1"].tail(n)
    return (np.sign(R) * V).sum() / V.sum()


# ---- AE: price behaviour ----
@reg("AE1_Autocorr_1", "Behaviour", "Recovery", -1)
def t_ae1a(T, n=252): return T["Ret_1"].tail(n).autocorr(1)
@reg("AE1_Variance_Ratio_5", "Behaviour", "Recovery", 1)
def t_ae1b(T, n=252, k=5):
    C = T["Close"].tail(n + k)
    R1 = C.pct_change(fill_method=None).dropna(); Rk = C.pct_change(k, fill_method=None).dropna()
    return Rk.var() / (k * R1.var())
@reg("AE1_Runs_Z", "Behaviour", "Recovery", 1)
def t_ae1c(T, n=120):
    S = np.sign(T["Ret_1"].tail(n).to_numpy()); S = S[S != 0]
    Up, Down = int((S > 0).sum()), int((S < 0).sum())
    if Up < 5 or Down < 5:
        return NaN
    Runs = 1 + int(np.sum(S[1:] != S[:-1])); N = Up + Down
    Mean = 2 * Up * Down / N + 1; Var = (Mean - 1) * (Mean - 2) / (N - 1)
    return (Runs - Mean) / Var ** 0.5
@reg("AE3_Downside_Upside_Vol", "Behaviour", "Recovery", -1, **pen(1.2, 2.0, 5))
def t_ae3(T, n=60):
    R = T["Ret_1"].tail(n)
    return np.sqrt((R.clip(upper=0) ** 2).mean()) / np.sqrt((R.clip(lower=0) ** 2).mean())
@reg("AE10_Return_Z", "Behaviour", "Recovery", 1)
def t_ae10a(T, n=60):
    R = T["Ret_1"]
    return R.iloc[-1] / R.iloc[-1 - n:-1].std()
@reg("AE10_Downside_Tail_Freq", "Behaviour", "Recovery", -1, **pen(0.03, 0.08, 5))
def t_ae10b(T, n=252):
    R = T["Ret_1"].tail(n)
    return float((R < -2 * R.std()).mean())


# ---- U: overhead supply ----
@reg("U2_Overhead_Volume_Share", "Overhead", "Momentum", -1)
def t_u2(T, n=252):
    C, V = T["Close"].tail(n), T["Volume"].tail(n)
    return V[C > C.iloc[-1]].sum() / V.sum()
@reg("U3_Round_Number_Dist", "Overhead", "Momentum", -1, Role="Info")
def t_u3(T):
    X = float(T["Close"].iloc[-1]); E = int(np.floor(np.log10(X)))
    Levels = [M * 10.0 ** P for P in range(E - 1, E + 2) for M in (1, 2, 5)]
    return min(abs(X - L) for L in Levels) / X
@reg("U5_Time_At_Level", "Overhead", "Momentum", 1)
def t_u5(T, n=252):
    Away = ((T["Close"].tail(n) / T["Close"].iloc[-1] - 1).abs() > 0.05).to_numpy()
    if not Away.any():
        return float(len(Away))
    return float(len(Away) - 1 - np.flatnonzero(Away)[-1])
@reg("U6_Share_Below_Price", "Overhead", "Momentum", 1)
def t_u6(T, n=252):
    C = T["Close"].tail(n)
    return float((C < C.iloc[-1]).mean())


# ---- T: session structure ----
@reg("T1_Gap_Direction", "Session", "Shared", 1)
def t_t1(T, n=60):
    Gap = (T["Open"] / T["Close"].shift(1) - 1).tail(n)
    return float((Gap > 0.002).mean() - (Gap < -0.002).mean())
@reg("T2_Gap_Fade", "Session", "Shared", -1)
def t_t2(T, n=120):
    o = T["Open"].to_numpy(dtype=np.float64, copy=False)
    c = T["Close"].to_numpy(dtype=np.float64, copy=False)
    if c.size < 2:
        return NaN
    prev_c = np.empty_like(c)
    prev_c[0] = np.nan
    prev_c[1:] = c[:-1]
    gap = (o / prev_c - 1.0)[-n:]
    day = (c - o)[-n:]
    big = np.abs(gap) > 0.005
    if int(np.count_nonzero(big)) < 5:
        return NaN
    g = gap[big]
    d = day[big]
    return float(np.mean(np.sign(g) != np.sign(d)))

@reg("T3_Close_Location", "Session", "Shared", 1)
def t_t3(T, n=20):
    H, L, C = T["High"], T["Low"], T["Close"]; Rng = (H - L).where(H > L)
    return (((C - L) - (H - C)) / Rng).tail(n).mean()
@reg("T4_Range_Expansion", "Session", "Shared", -1)
def t_t4(T, n=5, base=60):
    Rng = (T["High"] - T["Low"]) / T["Close"]
    return Rng.tail(n).mean() / Rng.tail(base).mean()
@reg("T6_Shadow_Asymmetry", "Session", "Shared", -1)
def t_t6(T, n=20):
    o = T["Open"].to_numpy(dtype=np.float64, copy=False)
    h = T["High"].to_numpy(dtype=np.float64, copy=False)
    l = T["Low"].to_numpy(dtype=np.float64, copy=False)
    c = T["Close"].to_numpy(dtype=np.float64, copy=False)
    rng = h - l
    valid = rng > 0.0
    body_hi = np.where(o >= c, o, c)
    body_lo = np.where(o <= c, o, c)
    upper = np.where(valid, (h - body_hi) / np.where(valid, rng, 1.0), np.nan)
    lower = np.where(valid, (body_lo - l) / np.where(valid, rng, 1.0), np.nan)
    diff = (upper - lower)[-n:]
    if diff.size == 0 or np.all(np.isnan(diff)):
        return NaN
    return float(np.nanmean(diff))

@reg("T8_Reversal_Freq", "Session", "Shared", -1)
def t_t8(T, n=60):
    S = np.sign(T["Ret_1"].tail(n + 1).to_numpy())
    return float(np.mean(S[1:] != S[:-1]))
@reg("T9_Up_Down_Size", "Session", "Shared", 1)
def t_t9a(T, n=60):
    R = T["Ret_1"].tail(n)
    return R[R > 0].mean() / abs(R[R < 0].mean())
@reg("T9_Skew_60", "Session", "Shared", 1)
def t_t9b(T, n=60): return T["Ret_1"].tail(n).skew()
@reg("T10_Gain_Concentration", "Session", "Shared", -1)
def t_t10(T, n=20):
    R = T["Ret_1"].tail(n); Up = R[R > 0]
    return Up.nlargest(3).sum() / Up.sum()


# ---- W, AC, AD, Z ----
@reg("W1_Vol_Percentile", "Regime", "Shared", -1)
def t_w1a(T, vol=20, n=252):
    V = Vol(T, vol).tail(n)
    return float((V < V.iloc[-1]).mean())
@reg("W1_Bench_Vol_Percentile", "Regime", "Shared", -1, Role="Info")
def t_w1b(T, vol=20, n=252):
    V = T["Bench_Ret_1"].rolling(vol).std().tail(n).dropna()
    if V.empty:
        return NaN
    return float((V < V.iloc[-1]).mean())
@reg("AC3_Roll_Spread", "Liquidity", "ShortTerm", -1, **pen(0.005, 0.02, 10))
def t_ac3(T, n=60):
    D = T["Close"].diff().tail(n); Cov = D.cov(D.shift(1))
    return 2 * np.sqrt(max(-Cov, 0.0)) / T["Close"].iloc[-1]
@reg("AC12_Cost_Share", "Liquidity", "Shared", -1, **pen(0.10, 0.50, 10))
def t_ac12(T, vol=60):
    Target = GetTargetMove(T, vol)
    if not Target > 0:
        return NaN
    return LastValue(T, "Trade_Cost") / Target
@reg("AC12b_Round_Trip_Cost", "Liquidity", "Shared", -1, Role="Info")
def t_ac12b(T): return LastValue(T, "Trade_Cost")
@reg("AC7_Turnover_Ratio", "Liquidity", "ShortTerm", 1)
def t_ac7a(T, n=5, base=252):
    V = T["Volume"]
    return V.tail(n).mean() / V.tail(base).median()
@reg("AC7_Turnover_Persistence", "Liquidity", "ShortTerm", 1)
def t_ac7b(T, n=20, base=252):
    V = T["Volume"]
    return float((V.tail(n) > 1.5 * V.tail(base).median()).mean())
@reg("AC9_Liquidity_Change", "Liquidity", "ShortTerm", 1)
def t_ac9(T, n=20, base=120):
    Dv = T["Close"] * T["Volume"]
    return Dv.tail(n).median() / Dv.tail(base).median()
@reg("AD1_Max_Return_Z_60", "Data", "Shared", -1, **pen(5, 10, 10))
def t_ad1(T, n=60, base=60):
    R = T["Ret_1"]
    return (R / R.rolling(base).std().shift(1)).tail(n).abs().max()
@reg("AD8_Zero_Volume_Share", "Data", "Shared", -1, **pen(0.05, 0.3, 10))
def t_ad8(T, n=60): return float((T["Volume"].tail(n) == 0).mean())
@reg("AD11_Zero_Return_Share", "Data", "Shared", -1, **pen(0.1, 0.4, 10))
def t_ad11(T, n=60): return float((T["Ret_1"].tail(n) == 0).mean())
@reg("Z3_Median_Traded_Value", "Capacity", "Shared", 1, Role="Info")
def t_z3(T, n=60): return (T["Close"] * T["Volume"]).tail(n).median()


def run_all(Table) -> dict:
    """Every test on one table; a test that cannot be computed or raises gives NaN."""
    Out = {}
    for Test in REGISTRY:
        try:
            with np.errstate(all="ignore"):
                V = float(Test["Func"](Table))
        except Exception:
            V = NaN
        Out[Test["ID"]] = V if np.isfinite(V) else NaN
    return Out
