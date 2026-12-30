"""scan_info.py - Info-only tests recorded with every scan snapshot (Delivery 2). They add no points, skip no ticker and change no rank.

Purpose: collect candidate measures now so they can be tuned and tested later (historical as-of regression, Delivery 3). Each value is
stored per snapshot and ticker in scan_info. A value that cannot be computed (too few rows, missing input) is simply not stored.
The formulas follow the old RecoveryScan.py tests of the same idea; they are candidates, not validated rules, and nothing here changes
an indicator formula. History is read from bars (usable rows only: every row code allowed, close not NULL), newest 300 rows per ticker.

Tier 1, from the stored newest row (no extra reading)
  i_rel_mom60        Mom60 minus the benchmark's own newest Mom60 (blank or self benchmark: not stored)
  i_dist_sma200      close / SMA200 - 1
  i_mom20_less_mom120  Mom20 - Mom120
  i_vol_ratio        Vol20 / Vol60
  i_vol_norm_dd      -Drawdown / Vol60 (depth of the fall in units of its own volatility)
  i_range_pos        RangePos (0 = at the 252-day low, 1 = at the high)
Tier 2, from the last rows of closes (the recovery-quality questions)
  i_newlow_count20   closes in the last 20 rows below the lowest close of the 20 rows before each of them
  i_newlow_sev20     largest such fall, as a fraction of that prior low (0 when none)
  i_rows_since_newlow  rows since the last such new-low close (within the last 252 rows; 252 if none)
  i_higher_low10     lowest close of the last 10 rows / lowest close of the 10 rows before - 1
  i_rebound_giveback share of the rise since the 252-row low already given back (needs 252 rows; not stored at the low itself)
  i_sma50_falling10  -(SMA50 now / SMA50 10 rows ago - 1); positive = the 50-day average is falling
Tier 3, liquidity and data trust (last 60 rows)
  i_median_value60   median of close x volume, in the ticker's own currency (GBP for pence lines)
  i_zero_vol_share60 share of rows with volume 0
  i_zero_ret_share60 share of rows with Ret1 exactly 0
  i_max_ret_z60      largest |Ret1| in standard deviations of the 60 rows before each (needs 121 rows)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import dl_validate

HISTORY_ROWS = 300
RANGE_WINDOW = 252
TESTS = (
    ("i_rel_mom60", 1), ("i_dist_sma200", 1), ("i_mom20_less_mom120", 1), ("i_vol_ratio", 1), ("i_vol_norm_dd", 1),
    ("i_range_pos", 1),
    ("i_newlow_count20", 2), ("i_newlow_sev20", 2), ("i_rows_since_newlow", 2), ("i_higher_low10", 2),
    ("i_rebound_giveback", 2), ("i_sma50_falling10", 2),
    ("i_median_value60", 3), ("i_zero_vol_share60", 3), ("i_zero_ret_share60", 3), ("i_max_ret_z60", 3),
)
IDS = tuple(T for T, _ in TESTS)
SHORT = {"i_rel_mom60": "relMom60", "i_dist_sma200": "dSMA200", "i_mom20_less_mom120": "M20-M120", "i_vol_ratio": "volRatio",
         "i_vol_norm_dd": "ddPerVol", "i_range_pos": "rangePos", "i_newlow_count20": "newLows", "i_newlow_sev20": "newLowSev",
         "i_rows_since_newlow": "sinceNewLow", "i_higher_low10": "higherLow", "i_rebound_giveback": "giveback",
         "i_sma50_falling10": "sma50Fall", "i_median_value60": "medValue", "i_zero_vol_share60": "zeroVol",
         "i_zero_ret_share60": "zeroRet", "i_max_ret_z60": "maxRetZ"}


def load_history(Conn, Ticker: str, Rows: int = HISTORY_ROWS, AsOf: str | None = None,
                 ScanMultiplier: int = 3) -> pd.DataFrame:
    """Newest usable daily rows of one ticker, oldest first. Columns: close, volume, Ret1, SMA50."""
    Out = []
    if AsOf is not None:
        Sql = ("SELECT ts, row_codes, close, volume, Ret1, SMA50 FROM bars WHERE ticker=? AND interval='1d' "
               "AND substr(ts, 1, 10) <= ? ORDER BY ts DESC LIMIT ?")
        Params = (Ticker, AsOf[:10], Rows * ScanMultiplier)
    else:
        Sql = ("SELECT ts, row_codes, close, volume, Ret1, SMA50 FROM bars WHERE ticker=? AND interval='1d' "
               "ORDER BY ts DESC LIMIT ?")
        Params = (Ticker, Rows * ScanMultiplier)
    for R in Conn.execute(Sql, Params):
        if dl_validate.is_full_row(R["row_codes"]) and R["close"] is not None:
            Out.append((R["ts"], R["close"], R["volume"], R["Ret1"], R["SMA50"]))
            if len(Out) >= Rows:
                break
    F = pd.DataFrame(Out[::-1], columns=["ts", "close", "volume", "Ret1", "SMA50"])
    for C in ("close", "volume", "Ret1", "SMA50"):
        F[C] = pd.to_numeric(F[C], errors="coerce").astype(float)
    return F


def _ok(V):
    return None if V is None or not math.isfinite(V) else float(V)


def _ratio(A, B):
    return None if A is None or B is None or B == 0 else A / B


def compute(Values: dict, BenchValues: dict | None, Hist: pd.DataFrame | None) -> dict:
    """Values: newest-row values of the ticker (indicators plus the ratio measures of scan_data). Returns id -> float for the
    tests that can be computed."""
    V = Values
    Out = {}
    if BenchValues and V.get("Mom60") is not None and BenchValues.get("Mom60") is not None:
        Out["i_rel_mom60"] = V["Mom60"] - BenchValues["Mom60"]
    Out["i_dist_sma200"] = V.get("C_SMA200")
    if V.get("Mom20") is not None and V.get("Mom120") is not None:
        Out["i_mom20_less_mom120"] = V["Mom20"] - V["Mom120"]
    Out["i_vol_ratio"] = _ratio(V.get("Vol20"), V.get("Vol60"))
    Out["i_vol_norm_dd"] = _ratio(None if V.get("Drawdown") is None else -V["Drawdown"], V.get("Vol60"))
    Out["i_range_pos"] = V.get("RangePos")
    if Hist is not None and len(Hist):
        C, N = Hist["close"], len(Hist)
        if N >= 40:
            Prior = C.rolling(20).min().shift(1)
            Out["i_newlow_count20"] = float((C < Prior).tail(20).sum())
            Out["i_newlow_sev20"] = float(((Prior - C) / Prior).tail(20).clip(lower=0).max())
        if N >= 21:
            Prior = C.rolling(20).min().shift(1)
            Flag = (C < Prior).tail(RANGE_WINDOW).to_numpy()
            Out["i_rows_since_newlow"] = float(len(Flag)) if not Flag.any() else float(len(Flag) - 1 - np.flatnonzero(Flag)[-1])
        if N >= 20:
            Out["i_higher_low10"] = float(C.tail(10).min() / C.iloc[-20:-10].min() - 1)
        if N >= RANGE_WINDOW:
            T = C.tail(RANGE_WINDOW).to_numpy()
            if np.isfinite(T).all():
                Pos = len(T) - 1 - int(np.argmin(T[::-1]))
                K = len(T) - 1 - Pos
                if K > 0:
                    Peak, Trough = T[Pos:].max(), T[Pos]
                    if Peak > Trough:
                        Out["i_rebound_giveback"] = float((Peak - T[-1]) / (Peak - Trough))
        S = Hist["SMA50"]
        if N >= 11 and pd.notna(S.iloc[-1]) and pd.notna(S.iloc[-11]) and S.iloc[-11] != 0:
            Out["i_sma50_falling10"] = float(-(S.iloc[-1] / S.iloc[-11] - 1))
        if N >= 30:
            T60 = Hist.tail(60)
            Val = (T60["close"] * T60["volume"]).dropna()
            if len(Val) >= 30:
                Out["i_median_value60"] = float(Val.median())
            Vol = T60["volume"].dropna()
            if len(Vol) >= 30:
                Out["i_zero_vol_share60"] = float((Vol == 0).mean())
            Ret = T60["Ret1"].dropna()
            if len(Ret) >= 30:
                Out["i_zero_ret_share60"] = float((Ret == 0).mean())
        if N >= 121:
            R = Hist["Ret1"]
            Sd = R.rolling(60).std().shift(1)
            Valid = Sd.notna() & (Sd > 0)
            if Valid.tail(60).any():
                Z = (R[Valid] / Sd[Valid]).tail(60).abs().max()
                Out["i_max_ret_z60"] = Z
    return {K: _ok(Val) for K, Val in Out.items() if Val is not None and _ok(Val) is not None}
