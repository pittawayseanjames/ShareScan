"""dl_indicators.py - FinScan indicator catalogue (Delivery 1, Step 1).

DEFINITIONS ONLY. No indicator is calculated here and nothing in the downloader imports this module.
The 16 indicators with status "existing" are copied unchanged from dl_calc.py (the authoritative
baseline). The 14 with status "proposed" were added later. "tuning" (BenchOpen, Support) and "market" (MarketAvg)
are for tuning only; no score reads them. MarketAvg is worked out over all tickers of a day, the others per ticker.

Conventions that apply to every indicator are in CONVENTIONS. Each Indicator row states its SQLite
column, formula, source columns, lookback, minimum history, missing-data behaviour, whether it is
rolling or recursive, and how far a historical change reaches (dirty_rule, used by Step 5).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

CATALOGUE_VERSION = 1

CONVENTIONS = {
    "interval": "Daily bars ('1d') only. 15m rows get no indicators.",
    "series": ("Calculated on the usable series: rows where every row code is in "
               "dl_validate.ALLOWED_FLAGS (is_full_row) and unified close is not NULL. Quarantined, "
               "invalid, placeholder (NO_DOWNLOAD/NO_TRADING), WEEKEND, MANUAL_EXCLUDED and other "
               "blocking rows are removed BEFORE any window is applied."),
    "session": ("A 'session' is one row of the usable series. Missing or excluded days are skipped, not "
                "interpolated or zero-filled, so a 252-session window can span more than a calendar year "
                "when sessions are missing. shift(k) and diff() are in usable rows."),
    "date_key": ("Date = first 10 characters of ts. Duplicate dates keep the last row. Output is stored on "
                 "the bars row with the same (ticker, interval, ts); rows outside the usable series keep "
                 "NULL indicators."),
    "price_columns": ("Unified (GBp/100 already applied) unadjusted open/high/low/close/volume columns of "
                      "bars. adj_close is never used."),
    "nulls": "NaN, inf or an undefined ratio is stored as SQL NULL. Never 0 and never a forward fill.",
    "storage": "Every indicator column is REAL, added to bars by additive migration (Step 2).",
    "stdev": ("pandas rolling std, ddof=1 (sample), is used by Ret1-based volatility (existing). "
              "Bollinger uses ddof=0 (population) as published. Each indicator states its own."),
    "ewm_seed": ("Recursive smoothing uses pandas ewm(adjust=False) seeded with the FIRST available value "
                 "(not an SMA seed), exactly as the existing ATR14. A value is NULL until min_periods "
                 "observations exist. Results depend on all earlier rows."),
    "min_history": "Number of usable-series rows (1-based) needed before the first non-NULL value.",
    "window_includes_current": "All rolling windows include the current session unless stated otherwise.",
    "annualisation": "252 sessions per year (dl_calc.DAYS_PER_YEAR).",
    "benchmark": ("Benchmark ticker comes from tickers.benchmark; a ticker whose category is 'Benchmark' "
                  "benchmarks itself. No CSV file is read."),
}


@dataclass(frozen=True)
class Indicator:
    column: str
    group: str
    status: str        # "existing", "proposed", "tuning" or "market" (see the top of this file)
    formula: str
    sources: tuple
    lookback: int      # rows of history in the window (1 = current row only)
    min_history: int   # usable rows before first non-NULL value
    method: str        # "point", "rolling" or "recursive"
    missing: str       # behaviour with missing/undefined inputs
    dirty_rule: str    # "window" (rows ts..ts+lookback-1 affected) or "forward" (every later row)
    depends_on: tuple = ()
    params: tuple = ()  # (name, value) pairs
    note: str = ""


def _i(column, group, status, formula, sources, lookback, min_history, method, missing,
       dirty_rule, depends_on=(), params=(), note=""):
    return Indicator(column, group, status, formula, tuple(sources), lookback, min_history, method,
                     missing, dirty_rule, tuple(depends_on), tuple(params), note)


E, P, T, M = "existing", "proposed", "tuning", "market"
NEED = "NULL while the window has fewer than the required valid values"

INDICATORS = (
    _i("Ret1", "return", E, "Close / previous usable Close - 1 (pct_change, fill_method=None)",
       ["close"], 2, 2, "point", "NULL on first row; never filled across missing sessions", "window",
       note="Previous row means previous USABLE row."),
    _i("BenchClose", "benchmark", E,
       "Benchmark unified Close on the same date; else the latest earlier benchmark Close within 5 calendar days "
       "(merge_asof backward). Benchmark-category tickers use their own Close.",
       ["close", "benchmark close"], 1, 1, "point",
       "NULL when no benchmark is defined, it has no data, or the match is older than 5 days", "window",
       params=[("tolerance_days", 5)], note="Depends on the benchmark ticker's rows as well as its own."),
    _i("Beta252", "benchmark", E,
       "cov(Ret1, BenchRet) / var(BenchRet), rolling 252 rows, min_periods 126; BenchRet = pct_change of BenchClose; "
       "sample (ddof=1) covariance and variance",
       ["close", "benchmark close"], 252, 127, "rolling",
       "Pairs with a missing return are skipped; NULL below 126 valid pairs or zero benchmark variance", "window",
       ["Ret1", "BenchClose"], [("window", 252), ("min_periods", 126)]),
    _i("SMA50", "trend", E, "mean(Close, 50)", ["close"], 50, 50, "rolling", NEED, "window",
       params=[("window", 50)]),
    _i("SMA200", "trend", E, "mean(Close, 200)", ["close"], 200, 200, "rolling", NEED, "window",
       params=[("window", 200)]),
    _i("Mom20", "momentum", E, "Close / Close[20 usable rows earlier] - 1", ["close"], 21, 21, "point",
       NEED, "window", params=[("lag", 20)]),
    _i("Mom60", "momentum", E, "Close / Close[60 usable rows earlier] - 1", ["close"], 61, 61, "point",
       NEED, "window", params=[("lag", 60)]),
    _i("Mom120", "momentum", E, "Close / Close[120 usable rows earlier] - 1", ["close"], 121, 121, "point",
       NEED, "window", params=[("lag", 120)]),
    _i("Vol20", "volatility", E, "std(Ret1, 20 rows, ddof=1) * sqrt(252)", ["close"], 21, 21, "rolling",
       "Needs 20 valid returns; NULL otherwise", "window", ["Ret1"], [("window", 20)]),
    _i("Vol60", "volatility", E, "std(Ret1, 60 rows, ddof=1) * sqrt(252)", ["close"], 61, 61, "rolling",
       "Needs 60 valid returns; NULL otherwise", "window", ["Ret1"], [("window", 60)]),
    _i("ATR14", "volatility", E,
       "Wilder smoothing of TR: ewm(alpha=1/14, adjust=False, min_periods=14); "
       "TR = max(High-Low, |High-prevClose|, |Low-prevClose|); on the first row TR = High-Low",
       ["high", "low", "close"], 0, 14, "recursive", "NULL until 14 TR values; missing High/Low gives NULL TR",
       "forward", params=[("period", 14)], note="Seeded with the first TR, not an SMA of the first 14."),
    _i("HighRange", "range", E, "max(Close, 252) including the current session. Based on Close, not High.",
       ["close"], 252, 252, "rolling", NEED, "window", params=[("window", 252)]),
    _i("LowRange", "range", E, "min(Close, 252) including the current session. Based on Close, not Low.",
       ["close"], 252, 252, "rolling", NEED, "window", params=[("window", 252)]),
    _i("Drawdown", "range", E, "Close / HighRange - 1 (zero or negative)", ["close"], 252, 252, "point",
       "NULL when HighRange is NULL", "window", ["HighRange"]),
    _i("RangePos", "range", E, "(Close - LowRange) / (HighRange - LowRange); 0 = at low, 1 = at high",
       ["close"], 252, 252, "point", "NULL when HighRange equals LowRange (flat range) or either is NULL",
       "window", ["HighRange", "LowRange"]),
    _i("LowKnife20", "range", E, "min(Close, 20) including the current session", ["close"], 20, 20, "rolling",
       NEED, "window", params=[("window", 20)]),
    # ------------------------------------------------------------------ proposed
    _i("RSI14", "momentum", P,
       "100 - 100/(1+RS); RS = AvgGain/AvgLoss; gain = max(diff(Close),0), loss = max(-diff(Close),0); "
       "AvgGain/AvgLoss = ewm(alpha=1/14, adjust=False, min_periods=14) (Wilder)",
       ["close"], 0, 15, "recursive",
       "AvgLoss=0 and AvgGain>0 gives 100; both zero gives NULL; NULL until 14 diffs", "forward",
       params=[("period", 14)], note="Same seeding convention as ATR14; differs slightly from the textbook SMA seed."),
    _i("BBMid20", "bollinger", P, "mean(Close, 20)", ["close"], 20, 20, "rolling", NEED, "window",
       params=[("window", 20), ("k", 2)]),
    _i("BBUpper20", "bollinger", P, "BBMid20 + 2 * std(Close, 20, ddof=0)", ["close"], 20, 20, "rolling", NEED,
       "window", ["BBMid20"], [("window", 20), ("k", 2), ("ddof", 0)],
       note="Population standard deviation, as published by Bollinger."),
    _i("BBLower20", "bollinger", P, "BBMid20 - 2 * std(Close, 20, ddof=0)", ["close"], 20, 20, "rolling", NEED,
       "window", ["BBMid20"], [("window", 20), ("k", 2), ("ddof", 0)]),
    _i("BBPctB20", "bollinger", P, "(Close - BBLower20) / (BBUpper20 - BBLower20)", ["close"], 20, 20, "point",
       "NULL when the band width is zero or any band is NULL", "window", ["BBUpper20", "BBLower20"]),
    _i("BBWidth20", "bollinger", P, "(BBUpper20 - BBLower20) / BBMid20", ["close"], 20, 20, "point",
       "NULL when BBMid20 is zero or any band is NULL", "window", ["BBUpper20", "BBLower20", "BBMid20"]),
    _i("PlusDI14", "trend", P,
       "100 * W(+DM) / W(TR), W = ewm(alpha=1/14, adjust=False, min_periods=14); up = High - prevHigh, "
       "down = prevLow - Low; +DM = up if up>down and up>0 else 0; TR as ATR14 but undefined on row 1",
       ["high", "low", "close"], 0, 15, "recursive", "NULL until 14 observations; W(TR)=0 gives NULL", "forward",
       params=[("period", 14)], note="Row 1 has no previous bar, so +DM, -DM and TR start on row 2; ATR14 is not reused."),
    _i("MinusDI14", "trend", P,
       "100 * W(-DM) / W(TR); -DM = down if down>up and down>0 else 0", ["high", "low", "close"], 0, 15,
       "recursive", "NULL until 14 observations; W(TR)=0 gives NULL", "forward", params=[("period", 14)]),
    _i("ADX14", "trend", P,
       "W(DX), DX = 100 * |PlusDI14 - MinusDI14| / (PlusDI14 + MinusDI14), same ewm(alpha=1/14, adjust=False, "
       "min_periods=14)", ["high", "low", "close"], 0, 28, "recursive",
       "DX is NULL when both DI are zero; NULL until 14 DX values", "forward", ["PlusDI14", "MinusDI14"],
       [("period", 14)]),
    _i("MACD", "momentum", P,
       "EMA12(Close) - EMA26(Close); EMA(span n) = ewm(span=n, adjust=False, min_periods=n), seeded with the first Close",
       ["close"], 0, 26, "recursive", "NULL until 26 rows", "forward", params=[("fast", 12), ("slow", 26)]),
    _i("MACDSignal", "momentum", P, "ewm(span=9, adjust=False, min_periods=9) of MACD (seeded with first valid MACD)",
       ["close"], 0, 34, "recursive", "NULL until 9 valid MACD values", "forward", ["MACD"], [("signal", 9)]),
    _i("MACDHist", "momentum", P, "MACD - MACDSignal", ["close"], 0, 34, "point", "NULL when either is NULL",
       "forward", ["MACD", "MACDSignal"]),
    _i("VolRatio20", "volume", P, "Volume / mean(Volume, 20), the 20 rows including the current session",
       ["volume"], 20, 20, "rolling",
       "NULL if the mean is zero or the window has a NULL volume; ZERO_VOLUME rows count as volume 0", "window",
       params=[("window", 20)]),
    _i("MoveSev20", "volatility", P,
       "Ret1 / s, s = std(Ret1, 20 rows, ddof=1) of the PREVIOUS 20 returns, excluding today (= Vol20 of the prior "
       "row / sqrt(252)). Signed; not annualised.", ["close"], 21, 22, "rolling",
       "NULL when s is NULL or zero", "window", ["Ret1"], [("window", 20)],
       note="Prior-day sigma so a large move does not inflate its own denominator."),
    # ------------------------------------------------------------------ for tuning only
    _i("BenchOpen", "benchmark", T, "Benchmark unified Open on exactly the same date. Benchmark-category tickers use their own Open.",
       ["benchmark open"], 1, 1, "point", "NULL when the benchmark has no usable row that day; never taken from another day", "window",
       note="Depends on the benchmark ticker's rows."),
    _i("Support", "range", T, "min(Close) of the last 20 usable rows, leaving out the newest 2 (today and the row before): 18 closes",
       ["close"], 20, 20, "rolling", NEED, "window", params=[("window", 20), ("skip_newest", 2)]),
    _i("MarketAvg", "market", M,
       "Mean of that day's Ret1, each limited to +/-0.25, over the ticker's own category in its market (London or US) when at least 50 of "
       "them have a usable row and a Ret1 that day; else over all shares of that market (Stock and Investment Trust) when at least 50; else NULL",
       ["close of every ticker"], 1, 1, "point",
       "NULL below 50 tickers and on rows outside the usable series. Blank and Benchmark categories always use the market's shares; "
       "excluded tickers are not counted", "window", ["Ret1"], [("limit", 0.25), ("min_tickers", 50)],
       note="A daily move, not a running index: a corrected price only changes the days whose Ret1 changes."),
)

BY_COLUMN = {I.column: I for I in INDICATORS}
EXISTING_COLUMNS = tuple(I.column for I in INDICATORS if I.status == "existing")
PROPOSED_COLUMNS = tuple(I.column for I in INDICATORS if I.status == "proposed")
TUNING_COLUMNS = tuple(I.column for I in INDICATORS if I.status == "tuning")
MARKET_COLUMNS = tuple(I.column for I in INDICATORS if I.status == "market")
ALL_COLUMNS = tuple(I.column for I in INDICATORS)


def catalogue_hash() -> str:
    """Short stable hash of every definition; a candidate calc_version for Step 2/5."""
    Text = repr((CATALOGUE_VERSION, INDICATORS))
    return hashlib.md5(Text.encode()).hexdigest()[:8]


def problems() -> list[str]:
    """Structural self-check of the catalogue. Empty list = consistent."""
    Out: list[str] = []
    Seen: set[str] = set()
    for I in INDICATORS:
        Key = I.column.lower()
        if Key in Seen:
            Out.append(f"duplicate column {I.column}")
        Seen.add(Key)
        if I.method not in ("point", "rolling", "recursive"):
            Out.append(f"{I.column}: bad method {I.method}")
        if I.dirty_rule not in ("window", "forward"):
            Out.append(f"{I.column}: bad dirty_rule {I.dirty_rule}")
        if I.method == "recursive" and I.dirty_rule != "forward":
            Out.append(f"{I.column}: recursive indicators must be dirty_rule 'forward'")
        if I.min_history < 1:
            Out.append(f"{I.column}: min_history < 1")
        for D in I.depends_on:
            if D not in BY_COLUMN and D != "":
                Out.append(f"{I.column}: unknown dependency {D}")
        if not (I.formula and I.sources and I.missing):
            Out.append(f"{I.column}: incomplete definition")
    return Out
