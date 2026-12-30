"""scan_guard.py - report-only pre-scan guard for bad recent bars.

Looks at the last SESSIONS sessions of each market group (the same dates scan_data.collect uses) and counts bars whose row codes show a problem:
  unusable  a code outside dl_validate.ALLOWED_FLAGS (INVALID_OHLC, NO_DOWNLOAD, REPAIR_FAILED, BAD_TICK, ...): the bar is left out of the
            indicators, which leaves a gap in the history
  suspect   a usable bar that carries DAILY_15M_RANGE: it is scored, but its daily range disagrees with its own 15m bars
  excluded  MANUAL_EXCLUDED: left out on purpose by hand
Weekend and no-trading placeholders are ignored. It only reads and prints: no ticker is skipped, no score or rank changes, nothing is stored.
"""
from __future__ import annotations

import dl_validate
import scan_data

SESSIONS = 5
BENIGN = {"NO_TRADING", "WEEKEND"}
SUSPECT = {"DAILY_15M_RANGE"}
KINDS = ("unusable", "suspect", "excluded")


def _codes(Value) -> list:
    return [C.strip() for C in str(Value or "").split(";") if C.strip()]


def classify(RowCodes):
    """Kind of problem a row's codes show (unusable / suspect / excluded), or None."""
    Codes = set(_codes(RowCodes))
    if not Codes or Codes <= BENIGN:
        return None
    if "MANUAL_EXCLUDED" in Codes:
        return "excluded"
    if not dl_validate.is_full_row(str(RowCodes)):
        return "unusable"
    if Codes & SUSPECT:
        return "suspect"
    return None


def recent_bad_bars(Conn, Data: dict, Limit: str, Sessions: int = SESSIONS) -> dict:
    """{ticker: [(date, kind, row_codes)]} for the last Sessions sessions of each group. Limit = exclusive upper date, as in scan.run_scan."""
    Dates = {G: set(D[-Sessions:]) for G, D in Data.get("group_dates", {}).items() if D}
    if not Dates:
        return {}
    Status = {I["ticker"]: I["status"] for I in Data["info"]}
    Low = min(min(D) for D in Dates.values())
    Out: dict = {}
    for T, Ts, Rc in Conn.execute("SELECT ticker, ts, row_codes FROM bars WHERE interval='1d' AND ts>=? AND ts<? "
                                  "AND row_codes IS NOT NULL AND row_codes<>''", (Low, Limit)):
        Day = str(Ts)[:10]
        if Status.get(T) == "excluded" or Day not in Dates.get(scan_data.group_of(T), ()):
            continue
        Kind = classify(Rc)
        if Kind:
            Out.setdefault(T, []).append((Day, Kind, Rc))
    return Out


def report(Found: dict, Log=print, Top: int = 15) -> None:
    Head = f"Data guard (last {SESSIONS} sessions per market, report only: nothing is skipped or re-scored)"
    if not Found:
        Log(f"{Head}: no unusable, suspect or excluded bars.")
        return
    Count = {K: 0 for K in KINDS}
    Tick = {K: set() for K in KINDS}
    for T, L in Found.items():
        for _, K, _ in L:
            Count[K] += 1
            Tick[K].add(T)
    Log(f"{Head}: " + "; ".join(f"{Count[K]} {K} bars in {len(Tick[K])} tickers" for K in KINDS if Count[K]))
    Log("  unusable = left out of the indicators (a gap); suspect = scored, but its 15m bars disagree; excluded = left out by hand")
    Rank = {K: I for I, K in enumerate(KINDS)}
    Order = sorted(Found, key=lambda T: (min(Rank[K] for _, K, _ in Found[T]), T))
    for T in Order[:Top]:
        Log(f"  {T}: " + "; ".join(f"{D} {K} [{Rc}]" for D, K, Rc in sorted(Found[T])[:3]))
    if len(Order) > Top:
        Log(f"  ... and {len(Order) - Top} more tickers")
