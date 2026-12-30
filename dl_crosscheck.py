"""dl_crosscheck.py - daily close against that day's 15m range, and a date-wide fault check. FLAG ONLY.

DAILY_15M_RANGE: a daily close more than d15_tolerance outside the range (lowest low .. highest high) of that
day's traded 15m bars (volume > 0), when at least d15_min_bars traded bars exist. The code is in ALLOWED_FLAGS: the
row stays usable and nothing is repaired or written to prices. It is cleared again when the check passes.
Tickers in d15_skip_tickers are never checked ("IP" = always; "IP<2026-12-07" = only dates before that day are skipped).

Date-wide fault: for each date, the share of checkable tickers flagged. A date is a fault when at least
d15_date_fault_min_tickers are flagged and the share is above the d15_date_fault_percentile of the OTHER dates' shares
(with fewer than 5 other dates only the ticker count is used).

  python dl_crosscheck.py [--db datalayer.sqlite] [--since 2026-11-25]            per-date table (read only)
  python dl_crosscheck.py --date 2026-12-21 [--min-pct 1.0]                          the flagged tickers of one date
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import dl_db
from dl_validate import LOCKED, join_codes, split_codes

CODE = "DAILY_15M_RANGE"
ZERO_CODE = "ZERO_VOL_15M"  # daily volume 0 although at least d15_min_bars 15m bars traded that day (flag only, in ALLOWED_FLAGS)
DEFAULTS = {"d15_enabled": "1", "d15_tolerance": "0.025", "d15_min_bars": "8", "d15_skip_tickers": "IP",
            "d15_lookback_days": "5", "d15_date_fault_min_tickers": "8", "d15_date_fault_percentile": "0.95"}
MIN_HISTORY = 5


def _get(S, K: str) -> str:
    return str(S.d.get(K, DEFAULTS[K]))


def skip_map(S) -> dict[str, str]:
    """{TICKER: first date that is NOT skipped ('' = every date is skipped)}."""
    Out: dict[str, str] = {}
    for Item in _get(S, "d15_skip_tickers").split(","):
        Name, _, Until = Item.strip().partition("<")
        if Name.strip():
            Out[Name.strip().upper()] = Until.strip()
    return Out


def is_skipped(Ticker: str, Date: str, Map: dict[str, str]) -> bool:
    if Ticker.upper() not in Map:
        return False
    Until = Map[Ticker.upper()]
    return not Until or Date < Until


def day_ranges(Intra: pd.DataFrame) -> pd.DataFrame:
    """Per date: traded 15m bar count, lowest low, highest high. Only bars with volume > 0 and a full price."""
    if Intra is None or Intra.empty:
        return pd.DataFrame(columns=["n", "lo", "hi"])
    V = pd.to_numeric(Intra["volume"], errors="coerce")
    Lo, Hi, Cl = (pd.to_numeric(Intra[X], errors="coerce") for X in ("low", "high", "close"))
    Ok = (V > 0) & Lo.notna() & Hi.notna() & Cl.notna()
    F = pd.DataFrame({"d": [str(I)[:10] for I in Intra.index], "lo": Lo.to_numpy(), "hi": Hi.to_numpy(), "ok": Ok.to_numpy()})
    G = F[F["ok"]].groupby("d").agg(n=("lo", "size"), lo=("lo", "min"), hi=("hi", "max"))
    return G


def compare(Close: pd.Series, Ranges: pd.DataFrame, Tol: float, MinBars: int) -> pd.DataFrame:
    """Close indexed by date (YYYY-MM-DD). Rows: n, lo, hi, pct (signed % beyond the range, 0 inside), checkable, flag."""
    R = Ranges.reindex(Close.index)
    C = pd.to_numeric(Close, errors="coerce").astype(float)
    Check = R["n"].fillna(0).ge(MinBars) & C.notna() & (C > 0)
    Over, Under = C / R["hi"] - 1.0, C / R["lo"] - 1.0
    Pct = pd.Series(np.where(Over > 0, Over, np.where(Under < 0, Under, 0.0)), index=Close.index) * 100.0
    Flag = Check & ((C > R["hi"] * (1.0 + Tol)) | (C < R["lo"] * (1.0 - Tol)))
    return pd.DataFrame({"close": C, "n": R["n"].fillna(0).astype(int), "lo": R["lo"], "hi": R["hi"], "pct": Pct.where(Check),
                         "checkable": Check, "flag": Flag})


def crosscheck_pass(Daily: pd.DataFrame, Intra: pd.DataFrame, Ticker: str, S, From: str | None = None, Note=None) -> pd.DataFrame:
    """Set or clear DAILY_15M_RANGE on daily rows whose date has enough traded 15m bars. Nothing else changes."""
    if Daily is None or Daily.empty or _get(S, "d15_enabled") != "1":
        return Daily
    Ranges = day_ranges(Intra)
    if Ranges.empty:
        return Daily
    Tol, MinBars = float(_get(S, "d15_tolerance")), int(float(_get(S, "d15_min_bars")))
    Scope = Ranges.index[Ranges["n"] >= MinBars]
    if From is not None:  # re-check the changed rows and the last few days (late 15m bars)
        Back = (pd.Timestamp(Ranges.index.max()) - pd.Timedelta(days=int(float(_get(S, "d15_lookback_days"))))).strftime("%Y-%m-%d")
        Scope = Scope[Scope >= min(str(From)[:10], Back)]
    Map = skip_map(S)
    Days = pd.Series([str(I)[:10] for I in Daily.index], index=Daily.index)
    Pos = np.flatnonzero(Days.isin(Scope).to_numpy() & Daily["close"].notna().to_numpy())
    if not len(Pos):
        return Daily
    Rows = Daily.iloc[Pos]
    Res = compare(pd.Series(Rows["close"].to_numpy(), index=Days.iloc[Pos].to_numpy()), Ranges, Tol, MinBars)
    Codes = Daily["row_codes"].tolist()
    Vols = pd.to_numeric(Daily["volume"], errors="coerce").to_numpy()
    Changed = False
    for K, P in enumerate(Pos):
        Day, Cs = Days.iloc[P], split_codes(Codes[P])
        if any(X in LOCKED for X in Cs) or is_skipped(Ticker, Day, Map):
            continue
        Want = {CODE: bool(Res["flag"].iloc[K]), ZERO_CODE: bool(Vols[P] == 0 and Res["n"].iloc[K] >= MinBars)}
        New = [X for X in Cs if X not in Want] + [C for C, W in Want.items() if W]
        if sorted(New) == sorted(Cs):
            continue
        Codes[P] = join_codes(New)
        Changed = True
        if Want[CODE] and CODE not in Cs and Note:
            R = Res.iloc[K]
            Note(CODE, f"{Daily.index[P]} close {R['close']:g} is {R['pct']:+.1f}% outside the 15m range {R['lo']:g}..{R['hi']:g} ({int(R['n'])} traded bars)")
        if Want[ZERO_CODE] and ZERO_CODE not in Cs and Note:
            Note(ZERO_CODE, f"{Daily.index[P]} daily volume 0 but {int(Res['n'].iloc[K])} traded 15m bars")
    if not Changed:
        return Daily
    W = Daily.copy()
    W["row_codes"] = Codes
    return W


# ------------------------------------------------------------------ whole database, read only
def scan_dates(Conn, S, Since: str = "") -> pd.DataFrame:
    """One row per ticker and date that can be checked: close, 15m range, pct beyond it, flag."""
    Tol, MinBars = float(_get(S, "d15_tolerance")), int(float(_get(S, "d15_min_bars")))
    D = pd.read_sql_query("SELECT ticker, substr(ts,1,10) AS d, close, row_codes FROM bars WHERE interval='1d' AND close IS NOT NULL AND substr(ts,1,10) >= ?", Conn, params=[Since])
    I = pd.read_sql_query("SELECT ticker, substr(ts,1,10) AS d, COUNT(*) AS n, MIN(low) AS lo, MAX(high) AS hi FROM bars "
                          "WHERE interval='15m' AND volume > 0 AND high IS NOT NULL AND low IS NOT NULL AND close IS NOT NULL AND substr(ts,1,10) >= ? "
                          "GROUP BY ticker, substr(ts,1,10)", Conn, params=[Since])
    M = D.merge(I, on=["ticker", "d"], how="inner")
    if M.empty:
        return M.assign(pct=[], flag=[])
    Map = skip_map(S)
    Keep = np.array([not is_skipped(T, Dt, Map) for T, Dt in zip(M["ticker"], M["d"])], dtype=bool)
    M = M[Keep & (M["n"] >= MinBars).to_numpy()].copy()
    Over, Under = M["close"] / M["hi"] - 1.0, M["close"] / M["lo"] - 1.0
    M["pct"] = np.where(Over > 0, Over, np.where(Under < 0, Under, 0.0)) * 100.0
    M["flag"] = (M["close"] > M["hi"] * (1.0 + Tol)) | (M["close"] < M["lo"] * (1.0 - Tol))
    return M


def date_fault(Scan: pd.DataFrame, S) -> pd.DataFrame:
    """Per date: checked, flagged, share, threshold (percentile of the other dates), fault."""
    MinT, Pc = int(float(_get(S, "d15_date_fault_min_tickers"))), float(_get(S, "d15_date_fault_percentile"))
    if Scan.empty:
        return pd.DataFrame(columns=["checked", "flagged", "share", "threshold", "fault"])
    G = Scan.groupby("d").agg(checked=("flag", "size"), flagged=("flag", "sum"))
    G["share"] = G["flagged"] / G["checked"]
    Base = G[G["checked"] >= MinT]
    Thr, Fault = [], []
    for Day, R in G.iterrows():
        Others = Base["share"].drop(index=Day, errors="ignore")
        T = float(np.quantile(Others, Pc)) if len(Others) >= MIN_HISTORY else float("nan")
        Thr.append(T)
        Fault.append(bool(R["flagged"] >= MinT and (np.isnan(T) or R["share"] > T)))
    G["threshold"], G["fault"] = Thr, Fault
    return G.sort_index()


def load_settings_ro(Conn):
    from dl_db import Settings
    return Settings({R[0]: R[1] for R in Conn.execute("SELECT name, value FROM settings")})


def main(Argv=None) -> int:
    A = HelpParser(description="Daily close vs 15m range, per date (read only).", examples="""\
  python dl_crosscheck.py --since 2026-01-01
  python dl_crosscheck.py --date 2026-12-24
  python dl_crosscheck.py --date 2026-12-24 --min-pct 5
""")
    A.add_argument("--root", default=str(Path(__file__).resolve().parent))
    A.add_argument("--db", default=dl_db.DB_NAME)
    A.add_argument("--since", default="", help="first date YYYY-MM-DD (default: all 15m history)")
    A.add_argument("--date", default="", help="list the flagged tickers of this date")
    A.add_argument("--min-pct", type=float, default=0.0, help="--date: only rows at least this many percent outside the range")
    Args = A.parse_args(Argv)
    Db = Path(Args.root) / Args.db
    if not Db.is_file():
        print(f"Database not found: {Db}")
        return 1
    Conn = sqlite3.connect(f"file:{Db.resolve().as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        S = load_settings_ro(Conn)
        Scan = scan_dates(Conn, S, Args.since)
        if Args.date:
            R = Scan[(Scan["d"] == Args.date) & Scan["flag"] & (Scan["pct"].abs() >= Args.min_pct)].sort_values("pct", ascending=False)
            for _, X in R.iterrows():
                print(f"{X['ticker']:10} close {X['close']:.4f}  15m {X['lo']:.4f}..{X['hi']:.4f}  {X['pct']:+6.1f}%  bars {int(X['n']):3}  {X['row_codes'] or '-'}")
            print(f"{len(R)} flagged of {int((Scan['d'] == Args.date).sum())} checkable on {Args.date}")
            return 0
        G = date_fault(Scan, S)
        print("date        checked flagged  share  threshold  fault")
        for Day, X in G.iterrows():
            print(f"{Day}  {int(X['checked']):7} {int(X['flagged']):7} {X['share']*100:5.1f}%  {('%.1f%%' % (X['threshold']*100)) if not np.isnan(X['threshold']) else '   n/a':>8}  {'FAULT' if X['fault'] else ''}")
        return 0
    finally:
        Conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
