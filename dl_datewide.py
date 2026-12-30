"""dl_datewide.py - Rule 4: London (.L) date-wide price check. READ ONLY, REPORT ONLY (no row code is set).

Per date, over the .L tickers that have a daily close and a previous daily close:
  median absolute move across those tickers   (a quiet market has a small median; a real market-wide move is excluded when it is >= --median)
  movers = tickers whose absolute move is at least --move (default 10%)
  same-direction share of the movers
A date is a candidate when the median is below --median (1.0%) and at least --share (80%) of the movers go the same way:
  strong tier  at least --strong (10) movers      review tier  at least --review (5) movers
Confirmed fault dates are added by hand to the setting fault_dates (dl_validate.fault_days); only then are rows excluded.

  python dl_datewide.py [--db datalayer.sqlite] [--since 2018-01-01] [--csv _rule4_report.csv]
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import dl_db
from dl_validate import BASELINE_SKIP, split_codes

SKIP_CODES = set(BASELINE_SKIP) | {"UNIT_ERROR", "NO_DOWNLOAD", "INVALID_OHLC", "NO_TRADING", "WEEKEND"}


def daily_moves(Df: pd.DataFrame) -> pd.DataFrame:
    """Df columns ticker, ts, close, row_codes -> ticker, d, ret (close / previous usable close - 1)."""
    D = Df.copy()
    D["close"] = pd.to_numeric(D["close"], errors="coerce")
    Ok = D["close"].notna() & (D["close"] > 0) & ~pd.Series([bool(SKIP_CODES & set(split_codes(C))) for C in D["row_codes"]], index=D.index)
    D = D[Ok].sort_values(["ticker", "ts"])
    D["d"] = D["ts"].astype(str).str[:10]
    D["ret"] = D.groupby("ticker")["close"].pct_change()
    return D.dropna(subset=["ret"])[["ticker", "d", "ret"]]


def date_table(Moves: pd.DataFrame, Move=0.10, MedianMax=0.010, Share=0.80, Strong=10, Review=5) -> pd.DataFrame:
    """One row per date: tickers, median_abs, movers, up, down, share, tier ('strong', 'review' or '')."""
    Rows = []
    for Day, G in Moves.groupby("d"):
        R = G["ret"].to_numpy()
        Big = R[np.abs(R) >= Move]
        Up, Down = int((Big > 0).sum()), int((Big < 0).sum())
        N = Up + Down
        Sh = max(Up, Down) / N if N else 0.0
        Med = float(np.median(np.abs(R)))
        Tier = ""
        if Med < MedianMax and Sh >= Share:
            Tier = "strong" if N >= Strong else "review" if N >= Review else ""
        Rows.append({"d": Day, "tickers": len(R), "median_abs_pct": round(Med * 100, 3), "movers": N, "up": Up, "down": Down, "share": round(Sh, 3), "tier": Tier})
    return pd.DataFrame(Rows, columns=["d", "tickers", "median_abs_pct", "movers", "up", "down", "share", "tier"])


def show_date(Raw: pd.DataFrame, Day: str, Move: float) -> int:
    M = daily_moves(Raw)
    G = M[M["d"] == Day]
    Skipped = Raw[Raw["ts"].astype(str).str[:10] == Day]
    Skipped = Skipped[[bool(SKIP_CODES & set(split_codes(C))) for C in Skipped["row_codes"]]]
    if G.empty:
        print(f"{Day}: no usable .L moves ({len(Skipped)} rows skipped for their row codes)")
        return 0
    R = G["ret"]
    print(f"{Day}: {len(G)} .L tickers with a usable move; {len(Skipped)} rows skipped because of their row codes")
    print(f"median abs move {R.abs().median() * 100:.3f}%")
    for K in (0.03, 0.05, 0.08, 0.10, 0.15):
        print(f"  moves of at least {K * 100:.0f}%: {int((R.abs() >= K).sum())} (up {int((R >= K).sum())}, down {int((R <= -K).sum())})")
    Top = G.reindex(R.abs().sort_values(ascending=False).index).head(15).copy()
    Top["ret_pct"] = (Top["ret"] * 100).round(2)
    print(Top[["ticker", "ret_pct"]].to_string(index=False))
    return 0


def main(Argv=None) -> int:
    A = HelpParser(description="Rule 4: London date-wide price check (read only, report only).", examples="""\
  python dl_datewide.py --since 2026-01-01
  python dl_datewide.py --since 2026-01-01 --date 2026-12-24
  python dl_datewide.py --since 2026-01-01 --move 0.10 --share 0.80
""")
    A.add_argument("--db", default=dl_db.DEFAULT_DB)
    A.add_argument("--since", default="")
    A.add_argument("--move", type=float, default=0.10)
    A.add_argument("--median", type=float, default=0.010)
    A.add_argument("--share", type=float, default=0.80)
    A.add_argument("--strong", type=int, default=10)
    A.add_argument("--review", type=int, default=5)
    A.add_argument("--csv", default="_rule4_report.csv")
    A.add_argument("--date", default="", help="show what the rule sees on one date (YYYY-MM-DD): move sizes, direction and the biggest movers")
    Args = A.parse_args(Argv)
    Db = Path(Args.db)
    if not Db.is_file():
        print(f"Database not found: {Db}")
        return 1
    Conn = sqlite3.connect(f"file:{Db.resolve().as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        Raw = pd.read_sql_query("SELECT ticker, ts, close, row_codes FROM bars WHERE interval='1d' AND ticker LIKE '%.L' AND substr(ts,1,10) >= ?", Conn, params=[Args.since])
        Fault = {R[0]: R[1] for R in Conn.execute("SELECT name, value FROM settings WHERE name='fault_dates'")}.get("fault_dates", "")
    finally:
        Conn.close()
    if Args.date:
        return show_date(Raw, Args.date, Args.move)
    T = date_table(daily_moves(Raw), Args.move, Args.median, Args.share, Args.strong, Args.review)
    C = T[T["tier"] != ""].copy()
    C["in_fault_dates"] = [f"L:{D}" in Fault.replace(" ", "") or f"ALL:{D}" in Fault.replace(" ", "") for D in C["d"]]
    print(f"Rule 4 (London only, report only): {len(T)} dates checked, {len(Raw)} .L daily rows read")
    print(f"Candidates: {int((C['tier'] == 'strong').sum())} strong, {int((C['tier'] == 'review').sum())} review")
    if len(C):
        C.to_csv(Args.csv, index=False)
        print(C.to_string(index=False))
        print(f"Written to {Args.csv}. A date excludes rows only when you add it to the setting fault_dates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
