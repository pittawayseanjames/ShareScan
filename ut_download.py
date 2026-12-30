"""ut_download.py - what every price source returns for a ticker and date range, next to what is stored.

    python ut_download.py HMWO.L SWDA.L --from 2025-10-20 --to 2025-10-29
    python ut_download.py HMWO.L --from 2025-10-20 --to 2025-10-29 --provider yahoo,stooq
    python ut_download.py HMWO.L --from 2025-10-20 --to 2025-10-29 --no-db

Default: Yahoo and every fallback in dl_fallback (STOOQ, FT, ALPHAVANTAGE, AKSHARE, SPARCERO, TWELVEDATA,
EODHD). Nothing is written. The database is opened read-only, only to
show the stored close and to look up ISINs for SPARCERO. A provider that cannot answer prints why.
The diagnostic uses its own caps, independent of download.py's settings and shared budget.
FT is London only and holds recent weeks, ALPHAVANTAGE returns the last 100 bars,
AKSHARE and TWELVEDATA are US only, SPARCERO is London only, and EODHD supports
US and London. Providers may make additional requests for retries or variants.
Keys come from the environment (STOOQ_API_KEY, AV_API_KEY, SPARCERO_API_KEY ...).
Prices are shown as the provider sends them (pence or pounds); the % column matches the unit first.
"""
from ut_cli import HelpParser, add_input
import argparse
import sqlite3
import sys
import time
from datetime import datetime, timedelta

import dl_db

FLAG_PCT = 1.0


def day_of(Value) -> str:
    return str(Value)[:10]


def frame_closes(Frame) -> dict:
    """{YYYY-MM-DD: (close, volume)} from a provider frame; empty frame -> {}."""
    if Frame is None or len(Frame) == 0:
        return {}
    Cols = {str(C).lower(): C for C in Frame.columns}
    if "close" not in Cols:
        return {}
    Out = {}
    for Idx, Row in Frame.iterrows():
        Vol = Row[Cols["volume"]] if "volume" in Cols else None
        Out[day_of(Idx)] = (float(Row[Cols["close"]]), None if Vol is None else float(Vol))
    return Out


def unit_match(Value: float, Ref: float) -> float:
    """Value in the unit of Ref: x100 or /100 when the ratio is 50-200 or 0.005-0.02 (pence against pounds, also when the bar carries a bad move)."""
    if not Ref or not Value:
        return Value
    R = Value / Ref
    if 50 <= R <= 200:
        return round(Value / 100.0, 10)
    if 0.005 <= R <= 0.02:
        return round(Value * 100.0, 10)
    return Value


def pct_diff(Value, Stored):
    if Value is None or Stored in (None, 0):
        return None
    return (unit_match(Value, Stored) / Stored - 1.0) * 100.0


def build_table(Ticker: str, Stored: dict, Sources: dict) -> list:
    """Sources: {name: {date: (close, vol)} or str reason}. Rows: date, stored, then per source close and %."""
    Dates = set(Stored)
    for Data in Sources.values():
        if isinstance(Data, dict):
            Dates |= set(Data)
    Rows = []
    for D in sorted(Dates):
        Row = {"date": D, "stored": Stored.get(D)}
        for Name, Data in Sources.items():
            Hit = Data.get(D) if isinstance(Data, dict) else None
            Row[Name] = None if Hit is None else Hit[0]
            Row[Name + "%"] = None if Hit is None else pct_diff(Hit[0], Stored.get(D))
        Rows.append(Row)
    return Rows


def render(Ticker: str, Rows: list, Sources: dict, Out=print) -> None:
    Names = list(Sources)
    Out(f"\n{Ticker}")
    Head = f"{'date':10} {'stored':>10} " + " ".join(f"{N[:12]:>12}" for N in Names)
    Out(Head)
    for R in Rows:
        Cells = []
        for N in Names:
            V, P = R[N], R[N + "%"]
            if V is None:
                Cells.append(f"{'-':>12}")
            else:
                Cells.append(f"{V:>10.2f}{'*' if P is not None and abs(P) > FLAG_PCT else ' '} ")
        Out(f"{R['date']:10} {'-' if R['stored'] is None else format(R['stored'], '10.4f'):>10} " + " ".join(Cells))
    Out("  * = differs from the stored close by more than %.1f%% after matching pence/pounds" % FLAG_PCT)
    for N, D in Sources.items():
        Out(f"  {N}: {len(D)} day(s)" if isinstance(D, dict) and D else f"  {N}: {D if isinstance(D, str) else 'no rows in this range'}")


def stored_closes(DbPath: str, Ticker: str, Start: str, EndExcl: str, Col: str = "") -> tuple:
    """(dict, column used or message). Read-only; the close column is 'close' unless --db-close-col says otherwise."""
    try:
        C = sqlite3.connect(f"file:{DbPath}?mode=ro", uri=True)
    except sqlite3.Error as Exc:
        return {}, f"database not opened: {Exc}"
    try:
        Cols = [R[1] for R in C.execute("PRAGMA table_info(bars)")]
        Use = Col or next((X for X in Cols if X.lower() == "close"), "")
        if Use not in Cols:
            return {}, f"no close column found in bars (columns: {Cols[:20]}); use --db-close-col"
        Rows = C.execute(f'SELECT ts, "{Use}" FROM bars WHERE ticker=? AND "interval"=? AND ts>=? AND ts<? ORDER BY ts',
                         (Ticker, "1d", Start, EndExcl)).fetchall()
        return {day_of(T): float(V) for T, V in Rows if V is not None}, Use
    except sqlite3.Error as Exc:
        return {}, f"database error: {Exc}"
    finally:
        C.close()


def yahoo_source(Ticker: str, Start: str, EndExcl: str):
    import yfinance as yf
    F = yf.Ticker(Ticker).history(start=Start, end=EndExcl, interval="1d", auto_adjust=False)
    return frame_closes(F)


def fallback_sources(DbPath: str = ""):
    """[(name, provider)] for every fallback class that can be built. A module that is missing is reported, not fatal."""
    import dl_fallback as FB
    Isins = None
    if DbPath:
        try:
            C = sqlite3.connect(f"file:{DbPath}?mode=ro", uri=True)
            Isins = FB.isins_from_db(C)
            C.close()
        except sqlite3.Error:
            Isins = None
    Log = lambda *_: None
    Out = [("STOOQ", FB.StooqProvider(100, 2, Log)), ("FT", FB.FtProvider(None, 49, 6, MaxCalls=100, MaxFailures=2, Log=Log)),
           ("ALPHAVANTAGE", FB.AlphaVantageProvider(20, 2, Log)), ("AKSHARE", FB.AkShareProvider(20, 2, Log)),
           ("SPARCERO", FB.SparceroProvider(200, 2, Log, None, Isins=Isins))]
    for Mod, Cls, Calls in (("dl_twelvedata", "TwelveDataProvider", 100), ("dl_eodhd", "EodhdProvider", 15)):
        try:
            Out.append((Cls[:-8].upper(), getattr(__import__(Mod), Cls)(Calls, 2, Log)))
        except Exception as Exc:
            Out.append((Cls[:-8].upper(), f"not available: {type(Exc).__name__}: {Exc}"))
    return Out


def ask_provider(Prov, Ticker: str, Start: str, EndExcl: str):
    """dict of closes, or a reason string."""
    if isinstance(Prov, str):
        return Prov
    try:
        Frame, _Unit = Prov.history(Ticker, "1d", Start, EndExcl, None)
    except Exception as Exc:
        return f"ERROR {type(Exc).__name__}: {str(Exc)[:120]}"
    Data = frame_closes(Frame)
    return Data if Data else (getattr(Prov, "reason", "") or "no rows in this range")


def run(Tickers, Start, EndInclusive, Wanted=None, DbPath="", UseDb=True, DbCol="", Delay=0.5, Providers=None,
        YahooFn=None, Out=print) -> int:
    EndExcl = (datetime.strptime(EndInclusive, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    YahooFn = YahooFn or yahoo_source
    Provs = Providers if Providers is not None else fallback_sources(DbPath if UseDb else "")
    Pool = [("YAHOO", None)] + list(Provs)
    if Wanted:
        Pool = [(N, P) for N, P in Pool if N.lower() in Wanted]
        if not Pool:
            Out("no provider matches --provider")
            return 2
    for T in Tickers:
        Stored, Note = ({}, "")
        if UseDb:
            Stored, Note = stored_closes(DbPath, T, Start, EndExcl, DbCol)
        Sources = {}
        for N, P in Pool:
            if N == "YAHOO":
                try:
                    Sources[N] = YahooFn(T, Start, EndExcl) or "no rows in this range"
                except Exception as Exc:
                    Sources[N] = f"ERROR {type(Exc).__name__}: {str(Exc)[:120]}"
            else:
                Sources[N] = ask_provider(P, T, Start, EndExcl)
            time.sleep(Delay)
        render(T, build_table(T, Stored, Sources), Sources, Out)
        if UseDb:
            Out(f"  stored: {len(Stored)} day(s) from column {Note!r}" if Stored else f"  stored: none ({Note})")
    return 0


def main(Argv=None) -> int:
    A = HelpParser(description="Compare Yahoo and every fallback with the stored bars (read-only).", examples="""\
  python ut_download.py --tickers BP.L --from 2026-01-01 --to 2026-01-31
  python ut_download.py --tickers AAPL MSFT --from 2026-01-01 --to 2026-01-31 --provider yahoo,stooq
  python ut_download.py --tickers BP.L --from 2026-01-01 --to 2026-01-31 --no-db
""")
    add_input(A, "tickers", many=True, help="ticker symbols separated by spaces")
    A.add_argument("--from", dest="start", required=True, help="first day YYYY-MM-DD")
    A.add_argument("--to", dest="end", required=True, help="last day YYYY-MM-DD, inclusive")
    A.add_argument("--provider", default="", help="comma list, e.g. yahoo,stooq (default: all)")
    A.add_argument("--db", default=dl_db.DEFAULT_DB)
    A.add_argument("--no-db", action="store_true", help="do not read stored bars")
    A.add_argument("--db-close-col", default="", help="close column of bars if it is not named close")
    A.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    A.add_argument("--force", action="store_true", help="allow more than 10 tickers")
    Args = A.parse_args(Argv)
    if len(Args.tickers) > 10 and not Args.force:
        print("more than 10 tickers: fallbacks have daily limits; use --force to go on")
        return 2
    Wanted = {X.strip().lower() for X in Args.provider.split(",") if X.strip()} or None
    return run(Args.tickers, Args.start, Args.end, Wanted, Args.db, not Args.no_db, Args.db_close_col, Args.delay)


if __name__ == "__main__":
    raise SystemExit(main())
