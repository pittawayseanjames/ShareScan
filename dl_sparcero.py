"""dl_sparcero.py - read-only checks against Sparcero's MiFID II post-trade data (independent of Yahoo).

  python dl_sparcero.py --verify --date 2026-12-21 [--tickers EDIN.L,JAM.L] [--min-pct 2.5]

For the tickers whose daily close is outside that day's 15m range (dl_crosscheck), asks Sparcero for the daily
candle of that date (one request per 100 tickers) and prints stored close, 15m range and Sparcero's O/H/L/C/V with a
verdict. Needs SPARCERO_API_KEY and the ISIN column of the tickers table (see ut_ticker.py). Writes nothing: not the database, no fix file.
Data by Sparcero.
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import json
import os
import sqlite3
from pathlib import Path

import dl_crosscheck as X
import dl_db
import dl_fallback as F

NEAR = 0.01  # Sparcero close within 1% of the stored close counts as "confirms the stored close"


def verdict(Stored: float, Lo: float, Hi: float, Sp: float | None, Tol: float) -> str:
    if Sp is None:
        return "no Sparcero candle"
    inside = Lo * (1 - Tol) <= Sp <= Hi * (1 + Tol)
    if abs(Sp / Stored - 1) <= NEAR:
        return "SPARCERO CONFIRMS STORED CLOSE (15m data may be incomplete)"
    if inside:
        return "SPARCERO AGREES WITH 15m: stored close looks wrong"
    return "SPARCERO DISAGREES WITH BOTH: unresolved"


def fetch_day(Prov: F.SparceroProvider, Key: str, Day: str, Entries: dict[str, tuple[str, str]]) -> dict[str, tuple]:
    """{ticker: (open, high, low, close, volume)} for one date; Entries = {ticker: (isin, currency)}; tickers without a candle are absent."""
    Out: dict[str, tuple] = {}
    Items = list(Entries.items())
    for I in range(0, len(Items), 100):
        Chunk = Items[I:I + 100]
        Pairs = ",".join(f"XLON:{Isin}" for _, (Isin, _) in Chunk)
        Payload = json.loads(Prov.fetch_authed(f"{F.SPARCERO_BASE}/cgi/candles/?pairs={Pairs}&interval=1d&from={Day}&to={Day}", Key))
        for T, (Isin, Cur) in Chunk:
            Raw, _ = F.sparcero_candles(Payload, Isin, (Cur,) if Cur else F.SPARCERO_CURRENCIES[".L"])
            Raw = Raw[Raw["Date"] == Day] if not Raw.empty else Raw
            if not Raw.empty:
                R = Raw.iloc[-1]
                Out[T] = (float(R["Open"]), float(R["High"]), float(R["Low"]), float(R["Close"]), float(R["Volume"]))
    return Out


def main(Argv=None) -> int:
    A = HelpParser(description="Compare flagged daily closes with Sparcero (read only).", examples="""\
  python dl_sparcero.py --verify --date 2026-12-24
  python dl_sparcero.py --verify --date 2026-12-24 --tickers BP.L,WEIR.L --min-pct 5
""")
    A.add_argument("--verify", action="store_true", help="verify flagged closes")
    A.add_argument("--root", default=str(Path(__file__).resolve().parent))
    A.add_argument("--db", default=dl_db.DB_NAME)
    A.add_argument("--date", required=True)
    A.add_argument("--tickers", default="")
    A.add_argument("--min-pct", type=float, default=0.0)
    Args = A.parse_args(Argv)
    if not Args.verify:
        A.error("--verify is required")
    Root = Path(Args.root)
    Db = Root / Args.db
    if not Db.is_file():
        print(f"Database not found: {Db}")
        return 1
    Key = os.environ.get("SPARCERO_API_KEY", "").strip()
    if not Key:
        print("SPARCERO_API_KEY is not set")
        return 1
    Conn = sqlite3.connect(f"file:{Db.resolve().as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        S = X.load_settings_ro(Conn)
        Scan = X.scan_dates(Conn, S, Args.date)
        Rows = Scan[(Scan["d"] == Args.date) & Scan["flag"] & (Scan["pct"].abs() >= Args.min_pct)].sort_values("pct", ascending=False)
        Want = {T.strip().upper() for T in Args.tickers.split(",") if T.strip()}
        if Want:
            Rows = Rows[Rows["ticker"].str.upper().isin(Want)]
        Map = F.isins_from_db(Conn)
    finally:
        Conn.close()
    Prov = F.SparceroProvider(MapPath=None)
    Have = {T: Map[T.upper()] for T in Rows["ticker"] if T.upper() in Map}
    Got = fetch_day(Prov, Key, Args.date, Have) if Have else {}
    Tol = float(S.d.get("d15_tolerance", X.DEFAULTS["d15_tolerance"]))
    Counts: dict[str, int] = {}
    for _, R in Rows.iterrows():
        T = R["ticker"]
        if T.upper() not in Map:
            V = "no ISIN set for this ticker"
            Line = ""
        else:
            C = Got.get(T)
            V = verdict(float(R["close"]), float(R["lo"]), float(R["hi"]), C[3] if C else None, Tol)
            Line = f"  sparcero O{C[0]:.4f} H{C[1]:.4f} L{C[2]:.4f} C{C[3]:.4f} V{int(C[4])}" if C else ""
        Counts[V.split(":")[0].split(" (")[0]] = Counts.get(V.split(":")[0].split(" (")[0], 0) + 1
        print(f"{T:10} stored {R['close']:.4f}  15m {R['lo']:.4f}..{R['hi']:.4f} {R['pct']:+6.1f}%{Line}  -> {V}")
    print(f"{len(Rows)} flagged row(s) on {Args.date}")
    for K, N in sorted(Counts.items()):
        print(f"  {N:3} {K}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
