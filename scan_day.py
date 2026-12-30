"""scan_day.py - the second pass: what the newest day of each share looked like. Read only: nothing is stored, no score or rank changes.

scan.py --run and --view print it below the watchlist, for the shares shown there. scan.py --look TICKER prints the last 5 days of one share and a
chart of its newest day. Only prices up to the scan's own date are read. The limits below are chosen by hand, not tested.

CANDLE, from the daily bar. Body = open to close, wicks = the rest of the day's range. "After a fall" = the close of the day before was below the
close 5 rows before that.
  bullish engulf  after a fall: a down day, then an up day that opens at or below that close and closes above that open
  hammer          after a fall: lower wick at least twice the body, upper wick at most 10% of the range
  doji            body at most 10% of the range
  -               none of these (also a day without trades or without a range)
  ? at the end    the daily bar disagrees with its own 15-minute prices (DAILY_15M_RANGE), so do not trust the candle

THROUGH THE DAY, from the 15-minute bars that traded, first open to last close. Size = the day's range against the share's normal day (median daily
range of the 20 rows before it), so a jumpy share is not called volatile every day. First match wins:
  steady                size below 0.5
  strong rise / fall    at least 60% of the range kept in one direction, and size 1.5 or more, or over half of the move inside one 15-minute step
  slow drift up / down  at least 60% of the range kept in one direction, in smaller steps
  fell, then recovered  went at least 60% of the range below the open and closed in the top 30%
  rose, then faded      the reverse
  volatile              size 1.5 or more, no clear direction
  steady                everything else
"""
from __future__ import annotations

from datetime import date, timedelta
from statistics import median

import dl_validate

MIN_BARS = 8          # traded 15-minute bars a day needs
NORMAL_ROWS = 20      # daily rows that give the normal range (at least half of them must be there)
FALL_ROWS = 5
SMALL, BIG = 0.5, 1.5
ONE_WAY, NEAR_END = 0.6, 0.3
SMALL_PART = 0.1      # doji body and hammer upper wick, as a share of the range
LOOK_DAYS = 5
CHART_ROWS = 9
SUSPECT = "DAILY_15M_RANGE"


def _next(Day: str) -> str:
    return (date.fromisoformat(Day) + timedelta(days=1)).isoformat()


def _read(Conn, Sql: str, Args: tuple) -> list:
    """Usable rows with a full price, as dicts."""
    Out = []
    for Ts, Codes, O, H, L, C, V in Conn.execute(Sql, Args):
        if dl_validate.is_full_row(Codes) and None not in (O, H, L, C) and min(O, H, L, C) > 0:
            Out.append({"ts": Ts, "codes": dl_validate.split_codes(Codes), "open": O, "high": max(O, H, L, C), "low": min(O, H, L, C), "close": C, "volume": V})
    return Out


def daily_rows(Conn, Ticker: str, Day: str, Rows: int) -> list:
    """Newest usable daily rows up to and including Day, oldest first."""
    R = _read(Conn, "SELECT ts, row_codes, open, high, low, close, volume FROM bars WHERE ticker=? AND interval='1d' AND ts<? ORDER BY ts DESC LIMIT ?",
              (Ticker, _next(Day), Rows * 3))
    return R[:Rows][::-1]


def day_bars(Conn, Ticker: str, Day: str) -> list:
    """The 15-minute bars of that day that traded, oldest first."""
    R = _read(Conn, "SELECT ts, row_codes, open, high, low, close, volume FROM bars WHERE ticker=? AND interval='15m' AND ts>=? AND ts<? ORDER BY ts",
              (Ticker, Day, _next(Day)))
    return [B for B in R if (B["volume"] or 0) > 0]


def candle(Rows: list) -> str:
    """Pattern of the last row; Rows are daily rows, oldest first."""
    B = Rows[-1]
    Range = B["high"] - B["low"]
    if Range <= 0 or not B["volume"]:
        return "-"
    Body = abs(B["close"] - B["open"])
    Upper, Lower = B["high"] - max(B["open"], B["close"]), min(B["open"], B["close"]) - B["low"]
    P = Rows[-2] if len(Rows) > 1 else None
    AfterFall = len(Rows) >= FALL_ROWS + 2 and P["close"] < Rows[-2 - FALL_ROWS]["close"]
    Name = "-"
    if AfterFall and P["close"] < P["open"] and B["open"] <= P["close"] and B["close"] > P["open"]:
        Name = "bullish engulf"
    elif AfterFall and Lower >= 2 * Body and Upper <= SMALL_PART * Range:
        Name = "hammer"
    elif Body <= SMALL_PART * Range:
        Name = "doji"
    return Name + (" ?" if SUSPECT in B["codes"] else "")


def normal_range(Rows: list) -> float | None:
    """Median daily range, as a fraction of the close, of the rows before the last one."""
    R = [(B["high"] - B["low"]) / B["close"] for B in Rows[:-1][-NORMAL_ROWS:]]
    return median(R) if len(R) >= NORMAL_ROWS // 2 else None


def shape(Bars: list, Normal: float | None) -> str:
    """How the day went, from its traded 15-minute bars."""
    if not Bars:
        return "no 15-minute prices"
    if len(Bars) < MIN_BARS:
        return "too few trades"
    if not Normal:
        return "too little history"
    Open, Close = Bars[0]["open"], Bars[-1]["close"]
    High, Low = max(B["high"] for B in Bars), min(B["low"] for B in Bars)
    Range = High - Low
    Size = Range / Open / Normal
    if Size < SMALL:
        return "steady"
    Net = Close - Open
    Path = [Open] + [B["close"] for B in Bars]
    Sign = 1 if Net > 0 else -1
    if abs(Net) >= ONE_WAY * Range:
        Step = max(Sign * (B - A) for A, B in zip(Path, Path[1:]))
        if Size >= BIG or Step > abs(Net) / 2:
            return "strong rise" if Net > 0 else "strong fall"
        return "slow drift up" if Net > 0 else "slow drift down"
    if Open - Low >= ONE_WAY * Range and High - Close <= NEAR_END * Range:
        return "fell, then recovered"
    if High - Open >= ONE_WAY * Range and Close - Low <= NEAR_END * Range:
        return "rose, then faded"
    return "volatile" if Size >= BIG else "steady"


def describe(Conn, Ticker: str, Day: str) -> tuple:
    """(candle, through the day) of one share on one day."""
    Rows = daily_rows(Conn, Ticker, Day, NORMAL_ROWS + 1)
    if not Rows or Rows[-1]["ts"][:10] != Day:
        return "-", "no usable day"
    return candle(Rows), shape(day_bars(Conn, Ticker, Day), normal_range(Rows))


def second_pass(Conn, Snap: dict, Top: int = 30, Out=print) -> None:
    """The table below the watchlist: the same shares, in the same order."""
    Main = [R for R in Snap["results"] if not R.get("flags")]
    Show = Main if Top <= 0 else Main[:Top]
    if not Show:
        return
    Out("")
    Out("SECOND PASS - the last day of the shares above (information only; it changes no score or rank)")
    Out(f"{'#':>4}  {'ticker':10}{'score':>7}  {'day':12}{'candle':18}through the day")
    for R in Show:
        Candle, Day = describe(Conn, R["ticker"], R["bar_date"])
        Out(f"{R['rank']:4}  {R['ticker']:10}{R['score']:7.4f}  {R['bar_date']:12}{Candle:18}{Day}")
    Out("One share in detail: python scan.py --look TICKER")


def chart(Bars: list, Out=print) -> None:
    """One column per traded 15-minute bar: | = high to low, o = open to close going up, # = going down."""
    High, Low = max(B["high"] for B in Bars), min(B["low"] for B in Bars)
    Step = (High - Low) / (CHART_ROWS - 1)
    if Step <= 0:
        Out(f"  the price stayed at {High:.6g} all day")
        return

    def Row(P):
        return round((High - P) / Step)
    for N in range(CHART_ROWS):
        Line = ""
        for B in Bars:
            if Row(max(B["open"], B["close"])) <= N <= Row(min(B["open"], B["close"])):
                Line += "o" if B["close"] >= B["open"] else "#"
            else:
                Line += "|" if Row(B["high"]) <= N <= Row(B["low"]) else " "
        Out(f"{High - N * Step:>10.6g}  {Line}".rstrip())
    First, Last = Bars[0]["ts"][11:16], Bars[-1]["ts"][11:16]
    Out(" " * 12 + First + " " * max(1, len(Bars) - 10) + Last + " UTC")
    Out(" " * 12 + "o up, # down, | high to low; one column per 15 minutes with trades")


def look(Conn, Ticker: str, AsOf: str | None = None, Out=print) -> bool:
    """The last days of one share and the chart of its newest one. False when it has no usable daily prices."""
    Rows = daily_rows(Conn, Ticker, AsOf or "9999-12-30", LOOK_DAYS + NORMAL_ROWS + 1)
    if not Rows:
        return False
    Name = Conn.execute("SELECT name FROM tickers WHERE ticker=?", (Ticker,)).fetchone()
    Out(f"{Ticker}  {(Name[0] if Name else '') or ''}".rstrip())
    Out(f"{'day':16}{'open':>9}{'high':>9}{'low':>9}{'close':>9}{'move':>8}  {'candle':18}through the day")
    First = max(0, len(Rows) - LOOK_DAYS)
    for N in range(First, len(Rows)):
        B, Upto = Rows[N], Rows[max(0, N - NORMAL_ROWS):N + 1]
        Day = B["ts"][:10]
        Move = f"{B['close'] / Rows[N - 1]['close'] - 1:+.1%}" if N else "-"
        Bars = day_bars(Conn, Ticker, Day)
        Out(f"{date.fromisoformat(Day):%a} {Day:12}" + "".join(f"{B[K]:9.5g}" for K in ("open", "high", "low", "close"))
            + f"{Move:>8}  {candle(Upto):18}{shape(Bars, normal_range(Upto))}")
    Out("")
    if len(Bars) < MIN_BARS:
        Out(f"No chart for {Day}: {len(Bars)} 15-minute bars with trades, {MIN_BARS} needed.")
    else:
        Out(f"{Day} in 15-minute steps:")
        chart(Bars, Out)
    return True
