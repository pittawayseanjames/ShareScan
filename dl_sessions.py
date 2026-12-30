"""dl_sessions.py - missing-session check against exchange peers.
A calendar-hole rule cannot see ONE missing day. Peers can: when most tickers of an exchange group
(suffix .L, .PA ... or US) have a row for a date, that date was a session, and a ticker without a row
for it is missing data. The ticker gets a NO_DOWNLOAD placeholder row, which the normal repair route
re-requests (and gives up on after repair_max_attempts). Exchange holidays need no calendar: nobody has a row.
"""
from __future__ import annotations
from datetime import datetime, timedelta
import pandas as pd
from dl_db import FMT, mark_dirty
from dl_validate import is_24x7, is_full_row
def group_of(Ticker: str) -> str:
    return "." + Ticker.rsplit(".", 1)[1].upper() if "." in Ticker else "US"
def missing_sessions_pass(Conn, S, Attempted: set[str], Now: datetime, Log=print) -> list[tuple[str, str]]:
    """Insert placeholders. Only tickers in Attempted (pulled without failure this run) are judged.
    Returns the (ticker, '1d') pairs that got placeholders."""
    from dl_fetch import expected_session  # late import: dl_fetch imports dl_validate only
    Window, Quorum, MinGroup = S.i("missing_session_window_days"), S.f("session_quorum"), S.i("min_group_size")
    Since = (Now - timedelta(days=Window)).strftime("%Y-%m-%d")
    Rows = pd.read_sql_query(
        "SELECT ticker, ts, row_codes, close, volume FROM bars "
        "WHERE interval='1d' AND ts >= ?", Conn, params=[Since])
    if Rows.empty:
        return []
    # The peer calendar must be based on actual usable trading data. Null placeholders,
    # failed repairs and quarantined prices cannot vote a session into existence.
    Rows = Rows[Rows["row_codes"].map(is_full_row) & (Rows["close"] > 0)
                & Rows["volume"].notna() & (Rows["volume"] >= 0)].copy()
    if Rows.empty:
        return []
    First = {R[0]: R[1] for R in Conn.execute(
        "SELECT ticker, MIN(ts) FROM bars WHERE interval='1d' GROUP BY ticker")}
    Rows = Rows[~Rows["ticker"].str.startswith("^")]
    Rows = Rows[[not is_24x7(T, S) for T in Rows["ticker"]]]
    Rows["group"] = [group_of(T) for T in Rows["ticker"]]
    NowText = Now.strftime(FMT)
    Affected: list[tuple[str, str]] = []
    for Group, G in Rows.groupby("group"):
        Active = set(G["ticker"])
        if len(Active) < MinGroup:
            continue
        Last = expected_session(Now, next(iter(Active)), S)
        Have = G.groupby("ts")["ticker"].apply(set)
        for Day, Who in Have.items():
            if Day > Last or pd.Timestamp(Day).weekday() >= 5 or len(Who) / len(Active) < Quorum:
                continue
            for T in sorted(Active - Who):
                if T not in Attempted or First.get(T, "9") > Day:
                    continue
                Unit = (Conn.execute("SELECT price_unit FROM bars WHERE ticker=? AND interval='1d' AND price_unit<>'' LIMIT 1", (T,)).fetchone() or [""])[0]
                with Conn:
                    Done = Conn.execute(
                        "INSERT OR IGNORE INTO bars (ticker, interval, ts, price_unit, row_codes, source, downloaded_utc) "
                        "VALUES (?, '1d', ?, ?, 'NO_DOWNLOAD', '', ?)", (T, Day, Unit, NowText)).rowcount
                if Done:
                    mark_dirty(Conn, T, "1d", Day)
                    Affected.append((T, "1d"))
    Seen, Out = set(), []
    for P in Affected:
        if P not in Seen:
            Seen.add(P)
            Out.append(P)
    if Out:
        Log(f"Missing sessions: {len(Affected)} placeholder row(s) for {len(Out)} ticker(s), queued for repair.")
    return Out
