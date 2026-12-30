"""Optional retention of live bars. Zero disables retention for an interval."""
from datetime import datetime, timedelta, timezone

import dl_db


def plan(conn, now=None, intervals=("1d", "15m")):
    now = now or datetime.now(timezone.utc)
    settings = dl_db.load_settings(conn)
    result = []
    for interval in ("1d", "15m"):
        if interval not in intervals:
            continue
        full = dl_db.history_days(settings, "full_days_" + interval)
        limit = dl_db.history_days(settings, "max_history_" + interval)
        if full < 0 or limit < 0:
            raise ValueError(f"History settings for {interval} must be nonnegative")
        if not full or not limit:
            continue
        effective = full + 100 if limit < full else limit
        try:
            cutoff = (now - timedelta(days=effective)).date().isoformat()
        except OverflowError:
            raise ValueError(f"History limit for {interval} is too large") from None
        count = conn.execute("SELECT COUNT(*) FROM bars WHERE interval=? AND ts<?",
                             (interval, cutoff)).fetchone()[0]
        result.append({"interval": interval, "limit": effective, "original": limit,
                       "cutoff": cutoff, "rows": count})
    return result


def apply(conn, now=None, intervals=("1d", "15m")):
    """Run under the download lock. Delete live bars and mark dependent state dirty."""
    items = plan(conn, now, intervals)
    with conn:
        for item in items:
            interval, cutoff = item["interval"], item["cutoff"]
            if item["limit"] != item["original"]:
                conn.execute("UPDATE settings SET value=? WHERE name=?",
                             (str(item["limit"]), "max_history_" + interval))
            if not item["rows"]:
                continue
            tickers = [r[0] for r in conn.execute(
                "SELECT DISTINCT ticker FROM bars WHERE interval=? AND ts<?", (interval, cutoff))]
            conn.execute("DELETE FROM bars WHERE interval=? AND ts<?", (interval, cutoff))
            for ticker in tickers:
                first = conn.execute("SELECT MIN(ts) FROM bars WHERE ticker=? AND interval=?",
                                     (ticker, interval)).fetchone()[0]
                if first:
                    conn.execute(
                        "INSERT INTO validation_state (ticker,interval,rules_hash,dirty_from) VALUES (?,?,'',?) "
                        "ON CONFLICT(ticker,interval) DO UPDATE SET dirty_from=excluded.dirty_from",
                        (ticker, interval, first))
                    if interval in dl_db.INDICATOR_INTERVALS:
                        cols = dl_db.indicator_columns(conn)
                        if cols:
                            conn.execute("UPDATE bars SET " + ",".join(f'"{c}"=NULL' for c in cols)
                                         + " WHERE ticker=? AND interval=?", (ticker, interval))
                        dl_db.mark_indicators_dirty(conn, ticker, interval, first)
                else:
                    conn.execute("DELETE FROM validation_state WHERE ticker=? AND interval=?", (ticker, interval))
                    if interval in dl_db.INDICATOR_INTERVALS and dl_db._has_table(conn, "indicator_state"):
                        conn.execute("DELETE FROM indicator_state WHERE ticker=? AND interval=?", (ticker, interval))
                if interval in dl_db.INDICATOR_INTERVALS:
                    for (dep,) in conn.execute("SELECT ticker FROM tickers WHERE benchmark=? AND ticker<>?",
                                               (ticker, ticker)).fetchall():
                        dl_db.mark_indicators_dirty(conn, dep, interval, cutoff)
            if interval in dl_db.INDICATOR_INTERVALS:
                dl_db.mark_indicators_dirty(conn, *dl_db.MARKET_KEY, cutoff)
    return items
