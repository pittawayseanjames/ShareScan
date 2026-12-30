from ut_cli import HelpParser, add_input
import argparse, sqlite3, statistics, collections
from datetime import datetime, timedelta
import dl_db
from dl_sessions import group_of
from dl_validate import is_full_row
NULL = "NULL_15M"
def find_gaps(conn, days=59, liquid_min=20, peer_share=0.5):
    top = conn.execute("select max(ts) from bars where interval='15m'").fetchone()[0]
    if not top:
        return []
    start = (datetime.strptime(top[:10], "%Y-%m-%d") - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = conn.execute(
        "select ticker, ts, row_codes, close, volume from bars "
        "where interval='15m' and ts>=?", (start,)).fetchall()
    real = collections.defaultdict(dict)
    for t, ts, codes, close, volume in rows:
        if is_full_row(codes) and close is not None and close > 0 and volume is not None and volume >= 0:
            d = ts[:10]
            real[t][d] = real[t].get(d, 0) + 1
    group = group_of
    by_day = collections.defaultdict(lambda: collections.defaultdict(int))
    size = collections.Counter()
    for t in real:
        size[group(t)] += 1
        for d in real[t]:
            by_day[group(t)][d] += 1
    out = []
    for t, per in real.items():
        if statistics.median(per.values()) < liquid_min:
            continue
        g = group(t)
        for d in sorted(by_day[g]):
            if d < min(per) or d > max(per):
                continue
            if d not in per and by_day[g][d] >= peer_share * size[g]:
                out.append((t, d))
    return sorted(out)
def main():
    a = HelpParser(description="Find whole missing 15-minute sessions for liquid tickers.", examples="""\
  python dl_gaps.py
  python dl_gaps.py --days 30
  python dl_gaps.py --repair --days 59
""")
    a.add_argument("--db", default=dl_db.DEFAULT_DB)
    a.add_argument("--days", type=int, default=59)
    a.add_argument("--repair", action="store_true", help="request recent missing 15m sessions without deleting prices")
    a.add_argument("--release", action="store_true", help="deprecated alias for safe --repair (never deletes bars)")
    A = a.parse_args()
    conn = sqlite3.connect(dl_db.need_db(A.db))
    try:
        gaps = find_gaps(conn, A.days)
        if not gaps and not (A.release or A.repair):
            print("Gaps: no liquid ticker is missing a whole 15m session.")
            return 0
        per = collections.defaultdict(list)
        for t, d in gaps:
            per[t].append(d)
        print(f"Gaps: {len(gaps)} whole session(s) missing for {len(per)} liquid ticker(s).")
        for t, ds in sorted(per.items()):
            print(f"  {t}: {', '.join(ds)}")
        if A.release or A.repair:
            from dl_fetch import Pacer, repair_intraday_gaps
            from dl_providers import YahooProvider
            from datetime import timezone
            import dl_ops
            conn.close()
            conn = dl_db.connect(A.db)
            settings = dl_db.load_settings(conn)
            lock = dl_db.project_root(A.db) / "download.lock"
            with dl_ops.run_lock(lock, settings.f("lock_stale_hours")):
                provider = YahooProvider(settings)
                if not per:
                    # Whole-session gaps may be absent while individual ticks are
                    # missing; use the downloader's repair plan for both.
                    from dl_ticks import plan
                    tick_rows, _ = plan(conn, settings.i("null_check_days_15m"))
                    targets = sorted({t for t, _ in tick_rows})
                else:
                    targets = sorted(per)
                filled = repair_intraday_gaps(conn, [provider], targets, settings,
                                             Pacer(settings), datetime.now(timezone.utc), print)
            print(f"Safely filled {filled} bar(s). Existing valid prices were preserved.")
        else:
            print("Diagnostics only. Use --repair for non-destructive recovery of recent gaps.")
        return 0
    finally:
        conn.close()
if __name__ == "__main__":
    raise SystemExit(main())
