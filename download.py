"""download.py - run the download layer.

  python download.py                         daily bars for every non-excluded ticker in the tickers table
  python download.py --interval both         daily and 15-minute
  python download.py --backfill-days          backfill to full_days_1d from settings
  python download.py --backfill-days 3650     request up to ten years of daily history
  python download.py --tickers AAPL,WEIR.L --force
  python download.py --max-minutes 30        stop pulling after 30 minutes (most out-of-date tickers go first)
  python download.py --backup                copy the database now (a backup is made anyway when the newest is older than backup_every_hours)
  python download.py --no-backup             no automatic backup
  python download.py --history               the last 15 runs (from the runs table), then exit
  python download.py --freeze                write requirements.txt with the installed versions, then exit
  python download.py --no-download           validate what is stored, no requests
Only one run at a time (download.lock). Everything printed is also written to _log/download_<time>.log.
"""
from ut_cli import HelpParser, add_input
import argparse
import collections
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dl_db
import dl_ops
from dl_fetch import download_all


def freeze_requirements(Path_: Path) -> int:
    """Pin the versions that are installed right now (pip freeze for the packages this project uses)."""
    from importlib import metadata
    Lines = ["# written by download.py --freeze: the versions this project ran with"]
    for Name in ("pandas", "numpy", "yfinance", "akshare"):
        try:
            Lines.append(f"{Name}=={metadata.version(Name)}")
        except metadata.PackageNotFoundError:
            Lines.append(f"# {Name}: not installed")
    Path_.write_text("\n".join(Lines) + "\n")
    print("\n".join(Lines), f"\nwritten to {Path_}", sep="")
    return 0


def show_history(Db: Path) -> int:
    Conn = dl_db.connect(Db)
    Rows = Conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 15").fetchall()
    if not Rows:
        print("No runs recorded yet.")
        return 0
    for R in Rows:
        print(f"{R['started_utc']} UTC  {R['seconds']:.0f}s  {R['interval']}  due {R['due']}/{R['tickers']}  "
              f"downloaded {R['downloaded']}  new rows {R['new_rows']}  failed {R['failed']}  requests {R['requests']}"
              + (f"  [{R['ended']}]" if R["ended"] else ""))
        if R["outcomes"]:
            print(f"    {R['outcomes']}")
    return 0


# NEXT_DUE
def next_due_lines(Conn, S, Intervals, Tickers=None, Now=None) -> list:
    from datetime import timedelta
    import dl_calendar
    Now = Now or datetime.now(timezone.utc)
    Now = (Now.replace(tzinfo=timezone.utc) if Now.tzinfo is None else Now.astimezone(timezone.utc)).replace(tzinfo=None)

    def Human(Td):
        Sec = max(int(Td.total_seconds()), 0)
        H, M = Sec // 3600, Sec % 3600 // 60
        return f"{H}h{M:02d}m" if H else f"{M}m"

    if Tickers is None:
        Tickers = [R[0] for R in Conn.execute("SELECT ticker FROM tickers WHERE COALESCE(excluded,0)=0")]
    Tickers = Tickers or ["AAPL", "X.L"]

    Lines = []
    for Iv in Intervals:
        Last, First = Conn.execute("SELECT MAX(L), MIN(L) FROM (SELECT MAX(run_utc) L FROM fetch_log "
                                   "WHERE interval=? AND status='OK' GROUP BY ticker)", (Iv,)).fetchone()
        Lines.append(f"Last {Iv} download: {datetime.strptime(Last, dl_db.FMT):%Y-%m-%d %H:%M} UTC" if Last
                     else f"Last {Iv} download: never")
        if Iv == "15m":
            Next = datetime.strptime(First, dl_db.FMT) + timedelta(minutes=S.f("intraday_due_minutes")) if First else Now
            Note = "intraday estimate; market hours not checked"
        else:
            Groups = {(dl_calendar.calendar_name(T, S), S.ready_hour(T), dl_calendar.always_open(T, S)) for T in Tickers}
            Next, Known = min((dl_calendar.next_ready(Name, Hour, Always, Now, S.tup("non_trading_dates"))
                               for Name, Hour, Always in Groups), key=lambda V: V[0])
            Note = "calendar estimate" if Known else "weekday estimate; holidays may differ"
        Lines.append(f"Next {Iv} download: {Next:%Y-%m-%d %H:%M} UTC ({Human(Next - Now)}; {Note})" if Next > Now
                     else f"Next {Iv} download: now ({Note})")
    return Lines


def main() -> int:
    A = HelpParser(description="Download prices (Yahoo first, then the fallback sources), validate, repair and recalculate indicators. Run it only when you intend a download.", examples="""  python download.py --history
  python download.py --interval 1d --no-download
  python download.py --interval 1d --tickers AAPL,BP.L
  python download.py --interval 1d --backfill-days 3650
  python download.py --interval 15m --tickers BP.L
  python download.py --interval both
""")
    A.add_argument("--root", default=str(Path(__file__).resolve().parent), help="project folder (default: the folder holding this script)")
    A.add_argument("--db", default=dl_db.DB_NAME, help="database file, relative to --root (default database/datalayer.sqlite)")
    A.add_argument("--interval", default="1d", choices=["1d", "15m", "both"], help="which bars to process (default 1d)")
    A.add_argument("--tickers", default="", help="comma list; default every non-excluded ticker in the tickers table")
    A.add_argument("--limit", type=int, default=0, help="process only the first N selected tickers (0 = all)")
    A.add_argument("--force", action="store_true", help="download even when the ticker is not due")
    A.add_argument("--backfill-days", "--backfill_days", type=int, nargs="?", const=None, default=0, metavar="N",
                   help="extend daily history to N calendar days ago; without N use full_days_1d")
    A.add_argument("--no-download", action="store_true", help="validate only: no download pass and no requests; the selected tickers are validated and their indicators recalculated")
    A.add_argument("--max-minutes", type=float, default=0, help="stop pulling after this long (0 = no limit)")
    A.add_argument("--backup", action="store_true", help="make a database backup now in backups/ (instead of only when one is due)")
    A.add_argument("--no-backup", action="store_true", help="skip the automatic backup that is normally made when one is due")
    A.add_argument("--history", action="store_true", help="show the download history from the database and exit (no download)")
    A.add_argument("--freeze", action="store_true", help="write the installed package versions to requirements.txt and exit (no download)")
    A.add_argument("--no-fallback", action="store_true", help="Yahoo only: do not call any fallback source (Stooq, Alpha Vantage, FT, EODHD, Sparcero, and so on)")
    Args = A.parse_args()
    if Args.backfill_days is not None and Args.backfill_days < 0:
        A.error("--backfill-days must be nonnegative")
    if Args.backfill_days != 0 and (Args.no_download or Args.interval == "15m"):
        A.error("--backfill-days requires a download including daily bars")
    if Args.backfill_days:
        try:
            datetime.now(timezone.utc) - timedelta(days=Args.backfill_days)
        except OverflowError:
            A.error("--backfill-days is outside the supported date range")

    Root = Path(Args.root)
    if Args.freeze:
        return freeze_requirements(Root / "requirements.txt")
    if Args.history:
        return show_history(Root / Args.db)
    Log = dl_ops.Tee(Root / "_log" / f"download_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    (Root / Args.db).parent.mkdir(parents=True, exist_ok=True)
    Conn = dl_db.connect(Root / Args.db)
    S = dl_db.load_settings(Conn)
    try:
        with dl_ops.run_lock(Root / "download.lock", S.f("lock_stale_hours"), Log):
            if Args.backup:
                Log("Backup:", dl_ops.backup_db(Conn, Root / "backups", Path(Args.db).stem, S.i("backup_keep")))
            elif not Args.no_backup and not Args.no_download:
                Done_ = dl_ops.backup_if_due(Conn, Root / "backups", Path(Args.db).stem, S.i("backup_keep"), S.f("backup_every_hours"))
                if Done_:
                    Log(f"Backup: {Done_.name} ({Done_.stat().st_size / 1e6:.0f} MB; the next one is made after backup_every_hours)")
            Known = {R["ticker"]: R["excluded"] for R in Conn.execute("SELECT ticker, excluded FROM tickers ORDER BY ticker")}
            Notes = []
            if Args.tickers:
                Tickers = []
                for T in sorted({T.strip().upper() for T in Args.tickers.split(",") if T.strip()}):
                    if Known.get(T):
                        Notes.append(f"Skipped {T}: excluded in the tickers table.")
                    else:
                        if T not in Known:
                            Notes.append(f"Warning: {T} is not in the tickers table; downloading it with the unit reported by the source.")
                        Tickers.append(T)
            else:
                Tickers = [T for T, X in Known.items() if not X]
            if Args.limit:
                Tickers = Tickers[: Args.limit]
            if not Tickers:
                for Text in Notes:
                    Log(Text)
                Log("No tickers to download. " + ("Every listed ticker is excluded." if Args.tickers and Known else
                    "The tickers table is empty: run ut_ticker.py --import FILE --apply first, or use --tickers."))
                return 1
            if Args.backfill_days is None:
                Args.backfill_days = S.i("full_days_1d")
            if Args.backfill_days < 0:
                raise ValueError("Invalid setting full_days_1d: expected nonnegative days")
            if Args.backfill_days:
                for Change in dl_db.extend_daily_history(Conn, Args.backfill_days):
                    Log(f"History setting updated: {Change}")
                S = dl_db.load_settings(Conn)
            for Line in dl_ops.banner(S, {
                    "python": sys.version.split()[0], "db": Args.db, "interval": Args.interval,
                    "tickers": f"{len(Tickers)}" + (" (selected)" if Args.tickers else ""), "force": Args.force,
                    "backfill_days": Args.backfill_days,
                    "max_minutes": Args.max_minutes, "mode": "validate only" if Args.no_download else
                    ("Yahoo only" if Args.no_fallback else "Yahoo + fallbacks"),
                    "keys": {N: bool(os.environ.get(N)) for N in ("STOOQ_API_KEY", "AV_API_KEY", "TWELVEDATA_API_KEY", "EODHD_API_KEY")}}):
                Log(Line)
            for Text in Notes:
                Log(Text)
            Providers = []
            if not Args.no_download:
                from dl_providers import YahooProvider
                Yahoo = YahooProvider(S)
                Log(Yahoo.info)
                Providers = [Yahoo]
                if not Args.no_fallback:
                    from dl_fallback import build_fallbacks

                    def Lookup(T):
                        R = Conn.execute("SELECT price_unit, instrument_type FROM tickers WHERE ticker=?", (T,)).fetchone()
                        U = (R["price_unit"] if R else "") or (Conn.execute(
                            "SELECT price_unit FROM bars WHERE ticker=? AND interval='1d' AND price_unit<>'' LIMIT 1", (T,)).fetchone() or [""])[0]
                        return U or "GBp", (R["instrument_type"] if R else "")
                    Providers += build_fallbacks(S, Lookup, Log, Conn)  # used only when Yahoo has nothing or cannot repair
            Intervals = ["1d", "15m"] if Args.interval == "both" else [Args.interval]
            Began = datetime.now(timezone.utc)
            Results, Stats = download_all(Conn, Providers, Tickers, Intervals, S, Force=Args.force, BackfillDays=Args.backfill_days, Log=Log,
                                          MaxSeconds=Args.max_minutes * 60 if Args.max_minutes else None)
            Count = collections.Counter(R.status for R in Results)
            Ended = "Ctrl+C" if Stats.get("interrupted") else ("time limit" if Stats.get("stopped_early") else "")
            dl_db.record_run(Conn, {
                "started_utc": Began.strftime(dl_db.FMT), "seconds": Stats.get("wall_s", 0.0), "interval": Args.interval,
                "tickers": len(Tickers), "due": Stats.get("due", 0), "downloaded": Stats.get("downloaded", 0),
                "up_to_date": Stats.get("skipped_fresh", 0), "requests": Stats.get("requests", 0),
                "new_rows": sum(R.new_rows for R in Results), "failed": Count.get("FAILED", 0),
                "outcomes": Stats.get("outcomes", ""), "ended": Ended, "version": dl_ops.VERSION})
            Log("Status:", dict(Count), "| new rows:", sum(R.new_rows for R in Results))
            for Text in next_due_lines(Conn, S, Intervals, Tickers):
                Log(Text)
            for R in [R for R in Results if R.status in ("FAILED", "UNIT_UNKNOWN")][:30]:
                Log(f"  {R.status} {R.ticker} {R.interval}: {R.message}")
            if (not Args.no_download and not Args.tickers and not Args.limit
                    and not Args.backfill_days and not Stats.get("stopped_early")):
                import dl_retention
                for item in dl_retention.apply(Conn, intervals=Intervals):
                    if item["limit"] != item["original"]:
                        Log(f"Retention {item['interval']}: {item['original']} -> {item['limit']} days")
                    if item["rows"]:
                        Log(f"Purged {item['rows']} {item['interval']} bar(s) before {item['cutoff']}")
            if "1d" in Intervals and not Stats.get("interrupted"):
                import dl_calc
                dl_calc.after_download(Conn, Log)
            Log("Housekeeping:", dl_ops.housekeeping(Conn, S))
            return 0
    except KeyboardInterrupt:
        Log("Stopped at once. Tickers finished before this are saved; run again to continue.")
        return 130
    except dl_ops.LockError as Exc:
        Log(f"Not started: {Exc}")
        return 2
    except ValueError as Exc:
        Log(f"Not started: {Exc}")
        return 2
    finally:
        Conn.close()
        Log.close()


if __name__ == "__main__":
    sys.exit(main())
