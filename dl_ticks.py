from ut_cli import HelpParser, add_input
import argparse, sqlite3
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import dl_db
from dl_sessions import group_of
from dl_validate import is_full_row
CODE = "NULL_15M"
FMT = "%Y-%m-%d %H:%M:%S"
def plan(conn, days, quorum=0.5, min_group=3):
    top = conn.execute("select max(ts) from bars where interval='15m'").fetchone()[0]
    if not top:
        return [], top
    start = (datetime.strptime(top[:10], "%Y-%m-%d") - timedelta(days=59)).strftime("%Y-%m-%d")
    cut = (datetime.strptime(top[:10], "%Y-%m-%d") - timedelta(days=days)).strftime("%Y-%m-%d")
    df = pd.read_sql_query("select ticker, ts, row_codes, close, volume from bars where interval='15m' and ts>=?", conn, params=(start,))
    if df.empty:
        return [], top
    df["t"] = pd.to_datetime(df["ts"]).astype("datetime64[ns]").astype("int64")
    df["real"] = df["row_codes"].map(is_full_row) & (df["close"] > 0) & df["volume"].notna() & (df["volume"] >= 0)
    df["grp"] = df["ticker"].map(group_of)
    out = []
    for g, part in df.groupby("grp"):
        real = part[part["real"]]
        if real.empty:
            continue
        fl = real.groupby("ticker")["t"].agg(["min", "max"])
        if len(fl) < min_group:
            continue
        firsts, lasts = np.sort(fl["min"].values), np.sort(fl["max"].values)
        have = real.groupby("t").size()
        ts_arr = have.index.values
        active = np.searchsorted(firsts, ts_arr, side="right") - np.searchsorted(lasts, ts_arr, side="left")
        ok = ts_arr[(have.values >= quorum * np.maximum(active, 1)) & (active >= min_group)]
        for tk, sub in part.groupby("ticker"):
            if tk not in fl.index:
                continue
            lo, hi = fl.loc[tk, "min"], fl.loc[tk, "max"]
            cand = ok[(ok >= lo) & (ok <= hi)]
            # Previously inserted NULL_15M placeholders must remain eligible for
            # repair even though their timestamps already exist in the database.
            present = sub.loc[sub["real"], "t"].values
            miss = np.setdiff1d(cand, present)
            for m in miss:
                s = pd.Timestamp(int(m)).strftime(FMT)
                if s[:10] >= cut:
                    out.append((tk, s))
    return out, top
def main():
    a = HelpParser(description="Create NULL_15M placeholders for recent missing intraday rows.", examples="""\
  python dl_ticks.py --dry-run
  python dl_ticks.py --all --dry-run
  python dl_ticks.py --all
""")
    a.add_argument("--db", default=dl_db.DEFAULT_DB)
    a.add_argument("--all", action="store_true", help="last 59 days, else last 3")
    a.add_argument("--dry-run", action="store_true")
    A = a.parse_args()
    days = 59 if A.all else 3
    conn = sqlite3.connect(dl_db.need_db(A.db), timeout=30)
    rows, top = plan(conn, days)
    n_t = len({t for t, _ in rows})
    if A.dry_run:
        print(f"Would add {len(rows)} {CODE} row(s).")
        return 0
    cols = {r[1] for r in conn.execute("pragma table_info(bars)")}
    units = dict(conn.execute("select ticker, max(price_unit) from bars where interval='15m' group by ticker").fetchall()) if "price_unit" in cols else {}
    now = datetime.now(timezone.utc).strftime(FMT)
    names = ["ticker", "interval", "ts", "row_codes", "source"]
    if "price_unit" in cols:
        names.append("price_unit")
    if "downloaded_utc" in cols:
        names.append("downloaded_utc")
    data = []
    for t, s in rows:
        v = [t, "15m", s, CODE, "DL_TICKS"]
        if "price_unit" in names:
            v.append(units.get(t) or "")
        if "downloaded_utc" in names:
            v.append(now)
        data.append(v)
    before = conn.total_changes
    with conn:
        conn.executemany(f"insert or ignore into bars ({','.join(names)}) values ({','.join('?' * len(names))})", data)
    added = conn.total_changes - before
    print(f"Null ticks: {added} {CODE} row(s) added for {n_t} ticker(s) (15m, last {days} day(s)).")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
