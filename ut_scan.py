"""ut_scan.py - utility (no step number): exploration of the stored indicators, plus housekeeping of scan snapshots. It is not the scanner
(scan.py) and not the watch-list generator.

EXPLORING (default) is READ-ONLY: the database is opened with SQLite mode=ro, no table is created, no file is written.
It looks at the newest usable daily row of every ticker and prints, on screen:
  1. the universe (tickers, excluded, stale, no daily bars) and the suffix groups used for the stale rule,
  2. per indicator: how many tickers have a value, how many NULL, and the distribution,
  3. optional trial conditions (--try) with pass / fail / NULL counts. These are NOT scan rules; nothing is saved,
  4. lists of the tickers that are stale, out of date, without a usable benchmark, and (--show COLUMN) the 10 highest
     and 10 lowest values of one column.
No threshold, weight, direction or penalty is chosen here. The data reading itself lives in the library scan_data.py.

  python ut_scan.py [--db FILE] [--as-of YYYY-MM-DD] [--try "RSI14<30" ...] [--show COLUMN ...] [--depth N]

HOUSEKEEPING of the scanner's stored snapshots (writes only with --pin/--unpin/--delete/--keep-newest/--prune; --list and --compare are read-only):
  python ut_scan.py --list                       one line per snapshot: id, as-of, created, profile, engine, scored, skipped, stored rows, pinned
  python ut_scan.py --delete ID [ID ...]         delete the named snapshots (pinned ones are refused: nothing is deleted); asks, backup first
  python ut_scan.py --keep-newest [N]            keep the newest N unpinned snapshots (30 if N is omitted), delete the older unpinned ones; asks, backup first
  python ut_scan.py --pin ID | --unpin ID        protect / release one snapshot (nothing is deleted)
  python ut_scan.py --compare OLD NEW [--top N]   read-only: tickers only in one snapshot, score / rank / flag / bar changes (largest first, N shown, default 10),
                                                 skipped-list changes, whether the top 30 is the same
  python ut_scan.py --prune --older-than 90d     list the snapshots older than the age (by as-of date) that are not pinned, then ASK
                                                 you to type yes; only then a backup is made and they are deleted
  options: --dry-run (list only, never ask), --yes (skip the question; for scripts)
  Anything that deletes data asks first. An answer other than "yes", or no keyboard (no answer), cancels. Pinned snapshots are never
  deleted. bars, indicators, tickers and parameter sets are never touched.
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import dl_db
from scan_data import (DERIVED, STALE_SESSIONS, ExploreError, add_derived, collect, group_of, latest_rows,  # noqa: F401  (re-exported)
                       open_readonly)

OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal}
COND = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|==|!=|<|>)\s*(-?\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*)\s*$")
PCTS = (5, 25, 50, 75, 95)


def parse_condition(Text: str, Columns: list) -> tuple:
    """'RSI14<30' or 'close>SMA50' -> (left, op, right, right_is_column)."""
    M = COND.match(Text)
    if not M:
        raise ExploreError(f"cannot read condition {Text!r}; use e.g. RSI14<30 or close>SMA200")
    L, Op, R = M.groups()
    Known = {C.lower(): C for C in Columns}
    if L.lower() not in Known:
        raise ExploreError(f"unknown column {L!r} in {Text!r}")
    try:
        float(R)
        return Known[L.lower()], Op, float(R), False
    except ValueError:
        if R.lower() not in Known:
            raise ExploreError(f"unknown column {R!r} in {Text!r}")
        return Known[L.lower()], Op, Known[R.lower()], True


def _stats(Vals: list) -> dict:
    A = np.array(Vals, dtype=float)
    A = A[np.isfinite(A)]
    if A.size == 0:
        return {}
    P = np.percentile(A, PCTS)
    return {"min": float(A.min()), "max": float(A.max()), **{f"p{Q}": float(V) for Q, V in zip(PCTS, P)}}


def eligible(Data: dict) -> list:
    return [I for I in Data["info"] if I["status"] == "ok"]


def indicator_table(Data: dict) -> list:
    Elig = eligible(Data)
    Out = []
    for C in Data["columns"]:
        Vals = [I["values"].get(C) for I in Elig]
        Have = [V for V in Vals if V is not None]
        S = _stats(Have)
        Out.append({"column": C, "n": len(Elig), "have": len(Have), "null": len(Elig) - len(Have), **S})
    return Out


def trial(Data: dict, Conditions: list) -> dict:
    """Count how many eligible tickers pass each condition and all together. Read-only, nothing is stored."""
    Elig = eligible(Data)
    Parsed = [parse_condition(T, Data["columns"]) for T in Conditions]
    Per = []
    AllPass = [True] * len(Elig)
    AnyNull = [False] * len(Elig)
    for Text, (L, Op, R, IsCol) in zip(Conditions, Parsed):
        P = N = 0
        for K, I in enumerate(Elig):
            A = I["values"].get(L)
            B = I["values"].get(R) if IsCol else R
            if A is None or B is None:
                N += 1
                AllPass[K] = False
                AnyNull[K] = True
            elif bool(OPS[Op](A, B)):
                P += 1
            else:
                AllPass[K] = False
        Per.append({"text": Text.strip(), "pass": P, "null": N, "fail": len(Elig) - P - N})
    return {"n": len(Elig), "per": Per, "all_pass": sum(AllPass),
            "all_pass_tickers": [I["ticker"] for I, A in zip(Elig, AllPass) if A],
            "with_null": sum(AnyNull)}


def extremes(Data: dict, Column: str, N: int = 10) -> dict:
    """The N lowest and N highest scannable tickers for one column (stored indicator or ratio measure)."""
    Known = {C.lower(): C for C in Data["columns"]}
    if Column.lower() not in Known:
        raise ExploreError(f"unknown column {Column!r} for --show")
    Col = Known[Column.lower()]
    Rows = sorted(((I["values"][Col], I["ticker"], I["date"], I["category"]) for I in eligible(Data) if I["values"].get(Col) is not None))
    return {"column": Col, "n": len(Rows), "low": Rows[:N], "high": Rows[::-1][:N]}


def lists(Data: dict) -> dict:
    Info = Data["info"]
    return {
        "stale": [(I["ticker"], I["group"], I["date"], I["behind"]) for I in Info if I["status"] == "stale"],
        "not_up_to_date": [I["ticker"] for I in eligible(Data) if not I["clean"]],
        "no_benchmark": [I["ticker"] for I in eligible(Data) if I["bench_blank"]],
        "excluded": [I["ticker"] for I in Info if I["status"] == "excluded"],
        "no_daily_bars": [I["ticker"] for I in Info if I["status"] == "no_daily_bars"],
    }


def _f(V) -> str:
    return "" if V is None else f"{V:.4g}"


def report(Data: dict, Conditions: list | None = None, Out=print, Show: list | None = None) -> None:
    Info = Data["info"]
    Count = {}
    for I in Info:
        Count[I["status"]] = Count.get(I["status"], 0) + 1
    Out(f"FinScan ut_scan - read-only exploration   as-of: {Data['as_of']}   default parameter set: {Data['label']}")
    Out(f"Tickers: {len(Info)}   scannable: {Count.get('ok', 0)}   excluded: {Count.get('excluded', 0)}   "
        f"stale: {Count.get('stale', 0)}   no daily bars: {Count.get('no_daily_bars', 0)}")
    Elig = eligible(Data)
    Out(f"Scannable with indicators not up to date (dirty or old calc version): {sum(1 for I in Elig if not I['clean'])}")
    Out(f"Scannable with blank or self benchmark (Beta252 would be missing): {sum(1 for I in Elig if I['bench_blank'])}")
    L = lists(Data)
    Out("")
    if L["stale"]:
        Out("Stale (ticker, group, last date, sessions behind): " + "; ".join(f"{T} {G} {D} -{B}" for T, G, D, B in L["stale"]))
    for Key, Text in (("not_up_to_date", "Indicators not up to date"), ("no_benchmark", "Blank or self benchmark"),
                      ("excluded", "Excluded"), ("no_daily_bars", "No daily bars")):
        if L[Key]:
            Out(f"{Text}: " + ", ".join(L[Key][:40]) + (f" ... (+{len(L[Key]) - 40})" if len(L[Key]) > 40 else ""))
    Out("")
    Out("Groups (ticker suffix): tickers / newest date / stale")
    for G in sorted({I["group"] for I in Info}):
        Mem = [I for I in Info if I["group"] == G]
        Ds = Data["group_dates"].get(G, [])
        Out(f"  {G:8} {len(Mem):4}  newest {Ds[-1] if Ds else '-':10}  stale {sum(1 for I in Mem if I['status'] == 'stale')}")
    Out("")
    Out("Scannable by category:")
    Cat = {}
    for I in Elig:
        Cat[I["category"]] = Cat.get(I["category"], 0) + 1
    for K in sorted(Cat):
        Out(f"  {K or '(blank)':28} {Cat[K]}")
    Out("")
    Out(f"{'indicator':12}{'have':>6}{'NULL':>6}{'min':>10}{'p5':>10}{'p25':>10}{'median':>10}{'p75':>10}{'p95':>10}{'max':>10}")
    for R in indicator_table(Data):
        Out(f"{R['column']:12}{R['have']:6}{R['null']:6}" + "".join(f"{_f(R.get(K)):>10}" for K in ("min", "p5", "p25", "p50", "p75", "p95", "max")))
    Out("")
    Out("Ratio measures (computed here from stored values): " + ", ".join(f"{K}={N}/{D}" + ("-1" if M else "") for K, (N, D, M) in DERIVED.items()))
    for Col in Show or []:
        E = extremes(Data, Col)
        Out("")
        Out(f"{E['column']}: {E['n']} values; 10 lowest, then 10 highest (ticker, last date, category)")
        for Title, Rows in (("lowest", E["low"]), ("highest", E["high"])):
            Out(f"  {Title}: " + "; ".join(f"{T} {_f(V)} ({D}, {C})" for V, T, D, C in Rows))
    if Conditions:
        T = trial(Data, Conditions)
        Out("")
        Out(f"Trial conditions on {T['n']} scannable tickers (not rules; nothing is saved):")
        for P in T["per"]:
            Out(f"  {P['text']:28} pass {P['pass']:5}  fail {P['fail']:5}  NULL {P['null']:5}")
        Out(f"  ALL together: pass {T['all_pass']}   (tickers with a NULL in any condition: {T['with_null']})")
        Show = T["all_pass_tickers"][:30]
        if Show:
            Out("  first passing tickers: " + ", ".join(Show) + (" ..." if len(T["all_pass_tickers"]) > 30 else ""))


# ---------------------------------------------------------------- housekeeping of scan snapshots (writes; asks before deleting)
class HousekeepingError(RuntimeError):
    pass


def parse_age(Text) -> int:
    """'90d' or '90' -> 90 days; at least 1."""
    T = str(Text).strip().lower()
    T = T[:-1] if T.endswith("d") else T
    if not T.isdigit() or int(T) < 1:
        raise HousekeepingError(f"bad age {Text!r}; use e.g. 90d (a whole number of days, at least 1)")
    return int(T)


def set_pinned(Conn, Sid: int, Pinned: bool) -> None:
    if Conn.execute("SELECT 1 FROM scan_snapshots WHERE id=?", (Sid,)).fetchone() is None:
        raise HousekeepingError(f"no snapshot {Sid}")
    with Conn:
        Conn.execute("UPDATE scan_snapshots SET pinned=? WHERE id=?", (1 if Pinned else 0, Sid))


def prune_plan(Conn, Days: int, Today: date | None = None) -> dict:
    Today = Today or datetime.now(timezone.utc).date()
    Cut = (Today - timedelta(days=Days)).isoformat()
    Old = [dict(R) for R in Conn.execute(
        "SELECT id, as_of_date, created_utc, pinned, scored, skipped FROM scan_snapshots WHERE as_of_date < ? ORDER BY id", (Cut,))]
    return {"cutoff": Cut, "delete": [R for R in Old if not R["pinned"]], "kept_pinned": [R for R in Old if R["pinned"]]}


def delete_apply(Conn, Rows: list, BackupDir: Path, Stem: str = "datalayer", Log=print) -> dict:
    """Backup first, then delete the given UNPINNED snapshots (rows from a plan) in one transaction. Does NOT ask: main() asks."""
    import dl_ops
    if not Rows:
        return {"deleted": 0, "backup": None}
    Dest = dl_ops.backup_db(Conn, Path(BackupDir), Stem, 999)
    Log(f"Backup: {Dest}")
    Done = 0
    Conn.execute("BEGIN IMMEDIATE")
    try:
        for R in Rows:
            if Conn.execute("SELECT pinned FROM scan_snapshots WHERE id=?", (R["id"],)).fetchone()[0]:
                continue
            for T in ("scan_results", "scan_skipped", "scan_info", "scan_test_values"):
                Conn.execute(f"DELETE FROM {T} WHERE snapshot_id=?", (R["id"],))
            Conn.execute("DELETE FROM scan_snapshots WHERE id=? AND pinned=0", (R["id"],))
            Done += 1
        Conn.commit()
    except BaseException:
        Conn.rollback()
        raise
    return {"deleted": Done, "backup": str(Dest)}


def prune_apply(Conn, Days: int, BackupDir: Path, Stem: str = "datalayer", Today: date | None = None, Log=print) -> dict:
    """Backup first, then delete the old unpinned snapshots in one transaction. Does NOT ask: main() asks."""
    Plan = prune_plan(Conn, Days, Today)
    if not Plan["delete"]:
        return {**Plan, "deleted": 0, "backup": None}
    return {**Plan, **delete_apply(Conn, Plan["delete"], BackupDir, Stem, Log)}


def snapshot_list(Conn) -> list:
    """Every snapshot, oldest first, with the number of stored rows (results + skipped + info + test values)."""
    Out = []
    for R in Conn.execute("SELECT id, as_of_date, created_utc, set_name, set_version, scan_version, scored, skipped, pinned "
                          "FROM scan_snapshots ORDER BY id"):
        D = dict(R)
        D["rows"] = sum(Conn.execute(f"SELECT COUNT(*) FROM {T} WHERE snapshot_id=?", (D["id"],)).fetchone()[0]
                        for T in ("scan_results", "scan_skipped", "scan_info", "scan_test_values"))
        Out.append(D)
    return Out


def delete_plan(Conn, Ids: list) -> dict:
    Ids = sorted(set(Ids))
    Rows = {R["id"]: dict(R) for R in Conn.execute(
        "SELECT id, as_of_date, created_utc, pinned, scored, skipped FROM scan_snapshots WHERE id IN (%s)" % ",".join("?" * len(Ids)), Ids)}
    Missing = [I for I in Ids if I not in Rows]
    Pinned = [I for I in Ids if I in Rows and Rows[I]["pinned"]]
    return {"missing": Missing, "pinned": Pinned, "delete": [Rows[I] for I in Ids if I in Rows and not Rows[I]["pinned"]], "kept_pinned": []}


def keep_newest_plan(Conn, N: int) -> dict:
    """Unpinned snapshots ranked newest first by id; all beyond the first N are to be deleted. Pinned ones are never counted or deleted."""
    Rows = [dict(R) for R in Conn.execute(
        "SELECT id, as_of_date, created_utc, pinned, scored, skipped FROM scan_snapshots WHERE pinned=0 ORDER BY id DESC")]
    Pinned = [dict(R) for R in Conn.execute(
        "SELECT id, as_of_date, created_utc, pinned, scored, skipped FROM scan_snapshots WHERE pinned=1 ORDER BY id")]
    return {"kept": Rows[:N], "delete": sorted(Rows[N:], key=lambda R: R["id"]), "kept_pinned": Pinned, "missing": [], "pinned": []}


def print_snapshot_list(Rows: list) -> None:
    print(f"Scan snapshots: {len(Rows)}")
    if not Rows:
        return
    print(" id  as-of       created (UTC)        profile              engine  scored skipped  rows    pinned")
    for R in Rows:
        print(f"{R['id']:>3}  {R['as_of_date']}  {R['created_utc'][:19]}  {(R['set_name'] + ' v' + str(R['set_version'])):<20} "
              f"{(R['scan_version'] or '-'):<6} {R['scored']:>6} {R['skipped']:>7} {R['rows']:>7}  {'pinned' if R['pinned'] else '-'}")


def ask_yes(Question: str, Input=input) -> bool:
    """True only for the answer 'yes'. Anything else, or no answer at all (no keyboard), is a no."""
    try:
        return Input(Question).strip().lower() == "yes"
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def list_main(Args) -> int:
    """--list: read-only (database opened with mode=ro)."""
    Conn = open_readonly(Args.db)
    try:
        if Conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_test_values'").fetchone() is None or \
                Conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_snapshots'").fetchone() is None:
            raise HousekeepingError("scan tables are missing; run: python scan.py --init")
        print_snapshot_list(snapshot_list(Conn))
    finally:
        Conn.close()
    return 0


def compare_snapshots(Conn, Old: int, New: int, Top: int = 10, Out=print) -> dict:
    """Read-only comparison of two scan snapshots (any profiles; scores are only comparable within one profile)."""
    import scan_store
    try:
        O, N = scan_store.load_snapshot(Conn, Old), scan_store.load_snapshot(Conn, New)
    except scan_store.ScanStoreError as Exc:
        raise HousekeepingError(str(Exc)) from None
    for Tag, Sid, S in (("old", Old, O), ("new", New, N)):
        Out(f"{Tag} {Sid}: {S['set_name']} v{S['set_version']} as-of {S['as_of_date']} engine {S['scan_version'] or '-'} scored {S['scored']} skipped {S['skipped']}")
    if (O["set_name"], O["set_version"]) != (N["set_name"], N["set_version"]):
        Out("Different profiles: scores and ranks are not comparable.")
    Ro, Rn = {R["ticker"]: R for R in O["results"]}, {R["ticker"]: R for R in N["results"]}
    OnlyO, OnlyN = sorted(set(Ro) - set(Rn)), sorted(set(Rn) - set(Ro))
    Out(f"only in old: {len(OnlyO)} {OnlyO[:15]}")
    Out(f"only in new: {len(OnlyN)} {OnlyN[:15]}")
    if O.get("converted") != N.get("converted"):
        Out("One of the two was stored on a 0-100 scale; both are compared here as 0-1.")
    Both = sorted(set(Ro) & set(Rn))
    Key = lambda R: (round(R["score"], 6), R["rank"], R["flags"], R["bar_date"], R["close"])
    Diff = [(T, Ro[T], Rn[T]) for T in Both if Key(Ro[T]) != Key(Rn[T])]
    Diff.sort(key=lambda X: -abs((X[2]["score"] or 0) - (X[1]["score"] or 0)))
    Out(f"in both: {len(Both)}; changed (score, rank, flags, bar date or close): {len(Diff)}")
    for T, A, B in Diff[:Top]:
        Out(f"  {T:10} score {A['score']:.4f} -> {B['score']:.4f}  rank {A['rank']} -> {B['rank']}  bar {A['bar_date']} -> {B['bar_date']}  close {A['close']} -> {B['close']}"
            + (f"  flags {A['flags']!r} -> {B['flags']!r}" if A["flags"] != B["flags"] else ""))
    So, Sn = dict(O["skipped_rows"]), dict(N["skipped_rows"])
    Ch = sorted(T for T in set(So) | set(Sn) if So.get(T) != Sn.get(T))
    Out(f"skipped changes: {len(Ch)} {[(T, So.get(T), Sn.get(T)) for T in Ch[:10]]}")
    OT, NT = [R["ticker"] for R in O["results"][:30]], [R["ticker"] for R in N["results"][:30]]
    Same = OT == NT
    Out("top 30 identical and in the same order" if Same else f"top 30 differ: left {[T for T in OT if T not in NT]} entered {[T for T in NT if T not in OT]}"
        + ("" if sorted(OT) != sorted(NT) else " (same names, different order)"))
    return {"only_old": OnlyO, "only_new": OnlyN, "changed": [T for T, _, _ in Diff], "skipped_changed": Ch, "top_same": Same}


def compare_main(Args) -> int:
    """--compare: read-only (database opened with mode=ro)."""
    Conn = open_readonly(Args.db)
    try:
        if Conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_snapshots'").fetchone() is None:
            raise HousekeepingError("scan tables are missing; run: python scan.py --init")
        if Args.top < 0:
            raise HousekeepingError("--top must be 0 or more")
        compare_snapshots(Conn, Args.compare[0], Args.compare[1], Args.top)
    finally:
        Conn.close()
    return 0


def housekeeping_main(Args, Input=input) -> int:
    import dl_ops
    import scan_store
    Db = Path(Args.db).resolve()
    if not Db.is_file():
        raise ExploreError(f"database not found: {Db}")
    Conn = dl_db.connect(Db)
    try:
        if not scan_store.ready(Conn):
            raise HousekeepingError("scan tables are missing; run: python scan.py --init")
        if Args.pin is not None or Args.unpin is not None:
            Sid = Args.pin if Args.pin is not None else Args.unpin
            set_pinned(Conn, Sid, Args.pin is not None)
            print(f"Snapshot {Sid} {'pinned' if Args.pin is not None else 'unpinned'}.")
            return 0
        if Args.delete or Args.keep_newest is not None:
            if Args.delete:
                P = delete_plan(Conn, Args.delete)
                if P["missing"]:
                    raise HousekeepingError(f"no snapshot {', '.join(map(str, P['missing']))}; nothing deleted")
                if P["pinned"]:
                    raise HousekeepingError(f"snapshot {', '.join(map(str, P['pinned']))} is pinned; unpin it first (--unpin ID); nothing deleted")
                print(f"Snapshots named: {len(P['delete'])}")
            else:
                if Args.keep_newest < 1:
                    raise HousekeepingError("--keep-newest needs a number of at least 1")
                P = keep_newest_plan(Conn, Args.keep_newest)
                print(f"Keeping the newest {Args.keep_newest} unpinned snapshot(s); older unpinned: {len(P['delete'])}")
                for R in P["kept_pinned"]:
                    print(f"  kept (pinned) {R['id']}  as-of {R['as_of_date']}")
            for R in P["delete"]:
                print(f"  to delete  {R['id']}  as-of {R['as_of_date']}  scored {R['scored']}  skipped {R['skipped']}")
            if not P["delete"]:
                print("Nothing to delete.")
                return 0
            if Args.dry_run:
                print("Dry run: nothing deleted.")
                return 0
            if not Args.yes and not ask_yes(f"Delete these {len(P['delete'])} snapshot(s)? A backup is made first. Type yes to continue: ", Input):
                print("Cancelled. Nothing deleted, no backup made.")
                return 0
            with dl_ops.run_lock(dl_db.project_root(Db) / "download.lock", 12.0, print):
                R = delete_apply(Conn, P["delete"], dl_db.project_root(Db) / "backups", Db.stem)
            print(f"Deleted {R['deleted']} snapshot(s).")
            return 0
        if Args.older_than is None:
            raise HousekeepingError("--prune needs --older-than, e.g. --older-than 90d (there is no default age)")
        Days = parse_age(Args.older_than)
        P = prune_plan(Conn, Days)
        print(f"Snapshots with as-of date before {P['cutoff']} and not pinned: {len(P['delete'])}")
        for R in P["delete"]:
            print(f"  to delete  {R['id']}  as-of {R['as_of_date']}  scored {R['scored']}  skipped {R['skipped']}")
        for R in P["kept_pinned"]:
            print(f"  kept (pinned) {R['id']}  as-of {R['as_of_date']}")
        if not P["delete"]:
            print("Nothing to delete.")
            return 0
        if Args.dry_run:
            print("Dry run: nothing deleted.")
            return 0
        if not Args.yes and not ask_yes(f"Delete these {len(P['delete'])} snapshot(s)? A backup is made first. Type yes to continue: ", Input):
            print("Cancelled. Nothing deleted, no backup made.")
            return 0
        with dl_ops.run_lock(dl_db.project_root(Db) / "download.lock", 12.0, print):
            R = prune_apply(Conn, Days, dl_db.project_root(Db) / "backups", Db.stem)
        print(f"Deleted {R['deleted']} snapshot(s) older than {R['cutoff']}; pinned kept: {len(R['kept_pinned'])}.")
        return 0
    finally:
        Conn.close()


def main(Argv=None, Input=input) -> int:
    A = HelpParser(description="Exploration of stored indicators (read-only) and housekeeping of scan snapshots", examples="""  python ut_scan.py --list
  python ut_scan.py --compare 34 35
  python ut_scan.py --show Beta252 --show ATR_pct
  python ut_scan.py --try "RSI14<30" --as-of 2026-12-24
  python ut_scan.py --pin 35
  python ut_scan.py --prune --older-than 90d --dry-run
""")
    A.add_argument("--db", default=dl_db.DEFAULT_DB)
    A.add_argument("--as-of", default=None, help="YYYY-MM-DD; default = latest data")
    A.add_argument("--try", dest="tries", action="append", default=[], help='trial condition, e.g. "RSI14<30" or "close>SMA50"; repeatable')
    A.add_argument("--show", action="append", default=[], help="list the 10 lowest and 10 highest tickers of a column, e.g. Beta252 or ATR_pct; repeatable")
    A.add_argument("--depth", type=int, default=10, help="usable rows per ticker used to count sessions (default 10)")
    H = A.add_argument_group("housekeeping of scan snapshots (writes; deleting asks first)")
    H.add_argument("--pin", type=int, metavar="ID")
    H.add_argument("--unpin", type=int, metavar="ID")
    H.add_argument("--list", action="store_true", help="show every scan snapshot with its id, date, profile, engine, counts and pin (read-only)")
    H.add_argument("--compare", type=int, nargs=2, metavar=("OLD", "NEW"), help="compare two snapshots (read-only): added/removed tickers, changed scores, ranks, flags, skipped list, top 30")
    H.add_argument("--top", type=int, default=10, help="--compare: how many changed tickers to show (default 10)")
    H.add_argument("--delete", type=int, nargs="+", metavar="ID", help="delete the named snapshots after you answer yes (backup first; pinned are refused)")
    H.add_argument("--keep-newest", type=int, nargs="?", const=30, default=None, metavar="N",
                   help="delete all but the newest N unpinned snapshots (N=30 if omitted) after you answer yes (backup first)")
    H.add_argument("--prune", action="store_true", help="delete old unpinned snapshots after you answer yes (backup first)")
    H.add_argument("--older-than", default=None, help="prune: age in days, e.g. 90d (required, no default)")
    H.add_argument("--dry-run", action="store_true", help="prune/delete/keep-newest: list only, never ask, never delete")
    H.add_argument("--yes", action="store_true", help="prune/delete/keep-newest: do not ask (for scripts)")
    Args = A.parse_args(Argv)
    try:
        Used = [Args.pin is not None, Args.unpin is not None, Args.prune, bool(Args.delete), Args.keep_newest is not None, Args.list, bool(Args.compare)]
        if sum(Used) > 1:
            raise HousekeepingError("use only one of --list, --compare, --pin, --unpin, --delete, --keep-newest, --prune")
        if Args.top != 10 and not Args.compare:
            raise HousekeepingError("--top only goes with --compare")
        if any(Used):
            if Args.tries or Args.show or Args.as_of:
                raise HousekeepingError("housekeeping cannot be combined with --try, --show or --as-of")
            if Args.older_than and not Args.prune:
                raise HousekeepingError("--older-than only goes with --prune")
            if Args.compare:
                if Args.dry_run or Args.yes or Args.older_than:
                    raise HousekeepingError("--compare takes no other option except --db and --top")
                return compare_main(Args)
            if Args.list:
                if Args.dry_run or Args.yes or Args.older_than:
                    raise HousekeepingError("--list takes no other option except --db")
                return list_main(Args)
            return housekeeping_main(Args, Input)
        if Args.older_than or Args.dry_run or Args.yes:
            raise HousekeepingError("--older-than only goes with --prune; --dry-run and --yes only go with --prune, --delete or --keep-newest")
        if Args.as_of:
            date.fromisoformat(Args.as_of)
        Conn = open_readonly(Args.db)
        try:
            Data = collect(Conn, Args.as_of, max(2, Args.depth))
        finally:
            Conn.close()
        for T in Args.tries:
            parse_condition(T, Data["columns"])
        for C in Args.show:
            extremes(Data, C)
        report(Data, Args.tries, Show=Args.show)
    except (HousekeepingError, ValueError) as Exc:
        A.error(str(Exc))
    except ExploreError as Exc:
        A.error(str(Exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
