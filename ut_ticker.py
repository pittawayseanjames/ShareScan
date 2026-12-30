"""ut_ticker.py - export the whole universe (excluded tickers included) and import it back. Never downloads, never touches bars.

  python ut_ticker.py --export                         write every ticker, excluded ones too, to ut_ticker_export_<time>.csv
  python ut_ticker.py --export mine.csv [--force]      write to a chosen file (--force overwrites an existing one)
  python ut_ticker.py --import mine.csv                dry run: validate and show what would change, write nothing
  python ut_ticker.py --import mine.csv --apply        back up, then apply
  python ut_ticker.py --import mine.csv --apply --force   allow a file that leaves out more than half of the active tickers

The file is the WHOLE universe. On import:
  - an empty file, a file without a Ticker column, or a file without tickers is an error and nothing changes;
  - a ticker in the table but not in the file is marked excluded=1 and nothing else about it changes;
  - a ticker in the file is updated from the file; a column that is absent from the file leaves that field alone;
  - ISIN column (optional): blank or a valid 12-character ISIN with its check digit; a bad one is an error and nothing changes.
    Providers that need an ISIN (Sparcero) use only tickers whose ISIN is set.
  - Excluded column: 1 excludes, 0 includes, blank keeps the current setting (new tickers start at 0).
--apply also rewrites universe.csv (every ticker, excluded included) and excluded.csv next to the database, because the
downloader reloads the tickers table from those two files on every run. The old copies are kept as .bak_<time>.
"""
from ut_cli import HelpParser, add_input
import argparse
import csv
import os
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import dl_db
import dl_ops

COLS = (("Ticker", "ticker"), ("Name", "name"), ("Category", "category"), ("Currency", "currency"),
        ("Price_Unit", "price_unit"), ("Instrument_Type", "instrument_type"), ("Sector", "sector"),
        ("Benchmark", "benchmark"), ("PeerGroup", "peer_group"), ("ISIN", "isin"))
FIELDS = tuple(K for _, K in COLS[1:])
ALL = FIELDS + ("excluded",)
MAX_LINES = 40
DROP_LIMIT = 0.5
BLANK_LIMIT = 20
YES, NO = {"1", "true", "yes", "y", "x"}, {"0", "false", "no", "n"}


def clean(Field: str, Value: str) -> str:
    V = (Value or "").strip()
    if Field == "currency":
        return V.upper()
    if Field == "benchmark":
        return V.upper()
    if Field == "isin":
        return V.upper()
    if Field == "price_unit":
        return dl_db.normalise_unit(V)
    return V


def read_file(Path_: Path):
    """(rows in file order {ticker: {field: value}}, columns present, errors, warnings)."""
    Errors, Warns = [], []
    if not Path_.is_file():
        return {}, set(), [f"File not found: {Path_}"], Warns
    if Path_.stat().st_size == 0 or not Path_.read_text(encoding="utf-8-sig", errors="replace").strip():
        return {}, set(), ["The file is empty."], Warns
    try:
        Raw = pd.read_csv(Path_, keep_default_na=False, na_values=[""], dtype=str, encoding="utf-8-sig").fillna("")
    except Exception as Exc:
        return {}, set(), [f"Cannot read {Path_}: {Exc}"], Warns
    Raw.columns = [str(C).strip() for C in Raw.columns]
    if "Ticker" not in Raw.columns:
        return {}, set(), ["The file needs a Ticker column."], Warns
    Raw["Ticker"] = Raw["Ticker"].str.strip().str.upper()
    Raw = Raw[(Raw["Ticker"] != "") & (Raw["Ticker"] != "TICKER")]
    if Raw.empty:
        return {}, set(), ["The file has no tickers."], Warns
    Dups = sorted(set(Raw["Ticker"][Raw["Ticker"].duplicated()]))
    if Dups:
        Warns.append("Duplicate tickers (first row kept): " + ", ".join(Dups[:20]) + (" ..." if len(Dups) > 20 else ""))
        Raw = Raw.drop_duplicates("Ticker")
    Present = {K for H, K in COLS[1:] if H in Raw.columns}
    Rows, BadFlag = {}, []
    for R in Raw.to_dict("records"):
        Row = {K: clean(K, R[H]) for H, K in COLS[1:] if H in Raw.columns}
        if "Excluded" in Raw.columns:
            V = str(R["Excluded"]).strip().lower()
            if V == "":
                Row["excluded"] = None
            elif V in YES:
                Row["excluded"] = 1
            elif V in NO:
                Row["excluded"] = 0
            else:
                BadFlag.append(f"{R['Ticker']}={R['Excluded']!r}")
        Rows[R["Ticker"]] = Row
    BadIsin = [f"{T}={R['isin']!r}" for T, R in Rows.items() if R.get("isin") and not dl_db.clean_isin(R["isin"])]
    if BadIsin:
        Errors.append("ISIN fails the format or check digit (clear the cell or correct it): " + ", ".join(BadIsin[:20]) + (" ..." if len(BadIsin) > 20 else ""))
    if BadFlag:
        Errors.append("Excluded must be 1, 0 or blank: " + ", ".join(BadFlag[:20]))
    return Rows, Present, Errors, Warns


def current_tickers(Conn) -> dict:
    return {R["ticker"]: {F: (R[F] if F == "excluded" else (R[F] or "")) for F in ALL}
            for R in Conn.execute("SELECT * FROM tickers ORDER BY rowid")}


def build_state(Old: dict, Rows: dict):
    """The tickers table after the import: file tickers first (file order), then the ones the file left out, excluded."""
    New = {}
    for T, Row in Rows.items():
        Was = Old.get(T)
        S = {F: (Row[F] if F in Row else (Was[F] if Was else "")) for F in FIELDS}
        Flag = Row.get("excluded")
        S["excluded"] = Flag if Flag is not None else (Was["excluded"] if Was else 0)
        New[T] = S
    Left = [T for T in Old if T not in Rows]
    for T in Left:
        New[T] = dict(Old[T], excluded=1)
    return New, Left


def diff(Old: dict, New: dict):
    Added = [T for T in New if T not in Old]
    Changed = [(T, F, Old[T][F], New[T][F]) for T in New if T in Old for F in ALL if (Old[T][F] or "") != (New[T][F] or "")]
    return Added, Changed


def clip(Items: list) -> list:
    return Items[:MAX_LINES] + ([f"... and {len(Items) - MAX_LINES} more"] if len(Items) > MAX_LINES else [])


def benchmark_warnings(New: dict) -> list:
    Active = {T: R for T, R in New.items() if not R["excluded"]}
    Bad = sorted(T for T, R in Active.items() if R["benchmark"] and R["benchmark"] != T and R["benchmark"] not in New)
    Self = sorted(T for T, R in Active.items() if not R["benchmark"] or R["benchmark"] == T)
    Out = []
    if Bad:
        Out.append("Benchmark not in the universe: " + ", ".join(T + "->" + Active[T]["benchmark"] for T in Bad[:20]) + (" ..." if len(Bad) > 20 else ""))
    if Self:
        Out.append(f"{len(Self)} active ticker(s) have a blank or self benchmark (Beta252 will be missing).")
    return Out


def report(Old, New, Left, Warns, Conn, Log):
    Added, Changed = diff(Old, New)
    NewlyEx = [T for T in Left if not Old[T]["excluded"]]
    Flags = [(T, A, B) for T, F, A, B in Changed if F == "excluded" and T not in Left]
    Fields = [C for C in Changed if C[1] != "excluded"]
    Blanked = [C for C in Fields if C[2] and not C[3]]
    Have = {R[0] for R in Conn.execute("SELECT DISTINCT ticker FROM bars")} if NewlyEx else set()
    Log(f"Table now: {len(Old)} tickers ({sum(1 for R in Old.values() if R['excluded'])} excluded). "
        f"After import: {len(New)} tickers ({sum(1 for R in New.values() if R['excluded'])} excluded).")
    Log(f"Added: {len(Added)}")
    for L in clip([f"  {T}  {New[T]['category']}  {New[T]['name']}" for T in Added]):
        Log(L)
    Log(f"Left out of the file, marked excluded: {len(NewlyEx)} (already excluded: {len(Left) - len(NewlyEx)})")
    for L in clip([f"  {T}  {Old[T]['category']}  {Old[T]['name']}" + ("  (bars kept)" if T in Have else "") for T in NewlyEx]):
        Log(L)
    Log(f"Excluded flag changed by the file: {len(Flags)}")
    for L in clip([f"  {T}  excluded: {A} -> {B}" for T, A, B in Flags]):
        Log(L)
    Log(f"Changed fields: {len(Fields)}  (blanked: {len(Blanked)})")
    for L in clip([f"  {T}  {F}: {A!r} -> {B!r}" for T, F, A, B in Fields]):
        Log(L)
    Twins = {}
    for T, R in New.items():
        if R["isin"] and not R["excluded"]:
            Twins.setdefault((R["isin"], R["currency"].upper()), []).append(T)
    Same = [f"{I} {C or '-'}: {', '.join(Ts)}" for (I, C), Ts in Twins.items() if len(Ts) > 1]
    if Same:
        Warns = Warns + ["Active tickers sharing one ISIN and currency (a second line should differ in currency): " + "; ".join(Same[:10])]
    for W in Warns + benchmark_warnings(New):
        Log(f"Warning: {W}")
    return Added, NewlyEx, Blanked


def write_csv(Path_: Path, Header: list, Rows: list) -> None:
    Tmp = Path_.with_name(Path_.name + ".tmp")
    with open(Tmp, "w", newline="", encoding="utf-8") as Fh:
        W = csv.writer(Fh, lineterminator="\r\n")
        W.writerow(Header)
        W.writerows(Rows)
    os.replace(Tmp, Path_)


def export_all(DbPath: Path, Dest: Path, Force: bool, Log=print) -> int:
    if not DbPath.is_file():
        Log(f"Database not found: {DbPath}")
        return 1
    if Dest.exists() and not Force:
        Log(f"Refused: {Dest} exists. Choose another name or add --force.")
        return 1
    Conn = sqlite3.connect(f"file:{DbPath}?mode=ro", uri=True)
    Conn.row_factory = sqlite3.Row
    try:
        Rows = Conn.execute("SELECT * FROM tickers ORDER BY rowid").fetchall()
    except sqlite3.Error as Exc:
        Log(f"Cannot read the tickers table: {Exc}")
        return 1
    finally:
        Conn.close()
    if not Rows:
        Log("The tickers table is empty: nothing to export.")
        return 1
    Dest.parent.mkdir(parents=True, exist_ok=True)
    write_csv(Dest, [H for H, _ in COLS] + ["Excluded"], [[(R[K] if K in R.keys() else "") or "" for _, K in COLS] + [int(R["excluded"] or 0)] for R in Rows])
    Log(f"Exported {len(Rows)} tickers ({sum(1 for R in Rows if R['excluded'])} excluded) to {Dest}")
    return 0


def apply_import(Conn, Root, DbName, Old, New, Log) -> None:
    Stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for Name in ("universe.csv", "excluded.csv"):
        P = Root / Name
        if P.exists():
            shutil.copy2(P, Root / f"{Name}.bak_{Stamp}")
            Log(f"Old {Name} kept as {Name}.bak_{Stamp}")
    Sql = ("INSERT INTO tickers (ticker,name,category,currency,price_unit,instrument_type,sector,benchmark,peer_group,isin,excluded) "
           "VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET name=excluded.name, category=excluded.category, "
           "currency=excluded.currency, price_unit=excluded.price_unit, instrument_type=excluded.instrument_type, "
           "sector=excluded.sector, benchmark=excluded.benchmark, peer_group=excluded.peer_group, isin=excluded.isin, excluded=excluded.excluded")
    Todo = [T for T in New if T not in Old or any((Old[T][F] or "") != (New[T][F] or "") for F in ALL)]
    with Conn:
        Conn.executemany(Sql, [(T, *[New[T][F] for F in FIELDS], New[T]["excluded"]) for T in Todo])
    write_csv(Root / "universe.csv", [H for H, _ in COLS],
              [[T] + [New[T][K] for _, K in COLS[1:]] for T in New])
    write_csv(Root / "excluded.csv", ["Ticker"], [[T] for T in New if New[T]["excluded"]])
    Log("universe.csv (all tickers) and excluded.csv rewritten so the next download keeps this state.")


def main(Argv=None) -> int:
    A = HelpParser(description="Export or import the whole universe, excluded tickers included. No download.", examples="""  python ut_ticker.py --export tickers.csv
  python ut_ticker.py --import tickers.csv
  python ut_ticker.py --import tickers.csv --apply
""")
    A.add_argument("--import", dest="import_file", metavar="FILE", help="import this csv; dry run unless --apply")
    A.add_argument("--export", dest="export_file", nargs="?", const="", metavar="FILE", help="write every ticker to a csv")
    A.add_argument("--root", default=str(Path(__file__).resolve().parent))
    A.add_argument("--db", default=dl_db.DB_NAME)
    A.add_argument("--apply", action="store_true", help="with --import: write; without it nothing is changed")
    A.add_argument("--force", action="store_true",
                   help="--import: allow a file that leaves out more than half of the active tickers or blanks more than "
                        f"{BLANK_LIMIT} fields; --export: overwrite an existing file")
    Args = A.parse_args(Argv)
    Root, Log = Path(Args.root), print
    if bool(Args.import_file) == (Args.export_file is not None):
        Log("Use exactly one of --import FILE or --export.")
        A.print_help()
        return 1
    DbPath = Root / Args.db
    if Args.export_file is not None:
        Dest = Path(Args.export_file).expanduser() if Args.export_file else Root / f"ut_ticker_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        return export_all(DbPath, Dest, Args.force, Log)
    File = Path(Args.import_file).expanduser()
    if not DbPath.is_file():
        Log(f"Database not found: {DbPath}")
        return 1
    Rows, _Present, Errors, Warns = read_file(File)
    if Errors:
        for E in Errors:
            Log(f"Error: {E}")
        Log("Nothing changed.")
        return 1
    Conn = dl_db.connect(DbPath)
    try:
        Old = current_tickers(Conn)
        if not Old:
            Log("Error: the tickers table is empty; load a universe with download.py first. Nothing changed.")
            return 1
        New, Left = build_state(Old, Rows)
        Added, NewlyEx, Blanked = report(Old, New, Left, Warns, Conn, Log)
        if not Args.apply:
            Log("Dry run: nothing was written. Add --apply to import.")
            return 0
        Active = [T for T, R in Old.items() if not R["excluded"]]
        if Active and len(NewlyEx) / len(Active) > DROP_LIMIT and not Args.force:
            Log(f"Refused: the file leaves out {len(NewlyEx)} of {len(Active)} active tickers. Check the file, or add --force.")
            return 1
        if len(Blanked) > BLANK_LIMIT and not Args.force:
            Log(f"Refused: the file would blank {len(Blanked)} fields. Check the file, or add --force.")
            return 1
        S = dl_db.load_settings(Conn)
        try:
            with dl_ops.run_lock(Root / "download.lock", S.f("lock_stale_hours"), Log):
                Log(f"Backup: {dl_ops.backup_db(Conn, Root / 'backups', Path(Args.db).stem, S.i('backup_keep'))}")
                apply_import(Conn, Root, Args.db, Old, New, Log)
        except dl_ops.LockError as Exc:
            Log(f"Not started: {Exc}")
            return 2
        Now = current_tickers(Conn)
        if {T: tuple(R[F] for F in ALL) for T, R in Now.items()} != {T: tuple(R[F] for F in ALL) for T, R in New.items()}:
            Log("Error: the tickers table does not match the plan. Restore the backup above.")
            return 1
        Log(f"Imported: {len(New)} tickers ({sum(1 for R in New.values() if R['excluded'])} excluded). Bars were not touched.")
        if Added:
            Log("Download the new tickers with:")
            Log("  python download.py --tickers " + ",".join(Added))
        return 0
    finally:
        Conn.close()


if __name__ == "__main__":
    sys.exit(main())
