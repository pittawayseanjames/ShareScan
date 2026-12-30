"""ut_setting.py - show or change one row of the settings table, with a dry run and an optional backup.

  python ut_setting.py --show [--name PREFIX]                    list settings
  python ut_setting.py --set --name NAME --value VALUE          dry run
  python ut_setting.py --set --name NAME --value VALUE --apply  change one row
  Add --backup to take a database backup first.

Only existing settings can be changed (unknown names are refused). fallback_order_* values are checked against the known
provider names. Prices (bars) and tickers are never touched.
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import sqlite3
import sys
from pathlib import Path

import dl_db
import dl_ops

PROVIDERS = {"STOOQ", "AKSHARE", "ALPHAVANTAGE", "FT", "SPARCERO", "TWELVEDATA", "EODHD"}


def clean_value(Name: str, Value: str) -> str:
    if not Name.startswith("fallback_order"):
        return Value
    Items = [X.strip().upper() for X in Value.split(",") if X.strip()]
    Bad = [X for X in Items if X not in PROVIDERS]
    if Bad:
        raise ValueError(f"Unknown provider(s) {Bad}. Known: {sorted(PROVIDERS)}")
    if len(set(Items)) != len(Items):
        raise ValueError("A provider is listed twice.")
    return ",".join(Items)


def main(Argv=None) -> int:
    A = HelpParser(description=__doc__, examples="""  python ut_setting.py --show
  python ut_setting.py --show --name fallback_order
  python ut_setting.py --set --name fallback_order_daily --value STOOQ,YAHOO
  python ut_setting.py --set --name fallback_order_daily --value STOOQ,YAHOO --apply --backup
""")
    Sub = A.add_subparsers(dest="cmd", required=True)
    Show = Sub.add_parser("show", help="list settings, optionally by prefix", examples="  python ut_setting.py --show --name fallback_order")
    add_input(Show, "name", required=False, help="setting name or prefix")
    Set = Sub.add_parser("set", help="change one setting", examples="  python ut_setting.py --set --name fallback_order_daily --value STOOQ,YAHOO --apply --backup")
    add_input(Set, "name", help="setting name")
    add_input(Set, "value", help="new setting value")
    A.add_argument("--apply", action="store_true")
    A.add_argument("--backup", action="store_true", help="Make a database backup before applying")
    A.add_argument("--db", default=dl_db.DEFAULT_DB)
    for Child in (Show, Set):
        Child.add_argument("--apply", action="store_true", default=argparse.SUPPRESS)
        Child.add_argument("--backup", action="store_true", default=argparse.SUPPRESS)
        Child.add_argument("--db", default=argparse.SUPPRESS)
    O = A.parse_args(Argv)
    if O.cmd == "show" and (O.apply or O.backup):
        A.error("--apply and --backup only go with --set")
    if O.backup and not O.apply:
        A.error("--backup requires --apply")
    Conn = sqlite3.connect(dl_db.need_db(O.db), timeout=30)
    if O.cmd == "show":
        for N, V in Conn.execute("SELECT name, value FROM settings WHERE name LIKE ? ORDER BY name", ((O.name or "") + "%",)):
            print(f"{N} = {V}")
        return 0
    if not O.name or O.value is None:
        A.error("--set needs --name and --value")
    Row = Conn.execute("SELECT value FROM settings WHERE name=?", (O.name,)).fetchone()
    if Row is None:
        A.error(f"No setting named {O.name!r}. Nothing written.")
    try:
        New = clean_value(O.name, O.value)
    except ValueError as Exc:
        A.error(str(Exc))
    print(f"{O.name}: {Row[0]!r} -> {New!r}")
    if New == Row[0]:
        print("Already that value: nothing to do.")
        return 0
    if not O.apply:
        print("Dry run: nothing written. Add --apply.")
        return 0
    Root = dl_db.project_root(O.db)
    try:
        with dl_ops.run_lock(Root / "download.lock", 12.0, print):
            Backup = dl_ops.backup_db(Conn, Root / "backups", Path(O.db).stem, 999) if O.backup else None
            with Conn:
                Cur = Conn.execute("UPDATE settings SET value=? WHERE name=?", (New, O.name))
                if Cur.rowcount != 1:
                    raise SystemExit("Expected to change exactly one row: rolled back.")
    except dl_ops.LockError as Exc:
        print(f"Not started: {Exc}")
        return 2
    Now = Conn.execute("SELECT value FROM settings WHERE name=?", (O.name,)).fetchone()[0]
    print(f"Written and read back: {O.name} = {Now!r}.")
    if Backup is not None:
        print(f"Backup: {Backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

