"""dl_migrate.py - additive SQLite migration for the indicator catalogue (Delivery 1, Step 2).

  python dl_migrate.py --check                 show what would change; opens the database read-only
  python dl_migrate.py                         back up, then migrate (one transaction, safe to repeat)
  python dl_migrate.py --drop-legacy-calc --yes-i-have-a-backup
                                               back up, then drop the old calc and calc_state tables

What migrate() does, all in ONE transaction (any failure rolls everything back):
  1. Adds one REAL column per catalogue indicator (dl_indicators.ALL_COLUMNS) to bars. Existing
     columns, rows and the primary key are not touched.
  2. Creates indicator_state (ticker, interval, dirty_from, last_calculated_ts, calc_version) and
     seeds one row per daily ticker with dirty_from = its first ts ("needs a full calculation").
     Existing rows are never overwritten, so the seeding is safe to repeat.
  3. Creates parameter_sets and scan_parameters and seeds the default set with the indicator
     parameters that dl_calc.py already uses. No scan thresholds or weights are invented.
  4. Step 7 (dl_params.migrate_step7): adds parameter_sets.status and scan_parameters.category/min_value/max_value/
     allowed, the immutability triggers and a one-default index; saves default v1; creates default v2 (v1 + the Step 4
     indicator parameters) and makes it the default if v1 was. The first run therefore changes calc_version: every
     ticker is recalculated once (the numbers do not change).
  5. Records itself in schema_migrations.
The old calc and calc_state tables are left alone by migrate(). drop_legacy_calc() removes them and
only runs when asked explicitly.

dl_db.replace_bars() is unchanged. It rewrites a whole ticker/interval and so resets the indicator
columns of those rows to NULL; a NULL indicator (or a stale calc_version) means "needs calculation".
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import dl_db
import dl_indicators
import dl_params

MIGRATION_ID = "step2_indicator_columns_v1"
DROP_ID = "step2_drop_legacy_calc"
LEGACY_TABLES = ("calc", "calc_state")
NEW_TABLES = ("schema_migrations", "indicator_state", "parameter_sets", "scan_parameters")
DEFAULT_SET = ("default", 1)

# Indicator parameters whose definitions already exist in dl_calc.py (value, type, where it comes from).
DEFAULT_PARAMETERS = (
    ("sma_short_window", 50, "int", "dl_calc.TREND[0]"),
    ("sma_long_window", 200, "int", "dl_calc.TREND[1]"),
    ("mom_window_1", 20, "int", "dl_calc.MOM[0]"),
    ("mom_window_2", 60, "int", "dl_calc.MOM[1]"),
    ("mom_window_3", 120, "int", "dl_calc.MOM[2]"),
    ("vol_window_1", 20, "int", "dl_calc.VOL[0]"),
    ("vol_window_2", 60, "int", "dl_calc.VOL[1]"),
    ("atr_period", 14, "int", "dl_calc.ATR"),
    ("range_window", 252, "int", "dl_calc.RANGE"),
    ("beta_min_periods", 126, "int", "dl_calc.RANGE // 2"),
    ("low_knife_window", 20, "int", "dl_calc.KNIFE"),
    ("days_per_year", 252, "int", "dl_calc.DAYS_PER_YEAR"),
    ("bench_tolerance_days", 5, "int", "dl_calc.BENCH_TOLERANCE_DAYS"),
    ("benchmark_category", "Benchmark", "text", "dl_calc.BENCH_CATEGORY"),
)


class MigrationError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime(dl_db.FMT)


def table_columns(Conn: sqlite3.Connection, Table: str) -> dict:
    """lower-case name -> (declared name, declared type)."""
    return {R[1].lower(): (R[1], (R[2] or "").upper()) for R in Conn.execute(f'PRAGMA table_info("{Table}")')}


def table_names(Conn: sqlite3.Connection) -> set:
    return {R[0] for R in Conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def plan(Conn: sqlite3.Connection) -> dict:
    """What migrate() would change. Read-only."""
    Tables = table_names(Conn)
    if "bars" not in Tables:
        raise MigrationError("No bars table: this is not a FinScan database.")
    Have = table_columns(Conn, "bars")
    Missing_base = [C for C in dl_db.BAR_COLUMNS + ["ticker", "interval", "ts"] if C.lower() not in Have]
    if Missing_base:
        raise MigrationError(f"bars is missing base columns {Missing_base}; refusing to migrate.")
    Wrong = [C for C in dl_indicators.ALL_COLUMNS if C.lower() in Have and Have[C.lower()][1] != "REAL"]
    if Wrong:
        raise MigrationError(f"bars already has non-REAL columns with indicator names: {Wrong}")
    return {
        "columns_to_add": [C for C in dl_indicators.ALL_COLUMNS if C.lower() not in Have],
        "tables_to_create": [T for T in NEW_TABLES if T not in Tables],
        "legacy_present": [T for T in LEGACY_TABLES if T in Tables],
        "step7_applied": ("schema_migrations" in Tables and bool(
            Conn.execute("SELECT 1 FROM schema_migrations WHERE id=?", (dl_params.STEP7_ID,)).fetchone())),
        "already_applied": ("schema_migrations" in Tables and bool(
            Conn.execute("SELECT 1 FROM schema_migrations WHERE id=?", (MIGRATION_ID,)).fetchone())),
    }


def _add_columns(Conn, Columns: list) -> None:
    for C in Columns:
        Conn.execute(f'ALTER TABLE bars ADD COLUMN "{C}" REAL')


def _create_tables(Conn) -> None:
    Conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations ("
                 "id TEXT PRIMARY KEY, applied_utc TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '')")
    Conn.execute("CREATE TABLE IF NOT EXISTS indicator_state ("
                 "ticker TEXT NOT NULL, interval TEXT NOT NULL, "
                 "dirty_from TEXT NOT NULL DEFAULT '', last_calculated_ts TEXT NOT NULL DEFAULT '', "
                 "calc_version TEXT NOT NULL DEFAULT '', PRIMARY KEY (ticker, interval)) WITHOUT ROWID")
    Conn.execute("CREATE TABLE IF NOT EXISTS parameter_sets ("
                 "id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, version INTEGER NOT NULL, "
                 "description TEXT NOT NULL DEFAULT '', is_default INTEGER NOT NULL DEFAULT 0, "
                 "created_utc TEXT NOT NULL, UNIQUE (name, version))")
    Conn.execute("CREATE TABLE IF NOT EXISTS scan_parameters ("
                 "set_id INTEGER NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, "
                 "value_type TEXT NOT NULL, source TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '', "
                 "PRIMARY KEY (set_id, name)) WITHOUT ROWID")


def _seed_parameters(Conn) -> int:
    Name, Version = DEFAULT_SET
    if Conn.execute("SELECT 1 FROM parameter_sets WHERE name=? AND version=?", (Name, Version)).fetchone():
        return 0   # default v1 exists (and may be saved, hence immutable since Step 7): never touched again
    Conn.execute("INSERT OR IGNORE INTO parameter_sets (name, version, description, is_default, created_utc) "
                 "VALUES (?,?,?,1,?)",
                 (Name, Version, "Indicator parameters already defined in dl_calc.py. No scan thresholds.", _now()))
    SetId = Conn.execute("SELECT id FROM parameter_sets WHERE name=? AND version=?", (Name, Version)).fetchone()[0]
    Before = Conn.total_changes
    Conn.executemany("INSERT OR IGNORE INTO scan_parameters (set_id, name, value, value_type, source) VALUES (?,?,?,?,?)",
                     [(SetId, N, str(V), T, S) for N, V, T, S in DEFAULT_PARAMETERS])
    return Conn.total_changes - Before


def _seed_state(Conn) -> int:
    Before = Conn.total_changes
    Conn.execute("INSERT OR IGNORE INTO indicator_state (ticker, interval, dirty_from) "
                 "SELECT ticker, interval, MIN(ts) FROM bars WHERE interval='1d' GROUP BY ticker, interval")
    return Conn.total_changes - Before


def migrate(Conn: sqlite3.Connection, Log=print) -> dict:
    """Apply the additive migration in a single transaction. Safe to repeat."""
    if Conn.in_transaction:
        raise MigrationError("A transaction is already open on this connection.")
    Plan = plan(Conn)
    Conn.execute("BEGIN IMMEDIATE")
    try:
        _add_columns(Conn, Plan["columns_to_add"])
        _create_tables(Conn)
        Seeded = _seed_parameters(Conn)
        States = _seed_state(Conn)
        Step7 = dl_params.migrate_step7(Conn)   # Step 7: parameter columns, triggers, default v2 (same transaction)
        Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                     (MIGRATION_ID, _now(), f"catalogue v{dl_indicators.CATALOGUE_VERSION} {dl_indicators.catalogue_hash()}"))
        Conn.commit()
    except BaseException:
        Conn.rollback()
        raise
    Out = {"columns_added": len(Plan["columns_to_add"]), "tables_created": Plan["tables_to_create"],
           "parameters_seeded": Seeded, "state_rows_seeded": States, "step7": Step7}
    Log(f"Migration done: {Out}")
    return Out


def drop_legacy_calc(Conn: sqlite3.Connection, Confirm: bool = False, Log=print) -> list:
    """Drop the old calc and calc_state tables. Needs Confirm=True and a completed migrate()."""
    if not Confirm:
        raise MigrationError("drop_legacy_calc needs Confirm=True (and a backup).")
    if Conn.in_transaction:
        raise MigrationError("A transaction is already open on this connection.")
    Tables = table_names(Conn)
    if "schema_migrations" not in Tables or not Conn.execute(
            "SELECT 1 FROM schema_migrations WHERE id=?", (MIGRATION_ID,)).fetchone():
        raise MigrationError("Run the migration before dropping the legacy tables.")
    Present = [T for T in LEGACY_TABLES if T in Tables]
    Conn.execute("BEGIN IMMEDIATE")
    try:
        for T in Present:
            Conn.execute(f'DROP TABLE "{T}"')
        Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                     (DROP_ID, _now(), "dropped " + ",".join(Present)))
        Conn.commit()
    except BaseException:
        Conn.rollback()
        raise
    Log(f"Dropped legacy tables: {Present}")
    return Present


def main(Argv=None) -> int:
    Here = Path(__file__).resolve().parent
    A = HelpParser(description="FinScan Step 2 additive migration", examples="""\
  python dl_migrate.py --check
  python dl_migrate.py
  python dl_migrate.py --drop-legacy-calc --yes-i-have-a-backup
""")
    A.add_argument("--root", default=str(Here))
    A.add_argument("--db", default=dl_db.DB_NAME)
    A.add_argument("--check", action="store_true", help="show the plan; read-only")
    A.add_argument("--no-backup", action="store_true")
    A.add_argument("--drop-legacy-calc", action="store_true")
    A.add_argument("--yes-i-have-a-backup", action="store_true")
    Args = A.parse_args(Argv)
    Root = Path(Args.root)
    Db = Root / Args.db
    if not Db.exists():
        print(f"No database at {Db}")
        return 1
    if Args.check:
        Conn = sqlite3.connect(f"file:{Db}?mode=ro", uri=True)
        try:
            print(plan(Conn))
        finally:
            Conn.close()
        return 0
    import dl_ops
    Conn = dl_db.connect(Db)
    try:
        with dl_ops.run_lock(Root / "download.lock", 12.0, print):
            if not Args.no_backup:
                print("Backup:", dl_ops.backup_db(Conn, Root / "backups", Path(Args.db).stem, 999))
            if Args.drop_legacy_calc:
                if not Args.yes_i_have_a_backup:
                    print("Refusing: add --yes-i-have-a-backup to drop the old calc tables.")
                    return 2
                drop_legacy_calc(Conn, Confirm=True)
            else:
                migrate(Conn)
        return 0
    except (MigrationError, dl_ops.LockError) as Exc:
        print(f"Not applied: {Exc}")
        return 2
    finally:
        Conn.close()


if __name__ == "__main__":
    sys.exit(main())
