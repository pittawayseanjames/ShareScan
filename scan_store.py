"""scan_store.py - storage for the scanner (Delivery 2): additive tables, the seed profile, writing and reading snapshots.

New tables only (the migration never touches bars or any existing table):
  scan_snapshots : one row per scan: as-of date, scan engine version (scan_version), profile used (name, version, every value as JSON), counts, exclude list and
                   its source, pinned flag, note.
  scan_results   : every ticker that was scored in that snapshot (not only the top N): rank, score, [Poor Data] flag,
                   the pass/fail of every rule (JSON), category, bar date, close.
  scan_skipped   : every ticker that was not scored, with the reason(s).
  scan_info      : Info-only test values per scored ticker (scan_info.py); they never affect score or rank.
  scan_test_values: ranked profile only: value and percentile of every enabled test per scored ticker, plus the tier scores,
                   Score_Shadow and Net_Potential (test ids starting with "_").
Snapshots are immutable: SQLite triggers refuse changes to results and skipped rows; of a snapshot only pinned and note can change;
nothing of a pinned snapshot can be deleted.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

import dl_db
import dl_params
import scan_rules

MIGRATION_ID = "d2_scan_tables_v1"
INFO_MIGRATION_ID = "d2_scan_info_v1"
TESTS_MIGRATION_ID = "d2_scan_tests_v1"
VERSION_MIGRATION_ID = "d2_scan_version_v1"
FLAGS_MIGRATION_ID = "d2_scan_flags_v1"
TABLES = ("scan_snapshots", "scan_results", "scan_skipped", "scan_info", "scan_test_values")


class ScanStoreError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime(dl_db.FMT)


SNAP_COLS = ("created_utc", "as_of_date", "set_name", "set_version", "values_json", "calc_label", "tickers_total", "scored",
             "skipped", "poor_data", "exclude_list", "exclude_source", "exclude_unknown", "scan_version")
_DDL = (
    "CREATE TABLE IF NOT EXISTS scan_snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, created_utc TEXT NOT NULL, "
    "as_of_date TEXT NOT NULL, set_name TEXT NOT NULL, set_version INTEGER NOT NULL, values_json TEXT NOT NULL, "
    "calc_label TEXT NOT NULL DEFAULT '', tickers_total INTEGER NOT NULL, scored INTEGER NOT NULL, skipped INTEGER NOT NULL, "
    "poor_data INTEGER NOT NULL DEFAULT 0, exclude_list TEXT NOT NULL DEFAULT '', exclude_source TEXT NOT NULL DEFAULT '', "
    "exclude_unknown TEXT NOT NULL DEFAULT '', pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0,1)), "
    "note TEXT NOT NULL DEFAULT '', scan_version TEXT NOT NULL DEFAULT '')",
    "CREATE TABLE IF NOT EXISTS scan_results (snapshot_id INTEGER NOT NULL, ticker TEXT NOT NULL, rank INTEGER NOT NULL, "
    "score REAL NOT NULL, poor_data INTEGER NOT NULL, category TEXT NOT NULL DEFAULT '', bar_date TEXT NOT NULL, "
    "close REAL, rules_json TEXT NOT NULL, flags TEXT NOT NULL DEFAULT '', PRIMARY KEY (snapshot_id, ticker)) WITHOUT ROWID",
    "CREATE TABLE IF NOT EXISTS scan_skipped (snapshot_id INTEGER NOT NULL, ticker TEXT NOT NULL, reason TEXT NOT NULL, "
    "PRIMARY KEY (snapshot_id, ticker)) WITHOUT ROWID",
    "CREATE INDEX IF NOT EXISTS ix_scan_results_rank ON scan_results (snapshot_id, rank)",
    "CREATE TABLE IF NOT EXISTS scan_info (snapshot_id INTEGER NOT NULL, ticker TEXT NOT NULL, test_id TEXT NOT NULL, "
    "value REAL NOT NULL, PRIMARY KEY (snapshot_id, ticker, test_id)) WITHOUT ROWID",
    "CREATE TABLE IF NOT EXISTS scan_test_values (snapshot_id INTEGER NOT NULL, ticker TEXT NOT NULL, test_id TEXT NOT NULL, "
    "value REAL, pct REAL, PRIMARY KEY (snapshot_id, ticker, test_id)) WITHOUT ROWID",
)


def _triggers() -> tuple:
    Same = " OR ".join(f"NEW.{C} IS NOT OLD.{C}" for C in ("id",) + SNAP_COLS)
    Out = [
        f"CREATE TRIGGER IF NOT EXISTS tr_scan_snap_update BEFORE UPDATE ON scan_snapshots WHEN {Same} BEGIN "
        "SELECT RAISE(ABORT,'scan snapshots are immutable (only pinned and note can change)'); END",
        "CREATE TRIGGER IF NOT EXISTS tr_scan_snap_delete BEFORE DELETE ON scan_snapshots WHEN OLD.pinned=1 BEGIN "
        "SELECT RAISE(ABORT,'snapshot is pinned; unpin it first'); END",
    ]
    for T in ("scan_results", "scan_skipped", "scan_info", "scan_test_values"):
        Out += [f"CREATE TRIGGER IF NOT EXISTS tr_{T}_update BEFORE UPDATE ON {T} BEGIN "
                "SELECT RAISE(ABORT,'scan snapshots are immutable'); END",
                f"CREATE TRIGGER IF NOT EXISTS tr_{T}_delete BEFORE DELETE ON {T} WHEN "
                "(SELECT pinned FROM scan_snapshots WHERE id=OLD.snapshot_id)=1 BEGIN "
                "SELECT RAISE(ABORT,'snapshot is pinned; unpin it first'); END"]
    return tuple(Out)


def _has_column(Conn, Table: str, Column: str) -> bool:
    return any(R[1] == Column for R in Conn.execute(f"PRAGMA table_info({Table})"))


def ready(Conn) -> bool:
    return all(dl_db._has_table(Conn, T) for T in TABLES) and _has_column(Conn, "scan_snapshots", "scan_version") \
        and _has_column(Conn, "scan_results", "flags")


def profile_seeded(Conn, Name: str = scan_rules.SET_NAME) -> bool:
    return dl_params.step7_ready(Conn) and Conn.execute(
        "SELECT 1 FROM parameter_sets WHERE name=? AND status='saved'", (Name,)).fetchone() is not None


def _seed_profile(Conn) -> bool:
    """Profile 'recovery_score' v1: ONE score. Seven primary point rules, every other scored test is a rank test, no point penalties."""
    if Conn.execute("SELECT 1 FROM parameter_sets WHERE name=?", (scan_rules.SET_NAME,)).fetchone():
        return False
    SetId = dl_params.create_draft(Conn, scan_rules.SET_NAME, 1, Description=(
        "Score profile v1: one 0-1 score, no point penalties, seven primary rules, tier shares 0.60/0.30/0.10, all scored tests ranked, guessed start values to be tuned (26 Dec 2026)."))
    for N, V, T, C, Lo, Hi, Note, Allowed in scan_rules.seed_rows():
        dl_params.define_param(Conn, SetId, N, V, T, C, Lo, Hi, Allowed, Source="scan_rules.seed_rows", Note=Note)
    dl_params.save_set(Conn, SetId)
    return True


def migrate_scan(Conn, Log=print) -> dict:
    """Create the scan tables and seed the 'recovery_score' v1 profile (saved, NOT the default set). Idempotent, one transaction."""
    if Conn.in_transaction:
        raise ScanStoreError("a transaction is already open on this connection")
    if not dl_params.step7_ready(Conn) or not dl_db._has_table(Conn, "schema_migrations"):
        raise ScanStoreError("Delivery 1 migration is missing; run dl_migrate.py first")
    Conn.execute("BEGIN IMMEDIATE")
    try:
        Missing = [T for T in TABLES if not dl_db._has_table(Conn, T)]
        if dl_db._has_table(Conn, "scan_snapshots") and not _has_column(Conn, "scan_snapshots", "scan_version"):
            Conn.execute("ALTER TABLE scan_snapshots ADD COLUMN scan_version TEXT NOT NULL DEFAULT ''")   # old snapshots: blank
        if dl_db._has_table(Conn, "scan_results") and not _has_column(Conn, "scan_results", "flags"):
            Conn.execute("ALTER TABLE scan_results ADD COLUMN flags TEXT NOT NULL DEFAULT ''")                # old results: no flags
        Conn.execute("DROP TRIGGER IF EXISTS tr_scan_snap_update")                                         # re-created below with the new column
        for S in _DDL + _triggers():
            Conn.execute(S)
        Seeded = _seed_profile(Conn)
        Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                     (MIGRATION_ID, _now(), "scan tables + recovery_score v1"))
        Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                     (INFO_MIGRATION_ID, _now(), "scan_info table"))
        Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                     (VERSION_MIGRATION_ID, _now(), "scan_snapshots.scan_version"))
        Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                     (FLAGS_MIGRATION_ID, _now(), "scan_results.flags"))
        Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                     (TESTS_MIGRATION_ID, _now(), "scan_test_values table"))
        Conn.commit()
    except BaseException:
        Conn.rollback()
        raise
    Out = {"tables_created": Missing, "profile_seeded": Seeded}
    Log(f"Scan migration done: {Out}")
    return Out


def write_snapshot(Conn, Meta: dict, Results: list, Skipped: list, Info: list | None = None, TestValues: list | None = None) -> int:
    """Results: dicts with ticker, rank, score, poor, category, bar_date, close, rules (dict). Skipped: (ticker, reason).
    Info: (ticker, test_id, value) rows of the Info-only tests. TestValues: (ticker, test_id, value or None, percentile or None) rows of the
    ranked profile (enabled tests and the _primary/_secondary/_speculative/_shadow/_net_potential parts)."""
    if not ready(Conn):
        raise ScanStoreError("scan tables are missing; run: python scan.py --init")
    Conn.execute("BEGIN IMMEDIATE")
    try:
        Sid = Conn.execute(
            f"INSERT INTO scan_snapshots ({','.join(SNAP_COLS)}) VALUES ({','.join('?' * len(SNAP_COLS))})",
            tuple(Meta[C] for C in SNAP_COLS)).lastrowid
        Conn.executemany("INSERT INTO scan_results (snapshot_id,ticker,rank,score,poor_data,category,bar_date,close,rules_json,flags) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?)",
                         [(Sid, R["ticker"], R["rank"], R["score"], 1 if R["poor"] else 0, R["category"], R["bar_date"],
                           R["close"], json.dumps(R["rules"], sort_keys=True), R.get("flags", "")) for R in Results])
        Conn.executemany("INSERT INTO scan_skipped (snapshot_id,ticker,reason) VALUES (?,?,?)", [(Sid, T, Rs) for T, Rs in Skipped])
        Conn.executemany("INSERT INTO scan_info (snapshot_id,ticker,test_id,value) VALUES (?,?,?,?)",
                         [(Sid, T, K, V) for T, K, V in (Info or [])])
        Conn.executemany("INSERT INTO scan_test_values (snapshot_id,ticker,test_id,value,pct) VALUES (?,?,?,?,?)",
                         [(Sid, T, K, V, Pc) for T, K, V, Pc in (TestValues or [])])
        Conn.commit()
    except BaseException:
        Conn.rollback()
        raise
    return Sid


def _norm(V):
    """A value as it comes back from SQLite: NaN is stored as NULL, numbers as floats."""
    if V is None or isinstance(V, str):
        return V
    F = float(V) + 0.0                  # + 0.0 turns -0.0 into 0.0 (SQLite stores it as 0.0)
    return None if F != F else F


def _digest(Results: list, Skipped: list, Info: list, TestValues: list) -> str:
    """Fingerprint of everything a snapshot stores in its child tables (order-independent)."""
    Parts = [sorted((R["ticker"], R["rank"], _norm(R["score"]), 1 if R["poor"] else 0, R["category"], R["bar_date"], _norm(R["close"]),
                    json.dumps(R["rules"], sort_keys=True), R.get("flags", "") or "") for R in Results),
             sorted((T, Rs) for T, Rs in Skipped),
             sorted((T, K, _norm(V)) for T, K, V in Info),
             sorted((T, K, _norm(V), _norm(Pc)) for T, K, V, Pc in TestValues)]
    return hashlib.sha256(json.dumps(Parts, sort_keys=True, default=str).encode()).hexdigest()


SAME_META = ("scan_version", "as_of_date", "values_json", "calc_label", "tickers_total", "scored", "skipped", "poor_data", "exclude_list")


def find_identical(Conn, Meta: dict, Results: list, Skipped: list, Info: list | None, TestValues: list | None) -> int | None:
    """Id of the newest snapshot of the same profile name and version when it holds exactly this run (same engine version, profile values, as-of date,
    exclude list, results, skipped tickers, Info values and test values); else None. The creation time, note and exclude source are ignored."""
    Last = Conn.execute("SELECT * FROM scan_snapshots WHERE set_name=? AND set_version=? ORDER BY id DESC LIMIT 1",
                        (Meta["set_name"], Meta["set_version"])).fetchone()
    if Last is None or any(Last[C] != Meta[C] for C in SAME_META):
        return None
    Sid = Last["id"]
    Old = Results_from_db(Conn, Sid)
    return Sid if _digest(Old[0], Old[1], Old[2], Old[3]) == _digest(Results, Skipped, Info or [], TestValues or []) else None


def Results_from_db(Conn, Sid: int) -> tuple:
    Res = [{"ticker": X[0], "rank": X[1], "score": X[2], "poor": X[3], "category": X[4], "bar_date": X[5], "close": X[6],
            "rules": json.loads(X[7]), "flags": X[8]} for X in Conn.execute(
        "SELECT ticker, rank, score, poor_data, category, bar_date, close, rules_json, flags FROM scan_results WHERE snapshot_id=?", (Sid,))]
    Sk = [(X[0], X[1]) for X in Conn.execute("SELECT ticker, reason FROM scan_skipped WHERE snapshot_id=?", (Sid,))]
    In = [tuple(X) for X in Conn.execute("SELECT ticker, test_id, value FROM scan_info WHERE snapshot_id=?", (Sid,))]
    Tv = [tuple(X) for X in Conn.execute("SELECT ticker, test_id, value, pct FROM scan_test_values WHERE snapshot_id=?", (Sid,))]
    return Res, Sk, In, Tv


def list_snapshots(Conn) -> list:
    return [dict(R) for R in Conn.execute(
        "SELECT id, created_utc, as_of_date, set_name, set_version, tickers_total, scored, skipped, poor_data, pinned, note, scan_version "
        "FROM scan_snapshots ORDER BY id DESC")]


def latest_id(Conn) -> int | None:
    """Id of the newest stored snapshot, or None."""
    return Conn.execute("SELECT MAX(id) FROM scan_snapshots").fetchone()[0]


def _to_unit_scale(Snap: dict) -> None:
    """Snapshots of engine 3.x hold scores and percentiles on 0-100. What is stored never changes; they are read as 0-1, like the new ones."""
    for R in Snap["results"]:
        R["score"] = round(R["score"] / 100, 8)
    for Vals in Snap["tests"].values():
        for K, (V, Pct) in Vals.items():
            if K in ("_primary", "_secondary", "_speculative", "_shadow") and V is not None:
                V = V / 100
            Vals[K] = (V, None if Pct is None else Pct / 100)
    Snap["converted"] = True


def load_snapshot(Conn, Sid: int) -> dict:
    R = Conn.execute("SELECT * FROM scan_snapshots WHERE id=?", (Sid,)).fetchone()
    if R is None:
        raise ScanStoreError(f"no snapshot {Sid}")
    Snap = dict(R)
    Snap["results"] = [dict(X, rules=json.loads(X["rules_json"])) for X in Conn.execute(
        "SELECT ticker, rank, score, poor_data, category, bar_date, close, rules_json, flags FROM scan_results "
        "WHERE snapshot_id=? ORDER BY rank", (Sid,))]
    Snap["info"] = {}
    for X in Conn.execute("SELECT ticker, test_id, value FROM scan_info WHERE snapshot_id=?", (Sid,)):
        Snap["info"].setdefault(X[0], {})[X[1]] = X[2]
    Snap["tests"] = {}
    for X in Conn.execute("SELECT ticker, test_id, value, pct FROM scan_test_values WHERE snapshot_id=?", (Sid,)):
        Snap["tests"].setdefault(X[0], {})[X[1]] = (X[2], X[3])
    Snap["skipped_rows"] = [(X[0], X[1]) for X in Conn.execute(
        "SELECT ticker, reason FROM scan_skipped WHERE snapshot_id=? ORDER BY ticker", (Sid,))]
    if str(Snap["scan_version"]).startswith("3."):
        _to_unit_scale(Snap)
    return Snap
