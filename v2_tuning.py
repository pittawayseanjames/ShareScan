"""v2_tuning.py - tuning-database sidecar, event cache, reports and gated promotion helpers.

This is the authoritative V2 tuning layer on the v2_* stack (the tn_*.py +
tune.py names live on the separate step.3 branch; on step.4/step.5 the same
roles are v2_store.py, v2_harness.py, v2_search.py, v2_events.py).

Rules:
  * Writes are strictly limited to database/tuning_datalayer.sqlite (and its
    -wal/-shm sidecars). database/datalayer.sqlite and
    database/datalayer_frozen.sqlite are refused by the write guard.
  * The frozen snapshot is cloned on demand with SQLite's online backup API
    and opened read-only (URI mode=ro). A temporary lock file serialises
    clone/run/sync collisions and is removed on exit.
  * Event tables are cached per config_hash in tune_events/tune_event_runs.
    A lookup verifies schema version, row count and completeness; a mismatch
    rebuilds only that config's rows in one transaction. Historical runs are
    never deleted.
  * Promotion is never automatic: this module only builds reports and
    manifests. ut_promote.py applies an approved manifest to the live
    database through dl_params after a backup.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import sqlite3
import time
from pathlib import Path

V2_STORE_NAME = "v2_store.sqlite"          # kept for compatibility with v2_store docs
TUNING_DB_NAME = "tuning_datalayer.sqlite"
FROZEN_DB_NAME = "datalayer_frozen.sqlite"
LIVE_DB_NAME = "datalayer.sqlite"
TUNING_ALLOWED_NAMES = (TUNING_DB_NAME, TUNING_DB_NAME + "-wal", TUNING_DB_NAME + "-shm")
BLOCKED_DB_NAMES = (LIVE_DB_NAME, FROZEN_DB_NAME, LIVE_DB_NAME + "-wal", LIVE_DB_NAME + "-shm",
                    FROZEN_DB_NAME + "-wal", FROZEN_DB_NAME + "-shm")

EVENTS_SCHEMA_VERSION = "v2_events_schema_1"
EVENTS_GENERATOR_VERSION = "v2_events_gen_1"
DEFAULT_MISSING_FLOOR = 0.30
DEFAULT_MIN_FOLD_COVERAGE = 1.0

# Tests that stay quarantined until the named open issue is closed.
QUARANTINE = {
    "Rel_Mom_60": "quarantined: benchmark/missingness drift is open; do not promote until the real post_2010 sweep is re-run",
    "Range_Pos_252": "quarantined: raw direction handling is open; do not promote until the direction review is closed",
}
BLOCKED_FAKEDATA_TAGS = ("PARTIAL_FAKEDATA", "FULL_FAKEDATA", "CENSORED_NO_USABLE_BARS", "FAKEDATA")

TUNING_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS tune_event_runs ("
    "config_hash TEXT PRIMARY KEY, created_utc TEXT NOT NULL, source_db_fingerprint TEXT NOT NULL DEFAULT '', "
    "events_schema_version TEXT NOT NULL DEFAULT '', config_json TEXT NOT NULL DEFAULT '{}', "
    "fakedata_enabled INTEGER NOT NULL DEFAULT 0, fakedata_seed INTEGER NOT NULL DEFAULT 0, "
    "row_count INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'building')",
    "CREATE TABLE IF NOT EXISTS tune_events ("
    "config_hash TEXT NOT NULL, row_idx INTEGER NOT NULL, ticker TEXT NOT NULL, anchor_pos INTEGER NOT NULL, "
    "anchor_day INTEGER NOT NULL, label INTEGER NOT NULL, censored INTEGER NOT NULL, reason INTEGER NOT NULL, "
    "net_ret REAL, rel_ret REAL, sigma REAL, threshold REAL, mae REAL, mfe REAL, n_obs INTEGER, "
    "fakedata_tag TEXT NOT NULL DEFAULT 'CLEAN', PRIMARY KEY (config_hash, row_idx))",
    "CREATE TABLE IF NOT EXISTS tune_runs ("
    "run_id TEXT PRIMARY KEY, config_hash TEXT NOT NULL, mode TEXT NOT NULL, signal_source TEXT NOT NULL, "
    "engine_version TEXT NOT NULL, fakedata_enabled INTEGER NOT NULL DEFAULT 0, fakedata_seed INTEGER NOT NULL DEFAULT 0, "
    "started_utc TEXT NOT NULL, ended_utc TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'running', "
    "partial INTEGER NOT NULL DEFAULT 0, abort_reason TEXT NOT NULL DEFAULT '', summary_path TEXT NOT NULL DEFAULT '', "
    "cli_args_json TEXT NOT NULL DEFAULT '{}')",
    "CREATE TABLE IF NOT EXISTS tune_scores ("
    "run_id TEXT NOT NULL, test_id TEXT NOT NULL, candidate_hash TEXT NOT NULL, fold INTEGER NOT NULL, "
    "params_json TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL, top_x_avg_score REAL, peak_score REAL, "
    "lift REAL, missing_rate REAL, null_p REAL, hit_bound INTEGER NOT NULL DEFAULT 0, detail TEXT NOT NULL DEFAULT '', "
    "PRIMARY KEY (run_id, test_id, candidate_hash, fold))",
    "CREATE TABLE IF NOT EXISTS tune_promotions ("
    "manifest_id TEXT PRIMARY KEY, run_id TEXT NOT NULL DEFAULT '', manifest_hash TEXT NOT NULL, "
    "created_utc TEXT NOT NULL, eligible_count INTEGER NOT NULL DEFAULT 0, quarantined_count INTEGER NOT NULL DEFAULT 0, "
    "blocked_count INTEGER NOT NULL DEFAULT 0, output_path TEXT NOT NULL DEFAULT '', applied_utc TEXT NOT NULL DEFAULT '')",
    "CREATE INDEX IF NOT EXISTS ix_tune_events_config ON tune_events (config_hash)",
    "CREATE INDEX IF NOT EXISTS ix_tune_scores_run ON tune_scores (run_id)",
    "CREATE INDEX IF NOT EXISTS ix_tune_scores_candidate ON tune_scores (test_id, candidate_hash)",
    "CREATE INDEX IF NOT EXISTS ix_tune_runs_config ON tune_runs (config_hash)",
    "CREATE INDEX IF NOT EXISTS ix_tune_promotions_run ON tune_promotions (run_id)",
)


class TuningWriteRefused(ValueError):
    """Raised when a write target is not the isolated tuning database."""


class TuningLockError(RuntimeError):
    """Raised when another clone/run/sync holds the tuning lock."""


class TuningIntegrityError(RuntimeError):
    """Raised when a cache or promotion integrity check fails."""


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------ write guard -----

def assert_tuning_write_target(Path_: str | Path) -> Path:
    """Only database/tuning_datalayer.sqlite and its -wal/-shm sidecars may be written."""
    P = Path(Path_)
    Name = P.name.lower()
    if Name in BLOCKED_DB_NAMES or Name.startswith("datalayer"):
        raise TuningWriteRefused(f"refusing tuning write to protected database path: {P}")
    if Name not in TUNING_ALLOWED_NAMES:
        raise TuningWriteRefused(f"tuning writes are limited to {TUNING_DB_NAME} (and -wal/-shm), got {P.name}")
    return P


def assert_live_sync_target(Path_: str | Path) -> Path:
    """The sync target must be the live database, never a frozen snapshot."""
    P = Path(Path_)
    Name = P.name.lower()
    if Name == FROZEN_DB_NAME or Name.startswith(FROZEN_DB_NAME + "-") or "frozen" in Name:
        raise TuningWriteRefused(f"refusing to mutate a frozen database snapshot: {P}")
    if Name != LIVE_DB_NAME:
        raise TuningWriteRefused(f"sync target must be {LIVE_DB_NAME}, got {P.name}")
    return P


def _fsync_dir(Folder: Path) -> None:
    try:
        Fd = os.open(str(Folder), getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(Fd)
    except OSError:
        pass
    finally:
        os.close(Fd)


# ------------------------------------------------------------ locking ---------

@contextlib.contextmanager
def tuning_lock(DbPath: str | Path, Timeout: float = 0.0, StaleSeconds: float = 6 * 3600.0):
    """Exclusive lock file next to the tuning database for clone/run/sync."""
    Target = Path(DbPath)
    Target.parent.mkdir(parents=True, exist_ok=True)
    Lock = Target.with_name(Target.name + ".lock")
    Deadline = time.monotonic() + max(0.0, float(Timeout))
    while True:
        try:
            Fd = os.open(str(Lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(Fd, f"pid {os.getpid()} started {utc_now()}\n".encode("utf-8"))
            os.close(Fd)
            break
        except FileExistsError:
            try:
                Age = time.time() - Lock.stat().st_mtime
            except FileNotFoundError:
                continue
            if Age > StaleSeconds:
                Lock.unlink(missing_ok=True)
                continue
            if time.monotonic() < Deadline:
                time.sleep(0.05)
                continue
            raise TuningLockError(f"{Lock.name} exists: another clone/run/sync is active")
    try:
        yield Lock
    finally:
        try:
            Lock.unlink(missing_ok=True)
        except OSError:
            pass


# ------------------------------------------------------------ cloning ---------

def source_db_fingerprint(Path_: str | Path) -> str:
    """SHA-256 of a database file ('' when the file does not exist)."""
    P = Path(Path_)
    if not P.is_file():
        return ""
    H = hashlib.sha256()
    with open(P, "rb") as F:
        for Chunk in iter(lambda: F.read(1024 * 1024), b""):
            H.update(Chunk)
    return H.hexdigest()


def clone_frozen_db(FrozenPath: str | Path, TuningPath: str | Path, Reclone: bool = False) -> bool:
    """Clone the frozen snapshot to the tuning database with SQLite's online backup API.

    Returns True when a clone was made, False when an existing tuning database
    is kept. The frozen file is opened read-only (URI mode=ro) and is never
    written. Existing historical tuning tables are replaced only when
    Reclone=True.
    """
    Target = assert_tuning_write_target(TuningPath)
    Frozen = Path(FrozenPath)
    if not Frozen.is_file():
        raise FileNotFoundError(f"frozen snapshot not found: {Frozen}")
    Target.parent.mkdir(parents=True, exist_ok=True)
    if Target.is_file() and not Reclone:
        return False
    with tuning_lock(Target):
        if Target.is_file() and not Reclone:
            return False
        Tmp = Target.with_name(Target.name + ".clone.tmp")
        Tmp.unlink(missing_ok=True)
        for Suffix in ("-wal", "-shm", "-journal"):
            Path(str(Tmp) + Suffix).unlink(missing_ok=True)
        Uri = f"file:{Frozen.resolve().as_posix()}?mode=ro"
        Src = sqlite3.connect(Uri, uri=True, timeout=30.0)
        try:
            Src.execute("PRAGMA busy_timeout=30000")
            # Best-effort WAL hygiene on a read-only snapshot; a read-only
            # connection cannot checkpoint, so a failure is ignored safely.
            try:
                Src.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            except sqlite3.OperationalError:
                pass
            Dst = sqlite3.connect(str(Tmp), timeout=30.0)
            try:
                Src.backup(Dst)
                Dst.commit()
            finally:
                Dst.close()
        finally:
            Src.close()
        try:
            with open(Tmp, "rb") as F:
                os.fsync(F.fileno())
        except OSError:
            pass
        os.replace(Tmp, Target)
        for Suffix in ("-wal", "-shm", "-journal"):
            Path(str(Tmp) + Suffix).unlink(missing_ok=True)
            if Reclone:
                Path(str(Target) + Suffix).unlink(missing_ok=True)
        _fsync_dir(Target.parent)
    return True


def ensure_tuning_db(TuningPath: str | Path, FrozenPath: str | Path | None = None, Reclone: bool = False) -> bool:
    """Clone the frozen snapshot only when the tuning database is missing (or Reclone=True)."""
    Target = assert_tuning_write_target(TuningPath)
    Frozen = Path(FrozenPath) if FrozenPath is not None else Target.with_name(FROZEN_DB_NAME)
    if Target.is_file() and not Reclone:
        return False
    clone_frozen_db(Frozen, Target, Reclone=Reclone)
    return True


def connect_tuning(TuningPath: str | Path, Create: bool = False) -> sqlite3.Connection:
    """Open the tuning database for writing after the write guard passes."""
    Target = assert_tuning_write_target(TuningPath)
    if not Target.is_file():
        if not Create:
            raise FileNotFoundError(f"tuning database not found: {Target}")
        Target.parent.mkdir(parents=True, exist_ok=True)
    Conn = sqlite3.connect(str(Target), timeout=30.0)
    Conn.row_factory = sqlite3.Row
    Conn.execute("PRAGMA busy_timeout=30000")
    try:
        Conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        pass
    return Conn


def ensure_schema(Conn: sqlite3.Connection) -> None:
    for Sql in TUNING_SCHEMA:
        Conn.execute(Sql)
    Conn.commit()


# ------------------------------------------------------------ config hash -----

def _jsonable(Value: object) -> object:
    if dataclasses.is_dataclass(Value) and not isinstance(Value, type):
        return {F.name: _jsonable(getattr(Value, F.name)) for F in dataclasses.fields(Value)}
    if isinstance(Value, dict):
        return {str(K): _jsonable(V) for K, V in sorted(Value.items(), key=lambda P: str(P[0]))}
    if isinstance(Value, (list, tuple)):
        return [_jsonable(V) for V in Value]
    if isinstance(Value, Path):
        return str(Value)
    return Value


def events_config_hash(
    Config: object,
    *,
    start_day: int | None = None,
    end_day: int | None = None,
    venues: list[str] | tuple[str, ...] | None = None,
    cohort_rules: object = None,
    fakedata_enabled: bool = False,
    fakedata_seed: int = 0,
    generator_version: str = EVENTS_GENERATOR_VERSION,
    source_fingerprint: str = "",
    events_schema_version: str = EVENTS_SCHEMA_VERSION,
) -> str:
    """Stable config_hash for the event cache.

    Covers EventConfig, horizon/date bounds, venue/cohort rules, fake-data
    switches, generator version, source database fingerprint and event schema
    version. Any change gives a new hash, so an old cache can never be reused.
    """
    Payload = {
        "event_config": _jsonable(Config),
        "start_day": None if start_day is None else int(start_day),
        "end_day": None if end_day is None else int(end_day),
        "venues": sorted(str(V) for V in venues) if venues is not None else None,
        "cohort_rules": _jsonable(cohort_rules),
        "fakedata_enabled": bool(fakedata_enabled),
        "fakedata_seed": int(fakedata_seed),
        "generator_version": str(generator_version),
        "source_db_fingerprint": str(source_fingerprint),
        "events_schema_version": str(events_schema_version),
    }
    Blob = json.dumps(Payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(Blob.encode("utf-8")).hexdigest()


# ------------------------------------------------------------ events cache ----

def _fakedata_tag(FakedataEnabled: bool) -> str:
    return "FAKEDATA" if FakedataEnabled else "CLEAN"


def event_rows(ConfigHash: str, Events: object, FakedataEnabled: bool = False) -> list[tuple]:
    """Rows for tune_events from a v2_events.EventTable."""
    N = len(Events)  # type: ignore[arg-type]
    Tag = _fakedata_tag(FakedataEnabled)
    Rows: list[tuple] = []
    for I in range(N):
        Rows.append((
            ConfigHash, I, str(Events.ticker[I]), int(Events.anchor_pos[I]), int(Events.anchor_day[I]),
            int(Events.label[I]), int(bool(Events.censored[I])), int(Events.reason[I]),
            float(Events.net_ret[I]), float(Events.rel_ret[I]), float(Events.sigma[I]),
            float(Events.threshold[I]), float(Events.mae[I]), float(Events.mfe[I]),
            int(Events.n_obs[I]), Tag,
        ))
    return Rows


def _finite_or_none(Value: object) -> float | None:
    try:
        F = float(Value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return F if math.isfinite(F) else None


def load_events_from_db(Conn: sqlite3.Connection, ConfigHash: str, Config: object | None = None):
    """Rebuild a v2_events.EventTable from tune_events rows for one config_hash."""
    import numpy as np
    from v2_arena import era_of_year
    from v2_events import EventTable

    Rows = Conn.execute(
        "SELECT ticker, anchor_pos, anchor_day, label, censored, reason, net_ret, rel_ret, sigma, threshold, "
        "mae, mfe, n_obs FROM tune_events WHERE config_hash=? ORDER BY row_idx", (ConfigHash,)
    ).fetchall()
    N = len(Rows)
    if N == 0:
        Empty = np.empty(0)
        return EventTable(
            ticker=np.empty(0, dtype=object), anchor_pos=np.empty(0, dtype=np.int64),
            anchor_day=np.empty(0, dtype=np.int64), horizon=np.empty(0, dtype=np.int64),
            venue=np.empty(0, dtype=object), decade=np.empty(0, dtype=np.int64),
            label=np.empty(0, dtype=np.int8), censored=np.empty(0, dtype=bool),
            reason=np.empty(0, dtype=np.int8), net_ret=Empty, rel_ret=Empty, sigma=Empty,
            threshold=Empty, mae=Empty, mfe=Empty, n_obs=np.empty(0, dtype=np.int16),
            config=Config,  # type: ignore[arg-type]
        ).freeze()

    def _col(Name: str):
        return [R[Name] for R in Rows]

    def _float_col(Name: str):
        return np.array([np.nan if R[Name] is None else float(R[Name]) for R in Rows], dtype=np.float64)

    Day = np.array([int(D) for D in _col("anchor_day")], dtype=np.int64)
    Decade = np.array([era_of_year(_dt.date.fromordinal(int(D)).year) for D in Day], dtype=np.int64)
    Horizon = int(getattr(Config, "horizon", 1) or 1)
    return EventTable(
        ticker=np.array([str(T) for T in _col("ticker")], dtype=object),
        anchor_pos=np.array([int(P) for P in _col("anchor_pos")], dtype=np.int64),
        anchor_day=Day,
        horizon=np.full(N, Horizon, dtype=np.int64),
        venue=np.full(N, "", dtype=object),
        decade=Decade,
        label=np.array([int(L) for L in _col("label")], dtype=np.int8),
        censored=np.array([bool(C) for C in _col("censored")], dtype=bool),
        reason=np.array([int(R) for R in _col("reason")], dtype=np.int8),
        net_ret=_float_col("net_ret"), rel_ret=_float_col("rel_ret"), sigma=_float_col("sigma"),
        threshold=_float_col("threshold"), mae=_float_col("mae"), mfe=_float_col("mfe"),
        n_obs=np.array([0 if Nn is None else int(Nn) for Nn in _col("n_obs")], dtype=np.int16),
        config=Config,  # type: ignore[arg-type]
    ).freeze()


def lookup_event_cache(
    Conn: sqlite3.Connection,
    ConfigHash: str,
    *,
    Config: object | None = None,
    ConfigJson: str | None = None,
    EventsSchemaVersion: str = EVENTS_SCHEMA_VERSION,
):
    """Return (EventTable, status) from cache; status has hit/reason.

    A lookup verifies the schema version, the stored row_count and the actual
    row count in tune_events. A mismatch is reported as a miss so the caller
    rebuilds that config only.
    """
    ensure_schema(Conn)
    Meta = Conn.execute(
        "SELECT events_schema_version, row_count, status, config_json FROM tune_event_runs WHERE config_hash=?",
        (ConfigHash,),
    ).fetchone()
    if Meta is None:
        return None, {"hit": False, "reason": "miss"}
    if str(Meta["events_schema_version"]) != str(EventsSchemaVersion):
        return None, {"hit": False, "reason": "schema_drift"}
    if ConfigJson is not None and str(Meta["config_json"]) != str(ConfigJson):
        return None, {"hit": False, "reason": "config_mismatch"}
    if str(Meta["status"]) != "complete":
        return None, {"hit": False, "reason": "incomplete"}
    Stored = int(Meta["row_count"] or 0)
    Count = int(Conn.execute("SELECT COUNT(*) FROM tune_events WHERE config_hash=?", (ConfigHash,)).fetchone()[0])
    if Count != Stored:
        return None, {"hit": False, "reason": "row_count_mismatch"}
    if Stored > 0:
        MaxIdx = Conn.execute("SELECT MAX(row_idx) FROM tune_events WHERE config_hash=?", (ConfigHash,)).fetchone()[0]
        if MaxIdx is None or int(MaxIdx) != Stored - 1:
            return None, {"hit": False, "reason": "incomplete"}
    return load_events_from_db(Conn, ConfigHash, Config), {"hit": True, "reason": "hit"}


def store_event_cache(
    Conn: sqlite3.Connection,
    Events: object,
    ConfigHash: str,
    *,
    ConfigJson: str,
    SourceFingerprint: str = "",
    FakedataEnabled: bool = False,
    FakedataSeed: int = 0,
    EventsSchemaVersion: str = EVENTS_SCHEMA_VERSION,
    CreatedUTC: str | None = None,
) -> int:
    """Replace tune_events rows for one config_hash transactionally."""
    ensure_schema(Conn)
    Rows = event_rows(ConfigHash, Events, FakedataEnabled)
    Conn.execute("BEGIN IMMEDIATE")
    try:
        Conn.execute("DELETE FROM tune_events WHERE config_hash=?", (ConfigHash,))
        if Rows:
            Conn.executemany(
                "INSERT INTO tune_events (config_hash, row_idx, ticker, anchor_pos, anchor_day, label, censored, "
                "reason, net_ret, rel_ret, sigma, threshold, mae, mfe, n_obs, fakedata_tag) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", Rows
            )
        Conn.execute(
            "INSERT INTO tune_event_runs (config_hash, created_utc, source_db_fingerprint, events_schema_version, "
            "config_json, fakedata_enabled, fakedata_seed, row_count, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'complete') "
            "ON CONFLICT(config_hash) DO UPDATE SET created_utc=excluded.created_utc, "
            "source_db_fingerprint=excluded.source_db_fingerprint, events_schema_version=excluded.events_schema_version, "
            "config_json=excluded.config_json, fakedata_enabled=excluded.fakedata_enabled, "
            "fakedata_seed=excluded.fakedata_seed, row_count=excluded.row_count, status='complete'",
            (ConfigHash, CreatedUTC or utc_now(), str(SourceFingerprint), str(EventsSchemaVersion), str(ConfigJson),
             1 if FakedataEnabled else 0, int(FakedataSeed), len(Rows)),
        )
        Conn.commit()
    except BaseException:
        Conn.rollback()
        raise
    return len(Rows)


def ensure_event_cache(
    Conn: sqlite3.Connection,
    ConfigHash: str,
    Config: object,
    Builder,
    *,
    ConfigJson: str,
    SourceFingerprint: str = "",
    FakedataEnabled: bool = False,
    FakedataSeed: int = 0,
    EventsSchemaVersion: str = EVENTS_SCHEMA_VERSION,
    Rebuild: bool = False,
):
    """Return (EventTable, info) reusing a valid cache or rebuilding on mismatch.

    Builder is a zero-argument callable returning an EventTable. With
    Rebuild=False a valid cache is returned untouched. With Rebuild=True the
    rows for this config_hash are rebuilt (historical runs stay intact).
    """
    if not Rebuild:
        Table, Info = lookup_event_cache(Conn, ConfigHash, Config=Config, ConfigJson=ConfigJson,
                                         EventsSchemaVersion=EventsSchemaVersion)
        if Info.get("hit"):
            return Table, Info
        Reason = Info.get("reason", "miss")
    else:
        Reason = "rebuild"
    Table = Builder()
    store_event_cache(Conn, Table, ConfigHash, ConfigJson=ConfigJson, SourceFingerprint=SourceFingerprint,
                      FakedataEnabled=FakedataEnabled, FakedataSeed=FakedataSeed,
                      EventsSchemaVersion=EventsSchemaVersion)
    return Table, {"hit": False, "reason": Reason}


# ------------------------------------------------------------ run lifecycle ---

def start_run(
    Conn: sqlite3.Connection,
    RunID: str,
    ConfigHash: str,
    Mode: str,
    SignalSource: str,
    EngineVersion: str,
    FakedataEnabled: bool = False,
    FakedataSeed: int = 0,
    CliArgs: dict | list | None = None,
    StartedUTC: str | None = None,
) -> None:
    ensure_schema(Conn)
    Conn.execute(
        "INSERT OR REPLACE INTO tune_runs (run_id, config_hash, mode, signal_source, engine_version, "
        "fakedata_enabled, fakedata_seed, started_utc, status, cli_args_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)",
        (RunID, ConfigHash, Mode, SignalSource, EngineVersion, 1 if FakedataEnabled else 0, int(FakedataSeed),
         StartedUTC or utc_now(), json.dumps(CliArgs or {}, sort_keys=True, default=str)),
    )
    Conn.commit()


def finish_run(
    Conn: sqlite3.Connection,
    RunID: str,
    Status: str,
    Partial: bool = False,
    AbortReason: str = "",
    SummaryPath: str = "",
    EndedUTC: str | None = None,
) -> None:
    ensure_schema(Conn)
    Conn.execute(
        "UPDATE tune_runs SET ended_utc=?, status=?, partial=?, abort_reason=?, summary_path=? WHERE run_id=?",
        (EndedUTC or utc_now(), Status, 1 if Partial else 0, str(AbortReason), str(SummaryPath), RunID),
    )
    Conn.commit()


def record_scores(Conn: sqlite3.Connection, RunID: str, Rows: list[dict]) -> int:
    """Insert or replace tune_scores rows. Fold None is stored as -1."""
    ensure_schema(Conn)
    if not Rows:
        return 0
    Values = []
    for R in Rows:
        Fold = R.get("fold")
        Values.append((
            RunID, str(R["test_id"]), str(R["candidate_hash"]), -1 if Fold is None else int(Fold),
            json.dumps(R.get("params") or {}, sort_keys=True), str(R.get("status") or "failed"),
            _finite_or_none(R.get("top_x_avg_score")), _finite_or_none(R.get("peak_score")),
            _finite_or_none(R.get("lift")), _finite_or_none(R.get("missing_rate")),
            _finite_or_none(R.get("null_p")), 1 if R.get("hit_bound") else 0, str(R.get("detail") or ""),
        ))
    Conn.executemany(
        "INSERT OR REPLACE INTO tune_scores (run_id, test_id, candidate_hash, fold, params_json, status, "
        "top_x_avg_score, peak_score, lift, missing_rate, null_p, hit_bound, detail) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", Values
    )
    Conn.commit()
    return len(Values)


def resume_done_hashes(
    Conn: sqlite3.Connection,
    ConfigHash: str,
    SignalSource: str,
    EngineVersion: str,
    FakedataEnabled: bool = False,
    FakedataSeed: int = 0,
    Statuses: tuple[str, ...] = ("ok",),
    RerunFailed: bool = False,
    TestID: str | None = None,
) -> set[str]:
    """Candidate hashes safe to skip on resume for the exact provenance."""
    ensure_schema(Conn)
    Sql = (
        "SELECT DISTINCT s.candidate_hash FROM tune_scores s JOIN tune_runs r ON r.run_id=s.run_id "
        "WHERE r.config_hash=? AND r.signal_source=? AND r.engine_version=? AND r.fakedata_enabled=? "
        "AND r.fakedata_seed=?"
    )
    Args: list = [str(ConfigHash), str(SignalSource), str(EngineVersion),
                  1 if FakedataEnabled else 0, int(FakedataSeed)]
    if TestID is not None:
        Sql += " AND s.test_id=?"
        Args.append(str(TestID))
    Allowed = tuple(Statuses)
    if RerunFailed:
        Allowed = tuple(S for S in Allowed if S == "ok")
    if Allowed:
        Sql += " AND s.status IN (" + ",".join("?" for _ in Allowed) + ")"
        Args.extend(Allowed)
    return {str(R[0]) for R in Conn.execute(Sql, Args)}


# ------------------------------------------------------------ baselines -------

def read_active_parameter_set(Conn: sqlite3.Connection) -> dict:
    """Active default parameter set as a dict via dl_params.py ({} when absent)."""
    try:
        import dl_params
        Ps = dl_params.load_default(Conn)
        return dict(Ps.values) if Ps is not None else {}
    except Exception:
        return {}


def seed_baseline_params(Conn: sqlite3.Connection | None = None, Active: dict | None = None) -> dict[str, dict[str, int]]:
    """Initial tuning baselines: WINDOW_DEFAULTS overlaid with active window values.

    Reads the active parameter set (parameter_sets / scan_parameters through
    dl_params.py) and applies any active value that matches a window name of
    the test and still passes v2_search validation. Bars, tickers and
    indicator_state are never touched.
    """
    import v2_search as vs
    Values = dict(Active) if Active is not None else (read_active_parameter_set(Conn) if Conn is not None else {})
    Out: dict[str, dict[str, int]] = {}
    for TestID, Defaults in vs.WINDOW_DEFAULTS.items():
        Params = dict(Defaults)
        for Name in list(Params):
            if Name in Values and isinstance(Values[Name], int) and not isinstance(Values[Name], bool):
                Trial = dict(Params)
                Trial[Name] = int(Values[Name])
                try:
                    Params = vs.validate_params(TestID, Trial)
                except ValueError:
                    pass
        Out[TestID] = Params
    return Out


# ------------------------------------------------------------ evaluation ------

def _fold_coverage(Rows: list[sqlite3.Row]) -> tuple[int, int]:
    Ok = 0
    for R in Rows:
        if str(R["status"]) == "ok":
            Ok += 1
    return Ok, len(Rows)


def _candidate_aggregate(Rows: list[sqlite3.Row], ExpectedFolds: int | None = None) -> dict:
    Params = {}
    for R in Rows:
        try:
            Params = json.loads(R["params_json"] or "{}")
        except (TypeError, ValueError):
            Params = {}
        if Params:
            break
    OkRows = [R for R in Rows if str(R["status"]) == "ok"]
    Lifts = [_finite_or_none(R["lift"]) for R in OkRows]
    Lifts = [float(L) for L in Lifts if L is not None]
    Scores = [_finite_or_none(R["top_x_avg_score"]) for R in OkRows]
    Scores = [float(S) for S in Scores if S is not None]
    Misses = [_finite_or_none(R["missing_rate"]) for R in Rows]
    Misses = [float(M) for M in Misses if M is not None]
    Peaks = [_finite_or_none(R["peak_score"]) for R in OkRows]
    Peaks = [float(P) for P in Peaks if P is not None]
    Nulls = [_finite_or_none(R["null_p"]) for R in OkRows]
    Nulls = [float(P) for P in Nulls if P is not None]
    OkCount, Total = _fold_coverage(Rows)
    if ExpectedFolds is not None:
        Total = max(int(ExpectedFolds), Total)
    return {
        "test_id": str(Rows[0]["test_id"]),
        "candidate_hash": str(Rows[0]["candidate_hash"]),
        "params": Params,
        "folds_ok": OkCount,
        "folds_total": Total,
        "fold_coverage": (float(OkCount) / Total) if Total else 0.0,
        "status": "ok" if OkCount else (str(Rows[0]["status"]) if Rows else "failed"),
        "mean_lift": float(sum(Lifts) / len(Lifts)) if Lifts else None,
        "mean_score": float(sum(Scores) / len(Scores)) if Scores else None,
        "peak_score": float(max(Peaks)) if Peaks else None,
        "missing_rate": float(max(Misses)) if Misses else None,
        "null_p": float(min(Nulls)) if Nulls else None,
        "hit_bound": any(int(R["hit_bound"] or 0) != 0 for R in Rows),
    }


def _run_row(Conn: sqlite3.Connection, RunID: str | None) -> sqlite3.Row:
    ensure_schema(Conn)
    if RunID:
        Row = Conn.execute("SELECT * FROM tune_runs WHERE run_id=?", (str(RunID),)).fetchone()
        if Row is None:
            raise KeyError(f"no tuning run {RunID!r}")
        return Row
    Row = Conn.execute("SELECT * FROM tune_runs ORDER BY started_utc DESC, rowid DESC LIMIT 1").fetchone()
    if Row is None:
        raise KeyError("no tuning runs found")
    return Row


def _static_gate(Entry: dict, *, TestID: str, FakedataClean: bool, MissingFloor: float, MinFoldCoverage: float) -> tuple[str, str]:
    """Gates that need no baseline. Returns (status, reason); 'pass' status means eligible."""
    if TestID in QUARANTINE:
        return "quarantined", QUARANTINE[TestID]
    if not FakedataClean:
        return "blocked_fakedata", "event cache has non-CLEAN FAKEDATA tags"
    if Entry.get("hit_bound"):
        return "blocked_hit_bound", "hit_bound is True; best row sits on a window bound"
    if float(Entry.get("fold_coverage") or 0.0) < float(MinFoldCoverage):
        return "blocked_fold_coverage", f"fold coverage {Entry.get('fold_coverage')} < {MinFoldCoverage}"
    Missing = Entry.get("missing_rate")
    if Missing is not None and float(Missing) > float(MissingFloor):
        return "blocked_missing_rate", f"missing_rate {Missing:.4f} > {MissingFloor}"
    if Entry.get("mean_lift") is None:
        return "blocked_unscored", "candidate has no finite lift"
    return "pass", ""


def evaluate_run_candidates(
    Conn: sqlite3.Connection,
    RunID: str | None = None,
    *,
    MissingFloor: float = DEFAULT_MISSING_FLOOR,
    MinFoldCoverage: float = DEFAULT_MIN_FOLD_COVERAGE,
) -> dict:
    """Aggregate tune_scores for one run (or the latest) with baseline gating.

    Ties rank by mean lift -> fold coverage -> lower missing_rate -> hash.
    Baseline rows are provenance-matched (same config_hash and fake mode) and
    come from the default params of each test. Statuses include no_baseline
    and below_default when a baseline is missing or the lift does not beat it.
    """
    import v2_search as vs

    Run = _run_row(Conn, RunID)
    CurrentID = str(Run["run_id"])
    ConfigHash = str(Run["config_hash"])
    FakeOn = int(Run["fakedata_enabled"] or 0)
    FakeSeed = int(Run["fakedata_seed"] or 0)
    ScoreRows = Conn.execute(
        "SELECT * FROM tune_scores WHERE run_id=? ORDER BY test_id, candidate_hash, fold", (CurrentID,)
    ).fetchall()
    ByCand: dict[tuple[str, str], list[sqlite3.Row]] = {}
    for R in ScoreRows:
        ByCand.setdefault((str(R["test_id"]), str(R["candidate_hash"])), []).append(R)
    DistFolds = sorted({int(R["fold"]) for R in ScoreRows})
    ExpectedFolds = len(DistFolds) if DistFolds else 0

    # Clean FAKEDATA gate from the event cache of this config.
    Tags = Conn.execute(
        "SELECT DISTINCT fakedata_tag FROM tune_events WHERE config_hash=?", (ConfigHash,)
    ).fetchall()
    TagValues = [str(R[0]) for R in Tags]
    FakedataClean = all(T == "CLEAN" for T in TagValues) and not bool(FakeOn)
    if not TagValues:
        FakedataClean = not bool(FakeOn)

    # Provenance-matched baseline candidates: default params in runs with the
    # same config_hash and fake mode.
    BaseRows = Conn.execute(
        "SELECT s.*, r.run_id AS src_run_id FROM tune_scores s JOIN tune_runs r ON r.run_id=s.run_id "
        "WHERE r.config_hash=? AND r.fakedata_enabled=? AND r.fakedata_seed=?",
        (ConfigHash, FakeOn, FakeSeed),
    ).fetchall()
    BaseByCand: dict[tuple[str, str], list[sqlite3.Row]] = {}
    for R in BaseRows:
        BaseByCand.setdefault((str(R["test_id"]), str(R["candidate_hash"])), []).append(R)
    BaselineLift: dict[str, float | None] = {}
    BaselineRun: dict[str, str] = {}
    for (TestID, _Hash), Rows in BaseByCand.items():
        try:
            Defaults = vs.params_default(TestID)
        except KeyError:
            continue
        Agg = _candidate_aggregate(Rows, ExpectedFolds)
        if Agg["params"] == Defaults and Agg["mean_lift"] is not None:
            BaselineLift[TestID] = Agg["mean_lift"]
            BaselineRun[TestID] = str(Rows[0]["src_run_id"])

    Candidates: list[dict] = []
    for (TestID, Hash), Rows in sorted(ByCand.items()):
        Entry = _candidate_aggregate(Rows, ExpectedFolds)
        Status, Reason = _static_gate(Entry, TestID=TestID, FakedataClean=FakedataClean,
                                      MissingFloor=MissingFloor, MinFoldCoverage=MinFoldCoverage)
        BaseLift = BaselineLift.get(TestID)
        Entry["baseline_mean_lift"] = BaseLift
        Entry["baseline_run_id"] = BaselineRun.get(TestID, "")
        if Status == "pass":
            if BaseLift is None:
                Status, Reason = "no_baseline", f"no provenance-matched default baseline for {TestID}"
            elif float(Entry["mean_lift"]) <= float(BaseLift):
                Status, Reason = "below_default", (
                    f"mean lift {Entry['mean_lift']:.6f} <= baseline {BaseLift:.6f}")
            else:
                Status, Reason = "eligible", "passes provenance, fold coverage, missing_rate, hit_bound, quarantine and FAKEDATA gates"
        Entry["status"] = Status
        Entry["reason"] = Reason
        Entry["eligible"] = Status == "eligible"
        Candidates.append(Entry)

    Eligible = [E for E in Candidates if E["eligible"]]
    Eligible.sort(key=lambda E: (
        -(float(E["mean_lift"]) if E.get("mean_lift") is not None else -1e18),
        -float(E.get("fold_coverage") or 0.0),
        float(E.get("missing_rate") if E.get("missing_rate") is not None else 1e18),
        str(E["candidate_hash"]),
    ))
    Best: list[dict] = []
    Seen: set[str] = set()
    for E in Eligible:
        if E["test_id"] in Seen:
            continue
        Seen.add(E["test_id"])
        Best.append(E)
    NoBaseline = sorted({E["test_id"] for E in Candidates if E["status"] == "no_baseline"})
    BelowDefault = sorted({E["test_id"] for E in Candidates if E["status"] == "below_default"})
    return {
        "run": dict(Run),
        "config_hash": ConfigHash,
        "fakedata_enabled": bool(FakeOn),
        "fakedata_seed": FakeSeed,
        "fakedata_clean": bool(FakedataClean),
        "baseline_mean_lift_by_test": BaselineLift,
        "candidates": Candidates,
        "eligible": Eligible,
        "best": Best,
        "no_baseline_tests": NoBaseline,
        "below_default_tests": BelowDefault,
        "counts": {
            "candidates": len(Candidates),
            "eligible": len(Eligible),
            "quarantined": sum(1 for E in Candidates if E["status"] == "quarantined"),
            "blocked": sum(1 for E in Candidates if E["status"].startswith("blocked_")),
            "no_baseline": sum(1 for E in Candidates if E["status"] == "no_baseline"),
            "below_default": sum(1 for E in Candidates if E["status"] == "below_default"),
        },
    }


def build_run_report(
    Conn: sqlite3.Connection,
    RunID: str | None = None,
    *,
    OnlyBest: bool = False,
    BeatsDefault: bool = False,
    MissingFloor: float = DEFAULT_MISSING_FLOOR,
    MinFoldCoverage: float = DEFAULT_MIN_FOLD_COVERAGE,
) -> dict:
    """JSON-serialisable report from tune_runs + tune_scores for a run."""
    Eval = evaluate_run_candidates(Conn, RunID, MissingFloor=MissingFloor, MinFoldCoverage=MinFoldCoverage)
    Candidates = Eval["candidates"]
    if OnlyBest or BeatsDefault:
        Filtered = [E for E in Candidates if E["eligible"]]
        Selected = Eval["best"] if OnlyBest else Filtered
    else:
        Filtered = Candidates
        Selected = Eval["best"]
    return {
        "schema": "sharescan_v2_run_report_1",
        "created_utc": utc_now(),
        "run": Eval["run"],
        "only_best": bool(OnlyBest),
        "beats_default": bool(BeatsDefault),
        "missing_floor": float(MissingFloor),
        "min_fold_coverage": float(MinFoldCoverage),
        "config_hash": Eval["config_hash"],
        "fakedata_enabled": Eval["fakedata_enabled"],
        "fakedata_seed": Eval["fakedata_seed"],
        "fakedata_clean": Eval["fakedata_clean"],
        "baseline_mean_lift_by_test": Eval["baseline_mean_lift_by_test"],
        "counts": Eval["counts"],
        "candidates": Filtered,
        "best": Selected,
        "no_baseline_tests": Eval["no_baseline_tests"],
        "below_default_tests": Eval["below_default_tests"],
    }


def write_run_report(
    Conn: sqlite3.Connection,
    RunID: str | None,
    OutPath: str | Path,
    *,
    OnlyBest: bool = False,
    BeatsDefault: bool = False,
    MissingFloor: float = DEFAULT_MISSING_FLOOR,
    MinFoldCoverage: float = DEFAULT_MIN_FOLD_COVERAGE,
) -> dict:
    from v2_store import atomic_write_json
    Report = build_run_report(Conn, RunID, OnlyBest=OnlyBest, BeatsDefault=BeatsDefault,
                              MissingFloor=MissingFloor, MinFoldCoverage=MinFoldCoverage)
    atomic_write_json(OutPath, Report)
    return Report
