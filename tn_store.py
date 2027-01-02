"""tn_store.py - isolated ShareScan persistence: SQLite store, JSONL evidence log, atomic top-x summaries.

Rules:
  * Writes go only under the V2 output and summary directories.
  * open_store() refuses legacy database names (datalayer*.sqlite) so the live
    or tuning database can never be used as the V2 store.
  * Every file is written to "<name>.tmp" in the same folder, flushed,
    fsync'd, then moved with os.replace(). No partial file is left behind.
  * The JSONL evidence log records every trial, including failed and
    no-signal trials.
  * *_topx.json summaries are deduplicated by candidate_hash: one row per
    candidate, the best score kept, sorted high to low, capped at TopX.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sqlite3
import threading
from pathlib import Path

V2_STORE_NAME = "v2_store.sqlite"
EVIDENCE_NAME = "evidence.jsonl"
LEGACY_DB_NAMES = ("datalayer.sqlite", "datalayer.sqlite-wal", "datalayer.sqlite-shm",
                   "datalayer_tune.sqlite", "datalayer_frozen.sqlite")
VALID_STATUS = ("ok", "no_signal", "failed")


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------ atomic files ----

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


def atomic_write_text(Path_: str | Path, Text: str, Encoding: str = "utf-8") -> Path:
    """Write text to Path_ through Path_.tmp in the same folder: write, fsync, replace.

    Refuses legacy database target paths and fails closed on resolve errors.
    """
    Target = assert_safe_write_target(Path_)
    Target.parent.mkdir(parents=True, exist_ok=True)
    Tmp = Target.with_name(Target.name + ".tmp")
    try:
        with open(Tmp, "w", encoding=Encoding, newline="\n") as F:
            F.write(Text)
            F.flush()
            os.fsync(F.fileno())
        os.replace(Tmp, Target)
    except BaseException:
        try:
            Tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_dir(Target.parent)
    return Target


def atomic_write_json(Path_: str | Path, Obj: object, Indent: int = 2) -> Path:
    return atomic_write_text(Path_, json.dumps(Obj, indent=Indent, sort_keys=True, ensure_ascii=False, allow_nan=True) + "\n")


def atomic_write_bytes(Path_: str | Path, Data: bytes) -> Path:
    Target = assert_safe_write_target(Path_)
    Target.parent.mkdir(parents=True, exist_ok=True)
    Tmp = Target.with_name(Target.name + ".tmp")
    try:
        with open(Tmp, "wb") as F:
            F.write(Data)
            F.flush()
            os.fsync(F.fileno())
        os.replace(Tmp, Target)
    except BaseException:
        try:
            Tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_dir(Target.parent)
    return Target


# ------------------------------------------------------------- evidence -------

def trial_record(
    RunID: str,
    Mode: str,
    TestID: str,
    CandidateHash: str,
    Params: dict,
    Fold: int | None = None,
    Status: str = "ok",
    TopXAvgScore: float | None = None,
    PeakScore: float | None = None,
    NEvents: int | None = None,
    MissingRate: float | None = None,
    NullP: float | None = None,
    Detail: str = "",
    CreatedUTC: str | None = None,
) -> dict:
    """Build one trial record with every key present."""
    if Status not in VALID_STATUS:
        raise ValueError(f"status must be one of {VALID_STATUS}, got {Status!r}")
    return {
        "run_id": RunID, "mode": Mode, "test_id": TestID, "candidate_hash": CandidateHash,
        "params": {str(K): int(V) for K, V in sorted((Params or {}).items())},
        "fold": Fold, "status": Status, "top_x_avg_score": TopXAvgScore, "peak_score": PeakScore,
        "n_events": NEvents, "missing_rate": MissingRate, "null_p": NullP, "detail": Detail,
        "created_utc": CreatedUTC or utc_now(),
    }


class EvidenceLog:
    """Thread-safe JSONL append log with an fsync after every record."""

    def __init__(self, Path_: str | Path):
        self.path = assert_safe_write_target(Path_)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, Record: dict) -> None:
        Line = json.dumps(Record, sort_keys=True, ensure_ascii=False, allow_nan=True) + "\n"
        with self._lock:
            Target = assert_safe_write_target(self.path)
            with open(Target, "a", encoding="utf-8", newline="\n") as F:
                F.write(Line)
                F.flush()
                os.fsync(F.fileno())

    def append_many(self, Records: list[dict]) -> int:
        if not Records:
            return 0
        Lines = "".join(json.dumps(R, sort_keys=True, ensure_ascii=False, allow_nan=True) + "\n" for R in Records)
        with self._lock:
            Target = assert_safe_write_target(self.path)
            with open(Target, "a", encoding="utf-8", newline="\n") as F:
                F.write(Lines)
                F.flush()
                os.fsync(F.fileno())
        return len(Records)

    def read_all(self) -> list[dict]:
        if not self.path.is_file():
            return []
        Out = []
        for Line in self.path.read_text(encoding="utf-8").splitlines():
            Line = Line.strip()
            if Line:
                Out.append(json.loads(Line))
        return Out


# ------------------------------------------------------------- top-x ----------

def dedupe_topx(Rows: list[dict], Score: str = "top_x_avg_score", Key: str = "candidate_hash", IncludeUnscored: bool = False) -> list[dict]:
    """One row per candidate key, keeping the highest score; sorted high to low.
    Rows without a key or a finite score are dropped, unless IncludeUnscored=True:
    then one row per unscored key follows the ranked rows, sorted by key.
    Ties keep the first row."""
    Best: dict[str, dict] = {}
    Unscored: dict[str, dict] = {}
    for Row in Rows:
        K = Row.get(Key)
        S = Row.get(Score)
        if not K:
            continue
        try:
            Sf = float(S) if S is not None else float("nan")
        except (TypeError, ValueError):
            Sf = float("nan")
        if Sf != Sf:                      # missing or NaN score
            if IncludeUnscored and K not in Unscored and K not in Best:
                Unscored[K] = Row
            continue
        if K not in Best or Sf > float(Best[K][Score]):
            Best[K] = Row
    Out = sorted(Best.values(), key=lambda R: (-float(R[Score]), str(R.get(Key))))
    if IncludeUnscored:
        Out.extend(Unscored[K] for K in sorted(Unscored, key=str) if K not in Best)
    return Out


def write_topx(
    SummaryDir: str | Path,
    Name: str,
    Rows: list[dict],
    TopX: int = 10,
    Score: str = "top_x_avg_score",
    Key: str = "candidate_hash",
    IncludeUnscored: bool = False,
) -> Path:
    """Deduplicated, sorted, capped summary written atomically to <Name>_topx.json.
    With IncludeUnscored=True, candidates without a score (no_signal, failed)
    follow the ranked rows, so every candidate is visible in the summary."""
    if TopX < 1:
        raise ValueError("TopX must be >= 1")
    Unique = dedupe_topx(Rows, Score, Key)
    Unscored = dedupe_topx(Rows, Score, Key, IncludeUnscored=True)[len(Unique):] if IncludeUnscored else []
    Payload = {
        "name": Name, "created_utc": utc_now(), "score": Score, "top_x": int(TopX),
        "count_input": len(Rows), "count_unique": len(Unique),
        "count_unscored": len(Unscored),
        "rows": Unique[: int(TopX)] + Unscored,
    }
    return atomic_write_json(Path(SummaryDir) / f"{Name}_topx.json", Payload)


# ------------------------------------------------------------- store ----------

def _safe_resolved_path(DbPath: str | Path) -> Path:
    Raw = Path(DbPath)
    try:
        return Raw.resolve(strict=False)
    except (OSError, RuntimeError):
        return Raw


def _has_legacy_component(Path_: Path) -> bool:
    for Part in Path_.parts:
        Name = str(Part).lower()
        if Name in ("", "/", "\\"):
            continue
        if Name in LEGACY_DB_NAMES or Name.startswith("datalayer"):
            return True
        Stem = Path(Name).stem.lower()
        if Stem in LEGACY_DB_NAMES or Stem.startswith("datalayer"):
            return True
    return False


def is_legacy_db_path(DbPath: str | Path) -> bool:
    """True for raw or resolved paths that name a legacy datalayer* file, sidecar, or folder."""
    Raw = Path(DbPath)
    if _has_legacy_component(Raw):
        return True
    Resolved = _safe_resolved_path(Raw)
    return Resolved != Raw and _has_legacy_component(Resolved)


def assert_safe_write_target(Target: str | Path) -> Path:
    """Resolve a write target; refuse legacy paths and fail closed on resolve errors.

    Unlike is_legacy_db_path() (which fails open on resolve errors for a raw
    non-legacy DB name), output targets must never swallow ELOOP/EACCES.
    """
    Raw = Path(Target)
    if _has_legacy_component(Raw):
        raise ValueError(
            f"refusing legacy database path as write target: raw={Raw} resolved={_safe_resolved_path(Raw)}"
        )
    try:
        Resolved = Raw.resolve(strict=False)
    except (OSError, RuntimeError) as Exc:
        raise OSError(f"cannot resolve output target {Raw}: {Exc}") from Exc
    if _has_legacy_component(Resolved):
        raise ValueError(
            f"refusing legacy database path as write target: raw={Raw} resolved={Resolved}"
        )
    return Resolved


def _assert_not_legacy(DbPath: str | Path) -> Path:
    Raw = Path(DbPath)
    try:
        return assert_safe_write_target(Raw)
    except ValueError as Exc:
        Resolved = _safe_resolved_path(Raw)
        raise ValueError(f"refusing to use a legacy database as the V2 store: raw={Raw} resolved={Resolved}") from Exc


SCHEMA = (
    "CREATE TABLE IF NOT EXISTS v2_runs (run_id TEXT PRIMARY KEY, mode TEXT NOT NULL, started_utc TEXT NOT NULL, "
    "finished_utc TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '', detail_json TEXT NOT NULL DEFAULT '{}');",
    "CREATE TABLE IF NOT EXISTS v2_trials (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, mode TEXT NOT NULL, "
    "test_id TEXT NOT NULL, candidate_hash TEXT NOT NULL, params_json TEXT NOT NULL, fold INTEGER, status TEXT NOT NULL, "
    "top_x_avg_score REAL, peak_score REAL, n_events INTEGER, missing_rate REAL, null_p REAL, "
    "detail TEXT NOT NULL DEFAULT '', created_utc TEXT NOT NULL);",
    "CREATE INDEX IF NOT EXISTS ix_v2_trials_test ON v2_trials (test_id, candidate_hash);",
)


class V2Store:
    """Isolated V2 SQLite store. One short-lived connection per call."""

    def __init__(self, OutDir: str | Path, DbName: str = V2_STORE_NAME):
        self.out_dir = Path(OutDir)
        self.path = _assert_not_legacy(self.out_dir / DbName)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        Conn = self._connect()
        try:
            for Sql in SCHEMA:
                Conn.execute(Sql)
            Conn.commit()
        finally:
            Conn.close()

    def _connect(self) -> sqlite3.Connection:
        Conn = sqlite3.connect(str(self.path), timeout=30)
        Conn.row_factory = sqlite3.Row
        return Conn

    def start_run(self, RunID: str, Mode: str, Note: str = "", Detail: dict | None = None, StartedUTC: str | None = None) -> None:
        Now = StartedUTC or utc_now()
        Conn = self._connect()
        try:
            Conn.execute("INSERT OR REPLACE INTO v2_runs (run_id, mode, started_utc, note, detail_json) VALUES (?, ?, ?, ?, ?)",
                         (RunID, Mode, Now, Note, json.dumps(Detail or {}, sort_keys=True)))
            Conn.commit()
        finally:
            Conn.close()

    def finish_run(self, RunID: str, Detail: dict | None = None, FinishedUTC: str | None = None) -> None:
        Conn = self._connect()
        try:
            if Detail is not None:
                Conn.execute("UPDATE v2_runs SET finished_utc=?, detail_json=? WHERE run_id=?",
                             (FinishedUTC or utc_now(), json.dumps(Detail, sort_keys=True), RunID))
            else:
                Conn.execute("UPDATE v2_runs SET finished_utc=? WHERE run_id=?", (FinishedUTC or utc_now(), RunID))
            Conn.commit()
        finally:
            Conn.close()

    def record(self, Trial: dict) -> int:
        if Trial.get("status") not in VALID_STATUS:
            raise ValueError(f"status must be one of {VALID_STATUS}")
        Conn = self._connect()
        try:
            Cur = Conn.execute(
                "INSERT INTO v2_trials (run_id, mode, test_id, candidate_hash, params_json, fold, status, top_x_avg_score, "
                "peak_score, n_events, missing_rate, null_p, detail, created_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (Trial["run_id"], Trial["mode"], Trial["test_id"], Trial["candidate_hash"],
                 json.dumps(Trial.get("params") or {}, sort_keys=True), Trial.get("fold"), Trial["status"],
                 Trial.get("top_x_avg_score"), Trial.get("peak_score"), Trial.get("n_events"),
                 Trial.get("missing_rate"), Trial.get("null_p"), Trial.get("detail", ""),
                 Trial.get("created_utc") or utc_now()),
            )
            Conn.commit()
            return int(Cur.lastrowid)
        finally:
            Conn.close()

    def record_many(self, Trials: list[dict]) -> int:
        Conn = self._connect()
        try:
            Rows = []
            for T in Trials:
                if T.get("status") not in VALID_STATUS:
                    raise ValueError(f"status must be one of {VALID_STATUS}")
                Rows.append((T["run_id"], T["mode"], T["test_id"], T["candidate_hash"],
                             json.dumps(T.get("params") or {}, sort_keys=True), T.get("fold"), T["status"],
                             T.get("top_x_avg_score"), T.get("peak_score"), T.get("n_events"),
                             T.get("missing_rate"), T.get("null_p"), T.get("detail", ""),
                             T.get("created_utc") or utc_now()))
            Conn.executemany(
                "INSERT INTO v2_trials (run_id, mode, test_id, candidate_hash, params_json, fold, status, top_x_avg_score, "
                "peak_score, n_events, missing_rate, null_p, detail, created_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                Rows,
            )
            Conn.commit()
            return len(Rows)
        finally:
            Conn.close()

    def trials(self, TestID: str | None = None, RunID: str | None = None) -> list[dict]:
        Sql = "SELECT * FROM v2_trials"
        Where, Args = [], []
        if TestID is not None:
            Where.append("test_id=?")
            Args.append(TestID)
        if RunID is not None:
            Where.append("run_id=?")
            Args.append(RunID)
        if Where:
            Sql += " WHERE " + " AND ".join(Where)
        Sql += " ORDER BY id"
        Conn = self._connect()
        try:
            Out = []
            for R in Conn.execute(Sql, Args):
                D = dict(R)
                D["params"] = json.loads(D.pop("params_json") or "{}")
                Out.append(D)
            return Out
        finally:
            Conn.close()

    def topx_rows(self, TestID: str, Score: str = "top_x_avg_score") -> list[dict]:
        """Deduplicated candidate rows for one test, best score per candidate."""
        return dedupe_topx(self.trials(TestID), Score=Score)

    def summary_counts(self) -> dict[str, int]:
        Conn = self._connect()
        try:
            Out: dict[str, int] = {}
            for R in Conn.execute("SELECT status, COUNT(*) AS n FROM v2_trials GROUP BY status"):
                Out[str(R["status"])] = int(R["n"])
            Out["total"] = int(Conn.execute("SELECT COUNT(*) FROM v2_trials").fetchone()[0])
            return Out
        finally:
            Conn.close()
