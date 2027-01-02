"""ut_promote.py - reviewable V2 promotion manifest and separate approved sync flow.

Default mode reads the best gated candidates from the tuning sidecar
(database/tuning_datalayer.sqlite, optional --tuning-db / --run-id) and writes
promotion_manifest.json plus an audit row in tune_promotions. With
--from-json <path> the candidates come from a JSON report or manifest instead.

Sync is a separate, non-default flow:
  python ut_promote.py --sync --approve [--dry-run]

Rules:
  * Gates: provenance-matched baseline (same config_hash and --fake mode),
    fold coverage, missing_rate floor, hit_bound == False, quarantine
    (Rel_Mom_60, Range_Pos_252) and clean FAKEDATA. Ranking tie-breakers are
    mean lift, then fold coverage, then lower missing_rate, then hash.
  * Sync requires --approve; without it the command exits non-zero and writes
    nothing.
  * The frozen snapshot is rejected as a sync target. The live database is
    backed up before writing.
  * Approved updates go into database/datalayer.sqlite through dl_params.py
    (versioned draft -> saved -> default) with source_run_id, manifest_hash
    and applied_utc provenance. Bars, tickers, indicator_state and
    scan_snapshots are never touched.
  * --rollback-from <backup> --approve restores a pre-sync backup.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dl_params  # noqa: E402
import v2_search as vs  # noqa: E402
import v2_tuning as vt  # noqa: E402
from v2_store import atomic_write_json, utc_now  # noqa: E402

MANIFEST_SCHEMA = "sharescan_v2_promotion_manifest_2"
MANIFEST_NAME = "promotion_manifest.json"
QUARANTINE = vt.QUARANTINE


def _finite(Value: object) -> float | None:
    try:
        F = float(Value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return F if F == F and F not in (float("inf"), float("-inf")) else None


def _coverage(Entry: dict) -> float:
    Cov = _finite(Entry.get("fold_coverage"))
    if Cov is not None:
        return Cov
    Ok, Total = _finite(Entry.get("folds_ok")), _finite(Entry.get("folds_total"))
    if Ok is not None and Total is not None and Total > 0:
        return Ok / Total
    return 0.0


def _gate(Entry: dict, BaselineByTest: dict, FakedataClean: bool, MissingFloor: float,
          MinFoldCoverage: float) -> tuple[str, str]:
    """Apply the identical promotion gates to one candidate entry."""
    TestID = str(Entry.get("test_id", ""))
    if TestID in QUARANTINE:
        return "quarantined", QUARANTINE[TestID]
    Tag = str(Entry.get("fakedata_tag", "") or "")
    if not FakedataClean or Tag in vt.BLOCKED_FAKEDATA_TAGS:
        return "blocked_fakedata", "non-CLEAN FAKEDATA gate"
    if bool(Entry.get("hit_bound")):
        return "blocked_hit_bound", "hit_bound is True; best row sits on a window bound"
    Cov = _coverage(Entry)
    if Cov < float(MinFoldCoverage):
        return "blocked_fold_coverage", f"fold coverage {Cov:.4f} < {MinFoldCoverage}"
    Missing = _finite(Entry.get("missing_rate"))
    if Missing is not None and Missing > float(MissingFloor):
        return "blocked_missing_rate", f"missing_rate {Missing:.4f} > {MissingFloor}"
    Lift = _finite(Entry.get("mean_lift"))
    if Lift is None:
        return "blocked_unscored", "candidate has no finite mean lift"
    Base = _finite(Entry.get("baseline_mean_lift"))
    if Base is None:
        Base = _finite(BaselineByTest.get(TestID))
    if Base is None:
        return "no_baseline", f"no provenance-matched default baseline for {TestID}"
    if Lift <= Base:
        return "below_default", f"mean lift {Lift:.6f} <= baseline {Base:.6f}"
    return "eligible", "passes provenance, fold coverage, missing_rate, hit_bound, quarantine and FAKEDATA gates"


def _rank_key(Entry: dict) -> tuple:
    Lift = _finite(Entry.get("mean_lift"))
    Miss = _finite(Entry.get("missing_rate"))
    return (
        0 if Entry.get("status") == "eligible" else 1,
        -(Lift if Lift is not None else -1e18),
        -_coverage(Entry),
        Miss if Miss is not None else 1e18,
        str(Entry.get("candidate_hash", "")),
        str(Entry.get("test_id", "")),
    )


def _source_entries_from_report(Data: dict) -> tuple[list[dict], dict, bool, str]:
    """Extract candidate entries, baselines, fake-clean flag and run_id from JSON."""
    RunID = ""
    Run = Data.get("run")
    if isinstance(Run, dict):
        RunID = str(Run.get("run_id", ""))
    RunID = str(Data.get("run_id", "") or RunID)
    BaseByTest = Data.get("baseline_mean_lift_by_test") or {}
    if not isinstance(BaseByTest, dict):
        BaseByTest = {}
    FakedataClean = bool(Data.get("fakedata_clean", True)) and not bool(Data.get("fakedata_enabled", False))
    for Key in ("candidates", "entries", "rows", "best"):
        Value = Data.get(Key)
        if isinstance(Value, list) and Value:
            return [E for E in Value if isinstance(E, dict)], BaseByTest, FakedataClean, RunID
    return [], BaseByTest, FakedataClean, RunID


def build_manifest_from_json(Data: dict, *, MissingFloor: float = vt.DEFAULT_MISSING_FLOOR,
                             MinFoldCoverage: float = vt.DEFAULT_MIN_FOLD_COVERAGE) -> dict:
    Entries, BaseByTest, FakedataClean, RunID = _source_entries_from_report(Data)
    Out: list[dict] = []
    for Entry in Entries:
        TestID = str(Entry.get("test_id", ""))
        Entry = dict(Entry)
        if "baseline_mean_lift" not in Entry and TestID in BaseByTest:
            Entry["baseline_mean_lift"] = BaseByTest.get(TestID)
        Status, Reason = _gate(Entry, BaseByTest, FakedataClean, MissingFloor, MinFoldCoverage)
        Out.append({
            "test_id": TestID,
            "candidate_hash": str(Entry.get("candidate_hash", "")),
            "params": dict(Entry.get("params") or {}),
            "status": str(Entry.get("status", "")) if Status == "eligible" else Status,
            "gate_status": Status,
            "eligible": Status == "eligible",
            "reason": Reason,
            "hit_bound": bool(Entry.get("hit_bound")),
            "fold_coverage": _coverage(Entry),
            "missing_rate": _finite(Entry.get("missing_rate")),
            "mean_lift": _finite(Entry.get("mean_lift")),
            "mean_score": _finite(Entry.get("mean_score", Entry.get("top_x_avg_score"))),
            "baseline_mean_lift": _finite(Entry.get("baseline_mean_lift")),
            "source_run_id": str(Entry.get("source_run_id", RunID)),
        })
    Out.sort(key=_rank_key)
    return _assemble_manifest(Out, RunID=RunID, Source="json")


def build_manifest_from_tuning(Conn: sqlite3.Connection, RunID: str | None = None, *,
                               MissingFloor: float = vt.DEFAULT_MISSING_FLOOR,
                               MinFoldCoverage: float = vt.DEFAULT_MIN_FOLD_COVERAGE) -> dict:
    Eval = vt.evaluate_run_candidates(Conn, RunID, MissingFloor=MissingFloor, MinFoldCoverage=MinFoldCoverage)
    BaseByTest = Eval.get("baseline_mean_lift_by_test") or {}
    FakedataClean = bool(Eval.get("fakedata_clean", False))
    Run = Eval["run"]
    Out: list[dict] = []
    for Entry in Eval["candidates"]:
        Status, Reason = _gate(Entry, BaseByTest, FakedataClean, MissingFloor, MinFoldCoverage)
        Out.append({
            "test_id": str(Entry["test_id"]),
            "candidate_hash": str(Entry["candidate_hash"]),
            "params": dict(Entry.get("params") or {}),
            "status": Status,
            "gate_status": Status,
            "eligible": Status == "eligible",
            "reason": Reason,
            "hit_bound": bool(Entry.get("hit_bound")),
            "fold_coverage": _coverage(Entry),
            "folds_ok": int(Entry.get("folds_ok") or 0),
            "folds_total": int(Entry.get("folds_total") or 0),
            "missing_rate": _finite(Entry.get("missing_rate")),
            "mean_lift": _finite(Entry.get("mean_lift")),
            "mean_score": _finite(Entry.get("mean_score")),
            "peak_score": _finite(Entry.get("peak_score")),
            "baseline_mean_lift": _finite(Entry.get("baseline_mean_lift")),
            "source_run_id": str(Run.get("run_id", "")),
        })
    Out.sort(key=_rank_key)
    return _assemble_manifest(Out, RunID=str(Run.get("run_id", "")), Source="tuning_db",
                              ConfigHash=str(Run.get("config_hash", "")),
                              FakedataEnabled=bool(Run.get("fakedata_enabled")),
                              FakedataSeed=int(Run.get("fakedata_seed") or 0))


def _assemble_manifest(Entries: list[dict], *, RunID: str, Source: str, ConfigHash: str = "",
                       FakedataEnabled: bool = False, FakedataSeed: int = 0) -> dict:
    Canonical = json.dumps(Entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    Hash = hashlib.sha256(Canonical.encode("utf-8")).hexdigest()
    ManifestID = "pm-" + Hash[:16]
    Eligible = sum(1 for E in Entries if E.get("eligible"))
    Quarantined = sum(1 for E in Entries if E.get("status") == "quarantined")
    Blocked = len(Entries) - Eligible - Quarantined
    return {
        "schema": MANIFEST_SCHEMA,
        "manifest_id": ManifestID,
        "manifest_hash": Hash,
        "created_utc": utc_now(),
        "source": Source,
        "run_id": RunID,
        "config_hash": ConfigHash,
        "fakedata_enabled": bool(FakedataEnabled),
        "fakedata_seed": int(FakedataSeed),
        "quarantine": dict(QUARANTINE),
        "counts": {
            "tests": len(Entries), "eligible": Eligible, "quarantined": Quarantined,
            "blocked": Blocked, "blocked_hit_bound": sum(1 for E in Entries if E.get("status") == "blocked_hit_bound"),
            "no_baseline": sum(1 for E in Entries if E.get("status") == "no_baseline"),
            "below_default": sum(1 for E in Entries if E.get("status") == "below_default"),
        },
        "entries": Entries,
    }


def _log_promotion(Conn: sqlite3.Connection, Manifest: dict, OutputPath: Path) -> None:
    vt.ensure_schema(Conn)
    Counts = Manifest.get("counts") or {}
    Conn.execute(
        "INSERT OR REPLACE INTO tune_promotions (manifest_id, run_id, manifest_hash, created_utc, eligible_count, "
        "quarantined_count, blocked_count, output_path, applied_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '')",
        (str(Manifest.get("manifest_id", "")), str(Manifest.get("run_id", "")),
         str(Manifest.get("manifest_hash", "")), str(Manifest.get("created_utc") or utc_now()),
         int(Counts.get("eligible", 0)), int(Counts.get("quarantined", 0)), int(Counts.get("blocked", 0)),
         str(OutputPath)),
    )
    Conn.commit()


def _mark_applied(Conn: sqlite3.Connection, ManifestID: str, ManifestHash: str, AppliedUTC: str) -> None:
    vt.ensure_schema(Conn)
    Conn.execute("UPDATE tune_promotions SET applied_utc=? WHERE manifest_id=? AND manifest_hash=?",
                 (AppliedUTC, ManifestID, ManifestHash))
    Conn.commit()


# ------------------------------------------------------------ sync -----------

def _parameter_name(TestID: str, Window: str) -> str:
    Name = re.sub(r"[^a-z0-9_]+", "_", f"{TestID}_{Window}".lower()).strip("_")
    Name = re.sub(r"_+", "_", Name)
    if not Name or not Name[0].isalpha():
        Name = "v2_" + Name
    return Name


def _backup_live(LivePath: Path, BackupDir: Path) -> Path:
    BackupDir.mkdir(parents=True, exist_ok=True)
    Stamp = utc_now().replace(":", "").replace("-", "")
    Backup = BackupDir / f"pre_sync_{Stamp}_{LivePath.name}"
    Tmp = Backup.with_name(Backup.name + ".tmp")
    Tmp.unlink(missing_ok=True)
    Src = sqlite3.connect(f"file:{LivePath.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)
    try:
        Dst = sqlite3.connect(str(Tmp), timeout=30.0)
        try:
            Src.backup(Dst)
            Dst.commit()
        finally:
            Dst.close()
    finally:
        Src.close()
    import os
    try:
        with open(Tmp, "rb") as F:
            os.fsync(F.fileno())
    except OSError:
        pass
    os.replace(Tmp, Backup)
    return Backup


def _sync_plan(Manifest: dict) -> list[dict]:
    Entries = [E for E in (Manifest.get("entries") or []) if E.get("eligible")]
    Plan: list[dict] = []
    for Entry in Entries:
        TestID = str(Entry.get("test_id", ""))
        Params = dict(Entry.get("params") or {})
        # Validate type, bounds and ordering with v2_search before any write.
        Clean = vs.validate_params(TestID, Params)
        Bounds = vs.effective_bounds(TestID)
        Rows = []
        for Window in sorted(Clean):
            Lo, Hi = Bounds[Window]
            Rows.append({"parameter": _parameter_name(TestID, Window), "test_id": TestID, "window": Window,
                         "value": int(Clean[Window]), "min": int(Lo), "max": int(Hi)})
        Plan.append({"test_id": TestID, "candidate_hash": str(Entry.get("candidate_hash", "")),
                     "source_run_id": str(Entry.get("source_run_id") or Manifest.get("run_id") or ""),
                     "parameters": Rows})
    return Plan


def apply_manifest(Manifest: dict, LivePath: str | Path, *, BackupsDir: str | Path = "backups",
                   Approve: bool = False, DryRun: bool = False,
                   TuningConn: sqlite3.Connection | None = None) -> tuple[int, dict]:
    """Apply an approved manifest to database/datalayer.sqlite via dl_params.

    Returns (exit_code, result). Non-zero on write-guard refusal, missing
    approval, validation failure or integrity error.
    """
    if not Approve:
        return 2, {"error": "sync requires explicit --approve"}
    try:
        Target = vt.assert_live_sync_target(LivePath)
    except vt.TuningWriteRefused as Exc:
        return 2, {"error": str(Exc)}
    if not Target.is_file():
        return 3, {"error": f"live database not found: {Target}"}
    try:
        Plan = _sync_plan(Manifest)
    except (KeyError, ValueError) as Exc:
        return 3, {"error": f"parameter validation failed: {type(Exc).__name__}: {Exc}"}
    if DryRun:
        return 0, {"dry_run": True, "target": str(Target), "would_apply": Plan,
                   "eligible_count": len(Plan)}
    Backup = _backup_live(Target, Path(BackupsDir))
    AppliedUTC = utc_now()
    ManifestHash = str(Manifest.get("manifest_hash", ""))
    ManifestID = str(Manifest.get("manifest_id", ""))
    RunID = str(Manifest.get("run_id", ""))
    Conn = sqlite3.connect(str(Target), timeout=30.0, isolation_level=None)
    try:
        if not dl_params.step7_ready(Conn):
            return 3, {"error": "parameter tables are missing or not Step 7", "backup": str(Backup)}
        Default = dl_params.load_default(Conn)
        if Default is None:
            return 3, {"error": "no default parameter set", "backup": str(Backup)}
        Provenance = f"source_run_id={RunID}; manifest_hash={ManifestHash}; applied_utc={AppliedUTC}"
        try:
            Conn.execute("BEGIN IMMEDIATE")
            SetId = dl_params.create_draft(
                Conn, Default.name, None, CopyFrom=(Default.name, Default.version),
                Description=f"V2 promotion from run {RunID}; {Provenance}",
            )
            for Entry in Plan:
                for Row in Entry["parameters"]:
                    Name = Row["parameter"]
                    Source = f"v2_promotion:{RunID}"
                    Note = f"{Provenance}; test={Entry['test_id']}; window={Row['window']}; candidate={Entry['candidate_hash']}"
                    Existing = Conn.execute(
                        "SELECT 1 FROM scan_parameters WHERE set_id=? AND name=?", (SetId, Name)
                    ).fetchone()
                    if Existing is not None:
                        dl_params.set_value(Conn, SetId, Name, int(Row["value"]))
                    else:
                        # define_param with strict int type and window bounds.
                        dl_params.define_param(Conn, SetId, Name, int(Row["value"]), "int", "window",
                                               Min=int(Row["min"]), Max=int(Row["max"]),
                                               Source=Source, Note=Note)
            dl_params.save_set(Conn, SetId)
            Version = int(Conn.execute("SELECT version FROM parameter_sets WHERE id=?", (SetId,)).fetchone()[0])
            dl_params.set_default(Conn, Default.name, Version)
            Conn.execute("COMMIT")
        except (dl_params.ParameterError, ValueError, sqlite3.DatabaseError) as Exc:
            try:
                Conn.execute("ROLLBACK")
            except sqlite3.DatabaseError:
                pass
            return 3, {"error": f"dl_params rejected the update: {type(Exc).__name__}: {Exc}",
                       "backup": str(Backup)}
    finally:
        Conn.close()
    if TuningConn is not None:
        try:
            _mark_applied(TuningConn, ManifestID, ManifestHash, AppliedUTC)
        except sqlite3.DatabaseError:
            pass
    return 0, {
        "applied": True, "target": str(Target), "backup": str(Backup), "applied_utc": AppliedUTC,
        "profile": f"{Default.name} v{Version}", "applied_count": len(Plan),
        "source_run_id": RunID, "manifest_hash": ManifestHash,
        "rollback": f"python ut_promote.py --rollback-from {Backup} --approve",
    }


def rollback_from_backup(BackupPath: str | Path, LivePath: str | Path, *, Approve: bool = False) -> tuple[int, dict]:
    if not Approve:
        return 2, {"error": "rollback requires explicit --approve"}
    try:
        Target = vt.assert_live_sync_target(LivePath)
    except vt.TuningWriteRefused as Exc:
        return 2, {"error": str(Exc)}
    Backup = Path(BackupPath)
    if not Backup.is_file():
        return 3, {"error": f"backup not found: {Backup}"}
    Tmp = Target.with_name(Target.name + ".rollback.tmp")
    Tmp.unlink(missing_ok=True)
    try:
        Src = sqlite3.connect(f"file:{Backup.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)
        try:
            Dst = sqlite3.connect(str(Tmp), timeout=30.0)
            try:
                Src.backup(Dst)
                Dst.commit()
            finally:
                Dst.close()
        finally:
            Src.close()
        import os
        with open(Tmp, "rb") as F:
            os.fsync(F.fileno())
        os.replace(Tmp, Target)
        for Suffix in ("-wal", "-shm"):
            Path(str(Target) + Suffix).unlink(missing_ok=True)
    except (OSError, sqlite3.DatabaseError) as Exc:
        Tmp.unlink(missing_ok=True)
        return 3, {"error": f"rollback failed: {type(Exc).__name__}: {Exc}"}
    return 0, {"restored": True, "target": str(Target), "backup": str(Backup)}


# ------------------------------------------------------------ CLI ------------

def _build_parser() -> argparse.ArgumentParser:
    Parser = argparse.ArgumentParser(
        prog="ut_promote.py",
        description="Build a reviewable V2 promotion manifest and optionally sync it after approval.",
    )
    Parser.add_argument("--tuning-db", default=f"database/{vt.TUNING_DB_NAME}",
                        help="tuning sidecar database (default: database/tuning_datalayer.sqlite)")
    Parser.add_argument("--run-id", default=None, help="tuning run id (default: latest run)")
    Parser.add_argument("--from-json", default=None, help="read candidates from a JSON report/manifest instead of the tuning DB")
    Parser.add_argument("--out", default=MANIFEST_NAME, help=f"manifest output path (default: {MANIFEST_NAME})")
    Parser.add_argument("--missing-floor", type=float, default=vt.DEFAULT_MISSING_FLOOR)
    Parser.add_argument("--min-fold-coverage", type=float, default=vt.DEFAULT_MIN_FOLD_COVERAGE)
    Parser.add_argument("--sync", action="store_true", help="apply an approved manifest to database/datalayer.sqlite")
    Parser.add_argument("--manifest", default=None, help="manifest path to sync (default: built manifest or --out)")
    Parser.add_argument("--approve", action="store_true", help="explicit approval for sync/rollback")
    Parser.add_argument("--dry-run", action="store_true", help="validate sync plan without writing")
    Parser.add_argument("--target-db", default=f"database/{vt.LIVE_DB_NAME}", help="live database (never frozen)")
    Parser.add_argument("--backups-dir", default="backups", help="folder for the pre-sync backup")
    Parser.add_argument("--rollback-from", default=None, help="restore a pre-sync backup into the live database")
    return Parser


def main(Args: list[str] | None = None) -> int:
    Opt = _build_parser().parse_args(Args)
    if Opt.rollback_from:
        Code, Result = rollback_from_backup(Opt.rollback_from, Opt.target_db, Approve=Opt.approve)
        print(json.dumps(Result, sort_keys=True))
        return Code

    if Opt.sync and Opt.manifest and not Opt.approve:
        print(json.dumps({"error": "sync requires explicit --approve"}), file=sys.stderr)
        return 2
    TuningConn = None
    try:
        if Opt.sync and Opt.manifest:
            try:
                Manifest = json.loads(Path(Opt.manifest).read_text(encoding="utf-8"))
            except (OSError, ValueError) as Exc:
                print(json.dumps({"error": f"cannot read manifest: {Exc}"}), file=sys.stderr)
                return 3
            if not Opt.approve:
                print(json.dumps({"error": "sync requires explicit --approve"}), file=sys.stderr)
                return 2
            try:
                TuningConn = vt.connect_tuning(Opt.tuning_db)
            except (OSError, ValueError):
                TuningConn = None
            Code, Result = apply_manifest(Manifest, Opt.target_db, BackupsDir=Opt.backups_dir,
                                          Approve=True, DryRun=Opt.dry_run, TuningConn=TuningConn)
            print(json.dumps(Result, sort_keys=True))
            return Code
        if Opt.sync and not Opt.approve:
            print(json.dumps({"error": "sync requires explicit --approve"}), file=sys.stderr)
            return 2
        if Opt.from_json:
            try:
                Data = json.loads(Path(Opt.from_json).read_text(encoding="utf-8"))
            except (OSError, ValueError) as Exc:
                print(json.dumps({"error": f"cannot read --from-json: {Exc}"}), file=sys.stderr)
                return 3
            Manifest = build_manifest_from_json(Data, MissingFloor=Opt.missing_floor,
                                                MinFoldCoverage=Opt.min_fold_coverage)
        else:
            try:
                TuningConn = vt.connect_tuning(Opt.tuning_db)
            except (OSError, ValueError) as Exc:
                print(json.dumps({"error": str(Exc)}), file=sys.stderr)
                return 2
            vt.ensure_schema(TuningConn)
            try:
                Manifest = build_manifest_from_tuning(TuningConn, Opt.run_id, MissingFloor=Opt.missing_floor,
                                                      MinFoldCoverage=Opt.min_fold_coverage)
            except KeyError as Exc:
                print(json.dumps({"error": str(Exc)}), file=sys.stderr)
                return 3
        atomic_write_json(Opt.out, Manifest)
        if TuningConn is not None:
            _log_promotion(TuningConn, Manifest, Path(Opt.out))
        if not Opt.sync:
            print(json.dumps({"manifest": Opt.out, "manifest_id": Manifest["manifest_id"],
                              "counts": Manifest["counts"]}, sort_keys=True))
            return 0
        Code, Result = apply_manifest(Manifest, Opt.target_db, BackupsDir=Opt.backups_dir,
                                      Approve=True, DryRun=Opt.dry_run, TuningConn=TuningConn)
        print(json.dumps(Result, sort_keys=True))
        return Code
    finally:
        if TuningConn is not None:
            TuningConn.close()


if __name__ == "__main__":
    raise SystemExit(main())
