"""tn_sensitivity.py - Step 6 real-database sensitivity sweeps and kill-gate.

This module is explicitly blocked (skipped with a reason code) when the real
database `database/datalayer.sqlite` is absent. It never creates or writes to
that database; the database is opened read-only by tn_arena.load_snapshot().

Slices:
  full       all dates
  post_2000  start year 2000
  post_2010  start year 2010

Kill gate (config-driven, no magic numbers in gate logic):
  * every required slice has enough effective events;
  * the cost-adjusted lift is positive in at least min_positive_slices slices;
  * plateau neighbour agreement is at least min_plateau_agreement;
  * null-test p-value is at most max_null_p;
  * trial count is not above max_trials_for_accept.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

import tn_eval as ve
import tune as vh
from tn_arena import Arena, TickerSeries, load_snapshot
from tn_store import is_legacy_db_path

DEFAULT_DB = "database/datalayer.sqlite"
BLOCKED_REASON = "database_absent"
SENSITIVITY_SCHEMA = "sharescan_v2_sensitivity_v1"

SLICES: tuple[tuple[str, int | None], ...] = (
    ("full", None),
    ("post_2000", 2000),
    ("post_2010", 2010),
)


@dataclass(frozen=True)
class KillGateConfig:
    min_effective_count: int = 30
    min_cost_adjusted_lift: float = 0.0
    min_plateau_agreement: float = 0.5
    max_null_p: float = 0.10
    max_trials_for_accept: int = 20
    min_positive_slices: int = 2
    eps: float = 1e-12


def real_db_gate(DbPath: str | Path = DEFAULT_DB) -> dict:
    """Return ready or blocked; never creates the database."""
    Path_ = Path(DbPath)
    if not Path_.is_file():
        return {
            "status": "blocked",
            "reason_code": BLOCKED_REASON,
            "path": str(Path_),
            "detail": "database/datalayer.sqlite is absent; sensitivity and kill-gate are skipped",
        }
    return {"status": "ready", "path": str(Path_), "size_bytes": Path_.stat().st_size}


def slice_arena(Arena_: Arena, StartYear: int | None = None, EndYear: int | None = None) -> Arena:
    """Copy an Arena restricted to a year range (inclusive). Input is not mutated."""
    import datetime as _dt

    def _keep(Day: int) -> bool:
        Year = _dt.date.fromordinal(int(Day)).year
        if StartYear is not None and Year < int(StartYear):
            return False
        if EndYear is not None and Year > int(EndYear):
            return False
        return True

    Dates = np.array([int(D) for D in Arena_.dates.tolist() if _keep(int(D))], dtype=np.int64)
    Tickers: dict[str, TickerSeries] = {}
    for Name, S in Arena_.tickers.items():
        Mask = np.array([_keep(int(D)) for D in S.day.tolist()], dtype=bool)
        if not Mask.any():
            continue
        Kw = {}
        for Field in ("day", "open", "high", "low", "close", "volume", "usable", "quarantine",
                      "pre_validation", "right_censored", "era", "codes", "fakedata"):
            Arr = getattr(S, Field, None)
            if Arr is None:
                continue
            if len(Arr) != Mask.size:
                continue
            Kw[Field] = Arr[Mask].copy()
        Tickers[Name] = replace(S, **Kw)
    FakeSeries = {}
    for Name, Arr in dict(getattr(Arena_, "fakedata_series", {}) or {}).items():
        S = Arena_.tickers.get(Name)
        if S is None or Name not in Tickers or len(Arr) != S.day.size:
            continue
        Mask = np.array([_keep(int(D)) for D in S.day.tolist()], dtype=bool)
        FakeSeries[Name] = np.asarray(Arr)[Mask].copy()
    return Arena(
        dates=Dates, tickers=Tickers, validated_from=Arena_.validated_from,
        delist_gap_days=Arena_.delist_gap_days, source=Arena_.source,
        benchmark_ticker=Arena_.benchmark_ticker,
        scan_skipped=dict(getattr(Arena_, "scan_skipped", {})),
        fakedata_enabled=bool(getattr(Arena_, "fakedata_enabled", False)),
        fakedata_seed=int(getattr(Arena_, "fakedata_seed", 0)),
        fakedata_generator_version=str(getattr(Arena_, "fakedata_generator_version", "")),
        fakedata_audit=dict(getattr(Arena_, "fakedata_audit", {}) or {}),
        fakedata_series=FakeSeries,
    )


def evaluate_kill_gate(
    Slices: dict[str, dict],
    Config: KillGateConfig | None = None,
) -> dict:
    """Apply the kill gate to per-slice metrics.

    Each slice dict may carry: effective_count, cost_adjusted_lift,
    plateau_agreement, null_p, trials_count. Missing keys fail their checks.
    """
    Cfg = Config or KillGateConfig()

    def _num(Section: dict, Key: str) -> float | None:
        V = Section.get(Key)
        if V is None:
            return None
        try:
            F = float(V)
        except (TypeError, ValueError):
            return None
        return F if np.isfinite(F) else None

    Reasons: list[str] = []
    SliceChecks: dict[str, dict] = {}
    Positive = 0
    AllEnough = bool(Slices)
    for Name, Section in Slices.items():
        Eff = _num(Section, "effective_count")
        Lift = _num(Section, "cost_adjusted_lift")
        Enough = bool(Eff is not None and Eff >= Cfg.min_effective_count)
        PositiveSlice = bool(Lift is not None and Lift > Cfg.min_cost_adjusted_lift + Cfg.eps)
        if not Enough:
            AllEnough = False
            Reasons.append(f"{Name}:insufficient_effective_count")
        if PositiveSlice:
            Positive += 1
        else:
            Reasons.append(f"{Name}:cost_adjusted_lift_not_positive")
        SliceChecks[Name] = {"effective_count_ok": Enough, "positive_cost_adjusted_lift": PositiveSlice}

    if not AllEnough:
        Reasons.append("slice_effective_count_gate_failed")
    if Positive < int(Cfg.min_positive_slices):
        Reasons.append("too_few_positive_slices")

    # Stability and null separation are read from the full slice when present,
    # else from the first available slice.
    Base = Slices.get("full") or next(iter(Slices.values()), {})
    Plateau = _num(Base, "plateau_agreement")
    NullP = _num(Base, "null_p")
    Trials = _num(Base, "trials_count")
    PlateauOk = bool(Plateau is not None and Plateau >= Cfg.min_plateau_agreement - Cfg.eps)
    NullOk = bool(NullP is not None and NullP <= Cfg.max_null_p + Cfg.eps)
    TrialsOk = bool(Trials is None or Trials <= Cfg.max_trials_for_accept)
    if not PlateauOk:
        Reasons.append("plateau_agreement_below_min")
    if not NullOk:
        Reasons.append("null_p_above_max")
    if not TrialsOk:
        Reasons.append("high_trial_cap")

    Passed = bool(AllEnough and Positive >= int(Cfg.min_positive_slices) and PlateauOk and NullOk and TrialsOk)
    return {
        "schema": SENSITIVITY_SCHEMA,
        "verdict": "pass" if Passed else "fail",
        "reasons": Reasons or ["all_checks_passed"],
        "config": asdict(Cfg),
        "config_hash": ve.compute_config_hash(Cfg),
        "checks": {
            "slices": SliceChecks,
            "positive_slices": Positive,
            "min_positive_slices": int(Cfg.min_positive_slices),
            "plateau_ok": PlateauOk,
            "null_ok": NullOk,
            "trial_cap_ok": TrialsOk,
        },
    }


def run_sensitivity(
    DbPath: str | Path = DEFAULT_DB,
    TestIDs: list[str] | None = None,
    OutDir: str | Path = "v2_out",
    SummaryDir: str | Path = "v2_summary",
    BaseCfg: vh.HarnessConfig | None = None,
    StrictDb: bool = False,
    FakeData: bool = False,
    FakeDataSeed: int = 0,
) -> dict:
    """Run sensitivity sweeps when the real database exists; else return blocked.

    A legacy datalayer* --db warns by default (read-only open) and raises
    ValueError with StrictDb=True. Output targets are validated before writes.
    """
    if is_legacy_db_path(DbPath) and StrictDb:
        raise ValueError(f"refusing legacy database path for --db with --strict-db: {DbPath}")
    vh.validate_output_paths(OutDir, SummaryDir)
    Gate = real_db_gate(DbPath)
    if Gate["status"] != "ready":
        return {"schema": SENSITIVITY_SCHEMA, "sensitivity": Gate}
    Arena_ = load_snapshot(DbPath, Start=None, End=None, FakeData=bool(FakeData), FakeDataSeed=int(FakeDataSeed))
    Tests = list(TestIDs or [])
    Cfg = BaseCfg or vh.HarnessConfig()
    Reports = {}
    for Name, StartYear in SLICES:
        Sub = slice_arena(Arena_, StartYear=StartYear)
        SliceCfg = replace(
            Cfg, Mode="eval", FakeData=bool(FakeData or Cfg.FakeData),
            OutDir=str(Path(OutDir) / Name), SummaryDir=str(Path(SummaryDir) / Name),
        )
        Reports[Name] = vh.run_harness(Sub, Tests, SliceCfg, RunID=f"sensitivity_{Name}")
    return {"schema": SENSITIVITY_SCHEMA, "sensitivity": {"status": "ran", "slices": list(Reports),
            "fakedata": vh.fakedata_provenance(Arena_, replace(Cfg, FakeData=bool(FakeData or Cfg.FakeData)))}}


def main(argv: list[str] | None = None) -> int:
    Parser = argparse.ArgumentParser(prog="tn_sensitivity", description="ShareScan sensitivity sweep and kill-gate")
    Parser.add_argument("--db", default=DEFAULT_DB)
    Parser.add_argument("--strict-db", action="store_true",
                        help="fail if --db is a legacy datalayer* path (default: warn and open read-only)")
    Parser.add_argument("--tests", default="", help="comma-separated test IDs (empty: all scored)")
    Parser.add_argument("--out-dir", default="v2_out")
    Parser.add_argument("--summary-dir", default="v2_summary")
    Parser.add_argument("--fake", action="store_true",
                        help="allow eligible FAKEDATA rows for initial tuning only (read-only)")
    Parser.add_argument("--seed", type=int, default=0)
    Args = Parser.parse_args(argv)
    try:
        if is_legacy_db_path(Args.db):
            if Args.strict_db:
                raise ValueError(f"refusing legacy database path for --db with --strict-db: {Args.db}")
            print(f"warning: --db {Args.db} is a legacy database path; opening read-only", file=sys.stderr)
        vh.validate_output_paths(Args.out_dir, Args.summary_dir)
    except (ValueError, OSError) as Exc:
        print(f"error: {type(Exc).__name__}: {Exc}", file=sys.stderr)
        return 1
    Gate = real_db_gate(Args.db)
    if Gate["status"] != "ready":
        print(json.dumps({"schema": SENSITIVITY_SCHEMA, "sensitivity": Gate}, indent=2, sort_keys=True))
        return 2
    if not Args.tests.strip():
        import tn_purpose as stp
        Tests = list(stp.SCORED_IDS)
    else:
        Tests = [T.strip() for T in Args.tests.split(",") if T.strip()]
    try:
        Report = run_sensitivity(Args.db, Tests, Args.out_dir, Args.summary_dir,
                                 StrictDb=Args.strict_db, FakeData=bool(Args.fake), FakeDataSeed=int(Args.seed))
    except (ValueError, OSError) as Exc:
        print(f"error: {type(Exc).__name__}: {Exc}", file=sys.stderr)
        return 1
    print(json.dumps(Report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
