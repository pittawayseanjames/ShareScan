"""tune.py - ShareScan CLI orchestrator: eval, walk, plateau and null modes.

Flow:
  load arena (read once, closed)  ->  build frozen ternary event table
  ->  purged/embargoed folds  ->  candidate list per test (tn_search)
  ->  score each candidate per fold: signals from the arena, labels from the
      event table  ->  out-of-fold deduplication by candidate_hash
  ->  evidence JSONL (every trial, including failed and no-signal)  +  V2 store
  ->  deduplicated <test>_topx.json in --summary-dir.

Score of a candidate in one fold:
  top_x_avg_score   mean ternary label (+1 good, 0 flat, -1 bad) of the top
                    TopPct of events ranked by the candidate's signal value
  lift              top_x_avg_score minus the mean label of all events scored
                    in that fold with a finite signal
  missing_rate      share of valid fold events whose signal is NaN
  a fold is "no_signal" when the signal coverage is below 1 - MissingFloor
  or fewer than MinEvents events have a finite signal.

Modes:
  eval      all folds, one evidence row per (candidate, fold); summary ranks
            candidates by the fold-mean top_x_avg_score.
  walk      the same scoring, plus a walk diagnostics file with the fold signs
            and the out-of-fold deduplication counts.
  plateau   eval plus neighbor agreement: neighbors are candidates that differ
            in exactly one window by one adjacent value. neighbor_agreement is
            the share of neighbors with the same lift sign; plateau_score is
            the mean fold-mean score of the candidate and its neighbors.
  null      eval plus a null baseline: labels are shuffled or circularly
            shifted Nulls times; null_p = (1 + #null >= observed) / (Nulls + 1)
            on the fold-mean lift.

Executor: <= 3 threads runs on threads, more runs on processes (auto).
Writes: --out-dir/evidence.jsonl, --out-dir/v2_store.sqlite,
--summary-dir/<test>_topx.json. All file writes are atomic (.tmp + fsync +
os.replace). SIGINT/SIGTERM/deadline stop new work, flush the evidence rows
already done, and write partial summaries marked "partial": true.

Signal sources:
  builtin  V2-native signals for a small set of tests (Mom_20, Rel_Mom_60,
           Drawdown_252, Range_Pos_252, Vol_Ratio, Dist_SMA_50, ATR_Pct).
  legacy   optional read-only adapter: lazily imports scan_tests and calls the
           legacy formula with the candidate windows on a table built from the
           arena arrays (basic OHLCV columns only). Never imported by default
           and never imported by any other V2 module.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import signal
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

import tn_purpose as stp
import tn_events as ev
import tn_search as vs
import tn_signals as tsig
import tn_store as st
from tn_store import is_legacy_db_path
from tn_arena import (
    Arena, Fold, benchmark_available, benchmark_coverage, benchmark_usable_bars,
    load_snapshot, make_folds, FAKEDATA_GENERATOR_VERSION, FAKEDATA_GENERATOR_METHOD,
    STAGE_INITIAL_TUNING,
)
from tn_events import EventTable, build_events, circular_shift_null, shuffle_null
from tn_outcomes import Costs

BUILTIN_TESTS = tsig.SUPPORTED_IDS
# Explicit reason codes recorded in the evidence detail (never a silent drop).
REASON_BUILTIN_UNSUPPORTED = "builtin_unsupported"
REASON_UNKNOWN_TEST = "unknown_test_id"
REASON_SIGNAL_ERROR = "signal_error"
REASON_INSUFFICIENT_EVENTS = "insufficient_events"
REASON_MISSING_BENCHMARK = "missing_benchmark"
REASON_MISSING_FLOOR = "missing_floor"
REASON_CANDIDATE_ERROR = "candidate_error"
_STOP = threading.Event()


class UnsupportedTestError(ValueError):
    """Requested test IDs cannot be evaluated; carries a reason_code and details."""

    def __init__(self, ReasonCode: str, Detail: dict):
        super().__init__(f"{ReasonCode}: {Detail}")
        self.reason_code = ReasonCode
        self.detail = Detail


@dataclass(frozen=True)
class HarnessConfig:
    OutDir: str = "v2_out"
    SummaryDir: str = "v2_summary"
    Mode: str = "eval"                 # eval, walk, plateau, null
    NFolds: int = 5
    HorizonDays: int = 28
    EmbargoDays: int = 5
    SealedYears: float = 2.0
    MinTrainDays: int = 252
    Scale: str = "vol"
    Horizon: int = 28
    KSigma: float = 0.75
    MinMove: float = 0.02
    VolWindow: int = 60
    CohortTop: float = 0.30
    CohortBottom: float = 0.30
    MinCohort: int = 20
    TopPct: float = 0.10
    MissingFloor: float = 0.30
    MinEvents: int = 10
    MaxCandidates: int = 17
    CandidateMethod: str = "auto"
    Nulls: int = 0
    NullMethod: str = "circular"       # circular or shuffle
    Seed: int = 0
    Threads: int = 1
    DeadlineSec: float | None = None
    SignalSource: str = "builtin"      # builtin or legacy
    TopX: int = 10
    ExcludeRelative: bool = False
    FakeData: bool = False             # --fake: initial tuning only, read-only

    def __post_init__(self) -> None:
        if self.Mode not in ("eval", "walk", "plateau", "null"):
            raise ValueError("Mode must be eval, walk, plateau or null")
        if self.Mode == "null" and self.Nulls < 1:
            raise ValueError("null mode needs Nulls >= 1")
        if self.NullMethod not in ("circular", "shuffle"):
            raise ValueError("NullMethod must be circular or shuffle")
        if self.SignalSource not in ("builtin", "legacy"):
            raise ValueError("SignalSource must be builtin or legacy")
        if not (0.0 < self.TopPct <= 1.0):
            raise ValueError("TopPct must be in (0, 1]")

    def event_config(self) -> ev.EventConfig:
        return ev.EventConfig(
            horizon=self.Horizon, scale=self.Scale, k_sigma=self.KSigma, min_move=self.MinMove,
            vol_window=self.VolWindow, cohort_top=self.CohortTop, cohort_bottom=self.CohortBottom,
            min_cohort=self.MinCohort, costs=Costs(), use_relative=self.ExcludeRelative,
        )


def resolve_executor(Threads: int) -> str:
    """<= 3 threads -> thread executor, more -> process executor."""
    return "thread" if int(Threads) <= 3 else "process"


def _done() -> bool:
    return _STOP.is_set()


# ------------------------------------------------------------ signals --------

_MISSING = object()


def _usable(S, Pos: int):
    U = np.where(S.usable[: int(Pos) + 1])[0]
    return U


def signal_builtin(Arena_: Arena, Ticker: str, Pos: int, TestID: str, Params: dict) -> float:
    """V2-native signal value at one anchor bar. NaN when it cannot be computed."""
    if TestID not in tsig.HANDLERS:
        raise KeyError(f"no builtin signal for {TestID}")
    return tsig.signal_at(Arena_, Ticker, Pos, TestID, Params)


def signal_legacy(Arena_: Arena, Ticker: str, Pos: int, TestID: str, Params: dict) -> float:
    """Optional read-only adapter to the legacy formula (basic OHLCV table only)."""
    S = Arena_.tickers.get(Ticker)
    if S is None or Pos < 0 or Pos >= len(S) or not S.usable[Pos]:
        return float("nan")
    import pandas as pd  # local import: only the legacy adapter needs pandas
    import scan_tests as Legacy  # read-only reference, lazy import

    U = _usable(S, Pos)
    if U.size < 2:
        return float("nan")
    Frame = pd.DataFrame({
        "Open": S.open[U].astype(float), "High": S.high[U].astype(float),
        "Low": S.low[U].astype(float), "Close": S.close[U].astype(float),
        "Volume": S.volume[U].astype(float),
    })
    Frame["Ret_1"] = Frame["Close"].pct_change()
    from tn_arena import benchmark_close
    Bench = benchmark_close(Arena_, Ticker, S.day[U])
    if Bench is None:
        Frame["Bench_Close"] = np.full(U.size, np.nan)
        Frame["Bench_Ret_1"] = np.full(U.size, np.nan)
    else:
        Frame["Bench_Close"] = Bench
        Frame["Bench_Ret_1"] = pd.Series(Bench).pct_change().to_numpy()
    Frame["Trade_Cost"] = Costs().round_trip(S)
    Func = None
    for T in Legacy.REGISTRY:
        if T["ID"] == TestID:
            Func = T["Func"]
            break
    if Func is None:
        return float("nan")
    try:
        Val = Func(Frame, **Params)
        Arr = np.asarray(Val, dtype=np.float64).ravel()
        if Arr.size == 0:
            return float("nan")
        return float(Arr[-1])
    except Exception:
        return float("nan")


def signal_value(Arena_: Arena, Ticker: str, Pos: int, TestID: str, Params: dict, Source: str) -> float:
    if Source == "legacy":
        return signal_legacy(Arena_, Ticker, Pos, TestID, Params)
    return signal_builtin(Arena_, Ticker, Pos, TestID, Params)


def diff_signal_sources(
    Arena_: Arena,
    TestID: str,
    Params: dict,
    Points: list[tuple[str, int]],
    SourceA: str = "builtin",
    SourceB: str = "legacy",
    Tol: float = 1e-9,
) -> dict:
    """Compare two signal sources on the same (ticker, bar position) points.

    Returns counts of compared/missing values, the maximum absolute difference
    and the first mismatching points. NaN on both sides counts as a match.
    """
    N = len(Points)
    Both = 0
    MissA = MissB = 0
    MaxDiff = 0.0
    Mismatches: list[dict] = []
    for Ticker, Pos in Points:
        try:
            A = float(signal_value(Arena_, Ticker, int(Pos), TestID, Params, SourceA))
        except Exception as Exc:  # recorded as missing, not fatal
            A = float("nan")
            Mismatches.append({"ticker": Ticker, "pos": int(Pos), "error_a": f"{type(Exc).__name__}: {Exc}"})
        try:
            B = float(signal_value(Arena_, Ticker, int(Pos), TestID, Params, SourceB))
        except Exception as Exc:
            B = float("nan")
            Mismatches.append({"ticker": Ticker, "pos": int(Pos), "error_b": f"{type(Exc).__name__}: {Exc}"})
        FinA, FinB = np.isfinite(A), np.isfinite(B)
        if not FinA:
            MissA += 1
        if not FinB:
            MissB += 1
        if FinA and FinB:
            Both += 1
            Diff = abs(A - B)
            MaxDiff = max(MaxDiff, Diff)
            if Diff > Tol:
                Mismatches.append({"ticker": Ticker, "pos": int(Pos), "a": A, "b": B, "diff": Diff})
        elif FinA != FinB:
            Mismatches.append({"ticker": Ticker, "pos": int(Pos), "a": A, "b": B,
                               "reason_code": "one_side_missing"})
    return {
        "test_id": TestID, "params": dict(Params), "source_a": SourceA, "source_b": SourceB,
        "n_points": N, "n_compared": Both, "n_missing_a": MissA, "n_missing_b": MissB,
        "max_abs_diff": MaxDiff, "n_mismatches": len(Mismatches), "mismatches": Mismatches[:20],
        "parity": bool(not Mismatches),
    }


# ------------------------------------------------------------ fakedata ------

def fakedata_provenance(Arena_: Arena, Cfg: HarnessConfig) -> dict:
    """Audit payload for FAKEDATA readiness, synthesis mode and cache isolation."""
    Audit = dict(getattr(Arena_, "fakedata_audit", {}) or {})
    Modes = {str(T): str(D.get("mode", "")) for T, D in sorted(Audit.items())}
    return {
        "schema": "sharescan_v2_fakedata_provenance_v1",
        "stage": STAGE_INITIAL_TUNING,
        "fakedata_enabled": bool(Cfg.FakeData or Arena_.fakedata_enabled),
        "generator_version": str(getattr(Arena_, "fakedata_generator_version", FAKEDATA_GENERATOR_VERSION)),
        "generator_method": FAKEDATA_GENERATOR_METHOD,
        "seed": int(getattr(Arena_, "fakedata_seed", 0)),
        "modes": Modes,
        "readiness": {
            T: {"mode": D.get("mode"), "eligible_bars": D.get("eligible_bars", 0),
                "anchor": D.get("anchor"), "anchor_day": D.get("anchor_day")}
            for T, D in sorted(Audit.items())
        },
        "audit": Audit,
    }


def tuning_cache_key(Arena_: Arena, Cfg: HarnessConfig) -> str:
    """Deterministic cache key: diverges on FAKEDATA flag, version, mode, seed, provenance."""
    Prov = fakedata_provenance(Arena_, Cfg)
    Prov["arena_cache_key"] = str(Arena_.cache_key)
    Prov["harness_seed"] = int(Cfg.Seed)
    Prov["harness_mode"] = str(Cfg.Mode)
    Blob = json.dumps(Prov, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    import hashlib
    return hashlib.sha256(Blob.encode("utf-8")).hexdigest()


# ------------------------------------------------------------ scoring --------

def _fold_signals(Arena_: Arena, Events: EventTable, Idx: np.ndarray, TestID: str, Params: dict, Source: str) -> np.ndarray:
    Out = np.full(Idx.size, np.nan)
    Tickers_ = Events.ticker
    Pos = Events.anchor_pos
    for K, I in enumerate(Idx):
        Out[K] = signal_value(Arena_, str(Tickers_[I]), int(Pos[I]), TestID, Params, Source)
    return Out


def _score_signals(Signals: np.ndarray, Labels: np.ndarray, LabelsAll: np.ndarray, TopPct: float, MinEvents: int) -> tuple[str, float | None, float | None, float, int]:
    """(status, top_x_avg_score, lift, missing_rate, n_scored) for one fold."""
    Finite = np.isfinite(Signals)
    Missing = 1.0 - (float(Finite.sum()) / Signals.size) if Signals.size else 1.0
    NScored = int(Finite.sum())
    if NScored < MinEvents or NScored == 0:
        return "no_signal", None, None, Missing, NScored
    Sig = Signals[Finite]
    Lab = Labels[Finite].astype(np.float64)
    K = max(1, int(round(NScored * TopPct)))
    Order = np.argsort(-Sig, kind="mergesort")[:K]
    Top = float(Lab[Order].mean())
    Base = float(LabelsAll.astype(np.float64).mean()) if LabelsAll.size else 0.0
    return "ok", Top, Top - Base, Missing, NScored


_STATE: dict = {}


def _init_state(State: dict) -> None:
    global _STATE
    _STATE = State


def _state_stop(State: dict) -> bool:
    if _STOP.is_set():
        return True
    Deadline = State.get("deadline_mono")
    return Deadline is not None and time.monotonic() > Deadline


def _evaluate_one(Task: tuple[str, str, dict, str]) -> dict:
    """Evaluate one candidate across all folds (worker entry point)."""
    global _STATE
    State = _STATE
    TestID, Hash, Params, RunID = Task
    Cfg: HarnessConfig = State["cfg"]
    Arena_: Arena = State["arena"]
    Events: EventTable = State["events"]
    Folds: list[Fold] = State["folds"]
    Source: str = Cfg.SignalSource
    TopPct: float = Cfg.TopPct
    MissingFloor: float = Cfg.MissingFloor
    MinEvents: int = Cfg.MinEvents
    Result = {"test_id": TestID, "candidate_hash": Hash, "params": dict(Params), "folds": [], "error": ""}
    if Source == "builtin" and TestID not in tsig.HANDLERS:
        Detail = f"reason_code={REASON_BUILTIN_UNSUPPORTED}: no builtin signal for {TestID}"
        Result["error"] = Detail
        Result["folds"].append({"fold": None, "status": "failed", "top_x_avg_score": None,
                                "peak_score": None, "lift": None, "missing_rate": None,
                                "n_events": None, "n_scored": None, "detail": Detail})
        return Result
    Valid = Events.valid_mask()
    try:
        ShortCircuit: str | None = None
        ZeroStreak = 0
        for F in Folds:
            if _state_stop(State):
                Result["error"] = "stopped"
                break
            if ShortCircuit is not None:
                # short-circuit: a candidate with zero scored events in two earlier
                # folds fails the sample gate; record the remaining folds without work
                Result["folds"].append({
                    "fold": F.index, "test_range": list(F.test), "status": "no_signal",
                    "top_x_avg_score": None, "peak_score": None, "lift": None,
                    "missing_rate": None, "n_events": None, "n_scored": 0,
                    "detail": ShortCircuit,
                })
                continue
            Idx = np.where(Valid & (Events.anchor_day >= F.test[0]) & (Events.anchor_day <= F.test[1]))[0]
            Sig = _fold_signals(Arena_, Events, Idx, TestID, Params, Source)
            Labels = Events.label[Idx]
            # base label mean: all valid events of the fold, even without a signal
            Base = float(Events.label[Idx].astype(np.float64).mean()) if Idx.size else 0.0
            Status, Top, Lift, Missing, NScored = _score_signals(Sig, Labels, np.full(Idx.size, Base), TopPct, MinEvents)
            Detail = ""
            MissingBench = False
            if Status == "no_signal":
                if NScored == 0 and TestID in tsig.BENCHMARK_IDS and Idx.size:
                    FoldTickers = {str(T) for T in Events.ticker[Idx]}
                    MissingBench = not any(benchmark_available(Arena_, T) for T in FoldTickers)
                if MissingBench:
                    Code = REASON_MISSING_BENCHMARK
                    Detail = (f"reason_code={Code}: no usable benchmark series; "
                              f"scored 0 < min_events {MinEvents}")
                else:
                    Code = REASON_INSUFFICIENT_EVENTS
                    Detail = f"reason_code={Code}: scored {NScored} < min_events {MinEvents}"
            if Missing > MissingFloor and Status == "ok":
                Status, Top, Lift = "no_signal", None, None
                Detail = f"reason_code={REASON_MISSING_FLOOR}: missing_rate {Missing:.4f} > {MissingFloor}"
            if NScored == 0:
                ZeroStreak += 1
                if ZeroStreak >= 2:
                    ShortCircuit = (f"reason_code={Code}: scored 0 < min_events {MinEvents} "
                                    f"(short_circuit_no_signal)")
            else:
                ZeroStreak = 0
            Peak = Top
            FoldRec = {
                "fold": F.index, "test_range": list(F.test), "status": Status,
                "top_x_avg_score": Top, "peak_score": Peak, "lift": Lift,
                "missing_rate": Missing, "n_events": int(Idx.size), "n_scored": NScored,
            }
            if Detail:
                FoldRec["detail"] = Detail
            if Status == "ok":
                # also report the plain top-group net return (diagnostic, not ranked)
                Net = Events.net_ret[Idx][np.isfinite(Sig)]
                Keep = np.isfinite(Net)
                FoldRec["top_x_avg_ret"] = float(np.mean(Net[Keep])) if Keep.any() else None
            if Cfg.Mode == "null" and Status == "ok" and State.get("null_tables"):
                FoldRec["null_p"] = _null_p(Sig, Idx, Events, State["null_tables"], Base, Top, Lift, TopPct, MinEvents)
            Result["folds"].append(FoldRec)
    except Exception as Exc:  # a failed candidate is recorded, never fatal
        Code = REASON_SIGNAL_ERROR if isinstance(Exc, (KeyError, FloatingPointError, ArithmeticError)) else REASON_CANDIDATE_ERROR
        Result["error"] = f"reason_code={Code}: {type(Exc).__name__}: {Exc}"
        Result["folds"].append({"fold": None, "status": "failed", "top_x_avg_score": None, "peak_score": None,
                                "lift": None, "missing_rate": None, "n_events": None, "n_scored": None,
                                "detail": Result["error"]})
    return Result


def _null_p(Sig: np.ndarray, Idx: np.ndarray, Events: EventTable, NullTables: list[EventTable], Base: float,
            ObservedTop: float, ObservedLift: float, TopPct: float, MinEvents: int) -> float:
    """One-sided p-value of the observed fold-mean lift against the null tables."""
    NullLifts = []
    for T in NullTables:
        Labels = T.label[Idx]
        St, _Top, Lift, _Miss, _N = _score_signals(Sig, Labels, np.full(Idx.size, Base), TopPct, MinEvents)
        if St == "ok" and Lift is not None:
            NullLifts.append(float(Lift))
    if not NullLifts:
        return float("nan")
    Ge = sum(1 for L in NullLifts if L >= ObservedLift)
    return float((1 + Ge) / (len(NullLifts) + 1))


# ------------------------------------------------------------ summary -------

def _aggregate(TestID: str, Results: list[dict], Cfg: HarnessConfig) -> list[dict]:
    """Out-of-fold aggregation: one row per candidate_hash (deduplicated)."""
    Rows: dict[str, dict] = {}
    for Res in Results:
        if Res["test_id"] != TestID:
            continue
        Hash = Res["candidate_hash"]
        Folds = Res["folds"]
        Good = [F for F in Folds if F["status"] == "ok"]
        Fail = [F for F in Folds if F["status"] == "failed"]
        NoSig = [F for F in Folds if F["status"] == "no_signal"]
        Base = {
            "test_id": TestID, "candidate_hash": Hash, "params": Res["params"],
            "status": "failed" if Fail else ("ok" if Good else "no_signal"),
            "folds_ok": len(Good), "folds_no_signal": len(NoSig), "folds_failed": len(Fail),
            "folds_total": len(Folds),
        }
        if Res["error"]:
            Base["detail"] = Res["error"]
        elif not Good and NoSig:
            Details = [F.get("detail") or "" for F in NoSig]
            if any("reason_code=missing_benchmark" in D for D in Details):
                Base["detail"] = (f"reason_code={REASON_MISSING_BENCHMARK}: "
                                  "no usable benchmark series")
            elif any(Details):
                Base["detail"] = next(D for D in Details if D)
        if Good:
            Scores = [float(F["top_x_avg_score"]) for F in Good]
            Lifts = [float(F["lift"]) for F in Good]
            Base.update({
                "top_x_avg_score": float(np.mean(Scores)),
                "peak_score": float(np.max(Scores)),
                "worst_score": float(np.min(Scores)),
                "lift": float(np.mean(Lifts)),
                "fold_sign_consistency": float(np.mean([1.0 if L > 0 else 0.0 for L in Lifts])),
                "n_events": int(sum(F["n_events"] or 0 for F in Good)),
                "missing_rate": float(max(F["missing_rate"] for F in Good)),
            })
            NullPs = [float(F["null_p"]) for F in Good if F.get("null_p") is not None and F.get("null_p") == F.get("null_p")]
            if NullPs:
                Base["null_p"] = float(np.min(NullPs))
        if Hash in Rows and Rows[Hash].get("top_x_avg_score") is not None and (Base.get("top_x_avg_score") or -9) <= Rows[Hash]["top_x_avg_score"]:
            continue
        Rows[Hash] = Base
    return list(Rows.values())


def _neighbors(Params: dict, Others: list[dict]) -> list[int]:
    """Indices of candidates that differ in one window by one adjacent value."""
    Out: list[int] = []
    Keys = sorted(Params)
    Values = {K: sorted({int(O[K]) for O in Others if K in O}) for K in Keys}
    for I, O in enumerate(Others):
        if set(O) != set(Params):
            continue
        Diff = [K for K in Keys if int(O[K]) != int(Params[K])]
        if len(Diff) != 1:
            continue
        K = Diff[0]
        Sorted = Values[K]
        A, B = int(Params[K]), int(O[K])
        if A in Sorted and B in Sorted and abs(Sorted.index(A) - Sorted.index(B)) == 1:
            Out.append(I)
    return Out


def add_plateau(Rows: list[dict]) -> list[dict]:
    """Neighbor agreement and plateau score for the rows of one test."""
    Rows = sorted(Rows, key=lambda R: str(R["candidate_hash"]))
    AllParams = [R["params"] for R in Rows]
    Lifts = [R.get("lift") for R in Rows]
    Scores = [R.get("top_x_avg_score") for R in Rows]
    for I, R in enumerate(Rows):
        Nb = _neighbors(AllParams[I], AllParams)
        if R.get("lift") is None or not Nb:
            R["neighbor_agreement"] = None
            R["plateau_score"] = None
            R["neighbors"] = len(Nb)
            continue
        Sign = 1 if R["lift"] > 0 else (-1 if R["lift"] < 0 else 0)
        Agree = 0
        for J in Nb:
            L = Lifts[J]
            if L is None:
                continue
            S2 = 1 if L > 0 else (-1 if L < 0 else 0)
            if S2 == Sign:
                Agree += 1
        Used = [J for J in Nb if Lifts[J] is not None]
        R["neighbor_agreement"] = float(Agree / len(Used)) if Used else None
        Sc = [float(Scores[J]) for J in [I] + Used if Scores[J] is not None]
        R["plateau_score"] = float(np.mean(Sc)) if Sc else None
        R["neighbors"] = len(Nb)
    return Rows


# ------------------------------------------------------------ runs -----------

def run_candidates(
    Arena_: Arena,
    Events: EventTable,
    Folds: list[Fold],
    Tasks: list[tuple[str, str, dict, str]],
    Cfg: HarnessConfig,
    DeadlineMono: float | None = None,
) -> list[dict]:
    """Evaluate candidate tasks with the auto executor. Returns results in task order."""
    if not Tasks:
        return []
    if DeadlineMono is None and Cfg.DeadlineSec:
        DeadlineMono = time.monotonic() + Cfg.DeadlineSec
    State = {
        "cfg": Cfg, "arena": Arena_, "events": Events, "folds": Folds,
        "null_tables": [], "deadline_mono": DeadlineMono,
    }
    Mode = resolve_executor(Cfg.Threads)
    Workers = max(1, int(Cfg.Threads))

    # Null tables are built once and passed to workers (thread mode shares the object).
    NullTables = State["null_tables"]
    if Cfg.Mode == "null":
        for I in range(Cfg.Nulls):
            if Cfg.NullMethod == "shuffle":
                NullTables.append(shuffle_null(Events, Seed=Cfg.Seed + 1 + I))
            else:
                NullTables.append(circular_shift_null(Events, Seed=Cfg.Seed + 1 + I))

    Results: list[dict | None] = [None] * len(Tasks)
    if Mode == "thread" or Workers == 1:
        _init_state(State)
        for I, Task in enumerate(Tasks):
            if _state_stop(State):
                break
            Results[I] = _evaluate_one(Task)
    else:
        with cf.ProcessPoolExecutor(max_workers=Workers, initializer=_init_state, initargs=(State,)) as Pool:
            Futures = {}
            for I, Task in enumerate(Tasks):
                if _state_stop(State):
                    break
                Futures[Pool.submit(_evaluate_one, Task)] = I
            for Fut in cf.as_completed(Futures):
                I = Futures[Fut]
                try:
                    Results[I] = Fut.result()
                except Exception as Exc:
                    Results[I] = {"test_id": Tasks[I][0], "candidate_hash": Tasks[I][1], "params": Tasks[I][2],
                                  "folds": [{"fold": None, "status": "failed", "detail": f"{type(Exc).__name__}: {Exc}"}],
                                  "error": f"{type(Exc).__name__}: {Exc}"}
    return [R for R in Results if R is not None]


def validate_output_paths(
    OutDir: str | Path | None,
    SummaryDir: str | Path | None,
    RegistryReport: str | Path | None = None,
    ExtraTargets: list[str | Path] | None = None,
) -> None:
    """Refuse output, resume, evidence, summary, or report targets on legacy DB paths.

    Resolution errors (ELOOP/EACCES) fail closed and propagate as OSError.
    """
    Targets: list[Path] = []
    if OutDir:
        Base = Path(OutDir)
        Targets.extend((Base, Base / st.V2_STORE_NAME, Base / st.EVIDENCE_NAME))
    if SummaryDir:
        Base = Path(SummaryDir)
        Targets.extend((Base, Base / "registry_coverage.json", Base / "benchmark_coverage.json"))
    if RegistryReport:
        Targets.append(Path(RegistryReport))
    for Extra in ExtraTargets or ():
        Targets.append(Path(Extra))
    for P in Targets:
        try:
            st.assert_safe_write_target(P)
        except ValueError as Exc:
            raise ValueError(f"refusing legacy database path as output target: {P}") from Exc


def resume_done_keys(OutDir: str | Path | None, Mode: str) -> set[tuple[str, str, str]]:
    """(test_id, candidate_hash, split_tag) rows already recorded with status 'ok'."""
    if not OutDir:
        return set()
    Store = Path(OutDir) / st.V2_STORE_NAME
    if is_legacy_db_path(Store):
        raise ValueError(f"refusing legacy database path as V2 resume store: {Store}")
    if not Store.is_file():
        return set()
    import sqlite3
    try:
        Conn = sqlite3.connect(f"file:{Store.resolve().as_posix()}?mode=ro", uri=True)
    except sqlite3.Error:
        return set()
    try:
        Rows = Conn.execute(
            "SELECT DISTINCT test_id, candidate_hash, mode FROM v2_trials WHERE status='ok'"
        ).fetchall()
        return {(str(T), str(H), str(M)) for T, H, M in Rows if str(M) == str(Mode)}
    except sqlite3.Error:
        return set()
    finally:
        Conn.close()


def preflight_check(
    TestIDs: list[str],
    Source: str = "builtin",
    OutDir: str | Path | None = None,
    Mode: str = "eval",
    Arena_: Arena | None = None,
) -> dict:
    """Startup pre-flight: resolve test IDs and the resume set before any DB load.

    Returns status 'ok' or 'blocked' with reason_code 'unknown_test_id' or
    'builtin_unsupported'. No file is created; the V2 store is read-only here.
    When Arena_ is given, concrete benchmark failure reasons and arena
    diagnostics are included in the output.
    """
    Unknown = [T for T in TestIDs if T not in stp.PURPOSE_BY_ID]
    if Unknown:
        return {
            "status": "blocked", "reason_code": REASON_UNKNOWN_TEST, "source": Source, "mode": Mode,
            "unsupported": Unknown, "detail": f"test ids not in the 106-ID registry: {Unknown}",
            "registry_totals": tsig.registry_report()["totals"],
        }
    if Source == "builtin":
        Unsupported = [T for T in TestIDs if T not in tsig.HANDLERS]
        if Unsupported:
            return {
                "status": "blocked", "reason_code": REASON_BUILTIN_UNSUPPORTED, "source": Source, "mode": Mode,
                "unsupported": Unsupported, "detail": f"no builtin handler for: {Unsupported}",
                "registry_totals": tsig.registry_report()["totals"],
            }
    Done = resume_done_keys(OutDir, Mode)
    DoneTests = sorted({T for T, _H, _M in Done})
    ResumeSkip = sum(1 for T in TestIDs if T in DoneTests)
    Out = {
        "status": "ok", "reason_code": "", "source": Source, "mode": Mode,
        "tests": list(TestIDs), "n_tests": len(TestIDs),
        "info_excluded": sorted(T for T in TestIDs if T in stp.INFO_IDS),
        "resume_done_rows": len(Done), "resume_done_tests": DoneTests,
        "resumed_skip_tests": ResumeSkip,
        "registry_totals": tsig.registry_report()["totals"],
    }
    if Arena_ is not None:
        Out["arena_diagnostics"] = Arena_.quarantine_summary()
        Out["benchmark_coverage"] = benchmark_coverage(Arena_)
        Out["fakedata_enabled"] = bool(Arena_.fakedata_enabled)
        Out["fakedata_modes"] = {T: D.get("mode") for T, D in sorted((Arena_.fakedata_audit or {}).items())}
    return Out


def candidate_tasks(TestIDs: list[str], Cfg: HarnessConfig, RunID: str, BaseByTest: dict | None = None) -> list[tuple[str, str, dict, str]]:
    Tasks = []
    for TestID in TestIDs:
        Base = (BaseByTest or {}).get(TestID)
        for Params in vs.generate_candidates(TestID, Base=Base, MaxCandidates=Cfg.MaxCandidates, Method=Cfg.CandidateMethod, Seed=Cfg.Seed):
            Tasks.append((TestID, vs.candidate_key(TestID, Params), Params, RunID))
    return Tasks


def run_harness(Arena_: Arena, TestIDs: list[str], Cfg: HarnessConfig, RunID: str | None = None, BaseByTest: dict | None = None) -> dict:
    """Run one harness pass over already loaded data. Returns a report dict."""
    try:
        return _run_harness(Arena_, TestIDs, Cfg, RunID=RunID, BaseByTest=BaseByTest)
    finally:
        tsig.clear_signal_caches(Arena_.cache_key)


def _run_harness(Arena_: Arena, TestIDs: list[str], Cfg: HarnessConfig, RunID: str | None = None, BaseByTest: dict | None = None) -> dict:
    if Cfg.Mode == "null" and Cfg.Nulls < 1:
        raise ValueError("null mode needs Nulls >= 1")
    validate_output_paths(Cfg.OutDir, Cfg.SummaryDir)
    # Pre-flight: fail fast on unknown or unsupported IDs before any DB or file work.
    Pre = preflight_check(TestIDs, Cfg.SignalSource, Cfg.OutDir, Cfg.Mode, Arena_=Arena_)
    if Pre["status"] != "ok":
        raise UnsupportedTestError(Pre["reason_code"], Pre)
    RunID = RunID or st.utc_now().replace(":", "").replace("-", "")
    Prov = fakedata_provenance(Arena_, Cfg)
    CacheKey = tuning_cache_key(Arena_, Cfg)
    Events = build_events(Arena_, Cfg.event_config())
    Folds = make_folds(Arena_.dates, NFolds=Cfg.NFolds, HorizonDays=Cfg.HorizonDays,
                       EmbargoDays=Cfg.EmbargoDays, SealedYears=Cfg.SealedYears, MinTrainDays=Cfg.MinTrainDays)
    Store = st.V2Store(Cfg.OutDir)
    Log = st.EvidenceLog(Path(Cfg.OutDir) / st.EVIDENCE_NAME)
    SummaryDir = Path(Cfg.SummaryDir)
    SummaryDir.mkdir(parents=True, exist_ok=True)
    Store.start_run(RunID, Cfg.Mode, Detail={
        "tests": list(TestIDs), "folds": len(Folds), "config": asdict(Cfg),
        "stage": STAGE_INITIAL_TUNING, "cache_key": CacheKey, "fakedata": Prov,
    })
    Tasks = candidate_tasks(TestIDs, Cfg, RunID, BaseByTest)
    # Hash-based resume: skip (test_id, params_hash, split_tag) already 'ok' in the store.
    Done = resume_done_keys(Cfg.OutDir, Cfg.Mode)
    Kept = [T for T in Tasks if (T[0], T[1], Cfg.Mode) not in Done]
    ResumeSkipped = len(Tasks) - len(Kept)
    Tasks = Kept

    # Evaluate test by test so a stop still leaves finished tests summarised.
    AllResults: list[dict] = []
    Summaries: list[str] = []
    Partial = False
    DeadlineMono = (time.monotonic() + Cfg.DeadlineSec) if Cfg.DeadlineSec else None
    for TestID in TestIDs:
        MyTasks = [T for T in Tasks if T[0] == TestID]
        if _done() or (DeadlineMono is not None and time.monotonic() > DeadlineMono):
            Partial = True
            break
        Results = run_candidates(Arena_, Events, Folds, MyTasks, Cfg, DeadlineMono)
        if _done() or (DeadlineMono is not None and time.monotonic() > DeadlineMono):
            Partial = True
        AllResults.extend(Results)
        Rows = _aggregate(TestID, Results, Cfg)
        if Cfg.Mode == "plateau":
            Rows = add_plateau(Rows)
        # evidence: one row per (candidate, fold) trial, failures and no-signal included
        Records = []
        for Res in Results:
            for F in Res["folds"]:
                Records.append(st.trial_record(
                    RunID, Cfg.Mode, TestID, Res["candidate_hash"], Res["params"],
                    Fold=F.get("fold"), Status=F["status"],
                    TopXAvgScore=F.get("top_x_avg_score"), PeakScore=F.get("peak_score"),
                    NEvents=F.get("n_events"), MissingRate=F.get("missing_rate"), NullP=F.get("null_p"),
                    Detail=(F.get("detail") or Res.get("error") or ""),
                ))
        if Records:
            Log.append_many(Records)
            Store.record_many(Records)
        if Rows:
            Ranked = sorted(
                Rows,
                key=lambda R: (
                    0 if R["status"] == "ok" else 1,
                    -(R.get("top_x_avg_score") if R.get("top_x_avg_score") is not None else -9),
                    str(R["candidate_hash"]),
                ),
            )
            Path_ = st.write_topx(SummaryDir, TestID, Ranked, TopX=Cfg.TopX, Score="top_x_avg_score", IncludeUnscored=True)
            Summaries.append(Path_.name)
    Stopped = bool(_done())
    SummarySet = set(Summaries)
    MissingSummaries = [T for T in TestIDs if f"{T}_topx.json" not in SummarySet]
    ReasonTallies: Counter = Counter()
    StatusTallies: Counter = Counter()
    ShortCircuitHits = 0
    for Res in AllResults:
        for Text in [Res.get("error") or ""]:
            for Code in re.findall(r"reason_code=([A-Za-z0-9_]+)", Text):
                ReasonTallies[Code] += 1
        for F in Res.get("folds", []):
            StatusTallies[str(F.get("status") or "unknown")] += 1
            DetailText = str(F.get("detail") or "")
            for Code in re.findall(r"reason_code=([A-Za-z0-9_]+)", DetailText):
                ReasonTallies[Code] += 1
            if "short_circuit_no_signal" in DetailText:
                ShortCircuitHits += 1
    ResumeDoneRows = int(Pre.get("resume_done_rows", 0))
    Incomplete = bool(Partial or ((not Stopped) and len(MissingSummaries) > 0))
    PartialBreakdown = {
        "incomplete": Incomplete,
        "partial": bool(Partial), "stopped": Stopped,
        "tests_requested": len(TestIDs), "tests_summarised": len(SummarySet),
        "missing_summaries_count": len(MissingSummaries), "missing_summaries": MissingSummaries,
        "resumed_skipped": int(ResumeSkipped), "resume_done_rows": ResumeDoneRows,
        "skip_reason_tallies": dict(sorted(ReasonTallies.items())),
        "short_circuit_hits": int(ShortCircuitHits),
        "status_tallies": dict(sorted(StatusTallies.items())),
        "unsupported_tests": list(Pre.get("unsupported") or []),
        "unsupported_reason": str(Pre.get("reason_code") or ""),
    }
    Store.finish_run(RunID, Detail={
        "tests": list(TestIDs), "folds": len(Folds), "partial": Partial,
        "incomplete": Incomplete, "missing_summaries_count": len(MissingSummaries),
        "resumed_skipped": int(ResumeSkipped), "resume_done_rows": ResumeDoneRows,
        "skip_reason_tallies": dict(sorted(ReasonTallies.items())),
        "stage": STAGE_INITIAL_TUNING, "cache_key": CacheKey, "fakedata": Prov,
    })
    Report = {
        "run_id": RunID, "mode": Cfg.Mode, "tests": list(TestIDs), "folds": [{"index": F.index, "train": list(F.train), "test": list(F.test),
                                                                              "purge_days": F.purge_days, "embargo_days": F.embargo_days} for F in Folds],
        "n_candidates": len(Tasks), "n_result_rows": len(AllResults), "summaries": Summaries,
        "resumed_skipped": ResumeSkipped, "resume_done_rows": ResumeDoneRows, "preflight": Pre,
        "missing_summaries_count": len(MissingSummaries),
        "partial_breakdown": PartialBreakdown,
        "registry_coverage": tsig.registry_report()["totals"],
        "benchmark_coverage": benchmark_coverage(Arena_),
        "arena_diagnostics": Arena_.quarantine_summary(),
        "event_reason_counts": Events.reason_counts(),
        "event_fakedata_tags": Events.fakedata_tag_counts(),
        "stage": STAGE_INITIAL_TUNING,
        "cache_key": CacheKey,
        "fakedata_provenance": Prov,
        "partial": Partial, "stopped": Stopped, "incomplete": Incomplete,
        "out_dir": str(Cfg.OutDir), "summary_dir": str(Cfg.SummaryDir),
    }
    if Cfg.Mode == "walk":
        WalkPath = st.atomic_write_json(SummaryDir / f"walk_{RunID}.json", {
            "run_id": RunID, "folds": Report["folds"],
            "results": [
                {"test_id": R["test_id"], "candidate_hash": R["candidate_hash"], "params": R["params"], "error": R["error"],
                 "folds": R["folds"]}
                for R in AllResults
            ],
        })
        Report["walk_file"] = WalkPath.name
    return Report


# ------------------------------------------------------------ CLI -----------

def add_common_arguments(Parser: argparse.ArgumentParser) -> None:
    Parser.add_argument("--db", required=True, help="SQLite database file (opened read-only)")
    Parser.add_argument("--strict-db", action="store_true",
                        help="fail if --db is a legacy datalayer* path (default: warn and open read-only)")
    Parser.add_argument("--tests", default="", help="comma-separated registry test IDs (default: all 99 scored tests)")
    Parser.add_argument("--all", action="store_true", help="run all 99 scored tests")
    Parser.add_argument("--out-dir", default="v2_out", help="research output folder: evidence.jsonl, v2_store.sqlite")
    Parser.add_argument("--summary-dir", default="v2_summary", help="folder for <test>_topx.json summaries")
    Parser.add_argument("--mode", choices=("eval", "walk", "plateau", "null"), default="eval")
    Parser.add_argument("--scale", choices=("vol", "cohort"), default="vol")
    Parser.add_argument("--horizon", type=int, default=28)
    Parser.add_argument("--folds", type=int, default=5)
    Parser.add_argument("--horizon-days", type=int, default=28, help="purge gap in days between train and test")
    Parser.add_argument("--embargo-days", type=int, default=5)
    Parser.add_argument("--sealed-years", type=float, default=2.0)
    Parser.add_argument("--min-train-days", type=int, default=252)
    Parser.add_argument("--k-sigma", type=float, default=0.75)
    Parser.add_argument("--min-move", type=float, default=0.02)
    Parser.add_argument("--vol-window", type=int, default=60)
    Parser.add_argument("--cohort-top", type=float, default=0.30)
    Parser.add_argument("--cohort-bottom", type=float, default=0.30)
    Parser.add_argument("--min-cohort", type=int, default=20)
    Parser.add_argument("--top-pct", type=float, default=0.10)
    Parser.add_argument("--missing-floor", type=float, default=0.30)
    Parser.add_argument("--min-events", type=int, default=10)
    Parser.add_argument("--max-candidates", type=int, default=17)
    Parser.add_argument("--nulls", type=int, default=0)
    Parser.add_argument("--null-method", choices=("circular", "shuffle"), default="circular")
    Parser.add_argument("--seed", type=int, default=0)
    Parser.add_argument("--threads", type=int, default=1)
    Parser.add_argument("--deadline", type=float, default=None, help="stop after this many seconds, flush partial results")
    Parser.add_argument("--signal-source", choices=("builtin", "legacy"), default="builtin")
    Parser.add_argument("--top-x", type=int, default=10)
    Parser.add_argument("--benchmark", default=None, help="fallback benchmark ticker for shares with no benchmark")
    Parser.add_argument("--validated-from", default=None, help="ISO date: bars before it are flagged PRE_VALIDATION")
    Parser.add_argument("--start", default=None, help="first bar date (ISO)")
    Parser.add_argument("--end", default=None, help="last bar date (ISO)")
    Parser.add_argument("--run-id", default=None)
    Parser.add_argument("--fake", action="store_true",
                        help="allow eligible FAKEDATA rows for initial tuning only (read-only)")
    Parser.add_argument("--registry-report", default=None, help="optional path for the registry coverage JSON")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    Parser = argparse.ArgumentParser(prog="tune", description="ShareScan research harness")
    add_common_arguments(Parser)
    return Parser.parse_args(argv)


def config_from_args(Args: argparse.Namespace) -> HarnessConfig:
    return HarnessConfig(
        OutDir=Args.out_dir, SummaryDir=Args.summary_dir, Mode=Args.mode, NFolds=Args.folds,
        HorizonDays=Args.horizon_days, EmbargoDays=Args.embargo_days, SealedYears=Args.sealed_years,
        MinTrainDays=Args.min_train_days, Scale=Args.scale, Horizon=Args.horizon, MinCohort=Args.min_cohort,
        KSigma=Args.k_sigma, MinMove=Args.min_move, VolWindow=Args.vol_window,
        CohortTop=Args.cohort_top, CohortBottom=Args.cohort_bottom,
        TopPct=Args.top_pct, MissingFloor=Args.missing_floor, MinEvents=Args.min_events,
        MaxCandidates=Args.max_candidates, Nulls=Args.nulls, NullMethod=Args.null_method, Seed=Args.seed,
        Threads=Args.threads, DeadlineSec=Args.deadline, SignalSource=Args.signal_source, TopX=Args.top_x,
        FakeData=bool(Args.fake),
    )


def _install_signals() -> None:
    def Handler(Signum, Frame):
        _STOP.set()
    for Sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if Sig is not None:
            try:
                signal.signal(Sig, Handler)
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    Args = parse_args(argv)
    _STOP.clear()
    _install_signals()
    Cfg = config_from_args(Args)
    if Args.all or not Args.tests.strip():
        TestIDs = list(stp.SCORED_IDS)
    else:
        TestIDs = [T.strip() for T in Args.tests.split(",") if T.strip()]
    try:
        if is_legacy_db_path(Args.db):
            if Args.strict_db:
                raise ValueError(f"refusing legacy database path for --db with --strict-db: {Args.db}")
            print(f"warning: --db {Args.db} is a legacy database path; opening read-only", file=sys.stderr)
        validate_output_paths(Cfg.OutDir, Cfg.SummaryDir, Args.registry_report)
    except (ValueError, OSError) as Exc:
        print(f"error: {type(Exc).__name__}: {Exc}", file=sys.stderr)
        return 1
    # Pre-flight before the database is opened: unsupported or unknown test IDs
    # fail fast with an explicit reason_code instead of zero-unique candidate rows.
    try:
        Pre = preflight_check(TestIDs, Cfg.SignalSource, Cfg.OutDir, Cfg.Mode)
        Cover = tsig.registry_report()
        st.atomic_write_json(Path(Cfg.SummaryDir) / "registry_coverage.json", Cover)
        if Args.registry_report:
            st.atomic_write_json(Path(Args.registry_report), Cover)
    except (ValueError, OSError) as Exc:
        print(f"error: {type(Exc).__name__}: {Exc}", file=sys.stderr)
        return 1
    if Pre["status"] != "ok":
        Blocked = {"status": "blocked", "reason_code": Pre["reason_code"], "preflight": Pre}
        print(json.dumps(Blocked, indent=2, sort_keys=True))
        return 2
    try:
        Arena_ = load_snapshot(Args.db, Start=Args.start, End=Args.end, ValidatedFrom=Args.validated_from,
                               BenchmarkTicker=Args.benchmark, FakeData=bool(Args.fake), FakeDataSeed=int(Args.seed))
        if Args.benchmark and str(Args.benchmark).strip():
            BName = str(Args.benchmark).strip()
            NBars = benchmark_usable_bars(Arena_, BName)
            if NBars == 0:
                Msg = f"--benchmark {BName} has zero usable bars in the loaded snapshot"
                NeedsBench = [T for T in TestIDs if T in tsig.BENCHMARK_IDS]
                if NeedsBench:
                    print(f"error: {Msg}; benchmark-dependent tests requested: {NeedsBench}", file=sys.stderr)
                    return 2
                print(f"warning: {Msg}; no benchmark-dependent tests requested, continuing", file=sys.stderr)
        Cov = benchmark_coverage(Arena_)
        st.atomic_write_json(Path(Cfg.SummaryDir) / "benchmark_coverage.json", Cov)
        Fallback = f"--benchmark {Cov['fallback']}" if Cov.get("fallback") else "none"
        ReasonCounts = Cov.get("reason_counts") or {}
        ReasonsText = ",".join(f"{K}:{V}" for K, V in sorted(ReasonCounts.items()))
        print(f"benchmark coverage: resolved={Cov['resolved']}/{Cov['tickers']} "
              f"nan={Cov['nan']} fallback={Fallback} "
              f"fallback_status={Cov.get('fallback_status', 'none')} "
              f"fallback_resolved={Cov.get('fallback_resolved') or 'none'} "
              f"failure_reasons={ReasonsText or 'none'}")
        Report = run_harness(Arena_, TestIDs, Cfg, RunID=Args.run_id)
        Report["benchmark_coverage"] = Cov
    except UnsupportedTestError as Exc:
        print(json.dumps({"status": "blocked", "reason_code": Exc.reason_code, "preflight": Exc.detail}, indent=2, sort_keys=True))
        return 2
    except Exception as Exc:
        print(f"error: {type(Exc).__name__}: {Exc}", file=sys.stderr)
        return 1
    print(json.dumps(Report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
