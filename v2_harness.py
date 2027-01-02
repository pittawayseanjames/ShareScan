"""v2_harness.py - V2 CLI orchestrator: eval, walk, plateau and null modes.

Flow:
  load arena (read once, closed)  ->  build frozen ternary event table
  ->  purged/embargoed folds  ->  candidate list per test (v2_search)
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
  builtin  V2-native signals for all 106 registry IDs (v2_signals.py). The 7
           Info-only IDs are skipped with reason_code=info_only, never scored.
  legacy   optional read-only adapter: lazily imports scan_tests and calls the
           legacy formula with the candidate windows on a table built from the
           arena arrays (basic OHLCV columns only). Never imported by default
           and never imported by any other V2 module.

candidate_hash includes the signal source and signal engine version, so a
changed engine or source cannot reuse stale failed rows.

Open-item decisions:
  * The latest/"now" row is never scored here: only events with a complete
    forward horizon enter build_events(), and folds are purged/embargoed.
  * tebvwap is not implemented in this repository and is not added here.
  * ut_tune_v2.py stays in place; this harness does not remove or replace it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import signal
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

import v2_purpose as stp
import v2_events as ev
import v2_search as vs
import v2_signals as tsig
import v2_store as st
import v2_tuning as vt
from v2_arena import (
    Arena, Fold, benchmark_available, benchmark_close, benchmark_coverage, load_snapshot, make_folds,
)
from v2_events import EventTable, build_events, circular_shift_null, shuffle_null
from v2_outcomes import Costs

BUILTIN_TESTS = tsig.SUPPORTED_IDS
SIGNAL_ENGINE_VERSION = {"builtin": tsig.ENGINE_VERSION, "legacy": "legacy_scan_tests_v1"}
# Explicit reason codes recorded in the evidence detail (never a silent drop).
REASON_BUILTIN_UNSUPPORTED = "builtin_unsupported"
REASON_INFO_ONLY = "info_only"
REASON_UNKNOWN_TEST = "unknown_test_id"
REASON_SIGNAL_ERROR = "signal_error"
REASON_INSUFFICIENT_EVENTS = "insufficient_events"
REASON_MISSING_BENCHMARK = "missing_benchmark"
REASON_MISSING_FLOOR = "missing_floor"
REASON_CANDIDATE_ERROR = "candidate_error"
_STOP = threading.Event()
_ABORT_REASON = ""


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
    # Optional per-window bounds override: tuple of (window_name, (lo, hi)) pairs.
    WindowBounds: tuple[tuple[str, tuple[int, int]], ...] = ()
    BeamTopK: int = 0                  # 0 = single pass; > 0 = two-stage beam
    BeamBufFrac: float = 0.15
    BeamMinSep: float = 0.15
    # Tuning database / event cache / fake-data switches (empty TuningDb = disabled).
    TuningDb: str = ""
    FrozenDb: str = "database/datalayer_frozen.sqlite"
    RecloneTuningDb: bool = False
    RebuildEvents: bool = False
    RerunFailed: bool = False
    FakedataEnabled: bool = False
    FakedataSeed: int = 0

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
        if int(self.BeamTopK) < 0:
            raise ValueError("BeamTopK must be >= 0")
        if float(self.BeamBufFrac) < 0:
            raise ValueError("BeamBufFrac must be >= 0")
        if float(self.BeamMinSep) < 0:
            raise ValueError("BeamMinSep must be >= 0")
        for Name, Bound in self.WindowBounds:
            vs._clean_bound(Name, Bound)

    def bounds_map(self) -> dict[str, tuple[int, int]]:
        """Bounds override map (window name -> (lo, hi)); empty when none."""
        return {str(Name): (int(Bound[0]), int(Bound[1])) for Name, Bound in self.WindowBounds}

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
    Result = {"test_id": TestID, "candidate_hash": Hash, "params": dict(Params), "folds": [], "error": "",
              "stage": State.get("stage", ""), "bounds_fingerprint": State.get("bounds_fingerprint", "")}
    if TestID in stp.INFO_IDS:
        Detail = f"reason_code={REASON_INFO_ONLY}: info-only test is not scored"
        Result["info_only"] = True
        Result["detail"] = Detail
        Result["folds"].append({"fold": None, "status": "no_signal", "top_x_avg_score": None,
                                "peak_score": None, "lift": None, "missing_rate": None,
                                "n_events": None, "n_scored": None, "detail": Detail})
        return Result
    if Source == "builtin" and TestID not in BUILTIN_TESTS:
        Detail = f"reason_code={REASON_BUILTIN_UNSUPPORTED}: no builtin signal for {TestID}"
        Result["error"] = Detail
        Result["folds"].append({"fold": None, "status": "failed", "top_x_avg_score": None,
                                "peak_score": None, "lift": None, "missing_rate": None,
                                "n_events": None, "n_scored": None, "detail": Detail})
        return Result
    Valid = Events.valid_mask()
    AllValidLabels = Events.label[Valid]
    try:
        SigByFold = []
        for F in Folds:
            if _state_stop(State):
                Result["error"] = "stopped"
                break
            Idx = np.where(Valid & (Events.anchor_day >= F.test[0]) & (Events.anchor_day <= F.test[1]))[0]
            Sig = _fold_signals(Arena_, Events, Idx, TestID, Params, Source)
            SigByFold.append((F, Idx, Sig))
            Labels = Events.label[Idx]
            # base label mean: all valid events of the fold, even without a signal
            Base = float(Events.label[Idx].astype(np.float64).mean()) if Idx.size else 0.0
            Status, Top, Lift, Missing, NScored = _score_signals(Sig, Labels, np.full(Idx.size, Base), TopPct, MinEvents)
            Detail = ""
            if Status == "no_signal":
                MissingBench = False
                if NScored == 0 and TestID in tsig.BENCHMARK_IDS and Idx.size:
                    FoldTickers = {str(T) for T in Events.ticker[Idx]}
                    MissingBench = not any(benchmark_available(Arena_, T) for T in FoldTickers)
                if MissingBench:
                    Detail = (f"reason_code={REASON_MISSING_BENCHMARK}: no usable benchmark series; "
                              f"scored 0 < min_events {MinEvents}")
                else:
                    Detail = f"reason_code={REASON_INSUFFICIENT_EVENTS}: scored {NScored} < min_events {MinEvents}"
            if Missing > MissingFloor and Status == "ok":
                Status, Top, Lift = "no_signal", None, None
                Detail = f"reason_code={REASON_MISSING_FLOOR}: missing_rate {Missing:.4f} > {MissingFloor}"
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
        if Res.get("stage"):
            Base["stage"] = str(Res["stage"])
        FoldDetail = next((F.get("detail") for F in Folds if F.get("detail")), "")
        Detail = Res.get("detail") or Res.get("error") or ("" if Good else FoldDetail)
        if Detail:
            Base["detail"] = Detail
        if Res.get("info_only"):
            Base["info_only"] = True
        if Good:
            Scores = [float(F["top_x_avg_score"]) for F in Good]
            Lifts = [float(F["lift"]) for F in Good]
            Base.update({
                "top_x_avg_score": float(np.mean(Scores)),
                "peak_score": float(np.max(Scores)),
                "worst_score": float(np.min(Scores)),
                "lift": float(np.mean(Lifts)),
                "worst_lift": float(np.min(Lifts)),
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

def stability_score(Row: dict, MissingFloor: float = 0.30) -> float:
    """Stability score used to rank Stage-1 candidates (not peak_score alone).

    Weighted mean of available parts: fold coverage, missing_rate <= floor,
    fold sign consistency, worst-fold lift and neighbor agreement when the
    row has one. Weights are renormalized over the parts that are available.
    """
    Parts: list[tuple[float, float]] = []
    Total = int(Row.get("folds_total") or 0)
    Coverage = float(Row.get("folds_ok") or 0) / Total if Total > 0 else 0.0
    Parts.append((0.30, Coverage))
    Missing = Row.get("missing_rate")
    Parts.append((0.20, 1.0 if (Missing is not None and float(Missing) <= float(MissingFloor)) else 0.0))
    Parts.append((0.20, float(Row.get("fold_sign_consistency") or 0.0)))
    Worst = Row.get("worst_lift")
    if Worst is not None and np.isfinite(Worst):
        Parts.append((0.20, 0.5 + 0.5 * float(np.tanh(float(Worst)))))
    Neighbor = Row.get("neighbor_agreement")
    if Neighbor is not None and np.isfinite(Neighbor):
        Parts.append((0.10, float(Neighbor)))
    Weight = sum(W for W, _ in Parts)
    return float(sum(W * V for W, V in Parts) / Weight) if Weight > 0 else 0.0


def rank_stage1_rows(Rows: list[dict], MissingFloor: float = 0.30) -> list[dict]:
    """Deterministic Stage-1 ranking by stability, then peak, then hash."""
    def Key(R: dict):
        Peak = R.get("peak_score")
        PeakVal = float(Peak) if Peak is not None else float("-inf")
        return (-stability_score(R, MissingFloor), -PeakVal, str(R.get("candidate_hash", "")))
    return sorted(Rows, key=Key)


def hit_bound_windows(TestID: str, Params: dict, BoundsByName: dict | None = None) -> list[str]:
    """Window names whose value sits on the effective lo or hi bound."""
    Bounds = vs.effective_bounds(TestID, BoundsByName)
    Out: list[str] = []
    for Name in sorted(Params):
        if Name not in Bounds:
            continue
        Lo, Hi = Bounds[Name]
        Val = int(Params[Name])
        if Val == Lo or Val == Hi:
            Out.append(Name)
    return Out


def beam_budget(MaxCandidates: int) -> tuple[int, int]:
    """Split the total candidate budget into Stage-1 and Stage-2 parts."""
    Total = int(MaxCandidates)
    if Total <= 1:
        return Total, 0
    Stage1 = max(1, int(round(Total * 0.65)))
    Stage2 = max(0, Total - Stage1)
    return Stage1, Stage2


def run_candidates(
    Arena_: Arena,
    Events: EventTable,
    Folds: list[Fold],
    Tasks: list[tuple[str, str, dict, str]],
    Cfg: HarnessConfig,
    DeadlineMono: float | None = None,
    Stage: str = "stage1_global",
    BoundsFingerprint: str = "",
) -> list[dict]:
    """Evaluate candidate tasks with the auto executor. Returns results in task order."""
    if not Tasks:
        return []
    if DeadlineMono is None and Cfg.DeadlineSec:
        DeadlineMono = time.monotonic() + Cfg.DeadlineSec
    State = {
        "cfg": Cfg, "arena": Arena_, "events": Events, "folds": Folds,
        "null_tables": [], "deadline_mono": DeadlineMono,
        "stage": str(Stage), "bounds_fingerprint": str(BoundsFingerprint),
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


def _task_hash(Cfg: HarnessConfig, TestID: str, Params: dict) -> str:
    Version = SIGNAL_ENGINE_VERSION.get(Cfg.SignalSource, Cfg.SignalSource)
    return vs.candidate_key(TestID, Params, Source=Cfg.SignalSource, EngineVersion=Version)


def candidate_tasks(
    TestIDs: list[str],
    Cfg: HarnessConfig,
    RunID: str,
    BaseByTest: dict | None = None,
    BoundsByName: dict | None = None,
    Stage: str = "stage1_global",
    MaxCandidates: int | None = None,
) -> list[tuple[str, str, dict, str]]:
    Tasks = []
    Bounds = Cfg.bounds_map() if BoundsByName is None else BoundsByName
    Limit = Cfg.MaxCandidates if MaxCandidates is None else int(MaxCandidates)
    for TestID in TestIDs:
        Base = (BaseByTest or {}).get(TestID)
        for Params in vs.generate_candidates(TestID, Base=Base, MaxCandidates=Limit, Method=Cfg.CandidateMethod,
                                            Seed=Cfg.Seed, BoundsByName=Bounds):
            Hash = _task_hash(Cfg, TestID, Params)
            Tasks.append((TestID, Hash, Params, RunID))
    return Tasks


def _open_tuning_ctx(Arena_: Arena, Cfg: HarnessConfig, RunID: str, Version: str) -> dict | None:
    """Open/clone the tuning DB, verify the event cache and start a tune_runs row."""
    if not Cfg.TuningDb:
        return None
    Target = Path(Cfg.TuningDb)
    Frozen = Path(Cfg.FrozenDb)
    vt.ensure_tuning_db(Target, Frozen, Reclone=Cfg.RecloneTuningDb)
    Conn = vt.connect_tuning(Target)
    vt.ensure_schema(Conn)
    SourceFp = vt.source_db_fingerprint(Frozen if Frozen.is_file() else Arena_.source)
    Config = Cfg.event_config()
    ConfigJson = json.dumps(vt._jsonable(Config), sort_keys=True, separators=(",", ":"))
    ConfigHash = vt.events_config_hash(
        Config, fakedata_enabled=Cfg.FakedataEnabled, fakedata_seed=Cfg.FakedataSeed,
        source_fingerprint=SourceFp,
    )
    Events, CacheInfo = vt.ensure_event_cache(
        Conn, ConfigHash, Config, lambda: build_events(Arena_, Config), ConfigJson=ConfigJson,
        SourceFingerprint=SourceFp, FakedataEnabled=Cfg.FakedataEnabled, FakedataSeed=Cfg.FakedataSeed,
        Rebuild=Cfg.RebuildEvents,
    )
    vt.start_run(Conn, RunID, ConfigHash, Cfg.Mode, Cfg.SignalSource, Version,
                 Cfg.FakedataEnabled, Cfg.FakedataSeed, CliArgs={"config": asdict(Cfg)})
    Done = vt.resume_done_hashes(
        Conn, ConfigHash, Cfg.SignalSource, Version, Cfg.FakedataEnabled, Cfg.FakedataSeed,
        RerunFailed=Cfg.RerunFailed,
    )
    return {"conn": Conn, "path": str(Target), "config_hash": ConfigHash, "events": Events,
            "cache": CacheInfo, "done_hashes": Done, "source_fingerprint": SourceFp}


def _write_tuning_summary(Cfg: HarnessConfig, RunID: str, Tuning: dict, Report: dict | None,
                          Partial: bool, AbortReason: str, Status: str) -> str:
    """Atomically write a compact run JSON summary (in the finally block)."""
    Path_ = Path(Cfg.SummaryDir) / f"run_{RunID}_summary.json"
    Summary = {
        "schema": "sharescan_v2_run_summary_1", "run_id": RunID, "created_utc": st.utc_now(),
        "config_hash": Tuning.get("config_hash", ""), "partial": bool(Partial),
        "abort_reason": str(AbortReason), "status": str(Status),
        "event_cache": dict(Tuning.get("cache") or {}),
        "n_candidates": (Report or {}).get("n_candidates", 0),
        "resumed_candidates": (Report or {}).get("resumed_candidates", 0),
        "tests": (Report or {}).get("tests", []),
        "summaries": (Report or {}).get("summaries", []),
    }
    st.atomic_write_json(Path_, Summary)
    return str(Path_)


def run_harness(Arena_: Arena, TestIDs: list[str], Cfg: HarnessConfig, RunID: str | None = None,
                BaseByTest: dict | None = None) -> dict:
    """Run one harness pass over already loaded data. Returns a report dict.

    With BeamTopK == 0 the pass is single-stage. With BeamTopK > 0 the pass is
    two-stage: Stage 1 (global candidates) ranked by stability_score, then
    Stage 2 local neighbors around up to BeamTopK diverse Stage-1 seeds. Total
    candidates stay within MaxCandidates.

    When TuningDb is set the run also uses the tuning sidecar: on-demand clone,
    config-keyed event cache, provenance-safe resume, tune_scores rows and an
    atomic partial/abort summary written in the finally block. No promotion
    ever runs automatically.
    """
    RunID = RunID or st.utc_now().replace(":", "").replace("-", "")
    Tuning = None
    Report: dict | None = None
    Partial = False
    AbortReason = ""
    Status = "complete"
    try:
        try:
            if Cfg.TuningDb:
                Version = SIGNAL_ENGINE_VERSION.get(Cfg.SignalSource, Cfg.SignalSource)
                Tuning = _open_tuning_ctx(Arena_, Cfg, RunID, Version)
            Report = _run_harness_inner(Arena_, TestIDs, Cfg, RunID, BaseByTest, Tuning)
            Partial = bool(Report.get("partial"))
            AbortReason = str(Report.get("abort_reason", ""))
            Status = "aborted" if Partial else "complete"
        except KeyboardInterrupt:
            Partial = True
            AbortReason = "keyboard_interrupt"
            Status = "aborted"
            Report = _partial_report(RunID, Cfg, TestIDs, AbortReason)
        except BaseException as Exc:
            Partial = True
            AbortReason = f"error: {type(Exc).__name__}: {Exc}"
            Status = "failed"
            raise
        return Report
    finally:
        if Tuning is not None:
            try:
                SummaryPath = _write_tuning_summary(Cfg, RunID, Tuning, Report, Partial, AbortReason, Status)
                vt.finish_run(Tuning["conn"], RunID, Status, Partial, AbortReason, SummaryPath)
            except Exception:
                pass
            finally:
                try:
                    Tuning["conn"].close()
                except Exception:
                    pass


def _partial_report(RunID: str, Cfg: HarnessConfig, TestIDs: list[str], AbortReason: str) -> dict:
    return {
        "run_id": RunID, "mode": Cfg.Mode, "tests": list(TestIDs), "folds": [], "n_candidates": 0,
        "n_result_rows": 0, "summaries": [], "partial": True, "stopped": True,
        "abort_reason": AbortReason, "out_dir": str(Cfg.OutDir), "summary_dir": str(Cfg.SummaryDir),
        "resumed_candidates": 0,
    }


def _run_harness_inner(Arena_: Arena, TestIDs: list[str], Cfg: HarnessConfig, RunID: str,
                       BaseByTest: dict | None, Tuning: dict | None) -> dict:
    if Cfg.Mode == "null" and Cfg.Nulls < 1:
        raise ValueError("null mode needs Nulls >= 1")
    for TestID in TestIDs:
        if TestID not in stp.PURPOSE_BY_ID:
            raise KeyError(f"unknown test id: {TestID}")
    Events = Tuning["events"] if Tuning is not None else build_events(Arena_, Cfg.event_config())
    Folds = make_folds(Arena_.dates, NFolds=Cfg.NFolds, HorizonDays=Cfg.HorizonDays,
                       EmbargoDays=Cfg.EmbargoDays, SealedYears=Cfg.SealedYears, MinTrainDays=Cfg.MinTrainDays)
    Store = st.V2Store(Cfg.OutDir)
    Log = st.EvidenceLog(Path(Cfg.OutDir) / st.EVIDENCE_NAME)
    SummaryDir = Path(Cfg.SummaryDir)
    SummaryDir.mkdir(parents=True, exist_ok=True)
    Version = SIGNAL_ENGINE_VERSION.get(Cfg.SignalSource, Cfg.SignalSource)
    Bounds = Cfg.bounds_map()
    Fp = vs.bounds_fingerprint(Bounds)
    Beam = int(Cfg.BeamTopK) > 0
    Stage1N, Stage2N = beam_budget(Cfg.MaxCandidates) if Beam else (Cfg.MaxCandidates, 0)
    # Resume isolation: a store used with other bounds cannot be shared, so
    # resume lookups can never skip candidates evaluated under other bounds.
    for Prior in Store.runs():
        PriorFp = str((Prior.get("detail") or {}).get("bounds_fingerprint", ""))
        if PriorFp != Fp:
            raise ValueError("out-dir already has runs with a different window-bounds override; use a distinct --out-dir")
    Stages = ["stage1_global", "stage2_beam"] if Beam else ["stage1_global"]
    RunStage = "stage2_beam" if Beam else "stage1_global"
    RunMeta = {
        "tests": list(TestIDs), "folds": len(Folds), "config": asdict(Cfg),
        "signal_source": Cfg.SignalSource, "signal_engine_version": Version,
        "stage": RunStage, "stages": Stages,
        "bounds_override": {K: [int(L), int(H)] for K, (L, H) in sorted(Bounds.items())},
        "bounds_fingerprint": Fp, "cumulative_trials": 0,
    }
    Store.start_run(RunID, Cfg.Mode, Detail=dict(RunMeta))

    # Evaluate test by test so a stop still leaves finished tests summarised.
    AllResults: list[dict] = []
    Summaries: list[str] = []
    Partial = False
    AbortReason = ""
    ResumedCount = 0
    CumulativeTrials = 0
    HitBoundByTest: dict[str, dict] = {}
    DeadlineMono = (time.monotonic() + Cfg.DeadlineSec) if Cfg.DeadlineSec else None

    def _resume_filter(Tasks: list[tuple[str, str, dict, str]]) -> list[tuple[str, str, dict, str]]:
        if Tuning is None or not Tuning.get("done_hashes"):
            return Tasks
        Done = Tuning["done_hashes"]
        Keep = [T for T in Tasks if T[1] not in Done]
        return Keep

    for TestID in TestIDs:
        if _done() or (DeadlineMono is not None and time.monotonic() > DeadlineMono):
            Partial = True
            AbortReason = _ABORT_REASON or ("stopped" if _done() else "deadline")
            break
        Base = (BaseByTest or {}).get(TestID)
        HitBound = False
        HitWindows: list[str] = []
        if Beam:
            # ---- Stage 1: global candidates, ranked by stability score ----
            S1TasksAll = candidate_tasks([TestID], Cfg, RunID, BaseByTest, BoundsByName=Bounds,
                                         Stage="stage1_global", MaxCandidates=Stage1N)
            S1Tasks = _resume_filter(S1TasksAll)
            ResumedCount += len(S1TasksAll) - len(S1Tasks)
            S1Results = run_candidates(Arena_, Events, Folds, S1Tasks, Cfg, DeadlineMono,
                                       Stage="stage1_global", BoundsFingerprint=Fp)
            S1Rows = add_plateau(_aggregate(TestID, S1Results, Cfg))
            Ranked1 = rank_stage1_rows(S1Rows, Cfg.MissingFloor)
            if not Ranked1 or not any(R.get("status") == "ok" for R in Ranked1):
                # No valid/scored Stage-1 candidate: fall back to Base or the default.
                if Base is not None:
                    try:
                        FallbackParams = vs.validate_params(TestID, Base, BoundsByName=Bounds)
                    except ValueError:
                        FallbackParams = vs.params_default(TestID)
                else:
                    FallbackParams = vs.params_default(TestID)
                try:
                    FallbackParams = vs.validate_params(TestID, FallbackParams, BoundsByName=Bounds)
                except ValueError:
                    FallbackParams = vs.params_default(TestID)
                Seeds = [FallbackParams]
                Best1Params = FallbackParams
                Known1 = {Res["candidate_hash"] for Res in S1Results}
                FBHash = _task_hash(Cfg, TestID, FallbackParams)
                if FBHash not in Known1 and not _resume_filter([(TestID, FBHash, FallbackParams, RunID)]) == []:
                    FBResults = run_candidates(Arena_, Events, Folds,
                                               [(TestID, FBHash, FallbackParams, RunID)], Cfg, DeadlineMono,
                                               Stage="stage1_global", BoundsFingerprint=Fp)
                    S1Results = S1Results + FBResults
                    S1Rows = add_plateau(_aggregate(TestID, S1Results, Cfg))
            else:
                Seeds = [R["params"] for R in Ranked1[: int(Cfg.BeamTopK)]]
                Best1Params = Ranked1[0]["params"]
            HitWindows = hit_bound_windows(TestID, Best1Params, Bounds) if Best1Params is not None else []
            HitBound = bool(HitWindows)
            # ---- Stage 2: local neighborhood around the diverse Stage-1 seeds ----
            Known = {Res["candidate_hash"] for Res in S1Results}
            S2Tasks = []
            if Stage2N > 0 and not _done() and not (DeadlineMono is not None and time.monotonic() > DeadlineMono):
                try:
                    S2Params = vs.generate_neighborhood_candidates(
                        TestID, Seeds, BufFrac=Cfg.BeamBufFrac, MaxCandidates=Stage2N,
                        TopK=int(Cfg.BeamTopK), MinSepFrac=Cfg.BeamMinSep, BoundsByName=Bounds,
                    )
                except ValueError:
                    S2Params = []
                for P in S2Params:
                    H = _task_hash(Cfg, TestID, P)
                    if H in Known:
                        continue
                    Known.add(H)
                    S2Tasks.append((TestID, H, P, RunID))
                S2All = list(S2Tasks)
                S2Tasks = _resume_filter(S2Tasks)
                ResumedCount += len(S2All) - len(S2Tasks)
            S2Results = run_candidates(Arena_, Events, Folds, S2Tasks, Cfg, DeadlineMono,
                                       Stage="stage2_beam", BoundsFingerprint=Fp) if S2Tasks else []
            Results = S1Results + S2Results
        else:
            MyTasksAll = candidate_tasks([TestID], Cfg, RunID, BaseByTest, BoundsByName=Bounds,
                                         Stage="stage1_global", MaxCandidates=Cfg.MaxCandidates)
            MyTasks = _resume_filter(MyTasksAll)
            ResumedCount += len(MyTasksAll) - len(MyTasks)
            Results = run_candidates(Arena_, Events, Folds, MyTasks, Cfg, DeadlineMono,
                                     Stage="stage1_global", BoundsFingerprint=Fp)
        if _done() or (DeadlineMono is not None and time.monotonic() > DeadlineMono):
            Partial = True
            AbortReason = _ABORT_REASON or ("stopped" if _done() else "deadline")
        CumulativeTrials += len(Results)
        AllResults.extend(Results)
        Rows = _aggregate(TestID, Results, Cfg)
        if Cfg.Mode == "plateau":
            Rows = add_plateau(Rows)
        if not Beam and Rows:
            RankedAll = rank_stage1_rows(Rows, Cfg.MissingFloor)
            HitWindows = hit_bound_windows(TestID, RankedAll[0]["params"], Bounds)
            HitBound = bool(HitWindows)
        HitBoundByTest[TestID] = {"hit_bound": HitBound, "hit_bound_windows": HitWindows}
        if Tuning is not None:
            ScoreRows = []
            for Res in Results:
                for F in Res["folds"]:
                    ScoreRows.append({
                        "test_id": TestID, "candidate_hash": Res["candidate_hash"], "params": Res["params"],
                        "fold": F.get("fold"), "status": F["status"],
                        "top_x_avg_score": F.get("top_x_avg_score"), "peak_score": F.get("peak_score"),
                        "lift": F.get("lift"), "missing_rate": F.get("missing_rate"),
                        "null_p": F.get("null_p"), "hit_bound": HitBound,
                        "detail": (F.get("detail") or Res.get("error") or ""),
                    })
            vt.record_scores(Tuning["conn"], RunID, ScoreRows)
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
                    Stage=Res.get("stage", "stage1_global"), BoundsFingerprint=Fp,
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
            Meta = {
                "stage": RunStage, "stages": Stages,
                "bounds_override": {K: [int(L), int(H)] for K, (L, H) in sorted(Bounds.items())},
                "bounds_fingerprint": Fp, "cumulative_trials": len(Results),
                "hit_bound": HitBound, "hit_bound_windows": HitWindows,
            }
            Path_ = st.write_topx(SummaryDir, TestID, Ranked, TopX=Cfg.TopX, Score="top_x_avg_score",
                                  IncludeUnscored=True, Meta=Meta)
            Summaries.append(Path_.name)
    RunMeta.update({"partial": Partial, "cumulative_trials": CumulativeTrials, "abort_reason": AbortReason})
    Store.finish_run(RunID, Detail=RunMeta)
    Report = {
        "run_id": RunID, "mode": Cfg.Mode, "tests": list(TestIDs), "folds": [{"index": F.index, "train": list(F.train), "test": list(F.test),
                                                                              "purge_days": F.purge_days, "embargo_days": F.embargo_days} for F in Folds],
        "n_candidates": CumulativeTrials, "n_result_rows": len(AllResults), "summaries": Summaries,
        "partial": Partial, "stopped": bool(_done()) or bool(AbortReason), "abort_reason": AbortReason,
        "resumed_candidates": ResumedCount,
        "event_cache": dict(Tuning.get("cache") or {}) if Tuning is not None else {},
        "out_dir": str(Cfg.OutDir), "summary_dir": str(Cfg.SummaryDir),
        "signal_source": Cfg.SignalSource, "signal_engine_version": Version,
        "info_excluded": sorted(T for T in TestIDs if T in stp.INFO_IDS),
        "benchmark_coverage": benchmark_coverage(Arena_),
        "stage": RunStage, "stages": Stages,
        "bounds_override": RunMeta["bounds_override"], "bounds_fingerprint": Fp,
        "cumulative_trials": CumulativeTrials,
        "beam_top_k": int(Cfg.BeamTopK), "hit_bound_by_test": HitBoundByTest,
    }
    if Cfg.Mode == "walk":
        WalkPath = st.atomic_write_json(SummaryDir / f"walk_{RunID}.json", {
            "run_id": RunID, "folds": Report["folds"],
            "results": [
                {"test_id": R["test_id"], "candidate_hash": R["candidate_hash"], "params": R["params"], "error": R["error"],
                 "stage": R.get("stage", ""), "folds": R["folds"]}
                for R in AllResults
            ],
        })
        Report["walk_file"] = WalkPath.name
    return Report


# ------------------------------------------------------------ CLI -----------

def add_common_arguments(Parser: argparse.ArgumentParser) -> None:
    Parser.add_argument("--db", default=None, help="SQLite database file (opened read-only); not needed with --report")
    Parser.add_argument("--tests", default="", help="comma-separated registry test IDs (default: all 99 scored tests)")
    Parser.add_argument("--all", action="store_true", help="run all 99 scored tests")
    Parser.add_argument("--out-dir", default="v2_out", help="V2 output folder: evidence.jsonl, v2_store.sqlite")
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
    Parser.add_argument("--benchmark", default=None, help="optional fallback benchmark ticker (another loaded ticker)")
    Parser.add_argument("--registry-report", default=None, help="write builtin registry coverage JSON to this path")
    Parser.add_argument("--top-x", type=int, default=10)
    Parser.add_argument("--validated-from", default=None, help="ISO date: bars before it are flagged PRE_VALIDATION")
    Parser.add_argument("--start", default=None, help="first bar date (ISO)")
    Parser.add_argument("--end", default=None, help="last bar date (ISO)")
    Parser.add_argument("--run-id", default=None)
    Parser.add_argument("--window-bounds", action="append", default=[], metavar="NAME=LO:HI",
                        type=_window_bound_arg, help="repeatable per-window bounds override")
    Parser.add_argument("--beam-top-k", type=int, default=0, help="0 = single pass; > 0 = two-stage beam search")
    Parser.add_argument("--beam-buf-frac", type=float, default=0.15, help="Stage-2 neighbor buffer as a share of the window range")
    Parser.add_argument("--beam-min-sep", type=float, default=0.15, help="minimum normalized seed separation for Stage-2 beams")
    Parser.add_argument("--tuning-db", default=None, help=f"tuning sidecar database (default: database/{vt.TUNING_DB_NAME} when the frozen snapshot exists)")
    Parser.add_argument("--frozen-db", default="database/datalayer_frozen.sqlite", help="frozen snapshot cloned on demand")
    Parser.add_argument("--reclone-tuning-db", action="store_true", help="reclone the frozen snapshot into the tuning database")
    Parser.add_argument("--rebuild-events", action="store_true", help="rebuild the cached event table for this config_hash")
    Parser.add_argument("--rerun-failed", action="store_true", help="do not skip failed rows on resume")
    Parser.add_argument("--fake", action="store_true", help="enable fake-data mode (tracked in config_hash)")
    Parser.add_argument("--fake-seed", type=int, default=0, help="seed for fake-data mode")
    Parser.add_argument("--report", action="store_true", help="write a JSON report from tune_runs + tune_scores without running")
    Parser.add_argument("--report-out", default="", help="report path (default: print to stdout)")
    Parser.add_argument("--only-best", action="store_true", help="report: keep only the best gated candidate per test")
    Parser.add_argument("--beats-default", action="store_true", help="report: keep only candidates that beat the default baseline")


def _window_bound_arg(Text: str) -> tuple[str, tuple[int, int]]:
    """Parse one NAME=LO:HI window-bounds override."""
    if "=" not in str(Text):
        raise argparse.ArgumentTypeError(f"expected NAME=LO:HI, got {Text!r}")
    Name, Raw = str(Text).split("=", 1)
    Name = Name.strip()
    if not Name or ":" not in Raw:
        raise argparse.ArgumentTypeError(f"expected NAME=LO:HI, got {Text!r}")
    LoText, HiText = Raw.split(":", 1)
    try:
        Lo, Hi = int(LoText), int(HiText)
    except ValueError as Exc:
        raise argparse.ArgumentTypeError(f"bounds must be integers, got {Raw!r}") from Exc
    if Lo > Hi:
        raise argparse.ArgumentTypeError(f"lo={Lo} must be <= hi={Hi}")
    if Lo < 1:
        raise argparse.ArgumentTypeError(f"lo must be >= 1, got {Lo}")
    return Name, (Lo, Hi)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    Parser = argparse.ArgumentParser(prog="v2_harness", description="ShareScan V2 research harness")
    add_common_arguments(Parser)
    return Parser.parse_args(argv)


def config_from_args(Args: argparse.Namespace) -> HarnessConfig:
    TuningDb = getattr(Args, "tuning_db", None)
    if TuningDb is None:
        TuningDb = f"database/{vt.TUNING_DB_NAME}" if Path(getattr(Args, "frozen_db", "database/datalayer_frozen.sqlite")).is_file() else ""
    return HarnessConfig(
        OutDir=Args.out_dir, SummaryDir=Args.summary_dir, Mode=Args.mode, NFolds=Args.folds,
        HorizonDays=Args.horizon_days, EmbargoDays=Args.embargo_days, SealedYears=Args.sealed_years,
        MinTrainDays=Args.min_train_days, Scale=Args.scale, Horizon=Args.horizon, MinCohort=Args.min_cohort,
        KSigma=Args.k_sigma, MinMove=Args.min_move, VolWindow=Args.vol_window,
        CohortTop=Args.cohort_top, CohortBottom=Args.cohort_bottom,
        TopPct=Args.top_pct, MissingFloor=Args.missing_floor, MinEvents=Args.min_events,
        MaxCandidates=Args.max_candidates, Nulls=Args.nulls, NullMethod=Args.null_method, Seed=Args.seed,
        Threads=Args.threads, DeadlineSec=Args.deadline, SignalSource=Args.signal_source, TopX=Args.top_x,
        WindowBounds=tuple(sorted((getattr(Args, "window_bounds", None) or []), key=lambda P: P[0])),
        BeamTopK=int(getattr(Args, "beam_top_k", 0) or 0),
        BeamBufFrac=float(getattr(Args, "beam_buf_frac", 0.15)),
        BeamMinSep=float(getattr(Args, "beam_min_sep", 0.15)),
        TuningDb=str(TuningDb),
        FrozenDb=str(getattr(Args, "frozen_db", "database/datalayer_frozen.sqlite")),
        RecloneTuningDb=bool(getattr(Args, "reclone_tuning_db", False)),
        RebuildEvents=bool(getattr(Args, "rebuild_events", False)),
        RerunFailed=bool(getattr(Args, "rerun_failed", False)),
        FakedataEnabled=bool(getattr(Args, "fake", False)),
        FakedataSeed=int(getattr(Args, "fake_seed", 0) or 0),
    )


def _install_signals() -> None:
    def Handler(Signum, Frame):
        global _ABORT_REASON
        _STOP.set()
        _ABORT_REASON = "sigint" if Signum == getattr(signal, "SIGINT", None) else "sigterm"
    for Sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if Sig is not None:
            try:
                signal.signal(Sig, Handler)
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    global _ABORT_REASON
    Args = parse_args(argv)
    _STOP.clear()
    _ABORT_REASON = ""
    _install_signals()
    Cfg = config_from_args(Args)
    if Args.report:
        Target = Args.tuning_db or f"database/{vt.TUNING_DB_NAME}"
        try:
            Conn = vt.connect_tuning(Target)
        except (OSError, ValueError) as Exc:
            print(f"error: {Exc}", file=sys.stderr)
            return 2
        try:
            vt.ensure_schema(Conn)
            if Args.report_out:
                Report = vt.write_run_report(Conn, Args.run_id, Args.report_out, OnlyBest=Args.only_best,
                                             BeatsDefault=Args.beats_default, MissingFloor=Args.missing_floor)
                print(json.dumps({"report": Args.report_out, "counts": Report["counts"]}, sort_keys=True))
            else:
                Report = vt.build_run_report(Conn, Args.run_id, OnlyBest=Args.only_best,
                                             BeatsDefault=Args.beats_default, MissingFloor=Args.missing_floor)
                print(json.dumps(Report, indent=2))
        except (KeyError, ValueError, OSError) as Exc:
            print(f"error: {Exc}", file=sys.stderr)
            return 2
        finally:
            Conn.close()
        return 0
    if not Args.db:
        print("error: --db is required unless --report is used", file=sys.stderr)
        return 2
    if Args.all or not Args.tests.strip():
        TestIDs = list(stp.SCORED_IDS)
    else:
        TestIDs = [T.strip() for T in Args.tests.split(",") if T.strip()]
    if Args.registry_report:
        Target = Path(Args.registry_report)
        if Target.name.lower().startswith("datalayer"):
            print("error: registry report cannot use a legacy database path", file=sys.stderr)
            return 2
        st.atomic_write_json(Target, tsig.registry_report())
    try:
        Arena_ = load_snapshot(Args.db, Start=Args.start, End=Args.end, ValidatedFrom=Args.validated_from,
                               BenchmarkTicker=Args.benchmark)
        Report = run_harness(Arena_, TestIDs, Cfg, RunID=Args.run_id)
    except Exception as Exc:
        print(f"error: {type(Exc).__name__}: {Exc}", file=sys.stderr)
        return 1
    print(json.dumps(Report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
