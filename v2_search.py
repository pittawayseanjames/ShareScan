"""v2_search.py - V2 per-test parameter spaces and candidate generation.

No legacy imports. WINDOW_DEFAULTS is a frozen copy of the window defaults of
all 106 registry tests (the legacy registry is checked in the parity test).

Spaces:
  dim 0   no window: one candidate (the empty dict)
  dim 1   bounded integer grid across the parameter bounds
  dim 2-4 Sobol low-discrepancy points, mapped to integer bounds
  dim > 4 not supported; split the test or use a manual candidate list

Ordering constraints (strict unless marked):
  short < mid < long            fast < slow < signal
  n <= base                     low <= n, n <= hist, fwd <= n,
                                vol <= n, atr <= n, mom <= n, recent <= n
(n < base is strict in meaning, but the registry default of
AD1_Max_Return_Z_60 is n = base = 60, so it is enforced as n <= base.)
Any candidate that breaks a constraint or leaves its bounds is refused:
generate_candidates() drops it and validate_params() raises ValueError.

Optional Optuna TPE is available when the `optuna` package is installed
(Method="tpe"); nothing here requires it.
"""
from __future__ import annotations

import hashlib
import json
from typing import Mapping

import numpy as np

import v2_purpose as stp

# Frozen copy of the registry windows (TestID -> {window: default}).
WINDOW_DEFAULTS: dict[str, dict[str, int]] = {
    'Drawdown_252': {'n': 252},
    'Range_Pos_252': {'n': 252},
    'Mom_20': {'n': 20},
    'Rel_Mom_60': {'n': 60},
    'Dist_SMA_50': {'n': 50},
    'Vol_Ratio': {'short': 20, 'long': 60},
    'ATR_Pct': {'atr': 14},
    'Trend_SMA50_Falling': {'sma': 50, 'n': 10},
    'T3_Close_Location_Weak': {'n': 5},
    'T_Open_Close_Fade': {'n': 3},
    'M1_Selling_Exhaustion': {'n': 10},
    'M2_Down_Volume_Dryup': {'n': 10, 'base': 60},
    'M4_Higher_Low': {'n': 10},
    'M5_Failed_Breakdown': {'n': 20, 'base': 60},
    'M6_Support_Touches': {'n': 120},
    'M7_Bounce_Failure_Freq': {'hist': 756, 'low': 10, 'fwd': 20},
    'M8_Recovery_Speed': {'cycle': 252},
    'M9_Drawdown_Duration': {'n': 252},
    'M10_Vol_Compression': {'vol': 20, 'n': 120},
    'M11_Downside_Mom_Divergence': {'n': 20, 'mom': 10},
    'M12_Recovery_Persistence': {'cycle': 252, 'n': 20},
    'M13_Capitulation': {'n': 30, 'base': 60},
    'M14_ATR_Floor': {'n': 20, 'atr': 14},
    'M15_Rebound_Giveback': {'cycle': 252},
    'M17_Recovery_Consistency': {'cycle': 252, 'n': 20},
    'M18_New_Low_Count': {'n': 20, 'low': 20},
    'M18_New_Low_Severity': {'n': 20, 'low': 20},
    'M20_Recovery_Age': {'cycle': 252},
    'M21_Fall_Recovery_Asymmetry': {'cycle': 252},
    'M23_Stabilisation': {'n': 252, 'low': 20},
    'N1_Mom_Acceleration': {'mom': 20, 'n': 20},
    'N2_RelStrength_Accel': {'mom': 20, 'n': 20},
    'N3_Range_Compression': {'atr': 14, 'n': 60},
    'N4_Breakout_Volume': {'n': 5, 'base': 60},
    'N5_Breakout_Retention': {'n': 10, 'base': 60},
    'N6_Dist_Breakout_ATR': {'n': 60, 'atr': 14},
    'N7_Timeframe_Agreement': {'short': 20, 'mid': 60, 'long': 120},
    'N8_Consecutive_Up': {'n': 60},
    'N9_Trend_Efficiency': {'n': 20},
    'N11_Accel_Exhaustion': {'short': 5, 'long': 20},
    'N12_False_Breakout_Freq': {'hist': 504, 'n': 60, 'fwd': 5},
    'N15_Positive_Share_20': {'n': 20},
    'N15_Positive_Share_60': {'n': 60},
    'N16_Rows_Above_SMA50': {'sma': 50, 'n': 252},
    'N17_Momentum_Persistence': {'n': 20, 'hist': 756},
    'N19_Vol_Adj_Mom': {'n': 60},
    'N20_SMA_Slope_Accel': {'sma': 50, 'n': 10},
    'N21_Trend_Reversal': {'sma': 50, 'n': 10},
    'N22_ShortLong_Divergence': {'short': 20, 'long': 120},
    'Beta_252': {'beta': 252},
    'O1_Market_Adj_Recovery': {'cycle': 252, 'beta': 252},
    'O2_Beta_Adj_Mom': {'n': 120, 'beta': 252},
    'O3_Bench_Trend': {'n': 200},
    'O4_Bench_Vol': {'n': 20},
    'O5_Rel_Drawdown': {'n': 252},
    'O6_Rel_Recovery_Speed': {'cycle': 252},
    'O10_Shock_Resilience': {'n': 504},
    'O13_RS_Persistence': {'n': 5, 'hist': 60},
    'O14_RS_Reversal': {'mom': 20, 'n': 20},
    'O15_Residual_Vol': {'n': 60, 'beta': 252},
    'O15_Rel_Vol': {'n': 60},
    'O16_Beta_Stability': {'n': 126},
    'AB1_Idiosyncratic_Fall': {'n': 60, 'beta': 252, 'hist': 252},
    'AB2_Drawdown_Percentile': {'n': 252, 'hist': 756},
    'AB3_Drift_Shift': {'n': 60, 'recent': 20},
    'AB4_Dist_SMA200': {'sma': 200},
    'AB4_SMA200_Slope': {'sma': 200, 'n': 20},
    'AB5_Post_Drop_Bounce': {'hist': 756, 'n': 60, 'fwd': 5},
    'AB6_Vol_Norm_Drawdown': {'n': 252, 'vol': 60},
    'AB11_Recovery_Percentile': {'n': 252, 'hist': 756},
    'AG1_Amihud_20': {'n': 20},
    'AG1_Amihud_Change': {'n': 20, 'base': 60},
    'AG2_UpDown_Volume_20': {'n': 20},
    'AG2_UpDown_Change': {'n': 20},
    'AG5_OBV_Flow_20': {'n': 20},
    'AE1_Autocorr_1': {'n': 252},
    'AE1_Variance_Ratio_5': {'n': 252, 'k': 5},
    'AE1_Runs_Z': {'n': 120},
    'AE3_Downside_Upside_Vol': {'n': 60},
    'AE10_Return_Z': {'n': 60},
    'AE10_Downside_Tail_Freq': {'n': 252},
    'U2_Overhead_Volume_Share': {'n': 252},
    'U3_Round_Number_Dist': {},
    'U5_Time_At_Level': {'n': 252},
    'U6_Share_Below_Price': {'n': 252},
    'T1_Gap_Direction': {'n': 60},
    'T2_Gap_Fade': {'n': 120},
    'T3_Close_Location': {'n': 20},
    'T4_Range_Expansion': {'n': 5, 'base': 60},
    'T6_Shadow_Asymmetry': {'n': 20},
    'T8_Reversal_Freq': {'n': 60},
    'T9_Up_Down_Size': {'n': 60},
    'T9_Skew_60': {'n': 60},
    'T10_Gain_Concentration': {'n': 20},
    'W1_Vol_Percentile': {'vol': 20, 'n': 252},
    'W1_Bench_Vol_Percentile': {'vol': 20, 'n': 252},
    'AC3_Roll_Spread': {'n': 60},
    'AC12_Cost_Share': {'vol': 60},
    'AC7_Turnover_Ratio': {'n': 5, 'base': 252},
    'AC7_Turnover_Persistence': {'n': 20, 'base': 252},
    'AC9_Liquidity_Change': {'n': 20, 'base': 120},
    'AD1_Max_Return_Z_60': {'n': 60, 'base': 60},
    'AD8_Zero_Volume_Share': {'n': 60},
    'AD11_Zero_Return_Share': {'n': 60},
    'Z3_Median_Traded_Value': {'n': 60},
    'AC12b_Round_Trip_Cost': {},
}

# Ordered pairs (A, B): A must be < B (strict) or <= B (non-strict).
ORDER_RULES: tuple[tuple[str, str, bool], ...] = (
    ("short", "mid", True), ("mid", "long", True), ("short", "long", True),
    ("fast", "slow", True), ("slow", "signal", True), ("fast", "signal", True),
    ("n", "base", False),
    ("low", "n", False), ("low", "base", False), ("n", "hist", False), ("fwd", "n", False),
    ("vol", "n", False), ("atr", "n", False), ("mom", "n", False), ("recent", "n", False),
)

# Special tighter bounds for a few window names.
SPECIAL_BOUNDS: dict[str, tuple[int, int]] = {"fwd": (2, 40), "recent": (5, 120), "k": (2, 60)}

DEFAULT_MAX_CANDIDATES = 17

# Optional per-window bounds override: window name -> (lo, hi).
BoundsMap = Mapping[str, tuple[int, int]]

def params_default(TestID: str) -> dict[str, int]:
    """Copy of the frozen window defaults for one test. Raises KeyError if unknown."""
    if TestID not in WINDOW_DEFAULTS:
        raise KeyError(f"unknown test id: {TestID}")
    return dict(WINDOW_DEFAULTS[TestID])


def bounds_for(Name: str, Default: int) -> tuple[int, int]:
    """Bounded integer range for a window with the given default."""
    if Name in SPECIAL_BOUNDS:
        Lo, Hi = SPECIAL_BOUNDS[Name]
        return max(2, min(Lo, int(Default))), max(int(Default), Hi)
    Lo = max(2, int(round(int(Default) * 0.25)))
    Hi = min(1512, max(int(Default) * 4, int(Default) + 8))
    return Lo, Hi


def _clean_bound(Name: str, Bound) -> tuple[int, int]:
    """Validate one override bound: two integers with lo <= hi and lo >= 1."""
    try:
        Lo, Hi = Bound
    except (TypeError, ValueError) as Exc:
        raise ValueError(f"bounds for {Name!r} must be a (lo, hi) pair, got {Bound!r}") from Exc
    if isinstance(Lo, bool) or isinstance(Hi, bool) or not isinstance(Lo, (int, np.integer)) or not isinstance(Hi, (int, np.integer)):
        raise ValueError(f"bounds for {Name!r} must be integers, got {Bound!r}")
    Lo, Hi = int(Lo), int(Hi)
    if Lo < 1:
        raise ValueError(f"bounds for {Name!r}: lo must be >= 1, got {Lo}")
    if Lo > Hi:
        raise ValueError(f"bounds for {Name!r}: lo={Lo} must be <= hi={Hi}")
    return Lo, Hi


def effective_bounds(TestID: str, BoundsByName: BoundsMap | None = None) -> dict[str, tuple[int, int]]:
    """Effective bounds per window of one test: bound overrides, else bounds_for()."""
    if TestID not in WINDOW_DEFAULTS:
        raise KeyError(f"unknown test id: {TestID}")
    Allowed = WINDOW_DEFAULTS[TestID]
    Out = {Name: bounds_for(Name, Default) for Name, Default in Allowed.items()}
    for Name, Bound in (BoundsByName or {}).items():
        if Name not in Allowed:
            raise ValueError(f"{TestID}: bounds override for unknown window {Name!r}")
        Out[Name] = _clean_bound(Name, Bound)
    return Out


def bounds_fingerprint(BoundsByName: BoundsMap | None = None) -> str:
    """Short stable fingerprint of a bounds override map ('' when there is none)."""
    if not BoundsByName:
        return ""
    Pairs = sorted((str(K), int(V[0]), int(V[1])) for K, V in BoundsByName.items())
    Blob = json.dumps(Pairs, sort_keys=True)
    return hashlib.sha1(Blob.encode("utf-8")).hexdigest()[:16]


def check_order(Params: dict[str, int]) -> list[str]:
    """Ordering violations for a parameter dict (empty list when valid)."""
    Out: list[str] = []
    for A, B, Strict in ORDER_RULES:
        if A in Params and B in Params:
            Bad = Params[A] >= Params[B] if Strict else Params[A] > Params[B]
            if Bad:
                Out.append(f"{A}={Params[A]} must be {'<' if Strict else '<='} {B}={Params[B]}")
    return Out


def validate_params(TestID: str, Params: dict[str, int], BoundsByName: BoundsMap | None = None) -> dict[str, int]:
    """Check keys, integer type, bounds and ordering. Returns a clean dict.

    BoundsByName optionally overrides the [lo, hi] bounds of named windows
    (both the lower and the upper bound). ORDER_RULES always take precedence.
    """
    if TestID not in WINDOW_DEFAULTS:
        raise KeyError(f"unknown test id: {TestID}")
    Allowed = WINDOW_DEFAULTS[TestID]
    Bounds = effective_bounds(TestID, BoundsByName)
    Clean: dict[str, int] = {}
    for Key, Value in (Params or {}).items():
        if Key not in Allowed:
            raise ValueError(f"{TestID}: unknown window {Key!r}")
        if isinstance(Value, bool) or not isinstance(Value, (int, np.integer)):
            raise ValueError(f"{TestID}: window {Key!r} must be an integer, got {Value!r}")
        V = int(Value)
        Lo, Hi = Bounds[Key]
        if V < Lo or V > Hi:
            raise ValueError(f"{TestID}: window {Key}={V} outside bounds [{Lo}, {Hi}]")
        Clean[Key] = V
    Missing = set(Allowed) - set(Clean)
    if Missing:
        raise ValueError(f"{TestID}: missing windows {sorted(Missing)}")
    Violations = check_order(Clean)
    if Violations:
        raise ValueError(f"{TestID}: ordering constraint failed: {Violations}")
    return Clean


def candidate_key(
    TestID: str,
    Params: dict[str, int],
    Source: str | None = None,
    EngineVersion: str | None = None,
) -> str:
    """Canonical candidate hash: SHA-1 of the test ID and sorted parameters.

    When Source / EngineVersion are supplied they are part of the hash, so a
    signal-engine or signal-source change cannot reuse stale failed rows.
    Calls without them keep the original parameter-only hash.
    """
    Payload = {"test": TestID, "params": {K: int(Params[K]) for K in sorted(Params)}}
    if Source is not None:
        Payload["source"] = str(Source)
    if EngineVersion is not None:
        Payload["engine_version"] = str(EngineVersion)
    Blob = json.dumps(Payload, sort_keys=True)
    return hashlib.sha1(Blob.encode("utf-8")).hexdigest()


# ----------------------------------------------------------- generators ------

_SOBOL_DIRECTION = (
    (1, 0, (1,)),          # dimension 1
    (2, 1, (1, 3)),        # dimension 2
    (3, 1, (1, 3, 1)),     # dimension 3
    (3, 1, (1, 1, 1)),     # dimension 4
)
_MAX_BITS = 31


def _sobol_points(N: int, Dim: int) -> np.ndarray:
    """First N points of the Sobol sequence in Dim dimensions (values in [0, 1))."""
    if Dim < 1 or Dim > len(_SOBOL_DIRECTION):
        raise ValueError("Sobol dim must be 1..4")
    V: list[list[int]] = []
    for D in range(Dim):
        S, A, M = _SOBOL_DIRECTION[D]
        v = [0] * (_MAX_BITS + 1)
        for I in range(1, S + 1):
            v[I] = M[I - 1] << (_MAX_BITS - I)
        for I in range(S + 1, _MAX_BITS + 1):
            Val = v[I - S] ^ (v[I - S] >> S)
            for K in range(1, S):
                if (A >> (S - 1 - K)) & 1:
                    Val ^= v[I - K]
            v[I] = Val
        V.append(v)
    X = [0] * Dim
    Out = np.zeros((N, Dim), dtype=np.float64)
    for N_ in range(1, N):
        C = 1
        M_ = N_ - 1
        while (M_ >> (C - 1)) & 1:
            C += 1
        for D in range(Dim):
            X[D] ^= V[D][C] if C <= _MAX_BITS else 0
        Out[N_] = [x / float(1 << _MAX_BITS) for x in X]
    return Out


def _grid(Default: int, Lo: int, Hi: int, Count: int) -> list[int]:
    """Unique integer grid of about Count values across [Lo, Hi], always containing Default."""
    if Count <= 1 or Lo >= Hi:
        return [int(min(max(Default, Lo), Hi))]
    Span = Hi - Lo
    Values = set()
    for I in range(Count):
        Values.add(int(round(Lo + Span * I / (Count - 1))))
    # add log-spaced points so small windows are not missed
    if Lo > 0:
        for I in range(Count):
            Values.add(int(round(Lo * (Hi / Lo) ** (I / (Count - 1)))))
    Values.add(int(min(max(Default, Lo), Hi)))
    All = sorted(V for V in Values if Lo <= V <= Hi)
    if len(All) > Count:
        Idx = sorted(set(int(round(X)) for X in np.linspace(0, len(All) - 1, Count)))
        Picked = [All[I] for I in Idx]
        if Default not in Picked:
            Nearest = min(range(len(Picked)), key=lambda I: abs(Picked[I] - Default))
            Picked[Nearest] = Default
        All = sorted(set(Picked))
    return All


def _dim_of(TestID: str) -> int:
    return len(WINDOW_DEFAULTS[TestID])


def generate_candidates(
    TestID: str,
    Base: dict[str, int] | None = None,
    MaxCandidates: int = DEFAULT_MAX_CANDIDATES,
    Method: str = "auto",
    Seed: int = 0,
    BoundsByName: BoundsMap | None = None,
) -> list[dict[str, int]]:
    """Joint candidate list for one test.

    Dim 0 -> [{}]. Dim 1 -> bounded grid. Dim 2-4 -> Sobol points mapped to
    integer bounds, invalid points dropped. Method="auto" picks the generator;
    Method="tpe" uses Optuna TPE when optuna is installed (raises RuntimeError
    otherwise). Every returned candidate passes validate_params(). BoundsByName
    optionally overrides the [lo, hi] bounds of named windows.
    """
    if TestID not in WINDOW_DEFAULTS:
        raise KeyError(f"unknown test id: {TestID}")
    Bounds = effective_bounds(TestID, BoundsByName)
    if Base is not None:
        Base = validate_params(TestID, Base, BoundsByName=BoundsByName)
    Defaults = Base or params_default(TestID)
    Dim = _dim_of(TestID)
    if MaxCandidates < 1:
        raise ValueError("MaxCandidates must be >= 1")
    if Dim == 0:
        return [{}]

    Names = sorted(Defaults)
    if Method == "tpe":
        return _tpe_candidates(TestID, Defaults, Names, MaxCandidates, Seed, BoundsByName=BoundsByName)

    if Dim == 1:
        Name = Names[0]
        Lo, Hi = Bounds[Name]
        if Method == "auto" or Method == "grid":
            return [{Name: V} for V in _grid(Defaults[Name], Lo, Hi, max(2, MaxCandidates))]

    if Method not in ("auto", "sobol"):
        raise ValueError(f"unknown method {Method!r}")
    if Dim > len(_SOBOL_DIRECTION):
        raise ValueError(f"{TestID}: {Dim} windows; Sobol supports 1..4. Give an explicit candidate list.")

    BoundList = [Bounds[N] for N in Names]
    Out: list[dict[str, int]] = []
    Seen: set[str] = set()
    # the current values are always a candidate
    Validate = validate_params(TestID, Defaults, BoundsByName=BoundsByName)
    Out.append(Validate)
    Seen.add(candidate_key(TestID, Validate))
    Attempts = 0
    Need = MaxCandidates
    while len(Out) < Need and Attempts < 64:
        Points = _sobol_points(max(Need * 4, 32), len(Names))
        if Attempts:
            Points = Points[::-1]
        for Row in Points:
            if len(Out) >= Need:
                break
            P: dict[str, int] = {}
            for Name, (Lo, Hi) in zip(Names, BoundList):
                P[Name] = int(min(Hi, Lo + int(Row[Names.index(Name)] * (Hi - Lo + 1))))
            try:
                Clean = validate_params(TestID, P, BoundsByName=BoundsByName)
            except ValueError:
                continue
            Key = candidate_key(TestID, Clean)
            if Key not in Seen:
                Seen.add(Key)
                Out.append(Clean)
        Attempts += 1
    return Out


def generate_neighborhood_candidates(
    TestID: str,
    Seeds: list[dict[str, int]],
    BufFrac: float = 0.15,
    MaxCandidates: int = DEFAULT_MAX_CANDIDATES,
    TopK: int = 3,
    MinSepFrac: float = 0.15,
    BoundsByName: BoundsMap | None = None,
) -> list[dict[str, int]]:
    """Local Stage-2 candidates: 1-axis integer buffer neighbors of up to TopK seeds.

    Every seed is validated first. Seeds are selected in order, keeping a seed
    only when it is at least MinSepFrac away in normalized parameter space
    (L2 over [0, 1] coordinates) from every seed already selected, so
    near-duplicate winners do not consume the beam. Each selected seed and its
    one-axis +/- buffer neighbors are clamped to the effective bounds, checked
    with validate_params (ORDER_RULES still apply) and deduplicated by
    candidate_key(). Total output is capped at MaxCandidates.
    """
    if TestID not in WINDOW_DEFAULTS:
        raise KeyError(f"unknown test id: {TestID}")
    if MaxCandidates < 0:
        raise ValueError("MaxCandidates must be >= 0")
    if TopK < 1:
        raise ValueError("TopK must be >= 1")
    if BufFrac < 0:
        raise ValueError("BufFrac must be >= 0")
    if MinSepFrac < 0:
        raise ValueError("MinSepFrac must be >= 0")
    Bounds = effective_bounds(TestID, BoundsByName)
    CleanSeeds = [validate_params(TestID, Seed, BoundsByName=BoundsByName) for Seed in Seeds]
    if MaxCandidates == 0 or not CleanSeeds:
        return []
    Names = sorted(WINDOW_DEFAULTS[TestID])

    def Coords(Params: dict[str, int]) -> np.ndarray:
        Out = []
        for Name in Names:
            Lo, Hi = Bounds[Name]
            Out.append((float(Params[Name]) - Lo) / float(Hi - Lo) if Hi > Lo else 0.0)
        return np.asarray(Out, dtype=np.float64)

    Selected: list[dict[str, int]] = []
    SelectedKeys: set[str] = set()
    SelectedCoords: list[np.ndarray] = []
    for Seed in CleanSeeds:
        if len(Selected) >= TopK:
            break
        Key = candidate_key(TestID, Seed)
        if Key in SelectedKeys:
            continue
        Coord = Coords(Seed)
        if SelectedCoords:
            Dist = min(float(np.linalg.norm(Coord - C)) for C in SelectedCoords)
            if Dist < MinSepFrac:
                continue
        Selected.append(Seed)
        SelectedKeys.add(Key)
        SelectedCoords.append(Coord)

    Out: list[dict[str, int]] = []
    Seen: set[str] = set()

    def Add(Params: dict[str, int]) -> None:
        if len(Out) >= MaxCandidates:
            return
        try:
            Clean = validate_params(TestID, Params, BoundsByName=BoundsByName)
        except ValueError:
            return
        Key = candidate_key(TestID, Clean)
        if Key in Seen:
            return
        Seen.add(Key)
        Out.append(Clean)

    for Seed in Selected:
        if len(Out) >= MaxCandidates:
            break
        Add(dict(Seed))
        for Name in Names:
            Lo, Hi = Bounds[Name]
            Delta = max(1, int(round(float(BufFrac) * float(Hi - Lo))))
            for Step in (Delta, -Delta):
                Val = int(min(Hi, max(Lo, int(Seed[Name]) + Step)))
                if Val == int(Seed[Name]):
                    continue
                Neighbor = dict(Seed)
                Neighbor[Name] = Val
                Add(Neighbor)
    return Out


def _tpe_candidates(TestID: str, Defaults: dict[str, int], Names: list[str], MaxCandidates: int, Seed: int, BoundsByName: BoundsMap | None = None) -> list[dict[str, int]]:
    try:
        import optuna  # type: ignore
    except Exception as Exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Optuna TPE requested but optuna is not installed") from Exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Sampler = optuna.samplers.TPESampler(seed=int(Seed))
    Study = optuna.create_study(direction="maximize", sampler=Sampler)
    Bounds = effective_bounds(TestID, BoundsByName)
    BoundList = [Bounds[N] for N in Names]
    Out: list[dict[str, int]] = [validate_params(TestID, Defaults, BoundsByName=BoundsByName)]
    Seen = {candidate_key(TestID, Out[0])}
    while len(Out) < MaxCandidates and len(Study.trials) < MaxCandidates * 8:
        Trial = Study.ask()
        P = {}
        for Name, (Lo, Hi) in zip(Names, BoundList):
            P[Name] = Trial.suggest_int(Name, Lo, Hi)
        try:
            Clean = validate_params(TestID, P, BoundsByName=BoundsByName)
        except ValueError:
            Study.tell(Trial, float("-inf"))
            continue
        Key = candidate_key(TestID, Clean)
        if Key in Seen:
            Study.tell(Trial, float("-inf"))
            continue
        Seen.add(Key)
        Out.append(Clean)
        Study.tell(Trial, float(len(Out)))
    return Out


def tpe_search(TestID: str, ScoreFn, Base: dict[str, int] | None = None, MaxCandidates: int = 17, Seed: int = 0) -> list[tuple[dict[str, int], float]]:
    """Optional Optuna TPE search: asks ScoreFn(params) for each valid candidate.

    ScoreFn returns a float (higher is better, or NaN for no signal). Raises
    RuntimeError when optuna is not installed.
    """
    try:
        import optuna  # type: ignore
    except Exception as Exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Optuna TPE requested but optuna is not installed") from Exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Defaults = validate_params(TestID, Base) if Base is not None else params_default(TestID)
    Names = sorted(Defaults)
    Bounds = [bounds_for(N, Defaults[N]) for N in Names]
    Study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(Seed)))
    Study.enqueue_trial(dict(Defaults))
    Results: list[tuple[dict[str, int], float]] = []
    Seen: set[str] = set()
    while len(Results) < MaxCandidates and len(Study.trials) < MaxCandidates * 8:
        # Ask with constraints: sample, reject invalid with -inf
        Trial = Study.ask()
        for Name, (Lo, Hi) in zip(Names, Bounds):
            Trial.suggest_int(Name, Lo, Hi)
        P = {Name: int(Trial.params[Name]) for Name in Names}
        try:
            Clean = validate_params(TestID, P)
        except ValueError:
            Study.tell(Trial, float("-inf"))
            continue
        Key = candidate_key(TestID, Clean)
        if Key in Seen:
            Study.tell(Trial, float("-inf"))
            continue
        Seen.add(Key)
        Val = float(ScoreFn(Clean))
        Results.append((Clean, Val))
        Study.tell(Trial, Val if np.isfinite(Val) else float("-inf"))
    return Results
