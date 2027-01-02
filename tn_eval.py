"""tn_eval.py - D4.12 core evaluation, cooldown engine, clustering and Stage 3 gate.

This module implements the Step 2/Step 3 D4.12 contract. It is separate from
tn_arena.py: the walk-forward / sealed-tail folds of tn_arena.py are NOT used
here. The D4.12 split is a per-rule chronological 70/15/15 split on the rule's
own rows. Do not mix the two split systems.

Contract highlights:
  * Input is a pandas DataFrame with at least rule_id, ticker, trade_date and
    signal_fires. Optional fields: condition_exited, vol_ratio, catalyst_reset,
    horizon_h.
  * (rule_id, ticker, trade_date) must be unique; duplicates raise ValueError.
  * Rows are sorted deterministically by (rule_id, ticker, trade_date). Input is
    never mutated; every function works on a deep copy.
  * Every signal_fires == True row is kept. Suppression is recorded with a
    reason code, never by dropping rows.
  * td_idx is a sequential trading-day index per (rule_id, ticker).
  * Volatility scaling is strictly trailing: vol_ratio is an input column. NaN,
    inf, zero-window or short-history values fall back to 1.0. The value is
    clamped to [vol_mult_min, vol_mult_max].
  * Cooldown per-bar precedence (exact order):
        1. Split-boundary reset (state = ARMED)
        2. Optional catalyst reset (when allowed and catalyst_reset is True)
        3. Cooldown state transitions (ARMED / ACTIVE / COOLING)
        4. Horizon boundary purge
        5. Event emission and audit column recording
  * Outcome columns are never read. Evaluation counts and hit rates are
    outcome-blind.

No legacy production or tuning code is imported here.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

# Suppression reason codes.
ACTIVE_STATE = "active_state"
COOLING_VOL = "cooling_vol"
PURGED_BOUNDARY = "purged_boundary"
SUPPRESS_REASONS = (ACTIVE_STATE, COOLING_VOL, PURGED_BOUNDARY)

# Cooldown states.
ARMED = "ARMED"
ACTIVE = "ACTIVE"
COOLING = "COOLING"
STATES = (ARMED, ACTIVE, COOLING)

# Split labels.
TRAIN = "train"
VAL = "val"
TEST = "test"
SPLITS = (TRAIN, VAL, TEST)

# Stage 3 verdicts, in precedence order (highest first).
UNVERIFIED = "Unverified"
REJECT = "Reject"
PROVISIONAL = "Provisional"
ACCEPT = "Accept"
VERDICTS = (UNVERIFIED, REJECT, PROVISIONAL, ACCEPT)

AUDIT_SCHEMA = "sharescan_v2_stage3_audit_v1"

# FAKEDATA provenance gate tags (CR-FINSCAN-V2-FAKEDATA-001).
FAKEDATA_PARTIAL = "PARTIAL_FAKEDATA"
FAKEDATA_FULL = "FULL_FAKEDATA"
FAKEDATA_CENSORED = "CENSORED_NO_USABLE_BARS"
FAKEDATA_BLOCKED = (FAKEDATA_PARTIAL, FAKEDATA_FULL, FAKEDATA_CENSORED)

_REQUIRED_COLUMNS = ("rule_id", "ticker", "trade_date", "signal_fires")


@dataclass(frozen=True)
class CooldownConfig:
    """Config-driven cooldown parameters (no magic numbers in gate logic)."""
    base_cooldown: int = 10
    min_days: int = 5
    vol_mult_min: float = 0.5
    vol_mult_max: float = 2.0
    allow_catalyst_reset: bool = False

    def __post_init__(self) -> None:
        if self.base_cooldown < 0:
            raise ValueError("base_cooldown must be >= 0")
        if self.min_days < 0:
            raise ValueError("min_days must be >= 0")
        if not (0.0 < self.vol_mult_min <= self.vol_mult_max):
            raise ValueError("vol_mult_min and vol_mult_max must satisfy 0 < min <= max")


@dataclass(frozen=True)
class GateConfig:
    """Config-driven Stage 3 gate thresholds."""
    min_effective_count: int = 30
    max_trials_for_accept: int = 20
    min_oos_expectancy: float = 0.0
    min_val_test_retention: float = 0.50
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if self.min_effective_count < 0:
            raise ValueError("min_effective_count must be >= 0")
        if self.max_trials_for_accept < 0:
            raise ValueError("max_trials_for_accept must be >= 0")
        if self.eps < 0:
            raise ValueError("eps must be >= 0")


# ------------------------------------------------------------ input hygiene ---

def _copy_checked(DF: pd.DataFrame) -> pd.DataFrame:
    """Validate keys, enforce uniqueness, sort deterministically, return a deep copy."""
    if not isinstance(DF, pd.DataFrame):
        raise TypeError("input must be a pandas DataFrame")
    Missing = [C for C in _REQUIRED_COLUMNS if C not in DF.columns]
    if Missing:
        raise ValueError(f"missing required columns: {Missing}")
    Out = DF.copy(deep=True)
    Out["trade_date"] = pd.to_datetime(Out["trade_date"], errors="raise")
    Out["signal_fires"] = Out["signal_fires"].fillna(False).astype(bool)
    Keys = ["rule_id", "ticker", "trade_date"]
    Dup = Out.duplicated(subset=Keys, keep=False)
    if bool(Dup.any()):
        Sample = Out.loc[Dup, Keys].sort_values(Keys).head(5).to_dict("records")
        raise ValueError(f"duplicate (rule_id, ticker, trade_date) keys: {Sample}")
    Out = Out.sort_values(Keys, kind="mergesort").reset_index(drop=True)
    return Out


def _iso_day(Value: Any) -> str | None:
    if Value is None or (isinstance(Value, float) and math.isnan(Value)) or pd.isna(Value):
        return None
    return pd.Timestamp(Value).date().isoformat()


# ------------------------------------------------------------ splits / td_idx --

def assign_per_rule_splits(
    DF: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> pd.DataFrame:
    """Add td_idx and per-rule chronological 70/15/15 split labels.

    Per rule, rows are ranked by (trade_date, ticker) and split by row count:
      split = train  if rank < int(n * 0.70)
              val    if rank < int(n * 0.85)
              test   otherwise
    where n is the number of rows for that rule.

    Returns a deep copy with columns td_idx (int64), split (str) and
    attrs["split_bounds"] = {rule_id: {history_start, history_end,
    train_start, train_end, val_start, val_end, test_start, test_end}}.
    The bounds are ISO date strings (or None when a split has no rows).
    """
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1)")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be < 1")

    Out = _copy_checked(DF)
    Out["td_idx"] = Out.groupby(["rule_id", "ticker"], sort=False).cumcount().astype(np.int64)

    Split = np.empty(len(Out), dtype=object)
    Bounds: dict[str, dict[str, str | None]] = {}
    for Rule, Group in Out.groupby("rule_id", sort=True):
        Ranked = Group.sort_values(["trade_date", "ticker"], kind="mergesort")
        Idx = Ranked.index.to_numpy()
        N = len(Ranked)
        TrainEnd = int(N * train_frac)
        ValEnd = int(N * (train_frac + val_frac))
        Labels = np.where(np.arange(N) < TrainEnd, TRAIN,
                          np.where(np.arange(N) < ValEnd, VAL, TEST))
        Split[Out.index.get_indexer(Idx)] = Labels

        Row = Out.loc[Idx].copy()
        Row["split"] = Labels
        Bounds[str(Rule)] = {
            "history_start": _iso_day(Row["trade_date"].min()),
            "history_end": _iso_day(Row["trade_date"].max()),
            "train_start": _iso_day(Row.loc[Row["split"] == TRAIN, "trade_date"].min()) if (Row["split"] == TRAIN).any() else None,
            "train_end": _iso_day(Row.loc[Row["split"] == TRAIN, "trade_date"].max()) if (Row["split"] == TRAIN).any() else None,
            "val_start": _iso_day(Row.loc[Row["split"] == VAL, "trade_date"].min()) if (Row["split"] == VAL).any() else None,
            "val_end": _iso_day(Row.loc[Row["split"] == VAL, "trade_date"].max()) if (Row["split"] == VAL).any() else None,
            "test_start": _iso_day(Row.loc[Row["split"] == TEST, "trade_date"].min()) if (Row["split"] == TEST).any() else None,
            "test_end": _iso_day(Row.loc[Row["split"] == TEST, "trade_date"].max()) if (Row["split"] == TEST).any() else None,
        }

    Out["split"] = Split
    Out.attrs["split_bounds"] = Bounds
    return Out


def get_split_bounds(DF: pd.DataFrame) -> dict[str, dict[str, str | None]]:
    """Return a copy of split bounds stored by assign_per_rule_splits()."""
    Bounds = DF.attrs.get("split_bounds")
    if not isinstance(Bounds, dict):
        raise ValueError("split_bounds not found; run assign_per_rule_splits() first")
    return json.loads(json.dumps(Bounds))


# ------------------------------------------------------------ cooldown -------

def _vol_multiplier(Raw: Any, Cfg: CooldownConfig) -> float:
    """Trailing volatility multiplier with fallback 1.0, clamped to config bounds."""
    try:
        Val = float(Raw)
    except (TypeError, ValueError):
        Val = 1.0
    if not math.isfinite(Val):
        Val = 1.0
    return float(min(Cfg.vol_mult_max, max(Cfg.vol_mult_min, Val)))


def required_gap_for(VolRatio: Any, Cfg: CooldownConfig | None = None) -> int:
    """required_gap = max(min_days, round(base_cooldown * clamped vol_ratio))."""
    Cfg = Cfg or CooldownConfig()
    Mult = _vol_multiplier(VolRatio, Cfg)
    return int(max(int(Cfg.min_days), int(round(Cfg.base_cooldown * Mult))))


def _truthy(Row: pd.Series, Name: str) -> bool:
    if Name not in Row.index:
        return False
    V = Row[Name]
    if V is None or (isinstance(V, float) and math.isnan(V)) or pd.isna(V):
        return False
    return bool(V)


def _horizon_of(Row: pd.Series) -> int | None:
    if "horizon_h" not in Row.index:
        return None
    V = Row["horizon_h"]
    if V is None or (isinstance(V, float) and math.isnan(V)) or pd.isna(V):
        return None
    try:
        H = int(V)
    except (TypeError, ValueError):
        return None
    return H if H > 0 else None


def apply_state_exit_cooldown(
    DF: pd.DataFrame,
    Config: CooldownConfig | None = None,
) -> pd.DataFrame:
    """Run the D4.12 cooldown state engine and return a deep copy with audit columns.

    Input needs rule_id, ticker, trade_date and signal_fires. If split/td_idx
    are absent, assign_per_rule_splits() is called first. Optional columns:
    condition_exited, vol_ratio, catalyst_reset, horizon_h.

    Added columns:
      counted_independent (bool)
      suppress_reason (object: one of SUPPRESS_REASONS or None)
      cooldown_state (object: ARMED / ACTIVE / COOLING)
      required_gap (int64)
    """
    Cfg = Config or CooldownConfig()
    Out = DF.copy(deep=True) if "split" in DF.columns and "td_idx" in DF.columns else assign_per_rule_splits(DF)
    # Re-check keys/order even when split/td_idx already exist.
    Out = _copy_checked(Out)
    if "split" not in Out.columns:
        Out = assign_per_rule_splits(Out)
        Out = _copy_checked(Out)
    if "td_idx" not in Out.columns:
        Out["td_idx"] = Out.groupby(["rule_id", "ticker"], sort=False).cumcount().astype(np.int64)

    N = len(Out)
    Counted = np.zeros(N, dtype=bool)
    Reason = np.array([None] * N, dtype=object)
    StateOut = np.empty(N, dtype=object)
    GapOut = np.zeros(N, dtype=np.int64)

    for (Rule, Ticker), Group in Out.groupby(["rule_id", "ticker"], sort=False):
        Idx = Group.index.to_numpy()
        # Rows are sorted by trade_date because _copy_checked sorts by keys.
        State = ARMED
        PrevSplit: str | None = None
        CooldownStart: int | None = None
        CooldownGap: int = 0
        SplitEnd = {
            str(S): int(Group.loc[Group["split"] == S, "td_idx"].max())
            for S in SPLITS if (Group["split"] == S).any()
        }
        for Pos in Idx:
            Row = Out.loc[Pos]
            TD = int(Row["td_idx"])
            Split = str(Row["split"])
            Fires = bool(Row["signal_fires"])
            Gap = required_gap_for(Row["vol_ratio"] if "vol_ratio" in Row.index else 1.0, Cfg)
            GapOut[Pos] = Gap

            # Step 1: split-boundary reset.
            if Split != PrevSplit:
                State = ARMED
                CooldownStart = None
                CooldownGap = 0
                PrevSplit = Split

            # Step 2: optional catalyst reset.
            if Cfg.allow_catalyst_reset and _truthy(Row, "catalyst_reset"):
                State = ARMED
                CooldownStart = None
                CooldownGap = 0

            # Step 3: cooldown state transitions.
            if State == COOLING and CooldownStart is not None and (TD - CooldownStart) >= CooldownGap:
                State = ARMED
                CooldownStart = None
                CooldownGap = 0
            if State == ACTIVE and _truthy(Row, "condition_exited"):
                State = COOLING
                CooldownStart = TD
                CooldownGap = Gap
            Count = False
            Why: str | None = None
            if Fires:
                if State == ARMED:
                    Count = True
                    State = ACTIVE
                elif State == ACTIVE:
                    Count = False
                    Why = ACTIVE_STATE
                else:  # COOLING
                    Count = False
                    Why = COOLING_VOL

            # Step 4: horizon boundary purge (never drops the trigger row).
            if Fires:
                H = _horizon_of(Row)
                End = SplitEnd.get(Split)
                if H is not None and End is not None and TD + H > End:
                    Count = False
                    Why = PURGED_BOUNDARY

            # Step 5: record audit columns.
            Counted[Pos] = Count
            Reason[Pos] = Why
            StateOut[Pos] = State

    Out["counted_independent"] = Counted
    Out["suppress_reason"] = pd.Series(list(Reason), index=Out.index, dtype=object)
    Out["cooldown_state"] = pd.Series(list(StateOut), index=Out.index, dtype=object)
    Out["required_gap"] = GapOut.astype(np.int64)
    # Keep attrs from the split assignment when available.
    if "split_bounds" not in Out.attrs and "split_bounds" in DF.attrs:
        Out.attrs["split_bounds"] = json.loads(json.dumps(DF.attrs["split_bounds"]))
    return Out


# ------------------------------------------------------------ clustering -----

def _json_safe(Value: Any) -> Any:
    if Value is None:
        return None
    if isinstance(Value, (bool, str, int)):
        return Value
    if isinstance(Value, float):
        return Value if math.isfinite(Value) else None
    if isinstance(Value, (np.bool_,)):
        return bool(Value)
    if isinstance(Value, (np.integer,)):
        return int(Value)
    if isinstance(Value, (np.floating,)):
        F = float(Value)
        return F if math.isfinite(F) else None
    if isinstance(Value, dict):
        return {str(K): _json_safe(V) for K, V in Value.items()}
    if isinstance(Value, (list, tuple)):
        return [_json_safe(V) for V in Value]
    if dataclasses.is_dataclass(Value):
        return _json_safe(asdict(Value))
    return str(Value)


def compute_cluster_counts(
    DF: pd.DataFrame,
    trials_count: int = 1,
    selection_source: str = "unknown",
    decay: float = 1.0,
    score: float | None = None,
    max_trials_for_accept: int = GateConfig().max_trials_for_accept,
) -> dict[str, Any]:
    """Count raw triggers, post-cooldown events and cross-sectional effective events.

    raw_count             number of signal_fires == True rows
    post_cooldown_count   number of counted_independent == True rows
    effective_count       nunique(trade_date) among counted_independent rows
    trials_count          number of trials tested for this rule
    selection_source      where the rule was selected (free text)
    decay                 per-extra-trial score decay factor (1.0 = no decay)
    adjusted_score        score * decay ** max(0, trials_count - 1), or None
    high_trial            True when trials_count > max_trials_for_accept
    """
    if not isinstance(DF, pd.DataFrame):
        raise TypeError("input must be a pandas DataFrame")
    if "signal_fires" in DF.columns:
        Fires = DF["signal_fires"].fillna(False).astype(bool)
    elif "counted_independent" in DF.columns:
        Fires = DF["counted_independent"].fillna(False).astype(bool)
    else:
        raise ValueError("DataFrame needs signal_fires or counted_independent")
    if "counted_independent" in DF.columns:
        Counted = DF["counted_independent"].fillna(False).astype(bool)
    else:
        Counted = Fires
    # Non-CLEAN FAKEDATA rows never contribute to promoted cluster counts.
    FakeBlocked = pd.Series(False, index=DF.index)
    if "fakedata_tag" in DF.columns:
        FakeBlocked = DF["fakedata_tag"].astype(str).isin(FAKEDATA_BLOCKED)
    Promotable = Counted & ~FakeBlocked
    Raw = int(Fires.sum())
    Post = int(Promotable.sum())
    FakeExcluded = int((Counted & FakeBlocked).sum())
    if "trade_date" in DF.columns:
        Dates = pd.to_datetime(DF.loc[Promotable, "trade_date"], errors="coerce")
        Effective = int(Dates.dropna().nunique())
    else:
        Effective = 0
    T = int(trials_count)
    D = float(decay)
    if T < 0:
        raise ValueError("trials_count must be >= 0")
    if not (D > 0.0):
        raise ValueError("decay must be > 0")
    Adjusted = None if score is None else float(score) * (D ** max(0, T - 1))
    return {
        "raw_count": Raw,
        "post_cooldown_count": Post,
        "effective_count": Effective,
        "fakedata_excluded_count": FakeExcluded,
        "trials_count": T,
        "selection_source": str(selection_source),
        "decay": D,
        "adjusted_score": None if Adjusted is None or not math.isfinite(Adjusted) else float(Adjusted),
        "high_trial": bool(T > int(max_trials_for_accept)),
    }


# ------------------------------------------------------------ Stage 3 gate ---

def compute_config_hash(Config: Any) -> str:
    """Stable SHA-256 hash of a config dataclass, dict or object."""
    if dataclasses.is_dataclass(Config):
        Payload = asdict(Config)
    elif isinstance(Config, dict):
        Payload = Config
    elif hasattr(Config, "__dict__"):
        Payload = vars(Config)
    else:
        Payload = Config
    Blob = json.dumps(_json_safe(Payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(Blob.encode("utf-8")).hexdigest()


def evaluate_stage3_gate(
    Metrics: dict[str, Any] | None = None,
    Config: GateConfig | None = None,
    **Extra: Any,
) -> dict[str, Any]:
    """Apply the Stage 3 gate with strict verdict precedence.

    Precedence: Unverified -> Reject -> Provisional -> Accept.

    Required metrics (dict keys or keyword arguments):
      effective_count      cross-sectional effective event count
      trials_count         number of trials tested for the rule
      oos_expectancy       out-of-sample expectancy
      val_test_retention   validation-to-test retention ratio

    Rules:
      Unverified  effective_count < min_effective_count, missing/invalid
                  trials_count or missing/non-finite expectancy or retention
      Reject      oos_expectancy <= min_oos_expectancy + eps, or
                  val_test_retention < min_val_test_retention - eps
      Provisional trials_count > max_trials_for_accept (high-trial cap)
      Accept      all checks pass

    Returns a JSON-safe audit payload with schema, config, config_hash,
    verdict, reasons and checks.
    """
    Cfg = Config or GateConfig()
    M: dict[str, Any] = {}
    if Metrics:
        M.update(Metrics)
    M.update(Extra)

    def _num(Name: str) -> float | None:
        V = M.get(Name)
        if V is None:
            return None
        try:
            F = float(V)
        except (TypeError, ValueError):
            return None
        return F if math.isfinite(F) else None

    Eff = _num("effective_count")
    Trials = _num("trials_count")
    Oos = _num("oos_expectancy")
    Ret = _num("val_test_retention")
    Reasons: list[str] = []
    Verdict: str

    def _fakedata_blocked() -> bool:
        Tags = M.get("fakedata_tag", M.get("fakedata_tags"))
        if Tags is not None:
            if isinstance(Tags, (str, bytes)):
                Tags = [Tags]
            try:
                if any(str(T) in FAKEDATA_BLOCKED for T in Tags):
                    return True
            except TypeError:
                pass
        for Key in ("partial_fakedata_count", "full_fakedata_count", "fakedata_blocked_count"):
            try:
                if float(M.get(Key) or 0) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        return bool(M.get("fakedata_not_clean"))

    FakeBlocked = _fakedata_blocked()

    if Eff is None or Eff < float(Cfg.min_effective_count):
        Verdict = UNVERIFIED
        Reasons.append("insufficient_effective_count" if Eff is not None else "missing_effective_count")
    elif Trials is None or Trials < 1:
        Verdict = UNVERIFIED
        Reasons.append("missing_trials_count" if Trials is None else "no_trials")
    elif Oos is None:
        Verdict = UNVERIFIED
        Reasons.append("missing_oos_expectancy")
    elif Ret is None:
        Verdict = UNVERIFIED
        Reasons.append("missing_val_test_retention")
    elif Oos <= float(Cfg.min_oos_expectancy) + float(Cfg.eps):
        Verdict = REJECT
        Reasons.append("oos_expectancy_below_min")
        if Ret < float(Cfg.min_val_test_retention) - float(Cfg.eps):
            Reasons.append("val_test_retention_below_min")
    elif Ret < float(Cfg.min_val_test_retention) - float(Cfg.eps):
        Verdict = REJECT
        Reasons.append("val_test_retention_below_min")
    elif FakeBlocked:
        Verdict = PROVISIONAL
        Reasons.append("fakedata_not_accept_eligible")
    elif Trials > float(Cfg.max_trials_for_accept):
        Verdict = PROVISIONAL
        Reasons.append("high_trials_cap")
    else:
        Verdict = ACCEPT
        Reasons.append("all_checks_passed")

    Checks = {
        "effective_count_ok": bool(Eff is not None and Eff >= float(Cfg.min_effective_count)),
        "trials_present": bool(Trials is not None and Trials >= 1),
        "oos_expectancy_ok": bool(Oos is not None and Oos > float(Cfg.min_oos_expectancy) + float(Cfg.eps)),
        "val_test_retention_ok": bool(Ret is not None and Ret >= float(Cfg.min_val_test_retention) - float(Cfg.eps)),
        "within_trial_cap": bool(Trials is not None and Trials <= float(Cfg.max_trials_for_accept)),
        "fakedata_clean": bool(not FakeBlocked),
    }
    MetricsOut = {
        "effective_count": Eff if Eff is not None else M.get("effective_count"),
        "trials_count": Trials if Trials is not None else M.get("trials_count"),
        "oos_expectancy": Oos if Oos is not None else M.get("oos_expectancy"),
        "val_test_retention": Ret if Ret is not None else M.get("val_test_retention"),
    }
    if "raw_count" in M:
        MetricsOut["raw_count"] = M.get("raw_count")
    if "post_cooldown_count" in M:
        MetricsOut["post_cooldown_count"] = M.get("post_cooldown_count")

    Payload: dict[str, Any] = {
        "schema": AUDIT_SCHEMA,
        "verdict": Verdict,
        "reasons": Reasons,
        "config": asdict(Cfg),
        "config_hash": compute_config_hash(Cfg),
        "checks": Checks,
        "metrics": _json_safe(MetricsOut),
    }
    for Key in ("rule_id", "selection_source", "decay", "adjusted_score"):
        if Key in M:
            Payload[Key] = _json_safe(M[Key])
    return Payload
