"""Synthetic D4.12 fixtures for v2_eval: splits, cooldown, clusters, Stage 3 gate."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from v2 import v2_eval as ve


def _dates(Count: int, Start: dt.date = dt.date(2020, 1, 1)) -> list[dt.date]:
    Out, D = [], Start
    while len(Out) < Count:
        if D.weekday() < 5:
            Out.append(D)
        D += dt.timedelta(days=1)
    return Out


def _rows(Rule: str = "R1", Ticker: str = "T1", Count: int = 12) -> pd.DataFrame:
    return pd.DataFrame({
        "rule_id": [Rule] * Count,
        "ticker": [Ticker] * Count,
        "trade_date": _dates(Count),
        "signal_fires": [False] * Count,
        "condition_exited": [False] * Count,
        "vol_ratio": [1.0] * Count,
    })


# -------------------------------------------------------------- fixture 1 ---

def test_fixture1_flicker_inside_active_state():
    DF = _rows(Count=12)
    DF.loc[0, "signal_fires"] = True
    DF.loc[1, "signal_fires"] = True
    DF.loc[2, "signal_fires"] = True
    DF.loc[3, "condition_exited"] = True
    DF.loc[4, "signal_fires"] = True
    Out = ve.apply_state_exit_cooldown(DF)
    # Day 0 counts and activates the state.
    assert bool(Out.loc[0, "counted_independent"]) is True
    assert Out.loc[0, "suppress_reason"] is None
    assert Out.loc[0, "cooldown_state"] == ve.ACTIVE
    # Days 1-2 flicker inside ACTIVE: kept, but suppressed with active_state.
    for I in (1, 2):
        assert bool(Out.loc[I, "counted_independent"]) is False
        assert Out.loc[I, "suppress_reason"] == ve.ACTIVE_STATE
        assert Out.loc[I, "cooldown_state"] == ve.ACTIVE
    # Exit moves to COOLING; a fire on the exit bar is cooling_vol.
    assert Out.loc[3, "cooldown_state"] == ve.COOLING
    assert Out.loc[3, "suppress_reason"] is None
    assert bool(Out.loc[3, "counted_independent"]) is False
    assert Out.loc[4, "cooldown_state"] == ve.COOLING
    assert Out.loc[4, "suppress_reason"] == ve.COOLING_VOL
    assert bool(Out.loc[4, "counted_independent"]) is False
    # No trigger row was dropped; every input row is still present.
    assert len(Out) == len(DF)


def test_cooldown_cools_down_then_rearms_after_gap():
    DF = _rows(Count=15)
    DF.loc[0, "signal_fires"] = True          # counted, ACTIVE
    DF.loc[1, "condition_exited"] = True      # COOLING from td=1, gap=10
    DF.loc[1, "signal_fires"] = True          # suppressed cooling_vol
    DF.loc[11, "signal_fires"] = True         # td 11 - 1 = 10 -> ARMED, counts
    Out = ve.apply_state_exit_cooldown(DF)
    assert Out.loc[1, "suppress_reason"] == ve.COOLING_VOL
    assert bool(Out.loc[11, "counted_independent"]) is True
    assert Out.loc[11, "cooldown_state"] == ve.ACTIVE


# -------------------------------------------------------------- fixture 2 ---

def test_fixture2_vol_ratio_clamp_nan_inf():
    Cfg = ve.CooldownConfig()
    assert ve.required_gap_for(0.1, Cfg) == 5       # clamp to 0.5 -> 10 * 0.5 = 5
    assert ve.required_gap_for(5.0, Cfg) == 20      # clamp to 2.0 -> 10 * 2.0 = 20
    assert ve.required_gap_for(float("nan"), Cfg) == 10
    assert ve.required_gap_for(float("inf"), Cfg) == 10
    assert ve.required_gap_for(float("-inf"), Cfg) == 10
    assert ve.required_gap_for(None, Cfg) == 10

    Rows = []
    for Ticker, Vol in zip(("A", "B", "C", "D"), (0.1, 5.0, float("nan"), float("inf"))):
        Rows.append({
            "rule_id": "R", "ticker": Ticker, "trade_date": _dates(1)[0],
            "signal_fires": True, "condition_exited": False, "vol_ratio": Vol,
        })
    Out = ve.apply_state_exit_cooldown(pd.DataFrame(Rows))
    assert list(Out["required_gap"]) == [5, 20, 10, 10]
    assert all(Out["counted_independent"])


# -------------------------------------------------------------- fixture 3 ---

def test_fixture3_split_boundary_reset_and_horizon_purge():
    DF = _rows(Count=20)
    # n = 20: train = int(20*0.70) = 14 rows (0..13), val = int(20*0.85) = 17 (14..16), test (17..19).
    DF.loc[13, "signal_fires"] = True            # last train row: counts, ACTIVE
    DF.loc[14, "signal_fires"] = True            # first val row: boundary reset -> counts
    DF.loc[15, "condition_exited"] = True        # COOLING
    DF.loc[18, "signal_fires"] = True            # test row, horizon 2 exceeds split end (19)
    DF.loc[18, "horizon_h"] = 2
    Out = ve.apply_state_exit_cooldown(DF)
    assert list(Out["split"].iloc[13:15]) == [ve.TRAIN, ve.VAL]
    assert bool(Out.loc[13, "counted_independent"]) is True
    assert bool(Out.loc[14, "counted_independent"]) is True
    assert Out.loc[13, "cooldown_state"] == ve.ACTIVE
    assert Out.loc[14, "cooldown_state"] == ve.ACTIVE
    # Horizon purge overrides the cooling reason and keeps the trigger row.
    assert bool(Out.loc[18, "counted_independent"]) is False
    assert Out.loc[18, "suppress_reason"] == ve.PURGED_BOUNDARY
    assert bool(Out.loc[18, "signal_fires"]) is True

    Bounds = ve.get_split_bounds(Out)
    Rule = Bounds["R1"]
    for Key in ("history_start", "history_end", "train_start", "train_end",
                "val_start", "val_end", "test_start", "test_end"):
        assert Key in Rule, Key
    assert Rule["train_start"] == "2020-01-01"
    assert Rule["test_end"] == str(_dates(20)[-1].isoformat())


def test_catalyst_reset_only_when_enabled():
    DF = _rows(Count=10)
    DF.loc[0, "signal_fires"] = True
    DF.loc[2, "signal_fires"] = True
    DF.loc[2, "catalyst_reset"] = True
    Off = ve.apply_state_exit_cooldown(DF, ve.CooldownConfig(allow_catalyst_reset=False))
    On = ve.apply_state_exit_cooldown(DF, ve.CooldownConfig(allow_catalyst_reset=True))
    assert Off.loc[2, "suppress_reason"] == ve.ACTIVE_STATE
    assert bool(On.loc[2, "counted_independent"]) is True
    assert On.loc[2, "suppress_reason"] is None


# -------------------------------------------------------------- fixture 4 ---

def test_fixture4_outcome_blind_invariance_and_pure_copy():
    DF = _rows(Count=12)
    DF.loc[0, "signal_fires"] = True
    DF.loc[1, "signal_fires"] = True
    DF.loc[3, "condition_exited"] = True
    DF["net_ret"] = np.linspace(-0.1, 0.2, len(DF))
    DF["hit_rate"] = np.linspace(0.0, 1.0, len(DF))
    Before = DF.copy(deep=True)
    A = ve.apply_state_exit_cooldown(DF)
    assert DF.equals(Before)                     # input is not mutated
    Changed = DF.copy(deep=True)
    Changed["net_ret"] = -Changed["net_ret"] * 99.0
    Changed["hit_rate"] = 1.0 - Changed["hit_rate"]
    B = ve.apply_state_exit_cooldown(Changed)
    Cols = ["counted_independent", "suppress_reason", "cooldown_state", "required_gap"]
    pd.testing.assert_frame_equal(A[Cols], B[Cols])
    # Outcome columns can even be removed without changing the audit columns.
    C = ve.apply_state_exit_cooldown(DF.drop(columns=["net_ret", "hit_rate"]))
    pd.testing.assert_frame_equal(A[Cols], C[Cols])
    # Every raw trigger is retained.
    assert int(A["signal_fires"].sum()) == int(DF["signal_fires"].sum())


# -------------------------------------------------------------- fixture 5 ---

def test_fixture5_twenty_ticker_cross_sectional_sweep():
    Dates = _dates(30)
    Rows = []
    for I in range(20):
        for D in Dates:
            Rows.append({
                "rule_id": "R", "ticker": f"T{I:02d}", "trade_date": D,
                "signal_fires": False, "condition_exited": False, "vol_ratio": 1.0,
            })
    DF = pd.DataFrame(Rows)
    FireDay = {I: Dates[I // 2] for I in range(20)}   # 2 tickers per date, 10 dates
    Mask = [Row["trade_date"] == FireDay[int(Row["ticker"][1:])] for Row in DF.to_dict("records")]
    DF.loc[Mask, "signal_fires"] = True
    Out = ve.apply_state_exit_cooldown(DF)
    Counts = ve.compute_cluster_counts(Out, trials_count=3, selection_source="eval",
                                       decay=0.9, score=10.0)
    assert Counts["raw_count"] == 20
    assert Counts["post_cooldown_count"] == 20
    assert Counts["effective_count"] == 10             # nunique(trade_date), not row count
    assert Counts["trials_count"] == 3
    assert Counts["selection_source"] == "eval"
    assert Counts["high_trial"] is False
    assert Counts["adjusted_score"] == pytest.approx(10.0 * 0.9 ** 2)
    # raw_count uses all signal_fires rows even when cooldown suppresses some.
    Suppressed = Out.copy(deep=True)
    Suppressed.loc[Suppressed["ticker"] == "T00", "counted_independent"] = False
    C2 = ve.compute_cluster_counts(Suppressed)
    assert C2["raw_count"] == 20 and C2["post_cooldown_count"] == 19


# -------------------------------------------------------------- fixture 6 ---

def test_fixture6_high_trial_provisional_cap_and_precedence():
    Good = {"effective_count": 30, "trials_count": 20, "oos_expectancy": 0.05, "val_test_retention": 0.50}
    R = ve.evaluate_stage3_gate(Good)
    assert R["verdict"] == ve.ACCEPT and R["schema"] == ve.AUDIT_SCHEMA
    # High-trial cap: Provisional, never Accept.
    High = dict(Good, trials_count=21)
    assert ve.evaluate_stage3_gate(High)["verdict"] == ve.PROVISIONAL
    assert ve.evaluate_stage3_gate(High)["reasons"] == ["high_trials_cap"]
    # Precedence: Unverified beats Reject and Provisional.
    assert ve.evaluate_stage3_gate(dict(High, effective_count=29))["verdict"] == ve.UNVERIFIED
    assert ve.evaluate_stage3_gate(dict(High, oos_expectancy=0.0))["verdict"] == ve.REJECT
    assert ve.evaluate_stage3_gate(dict(Good, val_test_retention=0.49))["verdict"] == ve.REJECT
    assert ve.evaluate_stage3_gate(dict(Good, oos_expectancy=None))["verdict"] == ve.UNVERIFIED
    # Full audit payload is strict JSON-safe.
    Payload = ve.evaluate_stage3_gate(dict(Good, rule_id="R1", raw_count=50, post_cooldown_count=40))
    Text = json.dumps(Payload)
    assert "config_hash" in json.loads(Text) and Payload["rule_id"] == "R1"
    # Config hash is stable and changes when the config changes.
    H1 = ve.compute_config_hash(ve.GateConfig())
    H2 = ve.compute_config_hash(ve.GateConfig())
    H3 = ve.compute_config_hash(ve.GateConfig(min_effective_count=31))
    assert H1 == H2 and H1 != H3 and len(H1) == 64
    assert ve.compute_config_hash({"b": 2, "a": 1}) == ve.compute_config_hash({"a": 1, "b": 2})


# -------------------------------------------------------------- fixture 7 ---

def test_fixture7_duplicate_key_raises_value_error():
    DF = _rows(Count=4)
    Dup = pd.concat([DF, DF.iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        ve.assign_per_rule_splits(Dup)
    with pytest.raises(ValueError, match="duplicate"):
        ve.apply_state_exit_cooldown(Dup)
    # Same date is valid for different tickers or different rules.
    Other = DF.iloc[[0]].copy()
    Other["ticker"] = "T2"
    Third = DF.iloc[[0]].copy()
    Third["rule_id"] = "R2"
    Ok = pd.concat([DF, Other, Third], ignore_index=True)
    Out = ve.apply_state_exit_cooldown(Ok)
    assert len(Out) == len(Ok)


def test_deterministic_sort_and_td_idx_per_rule_ticker():
    DF = pd.DataFrame({
        "rule_id": ["R2", "R1", "R1", "R1"],
        "ticker": ["T1", "T2", "T1", "T1"],
        "trade_date": ["2020-01-03", "2020-01-03", "2020-01-02", "2020-01-01"],
        "signal_fires": [True, False, False, True],
    })
    Out = ve.assign_per_rule_splits(DF)
    Keys = list(zip(Out["rule_id"], Out["ticker"], Out["trade_date"].dt.date.astype(str)))
    assert Keys == sorted(Keys)
    R1T1 = Out[(Out["rule_id"] == "R1") & (Out["ticker"] == "T1")]
    assert list(R1T1["td_idx"]) == [0, 1]
    assert list(R1T1["trade_date"].dt.date.astype(str)) == ["2020-01-01", "2020-01-02"]
