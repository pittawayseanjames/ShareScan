"""Synthetic tests for tn_sensitivity: DB gate, slicing and kill gate."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

import tn_sensitivity as sens
from tn_arena import Arena, TickerSeries


def _arena() -> Arena:
    Days = []
    D = dt.date(1995, 1, 2)
    while len(Days) < 40:
        if D.weekday() < 5:
            Days.append(D.toordinal())
        D += dt.timedelta(days=1)
    Arr = np.array(Days, dtype=np.int64)
    S = TickerSeries(
        ticker="T1", venue="US", currency="USD", day=Arr,
        open=np.ones(40), high=np.ones(40), low=np.ones(40), close=np.ones(40),
        volume=np.ones(40), usable=np.ones(40, dtype=bool),
        quarantine=np.zeros(40, dtype=bool), pre_validation=np.zeros(40, dtype=bool),
        right_censored=np.zeros(40, dtype=bool), era=np.full(40, 1990, dtype=np.int64),
        codes=np.full(40, "", dtype=object),
    )
    return Arena(dates=Arr, tickers={"T1": S})


def test_missing_real_database_is_blocked_with_reason_code(tmp_path, capsys):
    Gate = sens.real_db_gate(tmp_path / "missing" / "datalayer.sqlite")
    assert Gate["status"] == "blocked"
    assert Gate["reason_code"] == sens.BLOCKED_REASON
    Code = sens.main(["--db", str(tmp_path / "missing.sqlite")])
    assert Code == 2
    Payload = json.loads(capsys.readouterr().out)
    assert Payload["sensitivity"]["status"] == "blocked"
    assert Payload["sensitivity"]["reason_code"] == "database_absent"


def test_main_legacy_db_warns_by_default_and_strict_fails(tmp_path, capsys):
    Legacy = tmp_path / "database" / "datalayer.sqlite"
    Legacy.parent.mkdir()
    Code = sens.main(["--db", str(Legacy), "--out-dir", str(tmp_path / "o"), "--summary-dir", str(tmp_path / "s")])
    Cap = capsys.readouterr()
    assert Code == 2
    assert "warning:" in Cap.err and "legacy database" in Cap.err and "read-only" in Cap.err
    assert not Legacy.exists()
    Code2 = sens.main(["--db", str(Legacy), "--strict-db", "--out-dir", str(tmp_path / "o"), "--summary-dir", str(tmp_path / "s")])
    Cap2 = capsys.readouterr()
    assert Code2 == 1
    assert "strict-db" in Cap2.err and "refusing legacy database path" in Cap2.err
    assert not (tmp_path / "o").exists() and not (tmp_path / "s").exists()
    with pytest.raises(ValueError, match="strict-db"):
        sens.run_sensitivity(Legacy, StrictDb=True)


def test_slice_arena_preserves_benchmark_and_skip_fields():
    A = _arena()
    A.benchmark_ticker = "ACWI"
    A.scan_skipped["ACWI"] = "quarantined"
    Sub = sens.slice_arena(A, StartYear=1995, EndYear=1995)
    assert Sub.benchmark_ticker == "ACWI"
    assert Sub.scan_skipped == {"ACWI": "quarantined"}


def test_real_db_gate_ready_does_not_create_database(tmp_path):
    Db = tmp_path / "datalayer.sqlite"
    assert sens.real_db_gate(Db)["status"] == "blocked"
    assert not Db.exists()
    Db.write_bytes(b"")
    assert sens.real_db_gate(Db)["status"] == "ready"


def test_slice_arena_filters_without_mutating_input():
    A = _arena()
    Before = A.dates.copy()
    Sub = sens.slice_arena(A, StartYear=2020)
    assert np.array_equal(A.dates, Before) and A.dates.size == 40
    # The synthetic dates are all in 1995, so a 2020 slice is empty.
    assert Sub.dates.size == 0 and not Sub.tickers
    Full = sens.slice_arena(A, StartYear=1995, EndYear=1995)
    assert Full.dates.size == 40 and len(Full.tickers["T1"]) == 40


def test_kill_gate_pass_and_fail_precedence():
    GoodSlices = {
        "full": {"effective_count": 40, "cost_adjusted_lift": 0.02, "plateau_agreement": 0.7,
                 "null_p": 0.04, "trials_count": 10},
        "post_2000": {"effective_count": 35, "cost_adjusted_lift": 0.01},
        "post_2010": {"effective_count": 30, "cost_adjusted_lift": 0.01},
    }
    R = sens.evaluate_kill_gate(GoodSlices)
    assert R["verdict"] == "pass" and R["reasons"] == ["all_checks_passed"]
    assert R["config_hash"] and len(R["config_hash"]) == 64
    # Too few positive slices.
    Bad = json.loads(json.dumps(GoodSlices))
    Bad["post_2000"]["cost_adjusted_lift"] = 0.0
    Bad["post_2010"]["cost_adjusted_lift"] = -0.01
    R2 = sens.evaluate_kill_gate(Bad)
    assert R2["verdict"] == "fail" and "too_few_positive_slices" in R2["reasons"]
    # Threshold failures are config-driven and all reported.
    Bad2 = {"full": {"effective_count": 10, "cost_adjusted_lift": 0.05,
                     "plateau_agreement": 0.1, "null_p": 0.9, "trials_count": 99}}
    R3 = sens.evaluate_kill_gate(Bad2)
    assert R3["verdict"] == "fail"
    for Code in ("slice_effective_count_gate_failed", "plateau_agreement_below_min",
                 "null_p_above_max", "high_trial_cap"):
        assert Code in R3["reasons"], Code
