"""scan_test_purpose.py: complete, unique purpose coverage of the 106 registry tests."""
from collections import Counter

import pytest

import scan_test_purpose as purposes
import scan_tests as st


def test_catalogue_covers_every_registry_id_exactly_once():
    rows = purposes.annotated_registry()
    assert len(rows) == len(st.REGISTRY) == 106
    assert [r["ID"] for r in rows] == [t["ID"] for t in st.REGISTRY]
    counts = Counter(r["purpose"] for r in rows)
    assert counts == {"RECOVERY": 48, "FAILURE_RISK": 28, "CONTEXT": 7, "MIXED": 23}
    assert all(r["rationale"] and r["high_value"] for r in rows)


def test_catalogue_does_not_change_registry_role_or_direction():
    rows = purposes.annotated_registry()
    scored = {t["ID"]: t for t in st.REGISTRY}
    for r in rows:
        assert r["Role"] == scored[r["ID"]]["Role"]
        assert r["Direction"] == scored[r["ID"]]["Direction"]
    info = [r["ID"] for r in rows if r["Role"] == "Info"]
    assert info == ["Beta_252", "O3_Bench_Trend", "O4_Bench_Vol", "U3_Round_Number_Dist",
                    "W1_Bench_Vol_Percentile", "AC12b_Round_Trip_Cost", "Z3_Median_Traded_Value"]
    former = {"M7_Bounce_Failure_Freq", "M15_Rebound_Giveback", "N12_False_Breakout_Freq",
              "AE10_Downside_Tail_Freq", "AC12_Cost_Share"}
    assert all(scored[i]["Role"] == "Penalty" for i in former)
    assert {purposes.purpose_of(i) for i in former} == {"FAILURE_RISK"}


def test_unknown_or_unclassified_registry_id_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="unclassified registry IDs: Not_A_Real_Test"):
        purposes.validate(st.REGISTRY + [{"ID": "Not_A_Real_Test"}])
    purposes.validate(st.REGISTRY)
    with pytest.raises(ValueError, match="not in the registry: Mom_20"):
        purposes.validate([t for t in st.REGISTRY if t["ID"] != "Mom_20"])
    with pytest.raises(ValueError, match="duplicate"):
        purposes.validate(st.REGISTRY + [st.REGISTRY[0]])
