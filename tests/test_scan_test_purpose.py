"""Offline checks for the V2 purpose catalogue (scan_test_purpose.py)."""
import pytest

import scan_test_purpose as purposes
import scan_tests as st


def test_catalogue_covers_all_106_registry_ids_once():
    ids = [T["ID"] for T in st.REGISTRY]
    assert len(ids) == 106
    assert sorted(purposes.CATALOGUE) == sorted(ids)
    assert purposes.validate() == {i: purposes.CATALOGUE[i] for i in ids}
    assert set(purposes.PURPOSES) == {"RECOVERY", "FAILURE_RISK", "CONTEXT", "MIXED"}


def test_every_entry_has_purpose_rationale_and_high_value():
    for Id, entry in purposes.CATALOGUE.items():
        assert len(entry) == 3, Id
        assert entry[0] in purposes.PURPOSES, Id
        assert entry[1] and entry[2], Id
        assert purposes.purpose_of(Id) == entry[0]
        assert purposes.rationale(Id) == entry[1]
        assert purposes.high_value(Id) == entry[2]


def test_unknown_id_is_rejected():
    with pytest.raises(KeyError):
        purposes.purpose_of("No_Such_Test")


def test_validate_rejects_missing_duplicate_and_unknown_ids():
    registry = [dict(T) for T in st.REGISTRY]
    with pytest.raises(ValueError, match="unclassified"):
        purposes.validate(registry[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        purposes.validate(registry + [registry[0]])
    with pytest.raises(ValueError, match="not in the registry"):
        small = registry[:2]
        purposes.validate(small)


def test_annotated_registry_keeps_role_and_direction_separate():
    rows = purposes.annotated_registry()
    assert len(rows) == 106
    for row, T in zip(rows, st.REGISTRY):
        assert row["ID"] == T["ID"]
        assert row["Role"] == T["Role"]
        assert row["Direction"] == T["Direction"]
        assert row["purpose"] == purposes.CATALOGUE[T["ID"]][0]
        assert row["Windows"] == dict(T["Windows"])
    info = {R["ID"] for R in rows if R["Role"] == "Info"}
    assert info == {"Beta_252", "O3_Bench_Trend", "O4_Bench_Vol", "U3_Round_Number_Dist",
                    "W1_Bench_Vol_Percentile", "AC12b_Round_Trip_Cost", "Z3_Median_Traded_Value"}
    assert all(R["purpose"] == "CONTEXT" for R in rows if R["Role"] == "Info")


def test_purpose_counts_and_cli(capsys):
    counts = {P: 0 for P in purposes.PURPOSES}
    for entry in purposes.CATALOGUE.values():
        counts[entry[0]] += 1
    assert counts == {"RECOVERY": 48, "FAILURE_RISK": 28, "CONTEXT": 7, "MIXED": 23}
    assert purposes.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "total=106" in out and "RECOVERY=48" in out and "FAILURE_RISK=28" in out
    assert purposes.main(["--show", "Mom_20"]) == 0
    assert "purpose: RECOVERY" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        purposes.main(["--show", "Nope"])


def test_ad1_ad8_ad11_are_data_quality_warnings():
    for Id in ("AD1_Max_Return_Z_60", "AD8_Zero_Volume_Share", "AD11_Zero_Return_Share"):
        assert purposes.purpose_of(Id) == "FAILURE_RISK"
        assert "data-quality" in purposes.rationale(Id).lower()
        assert "check the data" in purposes.high_value(Id).lower()
