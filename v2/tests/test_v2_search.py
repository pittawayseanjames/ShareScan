"""Synthetic tests for v2_search: bounds, ordering constraints, grid and Sobol generation."""
from __future__ import annotations

import pytest

import scan_tests as Legacy
from v2 import scan_test_purpose as stp
from v2 import v2_search as vs


def test_window_defaults_match_legacy_registry_exactly():
    LegacyMap = {T["ID"]: dict(T["Windows"]) for T in Legacy.REGISTRY}
    assert set(vs.WINDOW_DEFAULTS) == set(LegacyMap) == set(stp.ALL_IDS)
    for Ident, Windows in LegacyMap.items():
        assert vs.WINDOW_DEFAULTS[Ident] == Windows, Ident


def test_every_default_is_valid():
    for Ident in vs.WINDOW_DEFAULTS:
        Clean = vs.validate_params(Ident, vs.params_default(Ident))
        assert Clean == vs.WINDOW_DEFAULTS[Ident]


def test_unknown_test_id_is_refused():
    with pytest.raises(KeyError):
        vs.params_default("Nope")
    with pytest.raises(KeyError):
        vs.validate_params("Nope", {})


def test_unknown_window_is_refused():
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 20, "extra": 5})


def test_non_integer_window_is_refused():
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 20.5})
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": True})


def test_bounds_are_enforced():
    Lo, Hi = vs.bounds_for("n", 20)
    assert Lo == 5 and Hi == 80
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": Lo - 1})
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": Hi + 1})
    assert vs.validate_params("Mom_20", {"n": Lo}) == {"n": Lo}
    assert vs.validate_params("Mom_20", {"n": Hi}) == {"n": Hi}


def test_ordering_strict_and_non_strict():
    # short < mid < long
    with pytest.raises(ValueError):
        vs.validate_params("N7_Timeframe_Agreement", {"short": 60, "mid": 60, "long": 120})
    with pytest.raises(ValueError):
        vs.validate_params("N7_Timeframe_Agreement", {"short": 20, "mid": 140, "long": 120})
    assert vs.validate_params("N7_Timeframe_Agreement", {"short": 20, "mid": 60, "long": 120}) == {"short": 20, "mid": 60, "long": 120}
    # short < long
    with pytest.raises(ValueError):
        vs.validate_params("Vol_Ratio", {"short": 60, "long": 60})
    # n <= base (AD1_Max_Return_Z_60 defaults to n = base = 60)
    assert vs.validate_params("AD1_Max_Return_Z_60", {"n": 60, "base": 60}) == {"n": 60, "base": 60}
    with pytest.raises(ValueError):
        vs.validate_params("M2_Down_Volume_Dryup", {"n": 61, "base": 60})
    # fwd <= n (non-strict)
    assert vs.validate_params("N12_False_Breakout_Freq", {"hist": 504, "n": 30, "fwd": 30})["fwd"] == 30
    with pytest.raises(ValueError):
        vs.validate_params("N12_False_Breakout_Freq", {"hist": 504, "n": 30, "fwd": 31})
    # low <= n (non-strict): default equality is valid
    assert vs.validate_params("M18_New_Low_Count", {"n": 20, "low": 20}) == {"n": 20, "low": 20}
    with pytest.raises(ValueError):
        vs.validate_params("M18_New_Low_Count", {"n": 20, "low": 25})


def test_missing_window_is_refused():
    with pytest.raises(ValueError):
        vs.validate_params("Vol_Ratio", {"short": 20})


def test_check_order_reports_violations():
    Bad = vs.check_order({"short": 60, "mid": 40, "long": 120})
    assert len(Bad) == 1 and "short" in Bad[0]
    assert vs.check_order({"short": 20, "long": 60}) == []


def test_dim0_test_gives_single_empty_candidate():
    for Ident in ("U3_Round_Number_Dist", "AC12b_Round_Trip_Cost"):
        assert vs.WINDOW_DEFAULTS[Ident] == {}
        assert vs.generate_candidates(Ident) == [{}]
        assert vs.validate_params(Ident, {}) == {}


def test_1d_grid_is_unique_in_bounds_and_has_default():
    Cands = vs.generate_candidates("Mom_20", MaxCandidates=9)
    Values = [C["n"] for C in Cands]
    assert len(Values) == len(set(Values))
    assert 20 in Values
    Lo, Hi = vs.bounds_for("n", 20)
    assert all(Lo <= V <= Hi for V in Values)
    assert len(Cands) <= 9
    for C in Cands:
        assert vs.validate_params("Mom_20", C) == C


def test_sobol_2d_respects_order_and_bounds():
    Cands = vs.generate_candidates("Vol_Ratio", MaxCandidates=8)
    assert len(Cands) >= 2 and len(Cands) <= 8
    assert {"short": 20, "long": 60} in Cands
    Hashes = [vs.candidate_key("Vol_Ratio", C) for C in Cands]
    assert len(Hashes) == len(set(Hashes))
    LoS, HiS = vs.bounds_for("short", 20)
    LoL, HiL = vs.bounds_for("long", 60)
    for C in Cands:
        assert set(C) == {"short", "long"}
        assert C["short"] < C["long"]
        assert LoS <= C["short"] <= HiS and LoL <= C["long"] <= HiL


def test_sobol_3d_respects_full_order():
    Cands = vs.generate_candidates("N7_Timeframe_Agreement", MaxCandidates=12)
    assert len(Cands) >= 2
    for C in Cands:
        assert C["short"] < C["mid"] < C["long"]
        assert vs.validate_params("N7_Timeframe_Agreement", C) == C


def test_sobol_4d_is_supported(monkeypatch):
    monkeypatch.setitem(vs.WINDOW_DEFAULTS, "Fake_4D", {"short": 10, "mid": 20, "long": 40, "n": 60})
    Cands = vs.generate_candidates("Fake_4D", MaxCandidates=6)
    assert len(Cands) >= 2
    for C in Cands:
        assert set(C) == {"short", "mid", "long", "n"}
        assert C["short"] < C["mid"] < C["long"]
        assert vs.validate_params("Fake_4D", C) == C


def test_more_than_4d_is_refused(monkeypatch):
    monkeypatch.setitem(vs.WINDOW_DEFAULTS, "Fake_5D", {"a": 5, "b": 10, "c": 20, "d": 30, "e": 40})
    with pytest.raises(ValueError, match="Sobol supports 1..4"):
        vs.generate_candidates("Fake_5D")


def test_candidate_key_is_stable_and_order_independent():
    A = vs.candidate_key("Vol_Ratio", {"short": 20, "long": 60})
    B = vs.candidate_key("Vol_Ratio", {"long": 60, "short": 20})
    C = vs.candidate_key("Vol_Ratio", {"short": 21, "long": 60})
    D = vs.candidate_key("Mom_20", {"short": 20, "long": 60})
    assert A == B and A != C and A != D and len(A) == 40


def test_sobol_points_are_in_unit_interval_and_distinct():
    Pts = vs._sobol_points(16, 3)
    assert Pts.shape == (16, 3)
    assert (Pts >= 0).all() and (Pts < 1).all()
    assert len({tuple(R) for R in Pts}) == 16


def test_base_override_is_validated_and_used():
    Cands = vs.generate_candidates("M2_Down_Volume_Dryup", Base={"n": 10, "base": 60}, MaxCandidates=6)
    assert {"n": 10, "base": 60} in Cands
    with pytest.raises(ValueError):
        vs.generate_candidates("M2_Down_Volume_Dryup", Base={"n": 100, "base": 60})


def test_unknown_method_is_refused():
    with pytest.raises(ValueError):
        vs.generate_candidates("Vol_Ratio", Method="magic")
