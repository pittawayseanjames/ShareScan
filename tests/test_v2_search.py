"""Synthetic tests for v2_search: bounds, ordering constraints, grid and Sobol generation."""
from __future__ import annotations

import pytest

import scan_tests as Legacy
import v2_purpose as stp
import v2_search as vs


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


def test_bounds_by_name_enforces_custom_lo_and_hi():
    Bound = {"n": (12, 30)}
    assert vs.validate_params("Mom_20", {"n": 12}, BoundsByName=Bound) == {"n": 12}
    assert vs.validate_params("Mom_20", {"n": 30}, BoundsByName=Bound) == {"n": 30}
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 11}, BoundsByName=Bound)
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 31}, BoundsByName=Bound)
    # default bounds are still refused when a tighter custom lower bound is set
    Lo, _Hi = vs.bounds_for("n", 20)
    if Lo < 12:
        with pytest.raises(ValueError):
            vs.validate_params("Mom_20", {"n": Lo}, BoundsByName=Bound)


def test_bounds_by_name_rejects_bad_bounds_and_unknown_window():
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 20}, BoundsByName={"n": (30, 12)})
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 20}, BoundsByName={"n": (12.5, 30)})
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 20}, BoundsByName={"other": (1, 5)})
    with pytest.raises(ValueError):
        vs.validate_params("Mom_20", {"n": 20}, BoundsByName={"n": (0, 5)})


def test_order_rules_beat_bounds_overrides():
    # custom bounds allow short=60 and long=60, but ORDER_RULES still refuse equality
    Bound = {"short": (10, 100), "long": (10, 100)}
    assert vs.validate_params("Vol_Ratio", {"short": 20, "long": 60}, BoundsByName=Bound)
    with pytest.raises(ValueError):
        vs.validate_params("Vol_Ratio", {"short": 60, "long": 60}, BoundsByName=Bound)
    with pytest.raises(ValueError):
        vs.validate_params("Vol_Ratio", {"short": 80, "long": 60}, BoundsByName=Bound)
    # generate_candidates never emits an ORDER_RULES violation under overrides
    Cands = vs.generate_candidates("Vol_Ratio", MaxCandidates=10, BoundsByName=Bound)
    assert Cands and all(10 <= C["short"] < C["long"] <= 100 for C in Cands)


def test_generate_candidates_respects_bounds_by_name():
    Bound = {"n": (12, 28)}
    Cands = vs.generate_candidates("Mom_20", MaxCandidates=5, BoundsByName=Bound)
    assert Cands and all(12 <= C["n"] <= 28 for C in Cands)
    assert all(vs.validate_params("Mom_20", C, BoundsByName=Bound) == C for C in Cands)
    TwoD = vs.generate_candidates("Vol_Ratio", MaxCandidates=8, BoundsByName={"short": (10, 30), "long": (40, 90)})
    assert TwoD and all(10 <= C["short"] <= 30 and 40 <= C["long"] <= 90 and C["short"] < C["long"] for C in TwoD)


def test_neighborhood_candidates_dedupe_bounds_and_cap():
    Bound = {"n": (10, 40)}
    Seeds = [{"n": 20}]
    Cands = vs.generate_neighborhood_candidates("Mom_20", Seeds, BufFrac=0.5, MaxCandidates=20, TopK=1, BoundsByName=Bound)
    H = [vs.candidate_key("Mom_20", C) for C in Cands]
    assert len(H) == len(set(H))
    assert all(10 <= C["n"] <= 40 for C in Cands)
    assert all(vs.validate_params("Mom_20", C, BoundsByName=Bound) == C for C in Cands)
    assert len(Cands) <= 20
    # neighbors are on one axis only
    assert {"n": 20} in Cands


def test_neighborhood_topk_diversity_skips_near_duplicate_seeds():
    Bound = {"n": (10, 100)}
    NearDup = [{"n": 40}, {"n": 41}, {"n": 42}]
    One = vs.generate_neighborhood_candidates("Mom_20", NearDup, BufFrac=0.1, MaxCandidates=20, TopK=1, MinSepFrac=0.2, BoundsByName=Bound)
    Hashes = {vs.candidate_key("Mom_20", C) for C in One}
    assert vs.candidate_key("Mom_20", {"n": 40}) in Hashes
    assert vs.candidate_key("Mom_20", {"n": 41}) not in Hashes
    assert vs.candidate_key("Mom_20", {"n": 42}) not in Hashes
    Far = [{"n": 20}, {"n": 80}]
    Two = vs.generate_neighborhood_candidates("Mom_20", Far, BufFrac=0.1, MaxCandidates=20, TopK=2, MinSepFrac=0.2, BoundsByName=Bound)
    H2 = {vs.candidate_key("Mom_20", C) for C in Two}
    assert vs.candidate_key("Mom_20", {"n": 20}) in H2
    assert vs.candidate_key("Mom_20", {"n": 80}) in H2


def test_neighborhood_candidates_validate_seeds_and_order_rules():
    with pytest.raises(ValueError):
        vs.generate_neighborhood_candidates("Mom_20", [{"n": 999}], BoundsByName={"n": (10, 20)})
    # neighbor that would break short < long is dropped, not emitted
    Cands = vs.generate_neighborhood_candidates("Vol_Ratio", [{"short": 20, "long": 22}], BufFrac=0.2,
                                                MaxCandidates=20, TopK=1,
                                                BoundsByName={"short": (10, 40), "long": (20, 60)})
    assert all(C["short"] < C["long"] for C in Cands)
    H = [vs.candidate_key("Vol_Ratio", C) for C in Cands]
    assert len(H) == len(set(H))


def test_bounds_fingerprint_is_order_independent():
    A = vs.bounds_fingerprint({"n": (10, 40), "base": (20, 90)})
    B = vs.bounds_fingerprint({"base": (20, 90), "n": (10, 40)})
    C = vs.bounds_fingerprint({"n": (10, 41), "base": (20, 90)})
    assert A == B and A != C and vs.bounds_fingerprint(None) == ""
