"""Guarded Optuna TPE tests: skipped when the optional optuna package is absent."""
from __future__ import annotations

import pytest

from v2 import v2_search as vs


def test_tpe_search_returns_valid_candidates():
    pytest.importorskip("optuna")
    Seen: list[dict] = []

    def ScoreFn(Params: dict) -> float:
        Seen.append(Params)
        return float(Params["n"])

    Results = vs.tpe_search("Mom_20", ScoreFn, MaxCandidates=5, Seed=1)
    assert Results and len(Results) <= 5
    for Params, Value in Results:
        assert vs.validate_params("Mom_20", Params) == Params
        assert Value == float(Params["n"])
    assert len({vs.candidate_key("Mom_20", P) for P, _ in Results}) == len(Results)


def test_tpe_generation_returns_valid_candidates():
    pytest.importorskip("optuna")
    Cands = vs.generate_candidates("Vol_Ratio", MaxCandidates=6, Method="tpe", Seed=2)
    assert Cands and len(Cands) <= 6
    for Params in Cands:
        assert Params["short"] < Params["long"]
        assert vs.validate_params("Vol_Ratio", Params) == Params
