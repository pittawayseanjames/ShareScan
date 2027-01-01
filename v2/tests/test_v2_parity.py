"""Step 0 parity guard: V2 registry metadata must match legacy scan_tests.py exactly.

Legacy files are read only here; nothing writes to them.
Run from the project root:  python -m pytest v2/tests -q
"""
from __future__ import annotations

import pytest

import scan_tests as Legacy
from v2 import scan_test_purpose as stp


def _legacy_ids():
    return [T["ID"] for T in Legacy.REGISTRY]


def test_no_duplicate_ids_in_v2():
    assert len(stp.ALL_IDS) == len(set(stp.ALL_IDS))


def test_counts_are_106_total_99_scored_7_info():
    assert len(stp.ALL_IDS) == 106
    assert len(stp.SCORED_IDS) == 99
    assert len(stp.INFO_IDS) == 7


def test_v2_ids_match_legacy_registry_in_order():
    assert list(stp.ALL_IDS) == _legacy_ids()


def test_v2_info_ids_match_legacy_info_role():
    LegacyInfo = {T["ID"] for T in Legacy.REGISTRY if T["Role"] == "Info"}
    assert set(stp.INFO_IDS) == LegacyInfo


def test_every_legacy_scored_id_is_scored_in_v2():
    LegacyScored = {T["ID"] for T in Legacy.REGISTRY if T["Role"] in ("Reward", "Penalty")}
    assert set(stp.SCORED_IDS) == LegacyScored
    assert stp.INFO_IDS.isdisjoint(stp.SCORED_IDS)


def test_every_id_has_a_valid_purpose():
    assert set(stp.PURPOSE_BY_ID) == set(stp.ALL_IDS)
    for Ident in stp.ALL_IDS:
        assert stp.purpose_of(Ident) in stp.PURPOSES, Ident


def test_info_tests_are_context_and_never_scored():
    for Ident in stp.INFO_IDS:
        assert stp.purpose_of(Ident) == stp.CONTEXT
        assert not stp.is_scored(Ident)
        assert stp.is_info(Ident)


def test_summary_adds_up():
    Counts = stp.summary()
    assert Counts["INFO"] == 7
    assert sum(Counts[P] for P in stp.PURPOSES) == 99
    assert set(Counts) == set(stp.PURPOSES) | {"INFO"}


def test_ids_with_purpose_never_returns_info():
    for P in stp.PURPOSES:
        Got = stp.ids_with_purpose(P)
        assert set(Got).isdisjoint(stp.INFO_IDS)
        assert all(stp.purpose_of(Ident) == P for Ident in Got)


def test_unknown_id_is_refused():
    with pytest.raises(KeyError):
        stp.purpose_of("Not_A_Test")
    assert not stp.is_scored("Not_A_Test")
    assert not stp.is_info("Not_A_Test")


def test_v2_purpose_module_does_not_import_legacy_code():
    import ast
    from pathlib import Path

    Source = Path(stp.__file__).read_text(encoding="utf-8")
    Tree = ast.parse(Source)
    Imported = set()
    for Node in ast.walk(Tree):
        if isinstance(Node, ast.Import):
            Imported.update(Alias.name.split(".")[0] for Alias in Node.names)
        elif isinstance(Node, ast.ImportFrom) and Node.module:
            Imported.add(Node.module.split(".")[0])
    assert Imported <= {"__future__", "annotations"}, Imported
