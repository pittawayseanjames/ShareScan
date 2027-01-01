"""Synthetic tests for v2_store: atomic writes, top-x dedupe, evidence log, isolated store."""
from __future__ import annotations

import json
import os

import pytest

from v2 import v2_store as st


# ------------------------------------------------------------- atomic --------

def test_atomic_write_text_leaves_no_tmp(tmp_path):
    Path_ = tmp_path / "sub" / "file.json"
    st.atomic_write_text(Path_, "hello\n")
    assert Path_.read_text(encoding="utf-8") == "hello\n"
    assert not list(tmp_path.rglob("*.tmp"))


def test_atomic_write_replaces_existing(tmp_path):
    Path_ = tmp_path / "f.json"
    st.atomic_write_json(Path_, {"a": 1})
    st.atomic_write_json(Path_, {"a": 2})
    assert json.loads(Path_.read_text(encoding="utf-8")) == {"a": 2}
    assert [P.name for P in tmp_path.iterdir()] == ["f.json"]


def test_atomic_write_uses_os_replace_and_fsync(tmp_path, monkeypatch):
    Calls = {"replace": 0, "fsync": 0}
    RealReplace, RealFsync = os.replace, os.fsync

    def FakeReplace(A, B):
        Calls["replace"] += 1
        return RealReplace(A, B)

    def FakeFsync(Fd):
        Calls["fsync"] += 1
        return RealFsync(Fd)

    monkeypatch.setattr(st.os, "replace", FakeReplace)
    monkeypatch.setattr(st.os, "fsync", FakeFsync)
    Target = tmp_path / "x.txt"
    st.atomic_write_text(Target, "data")
    assert Calls["replace"] == 1
    assert Calls["fsync"] >= 1


def test_failed_write_keeps_old_file_and_cleans_tmp(tmp_path):
    Path_ = tmp_path / "f.json"
    st.atomic_write_json(Path_, {"ok": True})
    with pytest.raises(TypeError):
        st.atomic_write_json(Path_, {"bad": object()})
    assert json.loads(Path_.read_text(encoding="utf-8")) == {"ok": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_write_targets_stay_in_out_and_summary_dirs(tmp_path):
    Out, Summary = tmp_path / "out", tmp_path / "summary"
    Summary.mkdir()
    P = st.write_topx(Summary, "demo", [{"candidate_hash": "a", "top_x_avg_score": 0.5}])
    assert P.parent == Summary
    assert P.name == "demo_topx.json"


# ------------------------------------------------------------- top-x ---------

def _row(H, S):
    return {"candidate_hash": H, "top_x_avg_score": S, "params": {"n": 1}}


def test_dedupe_topx_keeps_best_per_hash_sorted():
    Rows = [_row("a", 0.1), _row("b", 0.9), _row("a", 0.7), _row("c", 0.5), _row("b", 0.2)]
    Out = st.dedupe_topx(Rows)
    assert [R["candidate_hash"] for R in Out] == ["b", "a", "c"]
    assert [R["top_x_avg_score"] for R in Out] == [0.9, 0.7, 0.5]


def test_dedupe_topx_drops_missing_and_nan_scores():
    Rows = [_row("a", float("nan")), _row("b", None), _row("", 0.5), {"candidate_hash": "c"}, _row("d", 0.3)]
    assert [R["candidate_hash"] for R in st.dedupe_topx(Rows)] == ["d"]


def test_dedupe_topx_accepts_numeric_strings():
    Out = st.dedupe_topx([_row("a", "0.4"), _row("a", 0.6)])
    assert len(Out) == 1 and float(Out[0]["top_x_avg_score"]) == 0.6


def test_write_topx_caps_and_records_counts(tmp_path):
    Rows = [_row("a", 0.1), _row("b", 0.9), _row("a", 0.8), _row("c", 0.7), _row("d", 0.6)]
    P = st.write_topx(tmp_path, "demo", Rows, TopX=2)
    Data = json.loads(P.read_text(encoding="utf-8"))
    assert Data["count_input"] == 5
    assert Data["count_unique"] == 4
    assert Data["top_x"] == 2
    assert [R["candidate_hash"] for R in Data["rows"]] == ["b", "a"]
    assert Data["rows"][1]["top_x_avg_score"] == 0.8
    assert not list(tmp_path.glob("*.tmp"))


def test_write_topx_deterministic(tmp_path):
    Rows = [_row("a", 0.5), _row("b", 0.5)]
    P = st.write_topx(tmp_path, "t", Rows, TopX=5)
    A = json.loads(P.read_text(encoding="utf-8"))
    P = st.write_topx(tmp_path, "t", list(reversed(Rows)), TopX=5)
    B = json.loads(P.read_text(encoding="utf-8"))
    assert [R["candidate_hash"] for R in A["rows"]] == [R["candidate_hash"] for R in B["rows"]]


# ------------------------------------------------------------- evidence ------

def test_evidence_log_logs_every_status(tmp_path):
    Log = st.EvidenceLog(tmp_path / "evidence.jsonl")
    Log.append(st.trial_record("r1", "eval", "Mom_20", "h1", {"n": 20}, Status="ok", TopXAvgScore=0.6))
    Log.append(st.trial_record("r1", "eval", "Mom_20", "h2", {"n": 30}, Status="no_signal"))
    Log.append(st.trial_record("r1", "eval", "Mom_20", "h3", {"n": 40}, Status="failed", Detail="ValueError: boom"))
    Rows = Log.read_all()
    assert [R["status"] for R in Rows] == ["ok", "no_signal", "failed"]
    assert Rows[2]["detail"] == "ValueError: boom"
    assert all("created_utc" in R for R in Rows)


def test_trial_record_refuses_bad_status():
    with pytest.raises(ValueError):
        st.trial_record("r", "eval", "Mom_20", "h", {}, Status="weird")


# ------------------------------------------------------------- store ---------

def test_store_refuses_legacy_database_names(tmp_path):
    for Name in ("datalayer.sqlite", "datalayer_tune.sqlite", "datalayer_frozen.sqlite", "datalayer_anything.sqlite"):
        with pytest.raises(ValueError):
            st.V2Store(tmp_path, DbName=Name)


def test_store_roundtrip_and_counts(tmp_path):
    Store = st.V2Store(tmp_path / "v2out")
    assert Store.path.name == st.V2_STORE_NAME
    Store.start_run("run1", "eval", Note="smoke")
    Store.record(st.trial_record("run1", "eval", "Mom_20", "h1", {"n": 20}, Fold=0, Status="ok", TopXAvgScore=0.6))
    Store.record_many([
        st.trial_record("run1", "eval", "Mom_20", "h2", {"n": 30}, Fold=0, Status="no_signal"),
        st.trial_record("run1", "eval", "Mom_20", "h1", {"n": 20}, Fold=1, Status="ok", TopXAvgScore=0.8),
    ])
    Store.finish_run("run1")
    Rows = Store.trials("Mom_20")
    assert len(Rows) == 3
    assert Rows[0]["params"] == {"n": 20}
    Counts = Store.summary_counts()
    assert Counts["ok"] == 2 and Counts["no_signal"] == 1 and Counts["total"] == 3
    Top = Store.topx_rows("Mom_20")
    assert len(Top) == 1 and Top[0]["top_x_avg_score"] == 0.8     # dedupe keeps best score
    assert Store.trials("Other") == []


def test_store_is_separate_file_from_legacy(tmp_path):
    Store = st.V2Store(tmp_path)
    Store.record(st.trial_record("r", "eval", "Mom_20", "h", {"n": 20}))
    Names = sorted(P.name for P in tmp_path.iterdir())
    assert Names == [st.V2_STORE_NAME]
    assert (tmp_path / st.V2_STORE_NAME).is_file()
