"""Synthetic tests for v2_harness: modes, scoring, flushes, executors, CLI."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

import v2_harness as vh
import v2_store as st
from v2_arena import Arena, TickerSeries, to_iso
from v2_events import EventTable, build_events
from v2_outcomes import Costs


def _days(Count: int, Start: dt.date = dt.date(2010, 1, 1)) -> np.ndarray:
    Out, D = [], Start
    while len(Out) < Count:
        if D.weekday() < 5:
            Out.append(D.toordinal())
        D += dt.timedelta(days=1)
    return np.array(Out, dtype=np.int64)


def _series(Ticker: str, Close: np.ndarray, Days: np.ndarray, Venue: str = "US") -> TickerSeries:
    Close = np.asarray(Close, dtype=np.float64)
    N = Close.size
    return TickerSeries(
        ticker=Ticker, venue=Venue, currency="USD" if Venue == "US" else "GBP",
        instrument_type="stock", category="Equity", day=Days,
        open=Close, high=Close * 1.004, low=Close * 0.996, close=Close,
        volume=np.full(N, 1000.0), usable=np.ones(N, dtype=bool),
        quarantine=np.zeros(N, dtype=bool), pre_validation=np.zeros(N, dtype=bool),
        right_censored=np.zeros(N, dtype=bool), era=np.full(N, 2010, dtype=np.int64),
        codes=np.full(N, "", dtype=object),
    )


@pytest.fixture(scope="module")
def Arena_():
    Days = _days(170)
    Rates = [-0.03, -0.015, 0.0, 0.012, 0.03]
    Tickers = {f"T{I}": 100.0 * (1.0 + R) ** np.arange(170) for I, R in enumerate(Rates)}
    return Arena(dates=Days, tickers={T: _series(T, C, Days) for T, C in Tickers.items()})


def _cfg(tmp_path, **Kw) -> vh.HarnessConfig:
    Base = dict(
        OutDir=str(tmp_path / "out"), SummaryDir=str(tmp_path / "sum"),
        NFolds=3, HorizonDays=5, EmbargoDays=2, SealedYears=0.10, MinTrainDays=25,
        Horizon=5, VolWindow=4, KSigma=0.1, MinMove=0.02, TopPct=0.20, MissingFloor=1.0,
        MinEvents=5, MaxCandidates=5, SignalSource="builtin",
    )
    Base.update(Kw)
    return vh.HarnessConfig(**Base)


def _evidence(tmp_path) -> list[dict]:
    return st.EvidenceLog(tmp_path / "out" / "evidence.jsonl").read_all()


def test_resolve_executor_threshold():
    assert vh.resolve_executor(1) == "thread"
    assert vh.resolve_executor(3) == "thread"
    assert vh.resolve_executor(4) == "process"
    assert vh.resolve_executor(16) == "process"


def test_eval_records_trials_and_dedup_summary(Arena_, tmp_path):
    Cfg = _cfg(tmp_path)
    Report = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="r1")
    assert Report["mode"] == "eval" and not Report["partial"]
    assert len(Report["folds"]) >= 1
    assert "Mom_20_topx.json" in Report["summaries"]
    Rows = _evidence(tmp_path)
    assert Rows and all(R["test_id"] == "Mom_20" for R in Rows)
    assert all(R["status"] in ("ok", "no_signal", "failed") for R in Rows)
    assert any(R["status"] == "ok" for R in Rows)
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert Data["count_unique"] == len({R["candidate_hash"] for R in Rows})
    assert len(Data["rows"]) == min(Data["top_x"], Data["count_unique"])
    Hashes = [R["candidate_hash"] for R in Data["rows"]]
    assert len(Hashes) == len(set(Hashes))
    Scores = [R["top_x_avg_score"] for R in Data["rows"] if R.get("top_x_avg_score") is not None]
    assert Scores == sorted(Scores, reverse=True)
    Row = Data["rows"][0]
    for Key in ("test_id", "candidate_hash", "params", "top_x_avg_score", "peak_score", "lift",
                "fold_sign_consistency", "folds_ok", "missing_rate", "status"):
        assert Key in Row, Key
    Store = st.V2Store(tmp_path / "out")
    assert Store.summary_counts()["total"] == len(Rows)
    assert not list((tmp_path / "sum").glob("*.tmp"))


def test_info_only_test_is_skipped_without_failure(Arena_, tmp_path):
    Report = vh.run_harness(Arena_, ["O3_Bench_Trend"], _cfg(tmp_path, MaxCandidates=2), RunID="r2")
    Rows = _evidence(tmp_path)
    assert Rows and all(R["status"] == "no_signal" for R in Rows)
    assert all("reason_code=info_only" in R["detail"] for R in Rows)
    Data = json.loads((tmp_path / "sum" / "O3_Bench_Trend_topx.json").read_text(encoding="utf-8"))
    assert all(R["status"] == "no_signal" and R["folds_failed"] == 0 for R in Data["rows"])
    assert all(R["folds_no_signal"] == 1 and R["folds_total"] == 1 for R in Data["rows"])
    assert "O3_Bench_Trend" in Report["info_excluded"]


def test_family_route_smoke_for_cr_ids(Arena_):
    for TestID in ("T2_Gap_Fade", "T9_Skew_60", "AD11_Zero_Return_Share", "AC9_Liquidity_Change",
                   "W1_Vol_Percentile", "O1_Market_Adj_Recovery", "AE1_Autocorr_1", "U5_Time_At_Level"):
        assert TestID in vh.BUILTIN_TESTS
        P = vh.vs.params_default(TestID)
        Value = vh.signal_builtin(Arena_, "T4", 80, TestID, P)
        assert Value == Value or np.isnan(Value)


def test_candidate_hash_includes_signal_source_and_version():
    P = {"n": 20}
    Builtin = vh.vs.candidate_key("Mom_20", P, Source="builtin", EngineVersion=vh.SIGNAL_ENGINE_VERSION["builtin"])
    Legacy = vh.vs.candidate_key("Mom_20", P, Source="legacy", EngineVersion=vh.SIGNAL_ENGINE_VERSION["legacy"])
    DifferentVersion = vh.vs.candidate_key("Mom_20", P, Source="builtin", EngineVersion="other")
    assert len({Builtin, Legacy, DifferentVersion}) == 3
    assert Builtin == vh.vs.candidate_key("Mom_20", P, Source="builtin", EngineVersion=vh.SIGNAL_ENGINE_VERSION["builtin"])


def test_too_few_events_gives_no_signal(Arena_, tmp_path):
    vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path, MinEvents=100000, MaxCandidates=2), RunID="r3")
    Rows = _evidence(tmp_path)
    assert Rows and all(R["status"] == "no_signal" for R in Rows)
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert Data["rows"] and all(R["status"] == "no_signal" for R in Data["rows"])
    assert all(R.get("top_x_avg_score") is None for R in Data["rows"])
    assert Data["count_unscored"] == len(Data["rows"])
    assert all(R["folds_failed"] == 0 for R in Data["rows"])
    assert any(R["folds_no_signal"] > 0 for R in Data["rows"])


def test_plateau_mode_gives_neighbor_agreement(Arena_, tmp_path):
    Report = vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path, Mode="plateau", MaxCandidates=5, MinEvents=100000), RunID="r4")
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert Data["rows"]
    # no ok folds -> agreement stays None; now run with real scores
    Report = vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path, Mode="plateau", MaxCandidates=5), RunID="r5")
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    OkRows = [R for R in Data["rows"] if R["status"] == "ok"]
    assert OkRows
    assert any(R.get("neighbors", 0) > 0 for R in OkRows)
    for R in OkRows:
        if R.get("neighbor_agreement") is not None:
            assert 0.0 <= R["neighbor_agreement"] <= 1.0
            assert R["plateau_score"] is not None


def test_null_mode_computes_p_values(Arena_, tmp_path):
    Cfg = _cfg(tmp_path / "a", Mode="null", Nulls=3, NullMethod="circular", Seed=4)
    vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="n1")
    Rows1 = _evidence(tmp_path / "a")
    Ps1 = [R["null_p"] for R in Rows1 if R["null_p"] is not None]
    assert Ps1 and all(1 / 4 <= P <= 1.0 for P in Ps1)
    Cfg2 = _cfg(tmp_path / "b", Mode="null", Nulls=3, NullMethod="circular", Seed=4)
    vh.run_harness(Arena_, ["Mom_20"], Cfg2, RunID="n1")
    Rows2 = _evidence(tmp_path / "b")
    Ps2 = [R["null_p"] for R in Rows2 if R["null_p"] is not None]
    assert Ps1 == Ps2                                   # deterministic seed
    Data = json.loads((tmp_path / "a" / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert any("null_p" in R for R in Data["rows"])


def test_null_mode_shuffle_and_validation(Arena_, tmp_path):
    with pytest.raises(ValueError):
        _cfg(tmp_path, Mode="null", Nulls=0)
    Cfg = _cfg(tmp_path, Mode="null", Nulls=2, NullMethod="shuffle", Seed=1)
    vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="n2")
    Rows = _evidence(tmp_path)
    assert Rows and any(R["null_p"] is not None for R in Rows)


def test_walk_mode_writes_walk_file(Arena_, tmp_path):
    Report = vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path, Mode="walk", MaxCandidates=3), RunID="w1")
    Walk = json.loads((tmp_path / "sum" / Report["walk_file"]).read_text(encoding="utf-8"))
    assert Walk["run_id"] == "w1"
    assert Walk["results"] and "folds" in Walk["results"][0]
    assert Walk["results"][0]["test_id"] == "Mom_20"


def test_stop_flag_gives_partial_report(Arena_, tmp_path):
    vh._STOP.set()
    try:
        Report = vh.run_harness(Arena_, ["Mom_20", "Vol_Ratio"], _cfg(tmp_path, MaxCandidates=2), RunID="s1")
    finally:
        vh._STOP.clear()
    assert Report["partial"] and Report["stopped"]
    assert Report["summaries"] == []


def test_process_executor_matches_thread(Arena_, tmp_path):
    Thread = _cfg(tmp_path / "th", Threads=1, MaxCandidates=3)
    Proc = _cfg(tmp_path / "pr", Threads=4, MaxCandidates=3)
    vh.run_harness(Arena_, ["Mom_20"], Thread, RunID="e1")
    vh.run_harness(Arena_, ["Mom_20"], Proc, RunID="e1")
    T1 = json.loads((tmp_path / "th" / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))["rows"]
    T2 = json.loads((tmp_path / "pr" / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))["rows"]
    assert [R["candidate_hash"] for R in T1] == [R["candidate_hash"] for R in T2]
    S1 = [R.get("top_x_avg_score") for R in T1]
    S2 = [R.get("top_x_avg_score") for R in T2]
    assert S1 == S2


def test_diff_signal_sources_reports_parity_for_mom(Arena_):
    Points = [("T4", 60), ("T4", 90), ("T2", 80)]
    Diff = vh.diff_signal_sources(Arena_, "Mom_20", {"n": 20}, Points)
    assert Diff["parity"] is True and Diff["n_points"] == 3 and Diff["n_compared"] == 3
    assert Diff["n_mismatches"] == 0 and Diff["max_abs_diff"] < 1e-9


def test_no_signal_detail_has_reason_code(Arena_, tmp_path):
    vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path, MinEvents=100000, MaxCandidates=2), RunID="r3b")
    Rows = _evidence(tmp_path)
    assert Rows and all("reason_code=insufficient_events" in R["detail"] for R in Rows)


def test_legacy_signal_adapter_matches_builtin_mom(Arena_, tmp_path):
    Cfg = _cfg(tmp_path, SignalSource="builtin")
    T = Arena_.tickers["T4"]
    Pos = 60
    Builtin = vh.signal_builtin(Arena_, "T4", Pos, "Mom_20", {"n": 20})
    Legacy = vh.signal_legacy(Arena_, "T4", Pos, "Mom_20", {"n": 20})
    assert np.isfinite(Builtin) and Legacy == pytest.approx(Builtin, rel=1e-9)
    assert not hasattr(vh, "scan_tests")               # never imported into the module


def test_legacy_source_runs_through_harness(Arena_, tmp_path):
    Cfg = _cfg(tmp_path, SignalSource="legacy", MaxCandidates=2)
    vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="l1")
    Rows = _evidence(tmp_path)
    assert any(R["status"] == "ok" for R in Rows)


def test_events_within_fold_have_labels(Arena_, tmp_path):
    Cfg = _cfg(tmp_path)
    Events = build_events(Arena_, Cfg.event_config())
    Counts = Events.class_counts()
    assert Counts["good"] > 0 and Counts["bad"] > 0 and Counts["flat"] > 0


def test_cli_parse_and_config():
    Args = vh.parse_args(["--db", "x.sqlite", "--mode", "null", "--nulls", "5", "--threads", "4", "--all",
                          "--out-dir", "o", "--summary-dir", "s"])
    Cfg = vh.config_from_args(Args)
    assert Cfg.Mode == "null" and Cfg.Nulls == 5 and Cfg.Threads == 4
    assert vh.resolve_executor(Cfg.Threads) == "process"
    assert Args.all
    with pytest.raises(SystemExit):
        vh.parse_args(["--db", "x.sqlite", "--mode", "bogus"])


def test_main_missing_db_returns_error(tmp_path):
    assert vh.main(["--db", str(tmp_path / "missing.sqlite"), "--tests", "Mom_20", "--out-dir", str(tmp_path / "o"), "--summary-dir", str(tmp_path / "s")]) == 1


def test_window_bounds_cli_and_config_validation(tmp_path):
    Args = vh.parse_args(["--db", "x.sqlite", "--window-bounds", "n=10:40", "--window-bounds", "base=20:90",
                          "--beam-top-k", "2", "--beam-buf-frac", "0.2", "--beam-min-sep", "0.1"])
    Cfg = vh.config_from_args(Args)
    assert Cfg.bounds_map() == {"n": (10, 40), "base": (20, 90)}
    assert Cfg.BeamTopK == 2 and Cfg.BeamBufFrac == 0.2 and Cfg.BeamMinSep == 0.1
    with pytest.raises(SystemExit):
        vh.parse_args(["--db", "x.sqlite", "--window-bounds", "n=40:10"])
    with pytest.raises(SystemExit):
        vh.parse_args(["--db", "x.sqlite", "--window-bounds", "n=abc"])
    with pytest.raises(SystemExit):
        vh.parse_args(["--db", "x.sqlite", "--window-bounds", "badformat"])
    with pytest.raises(ValueError):
        _cfg(tmp_path, BeamTopK=-1)


def test_bounds_override_limits_generated_candidates(Arena_, tmp_path):
    Cfg = _cfg(tmp_path, MaxCandidates=4, WindowBounds=(("n", (15, 25)),))
    vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="b1")
    Rows = _evidence(tmp_path)
    assert Rows and all(15 <= R["params"]["n"] <= 25 for R in Rows)
    assert all(R["bounds_fingerprint"] == vh.vs.bounds_fingerprint({"n": (15, 25)}) for R in Rows)
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert Data["bounds_override"] == {"n": [15, 25]}
    assert Data["bounds_fingerprint"] == Rows[0]["bounds_fingerprint"]
    with pytest.raises(ValueError):
        vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path, MaxCandidates=2, WindowBounds=(("n", (16, 26)),)), RunID="b2")


def test_order_violation_under_bounds_override_raises(Arena_, tmp_path):
    # bounds allow short >= long but ORDER_RULES still refuse every candidate
    Cfg = _cfg(tmp_path, MaxCandidates=4, WindowBounds=(("short", (50, 60)), ("long", (50, 60))))
    with pytest.raises(ValueError):
        vh.run_harness(Arena_, ["Vol_Ratio"], Cfg, RunID="b3")


def test_beam_two_stage_records_cumulative_trials_and_stages(Arena_, tmp_path):
    Cfg = _cfg(tmp_path, MaxCandidates=6, BeamTopK=2, MinEvents=5)
    Report = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="beam1")
    assert Report["stage"] == "stage2_beam"
    assert Report["cumulative_trials"] == Report["n_candidates"]
    assert Report["cumulative_trials"] <= 6
    Rows = _evidence(tmp_path)
    Stages = {R["stage"] for R in Rows}
    assert "stage1_global" in Stages
    assert all(S in ("stage1_global", "stage2_beam") for S in Stages)
    Store = st.V2Store(tmp_path / "out")
    Run = [R for R in Store.runs() if R["run_id"] == "beam1"][0]
    assert Run["detail"]["stage"] == "stage2_beam"
    assert Run["detail"]["cumulative_trials"] == Report["cumulative_trials"]
    assert Run["detail"]["bounds_override"] == {}
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert Data["stage"] == "stage2_beam"
    assert Data["cumulative_trials"] > 0
    assert "hit_bound" in Data and "hit_bound_windows" in Data


def test_beam_budget_split():
    assert vh.beam_budget(17) == (11, 6)
    assert vh.beam_budget(2) == (1, 1)
    assert vh.beam_budget(1) == (1, 0)
    assert vh.beam_budget(0) == (0, 0)


def test_stage1_ranking_is_deterministic_and_stability_based():
    RowA = {"candidate_hash": "aaa", "folds_ok": 5, "folds_total": 5, "missing_rate": 0.0,
            "fold_sign_consistency": 1.0, "worst_lift": 0.1, "peak_score": 0.02, "neighbor_agreement": 1.0,
            "top_x_avg_score": 0.01}
    RowB = {"candidate_hash": "bbb", "folds_ok": 5, "folds_total": 5, "missing_rate": 0.0,
            "fold_sign_consistency": 1.0, "worst_lift": 0.1, "peak_score": 0.02, "neighbor_agreement": 1.0,
            "top_x_avg_score": 0.09}
    RowC = {"candidate_hash": "ccc", "folds_ok": 1, "folds_total": 5, "missing_rate": 0.8,
            "fold_sign_consistency": 0.0, "worst_lift": -0.5, "peak_score": 0.5, "neighbor_agreement": 0.0,
            "top_x_avg_score": 0.5}
    Ranked = vh.rank_stage1_rows([RowC, RowA, RowB])
    # equal stability and peak -> candidate_hash breaks the tie; peak alone does not win
    assert [R["candidate_hash"] for R in Ranked[:2]] == ["aaa", "bbb"]
    assert Ranked[-1]["candidate_hash"] == "ccc"
    assert [R["candidate_hash"] for R in vh.rank_stage1_rows([RowB, RowC, RowA])] == ["aaa", "bbb", "ccc"]
    assert vh.stability_score(RowA) > vh.stability_score(RowC)


def test_beam_flags_hit_bound_on_edge_winner(Arena_, tmp_path):
    Cfg = _cfg(tmp_path, MaxCandidates=4, BeamTopK=1, WindowBounds=(("n", (20, 20)),))
    Report = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="edge1")
    assert Report["hit_bound_by_test"]["Mom_20"]["hit_bound"] is True
    assert Report["hit_bound_by_test"]["Mom_20"]["hit_bound_windows"] == ["n"]
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert Data["hit_bound"] is True and Data["hit_bound_windows"] == ["n"]
    assert all(R["params"] == {"n": 20} for R in Data["rows"])
    assert _evidence(tmp_path)


def test_beam_falls_back_when_stage1_has_no_scored_candidate(Arena_, tmp_path):
    # MinEvents huge -> every candidate is no_signal; fallback must not crash
    Cfg = _cfg(tmp_path, MaxCandidates=4, BeamTopK=2, MinEvents=100000)
    Report = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="fb1")
    Rows = _evidence(tmp_path)
    assert Rows and all(R["status"] == "no_signal" for R in Rows)
    assert {"n": 20} in [R["params"] for R in Rows]
    assert Report["cumulative_trials"] <= 4
    assert (tmp_path / "sum" / "Mom_20_topx.json").is_file()


def test_beam_is_deterministic_across_dirs(Arena_, tmp_path):
    CfgA = _cfg(tmp_path / "a", MaxCandidates=6, BeamTopK=2)
    CfgB = _cfg(tmp_path / "b", MaxCandidates=6, BeamTopK=2)
    vh.run_harness(Arena_, ["Mom_20"], CfgA, RunID="d1")
    vh.run_harness(Arena_, ["Mom_20"], CfgB, RunID="d1")
    RowsA = _evidence(tmp_path / "a")
    RowsB = _evidence(tmp_path / "b")
    KeyA = [(R["candidate_hash"], R["stage"], R["fold"]) for R in RowsA]
    KeyB = [(R["candidate_hash"], R["stage"], R["fold"]) for R in RowsB]
    assert KeyA == KeyB


def test_resume_done_keys_are_scoped_by_bounds_stage_and_mode(tmp_path):
    Store = st.V2Store(tmp_path / "o")
    for Mode, Fp, Stage, H in (("eval", "", "stage1_global", "h1"), ("eval", "fp1", "stage1_global", "h2"),
                               ("eval", "", "stage2_beam", "h3"), ("plateau", "", "stage1_global", "h4")):
        Store.record(st.trial_record("r", Mode, "Mom_20", H, {"n": 20}, Status="ok", TopXAvgScore=0.1,
                                     Stage=Stage, BoundsFingerprint=Fp))
    assert Store.resume_done_keys("Mom_20", "", "stage1_global", "eval") == {"h1"}
    assert Store.resume_done_keys("Mom_20", "fp1", "stage1_global", "eval") == {"h2"}
    assert Store.resume_done_keys("Mom_20", "", "stage2_beam", "eval") == {"h3"}
    assert Store.resume_done_keys("Mom_20", "", "stage1_global", "plateau") == {"h4"}
    assert Store.resume_done_keys("Mom_20", "other", "stage1_global", "eval") == set()


def test_main_runs_on_synthetic_db(tmp_path, Arena_):
    import sqlite3
    Db = tmp_path / "t.sqlite"
    Conn = sqlite3.connect(Db)
    Conn.executescript("""
        CREATE TABLE tickers (ticker TEXT PRIMARY KEY, name TEXT, category TEXT, currency TEXT, price_unit TEXT,
            instrument_type TEXT, sector TEXT, benchmark TEXT, peer_group TEXT, excluded INTEGER NOT NULL DEFAULT 0, isin TEXT NOT NULL DEFAULT '');
        CREATE TABLE bars (ticker TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL,
            volume REAL, price_unit TEXT NOT NULL DEFAULT '', row_codes TEXT NOT NULL DEFAULT '', PRIMARY KEY (ticker, interval, ts));
    """)
    for S in Arena_.tickers.values():
        Conn.execute("INSERT INTO tickers (ticker, category, currency, instrument_type) VALUES (?, 'Equity', ?, 'stock')",
                     (S.ticker, S.currency))
        for I in range(len(S)):
            Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, '')",
                         (S.ticker, to_iso(int(S.day[I])),
                          float(S.open[I]), float(S.high[I]), float(S.low[I]), float(S.close[I])))
    Conn.commit()
    Conn.close()
    Code = vh.main(["--db", str(Db), "--tests", "Mom_20,Drawdown_252", "--folds", "3", "--horizon-days", "5",
                    "--sealed-years", "0.1", "--min-train-days", "25", "--horizon", "5", "--min-move", "0.02",
                    "--max-candidates", "2", "--min-events", "5", "--missing-floor", "1.0",
                    "--out-dir", str(tmp_path / "out"), "--summary-dir", str(tmp_path / "sum")])
    assert Code == 0
    assert (tmp_path / "sum" / "Mom_20_topx.json").is_file()
    assert (tmp_path / "sum" / "Drawdown_252_topx.json").is_file()
    assert (tmp_path / "out" / "evidence.jsonl").is_file()
