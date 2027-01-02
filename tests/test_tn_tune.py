"""Synthetic tests for tune: modes, scoring, flushes, executors, CLI."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

import tune as vh
import tn_store as st
from tn_arena import Arena, TickerSeries, to_iso
from tn_events import EventTable, build_events
from tn_outcomes import Costs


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


def test_unsupported_builtin_fails_fast_before_db(tmp_path, Arena_, monkeypatch):
    import tn_signals as tsig
    monkeypatch.delitem(tsig.HANDLERS, "M2_Down_Volume_Dryup")
    with pytest.raises(vh.UnsupportedTestError) as Exc:
        vh.run_harness(Arena_, ["M2_Down_Volume_Dryup"], _cfg(tmp_path, MaxCandidates=2), RunID="r2")
    assert Exc.value.reason_code == vh.REASON_BUILTIN_UNSUPPORTED
    assert Exc.value.detail["unsupported"] == ["M2_Down_Volume_Dryup"]
    assert not (tmp_path / "out" / "evidence.jsonl").exists()
    assert not (tmp_path / "sum" / "M2_Down_Volume_Dryup_topx.json").exists()
    Code = vh.main(["--db", str(tmp_path / "absent.sqlite"), "--tests", "M2_Down_Volume_Dryup",
                    "--out-dir", str(tmp_path / "o"), "--summary-dir", str(tmp_path / "s")])
    assert Code == 2
    assert not (tmp_path / "o").exists()


def test_unknown_test_id_fails_fast(tmp_path, Arena_):
    Pre = vh.preflight_check(["Not_A_Test"], "builtin", tmp_path / "o")
    assert Pre["status"] == "blocked" and Pre["reason_code"] == vh.REASON_UNKNOWN_TEST
    assert Pre["unsupported"] == ["Not_A_Test"]
    with pytest.raises(vh.UnsupportedTestError):
        vh.run_harness(Arena_, ["Not_A_Test"], _cfg(tmp_path), RunID="u1")
    Code = vh.main(["--db", str(tmp_path / "absent.sqlite"), "--tests", "Not_A_Test",
                    "--out-dir", str(tmp_path / "o2"), "--summary-dir", str(tmp_path / "s2")])
    assert Code == 2
    assert not (tmp_path / "o2").exists()


def test_preflight_reports_coverage_and_is_ok(Arena_):
    Pre = vh.preflight_check(["T2_Gap_Fade", "W1_Vol_Percentile"], "builtin")
    assert Pre["status"] == "ok" and Pre["reason_code"] == ""
    assert Pre["n_tests"] == 2
    assert Pre["registry_totals"]["missing"] == 0
    assert Pre["registry_totals"]["total"] == 106


def test_resume_skips_ok_rows_on_rerun(Arena_, tmp_path):
    Cfg = _cfg(tmp_path, MaxCandidates=3)
    First = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="rs1")
    assert First["n_candidates"] == 3 and First["resumed_skipped"] == 0
    Rows1 = len(_evidence(tmp_path))
    Second = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="rs2")
    assert Second["resumed_skipped"] == 3 - Second["n_candidates"]
    assert Second["resumed_skipped"] >= 1
    assert Second["n_candidates"] < 3
    assert len(_evidence(tmp_path)) >= Rows1
    # a candidate that is ok in the store is never evaluated again
    Done = vh.resume_done_keys(tmp_path / "out", "eval")
    assert vh.preflight_check(["Mom_20"], "builtin", tmp_path / "out", "eval")["resume_done_rows"] == len(Done)


def test_walk_folds_short_circuit_when_no_signal(Arena_, tmp_path):
    # 170-row arena: Drawdown_252 window 252 has no finite values in any fold
    vh.run_harness(Arena_, ["Drawdown_252"], _cfg(tmp_path, MaxCandidates=2), RunID="sc1")
    Rows = _evidence(tmp_path)
    assert Rows and all(R["status"] == "no_signal" for R in Rows)
    assert any("short_circuit_no_signal" in (R["detail"] or "") for R in Rows)


def test_too_few_events_gives_no_signal(Arena_, tmp_path):
    vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path, MinEvents=100000, MaxCandidates=2), RunID="r3")
    Rows = _evidence(tmp_path)
    assert Rows and all(R["status"] == "no_signal" for R in Rows)
    Data = json.loads((tmp_path / "sum" / "Mom_20_topx.json").read_text(encoding="utf-8"))
    assert Data["rows"] and all(R["status"] == "no_signal" for R in Data["rows"])
    assert all(R.get("top_x_avg_score") is None for R in Data["rows"])
    assert Data["count_unscored"] == len(Data["rows"])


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


def _write_cli_db(Path_, Arena_, Benchmarks: dict | None = None) -> None:
    import sqlite3
    Conn = sqlite3.connect(Path_)
    Conn.executescript("""
        CREATE TABLE tickers (ticker TEXT PRIMARY KEY, name TEXT, category TEXT, currency TEXT, price_unit TEXT,
            instrument_type TEXT, sector TEXT, benchmark TEXT, peer_group TEXT, excluded INTEGER NOT NULL DEFAULT 0, isin TEXT NOT NULL DEFAULT '');
        CREATE TABLE bars (ticker TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL,
            volume REAL, price_unit TEXT NOT NULL DEFAULT '', row_codes TEXT NOT NULL DEFAULT '', PRIMARY KEY (ticker, interval, ts));
    """)
    for S in Arena_.tickers.values():
        Bench = (Benchmarks or {}).get(S.ticker, "")
        Conn.execute("INSERT INTO tickers (ticker, category, currency, instrument_type, benchmark) VALUES (?, 'Equity', ?, 'stock', ?)",
                     (S.ticker, S.currency, Bench))
        for I in range(len(S)):
            Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?, '1d', ?, ?, ?, ?, ?, 1000, '')",
                         (S.ticker, to_iso(int(S.day[I])),
                          float(S.open[I]), float(S.high[I]), float(S.low[I]), float(S.close[I])))
    Conn.commit()
    Conn.close()


def _cli_args(Db, tmp_path, Tests: str, Extra: list[str] | None = None) -> list[str]:
    return ["--db", str(Db), "--tests", Tests, "--folds", "3", "--horizon-days", "5",
            "--sealed-years", "0.1", "--min-train-days", "25", "--horizon", "5", "--min-move", "0.02",
            "--max-candidates", "2", "--min-events", "5", "--missing-floor", "1.0",
            "--out-dir", str(tmp_path / "out"), "--summary-dir", str(tmp_path / "sum")] + list(Extra or [])


def test_invalid_benchmark_fails_fast_for_benchmark_ids(tmp_path, Arena_, capsys):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    Code = vh.main(_cli_args(Db, tmp_path, "W1_Bench_Vol_Percentile", ["--benchmark", "NOPE"]))
    Err = capsys.readouterr().err
    assert Code == 2
    assert "NOPE" in Err and "zero usable bars" in Err
    assert not (tmp_path / "out").exists()


def test_invalid_benchmark_warns_for_non_benchmark_ids(tmp_path, Arena_, capsys):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20", ["--benchmark", "NOPE"]))
    Cap = capsys.readouterr()
    assert Code == 0
    assert "warning:" in Cap.err and "NOPE" in Cap.err
    assert "benchmark coverage:" in Cap.out and "fallback=--benchmark NOPE" in Cap.out


def test_coverage_log_and_atomic_summary(tmp_path, Arena_, capsys):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20", ["--benchmark", "T0"]))
    Cap = capsys.readouterr()
    assert Code == 0
    assert "benchmark coverage: resolved=4/5 nan=1 fallback=--benchmark T0" in Cap.out
    CovPath = tmp_path / "sum" / "benchmark_coverage.json"
    Cov = json.loads(CovPath.read_text(encoding="utf-8"))
    assert Cov["resolved"] == 4 and Cov["nan"] == 1 and Cov["fallback"] == "T0"
    assert Cov["missing"] == ["T0"]                  # self-benchmark guard
    assert not list((tmp_path / "sum").glob("*.tmp")) and not list((tmp_path / "out").glob("*.tmp"))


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


def _legacy_cli_db(tmp_path, Arena_):
    Db = tmp_path / "database" / "datalayer.sqlite"
    Db.parent.mkdir()
    _write_cli_db(Db, Arena_)
    return Db


def test_main_legacy_db_warns_by_default(tmp_path, Arena_, capsys):
    Db = _legacy_cli_db(tmp_path, Arena_)
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20"))
    Cap = capsys.readouterr()
    assert Code == 0
    assert "warning:" in Cap.err and "legacy database" in Cap.err and "read-only" in Cap.err
    assert (tmp_path / "out" / "evidence.jsonl").is_file()


def test_main_legacy_db_strict_fails_before_writes(tmp_path, Arena_, capsys):
    Db = _legacy_cli_db(tmp_path, Arena_)
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20", ["--strict-db"]))
    Cap = capsys.readouterr()
    assert Code == 1
    assert "strict-db" in Cap.err and "refusing legacy database path" in Cap.err
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "sum").exists()


@pytest.mark.parametrize("TargetArg", ["out", "sum"])
def test_main_rejects_legacy_output_and_summary_symlinks(tmp_path, Arena_, capsys, TargetArg):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    Legacy = tmp_path / "database" / "datalayer.sqlite"
    Legacy.parent.mkdir()
    Legacy.write_text("legacy data", encoding="utf-8")
    Link = tmp_path / TargetArg
    Link.symlink_to(Legacy)
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20"))
    Cap = capsys.readouterr()
    assert Code == 1
    assert "refusing legacy database path as output target" in Cap.err
    assert Legacy.read_text(encoding="utf-8") == "legacy data"
    Other = "sum" if TargetArg == "out" else "out"
    assert not (tmp_path / Other).exists()


def test_partial_breakdown_reports_counts_and_reason_tallies(Arena_, tmp_path):
    vh._STOP.set()
    try:
        Report = vh.run_harness(Arena_, ["Mom_20", "Vol_Ratio"], _cfg(tmp_path, MaxCandidates=2), RunID="pb1")
    finally:
        vh._STOP.clear()
    BD = Report["partial_breakdown"]
    assert BD["incomplete"] and BD["partial"] and BD["stopped"]
    assert BD["missing_summaries_count"] == 2 and Report["missing_summaries_count"] == 2
    assert BD["tests_requested"] == 2 and BD["tests_summarised"] == 0
    assert "resumed_skipped" in BD and "resume_done_rows" in BD
    assert isinstance(BD["skip_reason_tallies"], dict)
    assert "right_censored" in Report["arena_diagnostics"]
    assert "codes_nonempty" in Report["arena_diagnostics"]
    assert isinstance(Report["event_reason_counts"], dict)
    assert "benchmark_coverage" in Report["preflight"]
    # no_signal run surfaces skip reason tallies (not partial, but still reported)
    Report2 = vh.run_harness(Arena_, ["Mom_20"], _cfg(tmp_path / "ns", MinEvents=100000, MaxCandidates=2), RunID="pb2")
    BD2 = Report2["partial_breakdown"]
    assert BD2["skip_reason_tallies"].get("insufficient_events", 0) > 0
    assert not BD2["partial"]


def test_preflight_includes_benchmark_failure_reasons(Arena_):
    Pre = vh.preflight_check(["W1_Bench_Vol_Percentile"], "builtin", None, "eval", Arena_=Arena_)
    assert Pre["status"] == "ok"
    Cov = Pre["benchmark_coverage"]
    assert set(Cov["failure_reasons"]) == set(Arena_.tickers)
    assert all(V == "absent_in_arena" for V in Cov["failure_reasons"].values())
    assert Cov["reason_counts"]["absent_in_arena"] == len(Arena_.tickers)
    assert Cov["fallback_status"] == "none"


def test_main_rejects_legacy_registry_report_target(tmp_path, Arena_, capsys):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    Legacy = tmp_path / "database" / "datalayer.sqlite"
    Legacy.parent.mkdir()
    Legacy.write_text("legacy data", encoding="utf-8")
    Link = tmp_path / "registry_report.json"
    Link.symlink_to(Legacy)
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20", ["--registry-report", str(Link)]))
    Cap = capsys.readouterr()
    assert Code == 1
    assert "refusing legacy database path as output target" in Cap.err
    assert Legacy.read_text(encoding="utf-8") == "legacy data"
    assert not (tmp_path / "out").exists() and not (tmp_path / "sum").exists()


def test_main_writes_valid_registry_report_and_benchmark_failures(tmp_path, Arena_, capsys):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    Reg = tmp_path / "registry.json"
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20", ["--benchmark", "NOPE", "--registry-report", str(Reg)]))
    Cap = capsys.readouterr()
    assert Code == 0
    assert Reg.is_file() and json.loads(Reg.read_text(encoding="utf-8"))["totals"]["total"] == 106
    assert "fallback_status=configured_absent_in_arena" in Cap.out
    Report = json.loads(Cap.out[Cap.out.index("{"):])
    Cov = Report["benchmark_coverage"]
    assert Cov["fallback_requested"] == "NOPE" and Cov["fallback_resolved"] is None
    assert Cov["reason_counts"].get("absent_in_arena", 0) == Cov["nan"]
    assert set(Cov["failure_reasons"]) == set(Arena_.tickers)
    assert Report["preflight"]["benchmark_coverage"]["fallback_status"] == "configured_absent_in_arena"


def test_main_fails_closed_on_output_resolve_oserror(tmp_path, Arena_, capsys):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    LoopA, LoopB = tmp_path / "loop_a", tmp_path / "loop_b"
    LoopA.symlink_to(LoopB)
    LoopB.symlink_to(LoopA)
    Args = _cli_args(Db, tmp_path, "Mom_20")
    Args[Args.index("--out-dir") + 1] = str(LoopA)
    Code = vh.main(Args)
    Cap = capsys.readouterr()
    assert Code == 1
    assert "error:" in Cap.err
    assert not (tmp_path / "sum").exists()


def test_resume_store_rejects_legacy_symlink(tmp_path, Arena_, capsys):
    Db = tmp_path / "t.sqlite"
    _write_cli_db(Db, Arena_)
    Legacy = tmp_path / "database" / "datalayer.sqlite"
    Legacy.parent.mkdir()
    Legacy.write_text("legacy data", encoding="utf-8")
    Out = tmp_path / "out"
    Out.mkdir()
    (Out / st.V2_STORE_NAME).symlink_to(Legacy)
    with pytest.raises(ValueError):
        vh.resume_done_keys(Out, "eval")
    Code = vh.main(_cli_args(Db, tmp_path, "Mom_20"))
    Cap = capsys.readouterr()
    assert Code == 1
    assert "refusing legacy database path as output target" in Cap.err
    assert Legacy.read_text(encoding="utf-8") == "legacy data"
    assert not (tmp_path / "sum").exists()
