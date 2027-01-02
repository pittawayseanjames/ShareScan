"""Tests for the V2 tuning sidecar, event cache, reports, promotion and sync."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

import ut_promote
import v2_harness as vh
import v2_search as vs
import v2_tuning as vt
from v2_arena import Arena, TickerSeries
from v2_events import EventConfig, build_events
from v2_outcomes import Costs


# ------------------------------------------------------------ fixtures -------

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


def _frozen(tmp_path: Path) -> Path:
    Db = tmp_path / "database" / "datalayer_frozen.sqlite"
    Db.parent.mkdir(parents=True, exist_ok=True)
    Conn = sqlite3.connect(Db)
    Conn.execute("CREATE TABLE IF NOT EXISTS marker (id INTEGER PRIMARY KEY, note TEXT)")
    Conn.execute("INSERT OR IGNORE INTO marker (id, note) VALUES (1, 'frozen')")
    Conn.commit()
    Conn.close()
    return Db


def _cfg(tmp_path, **Kw) -> vh.HarnessConfig:
    Base = dict(
        OutDir=str(tmp_path / "out"), SummaryDir=str(tmp_path / "sum"),
        NFolds=3, HorizonDays=5, EmbargoDays=2, SealedYears=0.10, MinTrainDays=25,
        Horizon=5, VolWindow=4, KSigma=0.1, MinMove=0.02, TopPct=0.20, MissingFloor=1.0,
        MinEvents=5, MaxCandidates=4, SignalSource="builtin",
    )
    Base.update(Kw)
    return vh.HarnessConfig(**Base)


def _param_db(Db: Path) -> None:
    """Minimal Step-7 parameter schema (parameter_sets / scan_parameters)."""
    Db.parent.mkdir(parents=True, exist_ok=True)
    Conn = sqlite3.connect(Db)
    Conn.executescript("""
        CREATE TABLE IF NOT EXISTS parameter_sets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, version INTEGER NOT NULL,
            description TEXT NOT NULL DEFAULT '', is_default INTEGER NOT NULL DEFAULT 0,
            created_utc TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'draft', UNIQUE (name, version));
        CREATE TABLE IF NOT EXISTS scan_parameters (
            set_id INTEGER NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, value_type TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'setting', min_value REAL, max_value REAL,
            allowed TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (set_id, name)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS bars (ticker TEXT, ts TEXT, close REAL);
        CREATE TABLE IF NOT EXISTS tickers (ticker TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS indicator_state (ticker TEXT, interval TEXT);
    """)
    Conn.execute("INSERT OR IGNORE INTO parameter_sets (id, name, version, description, is_default, created_utc, status) "
                 "VALUES (1, 'default', 1, 'seed', 1, '2026-01-01T00:00:00Z', 'saved')")
    Conn.execute("INSERT OR IGNORE INTO scan_parameters (set_id, name, value, value_type, category, min_value, "
                 "max_value, allowed, source) VALUES (1, 'sma_short_window', '10', 'int', 'window', 1, 1000, '', 'seed')")
    Conn.execute("INSERT OR IGNORE INTO bars (ticker, ts, close) VALUES ('AAA', '2020-01-01', 1.0)")
    Conn.execute("INSERT OR IGNORE INTO tickers (ticker) VALUES ('AAA')")
    Conn.execute("INSERT OR IGNORE INTO indicator_state (ticker, interval) VALUES ('AAA', '1d')")
    Conn.commit()
    Conn.close()


# ------------------------------------------------------------ clone / lock ---

def test_clone_uses_sqlite_backup_and_never_touches_frozen(tmp_path):
    Frozen = _frozen(tmp_path)
    Before = Frozen.read_bytes()
    Tuning = tmp_path / "database" / "tuning_datalayer.sqlite"
    assert vt.ensure_tuning_db(Tuning, Frozen) is True
    assert Tuning.is_file()
    Conn = sqlite3.connect(Tuning)
    assert Conn.execute("SELECT note FROM marker WHERE id=1").fetchone()[0] == "frozen"
    Conn.execute("INSERT INTO marker (id, note) VALUES (2, 'tuning-only')")
    Conn.commit()
    Conn.close()
    assert Frozen.read_bytes() == Before
    # existing tuning DB is kept unless reclone is requested
    assert vt.ensure_tuning_db(Tuning, Frozen) is False
    Conn = sqlite3.connect(Tuning)
    assert Conn.execute("SELECT COUNT(*) FROM marker").fetchone()[0] == 2
    Conn.close()
    # explicit reclone replaces it with a fresh copy
    assert vt.ensure_tuning_db(Tuning, Frozen, Reclone=True) is True
    Conn = sqlite3.connect(Tuning)
    assert Conn.execute("SELECT COUNT(*) FROM marker").fetchone()[0] == 1
    Conn.close()
    assert not list(Tuning.parent.glob("*.tmp"))
    assert not list(Tuning.parent.glob("*.lock"))


def test_clone_lock_blocks_concurrent_collision(tmp_path):
    Frozen = _frozen(tmp_path)
    Tuning = tmp_path / "database" / "tuning_datalayer.sqlite"
    with vt.tuning_lock(Tuning):
        with pytest.raises(vt.TuningLockError):
            vt.clone_frozen_db(Frozen, Tuning)
    assert not (Tuning.parent / "tuning_datalayer.sqlite.lock").exists()


# ------------------------------------------------------------ write guards ---

def test_write_guard_allows_only_tuning_db_and_sidecars(tmp_path):
    Base = tmp_path / "database"
    for Name in ("tuning_datalayer.sqlite", "tuning_datalayer.sqlite-wal", "tuning_datalayer.sqlite-shm"):
        assert vt.assert_tuning_write_target(Base / Name).name == Name
    for Name in ("datalayer.sqlite", "datalayer.sqlite-wal", "datalayer_frozen.sqlite",
                 "v2_store.sqlite", "other.sqlite"):
        with pytest.raises(vt.TuningWriteRefused):
            vt.assert_tuning_write_target(Base / Name)
    with pytest.raises(vt.TuningWriteRefused):
        vt.assert_live_sync_target(Base / "datalayer_frozen.sqlite")
    with pytest.raises(vt.TuningWriteRefused):
        vt.clone_frozen_db(_frozen(tmp_path), Base / "datalayer.sqlite")


# ------------------------------------------------------------ event cache ----

def test_events_config_hash_covers_provenance():
    Cfg = EventConfig(horizon=5)
    Base = vt.events_config_hash(Cfg, source_fingerprint="abc")
    assert Base == vt.events_config_hash(EventConfig(horizon=5), source_fingerprint="abc")
    assert vt.events_config_hash(EventConfig(horizon=6), source_fingerprint="abc") != Base
    assert vt.events_config_hash(Cfg, source_fingerprint="def") != Base
    assert vt.events_config_hash(Cfg, source_fingerprint="abc", fakedata_enabled=True) != Base
    assert vt.events_config_hash(Cfg, source_fingerprint="abc", fakedata_seed=3) != Base
    assert vt.events_config_hash(Cfg, source_fingerprint="abc", venues=["US"]) != Base
    assert vt.events_config_hash(Cfg, source_fingerprint="abc", start_day=1) != Base
    assert vt.events_config_hash(Cfg, source_fingerprint="abc", generator_version="g2") != Base
    assert vt.events_config_hash(Cfg, source_fingerprint="abc", events_schema_version="s2") != Base


def test_event_cache_hit_miss_row_count_and_schema_drift(Arena_, tmp_path):
    Db = tmp_path / "database" / "tuning_datalayer.sqlite"
    Conn = vt.connect_tuning(Db, Create=True)
    try:
        vt.ensure_schema(Conn)
        Cfg = EventConfig(horizon=5, vol_window=4, min_move=0.02)
        ConfigJson = json.dumps(vt._jsonable(Cfg), sort_keys=True, separators=(",", ":"))
        H = vt.events_config_hash(Cfg, source_fingerprint="fp1")
        Built: list[int] = []

        def Builder():
            Built.append(1)
            return build_events(Arena_, Cfg)

        Table, Info = vt.ensure_event_cache(Conn, H, Cfg, Builder, ConfigJson=ConfigJson, SourceFingerprint="fp1")
        assert Info == {"hit": False, "reason": "miss"} and len(Built) == 1
        assert len(Table) > 0
        Cached = Conn.execute("SELECT row_count, status FROM tune_event_runs WHERE config_hash=?", (H,)).fetchone()
        assert Cached["row_count"] == len(Table) and Cached["status"] == "complete"
        assert Conn.execute("SELECT COUNT(*) FROM tune_events WHERE config_hash=?", (H,)).fetchone()[0] == len(Table)

        Table2, Info2 = vt.ensure_event_cache(Conn, H, Cfg, Builder, ConfigJson=ConfigJson, SourceFingerprint="fp1")
        assert Info2 == {"hit": True, "reason": "hit"} and len(Built) == 1
        assert len(Table2) == len(Table)
        assert list(Table2.label) == list(Table.label)

        # corrupt row_count -> lookup reports drift and rebuilds only this config
        Conn.execute("UPDATE tune_event_runs SET row_count=row_count+5 WHERE config_hash=?", (H,))
        Conn.commit()
        Table3, Info3 = vt.ensure_event_cache(Conn, H, Cfg, Builder, ConfigJson=ConfigJson, SourceFingerprint="fp1")
        assert Info3 == {"hit": False, "reason": "row_count_mismatch"} and len(Built) == 2
        assert len(Table3) == len(Table)

        # schema drift -> invalidated and rebuilt
        Conn.execute("UPDATE tune_event_runs SET events_schema_version='old' WHERE config_hash=?", (H,))
        Conn.commit()
        _, Info4 = vt.ensure_event_cache(Conn, H, Cfg, Builder, ConfigJson=ConfigJson, SourceFingerprint="fp1")
        assert Info4 == {"hit": False, "reason": "schema_drift"} and len(Built) == 3

        # explicit rebuild marks reason=rebuild but keeps the row count consistent
        _, Info5 = vt.ensure_event_cache(Conn, H, Cfg, Builder, ConfigJson=ConfigJson, SourceFingerprint="fp1",
                                         Rebuild=True)
        assert Info5 == {"hit": False, "reason": "rebuild"} and len(Built) == 4
        assert Conn.execute("SELECT COUNT(*) FROM tune_events WHERE config_hash=?", (H,)).fetchone()[0] == len(Table)
    finally:
        Conn.close()


# ------------------------------------------------------------ resume ---------

def _seed_run(Conn, RunID, ConfigHash, Source="builtin", Engine="e1", Fake=0, Seed=0):
    vt.start_run(Conn, RunID, ConfigHash, "eval", Source, Engine, bool(Fake), Seed)
    vt.record_scores(Conn, RunID, [
        {"test_id": "Mom_20", "candidate_hash": "h1", "params": {"n": 20}, "fold": 0, "status": "ok",
         "top_x_avg_score": 0.1, "lift": 0.05, "missing_rate": 0.0},
        {"test_id": "Mom_20", "candidate_hash": "h2", "params": {"n": 30}, "fold": 0, "status": "failed"},
        {"test_id": "Mom_20", "candidate_hash": "h3", "params": {"n": 40}, "fold": 0, "status": "no_signal"},
    ])


def test_resume_is_provenance_safe(tmp_path):
    Db = tmp_path / "database" / "tuning_datalayer.sqlite"
    Conn = vt.connect_tuning(Db, Create=True)
    try:
        vt.ensure_schema(Conn)
        _seed_run(Conn, "r1", "cfgA")
        _seed_run(Conn, "r2", "cfgA", Source="legacy")
        _seed_run(Conn, "r3", "cfgA", Engine="e2")
        _seed_run(Conn, "r4", "cfgA", Fake=1, Seed=7)
        _seed_run(Conn, "r5", "cfgB")
        assert vt.resume_done_hashes(Conn, "cfgA", "builtin", "e1") == {"h1"}
        assert vt.resume_done_hashes(Conn, "cfgA", "legacy", "e1") == {"h1"}
        assert vt.resume_done_hashes(Conn, "cfgA", "builtin", "e2") == {"h1"}
        assert vt.resume_done_hashes(Conn, "cfgA", "builtin", "e1", FakedataEnabled=True, FakedataSeed=7) == {"h1"}
        assert vt.resume_done_hashes(Conn, "cfgA", "builtin", "e1", FakedataEnabled=True, FakedataSeed=8) == set()
        assert vt.resume_done_hashes(Conn, "cfgB", "builtin", "e1") == {"h1"}
        assert vt.resume_done_hashes(Conn, "cfgC", "builtin", "e1") == set()
        # RerunFailed keeps failed/no_signal rows out of the done set (only ok resumes).
        assert vt.resume_done_hashes(Conn, "cfgA", "builtin", "e1", RerunFailed=True) == {"h1"}
    finally:
        Conn.close()


# ------------------------------------------------------------ baselines ------

def test_seed_baseline_reads_active_parameter_set(tmp_path):
    Db = tmp_path / "database" / "tuning_datalayer.sqlite"
    _param_db(Db)
    Conn = sqlite3.connect(Db)
    try:
        Active = vt.read_active_parameter_set(Conn)
        assert Active["sma_short_window"] == 10
        Baselines = vt.seed_baseline_params(Conn)
        assert Baselines["Mom_20"] == vs.params_default("Mom_20")
        # an active window value that matches a test window is seeded
        Conn.execute("INSERT OR REPLACE INTO scan_parameters (set_id, name, value, value_type, category, "
                     "min_value, max_value, allowed, source) VALUES (1, 'n', '25', 'int', 'window', 1, 1000, '', 'seed')")
        Conn.commit()
        Conn.execute("INSERT OR REPLACE INTO scan_parameters (set_id, name, value, value_type, category, "
                     "min_value, max_value, allowed, source) VALUES (1, 'short', '25', 'int', 'window', 1, 1000, '', 'seed')")
        Conn.commit()
        Baselines2 = vt.seed_baseline_params(Conn)
        assert Baselines2["Mom_20"]["n"] == 25
        # an active value outside a test's bounds is ignored for that test
        assert Baselines2["Drawdown_252"]["n"] == 252
        assert Baselines2["Vol_Ratio"]["short"] == 25
        assert Baselines2["Vol_Ratio"]["long"] == 60
    finally:
        Conn.close()


# ------------------------------------------------------------ harness tuning -

def test_harness_tuning_normal_run_writes_sidecar_and_summary(Arena_, tmp_path):
    Frozen = _frozen(tmp_path)
    Tuning = tmp_path / "database" / "tuning_datalayer.sqlite"
    Cfg = _cfg(tmp_path, TuningDb=str(Tuning), FrozenDb=str(Frozen))
    Report = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="tr1")
    assert Report["partial"] is False
    assert Report["event_cache"]["hit"] is False
    SummaryPath = tmp_path / "sum" / "run_tr1_summary.json"
    assert SummaryPath.is_file()
    Summary = json.loads(SummaryPath.read_text(encoding="utf-8"))
    assert Summary["partial"] is False and Summary["abort_reason"] == "" and Summary["status"] == "complete"
    Conn = vt.connect_tuning(Tuning)
    try:
        Run = Conn.execute("SELECT * FROM tune_runs WHERE run_id='tr1'").fetchone()
        assert Run["status"] == "complete" and Run["partial"] == 0 and Run["config_hash"]
        assert Conn.execute("SELECT COUNT(*) FROM tune_event_runs").fetchone()[0] == 1
        assert Conn.execute("SELECT COUNT(*) FROM tune_scores WHERE run_id='tr1'").fetchone()[0] > 0
        # no automatic promotion ever happens on exit
        assert Conn.execute("SELECT COUNT(*) FROM tune_promotions").fetchone()[0] == 0
    finally:
        Conn.close()
    # second run reuses the cached event table
    Report2 = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="tr2")
    assert Report2["event_cache"] == {"hit": True, "reason": "hit"}


def test_harness_ctrl_c_writes_partial_summary_and_aborts_run(Arena_, tmp_path, monkeypatch):
    Frozen = _frozen(tmp_path)
    Tuning = tmp_path / "database" / "tuning_datalayer.sqlite"
    Cfg = _cfg(tmp_path, TuningDb=str(Tuning), FrozenDb=str(Frozen))
    Real = vh.run_candidates

    def Interrupt(*Args, **Kw):
        Real(*Args, **Kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(vh, "run_candidates", Interrupt)
    Report = vh.run_harness(Arena_, ["Mom_20"], Cfg, RunID="int1")
    assert Report["partial"] is True and Report["abort_reason"] == "keyboard_interrupt"
    Summary = json.loads((tmp_path / "sum" / "run_int1_summary.json").read_text(encoding="utf-8"))
    assert Summary["partial"] is True and Summary["abort_reason"] == "keyboard_interrupt"
    assert Summary["status"] == "aborted"
    Conn = vt.connect_tuning(Tuning)
    try:
        Run = Conn.execute("SELECT * FROM tune_runs WHERE run_id='int1'").fetchone()
        assert Run["status"] == "aborted" and Run["partial"] == 1 and Run["abort_reason"] == "keyboard_interrupt"
        assert Conn.execute("SELECT COUNT(*) FROM tune_promotions").fetchone()[0] == 0
    finally:
        Conn.close()
    assert not list((tmp_path / "sum").glob("*.tmp"))


# ------------------------------------------------------------ reports --------

def _score_row(TestID, Hash, Params, Fold, Lift, *, Missing=0.0, Hit=False, Status="ok"):
    return {"test_id": TestID, "candidate_hash": Hash, "params": Params, "fold": Fold, "status": Status,
            "top_x_avg_score": Lift + 0.5, "peak_score": Lift + 0.5, "lift": Lift,
            "missing_rate": Missing, "hit_bound": Hit}


def _report_db(tmp_path):
    Db = tmp_path / "database" / "tuning_datalayer.sqlite"
    Conn = vt.connect_tuning(Db, Create=True)
    vt.ensure_schema(Conn)
    H = "cfgH"
    vt.start_run(Conn, "run1", H, "eval", "builtin", "e1", False, 0)
    Rows = []
    # only Mom_20 has a provenance-matched baseline in run1
    for F in (0, 1, 2):
        Rows.append(_score_row("Mom_20", vs.candidate_key("Mom_20", vs.params_default("Mom_20")),
                               vs.params_default("Mom_20"), F, 0.05))
    for F in (0, 1, 2):
        Rows.append(_score_row("Rel_Mom_60", vs.candidate_key("Rel_Mom_60", vs.params_default("Rel_Mom_60")),
                               vs.params_default("Rel_Mom_60"), F, 0.05))
    # Mom_20 candidate above baseline
    for F in (0, 1, 2):
        Rows.append(_score_row("Mom_20", "good", {"n": 25}, F, 0.10))
    # Mom_20 candidate below baseline
    for F in (0, 1, 2):
        Rows.append(_score_row("Mom_20", "low", {"n": 30}, F, 0.02))
    # hit bound candidate
    for F in (0, 1, 2):
        Rows.append(_score_row("Mom_20", "hit", {"n": 40}, F, 0.30, Hit=True))
    # missing rate above floor
    for F in (0, 1, 2):
        Rows.append(_score_row("Mom_20", "miss", {"n": 45}, F, 0.30, Missing=0.9))
    # incomplete fold coverage
    Rows.append(_score_row("Mom_20", "partial", {"n": 50}, 0, 0.30))
    # Vol_Ratio candidate has no provenance-matched baseline in this config
    for F in (0, 1, 2):
        Rows.append(_score_row("Vol_Ratio", "volgood", {"short": 25, "long": 65}, F, 0.20))
    # Rel_Mom_60 is quarantined even though it beats its baseline
    for F in (0, 1, 2):
        Rows.append(_score_row("Rel_Mom_60", "quar", {"n": 65}, F, 0.20))
    vt.record_scores(Conn, "run1", Rows)
    vt.finish_run(Conn, "run1", "complete")
    # a different config run must not provide baselines for run1
    vt.start_run(Conn, "run2", "otherCfg", "eval", "builtin", "e1", False, 0)
    vt.record_scores(Conn, "run2", [
        _score_row("Vol_Ratio", vs.candidate_key("Vol_Ratio", vs.params_default("Vol_Ratio")),
                   vs.params_default("Vol_Ratio"), F, 0.01) for F in (0, 1, 2)
    ])
    vt.finish_run(Conn, "run2", "complete")
    return Conn


def test_report_only_best_and_baseline_gating(tmp_path):
    Conn = _report_db(tmp_path)
    try:
        All = vt.build_run_report(Conn, "run1")
        By = {(E["test_id"], E["candidate_hash"]): E for E in All["candidates"]}
        assert By[("Mom_20", "good")]["status"] == "eligible"
        assert By[("Mom_20", "low")]["status"] == "below_default"
        assert By[("Mom_20", "hit")]["status"] == "blocked_hit_bound"
        assert By[("Mom_20", "miss")]["status"] == "blocked_missing_rate"
        assert By[("Mom_20", "partial")]["status"] == "blocked_fold_coverage"
        assert By[("Vol_Ratio", "volgood")]["status"] == "no_baseline"
        assert By[("Rel_Mom_60", "quar")]["status"] == "quarantined"
        assert "Vol_Ratio" in All["no_baseline_tests"]
        assert "Mom_20" in All["below_default_tests"]
        # only-best keeps only eligible candidates and picks the best per test
        Report = vt.build_run_report(Conn, "run1", OnlyBest=True)
        ByBest = {(E["test_id"], E["candidate_hash"]): E for E in Report["candidates"]}
        assert ByBest[("Mom_20", "good")]["status"] == "eligible"
        assert ("Mom_20", "low") not in ByBest
        assert "Vol_Ratio" in Report["no_baseline_tests"]
        assert [E["test_id"] for E in Report["best"]] == ["Mom_20"]
        assert Report["best"][0]["candidate_hash"] == "good"
        assert all(E["eligible"] for E in Report["candidates"])
        # beats-default keeps all eligible candidates (all tests) and no blocked rows
        Beats = vt.build_run_report(Conn, "run1", BeatsDefault=True)
        assert [E["candidate_hash"] for E in Beats["candidates"]] == ["good"]
        assert len(All["candidates"]) > len(Beats["candidates"])
        # latest run is run2 when no run id is given
        Latest = vt.build_run_report(Conn, None)
        assert Latest["run"]["run_id"] == "run2"
    finally:
        Conn.close()


def test_harness_report_flag_and_only_best(tmp_path, capsys):
    Conn = _report_db(tmp_path)
    Conn.close()
    Tuning = tmp_path / "database" / "tuning_datalayer.sqlite"
    Out = tmp_path / "report.json"
    Code = vh.main(["--report", "--tuning-db", str(Tuning), "--run-id", "run1", "--only-best",
                    "--report-out", str(Out)])
    assert Code == 0
    Data = json.loads(Out.read_text(encoding="utf-8"))
    assert Data["only_best"] is True
    assert [E["test_id"] for E in Data["best"]] == ["Mom_20"]
    assert Data["no_baseline_tests"] == ["Vol_Ratio"]
    assert not list(tmp_path.rglob("*.tmp"))


# ------------------------------------------------------------ promotion -----

def _promotion_db(tmp_path):
    Conn = _report_db(tmp_path)
    # add clean event cache rows so FAKEDATA gate passes
    Conn.execute("INSERT OR REPLACE INTO tune_event_runs (config_hash, created_utc, source_db_fingerprint, "
                 "events_schema_version, config_json, fakedata_enabled, fakedata_seed, row_count, status) "
                 "VALUES ('cfgH', '2026-01-01T00:00:00Z', 'fp', ?, '{}', 0, 0, 0, 'complete')",
                 (vt.EVENTS_SCHEMA_VERSION,))
    Conn.commit()
    return Conn


def test_ut_promote_default_tuning_db_and_from_json_override(tmp_path):
    Conn = _promotion_db(tmp_path)
    Conn.close()
    Tuning = tmp_path / "database" / "tuning_datalayer.sqlite"
    Out1 = tmp_path / "promotion_manifest.json"
    Code = ut_promote.main(["--tuning-db", str(Tuning), "--run-id", "run1", "--out", str(Out1)])
    assert Code == 0
    M1 = json.loads(Out1.read_text(encoding="utf-8"))
    assert M1["schema"] == ut_promote.MANIFEST_SCHEMA
    assert M1["run_id"] == "run1" and M1["counts"]["eligible"] == 1
    Eligible = [E for E in M1["entries"] if E["eligible"]]
    assert Eligible[0]["test_id"] == "Mom_20" and Eligible[0]["params"] == {"n": 25}
    # audit row logged in tune_promotions
    Conn = vt.connect_tuning(Tuning)
    try:
        Row = Conn.execute("SELECT * FROM tune_promotions WHERE manifest_id=?", (M1["manifest_id"],)).fetchone()
        assert Row is not None and Row["run_id"] == "run1" and Row["eligible_count"] == 1
        assert Row["applied_utc"] == ""
    finally:
        Conn.close()

    # --from-json override reads a JSON report instead of the tuning DB
    ReportPath = tmp_path / "report.json"
    Conn = vt.connect_tuning(Tuning)
    try:
        vt.write_run_report(Conn, "run1", ReportPath, OnlyBest=False)
    finally:
        Conn.close()
    Out2 = tmp_path / "manifest_from_json.json"
    Code2 = ut_promote.main(["--from-json", str(ReportPath), "--out", str(Out2),
                             "--tuning-db", str(tmp_path / "missing" / "tuning_datalayer.sqlite")])
    assert Code2 == 0
    M2 = json.loads(Out2.read_text(encoding="utf-8"))
    assert M2["source"] == "json"
    assert [E["test_id"] for E in M2["entries"] if E["eligible"]] == ["Mom_20"]
    assert not list(tmp_path.rglob("*.tmp"))


def test_ut_promote_sync_dry_run_backup_apply_and_rollback(tmp_path):
    Conn = _promotion_db(tmp_path)
    Conn.close()
    Tuning = tmp_path / "database" / "tuning_datalayer.sqlite"
    Live = tmp_path / "database" / "datalayer.sqlite"
    _param_db(Live)
    Frozen = tmp_path / "database" / "datalayer_frozen.sqlite"
    _param_db(Frozen)
    ManifestPath = tmp_path / "promotion_manifest.json"
    assert ut_promote.main(["--tuning-db", str(Tuning), "--run-id", "run1", "--out", str(ManifestPath)]) == 0
    Manifest = json.loads(ManifestPath.read_text(encoding="utf-8"))

    # unapproved sync is refused with a non-zero exit and writes nothing
    assert ut_promote.main(["--sync", "--manifest", str(ManifestPath), "--target-db", str(Live),
                            "--tuning-db", str(Tuning)]) == 2
    assert ut_promote.main(["--tuning-db", str(Tuning), "--run-id", "run1", "--sync",
                            "--target-db", str(Live)]) == 2

    # frozen target is rejected even with approval
    Code = ut_promote.main(["--sync", "--manifest", str(ManifestPath), "--approve",
                            "--target-db", str(Frozen), "--tuning-db", str(Tuning)])
    assert Code == 2

    # dry run validates the plan but changes nothing
    Backups = tmp_path / "backups"
    Code = ut_promote.main(["--sync", "--manifest", str(ManifestPath), "--approve", "--dry-run",
                            "--target-db", str(Live), "--backups-dir", str(Backups), "--tuning-db", str(Tuning)])
    assert Code == 0
    assert not Backups.exists()
    C = sqlite3.connect(Live)
    assert C.execute("SELECT MAX(version) FROM parameter_sets").fetchone()[0] == 1
    C.close()

    # approved sync backs up first and applies via dl_params with provenance
    Code = ut_promote.main(["--sync", "--manifest", str(ManifestPath), "--approve",
                            "--target-db", str(Live), "--backups-dir", str(Backups), "--tuning-db", str(Tuning)])
    assert Code == 0
    BackupsMade = sorted(Backups.glob("pre_sync_*_datalayer.sqlite"))
    assert len(BackupsMade) == 1
    Bank = sqlite3.connect(BackupsMade[0])
    assert Bank.execute("SELECT MAX(version) FROM parameter_sets").fetchone()[0] == 1
    Bank.close()
    C = sqlite3.connect(Live)
    C.row_factory = sqlite3.Row
    Version = C.execute("SELECT MAX(version) FROM parameter_sets").fetchone()[0]
    assert Version == 2
    DefaultRow = C.execute("SELECT id, version, description FROM parameter_sets WHERE is_default=1").fetchone()
    assert DefaultRow["version"] == 2
    assert Manifest["run_id"] in DefaultRow["description"]
    assert Manifest["manifest_hash"] in DefaultRow["description"]
    Param = C.execute("SELECT value, source, note FROM scan_parameters WHERE set_id=? AND name='mom_20_n'",
                      (DefaultRow["id"],)).fetchone()
    assert Param["value"] == "25"
    assert Manifest["run_id"] in Param["source"] and Manifest["manifest_hash"] in Param["note"]
    # untouched tables stay untouched
    assert C.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 1
    assert C.execute("SELECT COUNT(*) FROM tickers").fetchone()[0] == 1
    assert C.execute("SELECT COUNT(*) FROM indicator_state").fetchone()[0] == 1
    C.close()
    # audit row gets applied_utc
    TC = vt.connect_tuning(Tuning)
    Row = TC.execute("SELECT applied_utc FROM tune_promotions WHERE manifest_id=?", (Manifest["manifest_id"],)).fetchone()
    TC.close()
    assert Row["applied_utc"] != ""
    # rollback restores the pre-sync backup
    assert ut_promote.main(["--rollback-from", str(BackupsMade[0]), "--target-db", str(Live)]) == 2
    assert ut_promote.main(["--rollback-from", str(BackupsMade[0]), "--target-db", str(Live), "--approve"]) == 0
    C = sqlite3.connect(Live)
    assert C.execute("SELECT MAX(version) FROM parameter_sets").fetchone()[0] == 1
    C.close()
    assert not list(tmp_path.rglob("*.tmp"))


def test_ut_promote_sync_rejects_invalid_values_loudly(tmp_path):
    Live = tmp_path / "database" / "datalayer.sqlite"
    _param_db(Live)
    Manifest = {
        "schema": ut_promote.MANIFEST_SCHEMA, "manifest_id": "pm-bad", "manifest_hash": "bad",
        "run_id": "rbad", "entries": [
            {"test_id": "Mom_20", "candidate_hash": "x", "params": {"n": 99999}, "eligible": True, "status": "eligible"},
        ],
    }
    Path_ = tmp_path / "bad.json"
    Path_.write_text(json.dumps(Manifest), encoding="utf-8")
    Backups = tmp_path / "backups"
    Code = ut_promote.main(["--sync", "--manifest", str(Path_), "--approve", "--target-db", str(Live),
                            "--backups-dir", str(Backups)])
    assert Code == 3
    C = sqlite3.connect(Live)
    assert C.execute("SELECT MAX(version) FROM parameter_sets").fetchone()[0] == 1
    C.close()
    assert not list(Backups.glob("*")) if Backups.exists() else True
    assert not list(tmp_path.rglob("*.tmp"))
