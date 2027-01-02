"""Invariant tests for CR-FINSCAN-V2-FAKEDATA-001 (FAKEDATA benchmark contract)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tn_arena as ar
import tn_eval as ve
import tn_events as ev
import tn_sensitivity as sens
import tn_signals as tsig
import tn_store as st
import tune as vh
from tn_outcomes import Costs, compute_outcome

SCHEMA = """
CREATE TABLE tickers (ticker TEXT PRIMARY KEY, name TEXT, category TEXT, currency TEXT, price_unit TEXT,
    instrument_type TEXT, sector TEXT, benchmark TEXT, peer_group TEXT, excluded INTEGER NOT NULL DEFAULT 0, isin TEXT NOT NULL DEFAULT '');
CREATE TABLE bars (ticker TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL,
    volume REAL, price_unit TEXT NOT NULL DEFAULT '', row_codes TEXT NOT NULL DEFAULT '', PRIMARY KEY (ticker, interval, ts));
"""


def _business_days(Start: dt.date, Count: int) -> np.ndarray:
    Out, D = [], Start
    while len(Out) < Count:
        if D.weekday() < 5:
            Out.append(D.toordinal())
        D += dt.timedelta(days=1)
    return np.array(Out, dtype=np.int64)


def _series(Ticker: str, Close: np.ndarray, Days: np.ndarray, **Kw) -> ar.TickerSeries:
    Close = np.asarray(Close, dtype=np.float64)
    N = Close.size
    return ar.TickerSeries(
        ticker=Ticker, venue=Kw.pop("venue", "US"), currency=Kw.pop("currency", "USD"),
        benchmark=Kw.pop("benchmark", ""), day=Days,
        open=Close, high=Close * 1.003, low=Close * 0.997, close=Close,
        volume=np.full(N, 1000.0),
        usable=Kw.pop("usable", np.ones(N, dtype=bool)),
        quarantine=Kw.pop("quarantine", np.zeros(N, dtype=bool)),
        pre_validation=Kw.pop("pre_validation", np.zeros(N, dtype=bool)),
        right_censored=np.zeros(N, dtype=bool), era=np.full(N, 2010, dtype=np.int64),
        codes=np.full(N, "", dtype=object),
        fakedata=Kw.pop("fakedata", np.zeros(N, dtype=bool)),
    )


def _arena(Tickers: dict[str, ar.TickerSeries], Days: np.ndarray, **Kw) -> ar.Arena:
    return ar.Arena(dates=Days, tickers=Tickers, **Kw)


def _fakedata_arena_enabled(Seed: int = 0, WithPeer: bool = True, Anchor: bool = True) -> tuple[ar.Arena, int]:
    """Arena whose benchmark has 10 eligible FAKEDATA rows older than 5 years."""
    Days = _business_days(dt.date(2000, 1, 1), 2000)
    N = Days.size
    Fake = np.zeros(N, dtype=bool)
    Fake[300:310] = True                       # cleanly older than last_date - 5 years
    Close = np.arange(100.0, 100.0 + N)
    Usable = np.ones(N, dtype=bool)
    if not Anchor:
        Usable = ~np.ones(N, dtype=bool) | Fake
    Tickers = {
        "BMK": _series("BMK", Close, Days, fakedata=Fake, usable=Usable),
    }
    if WithPeer:
        PeerClose = 50.0 * np.cumprod(1.0 + 0.001 * np.sin(np.arange(N)))
        Tickers["PEER"] = _series("PEER", PeerClose, Days)
    A = _arena(Tickers, Days, fakedata_enabled=True, fakedata_seed=Seed)
    return A, 300


def _make_db(Path_: Path, RecentFake: bool = False) -> None:
    Days = _business_days(dt.date(2000, 1, 1), 2000)
    Conn = sqlite3.connect(Path_)
    Conn.executescript(SCHEMA)
    Conn.execute("INSERT INTO tickers (ticker, category, currency, instrument_type, benchmark) VALUES ('AAA', 'Equity', 'USD', 'stock', 'BMK')")
    Conn.execute("INSERT INTO tickers (ticker, category, currency, instrument_type, benchmark, excluded) VALUES ('BMK', 'Equity', 'USD', 'stock', 'BMK', 1)")
    for I, Day in enumerate(Days):
        Ts = dt.date.fromordinal(int(Day)).isoformat()
        Close = 10.0 + I * 0.02
        Code = ""
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES ('AAA','1d',?,?,?,?,?,1000,'') ",
                     (Ts, Close, Close + 1, Close - 1, Close))
        BCode = "FAKEDATA" if I < 20 else ""
        if I == 5:
            BCode = "FAKEDATA;BAD_TICK"          # quarantine wins over FAKEDATA
        if RecentFake and I >= len(Days) - 5:
            BCode = "FAKEDATA"
        Conn.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES ('BMK','1d',?,?,?,?,?,1000,?)",
                     (Ts, Close, Close + 1, Close - 1, Close, BCode))
    Conn.commit()
    Conn.close()


# 1. Schema and persistence ---------------------------------------------------

def test_no_schema_change_and_fakedata_never_persisted(tmp_path):
    Db = tmp_path / "t.sqlite"
    _make_db(Db)
    Before = hashlib.sha256(Db.read_bytes()).hexdigest()
    Conn = sqlite3.connect(Db)
    ColsBefore = [tuple(R) for R in Conn.execute("PRAGMA table_info(bars)")]
    Conn.close()
    A = ar.load_snapshot(Db, FakeData=True, FakeDataSeed=3)
    assert A.fakedata_enabled and A.fakedata_audit
    assert hashlib.sha256(Db.read_bytes()).hexdigest() == Before
    Conn = sqlite3.connect(Db)
    ColsAfter = [tuple(R) for R in Conn.execute("PRAGMA table_info(bars)")]
    Codes = [R[0] for R in Conn.execute("SELECT row_codes FROM bars WHERE ticker='BMK' ORDER BY ts LIMIT 20")]
    Conn.close()
    assert ColsAfter == ColsBefore
    assert all("FAKEDATA" in C for C in Codes)     # row-state preserved, nothing promoted
    assert "BMK" in A.fakedata_series               # synthesis is in memory only
    assert len(A.fakedata_series["BMK"]) == len(A.tickers["BMK"])


# 2. Default exclusion and CLI opt-in ----------------------------------------

def test_default_excludes_fakedata_and_cli_fake_is_opt_in(tmp_path):
    Db = tmp_path / "t.sqlite"
    _make_db(Db, RecentFake=True)
    Plain = ar.load_snapshot(Db)
    assert Plain.fakedata_enabled is False and not Plain.fakedata_series
    assert not Plain.tickers["BMK"].usable[:20].any()
    assert not Plain.tickers["BMK"].usable[-5:].any()
    assert Plain.tickers["BMK"].usable[25:].any()
    assert ar.benchmark_diagnostics(Plain, "AAA")["reason"] == ar.BENCHMARK_REASON_FAKEDATA
    Fake = ar.load_snapshot(Db, FakeData=True, FakeDataSeed=1)
    assert Fake.fakedata_enabled is True
    assert Fake.tickers["BMK"].usable[:5].all()      # eligible older rows readable
    assert Fake.tickers["BMK"].usable[6:20].all()
    assert not Fake.tickers["BMK"].usable[5]         # quarantine wins
    assert not Fake.tickers["BMK"].usable[-5:].any() # recent scanner-era rows stay out
    Args = vh.parse_args(["--db", "x.sqlite"])
    assert Args.fake is False and vh.config_from_args(Args).FakeData is False
    Args2 = vh.parse_args(["--db", "x.sqlite", "--fake", "--seed", "7"])
    assert Args2.fake is True and vh.config_from_args(Args2).FakeData is True
    assert not hasattr(Args, "course")
    # --fake does not touch legacy ut_tune.py.
    assert "FAKEDATA" not in Path(vh.__file__).with_name("ut_tune.py").read_text(encoding="utf-8")


# 3. Cutoff and quarantine precedence ----------------------------------------

def test_cutoff_boundary_and_missing_reference_fail_closed(tmp_path):
    Ref = ar.to_day("2025-01-01")
    Cut = ar.fakedata_cutoff_day(Ref)
    assert Cut == ar.to_day("2020-01-01")
    assert ar.fakedata_eligible_mask(np.array([ar.to_day("2019-12-31"), Cut]), Ref).tolist() == [True, False]
    assert ar.fakedata_cutoff_day(None) is None
    assert ar.fakedata_cutoff_day(0) is None
    assert not ar.fakedata_eligible_mask(np.array([Cut - 10, Cut]), None).any()
    Db = tmp_path / "t.sqlite"
    _make_db(Db, RecentFake=True)
    A = ar.load_snapshot(Db, FakeData=True, FakeDataSeed=0)
    assert not A.tickers["BMK"].usable[-5:].any()
    # Quarantine always wins over FAKEDATA eligibility.
    assert A.tickers["BMK"].quarantine[5] and not A.tickers["BMK"].usable[5]
    # Pre-validation always wins over FAKEDATA eligibility.
    Pre = ar.load_snapshot(Db, ValidatedFrom=dt.date.fromordinal(int(A.tickers["BMK"].day[30])).isoformat(),
                           FakeData=True)
    assert Pre.tickers["BMK"].pre_validation[:20].all()
    assert not Pre.tickers["BMK"].usable[:20].any()


# 4. Determinism and no lookahead --------------------------------------------

def test_fakedata_synthesis_is_deterministic_and_no_lookahead():
    A1, Pos = _fakedata_arena_enabled(Seed=11)
    Info1 = ar.synthesize_fakedata_benchmark(A1, "BMK", Seed=11)
    A2, _ = _fakedata_arena_enabled(Seed=11)
    Info2 = ar.synthesize_fakedata_benchmark(A2, "BMK", Seed=11)
    assert Info1["mode"] == Info2["mode"] == ar.FAKEDATA_MODE_PROXY
    np.testing.assert_allclose(Info1["series"], Info2["series"], equal_nan=True)
    # Change future peer bars after the last eligible FAKEDATA row: prior output must not change.
    A3, _ = _fakedata_arena_enabled(Seed=11)
    P = A3.tickers["PEER"]
    P.close[Pos + 20:] *= 3.0
    Info3 = ar.synthesize_fakedata_benchmark(A3, "BMK", Seed=11)
    np.testing.assert_allclose(Info1["series"][: Pos + 10], Info3["series"][: Pos + 10], equal_nan=True)
    # Different seed changes fallback output but not the proxy calculation.
    Info4 = ar.synthesize_fakedata_benchmark(A1, "BMK", Seed=12)
    np.testing.assert_allclose(Info1["series"], Info4["series"], equal_nan=True)


# 5. Gaps, halts, and zero-usable window censoring ---------------------------

def test_gap_halt_preserved_and_zero_usable_window_censored():
    A, Pos = _fakedata_arena_enabled(Seed=2)
    B = A.tickers["BMK"]
    B.usable[Pos + 1] = False                  # halt inside the FAKEDATA run
    Info = ar.synthesize_fakedata_benchmark(A, "BMK", Seed=2)
    assert np.isnan(Info["series"][Pos + 1])
    assert np.isfinite(Info["series"][Pos]) and np.isfinite(Info["series"][Pos + 2])
    A2, _ = _fakedata_arena_enabled(Seed=2)
    A2.tickers["BMK"].usable[Pos + 1] = False
    A2.tickers["SHARE"] = _series("SHARE", np.arange(100.0, 100.0 + A2.dates.size), A2.dates, benchmark="BMK")
    # Exact-day synthetic alignment: the halt day must be NaN, not forward-filled.
    Val = ar.benchmark_close(A2, "SHARE", A2.tickers["SHARE"].day[[Pos, Pos + 1, Pos + 2]])
    assert Val is not None and np.isfinite(Val[0]) and np.isnan(Val[1]) and np.isfinite(Val[2])
    # Event tag: 0 usable forward bars is censored and never CLEAN.
    Days = _business_days(dt.date(2020, 1, 1), 12)
    Close = 100.0 * (1.02 ** np.arange(12))
    Fake = np.zeros(12, dtype=bool)
    Fake[[1, 7, 8, 9, 10, 11]] = True
    S = _series("S", Close, Days, fakedata=Fake)
    T = ev.build_events(_arena({"S": S}, Days), ev.EventConfig(horizon=5, vol_window=4, k_sigma=0.1, min_move=0.02))
    Tag = {(int(P), str(Tag)) for P, Tag in zip(T.anchor_pos.tolist(), T.fakedata_tag.tolist())}
    assert (0, ev.FAKEDATA_PARTIAL) in Tag          # 1 of 5 forward bars is FAKEDATA
    assert (1, ev.FAKEDATA_CLEAN) in Tag
    assert (6, ev.FAKEDATA_FULL) in Tag             # 5 of 5 = 100% >= 80%
    assert (11, ev.FAKEDATA_CENSORED) in Tag
    Row = T[T.anchor_pos == 11]
    assert bool(Row.censored[0]) and T.fakedata_tag_counts()[ev.FAKEDATA_CENSORED] >= 1
    assert not bool(T.accept_eligible_mask()[T.anchor_pos == 11].any())


# 6. Scanner masking versus tuning read-only access --------------------------

def test_scanner_masks_fakedata_before_numeric_reads():
    Days = _business_days(dt.date(2000, 1, 1), 2000)
    N = Days.size
    Fake = np.zeros(N, dtype=bool)
    Fake[300:310] = True
    Share = _series("S", np.arange(100.0, 100.0 + N), Days, benchmark="BMK")
    Bench = _series("BMK", np.arange(200.0, 200.0 + N), Days, fakedata=Fake)
    A = _arena({"S": Share, "BMK": Bench}, Days, fakedata_enabled=True, fakedata_seed=0)
    ar.apply_fakedata_synthesis(A)
    # Scanner path ignores --fake and masks the benchmark before the frame is built.
    Frame = tsig._frame(A, "S")
    assert np.isnan(Frame["Bench_Close"].to_numpy()).all()
    P = vh.tsig.params_default("Rel_Mom_60") if hasattr(vh.tsig, "params_default") else {"n": 60}
    Val = tsig.signal_at(A, "S", 320, "Rel_Mom_60", {"n": 60})
    assert np.isnan(Val)
    assert ar.benchmark_close(A, "S", A.tickers["S"].day[[300, 301]], AllowFakeData=False) is None
    # Tuning read-only path can use the synthesized benchmark values in memory.
    TuneVal = ar.benchmark_close(A, "S", A.tickers["S"].day[[300, 301]], AllowFakeData=True)
    assert TuneVal is not None and np.isfinite(TuneVal).all()
    # A FAKEDATA share anchor is masked in scanner signal reads even when usable.
    FakeShare = _series("FS", np.arange(100.0, 100.0 + N), Days)
    FakeShare.fakedata[50] = True
    A2 = _arena({"FS": FakeShare}, Days, fakedata_enabled=True)
    assert np.isnan(tsig.signal_at(A2, "FS", 50, "Mom_20", {"n": 20}))
    Frame2 = tsig._frame(A2, "FS")
    assert Frame2.shape[0] == N - 1


# 7. Event gating, freeze, subset, Stage 3 and cluster counts ----------------

def test_event_tags_freeze_subset_and_accept_ledger_gates():
    Days = _business_days(dt.date(2020, 1, 1), 12)
    Close = 100.0 * (1.02 ** np.arange(12))
    Fake = np.zeros(12, dtype=bool)
    Fake[[1, 7, 8, 9, 10, 11]] = True
    S = _series("S", Close, Days, fakedata=Fake)
    T = ev.build_events(_arena({"S": S}, Days), ev.EventConfig(horizon=5, vol_window=4, k_sigma=0.1, min_move=0.02))
    with pytest.raises(ValueError):
        T.fakedata_tag[0] = "X"
    Sub = T.subset(T.anchor_pos == 6)
    assert Sub.fakedata_tag.tolist() == [ev.FAKEDATA_FULL]
    assert not Sub.accept_eligible_mask().any()
    CleanValid = T.valid_mask() & (T.fakedata_tag == ev.FAKEDATA_CLEAN)
    assert np.array_equal(T.accept_eligible_mask(), CleanValid)
    Good = {"effective_count": 30, "trials_count": 5, "oos_expectancy": 0.05, "val_test_retention": 0.60}
    assert ve.evaluate_stage3_gate(Good)["verdict"] == ve.ACCEPT
    for Tag in (ev.FAKEDATA_PARTIAL, ev.FAKEDATA_FULL):
        Out = ve.evaluate_stage3_gate(dict(Good, fakedata_tag=Tag))
        assert Out["verdict"] == ve.PROVISIONAL and "fakedata_not_accept_eligible" in Out["reasons"]
        assert Out["checks"]["fakedata_clean"] is False
    CleanOut = ve.evaluate_stage3_gate(dict(Good, fakedata_tag=ev.FAKEDATA_CLEAN))
    assert CleanOut["verdict"] == ve.ACCEPT
    DF = pd.DataFrame({
        "rule_id": ["R"] * 4, "ticker": ["T"] * 4,
        "trade_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
        "signal_fires": [True, True, True, True], "counted_independent": [True] * 4,
        "fakedata_tag": [ev.FAKEDATA_CLEAN, ev.FAKEDATA_PARTIAL, ev.FAKEDATA_FULL, ev.FAKEDATA_CENSORED],
    })
    C = ve.compute_cluster_counts(DF)
    assert C["raw_count"] == 4
    assert C["post_cooldown_count"] == 1 and C["effective_count"] == 1
    assert C["fakedata_excluded_count"] == 3


# 8. Cache isolation and atomic I/O ------------------------------------------

def test_cache_keys_diverge_on_fakedata_provenance_and_atomic_guard(tmp_path, monkeypatch):
    Days = _business_days(dt.date(2010, 1, 1), 100)
    S = _series("S", np.arange(1.0, 101.0), Days)
    A = _arena({"S": S}, Days)
    Cfg = vh.HarnessConfig(OutDir=str(tmp_path / "o"), SummaryDir=str(tmp_path / "s"))
    K0 = vh.tuning_cache_key(A, Cfg)
    assert vh.tuning_cache_key(A, vh.HarnessConfig(OutDir=str(tmp_path / "o"), SummaryDir=str(tmp_path / "s"), FakeData=True)) != K0
    assert vh.tuning_cache_key(A, vh.HarnessConfig(OutDir=str(tmp_path / "o"), SummaryDir=str(tmp_path / "s"), Seed=9)) != K0
    K1 = A.cache_key
    A.fakedata_enabled = True
    assert A.cache_key != K1
    K2 = A.cache_key
    A.fakedata_generator_version = "other_version"
    assert A.cache_key != K2
    K3 = A.cache_key
    A.fakedata_audit = {"S": {"mode": ar.FAKEDATA_MODE_PROXY, "eligible_bars": 2}}
    assert A.cache_key != K3 and vh.tuning_cache_key(A, Cfg) != K0
    # Unsafe legacy target is rejected before any .tmp file is created.
    Legacy = tmp_path / "database" / "datalayer.sqlite"
    Legacy.parent.mkdir()
    Legacy.write_text("legacy data", encoding="utf-8")
    Link = tmp_path / "out.json"
    Link.symlink_to(Legacy)
    Created = {"n": 0}
    RealOpen = open

    def CountingOpen(*Args, **Kw):
        Created["n"] += 1
        return RealOpen(*Args, **Kw)

    monkeypatch.setattr("builtins.open", CountingOpen)
    with pytest.raises(ValueError):
        st.atomic_write_json(Link, {"x": 1})
    assert Created["n"] == 0
    assert not list(tmp_path.rglob("*.tmp"))
    assert Legacy.read_text(encoding="utf-8") == "legacy data"


# 9. Test runner and authority resolution ------------------------------------

def test_active_runner_targets_tests_and_authoritative_modules_exist():
    Root = Path(ar.__file__).resolve().parent
    Ini = (Root / "pytest.ini").read_text(encoding="utf-8")
    assert "testpaths = tests" in Ini
    assert sorted(P.name for P in (Root / "tests").glob("test_tn_*.py"))
    for Name in ("tune.py", "tn_arena.py", "tn_events.py", "tn_signals.py", "tn_store.py", "tn_sensitivity.py"):
        assert (Root / Name).is_file()


# 10. Docs reference gate -----------------------------------------------------

def test_docs_reference_names_active_modules_and_sharescan_label():
    Text = Path(ar.__file__).resolve().parent.joinpath("docs", "_reference.txt").read_text(encoding="utf-8")
    for Name in ("tune.py", "tn_arena.py", "tn_events.py", "tn_outcomes.py", "tn_signals.py",
                 "tn_search.py", "tn_store.py", "tn_eval.py", "tn_sensitivity.py", "tn_purpose.py"):
        assert Name in Text, Name
    assert "FinScan" not in Text and "ShareScan" in Text


# 11. Baseline parity when fakedata is off -----------------------------------

def test_no_fake_preserves_baseline_parity(tmp_path):
    CleanDb = tmp_path / "clean.sqlite"
    FakeDb = tmp_path / "fake.sqlite"
    _make_db(CleanDb)
    _make_db(FakeDb)
    # Baseline: the first 20 BMK rows are unavailable bad rows, as in default
    # no-fake loading where all FAKEDATA rows are excluded from usable data.
    Conn = sqlite3.connect(CleanDb)
    Conn.execute("UPDATE bars SET row_codes='BAD_TICK' WHERE ticker='BMK' AND row_codes LIKE '%FAKEDATA%'")
    Conn.commit()
    Conn.close()
    Plain = ar.load_snapshot(FakeDb)
    Base = ar.load_snapshot(CleanDb)
    for T in ("AAA", "BMK"):
        assert np.array_equal(Plain.tickers[T].usable, Base.tickers[T].usable)
    Cfg = ev.EventConfig(horizon=5, vol_window=4, k_sigma=0.1, min_move=0.02)
    T1 = ev.build_events(Plain, Cfg)
    T2 = ev.build_events(Base, Cfg)
    assert np.array_equal(T1.label, T2.label)
    assert np.array_equal(T1.censored, T2.censored)
    assert np.array_equal(T1.fakedata_tag, T2.fakedata_tag)
    assert ev.FAKEDATA_PARTIAL not in T1.fakedata_tag.tolist()
    assert ev.FAKEDATA_FULL not in T1.fakedata_tag.tolist()


# 12. Fallback audit and proxy-to-fallback transitions -----------------------

def test_fallback_audit_modes_and_fx_alignment():
    A, Pos = _fakedata_arena_enabled(Seed=4, WithPeer=True)
    ProxyInfo = ar.apply_fakedata_synthesis(A)["BMK"]
    assert ProxyInfo["mode"] == ar.FAKEDATA_MODE_PROXY and ProxyInfo["proxy_peers"] == ["PEER"]
    assert ProxyInfo["generator_version"] == ar.FAKEDATA_GENERATOR_VERSION
    # Peer with another currency is not a valid proxy -> deterministic fallback.
    A2, _ = _fakedata_arena_enabled(Seed=4, WithPeer=False)
    A2.tickers["FXPEER"] = _series("FXPEER", np.arange(10.0, 410.0), A2.dates, currency="GBP")
    Info2 = ar.synthesize_fakedata_benchmark(A2, "BMK", Seed=4)
    assert Info2["mode"] == ar.FAKEDATA_MODE_FALLBACK and Info2["proxy_peers"] == []
    Info2b = ar.synthesize_fakedata_benchmark(A2, "BMK", Seed=4)
    np.testing.assert_allclose(Info2["series"], Info2b["series"], equal_nan=True)
    Info2c = ar.synthesize_fakedata_benchmark(A2, "BMK", Seed=5)
    assert not np.allclose(Info2["series"][Pos:Pos + 10], Info2c["series"][Pos:Pos + 10], equal_nan=True)
    # No clean pre-cutoff anchor -> anchor_100 mode.
    A3, _ = _fakedata_arena_enabled(Seed=4, WithPeer=False, Anchor=False)
    Info3 = ar.synthesize_fakedata_benchmark(A3, "BMK", Seed=4)
    assert Info3["mode"] == ar.FAKEDATA_MODE_ANCHOR_100 and Info3["anchor"] == 100.0
    assert Info3["anchor_day"] is None
    Audit = ar.apply_fakedata_synthesis(A3)
    assert Audit["BMK"]["mode"] == ar.FAKEDATA_MODE_ANCHOR_100
    # Sensitivity slice preserves FAKEDATA provenance and scan_skipped.
    ar.apply_fakedata_synthesis(A2)
    A2.scan_skipped["BMK"] = "quarantined"
    Sub = sens.slice_arena(A2)
    assert Sub.fakedata_enabled is True and Sub.fakedata_seed == 4
    assert Sub.fakedata_audit and "BMK" in Sub.fakedata_series
    assert Sub.scan_skipped == {"BMK": "quarantined"}
