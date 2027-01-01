"""Tests for tn_signals: 106-ID coverage, zero lookahead, parity and sign checks."""
from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scan_tests as Legacy
import tn_purpose as stp
import tn_search as vs
import tn_signals as tsig
import tn_store as st
import tune as vh
from tn_arena import Arena, TickerSeries


def _arena(N: int = 900, Seed: int = 7, Start: dt.date = dt.date(2010, 1, 1)) -> Arena:
    Days = np.array([Start.toordinal() + I for I in range(N)], dtype=np.int64)
    Rng = np.random.default_rng(Seed)
    Ret = Rng.normal(0.0004, 0.022, N)
    Close = 100.0 * np.cumprod(1.0 + Ret)
    Op = Close * (1.0 + Rng.normal(0.0, 0.004, N))
    Hi = np.maximum(Op, Close) * (1.0 + np.abs(Rng.normal(0.0, 0.006, N)))
    Lo = np.minimum(Op, Close) * (1.0 - np.abs(Rng.normal(0.0, 0.006, N)))
    S = TickerSeries(
        ticker="T", venue="US", currency="USD", day=Days, open=Op, high=Hi, low=Lo, close=Close,
        volume=Rng.uniform(1000, 5000, N), usable=np.ones(N, dtype=bool),
        quarantine=np.zeros(N, dtype=bool), pre_validation=np.zeros(N, dtype=bool),
        right_censored=np.zeros(N, dtype=bool), era=np.full(N, 2010, dtype=np.int64),
        codes=np.full(N, "", dtype=object),
    )
    return Arena(dates=Days, tickers={"T": S})


def _truncate(Arena_: Arena, EndPos: int) -> Arena:
    S = Arena_.tickers["T"]
    Kw = {}
    for F in ("day", "open", "high", "low", "close", "volume", "usable", "quarantine",
              "pre_validation", "right_censored", "era", "codes"):
        Kw[F] = getattr(S, F)[: EndPos + 1].copy()
    S2 = TickerSeries(**{**S.__dict__, **Kw})
    return Arena(dates=Arena_.dates[: EndPos + 1], tickers={"T": S2})


def _bench_arena(N: int = 900, Seed: int = 7, Start: dt.date = dt.date(2010, 1, 1)) -> Arena:
    """Share T plus an independent benchmark ticker BMK (with periodic shock days)."""
    Days = np.array([Start.toordinal() + I for I in range(N)], dtype=np.int64)
    Rng = np.random.default_rng(Seed)
    Ret = Rng.normal(0.0004, 0.022, N)
    Close = 100.0 * np.cumprod(1.0 + Ret)
    Op = Close * (1.0 + Rng.normal(0.0, 0.004, N))
    Hi = np.maximum(Op, Close) * (1.0 + np.abs(Rng.normal(0.0, 0.006, N)))
    Lo = np.minimum(Op, Close) * (1.0 - np.abs(Rng.normal(0.0, 0.006, N)))
    def _ser(Name: str, C: np.ndarray, O: np.ndarray, H: np.ndarray, L: np.ndarray, Bench: str) -> TickerSeries:
        return TickerSeries(
            ticker=Name, venue="US", currency="USD", benchmark=Bench, day=Days,
            open=O, high=H, low=L, close=C, volume=Rng.uniform(1000, 5000, N),
            usable=np.ones(N, dtype=bool), quarantine=np.zeros(N, dtype=bool),
            pre_validation=np.zeros(N, dtype=bool), right_censored=np.zeros(N, dtype=bool),
            era=np.full(N, 2010, dtype=np.int64), codes=np.full(N, "", dtype=object),
        )
    T = _ser("T", Close, Op, Hi, Lo, "BMK")
    BRet = Rng.normal(0.0002, 0.012, N)
    BRet[::25] = -0.06                                   # periodic benchmark shocks
    BClose = 200.0 * np.cumprod(1.0 + BRet)
    BMK = _ser("BMK", BClose, BClose, BClose * 1.003, BClose * 0.997, "BMK")
    return Arena(dates=Days, tickers={"T": T, "BMK": BMK})


def _truncate_all(Arena_: Arena, EndPos: int) -> Arena:
    Tickers = {}
    for Name, S in Arena_.tickers.items():
        Kw = {}
        for F in ("day", "open", "high", "low", "close", "volume", "usable", "quarantine",
                  "pre_validation", "right_censored", "era", "codes"):
            Kw[F] = getattr(S, F)[: EndPos + 1].copy()
        Tickers[Name] = TickerSeries(**{**S.__dict__, **Kw})
    return Arena(dates=Arena_.dates[: EndPos + 1], tickers=Tickers, benchmark_ticker=Arena_.benchmark_ticker)


def _modify_after(Arena_: Arena, EndPos: int) -> Arena:
    """Copy of the arena with every bar after EndPos altered (price x7, volume x9)."""
    Tickers = {}
    for Name, S in Arena_.tickers.items():
        Kw = {}
        for F in ("day", "open", "high", "low", "close", "volume", "usable", "quarantine",
                  "pre_validation", "right_censored", "era", "codes"):
            Kw[F] = getattr(S, F).copy()
        for F in ("open", "high", "low", "close"):
            Kw[F][EndPos + 1:] *= 7.0
        Kw["volume"][EndPos + 1:] *= 9.0
        Tickers[Name] = TickerSeries(**{**S.__dict__, **Kw})
    return Arena(dates=Arena_.dates.copy(), tickers=Tickers, benchmark_ticker=Arena_.benchmark_ticker)


def test_all_106_ids_have_a_handler_and_none_missing():
    Rep = tsig.registry_report()
    assert Rep["totals"]["total"] == 106
    assert Rep["totals"]["scored"] == 99 and Rep["totals"]["info"] == 7
    assert Rep["totals"]["missing"] == 0
    assert set(tsig.HANDLERS) == set(stp.ALL_IDS)
    assert set(tsig.HANDLERS) == set(vh.BUILTIN_TESTS)


def test_family_report_sums_to_106():
    Rep = tsig.registry_report()
    Total = 0
    for Name, Fam in Rep["families"].items():
        assert set(Fam) == {"mapped", "alias", "missing", "ids"}
        assert len(Fam["ids"]) == Fam["mapped"] + Fam["alias"] + Fam["missing"]
        Total += len(Fam["ids"])
    assert Total == 106


def test_tn_signals_does_not_import_legacy():
    Source = Path(tsig.__file__).read_text(encoding="utf-8")
    Tree = ast.parse(Source)
    Imported = set()
    for Node in ast.walk(Tree):
        if isinstance(Node, ast.Import):
            Imported.update(Alias.name.split(".")[0] for Alias in Node.names)
        elif isinstance(Node, ast.ImportFrom) and Node.module:
            Imported.add(Node.module.split(".")[0])
    assert "scan_tests" not in Imported
    assert "tune" not in Imported


def test_shared_frame_and_series_are_cached():
    Ar = _arena(400)
    A = tsig._frame(Ar, "T")
    B = tsig._frame(Ar, "T")
    assert A is B
    S1 = tsig.shared_series(Ar, "T")
    S2 = tsig.shared_series(Ar, "T")
    assert S1 is S2
    assert set(S1) == {"ret_1", "true_range", "vol_20", "sma_50", "zero_return"}
    assert len(S1["ret_1"]) == 400


def test_frame_cache_key_is_stable_per_arena_and_safe_against_id_reuse():
    A = _arena(400, Seed=1)
    T1 = tsig._frame(A, "T")
    K1 = A.cache_key
    assert T1 is tsig._frame(A, "T")
    del A                                          # old arena may be freed; id() can be reused
    B = _arena(400, Seed=2)
    assert B.cache_key != K1
    T2 = tsig._frame(B, "T")
    assert T2 is not T1
    np.testing.assert_allclose(T2["Close"].to_numpy(), B.tickers["T"].close[:400])
    assert tsig.shared_series(B, "T")["ret_1"].shape[0] == 400


def test_signal_caches_stay_bounded_lru(monkeypatch):
    tsig.clear_signal_caches()
    First = _arena(60, Seed=1)
    FirstKey = First.cache_key
    tsig._frame(First, "T")
    tsig.shared_series(First, "T")
    tsig.series_for(First, "T", "Mom_20", {"n": 20})
    Newest = First
    for I in range(tsig._MAX_ARENA_CACHES + 4):
        Ar = _arena(60, Seed=100 + I)
        tsig._frame(Ar, "T")
        tsig.shared_series(Ar, "T")
        tsig.series_for(Ar, "T", "Mom_20", {"n": 20})
        Newest = Ar
    assert len(tsig._FRAMES) <= tsig._MAX_ARENA_CACHES
    assert len(tsig._SHARED) <= tsig._MAX_ARENA_CACHES
    assert len(tsig._SERIES_CACHE) <= tsig._MAX_SERIES_CACHES
    # most recent arena kept, oldest arena evicted
    assert (Newest.cache_key, "T") in tsig._FRAMES
    assert (FirstKey, "T") not in tsig._FRAMES
    # the separate series cache has its own (higher) bounded LRU cap
    monkeypatch.setattr(tsig, "_MAX_SERIES_CACHES", 5)
    for I in range(12):
        Ar = _arena(60, Seed=500 + I)
        tsig.series_for(Ar, "T", "Mom_20", {"n": 20})
    assert len(tsig._SERIES_CACHE) == 5


def test_clear_signal_caches_removes_only_one_arena():
    tsig.clear_signal_caches()
    A = _arena(120, Seed=1)
    B = _arena(120, Seed=2)
    for Ar in (A, B):
        tsig._frame(Ar, "T")
        tsig.shared_series(Ar, "T")
        tsig.series_for(Ar, "T", "Mom_20", {"n": 20})
    tsig.clear_signal_caches(A.cache_key)
    Caches = (tsig._FRAMES, tsig._SHARED, tsig._SERIES_CACHE)
    assert all(K[0] != A.cache_key for Cache in Caches for K in Cache)
    assert all(K[0] == B.cache_key for Cache in Caches for K in Cache)
    assert (B.cache_key, "T") in tsig._FRAMES
    assert (B.cache_key, "T") in tsig._SHARED
    assert any(K[0] == B.cache_key for K in tsig._SERIES_CACHE)
    tsig.clear_signal_caches()
    assert all(len(Cache) == 0 for Cache in Caches)


def test_every_id_is_computable_and_finite_or_nan():
    Ar = _arena(900)
    for TestID in stp.ALL_IDS:
        V = tsig.signal_at(Ar, "T", 880, TestID, vs.params_default(TestID))
        assert V == V or np.isnan(V)   # float, never raises


def test_zero_lookahead_all_ids_truncation_matches():
    """Value at Pos on the full series equals value on a prefix cut at Pos."""
    Ar = _arena(900)
    Ar2 = _truncate(Ar, 800)
    Bad = []
    for TestID in stp.ALL_IDS:
        P = vs.params_default(TestID)
        a = tsig.signal_at(Ar, "T", 800, TestID, P)
        b = tsig.signal_at(Ar2, "T", 800, TestID, P)
        SameFinite = np.isfinite(a) == np.isfinite(b)
        Close = (not np.isfinite(a)) or abs(a - b) <= 1e-8 * max(1.0, abs(a))
        if not (SameFinite and Close):
            Bad.append((TestID, a, b))
    assert Bad == []


def test_warmup_returns_nan_before_minimum_rows():
    Ar = _arena(40)
    for TestID in ("Drawdown_252", "M7_Bounce_Failure_Freq", "AD1_Max_Return_Z_60", "W1_Vol_Percentile"):
        assert np.isnan(tsig.signal_at(Ar, "T", 30, TestID, vs.params_default(TestID)))


PARITY_IDS = (
    "Mom_20", "Rel_Mom_60", "Dist_SMA_50", "Vol_Ratio", "ATR_Pct", "Trend_SMA50_Falling",
    "T3_Close_Location_Weak", "T_Open_Close_Fade", "M1_Selling_Exhaustion", "M2_Down_Volume_Dryup",
    "M4_Higher_Low", "M5_Failed_Breakdown", "M6_Support_Touches", "M7_Bounce_Failure_Freq",
    "M9_Drawdown_Duration", "M10_Vol_Compression", "M11_Downside_Mom_Divergence",
    "M12_Recovery_Persistence", "M13_Capitulation", "M14_ATR_Floor", "M15_Rebound_Giveback",
    "M17_Recovery_Consistency", "M18_New_Low_Count", "M18_New_Low_Severity", "M20_Recovery_Age",
    "M21_Fall_Recovery_Asymmetry", "M23_Stabilisation", "N1_Mom_Acceleration", "N2_RelStrength_Accel",
    "N3_Range_Compression", "N4_Breakout_Volume", "N5_Breakout_Retention", "N6_Dist_Breakout_ATR",
    "N7_Timeframe_Agreement", "N8_Consecutive_Up", "N9_Trend_Efficiency", "N11_Accel_Exhaustion",
    "N12_False_Breakout_Freq", "N15_Positive_Share_20", "N15_Positive_Share_60",
    "N16_Rows_Above_SMA50", "N17_Momentum_Persistence", "N19_Vol_Adj_Mom", "N20_SMA_Slope_Accel",
    "N21_Trend_Reversal", "N22_ShortLong_Divergence", "O3_Bench_Trend", "O4_Bench_Vol",
    "O6_Rel_Recovery_Speed", "O13_RS_Persistence", "O14_RS_Reversal", "AB2_Drawdown_Percentile",
    "AB3_Drift_Shift", "AB4_Dist_SMA200", "AB4_SMA200_Slope", "AB5_Post_Drop_Bounce",
    "AG1_Amihud_20", "AG1_Amihud_Change", "AG2_UpDown_Volume_20", "AG2_UpDown_Change", "AG5_OBV_Flow_20",
    "AE1_Autocorr_1", "AE1_Variance_Ratio_5", "AE1_Runs_Z", "AE3_Downside_Upside_Vol", "AE10_Return_Z",
    "AE10_Downside_Tail_Freq", "U2_Overhead_Volume_Share", "U3_Round_Number_Dist", "U5_Time_At_Level",
    "U6_Share_Below_Price", "T1_Gap_Direction", "T2_Gap_Fade", "T3_Close_Location", "T4_Range_Expansion",
    "T6_Shadow_Asymmetry", "T8_Reversal_Freq", "T9_Up_Down_Size", "T9_Skew_60", "T10_Gain_Concentration",
    "W1_Vol_Percentile", "W1_Bench_Vol_Percentile", "AC3_Roll_Spread", "AC12_Cost_Share",
    "AC7_Turnover_Ratio", "AC7_Turnover_Persistence", "AC9_Liquidity_Change", "AD1_Max_Return_Z_60",
    "AD8_Zero_Volume_Share", "AD11_Zero_Return_Share", "Z3_Median_Traded_Value", "AC12b_Round_Trip_Cost",
)


def test_builtin_matches_legacy_raw_formula_for_alias_ids():
    Ar = _arena(900)
    Bad = []
    for TestID in PARITY_IDS:
        P = vs.params_default(TestID)
        A = vh.signal_builtin(Ar, "T", 880, TestID, P)
        B = vh.signal_legacy(Ar, "T", 880, TestID, P)
        if not np.isfinite(A) and not np.isfinite(B):
            continue
        if not (np.isfinite(A) and np.isfinite(B) and abs(A - B) <= 1e-6 * max(1.0, abs(B))):
            Bad.append((TestID, A, B))
    assert Bad == []


def test_sign_convention_matches_legacy_for_rel_mom_and_range_pos():
    """V2 returns the raw legacy value; Direction is metadata, not a sign flip."""
    Ar = _bench_arena(900)
    Registry = {T["ID"]: T for T in Legacy.REGISTRY}
    for TestID, P in (("Rel_Mom_60", {"n": 60}), ("Range_Pos_252", {"n": 252})):
        Builtin = vh.signal_builtin(Ar, "T", 880, TestID, P)
        Legacy_ = vh.signal_legacy(Ar, "T", 880, TestID, P)
        assert np.isfinite(Builtin)
        # legacy adapter has no stored Drawdown/Range_Pos columns; the raw
        # rolling formula is the reference. Recompute it directly.
        S = Ar.tickers["T"]
        C = S.close[S.usable][:881]                           # usable rows up to anchor Pos = 880
        B = tsig._frame(Ar, "T")["Bench_Close"].to_numpy()[:881]
        if TestID == "Rel_Mom_60":
            Mom = C[-1] / C[-1 - 60] - 1.0
            BenchChg = B[-1] / B[-1 - 60] - 1.0
            Raw = Mom - BenchChg
            assert Builtin == pytest.approx(Raw, rel=1e-9)
            assert Builtin == pytest.approx(Legacy_, rel=1e-9)
            assert Registry[TestID]["Direction"] == 1
        else:
            W = C[-252:]
            Raw = (C[-1] - W.min()) / (W.max() - W.min())
            assert Builtin == pytest.approx(Raw, rel=1e-9)
            assert Builtin >= 0.0
            assert Registry[TestID]["Direction"] == -1
        # no sign flip: builtin equals the raw formula, legacy Direction is only metadata
        assert isinstance(Legacy_, float)


BENCH_IDS = (
    "Beta_252", "O1_Market_Adj_Recovery", "O2_Beta_Adj_Mom", "O10_Shock_Resilience",
    "O15_Residual_Vol", "O15_Rel_Vol", "O16_Beta_Stability", "AB1_Idiosyncratic_Fall",
)


def test_frame_uses_aligned_real_benchmark_series():
    Ar = _bench_arena(900)
    T = tsig._frame(Ar, "T")
    S, B = Ar.tickers["T"], Ar.tickers["BMK"]
    assert not np.allclose(T["Bench_Close"].to_numpy(), T["Close"].to_numpy())
    assert not (T["Bench_Ret_1"].to_numpy() == 0.0).all()
    # independent as-of alignment by trading date: last BMK close on/before day
    Expected = np.array([B.close[B.day <= D][-1] for D in S.day], dtype=float)
    np.testing.assert_allclose(T["Bench_Close"].to_numpy(), Expected)
    ExpRet = pd.Series(Expected).pct_change().to_numpy()
    np.testing.assert_allclose(T["Bench_Ret_1"].to_numpy(), ExpRet)
    assert np.isnan(T["Bench_Ret_1"].to_numpy()[0])


def test_benchmark_alignment_handles_missing_benchmark_days():
    Ar = _bench_arena(400)
    B = Ar.tickers["BMK"]
    # make the benchmark miss every 7th bar: as-of must use the earlier close
    Keep = np.ones(len(B), dtype=bool)
    Keep[::7] = False
    for F in ("day", "close", "usable"):
        setattr(B, F, getattr(B, F)[Keep].copy())
    T = tsig._frame(Ar, "T")
    Expected = np.array([B.close[B.day <= D][-1] if (B.day <= D).any() else np.nan
                         for D in Ar.tickers["T"].day], dtype=float)
    np.testing.assert_allclose(T["Bench_Close"].to_numpy(), Expected, equal_nan=True)


def test_benchmark_dependent_ids_finite_on_fixture_benchmark():
    Ar = _bench_arena(900)
    Bad = []
    for TestID in BENCH_IDS:
        V = tsig.signal_at(Ar, "T", 880, TestID, vs.params_default(TestID))
        if not np.isfinite(V):
            Bad.append((TestID, V))
    assert Bad == []


def test_benchmark_ids_prefix_invariant_truncate_and_modify():
    Ar = _bench_arena(900)
    Cut = 800
    Trunc = _truncate_all(Ar, Cut)
    Mod = _modify_after(Ar, Cut)
    Bad = []
    for TestID in BENCH_IDS:
        P = vs.params_default(TestID)
        a = tsig.signal_at(Ar, "T", Cut, TestID, P)
        b = tsig.signal_at(Trunc, "T", Cut, TestID, P)
        c = tsig.signal_at(Mod, "T", Cut, TestID, P)
        if not np.isfinite(a):
            Bad.append((TestID, "not_finite", a))
            continue
        Tol = 1e-8 * max(1.0, abs(a))
        if not (np.isfinite(b) and abs(a - b) <= Tol):
            Bad.append((TestID, "truncate", a, b))
        if not (np.isfinite(c) and abs(a - c) <= Tol):
            Bad.append((TestID, "modify", a, c))
    assert Bad == []


def test_missing_benchmark_is_explicit_nan_not_self_benchmark():
    Ar = _arena(900)
    T = tsig._frame(Ar, "T")
    assert np.isnan(T["Bench_Close"].to_numpy()).all()
    assert np.isnan(T["Bench_Ret_1"].to_numpy()).all()
    for TestID in BENCH_IDS:
        assert np.isnan(tsig.signal_at(Ar, "T", 880, TestID, vs.params_default(TestID)))


def test_missing_benchmark_runs_as_no_signal_and_does_not_corrupt_resume(tmp_path):
    Ar = _arena(900)
    Cfg = vh.HarnessConfig(
        OutDir=str(tmp_path / "out"), SummaryDir=str(tmp_path / "sum"), NFolds=3,
        HorizonDays=5, EmbargoDays=2, SealedYears=0.10, MinTrainDays=25, Horizon=5,
        VolWindow=4, KSigma=0.1, MinMove=0.02, TopPct=0.20, MissingFloor=1.0,
        MinEvents=5, MaxCandidates=2, SignalSource="builtin",
    )
    vh.run_harness(Ar, list(BENCH_IDS), Cfg, RunID="nb1")
    Rows = [json.loads(L) for L in (tmp_path / "out" / "evidence.jsonl").read_text().splitlines() if L]
    assert Rows and all(R["status"] == "no_signal" for R in Rows)
    assert any("reason_code=missing_benchmark" in (R.get("detail") or "") for R in Rows)
    assert all(R["status"] != "ok" for R in Rows)
    Topx = json.loads((tmp_path / "sum" / f"{BENCH_IDS[0]}_topx.json").read_text(encoding="utf-8"))
    assert Topx["rows"] and all("missing_benchmark" in (R.get("detail") or "") for R in Topx["rows"])
    Trials = st.V2Store(tmp_path / "out").trials()
    assert Trials and all(T["status"] == "no_signal" for T in Trials)
    assert any("reason_code=missing_benchmark" in (T.get("detail") or "") for T in Trials)
    assert vh.resume_done_keys(tmp_path / "out", "eval") == set()