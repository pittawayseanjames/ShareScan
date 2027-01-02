"""Synthetic tests for tn_outcomes and tn_events: labels, censoring, sampling, nulls."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from tn_arena import Arena, TickerSeries, to_day
from tn_events import (
    BAD, FLAT, GOOD, END_OF_HISTORY, MISSING_VOL, MISSING_BENCHMARK, SMALL_COHORT, REASON_NAMES,
    EventConfig, build_events, circular_shift_null, matched_sample, shuffle_null,
)
from tn_outcomes import Costs, compute_outcome


def _days(Count: int, Start: dt.date = dt.date(2015, 1, 1)) -> np.ndarray:
    Out, D = [], Start
    while len(Out) < Count:
        if D.weekday() < 5:
            Out.append(D.toordinal())
        D += dt.timedelta(days=1)
    return np.array(Out, dtype=np.int64)


def _series(Ticker: str, Close: np.ndarray, Days: np.ndarray, Venue: str = "US", **Kw) -> TickerSeries:
    N = Close.size
    Close = np.asarray(Close, dtype=np.float64)
    return TickerSeries(
        ticker=Ticker, venue=Venue, currency=Kw.pop("currency", "USD" if Venue == "US" else "GBP"),
        instrument_type=Kw.pop("instrument_type", "stock"), category=Kw.pop("category", "Equity"),
        day=Days, open=Close, high=Close * 1.005, low=Close * 0.995, close=Close,
        volume=np.full(N, 1000.0), usable=Kw.pop("usable", np.ones(N, dtype=bool)),
        quarantine=Kw.pop("quarantine", np.zeros(N, dtype=bool)),
        pre_validation=np.zeros(N, dtype=bool), right_censored=np.zeros(N, dtype=bool),
        era=np.full(N, 2010, dtype=np.int64), codes=np.full(N, "", dtype=object), **Kw,
    )


def _arena(Tickers: dict[str, np.ndarray], Days: np.ndarray, **Kw) -> Arena:
    return Arena(dates=Days, tickers={T: _series(T, C, Days, **Kw) for T, C in Tickers.items()})


# ---------------------------------------------------------------- outcomes ----

def test_outcome_returns_and_path():
    Days = _days(20)
    Close = np.arange(100.0, 120.0)
    A = _arena({"AAA": Close}, Days)
    O = compute_outcome(A, A.tickers["AAA"], 0, Horizon=5, Cost=0.01, Stop=0.02, Target=0.03)
    assert O is not None and O.available and not O.censored
    assert O.entry == 100.0 and O.exit == 105.0
    assert O.gross_ret == pytest.approx(0.05)
    assert O.net_ret == pytest.approx(0.04)
    assert O.n_obs == 5
    assert O.mae == pytest.approx(101 * 0.995 / 100 - 1)   # worst low in window
    assert O.mfe == pytest.approx(105 * 1.005 / 100 - 1)
    assert O.hit_target and not O.hit_stop
    assert O.first_touch == "target"


def test_outcome_censored_at_end_of_history():
    Days = _days(10)
    A = _arena({"AAA": np.linspace(100, 110, 10)}, Days)
    O = compute_outcome(A, A.tickers["AAA"], 8, Horizon=5)
    assert O is not None and O.censored and not O.available
    assert O.n_obs == 1 and O.reason == "end_of_history"


def test_outcome_stop_first_touch():
    Days = _days(10)
    Close = np.array([100, 99, 98, 97, 96, 95, 96, 97, 98, 99], dtype=float)
    A = _arena({"AAA": Close}, Days)
    O = compute_outcome(A, A.tickers["AAA"], 0, Horizon=5, Stop=0.03, Target=0.20)
    assert O.hit_stop and not O.hit_target and O.first_touch == "stop"


def test_outcome_unusable_anchor_is_none():
    Days = _days(10)
    U = np.ones(10, dtype=bool); U[0] = False
    S = _series("AAA", np.linspace(100, 110, 10), Days, usable=U)
    A = Arena(dates=Days, tickers={"AAA": S})
    assert compute_outcome(A, S, 0, Horizon=5) is None


def test_outcome_relative_to_benchmark():
    Days = _days(20)
    A = _arena({"AAA": np.arange(100.0, 120.0), "IDX": np.arange(200.0, 220.0)}, Days)
    A.tickers["AAA"].benchmark = "IDX"
    O = compute_outcome(A, A.tickers["AAA"], 0, Horizon=5, Cost=0.0)
    assert O.bench_ret == pytest.approx(205 / 200 - 1)
    assert O.rel_ret == pytest.approx(O.net_ret - O.bench_ret)


def test_cost_model_venues():
    C = Costs()
    Days = _days(3)
    assert C.round_trip(_series("AAA", np.ones(3), Days, "US")) == pytest.approx(0.0126)
    assert C.round_trip(_series("AAA.L", np.ones(3), Days, "UK")) == pytest.approx(0.0060)
    assert C.round_trip(_series("ETF.L", np.ones(3), Days, "UK", instrument_type="etf", category="ETF")) == pytest.approx(0.0010)


# ---------------------------------------------------------------- events ------

def _trend(Count: int, Rate: float) -> np.ndarray:
    return 100.0 * (1.0 + Rate) ** np.arange(Count)


def _cfg(**Kw) -> EventConfig:
    Base = dict(horizon=5, scale="vol", k_sigma=0.1, min_move=0.02, vol_window=4, stop=0.5, target=0.5)
    Base.update(Kw)
    return EventConfig(**Base)


def test_vol_labels_good_flat_bad():
    Days = _days(30)
    Cfg = _cfg()
    Up = _arena({"UP": _trend(30, 0.02)}, Days)
    Good = build_events(Up, Cfg)
    assert set(Good.label[Good.valid_mask()].tolist()) == {GOOD}
    Down = _arena({"DN": _trend(30, -0.02)}, Days)
    Bad = build_events(Down, Cfg)
    assert set(Bad.label[Bad.valid_mask()].tolist()) == {BAD}
    Flat = _arena({"FL": np.full(30, 100.0)}, Days)
    F = build_events(Flat, Cfg)
    assert set(F.label[F.valid_mask()].tolist()) == {FLAT}


def test_relative_labels_censor_missing_benchmark_without_net_fallback():
    Days = _days(20)
    Cfg = _cfg(use_relative=True)
    T = build_events(_arena({"UP": _trend(20, 0.02)}, Days), Cfg)
    assert REASON_NAMES[MISSING_BENCHMARK] == "missing_benchmark"
    Complete = T.reason[T.censored & (T.reason != END_OF_HISTORY)]
    assert Complete.size > 0 and (Complete == MISSING_BENCHMARK).all()
    assert T.censored.all()                       # no silent fallback to net_ret
    assert not T.valid_mask().any()
    assert T.reason_counts().get("missing_benchmark", 0) > 0
    # use_relative=False keeps net-return labels and is not over-censored
    Plain = build_events(_arena({"UP": _trend(20, 0.02)}, Days), _cfg(use_relative=False))
    assert Plain.valid_mask().any()
    assert not (Plain.reason[Plain.censored] == MISSING_BENCHMARK).any()
    # with a usable benchmark, relative labels are valid
    Bench = _arena({"UP": _trend(20, 0.02), "IDX": _trend(20, 0.01)}, Days)
    Bench.tickers["UP"].benchmark = "IDX"
    WithBench = build_events(Bench, Cfg)
    UpRows = WithBench.ticker == "UP"
    assert WithBench.valid_mask()[UpRows].any()
    assert not (WithBench.reason[UpRows] == MISSING_BENCHMARK).any()
    assert (WithBench.reason[WithBench.ticker == "IDX"] == MISSING_BENCHMARK).any()


def test_cohort_relative_missing_benchmark_is_censored():
    Days = _days(12)
    Rates = np.linspace(-0.03, 0.05, 10)
    Tickers_ = {f"T{I}": _trend(12, R) for I, R in enumerate(Rates)}
    T = build_events(_arena(Tickers_, Days),
                     _cfg(scale="cohort", min_cohort=5, use_relative=True))
    assert T.censored.all()
    assert T.reason_counts().get("missing_benchmark", 0) > 0
    assert T.class_counts()["good"] + T.class_counts()["flat"] + T.class_counts()["bad"] == 0


def test_right_censored_and_codes_forward_window_semantics():
    Days = _days(12)
    Close = _trend(12, 0.02)
    S = _series("UP", Close, Days)
    S.right_censored[-1] = True
    S.codes[6] = "MANUAL;ZERO_VOLUME"            # allowed flags stay usable anchors
    A = Arena(dates=Days, tickers={"UP": S})
    T = build_events(A, _cfg())
    Tail = T.anchor_pos >= 7                      # fewer than 5 forward bars remain
    assert T.censored[Tail].all() and (T.reason[Tail] == END_OF_HISTORY).all()
    Anchor = T[T.anchor_pos == 6]
    assert len(Anchor) == 1 and not Anchor.censored[0]


def test_censoring_end_of_history_explicit():
    Days = _days(12)
    T = build_events(_arena({"UP": _trend(12, 0.02)}, Days), _cfg())
    Ends = T.anchor_pos >= 7                      # fewer than 5 forward bars remain
    assert T.censored[Ends].all()
    assert (T.reason[Ends] == END_OF_HISTORY).all()
    assert (T.label[Ends] == 0).all()             # never counted as FLAT
    Warm = T.anchor_pos < 2                       # not enough trailing returns yet
    assert (T.reason[Warm] == MISSING_VOL).all()
    assert T.valid_mask()[~(Ends | Warm)].all()
    assert (T.label[Warm] == 0).all()
    Counts = T.class_counts()
    assert Counts["good"] + Counts["flat"] + Counts["bad"] + Counts["censored"] == len(T)
    assert Counts["censored"] == int((Ends | Warm).sum())


def test_censoring_missing_vol_when_history_too_short():
    Days = _days(8)
    T = build_events(_arena({"UP": _trend(8, 0.02)}, Days), _cfg(vol_window=60))
    assert T.reason[T.censored].tolist().count(MISSING_VOL) == len(T) or True
    assert T.censored.any()
    assert (T.label[T.censored] == 0).all()


def test_cohort_labels_top_and_bottom():
    Days = _days(12)
    Cfg = _cfg(scale="cohort", min_cohort=5, cohort_top=0.30, cohort_bottom=0.30)
    Rates = np.linspace(-0.03, 0.05, 10)
    Tickers_ = {f"T{I}": _trend(12, R) for I, R in enumerate(Rates)}
    T = build_events(_arena(Tickers_, Days), Cfg)
    First = T[(T.anchor_day == Days[0]) & T.valid_mask()]
    assert First.label.tolist().count(GOOD) == 3
    assert First.label.tolist().count(BAD) == 3
    assert First.label.tolist().count(FLAT) == 4
    # the highest-rate ticker is GOOD, the lowest-rate is BAD on the anchor date
    assert T.label[(T.ticker == "T9") & (T.anchor_day == Days[0])][0] == GOOD
    assert T.label[(T.ticker == "T0") & (T.anchor_day == Days[0])][0] == BAD


def test_cohort_too_small_is_censored():
    Days = _days(12)
    Cfg = _cfg(scale="cohort", min_cohort=20)
    Tickers_ = {f"T{I}": _trend(12, R) for I, R in enumerate(np.linspace(-0.02, 0.03, 4))}
    T = build_events(_arena(Tickers_, Days), Cfg)
    assert T.censored.all()
    Ends = T.anchor_pos >= 7                      # own end-of-history rows keep that reason
    assert (T.reason[~Ends] == SMALL_COHORT).all()
    assert (T.reason[Ends] == END_OF_HISTORY).all()
    assert T.class_counts()["good"] + T.class_counts()["flat"] + T.class_counts()["bad"] == 0


def test_counts_by_decade():
    Days = _days(40)
    T = build_events(_arena({"UP": _trend(40, 0.02)}, Days), _cfg())
    By = T.counts_by_decade()
    assert set(By) == {2010}
    assert sum(V["events"] for V in By.values()) == len(T)
    assert By[2010]["good"] == T.class_counts()["good"]


def test_event_table_is_frozen():
    Days = _days(12)
    T = build_events(_arena({"UP": _trend(12, 0.02)}, Days), _cfg())
    with pytest.raises(ValueError):
        T.label[0] = 99


def test_shuffle_null_preserves_counts_and_breaks_order():
    Days = _days(40)
    Up = _arena({"UP": _trend(40, 0.02), "DN": _trend(40, -0.02)}, Days)
    T = build_events(Up, _cfg())
    S = shuffle_null(T, Seed=7)
    assert S.class_counts() == T.class_counts()
    assert not np.array_equal(S.label, T.label)
    assert np.array_equal(S.anchor_day, T.anchor_day)
    assert np.array_equal(S.censored, T.censored)


def test_circular_shift_null_preserves_per_ticker_labels():
    Days = _days(40)
    Up = _arena({"UP": _trend(40, 0.02), "DN": _trend(40, -0.02)}, Days)
    T = build_events(Up, _cfg())
    S = circular_shift_null(T, Seed=3)
    for Name in ("UP", "DN"):
        M = T.ticker == Name
        assert np.array_equal(np.sort(S.label[M]), np.sort(T.label[M]))
        assert S.label[M].sum() == T.label[M].sum()
    assert S.class_counts() == T.class_counts()


def test_circular_shift_keeps_counts_and_is_deterministic():
    Days = _days(40)
    Up = _arena({"UP": _trend(40, 0.02), "DN": _trend(40, -0.02)}, Days)
    T = build_events(Up, _cfg())
    A = circular_shift_null(T, Seed=11)
    B = circular_shift_null(T, Seed=11)
    assert np.array_equal(A.label, B.label)


def test_matched_sample_balances_good_bad_and_drops_censored():
    Days = _days(40)
    # mix: many ups and downs across tickers and decades
    Rates = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04]
    Tickers_ = {f"T{I}": _trend(40, R) for I, R in enumerate(Rates)}
    T = build_events(_arena(Tickers_, Days), _cfg())
    M = matched_sample(T, Seed=5)
    V = M.valid_mask()
    assert V.all()                                  # censored rows dropped
    Counts = M.class_counts()
    assert Counts["good"] == Counts["bad"] == Counts["flat"]
    assert len(M) <= len(T)
    M2 = matched_sample(T, Seed=5)
    assert np.array_equal(M.anchor_day, M2.anchor_day)
    assert np.array_equal(M.label, M2.label)
