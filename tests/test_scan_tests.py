"""test_scan_tests.py - the 106 ported tests (Delivery 2). Synthetic tables only; no database."""
import numpy as np
import pandas as pd
import pytest

import scan_tests as st


def _table(n=900, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    C = pd.Series(50 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n))), idx)
    O = C.shift(1).fillna(C.iloc[0]) * (1 + rng.normal(0, 0.004, n))
    H = np.maximum(O, C) * (1 + abs(rng.normal(0, 0.004, n)))
    L = np.minimum(O, C) * (1 - abs(rng.normal(0, 0.004, n)))
    V = pd.Series(rng.integers(100000, 1000000, n).astype(float), idx)
    B = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n))), idx)
    T = pd.DataFrame({"Open": O, "High": H, "Low": L, "Close": C, "Volume": V})
    T["Ret_1"] = C.pct_change()
    for w in (20, 60, 120):
        T[f"Mom_{w}"] = C / C.shift(w) - 1
    for w in (50, 200):
        T[f"SMA_{w}"] = C.rolling(w).mean()
    for w in (20, 60):
        T[f"Vol_{w}"] = T.Ret_1.rolling(w).std() * 252 ** 0.5
    TR = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()], axis=1).max(axis=1)
    T["ATR_14"] = TR.ewm(alpha=1 / 14, adjust=False).mean()
    T["High_Range"] = C.rolling(252, min_periods=1).max()
    T["Low_Range"] = C.rolling(252, min_periods=1).min()
    T["Drawdown"] = C / T.High_Range - 1
    T["Range_Pos"] = (C - T.Low_Range) / (T.High_Range - T.Low_Range)
    T["Bench_Close"] = B
    T["Bench_Ret_1"] = B.pct_change()
    T["Beta_252"] = T.Ret_1.rolling(252).cov(T.Bench_Ret_1) / T.Bench_Ret_1.rolling(252).var()
    T["Trade_Cost"] = 0.0114
    return T


def test_registry_counts():
    Roles = [t["Role"] for t in st.REGISTRY]
    assert len(st.REGISTRY) == 106 and len({t["ID"] for t in st.REGISTRY}) == 106
    assert (Roles.count("Reward"), Roles.count("Penalty"), Roles.count("Info")) == (82, 17, 7)
    assert all(t["Direction"] in (1, -1) for t in st.REGISTRY)
    for t in st.REGISTRY:
        if t["Role"] == "Penalty":
            assert t["PenaltyFull"] > t["PenaltyStart"] and t["PenaltyMax"] > 0


def test_every_test_runs_on_a_long_history():
    Out = st.run_all(_table())
    assert set(Out) == {t["ID"] for t in st.REGISTRY}
    assert all(np.isfinite(v) for v in Out.values())


def test_short_history_gives_nan_never_an_exception():
    Out = st.run_all(_table().tail(30))
    assert len(Out) == 106 and sum(np.isfinite(v) for v in Out.values()) < 106


def test_a_test_missing_its_columns_is_nan():
    Out = st.run_all(pd.DataFrame({"Close": [1.0, 2.0]}))
    assert len(Out) == 106 and Out["Mom_20"] != Out["Mom_20"] and Out["Z3_Median_Traded_Value"] != Out["Z3_Median_Traded_Value"]


def test_hand_values():
    T = _table()
    Out = st.run_all(T)
    assert Out["Mom_20"] == pytest.approx(T["Mom_20"].iloc[-1])
    assert Out["Drawdown_252"] == pytest.approx(-T["Drawdown"].iloc[-1])
    C = T["Close"]
    assert Out["M4_Higher_Low"] == pytest.approx(C.tail(10).min() / C.iloc[-20:-10].min() - 1)
    assert Out["N7_Timeframe_Agreement"] == pytest.approx(np.mean([T[f"Mom_{w}"].iloc[-1] > 0 for w in (20, 60, 120)]))
    assert Out["AC12b_Round_Trip_Cost"] == pytest.approx(0.0114)


def test_event_tests_return_zero_without_the_event():
    T = _table(300).copy()
    T["Close"] = 100.0
    assert st.t_m5(T) == 0.0 and st.t_n5(T) == 0.0 and st.t_m11(T) == 0.0
