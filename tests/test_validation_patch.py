"""Regression tests for the validation patch (FLAT_ZERO_VOL, last-valid-close baseline). Offline."""
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dl_db
import dl_fetch
import dl_validate as V

NOW = datetime(2026, 12, 24, 22, 0, tzinfo=timezone.utc)
NOWTXT = NOW.strftime(dl_db.FMT)
DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-12-23", periods=45)]


def settings():
    return dl_db.Settings({k: v[0] for k, v in dl_db.DEFAULT_SETTINGS.items()})


def bars(close=None, vol=None, codes=None, n=45):
    days = DAYS[-n:]
    a = dl_db.empty_bars()
    for i, d in enumerate(days):
        c = 100.0 + (i % 3) * 0.1 if close is None or close[i] is None else close[i]
        a.loc[d, dl_db.BAR_COLUMNS] = np.nan
        for r, nrm in (("open_raw", "open"), ("high_raw", "high"), ("low_raw", "low"), ("close_raw", "close"), ("adj_close_raw", "adj_close")):
            a.at[d, r] = a.at[d, nrm] = c * (1.01 if nrm == "high" else 0.99 if nrm == "low" else 1.0)
        a.at[d, "dividends_raw"] = a.at[d, "dividends"] = 0.0
        a.at[d, "volume"] = 1000.0 if vol is None else vol[i]
        a.at[d, "stock_splits"] = 0.0
        a.at[d, "source"] = "YAHOO"
        a.at[d, "row_codes"] = "" if codes is None else codes[i]
        a.at[d, "price_unit"] = "USD"
        a.at[d, "downloaded_utc"] = NOWTXT
        a.at[d, "retry_after_utc"] = ""
        a.at[d, "repair_attempts"] = 0
        if close is not None and close[i] is None:
            for col in ("open", "high", "low", "close", "adj_close", "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw", "volume"):
                a.at[d, col] = np.nan
            a.at[d, "row_codes"] = "NO_DOWNLOAD"
    return a[dl_db.BAR_COLUMNS].sort_index()


def make_flat(a, i, price):
    d = a.index[i]
    for col in ("open", "high", "low", "close", "adj_close", "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw"):
        a.at[d, col] = price
    a.at[d, "volume"] = 0.0
    return d


def codes_of(w, d):
    return V.split_codes(w.at[d, "row_codes"])


# ---------------------------------------------------------------- task 2
def test_flat_zero_volume_far_from_last_close_is_repairable_and_coded():
    a = bars(); d = make_flat(a, 40, 70.0)
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "FLAT_ZERO_VOL" in codes_of(w, d) and "ZERO_VOLUME" in codes_of(w, d)
    assert "FLAT_ZERO_VOL" in V.REPAIRABLE and not V.is_full_row(w.at[d, "row_codes"])


@pytest.mark.parametrize("price,expect", [(75.0, True), (85.0, True), (89.5, True), (90.5, False), (95.0, False)])
def test_flat_zero_volume_move_threshold_10pct(price, expect):
    a = bars(); d = make_flat(a, 40, price)
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert ("FLAT_ZERO_VOL" in codes_of(w, d)) is expect
    assert "ZERO_VOLUME" in codes_of(w, d)


@pytest.mark.parametrize("zeros,expect", [(2, True), (3, False)])
def test_flat_zero_volume_skipped_when_ticker_often_zero_volume(zeros, expect):
    vol = [1000.0] * 45
    for i in range(40 - 20, 40 - 20 + zeros):  # inside the 20 rows before index 40
        vol[i] = 0.0
    a = bars(vol=vol); d = make_flat(a, 40, 70.0)
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert ("FLAT_ZERO_VOL" in codes_of(w, d)) is expect


def test_flat_bar_with_volume_or_non_flat_zero_volume_is_not_flagged():
    a = bars(); d = make_flat(a, 40, 70.0); a.at[d, "volume"] = 500.0
    d2 = a.index[41]; a.at[d2, "volume"] = 0.0; a.at[d2, "close"] = a.at[d2, "close_raw"] = 60.0
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "FLAT_ZERO_VOL" not in codes_of(w, d) and "FLAT_ZERO_VOL" not in codes_of(w, d2)


def test_flat_zero_volume_bar_is_not_the_baseline_for_the_next_day():
    a = bars(); make_flat(a, 40, 70.0)
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert codes_of(w, a.index[41]) == [] and "BAD_TICK" not in codes_of(w, a.index[40])


def test_flat_zero_volume_after_null_placeholder_uses_last_valid_close():
    a = bars()
    d39 = a.index[39]
    for col in ("open", "high", "low", "close", "adj_close", "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw", "volume"):
        a.at[d39, col] = np.nan
    a.at[d39, "row_codes"] = "NO_DOWNLOAD"
    d = make_flat(a, 40, 70.0)
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "FLAT_ZERO_VOL" in codes_of(w, d)


# ---------------------------------------------------------------- task 3
def _with_placeholder(prices, ph):
    a = bars()
    for i, p in prices.items():
        for col in ("open", "high", "low", "close", "adj_close", "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw"):
            a.at[a.index[i], col] = p * (1.01 if "high" in col else 0.99 if "low" in col else 1.0)
    for i in ph:
        d = a.index[i]
        for col in ("open", "high", "low", "close", "adj_close", "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw", "volume"):
            a.at[d, col] = np.nan
        a.at[d, "row_codes"] = "NO_DOWNLOAD"
    return a


def test_large_move_across_null_placeholder_is_not_hidden():
    a = _with_placeholder({40: 100.0, 42: 150.0}, [41])
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "LARGE_MOVE" in codes_of(w, a.index[42])


def test_large_move_across_several_placeholders():
    a = _with_placeholder({38: 100.0, 42: 150.0}, [39, 40, 41])
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "LARGE_MOVE" in codes_of(w, a.index[42])


def test_bad_tick_spike_next_to_placeholder_is_found():
    a = _with_placeholder({40: 100.0, 42: 250.0, 43: 100.0}, [41])
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "BAD_TICK" in codes_of(w, a.index[42])


def test_manual_excluded_and_repair_failed_rows_are_not_baselines():
    a = bars(); d = a.index[40]
    for col in ("close", "close_raw", "open", "open_raw", "high", "high_raw", "low", "low_raw"):
        a.at[d, col] = 300.0
    a.at[d, "row_codes"] = "MANUAL_EXCLUDED"
    w = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "LARGE_MOVE" not in codes_of(w, a.index[41])


def test_ordinary_series_codes_unchanged():
    w = V.validate_bars(bars(), "AAA.L", "1d", settings())
    assert (w["row_codes"] == "").all()


# ---------------------------------------------------------------- repair loop integration
class Fake:
    def __init__(self, name, frame, unit="USD"):
        self.name, self.frame, self.unit, self.calls = name, frame, unit, 0
    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        self.calls += 1
        f = self.frame
        if Start: f = f[f.index >= Start]
        if End: f = f[f.index < End]
        return f.copy(), self.unit


def raw_from(a, patch=None):
    r = pd.DataFrame(index=a.index.copy())
    for n, c in (("Open", "open_raw"), ("High", "high_raw"), ("Low", "low_raw"), ("Close", "close_raw"), ("Adj Close", "adj_close_raw")):
        r[n] = a[c]
    r["Volume"] = a["volume"]; r["Dividends"] = 0.0; r["Stock Splits"] = 0.0
    return r


def test_repair_pass_sends_flat_zero_volume_bar_to_fallback_when_yahoo_repeats_it():
    a = bars(); d = make_flat(a, 40, 70.0)
    a = V.validate_bars(a, "AAA", "1d", settings())
    good = bars()  # the real bar
    yahoo = Fake("YAHOO", raw_from(a)); fb = Fake("STOOQ", raw_from(good))
    s = settings(); s.d["fallback_order_US"] = "STOOQ"
    pacer = dl_fetch.Pacer(s, Sleep=lambda _: None, Clock=lambda: 0)
    out, filled, _ = dl_fetch.repair_pass([yahoo, fb], pacer, "AAA", "1d", s, a, "USD", NOW, NOWTXT, lambda r, dd: None)
    assert fb.calls >= 1
    assert "FLAT_ZERO_VOL" not in codes_of(out, d) and abs(out.at[d, "close"] - good.at[d, "close"]) < 1e-9


def test_repair_pass_failure_counts_attempts_then_repair_failed():
    a = bars(); d = make_flat(a, 40, 70.0)
    a = V.validate_bars(a, "AAA", "1d", settings())
    yahoo = Fake("YAHOO", raw_from(a)); fb = Fake("STOOQ", raw_from(a))
    s = settings(); s.d["fallback_order_US"] = "STOOQ"
    pacer = dl_fetch.Pacer(s, Sleep=lambda _: None, Clock=lambda: 0)
    out = a
    for k in range(3):
        out, _, _ = dl_fetch.repair_pass([yahoo, fb], pacer, "AAA", "1d", s, out, "USD", NOW, NOWTXT, lambda r, dd: None)
        out.at[d, "retry_after_utc"] = ""
    assert "REPAIR_FAILED" in codes_of(out, d) and out.at[d, "repair_attempts"] == 3


def test_rule2_settings_are_part_of_the_rules_hash():
    base = settings()
    for key, value in (("flat_zero_vol_move", "0.20"), ("flat_zero_vol_max_prior", "10"), ("flat_zero_vol_lookback", "30")):
        other = V.Settings(dict(base.d)) if hasattr(V, "Settings") else base.__class__(dict(base.d))
        other.d[key] = value
        assert V.rules_hash(other) != V.rules_hash(base), key
