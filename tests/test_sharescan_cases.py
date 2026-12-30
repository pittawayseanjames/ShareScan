"""Regression tests built from the real cases of 18-22 Dec 2026. Offline; every name says which case it covers."""
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

import dl_crosscheck as X
import dl_db
import dl_fetch
import dl_validate as V
from test_crosscheck import DAY, intraday, with_close
from test_fallback_loop import Fb, run_repair
from test_validation_patch import DAYS, NOW, NOWTXT, bars, codes_of, make_flat, raw_from, settings, Fake


def null_row(a, i, code="NO_DOWNLOAD"):
    d = a.index[i]
    for col in ("open", "high", "low", "close", "adj_close", "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw", "volume"):
        a.at[d, col] = np.nan
    a.at[d, "row_codes"] = code
    return d


def test_settings_locked_to_the_values_in_use():
    s = settings()
    assert (s.f("bad_tick_threshold"), s.f("large_move_threshold"), s.i("repair_max_attempts"), s.i("repair_retry_days")) == (0.50, 0.40, 3, 1)
    assert s.s("fallback_order_UK") == "STOOQ,ALPHAVANTAGE,FT" and s.i("fallback_ft_max_age_days") == 49
    assert s.i("fallback_ft_max_requests_per_ticker") == 6 and s.i("fallback_ft_max_calls") == 30
    assert s.f("flat_zero_vol_move") == 0.10 and s.i("flat_zero_vol_max_prior") == 2
    assert s.f("d15_tolerance") == 0.025 and s.i("d15_min_bars") == 8 and s.s("d15_skip_tickers") == "IP"


# 18 Dec EQQQ.L: Yahoo flat zero-volume bar, previously flagged only ZERO_VOLUME, no repair
def test_18dec_eqqq_flat_zero_volume_bar_far_from_last_close_is_now_repairable():
    a = bars(); d = make_flat(a, 40, 70.0)
    w = V.validate_bars(a, "EQQQ.L", "1d", settings())
    assert {"ZERO_VOLUME", "FLAT_ZERO_VOL"} <= set(codes_of(w, d))


def test_18dec_flat_bar_at_the_last_close_stays_zero_volume_only():
    a = bars(); d = make_flat(a, 40, float(a.iloc[39]["close"]))
    w = V.validate_bars(a, "EQQQ.L", "1d", settings())
    assert codes_of(w, d) == ["ZERO_VOLUME"]  # known limit of the 20% rule; the 15m check is the second line


# 21 Dec: INTL PAIG QWTM WAGB HMCH HMWO SEMG flat zero-volume bars
@pytest.mark.parametrize("t", ["INTL.L", "PAIG.L", "QWTM.L", "WAGB.L", "HMCH.L", "HMWO.L", "SEMG.L"])
def test_21dec_flat_zero_volume_bars_are_coded_for_each_ticker(t):
    a = bars(); d = make_flat(a, 42, 60.0)
    assert "FLAT_ZERO_VOL" in codes_of(V.validate_bars(a, t, "1d", settings()), d)


def test_thin_ticker_with_many_zero_volume_days_is_not_flagged():
    vol = [1000.0] * 45
    vol[30] = vol[31] = 0.0  # 2 zero days in the 20 before 42 (the decided maximum)
    a = bars(vol=vol); d = make_flat(a, 42, 60.0)
    assert "FLAT_ZERO_VOL" in codes_of(V.validate_bars(a, "THIN.L", "1d", settings()), d)
    vol[32] = 0.0  # 3 zero days
    a = bars(vol=vol); d = make_flat(a, 42, 60.0)
    assert "FLAT_ZERO_VOL" not in codes_of(V.validate_bars(a, "THIN.L", "1d", settings()), d)


# 18 Dec: INTL PAIG QWTM WAGB NO_DOWNLOAD, 1 attempt, retry 26 Dec 09:27 UTC
def test_18dec_no_download_rows_wait_for_retry_time_then_fail_after_three_attempts():
    a = bars(); d = null_row(a, 38)
    a.at[d, "repair_attempts"], a.at[d, "retry_after_utc"] = 1, "2026-12-26 09:27:00"
    s = settings()
    pac = dl_fetch.Pacer(s, Sleep=lambda _: None, Clock=lambda: 0)
    y = Fake("YAHOO", raw_from(a.drop(index=d)))
    early = datetime(2026, 12, 26, 9, 0, tzinfo=timezone.utc)
    out, filled, _ = dl_fetch.repair_pass([y], pac, "INTL.L", "1d", s, a, "USD", early, early.strftime(dl_db.FMT), lambda r, x: None)
    assert out.at[d, "repair_attempts"] == 1 and y.calls == 0  # not due yet
    late = datetime(2026, 12, 26, 9, 30, tzinfo=timezone.utc)
    out, _, _ = dl_fetch.repair_pass([y], pac, "INTL.L", "1d", s, a, "USD", late, late.strftime(dl_db.FMT), lambda r, x: None)
    assert y.calls == 1 and out.at[d, "repair_attempts"] == 2


# 21 Dec: 42 INVALID_OHLC rows (39 + 3 with LARGE_MOVE) at attempts=2, next retry 26 Dec ~20:40 UTC
def test_21dec_invalid_ohlc_rows_at_two_attempts_fail_on_the_third_when_nothing_fixes_them():
    a = bars()
    d = a.index[41]
    a.at[d, "high"] = a.at[d, "high_raw"] = a.at[d, "close"] * 0.5
    a = V.validate_bars(a, "AAA.L", "1d", settings())
    assert "INVALID_OHLC" in codes_of(a, d)
    a.at[d, "repair_attempts"], a.at[d, "retry_after_utc"] = 2, "2026-12-26 20:40:00"
    s = settings(); s.d["fallback_order_UK"] = "STOOQ,ALPHAVANTAGE,FT"
    pac = dl_fetch.Pacer(s, Sleep=lambda _: None, Clock=lambda: 0)
    bad_raw = raw_from(a)
    t = datetime(2026, 12, 26, 20, 41, tzinfo=timezone.utc)
    prov = [Fake("YAHOO", bad_raw), Fb("STOOQ", ["SKIP: STOOQ_API_KEY not set"]), Fb("ALPHAVANTAGE", ["FAIL: limit reached: 'x'"]), Fb("FT", ["FAIL: HTTP 403"])]
    notes = []
    out, _, _ = dl_fetch.repair_pass(prov, pac, "AAA.L", "1d", s, a, "USD", t, t.strftime(dl_db.FMT), lambda r, x: notes.append((r, x)))
    assert "REPAIR_FAILED" in codes_of(out, d) and out.at[d, "retry_after_utc"] == ""
    trail = [x for r, x in notes if r == "FALLBACK_TRAIL"]
    assert trail and trail[0].index("STOOQ") < trail[0].index("ALPHAVANTAGE") < trail[0].index("FT")


def test_21dec_invalid_ohlc_row_is_repaired_by_the_first_second_source_that_matches():
    a = bars(); d = a.index[41]
    good = bars()
    a.at[d, "high"] = a.at[d, "high_raw"] = a.at[d, "close"] * 0.5
    a = V.validate_bars(a, "AAA.L", "1d", settings())
    prov = [Fake("YAHOO", raw_from(a)), Fb("FT", [raw_from(good)]), Fb("STOOQ", ["FAIL: not a CSV: '<html>'"])]
    s = settings(); s.d["fallback_order_US"] = "STOOQ,ALPHAVANTAGE,FT"
    out, notes = run_repair(prov, a)
    assert "INVALID_OHLC" not in codes_of(out, d) and out.at[d, "source"] == "FT"


# URNG.L URNM.L URNP.L: null closes, REPAIR_FAILED after 3 attempts, need FT OHLC
def test_urn_rows_with_null_close_and_repair_failed_stay_locked_and_are_not_baselines():
    a = bars(); d = null_row(a, 40, "REPAIR_FAILED"); a.at[d, "repair_attempts"] = 3
    a.at[d, "volume"] = 123456.0  # real volume, null close
    w = V.validate_bars(a, "URNG.L", "1d", settings())
    assert codes_of(w, d) == ["REPAIR_FAILED"] and w.at[d, "repair_attempts"] == 3
    assert codes_of(w, w.index[41]) == []  # next bar is judged against the last valid close, not the null


def test_large_move_after_a_null_repair_failed_row_is_still_seen():
    a = bars(); null_row(a, 40, "REPAIR_FAILED")
    for i in range(41, 45):  # a lasting level shift (a spike that reverts would be BAD_TICK)
        for c in ("close", "close_raw", "open", "open_raw", "high", "high_raw", "low", "low_raw", "adj_close", "adj_close_raw"):
            a.at[a.index[i], c] = 160.0
    assert "LARGE_MOVE" in codes_of(V.validate_bars(a, "URNP.L", "1d", settings()), a.index[41])


# 21 Dec: ~61 trusts had a daily close more than 2.5% outside the 15m range (up to +45%)
@pytest.mark.parametrize("pct", [2.6, 10.0, 45.0])
def test_21dec_trust_close_above_the_15m_high_is_flagged(pct):
    d = with_close(bars(), DAY, 101.0 * (1 + pct / 100.0))
    out = X.crosscheck_pass(d, intraday(), "FCIT.L", settings(), None)
    assert X.CODE in codes_of(out, DAY)


def test_21dec_one_percent_auction_style_gap_is_not_flagged():
    d = with_close(bars(), DAY, 101.0 * 1.01)
    assert X.CODE not in codes_of(X.crosscheck_pass(d, intraday(), "EDIN.L", settings(), None), DAY)


def test_21dec_is_a_date_wide_fault_and_other_dates_with_0_to_2_rows_are_not():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-12-22", periods=25)]
    rows = []
    flagged = {d: (i % 3) for i, d in enumerate(days)}  # 0, 1 or 2 flagged per date
    flagged["2026-12-21"] = 61
    for d in days:
        for k in range(400):
            rows.append((f"T{k}", d, k < flagged[d]))
    scan = pd.DataFrame(rows, columns=["ticker", "d", "flag"])
    g = X.date_fault(scan, settings())
    assert list(g.index[g["fault"]]) == ["2026-12-21"] and g.loc["2026-12-21", "flagged"] == 61


# IP (US): 15m bars before 7 Dec ~11.8% below the daily close; daily rows fine - known false alarm
def test_ip_15m_offset_is_a_known_false_alarm_and_is_skipped():
    d = with_close(bars(), DAY, 100.0)
    shifted = intraday(price=88.2, lo=87.5, hi=88.8)
    assert X.CODE not in codes_of(X.crosscheck_pass(d, shifted, "IP", settings(), None), DAY)
    assert X.CODE in codes_of(X.crosscheck_pass(d, shifted, "ABC", settings(), None), DAY)


# provider chain with the real UK order and the 49-day FT cap
def test_uk_chain_uses_the_real_order_and_skips_ft_for_rows_older_than_49_days():
    import dl_fallback
    a = bars(n=45)
    d = a.index[2]  # > 49 calendar days before NOW
    assert (NOW.date() - datetime.strptime(d, "%Y-%m-%d").date()).days > 49
    s = settings()
    ft = dl_fallback.FtProvider(MaxCalls=30, MaxFailures=2, Log=lambda *_: None, MaxAgeDays=49)
    names = [p.name for p in dl_fetch.ordered_fallbacks([ft, Fb("ALPHAVANTAGE", ["x"]), Fb("STOOQ", ["x"])], "URNG.L", s)]
    assert names == ["STOOQ", "ALPHAVANTAGE", "FT"] and dl_fetch._too_old(ft, d, NOW)
