"""Rule 3 (flag only): VOLUME_SPIKE and ZERO_VOL_15M. Offline."""
import dl_crosscheck as X
import dl_db
import dl_validate as V
from test_crosscheck import DAY, intraday
from test_validation_patch import DAYS, bars, codes_of, settings


def small_window():
    s = settings()
    s.d["volume_spike_window"] = "30"
    return s


def test_new_codes_are_allowed_flags_and_not_repairable():
    for code in ("VOLUME_SPIKE", "ZERO_VOL_15M"):
        assert code in V.ALLOWED_FLAGS and code not in V.REPAIRABLE
        assert V.is_full_row(code)


def test_volume_spike_needs_more_than_twelve_times_the_median():
    for vol, expect in ((13000.0, True), (12000.0, False), (6000.0, False)):
        v = [1000.0] * 45
        v[40] = vol
        w = V.validate_bars(bars(vol=v), "AAA.L", "1d", small_window())
        assert ("VOLUME_SPIKE" in codes_of(w, DAYS[-5])) is expect
        assert V.is_full_row(w.at[DAYS[-5], "row_codes"])


def test_volume_spike_not_set_without_enough_history_or_on_zero_volume():
    v = [1000.0] * 45
    v[20] = 20000.0
    w = V.validate_bars(bars(vol=v), "AAA.L", "1d", small_window())
    assert "VOLUME_SPIKE" not in codes_of(w, DAYS[-45 + 20])
    v = [0.0] * 45
    assert not any("VOLUME_SPIKE" in str(c) for c in V.validate_bars(bars(vol=v), "AAA.L", "1d", small_window())["row_codes"])


def test_volume_spike_is_cleared_when_the_volume_is_corrected():
    v = [1000.0] * 45
    v[40] = 20000.0
    w = V.validate_bars(bars(vol=v), "AAA.L", "1d", small_window())
    assert "VOLUME_SPIKE" in codes_of(w, DAYS[-5])
    w.at[DAYS[-5], "volume"] = 1100.0
    w = V.validate_bars(w, "AAA.L", "1d", small_window())
    assert "VOLUME_SPIKE" not in codes_of(w, DAYS[-5])


def daily_with_zero_volume():
    v = [1000.0] * 45
    v[42] = 0.0
    return bars(vol=v)


def test_zero_volume_15m_flag_is_set_when_enough_15m_bars_traded():
    w = X.crosscheck_pass(daily_with_zero_volume(), intraday(n=34), "AAA.L", settings(), None)
    assert "ZERO_VOL_15M" in codes_of(w, DAY)
    assert V.is_full_row(w.at[DAY, "row_codes"])


def test_zero_volume_15m_flag_needs_eight_traded_bars_and_zero_daily_volume():
    assert "ZERO_VOL_15M" not in codes_of(X.crosscheck_pass(daily_with_zero_volume(), intraday(n=7), "AAA.L", settings(), None), DAY)
    assert "ZERO_VOL_15M" not in codes_of(X.crosscheck_pass(bars(), intraday(n=34), "AAA.L", settings(), None), DAY)
    assert "ZERO_VOL_15M" not in codes_of(X.crosscheck_pass(daily_with_zero_volume(), intraday(n=34, vols=[0.0] * 34), "AAA.L", settings(), None), DAY)


def test_zero_volume_15m_flag_is_cleared_when_daily_volume_is_fixed_and_skip_list_applies():
    w = X.crosscheck_pass(daily_with_zero_volume(), intraday(n=34), "AAA.L", settings(), None)
    w.at[DAY, "volume"] = 900.0
    assert "ZERO_VOL_15M" not in codes_of(X.crosscheck_pass(w, intraday(n=34), "AAA.L", settings(), None), DAY)
    s = settings()
    s.d["d15_skip_tickers"] = "AAA.L"
    assert "ZERO_VOL_15M" not in codes_of(X.crosscheck_pass(daily_with_zero_volume(), intraday(n=34), "AAA.L", s, None), DAY)


def test_rule3_settings_are_part_of_the_rules_hash():
    base = settings()
    for key, value in (("volume_spike_ratio", "8"), ("volume_spike_window", "100")):
        other = dl_db.Settings(dict(base.d))
        other.d[key] = value
        assert V.rules_hash(other) != V.rules_hash(base)
