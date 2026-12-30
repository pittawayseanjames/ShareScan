from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import dl_db
import dl_fetch as fetch
import dl_validate as validate


def settings():
    return dl_db.Settings({k: v[0] for k, v in dl_db.DEFAULT_SETTINGS.items()})


def raw():
    return pd.DataFrame(
        {"Open": [100.], "High": [101.], "Low": [99.], "Close": [100.],
         "Adj Close": [100.], "Volume": [1000.], "Dividends": [0.], "Stock Splits": [0.]},
        index=pd.Index(["2026-12-21"], name="ts"))


def test_unit_disagreements_are_rejected():
    s = settings()
    assert fetch.resolve_unit("GBp", "GBp", "GBp", s)[0] == "GBp"
    with pytest.raises(fetch.UnitError):
        fetch.resolve_unit("GBP", "GBp", "GBp", s)
    with pytest.raises(fetch.UnitError):
        fetch.resolve_unit("EUR", "", "USD", s)
    with pytest.raises(fetch.UnitError):
        fetch.resolve_unit("", "USD", "MIXED", s)


def test_fallback_converts_known_pounds_to_pence_and_rejects_other_currency(monkeypatch):
    s = settings()
    now = datetime(2026, 12, 24, 22, tzinfo=timezone.utc)
    pence = raw()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        pence[col] *= 100
    full = fetch.raw_to_bars(pence, "GBp", "YAHOO", "now")
    provider = SimpleNamespace(name="FALLBACK")
    monkeypatch.setattr(fetch, "_call", lambda *a, **kw: (raw(), "GBP", ""))
    notes = []
    new, _, _ = fetch._fallback_bars(provider, None, "ABC.L", "1d", s, full, "GBp",
                                    None, None, now, "now", lambda *a: notes.append(a))
    assert new.iloc[0]["close_raw"] == 10000
    assert new.iloc[0]["close"] == 100
    monkeypatch.setattr(fetch, "_call", lambda *a, **kw: (raw(), "EUR", ""))
    new, _, _ = fetch._fallback_bars(provider, None, "ABC.L", "1d", s, full, "GBp",
                                    None, None, now, "now", lambda *a: notes.append(a))
    assert new is None and notes[-1][0] == "FALLBACK_UNIT_MISMATCH"


@pytest.mark.parametrize("column,value,code", [
    ("open", np.inf, "INVALID_OHLC"), ("high", np.inf, "INVALID_OHLC"),
    ("low", -np.inf, "INVALID_OHLC"), ("close", np.nan, "INVALID_OHLC"),
    ("volume", np.inf, "INVALID_VOLUME"), ("volume", -np.inf, "INVALID_VOLUME"),
])
def test_nonfinite_values_are_invalid(column, value, code):
    s = settings()
    bars = fetch.raw_to_bars(raw(), "USD", "YAHOO", "now")
    bars.loc[:, column] = value
    assert not validate.valid_mask(bars, s).iloc[0]
    checked = validate.mechanical_pass(bars, "ABC", "1d", s)
    assert code in validate.split_codes(checked.iloc[0]["row_codes"])


def test_gap_pass_preserves_locked_rows():
    s = settings()
    bars = fetch.raw_to_bars(raw(), "USD", "YAHOO", "now")
    second = bars.copy()
    second.index = pd.Index(["2026-12-22"], name="ts")
    third = bars.copy()
    third.index = pd.Index(["2026-12-31"], name="ts")
    bars = pd.concat([bars, second, third])
    bars.loc["2026-12-21", "row_codes"] = "MANUAL;GAP_ACCEPTED"
    bars.loc["2026-12-22", "row_codes"] = "MANUAL_EXCLUDED"
    out = validate.flag_gaps(bars, s)
    assert out.loc["2026-12-21", "row_codes"] == "MANUAL;GAP_ACCEPTED"
    assert out.loc["2026-12-22", "row_codes"] == "MANUAL_EXCLUDED"


@pytest.mark.parametrize("tol", [None, "bad", float("nan"), float("inf"), -0.1])
def test_invalid_tolerance_fails_clearly(tol):
    s = settings()
    s.d["ohlc_tolerance"] = tol
    bars = fetch.raw_to_bars(raw(), "USD", "YAHOO", "now")
    with pytest.raises(ValueError, match="ohlc_tolerance"):
        validate.valid_mask(bars, s)


def test_partial_merge_preserves_unresolved_retry_state():
    old = fetch.raw_to_bars(raw(), "USD", "YAHOO", "now")
    old.loc[:, "row_codes"] = "BAD_TICK"
    old.loc[:, "repair_attempts"] = 2
    old.loc[:, "retry_after_utc"] = "2026-12-28 00:00:00"
    other = old.copy()
    other.index = pd.Index(["2026-12-22"], name="ts")
    old = pd.concat([old, other])
    incoming = fetch.raw_to_bars(raw(), "USD", "YAHOO", "later")
    merged = fetch.merge_new(old, incoming, None)
    assert merged.loc["2026-12-21", "repair_attempts"] == 2
    assert merged.loc["2026-12-21", "retry_after_utc"] == "2026-12-28 00:00:00"
    assert merged.loc["2026-12-21", "row_codes"] == "BAD_TICK"
    assert merged.loc["2026-12-22", "repair_attempts"] == 2
    # Row-local validation must not clear the pending neighbour check.
    pending = validate.settle(validate.mechanical_pass(merged, "ABC", "1d", settings()))
    assert pending.loc["2026-12-21", "repair_attempts"] == 2
    # A subsequently confirmed clean row may clear the retry state.
    pending.loc["2026-12-21", "row_codes"] = ""
    clean = validate.settle(pending)
    assert clean.loc["2026-12-21", "repair_attempts"] == 0


def test_gap_code_prefilter_uses_whole_tokens():
    s = settings()
    bars = fetch.raw_to_bars(raw(), "USD", "YAHOO", "now")
    second = bars.copy()
    second.index = pd.Index(["2026-12-22"], name="ts")
    bars = pd.concat([bars, second])
    bars.loc["2026-12-21", "row_codes"] = "OTHER_NO_DOWNLOAD;OTHER_GAP_ACCEPTED"
    out = validate.flag_gaps(bars, s)
    assert out.loc["2026-12-21", "row_codes"] == "OTHER_NO_DOWNLOAD;OTHER_GAP_ACCEPTED"
