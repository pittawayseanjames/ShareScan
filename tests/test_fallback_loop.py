"""Regression tests for the fallback provider loop (order, reasons, validation failures). Offline."""
import urllib.error

import numpy as np
import pandas as pd
import pytest

import dl_fallback
import dl_fetch
import dl_validate as V
from test_validation_patch import NOW, NOWTXT, Fake, bars, codes_of, make_flat, raw_from, settings


class Fb(dl_fallback.FallbackBase):
    """Scripted provider: frames[i] answers call i (empty frame + reason when it is a string)."""
    def __init__(self, name, script, **kw):
        self.name = name
        super().__init__(MaxCalls=kw.get("MaxCalls", 100), MaxFailures=kw.get("MaxFailures", 2), Log=lambda *_: None)
        self.script, self.history_calls = list(script), 0
    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        self.reason = ""
        item = self.script[min(self.history_calls, len(self.script) - 1)]
        self.history_calls += 1
        if isinstance(item, str):
            return self.none(item)
        self.count_call()
        f = item
        if Start: f = f[f.index >= Start]
        if End: f = f[f.index < End]
        return f.copy(), ""


def pacer(s):
    return dl_fetch.Pacer(s, Sleep=lambda _: None, Clock=lambda: 0)


def flat_setup():
    a = bars(); d = make_flat(a, 40, 70.0)
    return V.validate_bars(a, "AAA", "1d", settings()), d, bars()


def run_repair(providers, a, order="STOOQ,ALPHAVANTAGE,FT"):
    s = settings(); s.d["fallback_order_US"] = order
    notes = []
    out, filled, _ = dl_fetch.repair_pass(providers, pacer(s), "AAA", "1d", s, a, "USD", NOW, NOWTXT, lambda r, d: notes.append((r, d)))
    return out, notes


def test_provider_order_follows_the_setting_whatever_the_list_order():
    s = settings()
    prov = [Fb("FT", ["x"]), Fb("ALPHAVANTAGE", ["x"]), Fb("STOOQ", ["x"])]
    assert [p.name for p in dl_fetch.ordered_fallbacks(prov, "ABC.L", s)] == ["STOOQ", "ALPHAVANTAGE", "FT"]


def test_loop_walks_in_order_logs_each_failure_and_uses_first_match():
    a, d, good = flat_setup()
    bad = raw_from(a); bad["High"] = 1.0; bad["Low"] = 100.0  # every row invalid
    stooq = Fb("STOOQ", ["FAIL: not a CSV (blank, HTML or 'no data'): '<html><body>proof of work'"])
    av = Fb("ALPHAVANTAGE", [bad])
    ft = Fb("FT", [raw_from(good)])
    ft2 = Fb("EXTRA", [raw_from(good)])
    out, notes = run_repair([Fake("YAHOO", raw_from(a)), ft, av, stooq], a)
    assert "FLAT_ZERO_VOL" not in codes_of(out, d)
    rules = [r for r, _ in notes]
    assert rules.count("FALLBACK_FAILED") == 2
    trail = [x for r, x in notes if r == "FALLBACK_TRAIL"][0]
    assert trail.index("STOOQ") < trail.index("ALPHAVANTAGE") < trail.index("FT") and trail.endswith("=> FT")
    assert "proof of work" in " ".join(x for r, x in notes if r == "FALLBACK_FAILED")


def test_response_that_fails_validation_is_a_failure_and_stops_after_two_in_a_row():
    a, d, good = flat_setup()
    bad = raw_from(a); bad["High"] = 1.0; bad["Low"] = 100.0
    av = Fb("ALPHAVANTAGE", [bad])
    run_repair([Fake("YAHOO", raw_from(a)), av], a, order="ALPHAVANTAGE")
    assert av.failures == 1 and not av.disabled
    run_repair([Fake("YAHOO", raw_from(a)), av], a, order="ALPHAVANTAGE")
    assert av.failures == 2 and av.disabled
    assert av.unusable_reason().startswith("SKIP: stopped for this run")


def test_first_match_wins_and_later_providers_are_not_called():
    a, d, good = flat_setup()
    first, second = Fb("STOOQ", [raw_from(good)]), Fb("ALPHAVANTAGE", [raw_from(good)])
    out, notes = run_repair([Fake("YAHOO", raw_from(a)), second, first], a)
    assert first.history_calls == 1 and second.history_calls == 0
    assert "FLAT_ZERO_VOL" not in codes_of(out, d)


def test_mismatch_is_logged_and_rejected_and_next_provider_is_tried():
    a, d, good = flat_setup()
    wrong = raw_from(good)
    for c in ("Open", "High", "Low", "Close", "Adj Close"):
        wrong[c] = wrong[c] * 1.5
    stooq, av = Fb("STOOQ", [wrong]), Fb("ALPHAVANTAGE", [raw_from(good)])
    out, notes = run_repair([Fake("YAHOO", raw_from(a)), stooq, av], a)
    assert stooq.failures == 0 and not stooq.disabled  # a mismatch is not a provider failure
    assert any(r == "FALLBACK_REJECTED" and x.startswith("STOOQ") for r, x in notes)
    assert "FLAT_ZERO_VOL" not in codes_of(out, d) and out.at[d, "source"] == "ALPHAVANTAGE"


def test_every_provider_failing_keeps_the_row_and_logs_one_trail_with_all_reasons():
    a, d, good = flat_setup()
    p = [Fake("YAHOO", raw_from(a)), Fb("STOOQ", ["SKIP: STOOQ_API_KEY not set"]), Fb("ALPHAVANTAGE", ["FAIL: limit reached: 'x'"]), Fb("FT", ["FAIL: HTTP 403"])]
    out, notes = run_repair(p, a)
    assert "FLAT_ZERO_VOL" in codes_of(out, d) and out.at[d, "repair_attempts"] == 1
    trail = [x for r, x in notes if r == "FALLBACK_TRAIL"]
    assert len(trail) == 1 and all(k in trail[0] for k in ("STOOQ_API_KEY not set", "limit reached", "HTTP 403")) and trail[0].endswith("no provider used")
    assert [r for r, _ in notes].count("FALLBACK_FAILED") == 2  # SKIP reasons go to the trail only


# ---------------------------------------------------------------- real providers: reasons
def test_stooq_without_key_is_skipped_with_reason(monkeypatch):
    monkeypatch.delenv("STOOQ_API_KEY", raising=False)
    p = dl_fallback.StooqProvider(10, 2, lambda *_: None)
    f, _ = p.history("ABC.L", "1d")
    assert f.empty and p.reason == "SKIP: STOOQ_API_KEY not set"


def test_stooq_html_proof_of_work_page_is_a_failure_with_first_100_chars(monkeypatch):
    monkeypatch.setenv("STOOQ_API_KEY", "k")
    p = dl_fallback.StooqProvider(10, 2, lambda *_: None)
    p.fetch_text = lambda url, accept=None: "<html><script>" + "x" * 300
    f, _ = p.history("ABC.L", "1d")
    assert f.empty and p.reason.startswith("FAIL: not a CSV") and "<html><script>" in p.reason and len(p.reason) < 220
    assert p.failures == 1
    p.history("ABC.L", "1d")
    assert p.disabled
    p.history("ABC.L", "1d")
    assert p.reason.startswith("SKIP: stopped for this run")


def test_stooq_wrong_header_is_a_failure(monkeypatch):
    monkeypatch.setenv("STOOQ_API_KEY", "k")
    p = dl_fallback.StooqProvider(10, 2, lambda *_: None)
    p.fetch_text = lambda url, accept=None: "A,B\n1,2\n"
    f, _ = p.history("ABC.L", "1d")
    assert f.empty and p.reason.startswith("FAIL: CSV header")


def test_alpha_vantage_limit_and_missing_key(monkeypatch):
    monkeypatch.delenv("AV_API_KEY", raising=False)
    p = dl_fallback.AlphaVantageProvider(10, 2, lambda *_: None)
    assert p.history("ABC.L", "1d")[0].empty and p.reason == "SKIP: AV_API_KEY not set"
    monkeypatch.setenv("AV_API_KEY", "SECRETKEY")
    p.fetch_text = lambda url, accept=None: '{"Information": "limit SECRETKEY reached"}'
    assert p.history("ABC.L", "1d")[0].empty
    assert p.reason.startswith("FAIL: limit reached") and "SECRETKEY" not in p.reason and p.disabled


def test_ft_http_403_and_layout_change_have_reasons():
    p = dl_fallback.FtProvider(MaxCalls=10, MaxFailures=2, Log=lambda *_: None)
    def boom(url, accept=None):
        raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)
    p.fetch_text = boom
    assert p.history("ABC.L", "1d")[0].empty and p.reason == "FAIL: HTTP 403, FT stops for this run"
    q = dl_fallback.FtProvider(MaxCalls=10, MaxFailures=2, Log=lambda *_: None)
    q.fetch_text = lambda url, accept=None: "<html><body>new layout</body></html>"
    assert q.history("ABC.L", "1d")[0].empty and "no price table" in q.reason and "new layout" in q.reason


def test_non_london_ticker_and_wrong_interval_reasons():
    ft = dl_fallback.FtProvider(MaxCalls=10, MaxFailures=2, Log=lambda *_: None)
    assert ft.history("AAPL", "1d")[0].empty and ft.reason == "SKIP: London tickers only"
    assert ft.history("ABC.L", "15m")[0].empty and ft.reason == "SKIP: daily bars only"


def test_ft_older_than_age_cap_is_skipped_with_reason_in_trail():
    a, d, good = flat_setup()
    s = settings(); s.d["fallback_order_UK"] = "FT"
    ft = dl_fallback.FtProvider(MaxCalls=10, MaxFailures=2, Log=lambda *_: None, MaxAgeDays=5)
    notes = []
    dl_fetch._repair_from_fallbacks([Fake("YAHOO", raw_from(a)), ft], pacer(s), "AAA.L", "1d", s, a, {d}, "USD", "2026-11-01", "2026-12-24", NOW, NOWTXT, lambda r, x: notes.append((r, x)))
    assert any(r == "FALLBACK_TRAIL" and "FT: SKIP: rows older than 5 days" in x for r, x in notes)
