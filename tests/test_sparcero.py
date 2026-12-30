"""Tests for the SPARCERO fallback provider (daily candles by ISIN). Offline: the HTTP call is replaced."""
import json
import urllib.error

import pandas as pd
import pytest

import dl_fallback as fb
import dl_fetch
from test_fallback_loop import Fb, flat_setup, pacer, run_repair
from test_validation_patch import Fake, NOW, NOWTXT, bars, codes_of, raw_from, settings

ISIN = "IE0005042456"


def ts(day):
    return int(pd.Timestamp(day, tz="UTC").timestamp())


def payload(rows, currency="GBP", extra=None, fields=("t", "o", "h", "l", "c", "v", "n"), **top):
    s = [{"operatingVenue": "XLON", "isin": ISIN, "currency": currency,
          "candles": [[ts(d), o, h, l, c, v, 5] for d, o, h, l, c, v in rows]}]
    return {"interval": "1d", "fields": list(fields), "series": s + (extra or []), **top}


ROWS = [("2026-12-17", 10.5, 10.7, 10.4, 10.6, 1000), ("2026-12-18", 10.6, 10.8, 10.5, 10.7, 2000), ("2026-12-21", 10.7, 10.9, 10.6, 10.8, 3000)]


@pytest.fixture
def prov(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARCERO_API_KEY", "SECRET123")
    m = tmp_path / "isin_map.csv"
    m.write_text(f"Ticker,ISIN,Currency\nISF.L,{ISIN},\nBAD.L,NOTANISIN,\nUSD.L,{ISIN},USD\n")
    p = fb.SparceroProvider(10, 2, lambda *_: None, m)
    p.urls = []
    def fake(url, key):
        p.urls.append((url, key))
        return json.dumps(p.reply)
    p.fetch_authed = fake
    p.reply = payload(ROWS)
    return p


def http(code, headers=None):
    return urllib.error.HTTPError("u", code, "x", headers or {}, None)


def test_isin_map_reads_valid_rows_only(prov):
    m = prov.isin_map()
    assert m == {"ISF.L": (ISIN, ""), "USD.L": (ISIN, "USD")}


def test_daily_candles_become_a_provider_frame_in_pounds(prov):
    f, _ = prov.history("ISF.L", "1d", "2026-12-01", "2026-12-23")
    assert {"Open", "High", "Low", "Close", "Volume"} <= set(f.columns)
    assert [str(i)[:10] for i in f.index] == ["2026-12-17", "2026-12-18", "2026-12-21"]
    assert f.loc["2026-12-18", "Close"] == 10.7 and f.loc["2026-12-21", "Volume"] == 3000
    assert prov.reason == ""


def test_url_uses_isin_venue_dates_and_the_key_stays_out_of_the_url(prov):
    prov.history("ISF.L", "1d", "2026-12-01", "2026-12-23")
    url, key = prov.urls[0]
    assert "isin=IE0005042456" in url and "operatingVenue=XLON" in url and "interval=1d" in url
    assert "from=2026-12-01" in url and "to=2026-12-22" in url  # End is exclusive here, Sparcero's to is inclusive
    assert "SECRET123" not in url and "api_key" not in url and key == "SECRET123"
    prov.history("ISF.L", "1d")
    assert "range=1y" in prov.urls[1][0]


def test_gbp_series_is_chosen_over_usd_and_other_currencies(prov):
    usd = {"operatingVenue": "XLON", "isin": ISIN, "currency": "USD", "candles": [[ts("2026-12-18"), 99, 99, 99, 99, 1, 1]]}
    prov.reply = payload(ROWS, extra=[usd])
    f, _ = prov.history("ISF.L", "1d")
    assert f.loc["2026-12-18", "Close"] == 10.7
    prov.reply = payload(ROWS, currency="EUR")
    assert prov.history("ISF.L", "1d")[0].empty and "no GBP/GBX/GBp series (found EUR)" in prov.reason


def test_currency_column_in_the_map_overrides_the_default(prov):
    usd = {"operatingVenue": "XLON", "isin": ISIN, "currency": "USD", "candles": [[ts("2026-12-18"), 13.5, 13.6, 13.4, 13.58, 1, 1]]}
    prov.reply = payload(ROWS, extra=[usd])
    f, _ = prov.history("USD.L", "1d")
    assert f.loc["2026-12-18", "Close"] == 13.58


def test_the_running_day_is_dropped(prov):
    prov.reply = payload(ROWS, unfinished=True)
    f, _ = prov.history("ISF.L", "1d")
    assert [str(i)[:10] for i in f.index] == ["2026-12-17", "2026-12-18"]


@pytest.mark.parametrize("ticker,interval,why", [("ISF.L", "15m", "SKIP: daily bars only"), ("AAPL", "1d", "SKIP: London tickers only"),
                                                ("NOPE.L", "1d", "SKIP: no ISIN set for this ticker"), ("BAD.L", "1d", "SKIP: no ISIN set for this ticker")])
def test_skips_make_no_request_and_say_why(prov, ticker, interval, why):
    assert prov.history(ticker, interval)[0].empty and prov.reason.startswith(why) and prov.urls == [] and prov.calls == 0


def test_missing_key_is_skipped(prov, monkeypatch):
    monkeypatch.delenv("SPARCERO_API_KEY")
    assert prov.history("ISF.L", "1d")[0].empty and prov.reason == "SKIP: SPARCERO_API_KEY not set" and prov.urls == []


def test_404_is_not_a_provider_failure(prov):
    prov.fetch_authed = lambda u, k: (_ for _ in ()).throw(http(404))
    for _ in range(3):
        assert prov.history("ISF.L", "1d")[0].empty
    assert prov.reason.startswith("FAIL: HTTP 404") and prov.failures == 0 and not prov.disabled


def test_429_stops_the_provider_and_records_the_pause(prov):
    paused = []
    prov.pause_hook = paused.append
    prov.fetch_authed = lambda u, k: (_ for _ in ()).throw(http(429, {"Retry-After": "60"}))
    assert prov.history("ISF.L", "1d")[0].empty
    assert prov.reason.startswith("FAIL: HTTP 429") and "60" in prov.reason and prov.disabled and paused == ["SPARCERO"]


def test_401_disables_for_the_run(prov):
    prov.fetch_authed = lambda u, k: (_ for _ in ()).throw(http(401))
    prov.history("ISF.L", "1d")
    assert prov.disabled and "key missing or invalid" in prov.reason
    prov.history("ISF.L", "1d")
    assert prov.reason.startswith("SKIP: stopped for this run")


def test_server_errors_and_bad_json_count_as_failures(prov):
    prov.fetch_authed = lambda u, k: (_ for _ in ()).throw(http(503))
    prov.history("ISF.L", "1d")
    assert prov.failures == 1 and prov.reason == "FAIL: HTTP 503"
    prov.fetch_authed = lambda u, k: "<html>maintenance</html>"
    prov.history("ISF.L", "1d")
    assert prov.reason.startswith("FAIL: not JSON") and prov.disabled


def test_percent_priced_and_empty_replies_are_failures_with_reasons(prov):
    prov.reply = payload(ROWS); prov.reply["series"][0]["unit"] = "percent"
    assert prov.history("ISF.L", "1d")[0].empty and "percent of nominal" in prov.reason
    prov.reply = {"series": []}
    assert prov.history("ISF.L", "1d")[0].empty and "no series for this ISIN" in prov.reason


def test_sparcero_is_opt_in_and_never_listed_twice():
    s = settings()
    sp, ft = Fb("SPARCERO", ["x"]), Fb("FT", ["x"])
    assert [p.name for p in dl_fetch.ordered_fallbacks([sp, ft], "ABC.L", s)] == ["FT"]  # not in fallback_order_UK: unused
    s.d["fallback_order_UK"] = "SPARCERO,STOOQ,ALPHAVANTAGE,FT"
    assert [p.name for p in dl_fetch.ordered_fallbacks([ft, sp], "ABC.L", s)] == ["SPARCERO", "FT"]


def test_build_fallbacks_includes_sparcero_without_changing_the_others():
    names = [p.name for p in fb.build_fallbacks(settings(), Log=lambda *_: None)]
    assert names == ["STOOQ", "FT", "ALPHAVANTAGE", "AKSHARE", "SPARCERO", "TWELVEDATA", "EODHD"]      # the original five keep their order; TwelveData and EODHD were added after


def test_repair_through_sparcero_rescales_pence_and_replaces_a_flat_bar(prov):
    a, d, good = flat_setup()
    rows = [(i, r.open_raw / 100, r.high_raw / 100, r.low_raw / 100, r.close_raw / 100, r.volume) for i, r in good.iterrows()]
    prov.reply = payload(rows)
    prov.map_path = None
    prov._map = {"AAA.L": (ISIN, "")}
    s = settings(); s.d["fallback_order_UK"] = "SPARCERO,FT"
    notes = []
    out, filled, _ = dl_fetch.repair_pass([Fake("YAHOO", raw_from(a)), Fb("FT", ["FAIL: HTTP 403"]), prov], pacer(s), "AAA.L", "1d", s, a, "USD", NOW, NOWTXT, lambda r, x: notes.append((r, x)))
    assert "FLAT_ZERO_VOL" not in codes_of(out, d) and out.at[d, "source"] == "SPARCERO"
    assert abs(out.at[d, "close"] - good.at[d, "close"]) < 1e-6 and prov.calls == 1
    trail = [x for r, x in notes if r == "FALLBACK_TRAIL"][0]
    assert trail.endswith("=> SPARCERO") and "FT" not in trail  # FT was never reached


def test_isin_map_ignores_a_bad_check_digit_and_isin_ok_matches_known_isins(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("Ticker,ISIN,Currency\nOK.L,GB0007980591,\nBADD.L,GB0007980592,\n")
    assert fb.load_isin_map(m) == {"OK.L": ("GB0007980591", "")}
    assert all(fb.isin_ok(i) for i in ("GB0007980591", "IE00B4L5Y983", "IE0005042456", "US0378331005"))
    assert not any(fb.isin_ok(i) for i in ("GB0007980592", "IE00B4L5Y984", "", "NOTANISIN"))
