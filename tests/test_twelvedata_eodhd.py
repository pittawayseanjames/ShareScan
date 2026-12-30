"""test_twelvedata_eodhd.py - TWELVEDATA and EODHD providers, no network."""
import json, urllib.error
import pandas as pd
import pytest
import dl_fallback as F
import dl_twelvedata as TD
import dl_eodhd as ED


def make(Cls, Reply, monkeypatch, Env):
    for K in ("TWELVEDATA_API_KEY", "EODHD_API_KEY"):
        monkeypatch.delenv(K, raising=False)
    if Env:
        monkeypatch.setenv(*Env)
    P = Cls(10, 2, lambda *_: None)
    P.min_gap = 0
    P.minute_wait = 0
    Calls = []
    def fake(Url, Accept=None):
        Calls.append(Url)
        R = Reply.pop(0) if isinstance(Reply, list) else Reply
        if isinstance(R, Exception):
            raise R
        return R
    P.fetch_text = fake
    return P, Calls


TD_OK = json.dumps({"status": "ok", "values": [
    {"datetime": "2026-12-24", "open": "10", "high": "11", "low": "9", "close": "10.5", "volume": "1000"},
    {"datetime": "2026-12-23", "open": "9", "high": "10", "low": "8.5", "close": "9.8", "volume": "900"}]})
EOD_OK = json.dumps([
    {"date": "2026-12-23", "open": 9, "high": 10, "low": 8.5, "close": 9.8, "adjusted_close": 9.0, "volume": 900},
    {"date": "2026-12-24", "open": 10, "high": 11, "low": 9, "close": 10.5, "adjusted_close": 9.6, "volume": 1000}])


def test_td_ok_raw_url(monkeypatch):
    P, Calls = make(TD.TwelveDataProvider, TD_OK, monkeypatch, ("TWELVEDATA_API_KEY", "k1"))
    Df, Why = P.history("AAPL", "1d")
    assert Why == "" and len(Df) == 2
    assert "adjust=none" in Calls[0] and "symbol=AAPL" in Calls[0]


def test_td_skips(monkeypatch):
    P, Calls = make(TD.TwelveDataProvider, TD_OK, monkeypatch, None)
    assert P.history("AAPL", "1d")[0].empty and not Calls
    P, Calls = make(TD.TwelveDataProvider, TD_OK, monkeypatch, ("TWELVEDATA_API_KEY", "k1"))
    assert P.history("VOD.L", "1d")[0].empty and not Calls
    assert P.history("AAPL", "1h")[0].empty and not Calls


def test_td_minute_limit_retries_once(monkeypatch):
    Lim = json.dumps({"status": "error", "code": 429, "message": "You have run out of API credits for the current minute"})
    P, Calls = make(TD.TwelveDataProvider, [Lim, TD_OK], monkeypatch, ("TWELVEDATA_API_KEY", "k1"))
    Df, Why = P.history("AAPL", "1d")
    assert len(Df) == 2 and len(Calls) == 2 and not P.disabled


def test_td_daily_limit_stops(monkeypatch):
    Lim = json.dumps({"status": "error", "code": 429, "message": "daily credits used k1"})
    P, Calls = make(TD.TwelveDataProvider, Lim, monkeypatch, ("TWELVEDATA_API_KEY", "k1"))
    Df, Why = P.history("AAPL", "1d")
    assert Df.empty and P.disabled and "k1" not in Why


def test_td_unknown_symbol_does_not_disable(monkeypatch):
    Bad = json.dumps({"status": "error", "code": 400, "message": "symbol not found"})
    P, _ = make(TD.TwelveDataProvider, Bad, monkeypatch, ("TWELVEDATA_API_KEY", "k1"))
    for _ in range(3):
        assert P.history("ZZZZ", "1d")[0].empty
    assert not P.disabled


def test_eodhd_ok_uses_raw_close(monkeypatch):
    P, Calls = make(ED.EodhdProvider, EOD_OK, monkeypatch, ("EODHD_API_KEY", "k2"))
    Df, Why = P.history("AAPL", "1d")
    assert Why == "" and len(Df) == 2
    assert "AAPL.US" in Calls[0] and "fmt=json" in Calls[0]
    assert 9.6 not in Df.to_numpy().ravel().tolist()


def test_eodhd_london_symbol_and_skips(monkeypatch):
    P, Calls = make(ED.EodhdProvider, EOD_OK, monkeypatch, ("EODHD_API_KEY", "k2"))
    assert len(P.history("BP.L", "1d")[0]) == 2 and "BP.LSE" in Calls[0]
    Calls.clear()
    assert P.history("SAP.DE", "1d")[0].empty and not Calls
    P, Calls = make(ED.EodhdProvider, EOD_OK, monkeypatch, None)
    assert P.history("AAPL", "1d")[0].empty and not Calls


def test_eodhd_http_codes(monkeypatch):
    H = lambda C: urllib.error.HTTPError("u", C, "m", {}, None)
    P, _ = make(ED.EodhdProvider, H(402), monkeypatch, ("EODHD_API_KEY", "k2"))
    assert P.history("AAPL", "1d")[0].empty and P.disabled
    P, _ = make(ED.EodhdProvider, H(401), monkeypatch, ("EODHD_API_KEY", "k2"))
    assert P.history("AAPL", "1d")[0].empty and P.disabled
    P, _ = make(ED.EodhdProvider, H(404), monkeypatch, ("EODHD_API_KEY", "k2"))
    assert P.history("ZZZZ", "1d")[0].empty and not P.disabled


def test_registered_in_build_fallbacks():
    class S_:
        d = {}
        def i(self, K): return 5
        def s(self, K): return ""
        def f(self, K): return 1.0
    Names = [P.name for P in F.build_fallbacks(S_())]
    assert "TWELVEDATA" in Names and "EODHD" in Names
