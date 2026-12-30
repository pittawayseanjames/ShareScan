"""dl_eodhd.py - EODHD fallback price provider for US and London daily bars.
It is ordered by fallback_order_<market> when listed, or appended after listed providers.
Needs the EODHD_API_KEY environment variable. Registered in dl_fallback.build_fallbacks."""
from __future__ import annotations

import os
import urllib.error

import pandas as pd

import dl_fallback as F


class EodhdProvider(F.FallbackBase):
    """US and London daily bars, raw (as traded), from EODHD. Needs EODHD_API_KEY.
    Access depends on the account plan. The local per-run cap is set by
    fallback_eodhd_max_calls. The overlap check can rescale pence/pounds."""
    name = "EODHD"

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        import json
        self.reason = ""
        if Interval != "1d":
            return self.none("SKIP: daily bars only")
        Market = F.market_of(Ticker)
        if Market not in ("US", "UK"):
            return self.none("SKIP: US and London only")
        if not self.usable():
            return self.none(self.unusable_reason())
        Key = os.environ.get("EODHD_API_KEY", "").strip()
        if not Key:
            self.warn_once("EODHD_API_KEY is not set, skipped")
            return self.none("SKIP: EODHD_API_KEY not set")
        From = pd.Timestamp(Start) if Start else pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=150)
        Url = (f"https://eodhd.com/api/eod/{F.base_symbol(Ticker)}.{"LSE" if Market == "UK" else "US"}?api_token={Key}&fmt=json&period=d"
               f"&from={From.strftime('%Y-%m-%d')}")
        self.count_call()
        try:
            Payload = json.loads(self.fetch_text(Url, "application/json,*/*;q=0.8"))
        except urllib.error.HTTPError as Exc:
            if Exc.code == 404:
                return self.none("FAIL: HTTP 404 no data for this symbol")
            if Exc.code in (402, 429):
                self.limit_hit()
                return self.none(f"FAIL: HTTP {Exc.code} limit reached, stops for this run")
            if Exc.code in (401, 403):
                self.disabled = True
                self.log(f"fallback EODHD answered HTTP {Exc.code}: key invalid, stopped for this run")
                return self.none(f"FAIL: HTTP {Exc.code} key invalid, stops for this run")
            self.fail()
            return self.none(f"FAIL: HTTP {Exc.code}")
        except Exception as Exc:
            self.fail()
            self.log(f"fallback {Ticker} EODHD request failed: {type(Exc).__name__}")
            return self.none(f"FAIL: request error {type(Exc).__name__}: {str(Exc)[:100]}")
        if not isinstance(Payload, list) or not Payload:
            self.fail()
            return self.none("FAIL: empty or non-list reply")
        Raw = pd.DataFrame([{"Date": R.get("date"), "Open": R.get("open"), "High": R.get("high"), "Low": R.get("low"),
                             "Close": R.get("close"), "Volume": R.get("volume")} for R in Payload])
        self.failures = 0
        return F.finish_frame(Raw, Start, End), ""
