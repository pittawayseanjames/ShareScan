"""dl_twelvedata.py - Twelve Data fallback price provider (US daily bars), used when TWELVEDATA is named in fallback_order_US.
Needs the TWELVEDATA_API_KEY environment variable. Registered in dl_fallback.build_fallbacks."""
from __future__ import annotations

import os
import urllib.error

import pandas as pd

import dl_fallback as F


class TwelveDataProvider(F.FallbackBase):
    """US daily bars, raw (adjust=none), from the Twelve Data free plan (800 credits a day, 8 a minute).
    Needs TWELVEDATA_API_KEY. London is not on the free plan, so other markets are skipped."""
    name = "TWELVEDATA"
    min_gap = 7.6        # seconds between calls: the free plan allows 8 a minute
    minute_wait = 61.0   # wait before the one retry after a per-minute limit answer
    _last = 0.0

    def pace(self) -> None:
        import time
        Wait = self.min_gap - (time.monotonic() - self._last)
        if Wait > 0:
            time.sleep(Wait)
        self._last = time.monotonic()

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        import json, time
        self.reason = ""
        if Interval != "1d":
            return self.none("SKIP: daily bars only")
        if F.market_of(Ticker) != "US":
            return self.none("SKIP: US only (London is not on the free plan)")
        if not self.usable():
            return self.none(self.unusable_reason())
        Key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
        if not Key:
            self.warn_once("TWELVEDATA_API_KEY is not set, skipped")
            return self.none("SKIP: TWELVEDATA_API_KEY not set")
        Period = f"&start_date={pd.Timestamp(Start).strftime('%Y-%m-%d')}" if Start else "&outputsize=100"
        Url = (f"https://api.twelvedata.com/time_series?symbol={F.base_symbol(Ticker)}&interval=1day"
               f"&adjust=none&order=desc{Period}&apikey={Key}")
        Payload = None
        for Attempt in (0, 1):
            self.pace()
            self.count_call()
            Code, Said = 0, ""
            try:
                Payload = json.loads(self.fetch_text(Url, "application/json,*/*;q=0.8"))
                if isinstance(Payload, dict) and Payload.get("status") == "error":
                    Code, Said = int(Payload.get("code") or 0), str(Payload.get("message", ""))
            except urllib.error.HTTPError as Exc:
                Code, Said = Exc.code, f"HTTP {Exc.code}"
            except Exception as Exc:
                self.fail()
                self.log(f"fallback {Ticker} Twelve Data request failed: {type(Exc).__name__}")
                return self.none(f"FAIL: request error {type(Exc).__name__}: {str(Exc)[:100]}")
            Said = Said.replace(Key, "<your key>")[:200]
            if Code == 429 and Attempt == 0 and "minute" in Said.lower():
                time.sleep(self.minute_wait)
                continue
            break
        if Code == 429:
            self.limit_hit()
            self.log(f"fallback Twelve Data limit reached after {self.calls} call(s) this run, it stops for this run: {Said}")
            return self.none(f"FAIL: limit reached: {Said[:100]!r}")
        if Code in (401, 403):
            self.disabled = True
            self.log(f"fallback Twelve Data answered {Code}: key invalid, stopped for this run")
            return self.none(f"FAIL: {Code} key invalid, stops for this run")
        if Code in (400, 404):
            return self.none(f"FAIL: no data for this symbol ({Said[:80]!r})")
        if Code:
            self.fail()
            return self.none(f"FAIL: {Code} {Said[:100]!r}")
        Values = Payload.get("values") if isinstance(Payload, dict) else None
        if not Values:
            self.fail()
            return self.none("FAIL: no 'values' in reply")
        Raw = pd.DataFrame([{"Date": str(V.get("datetime", ""))[:10], "Open": V.get("open"), "High": V.get("high"),
                             "Low": V.get("low"), "Close": V.get("close"), "Volume": V.get("volume")} for V in Values])
        self.failures = 0
        return F.finish_frame(Raw, Start, End), ""
