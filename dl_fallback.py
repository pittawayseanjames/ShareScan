"""dl_fallback.py - fallback price sources ported from RecoveryScan.py 72.8:
 STOOQ, FT, ALPHAVANTAGE, AKSHARE, SPARCERO, TWELVEDATA and EODHD.

Used ONLY when Yahoo has nothing for a ticker or for rows being repaired. Every fallback row is checked
against the stored Yahoo closes first (dl_fetch: overlap match, decimal-unit rescale, quarantine).
Fallbacks return raw prices; missing adjustment fields are filled by finish_frame.

STOOQ  daily CSV, needs the STOOQ_API_KEY environment variable. Suffix map from the old scan.
ALPHAVANTAGE  TIME_SERIES_DAILY, last 100 bars, needs AV_API_KEY. US and London (.LON) only.
AKSHARE  US daily bars (Sina) through the akshare package. Skipped, with one note, if not installed.
FT     markets.ft.com historical-prices page, London (.L) tickers only. The page holds only the most
       recent weeks, so FT is skipped when the rows needed are older than fallback_ft_max_age_days
       (settings table; 49 = 7 weeks). Today's bar is never taken. If FT changes its layout the parser
       returns nothing (it never guesses). Not verified against the live site from here.
SPARCERO  London daily bars by ISIN. Needs SPARCERO_API_KEY.
TWELVEDATA  US daily bars only. Needs TWELVEDATA_API_KEY.
EODHD  US and London daily bars. Needs EODHD_API_KEY.

Run limits come from settings and the shared fallback_max_calls_per_run budget.
The configured market order is followed by eligible unlisted Twelve Data and
EODHD providers. Provider market checks still apply.
"""
from __future__ import annotations

import io
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from html.parser import HTMLParser

import numpy as np
import pandas as pd

from dl_providers import Provider, normalise_frame

STOOQ_SUFFIX = {"": ".US", ".US": ".US", ".L": ".UK", ".PA": ".FR", ".DE": ".DE", ".AS": ".NL", ".MI": ".IT",
                ".MC": ".ES", ".SW": ".CH", ".ST": ".SE", ".CO": ".DK", ".HE": ".FI", ".OL": ".NO", ".BR": ".BE",
                ".LS": ".PL", ".IR": ".IE", ".VI": ".AT"}
FT_CURRENCY = {"GBp": "GBX", "GBP": "GBP", "USD": "USD", "EUR": "EUR"}
FT_ROOT = "https://markets.ft.com/data/{}/tearsheet/historical?s="
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-GB,en;q=0.9",
}


def decode_body(Raw: bytes, Encoding: str = "") -> str:
    """Response bytes to text. gzip is asked for: the FT page is large, and mobile data is the slow part."""
    if (Encoding or "").lower() == "gzip" or Raw[:2] == b"\x1f\x8b":
        import gzip
        Raw = gzip.decompress(Raw)
    return Raw.decode("utf-8", errors="replace")


def price_tables(Html: str) -> str:
    """Only the table(s) that look like the price history, so the parser does not walk the whole page.
    The whole page is used when no such table is found."""
    Blocks = [M.group(0) for M in re.finditer(r"<table\b.*?</table>", Html, re.S | re.I)
              if "date" in M.group(0).lower() and "close" in M.group(0).lower()]
    return "\n".join(Blocks) if Blocks else Html


def suffix_of(Ticker: str) -> str:
    I = Ticker.rfind(".")
    return Ticker[I:].upper() if I > 0 else ""


def base_symbol(Ticker: str) -> str:
    S = suffix_of(Ticker)
    return Ticker[: -len(S)] if S else Ticker


def market_of(Ticker: str) -> str:
    """US, UK or OTHER: picks the provider order."""
    S = suffix_of(Ticker)
    return "US" if S in ("", ".US") else ("UK" if S == ".L" else "OTHER")


def stooq_symbol(Ticker: str) -> str:
    S = suffix_of(Ticker)
    return base_symbol(Ticker).lower() + STOOQ_SUFFIX.get(S, S).lower()


class FallbackBase(Provider):
    """Shared limits: a per-run call cap, and a stop after max_failures failures in a row."""
    max_age_days: int | None = None
    backoff_on_empty = False  # an empty answer from a fallback is not a sign of throttling

    budget: list | None = None  # shared [calls left in this run] across all fallbacks, set by build_fallbacks
    budget_max: int = 0
    paused: str = ""  # set by build_fallbacks from the database: why the provider is off until a later time
    reason: str = ""  # why the last history() call returned nothing: "SKIP: ..." (no request made) or "FAIL: ..." (a request was made)
    pause_hook = None  # callable(provider name): remember in the database that a daily limit was hit

    def __init__(self, MaxCalls: int = 100, MaxFailures: int = 2, Log=print):
        self.max_calls, self.max_failures, self.log = MaxCalls, MaxFailures, Log
        self.begin_run()

    def begin_run(self) -> None:
        self.calls, self.failures, self.disabled, self._warned = 0, 0, bool(self.paused), set()
        if self.budget is not None:
            self.budget[0] = self.budget_max

    def limit_hit(self) -> None:
        """A daily limit was reached: stop for this run and remember it, so the next runs do not spend a call to find out."""
        self.disabled = True
        if self.pause_hook is not None:
            self.pause_hook(self.name)

    def warn_once(self, Text: str) -> None:
        if Text not in self._warned:
            self._warned.add(Text)
            self.log(f"fallback {self.name}: {Text}")

    def usable(self) -> bool:
        return not self.disabled and self.calls < self.max_calls and (self.budget is None or self.budget[0] > 0)

    def unusable_reason(self) -> str:
        if self.paused:
            return f"SKIP: paused until {self.paused} UTC (daily limit hit earlier)"
        if self.disabled:
            return "SKIP: stopped for this run (failures in a row or limit hit)"
        if self.calls >= self.max_calls:
            return f"SKIP: provider call cap reached ({self.calls}/{self.max_calls})"
        return "SKIP: shared fallback call budget used up"

    def none(self, Why: str) -> tuple:
        """Empty answer with the reason kept for the caller's log."""
        self.reason = Why
        return pd.DataFrame(), ""

    def count_call(self) -> None:
        self.calls += 1
        if self.budget is not None:
            self.budget[0] -= 1

    def fail(self) -> None:
        self.failures += 1
        if self.failures >= self.max_failures:
            self.disabled = True
            self.log(f"fallback {self.name}: failed {self.failures} times in a row, stopped for this run")

    def fetch_text(self, Url: str, Accept: str | None = None) -> str:
        Req = urllib.request.Request(Url, headers={**HEADERS, "Accept-Encoding": "gzip",
                                                   **({"Accept": Accept} if Accept else {})})
        with urllib.request.urlopen(Req, timeout=30) as R:
            Head = getattr(R, "headers", None)
            return decode_body(R.read(), Head.get("Content-Encoding", "") if Head is not None else "")


# ------------------------------------------------------------------ Stooq
class StooqProvider(FallbackBase):
    name = "STOOQ"

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        self.reason = ""
        if Interval != "1d":
            return self.none("SKIP: daily bars only")
        if not self.usable():
            return self.none(self.unusable_reason())
        Key = os.environ.get("STOOQ_API_KEY", "").strip()
        if not Key:
            self.warn_once("STOOQ_API_KEY is not set, skipped")
            return self.none("SKIP: STOOQ_API_KEY not set")
        if suffix_of(Ticker) not in STOOQ_SUFFIX:
            return self.none(f"SKIP: no Stooq suffix for {suffix_of(Ticker) or 'US'}")
        Url = f"https://stooq.com/q/d/l/?s={stooq_symbol(Ticker)}&i=d&apikey={Key}"
        self.count_call()
        try:
            Text = self.fetch_text(Url)
        except Exception as Exc:
            self.fail()
            self.log(f"fallback {Ticker} Stooq request failed: {Exc}")
            return self.none(f"FAIL: request error {type(Exc).__name__}: {str(Exc)[:100]}")
        Low = Text.lower()
        if "daily hits limit" in Low or "exceeded" in Low:
            self.limit_hit()
            self.log(f"fallback {Ticker} Stooq quota reached, Stooq stops for this run")
            return self.none(f"FAIL: quota reached: {Text[:100]!r}")
        if not Text.strip() or "<html" in Low or "no data" in Low:
            self.fail()
            return self.none(f"FAIL: not a CSV (blank, HTML or 'no data'): {Text[:100]!r}")
        try:
            Raw = pd.read_csv(io.StringIO(Text))
        except Exception as Exc:
            self.fail()
            return self.none(f"FAIL: CSV unreadable ({type(Exc).__name__}): {Text[:100]!r}")
        Need = ["Date", "Open", "High", "Low", "Close", "Volume"]
        if not all(C in Raw.columns for C in Need):
            self.fail()
            return self.none(f"FAIL: CSV header is not Date,Open,High,Low,Close,Volume: {Text[:100]!r}")
        self.failures = 0
        return finish_frame(Raw[Need], Start, End), ""


def finish_frame(Raw: pd.DataFrame, Start=None, End=None) -> pd.DataFrame:
    """Date, Open, High, Low, Close, Volume -> provider frame (Adj Close empty, no actions)."""
    if Raw is None or Raw.empty:
        return pd.DataFrame()
    F = Raw.copy()
    F["Date"] = pd.to_datetime(F["Date"], errors="coerce")
    F = F.dropna(subset=["Date"]).set_index("Date")
    F = normalise_frame(F, "1d")
    if F.empty:
        return F
    if Start:
        F = F[F.index >= Start]
    if End:
        F = F[F.index < End]
    return F


# ------------------------------------------------------------------ FT
class FtTableParser(HTMLParser):
    """Every table row of an HTML page as a list of cell texts."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.Rows: list[list[str]] = []
        self.Row = None
        self.Cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.Row = []
        elif tag in ("td", "th") and self.Row is not None:
            self.Cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.Row is not None and self.Cell is not None:
            self.Row.append(" ".join("".join(self.Cell).split()))
            self.Cell = None
        elif tag == "tr" and self.Row is not None:
            if self.Row:
                self.Rows.append(self.Row)
            self.Row = None

    def handle_data(self, data):
        if self.Cell is not None:
            self.Cell.append(data)


def parse_ft_number(Text: str) -> float:
    Hit = re.search(r"-?\d[\d,]*\.?\d*", Text or "")
    return float(Hit.group(0).replace(",", "")) if Hit else float("nan")


def parse_ft_volume(Text: str) -> float:
    """FT prints the volume twice in one cell: the full number, then 92.04k. The first full number is
    taken. Without separators a repeated number (989989) is cut to its first half."""
    Grouped = re.search(r"\d{1,3}(?:,\d{3})+", Text or "")      # 423,657 stuck to 423.66k reads 423,657423.66k: stop after the last full group
    if Grouped:
        return float(Grouped.group(0).replace(",", ""))
    Hit = re.search(r"\d[\d,]*", Text or "")
    if not Hit:
        return float("nan")
    Digits = Hit.group(0)
    if "," not in Digits and len(Digits) >= 2 and len(Digits) % 2 == 0:
        Half = len(Digits) // 2
        if Digits[:Half] == Digits[Half:]:
            Digits = Digits[:Half]
    return float(Digits.replace(",", ""))


def parse_ft_date(Text: str) -> str | None:
    Hit = re.search(r"([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})", Text or "")
    if not Hit:
        return None
    for Fmt in ("%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(" ".join(Hit.groups()), Fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def parse_ft_page(Html: str) -> pd.DataFrame:
    """Date, Open, High, Low, Close, Volume from the FT historical table. Empty when the headers
    are not the expected ones (a layout change)."""
    P = FtTableParser()
    try:
        P.feed(price_tables(Html))
    except Exception:
        return pd.DataFrame()
    Keys = ("date", "open", "high", "low", "close", "volume")
    Index: dict[str, int] = {}
    Records = []
    for Row in P.Rows:
        Names = [C.strip().lower() for C in Row]
        if not Index:
            if all(any(N.startswith(K) for N in Names) for K in Keys):
                Index = {K: next(I for I, N in enumerate(Names) if N.startswith(K)) for K in Keys}
            continue
        if len(Row) <= max(Index.values()):
            continue
        Day = parse_ft_date(Row[Index["date"]])
        if Day is None:
            continue
        Records.append({"Date": Day, "Open": parse_ft_number(Row[Index["open"]]), "High": parse_ft_number(Row[Index["high"]]),
                        "Low": parse_ft_number(Row[Index["low"]]), "Close": parse_ft_number(Row[Index["close"]]),
                        "Volume": parse_ft_volume(Row[Index["volume"]])})
    return pd.DataFrame(Records)


class FtProvider(FallbackBase):
    """London tickers only, last resort. Prices are in the unit the page uses (GBX for a GBp ticker)."""
    name = "FT"

    def __init__(self, Lookup=None, MaxAgeDays: int = 49, MaxRequestsPerTicker: int = 6, **Kw):
        """Lookup(ticker) -> (price unit, instrument type); default ('GBp', '')."""
        super().__init__(**Kw)
        self.lookup = Lookup or (lambda T: ("GBp", ""))
        self.max_age_days, self.max_requests = MaxAgeDays, MaxRequestsPerTicker

    def begin_run(self) -> None:
        super().begin_run()
        self.cache: dict[str, pd.DataFrame] = {}
        self.why: dict[str, str] = {}

    def urls(self, Ticker: str) -> list[str]:
        Unit, Kind = self.lookup(Ticker)
        Code = FT_CURRENCY.get(Unit, "GBX")
        Base = base_symbol(Ticker)
        Fund = any(K in (Kind or "").upper() for K in ("ETF", "ETC", "ETN", "FUND"))
        Kinds = ("etfs", "equities") if Fund else ("equities", "etfs")
        Codes = [Code] + [C for C in ("GBX", "GBP", "USD") if C != Code]
        Urls = [FT_ROOT.format(Kinds[0]) + f"{Base}:LSE:{C}" for C in Codes]
        Urls.append(FT_ROOT.format(Kinds[1]) + f"{Base}:LSE:{Code}")
        Urls.append(FT_ROOT.format("equities") + f"{Base}:LSE")
        return Urls[: self.max_requests]

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        self.reason = ""
        if Interval != "1d":
            return self.none("SKIP: daily bars only")
        if suffix_of(Ticker) != ".L":
            return self.none("SKIP: London tickers only")
        if Ticker not in self.cache and not self.usable():
            return self.none(self.unusable_reason())
        if Ticker not in self.cache:
            Page = pd.DataFrame()
            Why = []
            for Url in self.urls(Ticker):
                if not self.usable():
                    Why.append(self.unusable_reason())
                    break
                self.count_call()
                try:
                    Html = self.fetch_text(Url)
                except urllib.error.HTTPError as Exc:
                    Why.append(f"HTTP {Exc.code}")
                    if Exc.code in (401, 403, 429):
                        self.disabled = True
                        self.log(f"fallback FT answered HTTP {Exc.code}, FT stops for this run")
                        return self.none(f"FAIL: HTTP {Exc.code}, FT stops for this run")
                    continue
                except Exception as Exc:
                    self.log(f"fallback {Ticker} FT request failed: {Exc}")
                    Why.append(f"{type(Exc).__name__}: {str(Exc)[:60]}")
                    continue
                Page = parse_ft_page(Html)
                if not Page.empty:
                    break
                Why.append(f"no price table (layout change?): {' '.join(Html[:100].split())!r}")
            self.cache[Ticker] = Page
            self.why[Ticker] = "FAIL: " + "; ".join(Why[-3:]) if Page.empty else ""
        Page = self.cache[Ticker]
        if Page.empty:
            return self.none(self.why.get(Ticker) or "FAIL: no page parsed")
        Today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        Page = Page[Page["Date"] < Today]  # today's bar is not final
        return finish_frame(Page, Start, End), "GBp"


# ------------------------------------------------------------------ Alpha Vantage
class AlphaVantageProvider(FallbackBase):
    """TIME_SERIES_DAILY, compact (the last 100 bars), raw prices. Free keys are tightly limited."""
    name = "ALPHAVANTAGE"
    max_history_rows = 100

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        import json
        self.reason = ""
        if Interval != "1d":
            return self.none("SKIP: daily bars only")
        if market_of(Ticker) not in ("US", "UK"):
            return self.none("SKIP: US and London only")
        if not self.usable():
            return self.none(self.unusable_reason())
        Key = os.environ.get("AV_API_KEY", "").strip()
        if not Key:
            self.warn_once("AV_API_KEY is not set, skipped")
            return self.none("SKIP: AV_API_KEY not set")
        Symbol = base_symbol(Ticker) + (".LON" if suffix_of(Ticker) == ".L" else "")
        Url = (f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={Symbol}"
               f"&outputsize=compact&apikey={Key}")
        self.count_call()
        try:
            Payload = json.loads(self.fetch_text(Url, "application/json,*/*;q=0.8"))
        except Exception as Exc:
            self.fail()
            self.log(f"fallback {Ticker} Alpha Vantage request failed: {Exc}")
            return self.none(f"FAIL: request error {type(Exc).__name__}: {str(Exc)[:100]}")
        if "Note" in Payload or "Information" in Payload:
            self.limit_hit()
            Said = str(Payload.get("Information") or Payload.get("Note") or "")[:300]
            if Key:
                Said = Said.replace(Key, "<your key>")  # the reply repeats the API key
            self.log(f"fallback Alpha Vantage limit reached after {self.calls} call(s) this run, it stops for this run. "
                     f"Alpha Vantage said: {Said}")
            return self.none(f"FAIL: limit reached: {Said[:100]!r}")
        Series = Payload.get("Time Series (Daily)")
        if not isinstance(Series, dict) or not Series:
            self.fail()
            return self.none(f"FAIL: no 'Time Series (Daily)' in reply, keys {sorted(Payload)[:4]}")
        Raw = pd.DataFrame([{"Date": Day, "Open": Bar.get("1. open"), "High": Bar.get("2. high"), "Low": Bar.get("3. low"),
                             "Close": Bar.get("4. close"), "Volume": Bar.get("5. volume")} for Day, Bar in Series.items()])
        self.failures = 0
        return finish_frame(Raw, Start, End), ""


# ------------------------------------------------------------------ AKShare (US)
class AkShareProvider(FallbackBase):
    """US daily bars (Sina) through akshare. AKShare renamed stock_us_daily to stock_us_hist_sina:
    the new name is tried first, the old one for old installs."""
    name = "AKSHARE"

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        self.reason = ""
        if Interval != "1d":
            return self.none("SKIP: daily bars only")
        if market_of(Ticker) != "US":
            return self.none("SKIP: US only")
        if not self.usable():
            return self.none(self.unusable_reason())
        try:
            import akshare as ak
        except ImportError:
            self.warn_once("akshare is not installed, skipped")
            return self.none("SKIP: akshare not installed")
        Function = next((getattr(ak, N) for N in ("stock_us_hist_sina", "stock_us_daily") if hasattr(ak, N)), None)
        if Function is None:
            self.warn_once("no US daily function found in this akshare, skipped")
            return self.none("SKIP: no US daily function in this akshare")
        Symbol = base_symbol(Ticker)
        self.count_call()
        try:
            try:
                Raw = Function(symbol=Symbol, adjust="")
            except TypeError:
                Raw = Function(symbol=Symbol)
        except Exception as Exc:
            self.fail()
            self.log(f"fallback {Ticker} AKShare request failed: {Exc}")
            return self.none(f"FAIL: request error {type(Exc).__name__}: {str(Exc)[:100]}")
        if Raw is None or not isinstance(Raw, pd.DataFrame) or Raw.empty:
            return self.none("FAIL: empty answer")
        Raw = Raw.rename(columns={"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
        if "Date" not in Raw.columns or not all(C in Raw.columns for C in ("Open", "High", "Low", "Close", "Volume")):
            return self.none(f"FAIL: unexpected columns {list(Raw.columns)[:8]}")
        self.failures = 0
        return finish_frame(Raw[["Date", "Open", "High", "Low", "Close", "Volume"]], Start, End), ""


# ------------------------------------------------------------------ Sparcero (MiFID II post-trade, London)
SPARCERO_BASE = "https://mifid.sparcero.com/api/1.0"
SPARCERO_VENUES = {".L": "XLON"}
SPARCERO_CURRENCIES = {".L": ("GBP", "GBX", "GBp")}


def isin_ok(Isin: str) -> bool:
    """Format and check digit; one implementation (dl_db.clean_isin) for the table, the importer and the providers."""
    import dl_db
    return bool(Isin) and dl_db.clean_isin(Isin) == Isin


def isin_with_check(Body11: str) -> str:
    """The 12-character ISIN for an 11-character body (used by tests and tools)."""
    for D in "0123456789":
        if isin_ok(Body11.upper() + D):
            return Body11.upper() + D
    raise ValueError(Body11)


def load_isin_map(Path_) -> dict[str, tuple[str, str]]:
    """isin_map.csv: Ticker,ISIN[,Currency] -> {TICKER: (ISIN, currency or '')}. Missing file = empty map."""
    import csv
    Out: dict[str, tuple[str, str]] = {}
    try:
        with open(Path_, newline="", encoding="utf-8-sig") as F:
            for Row in csv.DictReader(F):
                T, I = (Row.get("Ticker") or "").strip().upper(), (Row.get("ISIN") or "").strip().upper()
                if T and isin_ok(I):
                    Out[T] = (I, (Row.get("Currency") or "").strip())
    except OSError:
        pass
    return Out


def isins_from_db(Conn) -> dict[str, tuple[str, str]]:
    """{TICKER: (ISIN, preferred currency)} for tickers whose isin column is set and valid. USD/EUR lines prefer that series."""
    Out: dict[str, tuple[str, str]] = {}
    try:
        Rows = Conn.execute("SELECT ticker, isin, currency FROM tickers WHERE isin <> ''").fetchall()
    except Exception:
        return Out
    for T, I, C in Rows:
        if isin_ok(I or ""):
            Out[str(T).upper()] = (I, (C or "").strip().upper() if (C or "").strip().upper() in ("USD", "EUR") else "")
    return Out


def sparcero_candles(Payload: dict, Isin: str, Prefer: tuple[str, ...] = ()) -> tuple[pd.DataFrame, str]:
    """One instrument's daily candles from a candles reply -> (frame Date/Open/High/Low/Close/Volume, why-empty).
    Picks the series in the preferred currency; the unfinished (running) day is dropped."""
    Series = [S_ for S_ in Payload.get("series", []) if str(S_.get("isin", "")).upper() == Isin.upper()]
    if not Series:
        return pd.DataFrame(), "no series for this ISIN"
    Have = [str(S_.get("currency", "")) for S_ in Series]
    Pick = next((S_ for P in Prefer for S_ in Series if str(S_.get("currency", "")).lower() == P.lower()), None)
    if Pick is None:
        if Prefer:
            return pd.DataFrame(), f"no {'/'.join(Prefer)} series (found {','.join(Have) or 'none'})"
        Pick = max(Series, key=lambda X: len(X.get("candles", [])))
    if Pick.get("unit") == "percent":
        return pd.DataFrame(), "prices are in percent of nominal"
    Fields = Payload.get("fields") or ["t", "o", "h", "l", "c", "v", "n"]
    Candles = Pick.get("candles") or []
    if not Candles:
        return pd.DataFrame(), "no candles"
    if Payload.get("unfinished") or Pick.get("unfinished"):
        Candles = Candles[:-1]
    F = pd.DataFrame(Candles, columns=Fields[: len(Candles[0])])
    if not all(C in F.columns for C in ("t", "o", "h", "l", "c", "v")):
        return pd.DataFrame(), f"unexpected fields {list(F.columns)}"
    F["Date"] = pd.to_datetime(F["t"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    F = F.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    return F[["Date", "Open", "High", "Low", "Close", "Volume"]], ""


class SparceroProvider(FallbackBase):
    """Daily bars for London (.L) tickers from Sparcero's MiFID II post-trade candles (interval=1d, official session).
    Needs SPARCERO_API_KEY and an ISIN set for the ticker (tickers.isin); a ticker without one is skipped. Used only when SPARCERO is named in
    fallback_order_<market>. Quoted in pounds: the overlap check rescales pence tickers (fallback_rescale_factors).
    Data by Sparcero (attribution is required if this data is shown)."""
    name = "SPARCERO"

    def __init__(self, MaxCalls: int = 200, MaxFailures: int = 2, Log=print, MapPath=None, Isins: dict | None = None):
        super().__init__(MaxCalls, MaxFailures, Log)
        self.map_path = MapPath
        self._map: dict | None = Isins   # {TICKER: (ISIN, preferred currency)} from tickers.isin; the csv is only the old way

    def isin_map(self) -> dict:
        if self._map is None:
            self._map = load_isin_map(self.map_path) if self.map_path else {}
        return self._map

    def fetch_authed(self, Url: str, Key: str) -> str:
        Req = urllib.request.Request(Url, headers={"Authorization": f"Bearer {Key}", "Accept": "application/json",
                                                   "Accept-Encoding": "gzip", "User-Agent": HEADERS["User-Agent"]})
        with urllib.request.urlopen(Req, timeout=30) as R:
            Head = getattr(R, "headers", None)
            return decode_body(R.read(), Head.get("Content-Encoding", "") if Head is not None else "")

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        self.reason = ""
        import json
        if Interval != "1d":
            return self.none("SKIP: daily bars only")
        Sfx = suffix_of(Ticker)
        if Sfx not in SPARCERO_VENUES:
            return self.none("SKIP: London tickers only")
        if not self.usable():
            return self.none(self.unusable_reason())
        Key = os.environ.get("SPARCERO_API_KEY", "").strip()
        if not Key:
            self.warn_once("SPARCERO_API_KEY is not set, skipped")
            return self.none("SKIP: SPARCERO_API_KEY not set")
        Entry = self.isin_map().get(Ticker.upper())
        if not Entry:
            return self.none("SKIP: no ISIN set for this ticker")
        Isin, Cur = Entry
        Prefer = (Cur,) if Cur else SPARCERO_CURRENCIES[Sfx]
        Period = f"&from={Start}" if Start else "&range=1y"
        if End:
            Period += f"&to={(pd.Timestamp(End) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}"  # End is exclusive here, Sparcero's to is inclusive
        Url = f"{SPARCERO_BASE}/cgi/candles/?isin={Isin}&operatingVenue={SPARCERO_VENUES[Sfx]}&interval=1d{Period}"
        self.count_call()
        try:
            Text = self.fetch_authed(Url, Key)
        except urllib.error.HTTPError as Exc:
            if Exc.code == 404:
                return self.none("FAIL: HTTP 404 no data for this instrument/period")
            if Exc.code == 429:
                self.limit_hit()
                return self.none(f"FAIL: HTTP 429 limit reached (Retry-After {getattr(Exc, 'headers', {}) and Exc.headers.get('Retry-After', '?')}), stops for this run")
            if Exc.code in (401, 403):
                self.disabled = True
                self.log(f"fallback SPARCERO answered HTTP {Exc.code}: key missing or invalid, stopped for this run")
                return self.none(f"FAIL: HTTP {Exc.code} key missing or invalid, stops for this run")
            self.fail()
            return self.none(f"FAIL: HTTP {Exc.code}")
        except Exception as Exc:
            self.fail()
            self.log(f"fallback {Ticker} Sparcero request failed: {Exc}")
            return self.none(f"FAIL: request error {type(Exc).__name__}: {str(Exc)[:100]}")
        try:
            Payload = json.loads(Text)
        except ValueError:
            self.fail()
            return self.none(f"FAIL: not JSON: {Text[:100]!r}")
        Raw, Why = sparcero_candles(Payload, Isin, Prefer)
        if Raw.empty:
            return self.none(f"FAIL: {Why}")
        self.failures = 0
        return finish_frame(Raw, Start, End), ""


def build_fallbacks(S, Lookup=None, Log=print, Conn=None, Now=None) -> list[Provider]:
    """All seven fallbacks with call limits from the settings table.
    With a database connection, a provider that hit its daily limit stays off until provider_pause_hours
    have passed (dl_db.provider_state), and a limit hit in this run is remembered."""
    from dl_twelvedata import TwelveDataProvider  # imported here: these modules import dl_fallback
    from dl_eodhd import EodhdProvider
    Fails = S.i("fallback_max_failures")
    List = [
        StooqProvider(S.i("fallback_stooq_max_calls"), Fails, Log),
        FtProvider(Lookup, S.i("fallback_ft_max_age_days"), S.i("fallback_ft_max_requests_per_ticker"),
                   MaxCalls=S.i("fallback_ft_max_calls"), MaxFailures=Fails, Log=Log),
        AlphaVantageProvider(S.i("fallback_av_max_calls"), Fails, Log),
        AkShareProvider(S.i("fallback_akshare_max_calls"), Fails, Log),
        SparceroProvider(S.i("fallback_sparcero_max_calls") if "fallback_sparcero_max_calls" in S.d else 200, Fails, Log,
                         Path(__file__).resolve().parent / (S.s("sparcero_isin_file") if "sparcero_isin_file" in S.d else "isin_map.csv"),
                         Isins=isins_from_db(Conn) if Conn is not None else None),
        TwelveDataProvider(S.i("fallback_twelvedata_max_calls") if "fallback_twelvedata_max_calls" in S.d else 100, Fails, Log),
        EodhdProvider(S.i("fallback_eodhd_max_calls") if "fallback_eodhd_max_calls" in S.d else 15, Fails, Log),
    ]
    Budget = [S.i("fallback_max_calls_per_run")]
    for P in List:
        P.budget, P.budget_max = Budget, Budget[0]
        if Conn is not None:
            import dl_db
            Until = dl_db.paused_until(Conn, P.name, Now)
            if Until:
                P.paused = Until
                P.disabled = True
                Log(f"fallback {P.name}: paused until {Until} UTC (daily limit hit earlier), no requests this run")
            P.pause_hook = (lambda Name, S=S: dl_db.pause_provider(Conn, Name, S.f("provider_pause_hours"), Now))
    return List
