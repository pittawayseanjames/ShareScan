"""dl_providers.py - data sources behind ONE interface: history(ticker, interval, start, end, days).

A provider returns (frame, detected_unit). The frame has Open, High, Low, Close, Adj Close, Volume,
Dividends, Stock Splits; the index is text: 'YYYY-MM-DD' for 1d (exchange-local date) and
'YYYY-MM-DD HH:MM:SS' in UTC for intraday. Swap the source by changing the provider list only.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]
ACTIONS = ["Dividends", "Stock Splits"]
KNOWN = set(REQUIRED + ["Adj Close"] + ACTIONS)
RAW_COLUMNS = REQUIRED + ["Adj Close"] + ACTIONS


class ProviderError(Exception):
    pass


def classify_error(Exc: BaseException) -> str:
    """THROTTLED (Yahoo refuses: rate limit / HTTP 429), NETWORK (timeout, connection), NO_DATA (Yahoo says no
    prices: delisted or unknown symbol) or API_ERROR (anything else: a changed or broken answer, a code error)."""
    Text = f"{type(Exc).__name__} {Exc}".lower()
    if "ratelimit" in Text or "too many requests" in Text or "429" in Text:
        return "THROTTLED"
    if any(K in Text for K in ("timeout", "timed out", "connection", "resolve", "ssl", "network", "unreachable")):
        return "NETWORK"
    if any(K in Text for K in ("pricesmissing", "possibly delisted", "no price data", "no data found", "symbol may be delisted")):
        return "NO_DATA"
    return "API_ERROR"


class Provider:
    name = "BASE"

    def history(self, Ticker: str, Interval: str, Start: str | None = None,
                End: str | None = None, Days: int | None = None) -> tuple[pd.DataFrame, str]:
        raise NotImplementedError


def check_yfinance() -> str:
    """A local file called yfinance.py would shadow the pip package and break every call."""
    import importlib
    Mod = importlib.import_module("yfinance")
    Where = Path(getattr(Mod, "__file__", "") or "").resolve()
    Here = Path(__file__).resolve().parent
    if not hasattr(Mod, "Ticker") or Where.parent == Here:
        raise RuntimeError(
            f"'import yfinance' loaded {Where}, not the pip package. Rename or delete that file "
            f"(for example to yf_helper.py), then check: python -c \"import yfinance; print(yfinance.__file__)\"")
    return f"yfinance {getattr(Mod, '__version__', '?')} from {Where}"


def normalise_frame(Frame: pd.DataFrame | None, Interval: str, Note=None) -> pd.DataFrame:
    if Frame is None or Frame.empty:
        return pd.DataFrame()
    W = Frame.copy()
    if isinstance(W.columns, pd.MultiIndex):
        W.columns = [next((str(P) for P in C if str(P) in KNOWN), str(C[-1])) for C in W.columns]
    W.columns = [str(C) for C in W.columns]
    if not all(F in W.columns for F in REQUIRED):
        return pd.DataFrame()

    try:
        Idx = pd.DatetimeIndex(pd.to_datetime(W.index, errors="coerce"))
    except Exception:
        Idx = pd.DatetimeIndex(pd.to_datetime(W.index, errors="coerce", utc=True))
    Intraday = Interval != "1d"
    if Intraday:
        Idx = Idx.tz_localize("UTC") if Idx.tz is None else Idx.tz_convert("UTC")
        Idx = Idx.tz_localize(None)
        Fmt = "%Y-%m-%d %H:%M:%S"
    else:
        if Idx.tz is not None:
            Idx = Idx.tz_localize(None)  # keep the exchange-local calendar date
        Fmt = "%Y-%m-%d"
    Ok = ~Idx.isna()
    W, Idx = W.loc[Ok], Idx[Ok]
    if W.empty:
        return pd.DataFrame()
    W.index = Idx.strftime(Fmt)
    W.index.name = "ts"

    for F in REQUIRED:
        W[F] = pd.to_numeric(W[F], errors="coerce")
    W = W.dropna(subset=REQUIRED, how="all")
    if W.empty:
        return pd.DataFrame()
    if "Adj Close" not in W.columns:
        W["Adj Close"] = float("nan")
    W["Adj Close"] = pd.to_numeric(W["Adj Close"], errors="coerce")
    for F in ACTIONS:
        if F not in W.columns:
            W[F] = 0.0
        W[F] = pd.to_numeric(W[F], errors="coerce").fillna(0.0)
    W = W[RAW_COLUMNS]

    Later = W.index.duplicated(keep="first")
    if Later.any():
        Dup = list(set(W.index[Later]))
        W = W.loc[~Later].copy()
        Hit = W.index.isin(Dup)
        W.loc[Hit, REQUIRED + ["Adj Close"]] = float("nan")
        W.loc[Hit, ACTIONS] = 0.0
        if Note:
            Note("DUPLICATE_DATE", f"{int(Later.sum())} duplicate row(s) dropped; {int(Hit.sum())} blanked for rescan")
    return W.sort_index()


class YahooProvider(Provider):
    """yfinance is an unofficial scraper: pin its version in requirements.txt."""
    name = "YAHOO"

    def __init__(self, S=None):
        self.S = S
        self.info = check_yfinance()
        import yfinance as yf
        try:
            yf.config.debug.hide_exceptions = False  # real errors reach the layer, so throttling can be told from no data
            self.Raise = {}
        except Exception:
            self.Raise = {"raise_errors": True}

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        import yfinance as yf
        Kw = {"interval": Interval, "auto_adjust": False, "actions": True, "repair": False, **self.Raise}
        if Interval == "15m":
            # Date-only starts can otherwise fall beyond Yahoo's rolling 60-day limit.
            Floor = (datetime.now(timezone.utc) - timedelta(days=59)).strftime("%Y-%m-%d")
            Start = max(Start or Floor, Floor) if not Start else max(Start, Floor)
            if End and End[:10] <= Start[:10]:
                return pd.DataFrame(), ""
        if Start:
            Kw["start"] = Start
            if End:
                Kw["end"] = End
        else:
            Kw["start"] = (datetime.now(timezone.utc) - timedelta(days=int(Days or 59))).strftime("%Y-%m-%d")
        try:
            Obj = yf.Ticker(Ticker)
            Frame = normalise_frame(Obj.history(**Kw), Interval)
        except Exception as Exc:
            raise ProviderError(f"{type(Exc).__name__}: {Exc}") from Exc
        try:
            Unit = Obj.history_metadata.get("currency") or ""
        except Exception:
            Unit = ""
        from dl_db import normalise_unit
        return Frame, normalise_unit(Unit)
