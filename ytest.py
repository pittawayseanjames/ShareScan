from ut_cli import HelpParser, add_input
import time
import pandas as pd
import yfinance as yf

TICKERS = ["AAPL", "MSFT", "WEIR.L", "HMWO.L", "^GSPC", "BP.L", "BP", "HSBA.L", "IBM"]

def probe_yfinance_depth(tickers: list[str], delay_s: float = 0.35) -> pd.DataFrame:
    rows = []
    for sym in tickers:
        try:
            df = yf.Ticker(sym).history(
                period="max",
                interval="1d",
                auto_adjust=False,  # keeps raw OHLC + Adj Close, matching dl_providers.py
                actions=False,
            )
        except Exception as exc:
            rows.append({"ticker": sym, "rows": 0, "start": None, "end": None, "years": None, "status": f"ERR: {exc}"})
            time.sleep(delay_s)
            continue

        if df is None or df.empty:
            rows.append({"ticker": sym, "rows": 0, "start": None, "end": None, "years": None, "status": "EMPTY"})
        else:
            idx = pd.to_datetime(df.index).tz_localize(None)
            start, end = idx.min(), idx.max()
            years = round((end - start).days / 365.25, 1)
            rows.append({
                "ticker": sym,
                "rows": len(df),
                "start": start.strftime("%Y-%m-%d"),
                "end": end.strftime("%Y-%m-%d"),
                "years": years,
                "status": "OK",
            })
        time.sleep(delay_s)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    HelpParser(description="Probe Yahoo daily history depth for the built-in sample tickers.").parse_args()
    out = probe_yfinance_depth(TICKERS)
    print(out.to_string(index=False))