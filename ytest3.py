import sqlite3
import pandas as pd
import yfinance as yf

TICKERS = ("BP", "BP.L")

SQL = """
SELECT ticker,
       COUNT(*) AS rows,
       MIN(ts) AS first_raw,
       MIN(CASE WHEN close > 0 AND (row_codes = '' OR (
           row_codes NOT LIKE '%NO_DOWNLOAD%' AND row_codes NOT LIKE '%INVALID_OHLC%'
           AND row_codes NOT LIKE '%UNIT_ERROR%' AND row_codes NOT LIKE '%QUARANTINED%'
       )) THEN ts END) AS first_val,
       MAX(ts) AS last_ts
FROM bars
WHERE interval = '15m' AND ticker IN ('BP', 'BP.L')
GROUP BY ticker
ORDER BY ticker
"""

c = sqlite3.connect("file:database/datalayer.sqlite?mode=ro", uri=True)
try:
    db_rows = c.execute(SQL).fetchall()
finally:
    c.close()

print("SQLite 15m:")
if not db_rows:
    print("  (no 15m rows for BP / BP.L)")
for t, rows, first_raw, first_val, last_ts in db_rows:
    print(f"  {t:6} rows={rows:6d}  raw={first_raw or '-'}  val={first_val or '-'}  last={last_ts or '-'}")

print("\nyfinance 15m (live, max ~60d):")
for sym in TICKERS:
    df = yf.Ticker(sym).history(period="60d", interval="15m", auto_adjust=False, actions=False)
    if df is None or df.empty:
        print(f"  {sym:6} EMPTY")
    else:
        idx = pd.to_datetime(df.index).tz_localize(None)
        print(f"  {sym:6} rows={len(df):6d}  start={idx.min()}  end={idx.max()}")
