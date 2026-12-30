import sqlite3

SQL = """
SELECT ticker,
       MIN(ts) AS first_raw_ts,
       MIN(CASE
             WHEN close > 0
              AND (row_codes = '' OR (
                   row_codes NOT LIKE '%NO_DOWNLOAD%'
               AND row_codes NOT LIKE '%INVALID_OHLC%'
               AND row_codes NOT LIKE '%UNIT_ERROR%'
               AND row_codes NOT LIKE '%QUARANTINED%'
              ))
             THEN ts
           END) AS first_validated_ts
FROM bars
WHERE interval = '1d'
GROUP BY ticker
ORDER BY first_validated_ts ASC
"""

c = sqlite3.connect("file:database/datalayer.sqlite?mode=ro", uri=True)
try:
    for t, raw_ts, val_ts in c.execute(SQL):
        print(f"{t:10} {str(raw_ts or '-'):20} {str(val_ts or '-'):20}")
finally:
    c.close()
