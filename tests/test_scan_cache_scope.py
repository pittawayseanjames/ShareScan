import sqlite3

import scan_data


def database(value):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE bars (ticker, interval, ts, row_codes, close)")
    conn.execute("INSERT INTO bars VALUES ('SPY','1d','2021-01-08','',?)", (value,))
    return conn


def test_benchmark_rows_do_not_survive_connection_or_data_changes():
    first = database(100)
    try:
        assert scan_data.latest_rows(first, 'SPY', '2021-01-09', 1, ['close'])[0]['close'] == 100
        first.execute("UPDATE bars SET close=120")
        assert scan_data.latest_rows(first, 'SPY', '2021-01-09', 1, ['close'])[0]['close'] == 120
    finally:
        first.close()
    second = database(200)
    try:
        assert scan_data.latest_rows(second, 'SPY', '2021-01-09', 1, ['close'])[0]['close'] == 200
    finally:
        second.close()
