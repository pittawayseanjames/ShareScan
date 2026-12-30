"""Delta writes must match full replacements, including indicator invalidation."""
import sqlite3

import pytest
import dl_db
import dl_migrate
from test_downloader_regressions import db, frame


@pytest.mark.parametrize('change', ['append', 'price', 'insert', 'delete', 'metadata', 'mixed', 'disjoint', 'remove_all'])
def test_delta_matches_full_replace(db, change):
    dl_migrate.migrate(db, Log=lambda _: None)
    db.execute("INSERT INTO tickers(ticker,benchmark) VALUES ('DEP','ABC')")
    old = frame(['2026-12-01', '2026-12-02', '2026-12-03', '2026-12-04'])
    dl_db.replace_bars(db, 'ABC', '1d', old)
    db.execute("UPDATE bars SET SMA50=123, Ret1=0.25 WHERE ticker='ABC'")
    db.execute("UPDATE indicator_state SET dirty_from=''")
    db.commit()
    old = dl_db.load_bars(db, 'ABC', '1d')
    new = old.copy()
    if change in ('append', 'mixed'):
        import pandas as pd
        new = pd.concat([new, frame(['2026-12-05'])])
    if change in ('price', 'mixed'):
        new.loc['2026-12-03', 'close'] *= 2
    if change in ('insert', 'mixed'):
        import pandas as pd
        new = pd.concat([new, frame(['2026-11-30'])]).sort_index()
    if change in ('delete', 'mixed'):
        new = new.drop('2026-12-02')
    if change in ('metadata', 'mixed'):
        new.loc['2026-12-01', 'source'] = 'OTHER'
    if change == 'disjoint':
        new = frame(['2026-11-20', '2026-11-23'])
    if change == 'remove_all':
        new = new.iloc[0:0]
    other = sqlite3.connect(':memory:')
    db.backup(other)
    try:
        dl_db.replace_bars(db, 'ABC', '1d', new, '2026-12-02', 'test', 'now')
        dl_db.replace_bars_delta(other, 'ABC', '1d', new, old, '2026-12-02', 'test', 'now')
        for table, order in [('bars', 'ticker,interval,ts'), ('indicator_state', 'ticker,interval'),
                             ('bars_archive', 'ticker,interval,ts')]:
            sql = f'SELECT * FROM {table} ORDER BY {order}'
            assert [tuple(r) for r in db.execute(sql)] == other.execute(sql).fetchall()
        if change in ('disjoint', 'remove_all'):
            first = '2026-11-20' if change == 'disjoint' else '2026-12-01'
            for ticker, interval in [('ABC', '1d'), ('DEP', '1d'), dl_db.MARKET_KEY]:
                assert other.execute('SELECT dirty_from FROM indicator_state WHERE ticker=? AND interval=?',
                                     (ticker, interval)).fetchone()[0] == first
    finally:
        other.close()
