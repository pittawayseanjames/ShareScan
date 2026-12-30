"""BenchOpen, Support and MarketAvg. Disposable SQLite with made-up prices; never the real database."""
import tempfile
from pathlib import Path

import numpy as np
import pytest

import dl_calc
import dl_db
import dl_indicators
import dl_migrate
import ut_tick
from test_calc_bars import DAYS, prices

D = DAYS[:40]
QUIET = dict(Log=lambda _: None)


def fill(c, t, cat="", kind="Stock", bench="", step=0.01, days=D, excluded=0, start=100.0):
    c.execute("INSERT INTO tickers (ticker, category, instrument_type, benchmark, excluded) VALUES (?,?,?,?,?)", (t, cat, kind, bench, excluded))
    c.commit()
    dl_db.replace_bars(c, t, "1d", prices(days=days, closes=[start * (1 + step) ** i for i in range(len(days))]))


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(dl_calc, "MARKET_MIN", 3)
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        for i, s in enumerate((0.01, 0.02, 0.03)):
            fill(c, f"BIG{i}.L", "Big", step=s, bench="IDX.L")
        fill(c, "TRUST.L", "Small", "Investment Trust", step=0.06)
        fill(c, "FUND.L", "Korea", "ETF", step=0.10)
        fill(c, "IDX.L", "Benchmark", "ETF", step=0.05)
        fill(c, "BLANK.L", "", "", step=0.09)
        fill(c, "OUT.L", "Big", step=0.20, excluded=1)
        fill(c, "USA", "Big", step=0.02)
        dl_migrate.migrate(c, **QUIET)
        yield c
        c.close()


def value(c, t, day, col="MarketAvg"):
    return c.execute(f'SELECT "{col}" FROM bars WHERE ticker=? AND ts=?', (t, day)).fetchone()[0]


def redo_from_scratch(c):
    """MarketAvg of every row, worked out again after wiping it."""
    old = {tuple(r)[:2]: r[2] for r in c.execute("SELECT ticker, ts, MarketAvg FROM bars")}
    with c:
        c.execute("UPDATE bars SET MarketAvg=NULL")
        c.execute("DELETE FROM indicator_state WHERE interval='market'")
    dl_calc.incremental(c, **QUIET)
    new = {tuple(r)[:2]: r[2] for r in c.execute("SELECT ticker, ts, MarketAvg FROM bars")}
    assert old.keys() == new.keys()
    for k in old:
        assert (old[k] is None) == (new[k] is None) and (old[k] is None or old[k] == pytest.approx(new[k])), k


def test_constants_match_the_catalogue():
    assert dict(dl_indicators.BY_COLUMN["MarketAvg"].params) == {"limit": dl_calc.MARKET_LIMIT, "min_tickers": dl_calc.MARKET_MIN}
    assert dict(dl_indicators.BY_COLUMN["Support"].params) == {"window": dl_calc.SUPPORT_ROWS, "skip_newest": dl_calc.SUPPORT_SKIP}
    assert dl_indicators.MARKET_COLUMNS == (dl_calc.MARKET_COL,)
    assert set(dl_indicators.ALL_COLUMNS) == set(dl_calc.BARS_COLS) | {dl_calc.MARKET_COL}


def test_category_average_and_fallback_to_the_market(db):
    dl_calc.incremental(db, **QUIET)
    big, market = (0.01 + 0.02 + 0.03) / 3, (0.01 + 0.02 + 0.03 + 0.06) / 4        # the market: shares and trusts, no ETF, blank or excluded ticker
    assert value(db, "BIG0.L", D[5]) == pytest.approx(big)
    assert value(db, "OUT.L", D[5]) == pytest.approx(big)                          # gets the average but is not counted in it
    for t in ("TRUST.L", "FUND.L", "IDX.L", "BLANK.L"):
        assert value(db, t, D[5]) == pytest.approx(market), t
    assert value(db, "USA", D[5]) is None                                          # one US share: too few, and London is never mixed in
    assert value(db, "BIG0.L", D[0]) is None                                       # no move on the first day


def test_fifty_is_the_real_minimum(db, monkeypatch):
    monkeypatch.setattr(dl_calc, "MARKET_MIN", 50)
    for i in range(46):
        fill(db, f"M{i}.L", "Mid", step=0.0, days=D[:6])
    dl_calc.incremental(db, **QUIET)
    assert value(db, "BIG0.L", D[5]) == pytest.approx(0.12 / 50)                   # 46 + 4 = exactly 50 shares
    assert value(db, "BIG0.L", D[6]) is None                                       # 4 shares


def test_moves_are_limited_and_bad_rows_left_out(db):
    b = prices(days=D, closes=[100.0] * 10 + [900.0] * 30)
    b.at[D[20], "row_codes"] = "BAD_TICK"
    dl_db.replace_bars(db, "BIG0.L", "1d", b)
    dl_calc.incremental(db, **QUIET)
    assert value(db, "BIG1.L", D[10]) == pytest.approx((0.25 + 0.02 + 0.03) / 3)
    assert value(db, "BIG0.L", D[20]) is None                                      # the bad row itself stays blank
    assert value(db, "BIG1.L", D[20]) == pytest.approx((0.02 + 0.03 + 0.06) / 3)   # two left in the category: the market's average


def test_a_corrected_price_changes_only_its_days(db):
    dl_calc.incremental(db, **QUIET)
    before = {d: value(db, "BIG1.L", d) for d in D}
    b = dl_db.load_bars(db, "BIG0.L", "1d")
    b.loc[D[15], ["close", "close_raw"]] *= 1.05
    dl_db.replace_bars(db, "BIG0.L", "1d", b)
    dl_calc.incremental(db, **QUIET)
    assert [d for d in D if d != D[0] and value(db, "BIG1.L", d) != pytest.approx(before[d])] == [D[15], D[16]]
    redo_from_scratch(db)


def test_work_done_during_downloads_still_updates_the_average(db):
    dl_calc.incremental(db, **QUIET)
    b = dl_db.load_bars(db, "BIG0.L", "1d")
    b.loc[D[15], ["close", "close_raw"]] *= 1.05
    dl_db.replace_bars(db, "BIG0.L", "1d", b)
    while (unit := dl_calc.next_unit(db)) is not None:                             # as the idle hook of the downloader
        dl_calc.write_from(db, *unit)
    assert dl_calc.outstanding(db) == []
    lines = []
    assert dl_calc.after_download(db, lines.append)["market"] > 0 and "MarketAvg" in lines[-1]
    dl_calc.after_download(db, lines.append)
    assert lines[-1] == "Indicators: up to date"
    redo_from_scratch(db)


def test_a_changed_category_or_a_removed_ticker_is_noticed(db):
    dl_calc.incremental(db, **QUIET)
    db.execute("UPDATE tickers SET category='Big' WHERE ticker='TRUST.L'")
    db.commit()
    dl_calc.incremental(db, **QUIET)
    assert value(db, "BIG0.L", D[5]) == pytest.approx(0.12 / 4)
    ut_tick.drop_bars(db, "TRUST.L", "1d", list(D), "2026-12-28 00:00:00", **QUIET)
    dl_calc.incremental(db, **QUIET)
    assert value(db, "BIG0.L", D[5]) == pytest.approx(0.06 / 3)
    redo_from_scratch(db)


def test_interrupted_run_is_finished_by_the_next_one(db):
    calls = []
    dl_calc.incremental(db, **QUIET)
    with db:
        db.execute("UPDATE bars SET MarketAvg=NULL")
        db.execute("DELETE FROM indicator_state WHERE interval='market'")
    dl_calc.write_market(db, Halt=lambda: calls.append(1) or len(calls) > 3, **QUIET)
    assert dl_calc.market_work(db)[0] is not None
    assert dl_calc.write_market(db, **QUIET) > 0 and dl_calc.market_work(db)[0] is None
    redo_from_scratch(db)


def test_dry_run_and_single_ticker_leave_the_average_alone(db):
    r = dl_calc.incremental(db, DryRun=True, **QUIET)
    assert r["rows"] > 0 and r["stored"] == 0
    assert db.execute("SELECT COUNT(*) FROM bars WHERE MarketAvg IS NOT NULL OR Support IS NOT NULL").fetchone()[0] == 0
    dl_calc.incremental(db, {"BIG0.L"}, **QUIET)
    assert db.execute("SELECT COUNT(*) FROM bars WHERE MarketAvg IS NOT NULL").fetchone()[0] == 0


def test_stored_counts_changes_but_not_filled_blanks(db):
    dl_calc.incremental(db, **QUIET)
    with db:
        db.execute("UPDATE bars SET Support=NULL, BenchOpen=NULL")
        db.execute("UPDATE bars SET Ret1=0.5 WHERE ticker='BIG0.L' AND ts=?", (D[7],))
        db.execute("UPDATE indicator_state SET calc_version='old' WHERE interval='1d'")
    r = dl_calc.incremental(db, DryRun=True, **QUIET)
    assert r["stored"] == 1 and r["rows"] > 1


def test_support_leaves_out_the_two_newest_closes(db):
    closes = [100.0 - i for i in range(40)]
    dl_db.replace_bars(db, "BIG0.L", "1d", prices(days=D, closes=closes))
    dl_calc.incremental(db, **QUIET)
    assert value(db, "BIG0.L", D[18], "Support") is None
    for i in (19, 30, 39):
        assert value(db, "BIG0.L", D[i], "Support") == min(closes[i - 19:i - 1])


def test_bench_open_is_that_day_or_blank(db):
    b = prices(days=D, closes=[50.0 + i for i in range(40)])
    b["open"] = np.arange(40) + 7.0
    dl_db.replace_bars(db, "IDX.L", "1d", b.drop(index=D[12]))
    dl_calc.incremental(db, **QUIET)
    assert value(db, "BIG0.L", D[13], "BenchOpen") == 20.0 and value(db, "IDX.L", D[13], "BenchOpen") == 20.0
    assert value(db, "BIG0.L", D[12], "BenchOpen") is None and value(db, "BIG0.L", D[12], "BenchClose") == 61.0
    assert value(db, "TRUST.L", D[13], "BenchOpen") is None                        # no benchmark
