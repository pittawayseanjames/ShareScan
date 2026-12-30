"""Regression tests: daily close vs 15m range (flag only), skip list, date-wide fault. Offline."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dl_crosscheck as X
import dl_db
import dl_fetch
import dl_validate as V
from test_validation_patch import DAYS, NOW, NOWTXT, bars, codes_of, settings

DAY = DAYS[-3]  # a weekday in the fixture window


def intraday(day=DAY, n=34, vols=None, lo=99.0, hi=101.0, price=100.0):
    a = dl_db.empty_bars()
    for i in range(n):
        ts = f"{day} {8 + (i * 15) // 60:02d}:{(i * 15) % 60:02d}:00"
        a.loc[ts, dl_db.BAR_COLUMNS] = np.nan
        for c in ("open", "close", "open_raw", "close_raw", "adj_close", "adj_close_raw"):
            a.at[ts, c] = price
        a.at[ts, "high"] = a.at[ts, "high_raw"] = hi if i == 3 else price + 0.2
        a.at[ts, "low"] = a.at[ts, "low_raw"] = lo if i == 5 else price - 0.2
        a.at[ts, "volume"] = 1000.0 if vols is None else vols[i]
        a.at[ts, "stock_splits"] = 0.0
        a.at[ts, "dividends"] = a.at[ts, "dividends_raw"] = 0.0
        a.at[ts, "source"], a.at[ts, "row_codes"], a.at[ts, "price_unit"] = "YAHOO", "", "USD"
        a.at[ts, "downloaded_utc"], a.at[ts, "retry_after_utc"], a.at[ts, "repair_attempts"] = NOWTXT, "", 0
    return a[dl_db.BAR_COLUMNS].sort_index()


def with_close(a, day, close):
    a = a.copy()
    for c in ("close", "close_raw", "adj_close", "adj_close_raw"):
        a.at[day, c] = close
    for c in ("high", "high_raw"):
        a.at[day, c] = max(a.at[day, c], close)
    for c in ("low", "low_raw"):
        a.at[day, c] = min(a.at[day, c], close)
    return a


def check(close, intra=None, ticker="AAA.L", s=None, codes=None):
    d = bars()
    d = with_close(d, DAY, close)
    if codes:
        d.at[DAY, "row_codes"] = codes
    s = s or settings()
    notes = []
    out = X.crosscheck_pass(d, intraday() if intra is None else intra, ticker, s, None, lambda r, t: notes.append((r, t)))
    return out, notes


@pytest.mark.parametrize("close,flag", [(145.0, True), (103.6, True), (103.4, False), (101.0, False), (96.4, True), (97.2, False), (100.0, False)])
def test_close_outside_15m_range_by_more_than_2_5_percent(close, flag):
    out, notes = check(close)
    assert (X.CODE in codes_of(out, DAY)) is flag
    assert bool(notes) is flag


def test_note_reports_the_percentage_and_range():
    out, notes = check(145.0)
    assert notes[0][0] == X.CODE and "+43.6%" in notes[0][1] and "99..101" in notes[0][1] and "34 traded bars" in notes[0][1]


@pytest.mark.parametrize("n,flag", [(7, False), (8, True), (34, True)])
def test_needs_at_least_8_traded_bars(n, flag):
    out, _ = check(145.0, intra=intraday(n=n))
    assert (X.CODE in codes_of(out, DAY)) is flag


def test_zero_volume_15m_bars_are_not_traded_bars():
    vols = [0.0] * 3 + [1000.0] * 7 + [0.0] * 24
    out, _ = check(145.0, intra=intraday(vols=vols))
    assert X.CODE not in codes_of(out, DAY)
    vols = [0.0] * 3 + [1000.0] * 8 + [0.0] * 23
    out, _ = check(145.0, intra=intraday(vols=vols))
    assert X.CODE in codes_of(out, DAY)


def test_flag_only_row_stays_usable_and_is_not_repairable():
    out, _ = check(145.0)
    assert V.is_full_row(out.at[DAY, "row_codes"]) and X.CODE not in V.REPAIRABLE
    assert V.settle(out).at[DAY, "row_codes"] == X.CODE
    assert float(out.at[DAY, "close"]) == 145.0  # prices are never touched


def test_ip_is_skipped_by_default_and_other_tickers_are_not():
    assert X.CODE not in codes_of(check(145.0, ticker="IP")[0], DAY)
    assert X.CODE not in codes_of(check(145.0, ticker="ip")[0], DAY)
    assert X.CODE in codes_of(check(145.0, ticker="IPO")[0], DAY)


def test_skip_list_accepts_several_tickers_and_a_from_date():
    s = settings(); s.d["d15_skip_tickers"] = "IP, ABC.L"
    assert X.CODE not in codes_of(check(145.0, ticker="ABC.L", s=s)[0], DAY)
    s.d["d15_skip_tickers"] = f"IP<{DAY}"  # dates before DAY skipped, DAY itself checked
    assert X.CODE in codes_of(check(145.0, ticker="IP", s=s)[0], DAY)
    s.d["d15_skip_tickers"] = "IP<2999-01-01"
    assert X.CODE not in codes_of(check(145.0, ticker="IP", s=s)[0], DAY)


def test_manual_and_excluded_rows_are_never_touched():
    for c in ("MANUAL_EXCLUDED", "MANUAL", "REPAIR_FAILED"):
        out, notes = check(145.0, codes=c)
        assert codes_of(out, DAY) == [c] and not notes


def test_existing_codes_are_kept_and_the_flag_is_added():
    out, _ = check(145.0, codes="INVALID_OHLC")
    assert codes_of(out, DAY) == ["INVALID_OHLC", X.CODE]


def test_flag_is_cleared_when_the_close_is_corrected():
    out, _ = check(145.0)
    fixed = with_close(out, DAY, 100.0)
    again = X.crosscheck_pass(fixed, intraday(), "AAA.L", settings(), None)
    assert X.CODE not in codes_of(again, DAY)


def test_switch_off_and_missing_15m_change_nothing():
    s = settings(); s.d["d15_enabled"] = "0"
    assert X.CODE not in codes_of(check(145.0, s=s)[0], DAY)
    d = with_close(bars(), DAY, 145.0)
    assert X.crosscheck_pass(d, dl_db.empty_bars(), "AAA.L", settings(), None) is d


def test_null_placeholder_daily_row_is_not_checked():
    d = bars()
    for col in ("open", "high", "low", "close", "adj_close", "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw", "volume"):
        d.at[DAY, col] = np.nan
    d.at[DAY, "row_codes"] = "NO_DOWNLOAD"
    out = X.crosscheck_pass(d, intraday(), "AAA.L", settings(), None)
    assert codes_of(out, DAY) == ["NO_DOWNLOAD"]


def test_incremental_scope_rechecks_recent_days_not_old_ones():
    old_day = DAYS[-12]
    d = with_close(with_close(bars(), DAY, 145.0), old_day, 145.0)
    intra = pd.concat([intraday(old_day), intraday(DAY)]).sort_index()
    out = X.crosscheck_pass(d, intra, "AAA.L", settings(), From=DAY)
    assert X.CODE in codes_of(out, DAY) and X.CODE not in codes_of(out, old_day)
    full = X.crosscheck_pass(d, intra, "AAA.L", settings(), From=None)
    assert X.CODE in codes_of(full, old_day)


def test_exports_find_the_new_codes():
    import ut_tick
    assert "DAILY_15M_RANGE" in ut_tick.DEFAULT_CODES and "FLAT_ZERO_VOL" in ut_tick.DEFAULT_CODES


# ---------------------------------------------------------------- pipeline and database
@pytest.fixture
def db(tmp_path):
    c = dl_db.connect(tmp_path / "t.sqlite")
    yield c
    c.close()


def test_validation_job_sets_the_flag_from_stored_15m_bars(db):
    dl_db.replace_bars(db, "AAA.L", "1d", with_close(bars(), DAY, 145.0))
    dl_db.replace_bars(db, "AAA.L", "15m", intraday())
    dl_fetch.run_validation_job(db, "AAA.L", "1d", dl_db.load_settings(db))
    got = dl_db.load_bars(db, "AAA.L", "1d")
    assert X.CODE in codes_of(got, DAY) and (got.drop(index=DAY)["row_codes"] == "").all()
    assert db.execute("SELECT COUNT(*) FROM issues WHERE rule=?", (X.CODE,)).fetchone()[0] == 1


def test_validation_job_ignores_ip(db):
    dl_db.replace_bars(db, "IP", "1d", with_close(bars(), DAY, 145.0))
    dl_db.replace_bars(db, "IP", "15m", intraday(price=88.0, lo=87.0, hi=89.0))
    dl_fetch.run_validation_job(db, "IP", "1d", dl_db.load_settings(db))
    assert X.CODE not in codes_of(dl_db.load_bars(db, "IP", "1d"), DAY)


def populate(db, flagged_by_day, n_tickers=40, days=None):
    days = days or DAYS[-10:]
    base_d = bars()
    base_i = pd.concat([intraday(day) for day in days]).sort_index()
    for k in range(n_tickers):
        d = base_d.copy()
        for day in days:
            if k < flagged_by_day.get(day, 0):
                for c in ("close", "close_raw", "adj_close", "adj_close_raw", "high", "high_raw"):
                    d.at[day, c] = 145.0
        dl_db.replace_bars(db, f"T{k:02d}.L", "1d", d)
        dl_db.replace_bars(db, f"T{k:02d}.L", "15m", base_i)


def test_scan_dates_and_date_wide_fault(db):
    days = DAYS[-10:]
    populate(db, {days[2]: 1, days[5]: 2, days[7]: 14}, days=days)
    S = dl_db.load_settings(db)
    g = X.date_fault(X.scan_dates(db, S), S)
    assert list(g.index[g["fault"]]) == [days[7]]
    row = g.loc[days[7]]
    assert row["checked"] == 40 and row["flagged"] == 14 and abs(row["share"] - 0.35) < 1e-9
    assert g.loc[days[5], "flagged"] == 2 and not g.loc[days[5], "fault"]


def test_date_fault_needs_at_least_8_flagged_tickers(db):
    days = DAYS[-10:]
    populate(db, {days[7]: 7}, days=days)
    S = dl_db.load_settings(db)
    g = X.date_fault(X.scan_dates(db, S), S)
    assert not g["fault"].any() and g.loc[days[7], "flagged"] == 7
    populate(db, {days[7]: 8}, days=days)
    assert X.date_fault(X.scan_dates(db, S), S).loc[days[7], "fault"]


def test_date_fault_with_little_history_uses_the_ticker_count_only(db):
    days = DAYS[-3:]
    populate(db, {days[1]: 9}, n_tickers=40, days=days)
    S = dl_db.load_settings(db)
    g = X.date_fault(X.scan_dates(db, S), S)
    assert g.loc[days[1], "fault"] and g["threshold"].isna().all()


def test_a_normally_noisy_date_is_not_a_fault_when_every_date_looks_alike(db):
    days = DAYS[-10:]
    populate(db, {d: 9 for d in days}, days=days)
    S = dl_db.load_settings(db)
    g = X.date_fault(X.scan_dates(db, S), S)
    assert not g["fault"].any()  # share is not above the other dates' percentile


def test_scan_skips_ip_and_cli_is_read_only(db, tmp_path, capsys):
    days = DAYS[-10:]
    populate(db, {days[7]: 12}, days=days)
    dl_db.replace_bars(db, "IP", "1d", with_close(bars(), days[7], 145.0))
    dl_db.replace_bars(db, "IP", "15m", intraday(days[7]))
    S = dl_db.load_settings(db)
    assert "IP" not in set(X.scan_dates(db, S)["ticker"])
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    before = hashlib.md5(path.read_bytes()).hexdigest()
    assert X.main(["--root", str(path.parent), "--db", path.name]) == 0
    out = capsys.readouterr().out
    assert "FAULT" in out and days[7] in out
    assert X.main(["--root", str(path.parent), "--db", path.name, "--date", days[7]]) == 0
    assert "12 flagged of 40 checkable" in capsys.readouterr().out
    assert hashlib.md5(path.read_bytes()).hexdigest() == before
