"""Tests of ut_tick.py: export/import (ported from fixes.py) and the new drop (hard delete). Offline, disposable SQLite."""
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

import dl_calc
import dl_db
import ut_tick
from test_calc_bars import DAYS, add_columns, prices

IND = dl_db.indicator_columns


@pytest.fixture
def root(tmp_path):
    (tmp_path / "database").mkdir()
    c = dl_db.connect(tmp_path / "database" / "datalayer.sqlite")
    add_columns(c)
    c.execute("CREATE TABLE IF NOT EXISTS indicator_state (ticker TEXT NOT NULL, interval TEXT NOT NULL, dirty_from TEXT NOT NULL DEFAULT '', "
              "last_calculated_ts TEXT NOT NULL DEFAULT '', calc_version TEXT NOT NULL DEFAULT '', PRIMARY KEY (ticker, interval)) WITHOUT ROWID")
    c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('AAA','AAA','Benchmark')")
    c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('BBB','AAA','Stock')")
    c.commit()
    for t in ("AAA", "BBB"):
        dl_db.replace_bars(c, t, "1d", prices(DAYS[:40]))
        dl_db.replace_bars(c, t, "15m", prices([d + " 09:00:00" for d in DAYS[:10]]))
    col = IND(c)[0]
    c.execute(f'UPDATE bars SET "{col}"=1.5 WHERE interval="1d"')
    c.execute("DELETE FROM indicator_state")
    c.execute("INSERT INTO indicator_state (ticker, interval, dirty_from, last_calculated_ts) VALUES ('AAA','1d','','x'),('BBB','1d','','x')")
    c.commit()
    c.close()
    return tmp_path


def conn(root):
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    return c


def n(root, sql, *a):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    try:
        return c.execute(sql, a).fetchone()[0]
    finally:
        c.close()


def run(root, *args):
    return ut_tick.main(["--root", str(root), *args])


def test_dry_run_changes_nothing(root, capsys):
    before = n(root, "SELECT COUNT(*) FROM bars")
    assert run(root, "--drop", "--tickers", "AAA", "--from", DAYS[10], "--to", DAYS[12]) == 0
    out = capsys.readouterr().out
    assert "Dry run" in out and "AAA 1d: 3 bar(s)" in out
    assert n(root, "SELECT COUNT(*) FROM bars") == before and n(root, "SELECT COUNT(*) FROM bars_archive") == 0
    assert not (root / "backups").exists()


def test_apply_deletes_archives_audits_and_marks_recalculation(root):
    col = IND(conn(root))[0]
    assert run(root, "--drop", "--tickers", "AAA", "--interval", "1d", "--from", DAYS[10], "--to", DAYS[12], "--apply", "--note", "bad") == 0
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='AAA' AND interval='1d'") == 37
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='AAA' AND interval='15m'") == 10          # other interval untouched
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='BBB'") == 50
    assert n(root, "SELECT COUNT(*) FROM bars_archive WHERE ticker='AAA' AND reason='DROPPED: bad'") == 3
    assert n(root, "SELECT COUNT(*) FROM audit_log WHERE action='DROP' AND ticker='AAA' AND note='bad'") == 3
    assert n(root, f'SELECT "{col}" FROM bars WHERE ticker="AAA" AND interval="1d" AND ts=?', DAYS[9]) == 1.5          # earlier rows keep their indicators
    assert n(root, f'SELECT "{col}" FROM bars WHERE ticker="AAA" AND interval="1d" AND ts=?', DAYS[13]) is None       # later rows cleared
    assert n(root, "SELECT dirty_from FROM indicator_state WHERE ticker='AAA'") == DAYS[10]
    assert n(root, "SELECT dirty_from FROM indicator_state WHERE ticker='BBB'") == DAYS[10]                              # the dependent
    assert n(root, "SELECT dirty_from FROM validation_state WHERE ticker='AAA' AND interval='1d'") == DAYS[10]
    assert list((root / "backups").glob("*.sqlite"))


def test_default_is_both_intervals(root):
    assert run(root, "--drop", "--tickers", "BBB", "--from", DAYS[0], "--to", DAYS[4], "--apply") == 0
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='BBB' AND interval='1d'") == 35
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='BBB' AND interval='15m'") == 5


def test_requests_that_are_not_allowed(root, capsys):
    for args in (["drop", "--tickers", "AAA"], ["drop", "--tickers", "AAA", "--all", "--from", DAYS[1]], ["drop", "--tickers", "AAA", "--from", "24/12/2026"],
                 ["drop", "--from", DAYS[1]], ["drop", "--tickers", "AAA", "--from", DAYS[5], "--to", DAYS[1]], ["drop", "--tickers", "AAA", "--all", "--apply"]):
        assert run(root, *args) == 1, args
        assert "Nothing changed" in capsys.readouterr().out
    assert n(root, "SELECT COUNT(*) FROM bars") == 100 and n(root, "SELECT COUNT(*) FROM bars_archive") == 0


def test_manual_rows_are_refused_unless_forced(root, capsys):
    c = conn(root)
    c.execute("UPDATE bars SET source='MANUAL', row_codes='MANUAL' WHERE ticker='AAA' AND interval='1d' AND ts=?", (DAYS[11],))
    c.commit()
    c.close()
    assert run(root, "--drop", "--tickers", "AAA", "--interval", "1d", "--from", DAYS[10], "--to", DAYS[12], "--apply") == 0
    assert "REFUSED AAA 1d" in capsys.readouterr().out and n(root, "SELECT COUNT(*) FROM bars WHERE ticker='AAA' AND interval='1d'") == 40
    assert run(root, "--drop", "--tickers", "AAA", "--interval", "1d", "--from", DAYS[10], "--to", DAYS[12], "--apply", "--force") == 0
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='AAA' AND interval='1d'") == 37


def test_whole_history_needs_yes_really_and_resets_state(root):
    assert run(root, "--drop", "--tickers", "AAA", "--all", "--apply", "--yes-really") == 0
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='AAA'") == 0 and n(root, "SELECT COUNT(*) FROM bars_archive WHERE ticker='AAA'") == 50
    assert n(root, "SELECT COUNT(*) FROM indicator_state WHERE ticker='AAA'") == 0
    assert n(root, "SELECT COUNT(*) FROM validation_state WHERE ticker='AAA'") == 0
    assert n(root, "SELECT dirty_from FROM indicator_state WHERE ticker='BBB'") == DAYS[0]                               # dependents recalculate
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='BBB'") == 50


def test_unknown_ticker_is_reported_not_an_error(root, capsys):
    assert run(root, "--drop", "--tickers", "ZZZ", "--all", "--apply", "--yes-really") == 0
    assert "ZZZ: no bars in that range" in capsys.readouterr().out and not (root / "backups").exists()


def test_import_drop_action_dry_run_then_apply(root, capsys):
    csv = root / "bad.csv"
    pd.DataFrame({"Ticker": ["AAA", "AAA", "AAA"], "Interval": ["1d"] * 3, "Ts": [DAYS[20], DAYS[21], DAYS[22]],
                  "Fix_Action": ["DROP", "", "drop"], "Fix_Note": ["dup", "", ""]}).to_csv(csv, index=False)
    assert run(root, "--import", "--file", str(csv)) == 0
    assert "Dry run: 2 change(s) ready" in capsys.readouterr().out and n(root, "SELECT COUNT(*) FROM bars WHERE ticker='AAA' AND interval='1d'") == 40
    assert run(root, "--import", "--file", str(csv), "--apply") == 0
    assert n(root, "SELECT COUNT(*) FROM bars WHERE ticker='AAA' AND interval='1d'") == 38
    assert n(root, "SELECT COUNT(*) FROM audit_log WHERE action='DROP' AND file='bad.csv'") == 2
    assert n(root, "SELECT COUNT(*) FROM bars_archive WHERE reason LIKE 'DROPPED%'") == 2


def test_export_and_fix_still_work(root):
    c = conn(root)
    c.execute("UPDATE bars SET row_codes='BAD_TICK' WHERE ticker='AAA' AND interval='1d' AND ts=?", (DAYS[5],))
    c.commit()
    c.close()
    out = root / "rows.csv"
    assert run(root, "--export", "--out", str(out), "--tickers", "AAA") == 0
    f = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(f["Ts"]) == [DAYS[5]]
    f.loc[0, "Fix_Action"] = "ACCEPT"
    f.to_csv(out, index=False)
    assert run(root, "--import", "--file", str(out), "--apply") == 0
    assert n(root, "SELECT source FROM bars WHERE ticker='AAA' AND interval='1d' AND ts=?", DAYS[5]) == "MANUAL"


def test_export_is_sorted_by_ticker_interval_and_time(root, tmp_path):
    c = conn(root)
    c.execute("UPDATE bars SET row_codes='BAD_TICK' WHERE ts IN (?,?,?)", (DAYS[30], DAYS[5], DAYS[18]))
    c.execute("UPDATE bars SET row_codes='BAD_TICK' WHERE interval='15m' AND ts LIKE ?", (DAYS[2] + "%",))
    c.commit()
    n = ut_tick.export_rows(c, tmp_path / "o.csv")
    c.close()
    F = pd.read_csv(tmp_path / "o.csv", dtype=str)
    assert n == len(F) >= 8
    keys = [(r.Ticker, r.Interval, ut_tick._ts_key(r.Ts)) for r in F.itertuples()]
    assert keys == sorted(keys)
    assert list(F.Ticker) == sorted(F.Ticker)


def test_ts_key_orders_by_time_not_text():
    Ks = [ut_tick._ts_key(x) for x in ("2026-12-09", "2026-12-10 09:00:00", "2026-12-10T08:00:00+00:00", "2026-12-9 ")]
    assert sorted(Ks)[0] == Ks[0] or sorted(Ks)[0] == Ks[3]
    assert ut_tick._ts_key("2026-12-10T08:00:00+00:00") < ut_tick._ts_key("2026-12-10 09:00:00")


def test_export_any_bars_by_range_and_last(root, tmp_path):
    c = conn(root)
    out = tmp_path / "a.csv"
    assert ut_tick.export_rows(c, out, ["BBB"], Any=True, Start=DAYS[3], End=DAYS[6]) == 4
    F = pd.read_csv(out, dtype=str)
    assert set(F.Ticker) == {"BBB"} and set(F.Interval) == {"1d"} and list(F.Ts) == sorted(F.Ts)
    assert ut_tick.export_rows(c, out, ["AAA", "BBB"], Any=True, Last=5) == 10
    assert ut_tick.export_rows(c, out, ["AAA"], Interval="15m", Any=True, Last=3) == 3
    assert ut_tick.export_rows(c, out, ["AAA"]) == 0
    with pytest.raises(ValueError):
        ut_tick.export_rows(c, out, None, Any=True)
    c.close()


def test_export_any_roundtrip_fix_volume(root, tmp_path, capsys):
    out = tmp_path / "a.csv"
    assert ut_tick.main(["--root", str(root), "--export", "--any", "--tickers", "AAA", "--from", DAYS[4], "--to", DAYS[4], "--out", str(out)]) == 0
    F = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert len(F) == 1
    F.loc[0, "Fix_Action"], F.loc[0, "Fix_Volume"] = "FIX", "12345"
    F.to_csv(out, index=False)
    assert ut_tick.main(["--root", str(root), "--import", "--file", str(out), "--apply"]) == 0
    c = conn(root)
    assert c.execute("SELECT volume FROM bars WHERE ticker='AAA' AND interval='1d' AND ts=?", (F.loc[0, "Ts"],)).fetchone()[0] == 12345
    c.close()


def _flag(root, day, codes="BAD_TICK;STALE_PRICE", attempts=3, wait="2099-01-01 00:00:00", source=None):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    c.execute("UPDATE bars SET row_codes=?, repair_attempts=?, retry_after_utc=? WHERE ticker='AAA' AND interval='1d' AND substr(ts,1,10)=?",
              (codes, attempts, wait, day))
    if source:
        c.execute("UPDATE bars SET source=? WHERE ticker='AAA' AND interval='1d' AND substr(ts,1,10)=?", (source, day))
    c.commit()
    c.close()


def _row(root, day):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    try:
        return c.execute("SELECT row_codes, repair_attempts, retry_after_utc, source, close_raw FROM bars WHERE ticker='AAA' AND interval='1d' AND substr(ts,1,10)=?", (day,)).fetchone()
    finally:
        c.close()


def test_reset_dry_run_changes_nothing(root, capsys):
    _flag(root, DAYS[5])
    before = _row(root, DAYS[5])
    assert run(root, "--reset", "--tickers", "AAA", "--from", DAYS[5], "--to", DAYS[5]) == 0
    out = capsys.readouterr().out
    assert "Dry run: 1 bar(s)" in out and _row(root, DAYS[5]) == before
    assert not (root / "backups").exists()


def test_reset_apply_clears_state_keeps_values_and_does_not_mark_manual(root):
    _flag(root, DAYS[5])
    before = _row(root, DAYS[5])
    assert run(root, "--reset", "--tickers", "AAA", "--from", DAYS[5], "--to", DAYS[5], "--apply") == 0
    codes, attempts, wait, source, close = _row(root, DAYS[5])
    assert (codes, attempts, wait) == ("", 0, "") and source == before[3] and source != "MANUAL" and close == before[4]
    assert n(root, "SELECT COUNT(*) FROM audit_log WHERE action='RESET'") == 1
    assert n(root, "SELECT dirty_from FROM validation_state WHERE ticker='AAA' AND interval='1d'") != ""
    assert (root / "backups").exists()


def test_reset_only_listed_codes_and_retry_mode(root):
    _flag(root, DAYS[5])
    run(root, "--reset", "--tickers", "AAA", "--from", DAYS[5], "--to", DAYS[5], "--codes", "STALE_PRICE", "--apply")
    assert _row(root, DAYS[5])[:3] == ("BAD_TICK", 0, "")
    _flag(root, DAYS[6])
    run(root, "--reset", "--tickers", "AAA", "--from", DAYS[6], "--to", DAYS[6], "--retry", "--apply")
    assert _row(root, DAYS[6])[:3] == ("BAD_TICK;STALE_PRICE", 0, "")


def test_reset_skips_manual_rows_unless_forced(root, capsys):
    _flag(root, DAYS[5], codes="MANUAL", attempts=0, wait="", source="MANUAL")
    assert run(root, "--reset", "--tickers", "AAA", "--from", DAYS[5], "--to", DAYS[5], "--apply") == 0
    assert "MANUAL row" in capsys.readouterr().out and _row(root, DAYS[5])[0] == "MANUAL"
    run(root, "--reset", "--tickers", "AAA", "--from", DAYS[5], "--to", DAYS[5], "--apply", "--force")
    assert _row(root, DAYS[5])[0] == ""


def test_reset_requests_that_are_not_allowed(root, capsys):
    assert run(root, "--reset", "--tickers", "AAA", "--apply") == 1
    assert run(root, "--reset", "--tickers", "AAA", "--from", "2026/01/01") == 1
    assert run(root, "--reset", "--tickers", "AAA", "--from", DAYS[5], "--retry", "--codes", "BAD_TICK") == 1
    assert "Nothing changed" in capsys.readouterr().out


def test_fix_dry_run_shows_the_move_from_the_last_usable_close(root, capsys):
    c = conn(root)
    c.execute("UPDATE bars SET close_raw=99999, row_codes='MANUAL_EXCLUDED' WHERE ticker='AAA' AND interval='1d' AND ts=?", (DAYS[19],))
    c.commit()
    c.close()
    prev = n(root, "SELECT close_raw FROM bars WHERE ticker='AAA' AND interval='1d' AND ts=?", DAYS[18])
    v = prev * 1.5
    csv = root / "fix.csv"
    pd.DataFrame([{"Ticker": "AAA", "Interval": "1d", "Ts": DAYS[20], "Fix_Action": "FIX", "Fix_Open_Raw": v, "Fix_High_Raw": v, "Fix_Low_Raw": v,
                   "Fix_Close_Raw": v, "Fix_Volume": 5}]).to_csv(csv, index=False)
    assert run(root, "--import", "--file", str(csv)) == 0
    assert "[close +50.0% from the bar before]" in capsys.readouterr().out          # the excluded bar in between is not the yardstick
