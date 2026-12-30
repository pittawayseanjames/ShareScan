"""Offline tests for the utility ut_scan.py. Disposable SQLite databases only."""
import hashlib
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

import dl_db
import dl_migrate as mg
import ut_scan as se
from test_migrate import frame


def days(start, n):
    from datetime import date, timedelta
    D, out = date.fromisoformat(start), []
    while len(out) < n:
        if D.weekday() < 5:
            out.append(D.isoformat())
        D += timedelta(days=1)
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(c, t, ds, category="Stock", excluded=0, bench="", codes="", **ind):
    dl_db.replace_bars(c, t, "1d", frame(ds, codes=codes))
    c.execute("INSERT OR REPLACE INTO tickers (ticker,name,category,benchmark,excluded) VALUES (?,?,?,?,?)",
              (t, t, category, bench, excluded))
    if ind:
        sets = ",".join(f'"{k}"=?' for k in ind)
        c.execute(f"UPDATE bars SET {sets} WHERE ticker=? AND interval='1d' AND ts=?", (*ind.values(), t, ds[-1]))
    c.commit()


@pytest.fixture
def path():
    with tempfile.TemporaryDirectory() as p:
        f = Path(p) / "t.sqlite"
        c = dl_db.connect(f)
        mg.migrate(c, Log=lambda _: None)
        D = days("2026-12-01", 15)
        put(c, "AAA", D, RSI14=25.0, Mom20=0.10, SMA50=90.0, Beta252=1.2)
        put(c, "BBB", D, RSI14=45.0, Mom20=-0.05, SMA50=500.0)
        put(c, "CCC", D, RSI14=60.0, Mom20=0.20, SMA50=10.0, Beta252=0.8)
        put(c, "EXC", D, excluded=1, RSI14=10.0)
        put(c, "OLD.L", D[:-3], RSI14=30.0)
        put(c, "LAG.L", D[:-1], RSI14=31.0)
        put(c, "NEW.L", D, RSI14=32.0)
        put(c, "BLK", D, RSI14=1.0)
        c.execute("UPDATE bars SET row_codes='MANUAL_EXCLUDED' WHERE ticker='BLK' AND ts=?", (D[-1],))
        c.execute("INSERT INTO tickers (ticker,name,category) VALUES ('NOBARS','n','Stock')")
        c.commit()
        c.close()
        yield f


def collect(path, **kw):
    c = se.open_readonly(path)
    try:
        return se.collect(c, **kw)
    finally:
        c.close()


def status(data):
    return {i["ticker"]: i["status"] for i in data["info"]}


def test_writes_nothing_and_connection_is_read_only(path):
    before = sha(path)
    c = se.open_readonly(path)
    data = se.collect(c)
    se.report(data, ["RSI14<30"], Out=lambda _: None)
    with pytest.raises(sqlite3.OperationalError):
        c.execute("UPDATE bars SET close=1")
    with pytest.raises(sqlite3.OperationalError):
        c.execute("CREATE TABLE x (a)")
    c.close()
    assert sha(path) == before


def test_statuses_and_stale_rule_by_suffix(path):
    s = status(collect(path))
    assert s["AAA"] == s["BBB"] == s["CCC"] == "ok"
    assert s["EXC"] == "excluded"
    assert s["NOBARS"] == "no_daily_bars"
    assert s["NEW.L"] == "ok"
    assert s["LAG.L"] == "ok"      # 1 session behind its group: allowed
    assert s["OLD.L"] == "stale"   # 3 sessions behind
    assert s["BLK"] == "ok"        # newest row is blocked; the day before is used and is 1 session behind


def test_blocked_row_is_skipped_for_latest_usable(path):
    i = {x["ticker"]: x for x in collect(path)["info"]}
    assert i["BLK"]["date"] == days("2026-12-01", 15)[-2]
    assert i["BLK"]["values"]["RSI14"] is None


def test_groups_do_not_mix(path):
    d = collect(path)
    assert set(d["group_dates"]) == {"(none)", ".L"}
    i = {x["ticker"]: x for x in d["info"]}
    assert i["AAA"]["behind"] == 0 and i["OLD.L"]["behind"] == 3


def test_as_of_date_uses_only_older_bars(path):
    D = days("2026-12-01", 15)
    d = collect(path, AsOf=D[9])
    assert {x["ticker"]: x for x in d["info"]}["AAA"]["date"] == D[9]
    assert {x["ticker"]: x for x in d["info"]}["AAA"]["values"]["RSI14"] is None   # value is on the last day only


def test_indicator_table_counts_and_distribution(path):
    t = {r["column"]: r for r in se.indicator_table(collect(path))}
    r = t["RSI14"]
    assert r["have"] + r["null"] == r["n"]
    assert (r["n"], r["have"], r["null"]) == (6, 5, 1)    # EXC (excluded) and OLD.L (stale) are not counted
    assert r["min"] == 25.0 and r["max"] == 60.0 and r["p50"] == 32.0
    assert t["Beta252"]["have"] == 2 and t["Beta252"]["null"] == t["Beta252"]["n"] - 2


def test_trial_counts(path):
    d = collect(path)
    r = se.trial(d, ["RSI14<50", "Mom20>0"])
    p = {x["text"]: x for x in r["per"]}
    assert (p["RSI14<50"]["pass"], p["RSI14<50"]["fail"], p["RSI14<50"]["null"]) == (4, 1, 1)
    assert r["all_pass_tickers"] == ["AAA"]
    assert r["all_pass"] == 1
    assert p["Mom20>0"]["null"] == r["n"] - 3        # AAA, BBB, CCC have Mom20
    c = se.trial(d, ["close>SMA50"])
    assert c["all_pass_tickers"] == ["AAA", "CCC"]


def test_condition_parser(path):
    cols = collect(path)["columns"]
    assert se.parse_condition("rsi14 <= 30", cols) == ("RSI14", "<=", 30.0, False)
    assert se.parse_condition("close>sma50", cols) == ("close", ">", "SMA50", True)
    for bad in ("RSI14", "nope<3", "RSI14<nope", "RSI14 << 3", "1<RSI14"):
        with pytest.raises(se.ExploreError):
            se.parse_condition(bad, cols)


def test_unmigrated_database_is_refused():
    with tempfile.TemporaryDirectory() as p:
        f = Path(p) / "u.sqlite"
        c = dl_db.connect(f)
        c.close()
        c = se.open_readonly(f)
        with pytest.raises(se.ExploreError):
            se.collect(c)
        c.close()


def test_main_exit_codes_and_output(path, capsys):
    assert se.main(["--db", str(path), "--try", "RSI14<50"]) == 0
    out = capsys.readouterr().out
    assert "read-only exploration" in out and "Trial conditions" in out and "RSI14" in out
    with pytest.raises(SystemExit) as exc:
        se.main(["--db", str(path) + ".missing"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        se.main(["--db", str(path), "--try", "bad"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        se.main(["--db", str(path), "--as-of", "2026-13-40"])
    assert exc.value.code == 2


def test_ratio_measures(path):
    d = collect(path)
    i = {x["ticker"]: x["values"] for x in d["info"]}
    assert i["AAA"]["C_SMA50"] == pytest.approx(114 / 90 - 1)
    assert i["CCC"]["SMA50_SMA200"] is None            # SMA200 missing
    assert i["BBB"]["C_SMA50"] == pytest.approx(114 / 500 - 1)
    assert i["AAA"]["ATR_pct"] is None                 # ATR14 missing
    assert se.add_derived({"close": 0.0, "SMA50": 5.0, "ATR14": 1.0})["ATR_pct"] is None
    assert se.add_derived({"close": 5.0, "SMA50": 0.0})["C_SMA50"] is None


def test_trial_accepts_ratio_measure(path):
    r = se.trial(collect(path), ["C_SMA50>0"])
    assert r["all_pass_tickers"] == ["AAA", "CCC"]


def test_extremes_lists_scannable_only(path):
    e = se.extremes(collect(path), "rsi14")
    assert [x[1] for x in e["low"]][:2] == ["AAA", "LAG.L"] and [x[1] for x in e["high"]][0] == "CCC"
    assert e["n"] == 5
    with pytest.raises(se.ExploreError):
        se.extremes(collect(path), "nope")


def test_lists_name_the_special_tickers(path):
    l = se.lists(collect(path))
    assert [x[0] for x in l["stale"]] == ["OLD.L"] and l["stale"][0][3] == 3
    assert l["excluded"] == ["EXC"] and l["no_daily_bars"] == ["NOBARS"]
    assert "AAA" in l["no_benchmark"]


def test_main_show_and_report_text(path, capsys):
    assert se.main(["--db", str(path), "--show", "RSI14", "--show", "C_SMA50"]) == 0
    out = capsys.readouterr().out
    assert "Stale (ticker" in out and "OLD.L" in out and "lowest:" in out and "Ratio measures" in out
    with pytest.raises(SystemExit) as exc:
        se.main(["--db", str(path), "--show", "nope"])
    assert exc.value.code == 2
