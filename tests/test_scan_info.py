"""Offline tests for the Info-only tests (scan_info.py) and their storage. Disposable SQLite databases only."""
import math
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dl_db
import dl_migrate as mg
import scan
import scan_info as si
import scan_store as ss
import ut_scan
from test_scan import D, add, clean, good, init, run, snap, sha_table, ut
from test_ut_scan import days


def hist(close, volume=None, ret1=None, sma50=None):
    n = len(close)
    return pd.DataFrame({"ts": [f"d{i}" for i in range(n)], "close": np.asarray(close, float),
                         "volume": np.full(n, 1000.0) if volume is None else np.asarray(volume, float),
                         "Ret1": np.full(n, 0.01) if ret1 is None else np.asarray(ret1, float),
                         "SMA50": np.full(n, 100.0) if sma50 is None else np.asarray(sma50, float)})


VALUES = {"Mom60": 0.10, "Mom20": 0.05, "Mom120": 0.20, "Vol20": 0.2, "Vol60": 0.4, "Drawdown": -0.3, "RangePos": 0.25,
          "C_SMA200": -0.12}


def test_tier1_values_from_the_newest_row():
    r = si.compute(VALUES, {"Mom60": 0.04}, None)
    assert r["i_rel_mom60"] == pytest.approx(0.06)
    assert r["i_dist_sma200"] == -0.12 and r["i_range_pos"] == 0.25
    assert r["i_mom20_less_mom120"] == pytest.approx(-0.15)
    assert r["i_vol_ratio"] == pytest.approx(0.5) and r["i_vol_norm_dd"] == pytest.approx(0.75)
    assert not any(k in r for k in si.IDS[6:])


def test_missing_inputs_are_not_stored():
    r = si.compute({**VALUES, "Vol60": None, "Mom120": None}, None, None)
    assert "i_rel_mom60" not in r and "i_vol_ratio" not in r and "i_vol_norm_dd" not in r and "i_mom20_less_mom120" not in r
    assert "i_rel_mom60" not in si.compute(VALUES, {"Mom60": None}, None)
    assert "i_vol_ratio" not in si.compute({**VALUES, "Vol60": 0.0}, None, None)


def test_new_low_tests_by_hand():
    c = np.r_[np.full(20, 10.0), np.full(10, 9.0), np.full(10, 9.9)]
    r = si.compute({}, None, hist(c))
    assert r["i_newlow_count20"] == 1.0          # only the first 9.0 is below the prior 20-row low; the rest equal it
    assert r["i_newlow_sev20"] == pytest.approx(0.1)
    assert r["i_rows_since_newlow"] == 19.0
    assert r["i_higher_low10"] == pytest.approx(0.1)


def test_no_new_low_gives_zero_and_full_window():
    r = si.compute({}, None, hist(np.linspace(10, 20, 60)))
    assert r["i_newlow_count20"] == 0.0 and r["i_newlow_sev20"] == 0.0 and r["i_rows_since_newlow"] == 60.0


def test_rebound_giveback_by_hand_and_not_at_the_low():
    c = np.r_[np.linspace(100, 50, 100), np.linspace(50, 90, 100), np.linspace(90, 80, 52)]
    assert len(c) == 252
    assert si.compute({}, None, hist(c))["i_rebound_giveback"] == pytest.approx(0.25)
    assert "i_rebound_giveback" not in si.compute({}, None, hist(np.linspace(100, 50, 252)))
    assert "i_rebound_giveback" not in si.compute({}, None, hist(c[-100:]))


def test_sma50_falling():
    s = np.r_[np.full(40, 102.0), np.full(10, 100.0)]
    s[-10:] = 100.0
    s[-11] = 102.0
    assert si.compute({}, None, hist(np.full(50, 5.0), sma50=s))["i_sma50_falling10"] == pytest.approx(0.0196078, abs=1e-6)
    r = si.compute({}, None, hist(np.full(50, 5.0), sma50=np.linspace(90, 100, 50)))
    assert r["i_sma50_falling10"] < 0


def test_liquidity_and_data_trust():
    vol = np.r_[np.full(40, 1000.0), np.r_[np.zeros(15), np.full(45, 1000.0)]]
    ret = np.r_[np.full(40, 0.01), np.r_[np.zeros(6), np.full(54, 0.01)]]
    r = si.compute({}, None, hist(np.full(100, 10.0), volume=vol, ret1=ret))
    assert r["i_zero_vol_share60"] == pytest.approx(0.25) and r["i_zero_ret_share60"] == pytest.approx(0.1)
    assert r["i_median_value60"] == pytest.approx(10000.0)


def test_spike_z_needs_121_rows_and_sees_the_spike():
    ret = np.tile([0.01, -0.01], 75).astype(float)
    ret[-5] = 0.5
    assert si.compute({}, None, hist(np.full(150, 10.0), ret1=ret))["i_max_ret_z60"] > 10
    assert "i_max_ret_z60" not in si.compute({}, None, hist(np.full(120, 10.0), ret1=ret[:120]))


def test_short_history_stores_only_what_it_can():
    r = si.compute({}, None, hist(np.linspace(10, 12, 25)))
    assert set(r) == {"i_rows_since_newlow", "i_higher_low10", "i_sma50_falling10"}
    assert si.compute({}, None, hist([])) == {}


def test_nan_and_inf_are_never_stored():
    r = si.compute({"Mom20": float("inf"), "Mom120": 0.1}, None, None)
    assert "i_mom20_less_mom120" not in r


# ---------------------------------------------------------------- storage and engine
@pytest.fixture
def root():
    with tempfile.TemporaryDirectory() as p:
        f = Path(p) / "database" / "datalayer.sqlite"
        f.parent.mkdir()
        c = dl_db.connect(f)
        mg.migrate(c, Log=lambda _: None)
        long = [d for d in days("2025-10-01", 340) if d <= D[-1]][-300:]
        add(c, "LONG", long, **good())
        add(c, "AAA", **good())
        add(c, "BADBM", **good(Drawdown=-0.5))
        c.execute("UPDATE tickers SET benchmark='AAA' WHERE ticker='LONG'")
        c.commit()
        clean(c, "LONG")
        c.close()
        yield Path(p)


def info_rows(root, sid):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    r = c.execute("SELECT ticker, test_id, value FROM scan_info WHERE snapshot_id=?", (sid,)).fetchall()
    c.close()
    return r


def test_run_stores_info_for_scored_tickers_only(root):
    init(root)
    sid = run(root)
    rows = info_rows(root, sid)
    tick = {r[0] for r in rows}
    assert {"LONG", "AAA"} <= tick                       # BADBM is a [Crash] name: scored in the flagged block, so it has info rows too
    long = {r[1]: r[2] for r in rows if r[0] == "LONG"}
    assert long["i_median_value60"] > 0 and long["i_zero_vol_share60"] == 0.0
    assert long["i_rows_since_newlow"] == 252.0 and long["i_newlow_count20"] == 0.0 and long["i_rebound_giveback"] == 0.0
    assert long["i_rel_mom60"] == pytest.approx(0.0)       # both Mom60 are -0.05 in the fixture
    aaa = {r[1]: r[2] for r in rows if r[0] == "AAA"}
    assert set(aaa) == {"i_dist_sma200"}                 # 15 rows only and no benchmark: nothing else can be computed
    assert set(r[1] for r in rows) <= set(si.IDS)


def test_info_never_changes_score_rank_or_skips(root):
    init(root)
    s = snap(root, run(root))
    by = {r["ticker"]: r for r in s["results"]}
    assert set(by) == {"AAA", "LONG", "BADBM"} and by["BADBM"]["flags"] == "CRASH" and by["BADBM"]["rank"] == 3     # the flagged block ranks last
    assert all(r["score"] == 1.0 for r in s["results"]) and dict(s["skipped_rows"]) == {}
    assert {"LONG", "AAA"} <= set(s["info"])


def test_historical_scan_limits_info_history(root, monkeypatch):
    init(root)
    cutoff = D[-5]
    original = si.load_history
    seen = []

    def checked(conn, ticker, *args, **kwargs):
        history = original(conn, ticker, *args, **kwargs)
        seen.append((kwargs.get("AsOf"), history["ts"].tolist()))
        return history

    monkeypatch.setattr(si, "load_history", checked)
    run(root, AsOf=cutoff)
    assert seen
    assert all(asof == cutoff and all(ts[:10] <= cutoff for ts in dates)
               for asof, dates in seen)


def test_rel_mom60_uses_the_benchmark_row(root):
    init(root)
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    c.execute("UPDATE bars SET Mom60=0.30 WHERE ticker='AAA' AND ts=?", (D[-1],))
    c.execute("UPDATE bars SET Mom60=0.10 WHERE ticker='LONG' AND ts=?", (D[-1],))
    c.commit()
    c.close()
    long = {r[1]: r[2] for r in info_rows(root, run(root)) if r[0] == "LONG"}
    assert long["i_rel_mom60"] == pytest.approx(-0.2)


def test_blocked_rows_are_not_in_the_history(root):
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    h = si.load_history(c, "LONG")
    assert len(h) == 300 and h["ts"].iloc[-1] == D[-1]
    c.execute("UPDATE bars SET row_codes='MANUAL_EXCLUDED' WHERE ticker='LONG' AND ts=?", (h["ts"].iloc[-1],))
    c.commit()
    h2 = si.load_history(c, "LONG")
    c.close()
    assert len(h2) == 299 and h2["ts"].iloc[-1] == h["ts"].iloc[-2] and h["ts"].iloc[-1] not in set(h2["ts"])


def test_upgrade_from_step_1_adds_scan_info_without_losing_snapshots(root):
    init(root)
    sid = run(root)
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    c.execute("DROP TABLE scan_info")
    c.commit()
    c.close()
    with pytest.raises(scan.ScanError, match="--init"):
        run(root)
    time.sleep(1.1)
    init(root)
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    assert c.execute("SELECT COUNT(*) FROM scan_results WHERE snapshot_id=?", (sid,)).fetchone()[0] == 3
    assert c.execute("SELECT COUNT(*) FROM schema_migrations WHERE id=?", (ss.INFO_MIGRATION_ID,)).fetchone()[0] == 1
    c.close()
    assert info_rows(root, run(root))


def test_info_is_immutable_pinned_and_pruned_with_its_snapshot(root):
    init(root)
    a, b = run(root), run(root)
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        c.execute("UPDATE scan_info SET value=0")
    c.execute("UPDATE scan_snapshots SET pinned=1 WHERE id=?", (a,))
    with pytest.raises(sqlite3.DatabaseError, match="pinned"):
        c.execute("DELETE FROM scan_info WHERE snapshot_id=?", (a,))
    c.execute("DROP TRIGGER tr_scan_snap_update")
    c.execute("UPDATE scan_snapshots SET as_of_date='2026-01-01' WHERE id=?", (b,))
    c.commit()
    c.close()
    db = root / "database" / "datalayer.sqlite"
    bars = sha_table(db, "bars")
    time.sleep(1.1)
    assert ut(root, "--prune", "--older-than", "90d", ans="yes") == 0
    c = sqlite3.connect(db)
    assert c.execute("SELECT COUNT(*) FROM scan_info WHERE snapshot_id=?", (b,)).fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM scan_info WHERE snapshot_id=?", (a,)).fetchone()[0] > 0
    c.close()
    assert sha_table(db, "bars") == bars


def test_report_shows_info_only_when_asked(root, capsys):
    init(root)
    sid = run(root)
    s = snap(root, sid)
    scan.format_report(s, 5)
    out = capsys.readouterr().out
    assert "Info-only tests stored:" in out and "medValue" not in out
    scan.format_report(s, 5, ShowInfo=True)
    out = capsys.readouterr().out
    assert "Info values of the rows above" in out and "medValue=" in out and "giveback=0" in out
    assert scan.main(["--root", str(root), "--view", str(sid), "--info"]) == 0
    assert "medValue=" in capsys.readouterr().out


def test_info_ids_are_unique_and_documented():
    assert len(set(si.IDS)) == len(si.IDS) == 16 and set(si.SHORT) == set(si.IDS)
    doc = si.__doc__
    assert all(i in doc for i in si.IDS)
