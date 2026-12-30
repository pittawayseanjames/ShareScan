"""Windows as settings, the 0-1 scale, scan.py --view and the database folder. Made-up tables and disposable databases only."""
import hashlib
import inspect
import sqlite3
from pathlib import Path

import numpy as np
import pytest

import dl_calc
import dl_db
import dl_params
import scan
import scan_data
import scan_rules as sr
import scan_store as ss
import scan_tests as st
import ut_scan
from test_scan import rroot, init, snap, rrun  # noqa: F401
from test_scan_tests import _table


def value(t, table, **win):
    with np.errstate(all="ignore"):
        try:
            return float(t["Func"](table, **win))
        except Exception:
            return float("nan")


# ---------------------------------------------------------------- windows
def test_giving_the_default_windows_changes_nothing():
    for T in (_table(900, 3), _table(320, 4), _table(900, 5).tail(40)):
        for t in st.REGISTRY:
            a, b = value(t, T), value(t, T, **t["Windows"])
            assert a == b or (a != a and b != b), t["ID"]


# how far back these look at most; they only matter after a run that long, or with zero-volume / zero-return days, which the made-up tables do not have
LOOKBACK_CAPS = {("M23_Stabilisation", "n"), ("N8_Consecutive_Up", "n"), ("N16_Rows_Above_SMA50", "n"), ("U5_Time_At_Level", "n"),
                 ("AD8_Zero_Volume_Share", "n"), ("AD11_Zero_Return_Share", "n")}


def test_every_window_is_an_argument_and_moves_the_result():
    tables = [_table(1500, s) for s in range(40)]
    dead = []
    for t in st.REGISTRY:
        assert set(t["Windows"]) == set(list(inspect.signature(t["Func"]).parameters)[1:]), t["ID"]
        for name, n in t["Windows"].items():
            if (t["ID"], name) in LOOKBACK_CAPS:
                continue
            for other in (max(2, n // 2), n * 2, n + 3):
                if any(value(t, T, **{**t["Windows"], name: other}) != value(t, T) for T in tables):
                    break
            else:
                dead.append((t["ID"], name))
    assert not dead


def test_rsi_and_macd_equal_the_stored_indicators():
    T = _table(700, 9)
    X = dl_calc.build_extra(T.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]])
    np.testing.assert_allclose(st.Rsi(T, 14).to_numpy(float), X["RSI14"].to_numpy(float), rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(st.MacdHist(T, 12, 26, 9).to_numpy(float), X["MACDHist"].to_numpy(float), rtol=1e-12, atol=1e-13, equal_nan=True)


def test_changing_one_window_never_moves_another_test():
    ids = [t["ID"] for t in sr.SCORED]
    deep = _table(3000, 2)
    normal = deep.tail(scan.DEPTH).copy()
    normal.iloc[0, normal.columns.get_loc("Bench_Ret_1")] = np.nan
    one = next(t for t in sr.SCORED if t["Windows"])
    win = {one["ID"]: {k: v * 2 for k, v in one["Windows"].items()}}
    a, b = scan.run_tests(normal, ids), scan.run_tests(deep, ids, win)
    assert all(a[i] == b[i] or (a[i] != a[i] and b[i] != b[i]) for i in ids if i != one["ID"])


def test_clone_with_a_window_is_stored_shown_and_used(rroot, capsys):
    init(rroot)
    base = snap(rroot, rrun(rroot))
    root = ["--root", str(rroot)]
    assert scan.main([*root, "--clone", "--window", "p_mom20=5,p_macdhist.fast=6"]) == 0
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    P = dl_params.load_set(c, sr.SET_NAME)
    c.close()
    assert P.version == 2 and sr.changed_windows(P) == {"p_mom20": {"n": 5}, "p_macdhist": {"fast": 6, "slow": 26, "signal": 9}}
    # a second change of the same window edits the setting that is there now
    assert scan.main([*root, "--clone", "--window", "p_mom20=20,p_macdhist.fast=12"]) == 0
    again = snap(rroot, rrun(rroot))
    assert again["set_version"] == 3 and {r["ticker"]: r["score"] for r in again["results"]} == {r["ticker"]: r["score"] for r in base["results"]}
    capsys.readouterr()
    assert scan.main([*root, "--tests"]) == 0
    assert "n=20" in capsys.readouterr().out


@pytest.mark.parametrize("arg", ["nope=20", "p_mom20=abc", "p_mom20.x=20", "p_macdhist=20", "p_mom20=1", "p_mom20=99999", "p_macdhist.fast=30"])
def test_bad_windows_are_refused_and_nothing_is_saved(rroot, arg):
    init(rroot)
    with pytest.raises(SystemExit) as exc:
        scan.main(["--root", str(rroot), "--clone", "--window", arg])
    assert exc.value.code == 2
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    assert dl_params.load_set(c, sr.SET_NAME).version == 1
    c.close()


def test_point_values_at_the_default_windows_equal_the_rule_inputs():
    T = _table(900, 6)
    c = T["Close"]
    for i, want in (("p_depth", c.iloc[-1] / c.tail(252).max() - 1), ("p_mom20", c.iloc[-1] / c.iloc[-21] - 1), ("p_mom60", c.iloc[-1] / c.iloc[-61] - 1),
                    ("p_lowknife", c.iloc[-1] / c.tail(20).min() - 1), ("p_sma50", c.iloc[-1] / c.tail(50).mean() - 1)):
        assert sr.point_value(T, i, sr.WINDOWS[i]) == pytest.approx(want)


# ---------------------------------------------------------------- the 0-1 scale and older snapshots
def test_everything_stored_as_a_score_is_within_0_and_1(rroot):
    init(rroot)
    s = snap(rroot, rrun(rroot))
    assert not s.get("converted") and all(0 <= r["score"] <= 1 for r in s["results"])
    for vals in s["tests"].values():
        assert all(0 <= p <= 1 for _, p in vals.values() if p is not None)
        assert all(0 <= vals[k][0] <= 1 for k in ("_primary", "_secondary", "_speculative", "_shadow") if vals[k][0] is not None)


def test_an_older_0_100_snapshot_is_read_as_0_1_and_not_changed():
    S = {"results": [{"score": 63.25}], "tests": {"A": {"X": (7.0, 40.0), "_primary": (80.0, None), "_net_potential": (0.05, None), "_shadow": (None, None)}}}
    ss._to_unit_scale(S)
    assert S["results"][0]["score"] == 0.6325 and S["converted"]
    assert S["tests"]["A"] == {"X": (7.0, 0.4), "_primary": (0.8, None), "_net_potential": (0.05, None), "_shadow": (None, None)}


# ---------------------------------------------------------------- --view
def test_view_shows_the_newest_scan_without_flagged_shares_and_writes_nothing(rroot, capsys):
    init(rroot)
    root, db = ["--root", str(rroot)], rroot / "database" / "datalayer.sqlite"
    with pytest.raises(SystemExit) as exc:
        scan.main([*root, "--view"])
    assert exc.value.code == 2                                     # nothing stored yet
    rrun(rroot, Note="first")
    sid = rrun(rroot, Note="second")
    best = [r for r in snap(rroot, sid)["results"] if not r["flags"]]
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    capsys.readouterr()
    assert scan.main([*root, "--view", "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert f"scan {sid}," in out and "second" in out and "CRASH" not in out
    rows = [ln.split() for ln in out.split("SECOND PASS")[0].splitlines() if ln.split() and ln.split()[0].isdigit()]
    assert [r[1] for r in rows] == [r["ticker"] for r in best[:3]]
    assert scan.main([*root, "--view", str(sid - 1)]) == 0
    out = capsys.readouterr().out
    assert f"scan {sid - 1}," in out and "first" in out
    assert scan.main([*root, "--view", "--full"]) == 0
    out = capsys.readouterr().out
    assert f"snapshot {sid} " in out and "Flagged block" in out and "CRASH" in out
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


# ---------------------------------------------------------------- database folder
def test_every_script_uses_the_database_folder():
    here = Path(dl_db.__file__).resolve().parent
    assert Path(dl_db.DEFAULT_DB) == here / "database" / "datalayer.sqlite" == dl_calc.DB_FILE
    assert not [p.name for p in here.glob("*.py") if 'default="datalayer.sqlite"' in p.read_text(encoding="utf-8")]


def test_lock_and_backups_stay_in_the_project_folder(tmp_path):
    assert dl_db.project_root(tmp_path / "database" / "datalayer.sqlite") == tmp_path.resolve()
    assert dl_db.project_root(tmp_path / "copy.sqlite") == tmp_path.resolve()
    with pytest.raises(SystemExit):
        dl_db.need_db(tmp_path / "typo.sqlite")
    assert not (tmp_path / "typo.sqlite").exists()


def test_delete_puts_its_backup_in_the_project_folder(rroot):
    init(rroot)
    sid = rrun(rroot)
    rrun(rroot)
    assert ut_scan.main(["--db", str(rroot / "database" / "datalayer.sqlite"), "--delete", str(sid), "--yes"]) == 0
    assert list((rroot / "backups").glob("*.sqlite")) and not (rroot / "database" / "backups").exists()
    assert not (rroot / "download.lock").exists()
