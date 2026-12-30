"""Offline tests for the recovery scanner (scan.py, scan_rules.py, scan_store.py, scan_housekeeping.py).
Disposable SQLite databases only; the real datalayer.sqlite is never touched.
Batch 2 (ranked scoring, --as-of, --tests, --clone, engine version) is the second half of this file; its fixture is rroot."""
import hashlib
import json
import math
import sqlite3
import time
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import dl_calc
import dl_db
import dl_migrate as mg
import dl_params
import scan
import scan as sv
import scan_data
import scan_rules as sr
import scan_store as ss
import scan_tests as st
import ut_scan
from test_ut_scan import days, put

D = days("2026-12-01", 15)
GOOD = dict(Drawdown=-0.25, MACDHist=0.5, Mom20=0.05, Mom60=-0.05, RSI14=50.0, SMA50=100.0, ATR14=2.0, Ret1=0.01,
            LowKnife20=100.0, SMA200=100.0)


def clean(c, t):
    dl_calc._set_state(c, t, "1d", None, dl_calc.calc_version(c, t))
    c.commit()


def add(c, t, D_=D, category="Stock", excluded=0, **ind):
    put(c, t, D_, category=category, excluded=excluded, **ind)
    clean(c, t)


def good(**kw):
    return {**GOOD, **kw}


def sha_table(path, table):
    c = sqlite3.connect(path)
    h = hashlib.sha256(repr(c.execute(f"SELECT * FROM {table} ORDER BY 1,2,3").fetchall()).encode()).hexdigest()
    c.close()
    return h


@pytest.fixture
def root():
    with tempfile.TemporaryDirectory() as p:
        f = Path(p) / "database" / "datalayer.sqlite"
        f.parent.mkdir()
        c = dl_db.connect(f)
        mg.migrate(c, Log=lambda _: None)
        add(c, "AAA", **good())
        add(c, "BBB", **good(Drawdown=-0.1, MACDHist=-1.0, Mom20=-0.1))
        add(c, "CCC", **good(Drawdown=-0.5))                      # crash -> skipped
        add(c, "DDD", **good(ATR14=10.0))                          # 10/close -> too volatile
        add(c, "EEE", **good(Ret1=0.0))                            # no price move
        add(c, "EXC", excluded=1, **good())
        add(c, "OLD.L", D[:-3], **good())
        add(c, "NEW.L", **good())
        add(c, "POOR", **good(MACDHist=None))                      # same score as AAA minus one rule, Poor Data
        c.close()
        yield Path(p)


def init(root):
    assert scan.main(["--root", str(root), "--init"]) == 0


def run(root, **kw):
    kw.setdefault("Force", True)      # the helper stores every run; the identical-run check has its own tests
    return scan.run_scan(root / "database" / "datalayer.sqlite", **kw)


def snap(root, sid):
    c = ut_scan.open_readonly(root / "database" / "datalayer.sqlite")
    try:
        return ss.load_snapshot(c, sid)
    finally:
        c.close()


# ---------------------------------------------------------------- migration
def test_init_makes_backup_tables_and_profile_and_leaves_bars_alone(root):
    db = root / "database" / "datalayer.sqlite"
    before = {t: sha_table(db, t) for t in ("bars", "tickers", "indicator_state", "scan_parameters", "parameter_sets")}
    init(root)
    assert len(list((root / "backups").glob("datalayer_backup_*.sqlite"))) == 1
    c = sqlite3.connect(db)
    assert {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")} >= set(ss.TABLES)
    assert c.execute("SELECT status, is_default FROM parameter_sets WHERE name='recovery_score'").fetchone() == ("saved", 0)
    assert c.execute("SELECT name FROM parameter_sets WHERE is_default=1").fetchone() == ("default",)
    c.close()
    for t in ("bars", "tickers", "indicator_state"):
        assert sha_table(db, t) == before[t]


def test_init_is_repeatable_and_profile_seeded_once(root):
    init(root)
    init(root)
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    assert c.execute("SELECT COUNT(*) FROM parameter_sets WHERE name='recovery_score'").fetchone()[0] == 1
    assert c.execute("SELECT COUNT(*) FROM schema_migrations WHERE id=?", (ss.MIGRATION_ID,)).fetchone()[0] == 1
    c.close()


def test_profile_does_not_change_indicator_calc_version(root):
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    before = dl_calc.calc_version(c, "AAA")
    c.close()
    init(root)
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    assert dl_calc.calc_version(c, "AAA") == before
    assert dl_calc.outstanding(c) == []
    c.close()


def test_seed_values_are_exactly_the_approved_ones(root):
    init(root)
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    P = dl_params.load_set(c, sr.SET_NAME)
    c.close()
    assert P.get_float("ex_drawdown_floor") == -0.45 and P.get_float("ex_atr_pct_max") == 0.055 and P.get_bool("ex_no_move")
    assert (P.get_float("p_mom60_threshold"), P.get_text("p_mom60_direction")) == (-0.23, "above")
    assert not any(n.startswith("pen_") for n in P.names())
    assert (P.get_float("p_depth_threshold"), P.get_text("p_depth_direction")) == (-0.2, "below")
    assert P.get_float("p_macdhist_threshold") == 0.0 and P.get_float("p_mom20_threshold") == 0.0
    assert P.get_float("p_lowknife_threshold") == 0.03 and P.get_float("p_sma50_threshold") == -0.05
    assert (P.get_float("p_rsi_low"), P.get_float("p_rsi_high")) == (40.0, 60.0)
    assert all(P.get_float(f"{i}_weight") == 1.0 for i in sr.ORDER)
    assert not any(n.startswith("beta") for n in P.names())
    with pytest.raises(dl_params.ParameterError):   # saved sets cannot change
        c = dl_db.connect(root / "database" / "datalayer.sqlite")
        try:
            dl_params.set_value(c, P.set_id, "p_mom20_weight", 2.0)
        finally:
            c.close()


def test_scan_tables_missing_is_a_clear_error(root):
    with pytest.raises(scan.ScanError, match="--init"):
        run(root)


# ---------------------------------------------------------------- rules
@pytest.fixture
def prof(root):
    init(root)
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    try:
        return dl_params.load_set(c, sr.SET_NAME)
    finally:
        c.close()


def ev(prof, **kw):
    v = {"Drawdown": -0.25, "MACDHist": 0.5, "Mom20": 0.05, "C_LowKnife20": 0.05, "C_SMA50": 0.0, "RSI14": 50.0, "Mom60": 0.0,
         "ATR_pct": 0.02, "Ret1": 0.01}
    v.update(kw)
    return sr.evaluate(prof, v)


def test_full_score_and_each_rule_is_one_point(prof):
    e = ev(prof)
    assert e["score"] == 7.0 and not e["poor"] and e["skip"] == []
    for kw, lost in ((dict(Drawdown=-0.1), "p_depth"), (dict(MACDHist=-0.1), "p_macdhist"), (dict(Mom20=-0.1), "p_mom20"),
                     (dict(C_LowKnife20=0.01), "p_lowknife"), (dict(C_SMA50=-0.2), "p_sma50"), (dict(RSI14=70.0), "p_rsi"),
                     (dict(Mom60=-0.3), "p_mom60")):
        e = ev(prof, **kw)
        assert e["score"] == 6.0 and e["points"][lost] == 0, lost


def test_comparisons_are_strict(prof):
    assert ev(prof, Drawdown=-0.2)["points"]["p_depth"] == 0
    assert ev(prof, MACDHist=0.0)["points"]["p_macdhist"] == 0
    assert ev(prof, RSI14=40.0)["points"]["p_rsi"] == 0 and ev(prof, RSI14=60.0)["points"]["p_rsi"] == 0
    assert ev(prof, Drawdown=-0.45)["skip"] == [] and ev(prof, ATR_pct=0.055)["skip"] == []
    assert ev(prof, Mom60=-0.23)["points"]["p_mom60"] == 0


def test_mom60_is_a_point_rule_and_there_is_no_penalty(prof):
    e = ev(prof, Mom60=-0.3)
    assert e["points"]["p_mom60"] == 0 and e["score"] == 6.0 and e["skip"] == [] and "penalty" not in e
    assert ev(prof, Mom60=-0.1)["points"]["p_mom60"] == 1


def test_hard_exclusions(prof):
    assert ev(prof, Drawdown=-0.46)["skip"] == ["drawdown_crash"]
    assert ev(prof, ATR_pct=0.06)["skip"] == ["too_volatile"]
    assert ev(prof, Ret1=0.0)["skip"] == ["no_price_move"]
    assert ev(prof, Ret1=-0.0001)["skip"] == []
    assert set(ev(prof, Drawdown=-0.5, ATR_pct=0.1, Ret1=0.0)["skip"]) == {"drawdown_crash", "too_volatile", "no_price_move"}


def test_missing_value_is_zero_points_flagged_and_never_excludes(prof):
    e = ev(prof, MACDHist=None)
    assert e["score"] == 6.0 and e["poor"] and e["points"]["p_macdhist"] is None and e["skip"] == []
    e = ev(prof, Drawdown=None)
    assert e["poor"] and e["skip"] == [] and e["points"]["p_depth"] is None
    e = ev(prof, Mom60=None)
    assert e["poor"] and e["points"]["p_mom60"] is None and e["score"] == 6.0
    assert ev(prof, ATR_pct=None)["poor"]


def test_beta_is_not_used(prof):
    assert not ev(prof, Beta252=None)["poor"] and not ev(prof, Beta252=48.0)["poor"]


def test_marks_string(prof):
    e = ev(prof, MACDHist=None, Mom60=-0.5)
    assert sr.marks(e["points"]) == "D?MKSR."
    assert sr.marks(ev(prof)["points"]) == "DHMKSRW"


def test_check_set_rejects_a_foreign_set(root):
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    with pytest.raises(sr.RuleError):
        sr.check_set(dl_params.load_set(c))
    c.close()


# ---------------------------------------------------------------- engine
def test_run_scores_ranks_and_stores_everything(root):
    init(root)
    s = snap(root, run(root))
    by = {r["ticker"]: r for r in s["results"]}
    assert set(by) == {"AAA", "BBB", "CCC", "DDD", "EEE", "NEW.L", "POOR"}            # crash, volatile and no-move names are scored, in their own block
    assert dict(s["skipped_rows"]) == {"EXC": "db_excluded", "OLD.L": "stale"}
    assert (by["CCC"]["flags"], by["DDD"]["flags"], by["EEE"]["flags"], by["AAA"]["flags"]) == ("CRASH", "VOLATILE", "NO_MOVE", "")
    assert (s["tickers_total"], s["scored"], s["skipped"]) == (9, 7, 2)
    assert all(0.0 <= r["score"] <= 1.0 for r in s["results"])
    assert by["AAA"]["score"] == 1.0 and by["BBB"]["score"] == pytest.approx(4 / 7)
    assert by["POOR"]["poor_data"] == 1 and by["POOR"]["rules"]["p_macdhist"] is None and "p_mom60" in by["AAA"]["rules"]
    assert [r["rank"] for r in s["results"]] == list(range(1, 8))
    assert s["as_of_date"] == D[-1] and (s["set_name"], s["set_version"]) == (sr.SET_NAME, 1)
    assert json.loads(s["values_json"])["ex_drawdown_floor"] == -0.45


def test_ties_poor_data_last_then_alphabetical(root):
    init(root)
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    add(c, "ZZZ", **good(MACDHist=-1.0, Mom20=-1.0, Drawdown=-0.1, RSI14=70.0))        # 2
    add(c, "AAB", **good(MACDHist=-1.0, Mom20=-1.0, Drawdown=-0.1, RSI14=70.0))        # 2
    add(c, "AAC", **good(MACDHist=None, Mom20=-1.0, Drawdown=-0.1, RSI14=70.0, Mom60=0.1))   # 2 - poor... 
    c.close()
    order = [r["ticker"] for r in snap(root, run(root))["results"]]
    assert order.index("AAB") < order.index("ZZZ")
    two = [r for r in snap(root, run(root))["results"] if r["score"] == 2.0]
    assert [r["poor_data"] for r in two] == sorted(r["poor_data"] for r in two)


def test_ticker_with_unclean_indicators_is_skipped(root):
    init(root)
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    dl_db.mark_indicators_dirty(c, "AAA", "1d", D[3])
    c.commit()
    c.close()
    s = snap(root, run(root))
    assert dict(s["skipped_rows"])["AAA"] == "indicators_not_current"


def test_run_exclude_list_is_additive_recorded_and_unknown_reported(root):
    init(root)
    s = snap(root, run(root, Exclude=["bbb", "NOPE"], ExcludeSource="cli"))
    sk = dict(s["skipped_rows"])
    assert sk["BBB"] == "run_excluded" and sk["EXC"] == "db_excluded"
    assert s["exclude_list"] == "BBB,NOPE" and s["exclude_source"] == "cli" and s["exclude_unknown"] == "NOPE"
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    assert c.execute("SELECT excluded FROM tickers WHERE ticker='BBB'").fetchone()[0] == 0
    c.close()
    both = snap(root, run(root, Exclude=["EXC"]))
    assert dict(both["skipped_rows"])["EXC"] == "db_excluded,run_excluded"


def test_parse_exclude(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("aaa, bbb\n# comment\nccc  # trailing\n")
    assert scan.parse_exclude(["xxx,yyy"], str(f)) == (["AAA", "BBB", "CCC", "XXX", "YYY"], "cli+file:x.txt")
    assert scan.parse_exclude() == ([], "")
    with pytest.raises(scan.ScanError):
        scan.parse_exclude(FilePath=str(tmp_path / "missing.txt"))


def test_run_never_changes_bars_tickers_or_parameters(root):
    init(root)
    db = root / "database" / "datalayer.sqlite"
    before = {t: sha_table(db, t) for t in ("bars", "tickers", "indicator_state", "scan_parameters", "parameter_sets")}
    run(root)
    run(root)
    assert {t: sha_table(db, t) for t in before} == before


def test_two_runs_are_two_immutable_snapshots(root):
    init(root)
    a, b = run(root), run(root)
    assert b == a + 1
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        c.execute("UPDATE scan_results SET score=99")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        c.execute("UPDATE scan_skipped SET reason='x'")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        c.execute("UPDATE scan_snapshots SET scored=0 WHERE id=?", (a,))
    c.execute("UPDATE scan_snapshots SET note='keep', pinned=1 WHERE id=?", (a,))
    with pytest.raises(sqlite3.DatabaseError, match="pinned"):
        c.execute("DELETE FROM scan_results WHERE snapshot_id=?", (a,))
    with pytest.raises(sqlite3.DatabaseError, match="pinned"):
        c.execute("DELETE FROM scan_snapshots WHERE id=?", (a,))
    c.close()


def test_another_profile_runs_through_the_same_engine(root):
    init(root)
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    sid = dl_params.create_draft(c, "recovery8w", CopyFrom=(sr.SET_NAME, 1))
    dl_params.set_value(c, sid, "p_depth_weight", 3.0)
    dl_params.save_set(c, sid)
    c.close()
    s = snap(root, run(root, SetName="recovery8w"))
    assert s["set_name"] == "recovery8w" and {r["ticker"]: r for r in s["results"]}["BBB"]["score"] == pytest.approx(4 / 9)


# ---------------------------------------------------------------- report and CLI
def test_report_lists_skips_top_n_and_flags(root, capsys):
    init(root)
    sid = run(root, Exclude=["BBB"], ExcludeSource="cli")
    scan.format_report(snap(root, sid), 2)
    out = capsys.readouterr().out
    assert "Top 2 of" in out and "stale" in out and "run_excluded" in out and "AAA" in out and "Flagged block" in out
    scan.format_report(snap(root, sid), 0)
    assert "[Poor Data]" in capsys.readouterr().out


# ---------------------------------------------------------------- housekeeping (ut_scan.py; deleting asks first)
def ut(root, *args, ans=None):
    """Run ut_scan.main on the test database. ans = the answer typed at the question; None = nobody answers (no keyboard)."""
    def inp(question):
        print(question, end="")
        if ans is None:
            raise EOFError
        return ans
    return ut_scan.main(["--db", str(root / "database" / "datalayer.sqlite"), *args], Input=inp)


def make_old(root, ids_dates):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    c.execute("DROP TRIGGER tr_scan_snap_update")
    for i, d in ids_dates:
        c.execute("UPDATE scan_snapshots SET as_of_date=? WHERE id=?", (d, i))
    c.commit()
    c.close()


def three_snapshots(root):
    init(root)
    for _ in range(3):
        run(root)
    make_old(root, [(1, "2026-01-01"), (2, "2026-01-02")])


def ids(root):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    r = [x[0] for x in c.execute("SELECT id FROM scan_snapshots ORDER BY id")]
    c.close()
    return r


def n_backups(root):
    return len(list((root / "backups").glob("*.sqlite")))


def test_prune_age_is_required_and_parsed(root, capsys):
    init(root)
    with pytest.raises(SystemExit) as exc:
        ut(root, "--prune")
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut(root, "--prune", "--older-than", "abc")
    assert exc.value.code == 2
    assert ut_scan.parse_age("90d") == 90 and ut_scan.parse_age("7") == 7
    with pytest.raises(ut_scan.HousekeepingError):
        ut_scan.parse_age("0d")


def test_flag_combinations_are_refused(root, capsys):
    init(root)
    for args in (
        ("--pin", "1", "--prune"),
        ("--prune", "--older-than", "90d", "--try", "RSI14<30"),
        ("--older-than", "90d"),  # age without --prune
        ("--yes",),
    ):
        with pytest.raises(SystemExit) as exc:
            ut(root, *args)
        assert exc.value.code == 2


def test_dry_run_lists_deletes_nothing_asks_nothing_and_makes_no_backup(root, capsys):
    three_snapshots(root)
    nb = n_backups(root)
    assert ut(root, "--prune", "--older-than", "90d", "--dry-run", ans="yes") == 0
    out = capsys.readouterr().out
    assert "to delete  1" in out and "to delete  2" in out and "Dry run: nothing deleted" in out and "Type yes" not in out
    assert ids(root) == [1, 2, 3] and n_backups(root) == nb


@pytest.mark.parametrize("answer", ["no", "", "y", "YES please", None])
def test_anything_but_yes_cancels_and_deletes_nothing(root, capsys, answer):
    three_snapshots(root)
    nb = n_backups(root)
    assert ut(root, "--prune", "--older-than", "90d", ans=answer) == 0
    out = capsys.readouterr().out
    assert "Type yes to continue" in out and "Cancelled. Nothing deleted, no backup made." in out
    assert ids(root) == [1, 2, 3] and n_backups(root) == nb


def test_yes_backs_up_then_deletes_old_unpinned_only(root, capsys):
    three_snapshots(root)
    assert ut(root, "--pin", "1") == 0
    db = root / "database" / "datalayer.sqlite"
    bars = sha_table(db, "bars")
    nb = n_backups(root)
    time.sleep(1.1)   # backup names carry a one-second time stamp
    assert ut(root, "--prune", "--older-than", "90d", ans="Yes") == 0
    assert "Type yes to continue" in capsys.readouterr().out
    assert n_backups(root) == nb + 1 and ids(root) == [1, 3]
    c = sqlite3.connect(db)
    assert c.execute("SELECT COUNT(*) FROM scan_results WHERE snapshot_id=2").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM scan_skipped WHERE snapshot_id=2").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM scan_results WHERE snapshot_id=1").fetchone()[0] > 0
    c.close()
    assert sha_table(db, "bars") == bars


def test_yes_flag_skips_the_question(root, capsys):
    three_snapshots(root)
    time.sleep(1.1)
    assert ut(root, "--prune", "--older-than", "90d", "--yes") == 0
    out = capsys.readouterr().out
    assert "Type yes" not in out and ids(root) == [3]


def test_nothing_old_asks_nothing_and_makes_no_backup(root, capsys):
    init(root)
    run(root)
    nb = n_backups(root)
    assert ut(root, "--prune", "--older-than", "90d") == 0
    assert "Nothing to delete" in capsys.readouterr().out and ids(root) == [1] and n_backups(root) == nb


def test_prune_apply_with_nothing_old_makes_no_backup(root):
    init(root)
    run(root)
    c = dl_db.connect(root / "database" / "datalayer.sqlite")
    r = ut_scan.prune_apply(c, 90, root / "backups2", Today=date(2026, 12, 25))
    c.close()
    assert r["deleted"] == 0 and r["backup"] is None and not (root / "backups2").exists()


def test_pin_unpin_never_ask_and_unknown_snapshot_is_an_error(root, capsys):
    init(root)
    run(root)
    assert ut(root, "--pin", "1") == 0 and ut(root, "--unpin", "1") == 0
    with pytest.raises(SystemExit) as exc:
        ut(root, "--pin", "5")
    assert exc.value.code == 2
    assert "Type yes" not in capsys.readouterr().out


def test_housekeeping_without_scan_tables_is_a_clear_error(root, capsys):
    with pytest.raises(SystemExit) as exc:
        ut(root, "--pin", "1")
    assert exc.value.code == 2
    assert "scan.py --init" in capsys.readouterr().err


def test_scanner_no_longer_has_pin_or_prune(root):
    init(root)
    for flag in (["--pin", "1"], ["--unpin", "1"], ["--prune"]):
        with pytest.raises(SystemExit):
            scan.main(["--root", str(root), *flag])


def test_exploring_still_writes_nothing_and_scanner_does_not_import_the_utility():
    import scan_data
    src = Path(scan.__file__).read_text(encoding="utf8")
    assert "import ut_scan" not in src and "ut_scan." not in src.replace("ut_scan.py", "")
    assert scan_data.collect is ut_scan.collect       # one reader, shared


def test_cli_run_list_show(root, capsys):
    init(root)
    assert scan.main(["--root", str(root), "--run", "--top", "3", "--exclude", "BBB", "--note", "first"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("Snapshot 1. See it again: python scan.py --view 1")      # the number is the last line
    assert ut(root, "--pin", "1") == 0
    assert scan.main(["--root", str(root), "--list"]) == 0
    out = capsys.readouterr().out
    assert "PINNED" in out and "first" in out
    assert scan.main(["--root", str(root), "--view", "1", "--full", "--top", "1"]) == 0
    with pytest.raises(SystemExit) as exc:
        scan.main(["--root", str(root), "--view", "9"])
    assert exc.value.code == 2


def test_cli_without_init_and_missing_db(root, capsys):
    with pytest.raises(SystemExit) as exc:
        scan.main(["--root", str(root), "--run"])
    assert exc.value.code == 2
    assert scan.main(["--root", str(root / "nope"), "--run"]) == 1


# ================================================================ Delivery 2 Batch 2: ranked scoring, --as-of, --clone, engine version
DEPTHS = {"A1": -0.25, "A2": -0.30, "A3": -0.22, "A4": -0.35, "A5": -0.28, "A6": -0.21, "A7": -0.33, "A8": -0.26}
ALL_IDS = [t["ID"] for t in sr.SCORED]


@pytest.fixture
def rroot():
    with tempfile.TemporaryDirectory() as p:
        f = Path(p) / "database" / "datalayer.sqlite"
        f.parent.mkdir()
        c = dl_db.connect(f)
        mg.migrate(c, Log=lambda _: None)
        for t, dd in DEPTHS.items():
            add(c, t, **good(Drawdown=dd, Mom20=0.05 + abs(dd) / 10))
        add(c, "CRASH", **good(Drawdown=-0.6))
        c.close()
        yield Path(p)


def only(rroot, **keep):
    """Save a new recovery_score version with every test bypassed except those in keep (test id -> weight)."""
    init(rroot)
    pairs = [f"{i}=0" for i in ALL_IDS if i not in keep] + [f"{i}={w}" for i, w in keep.items()]
    assert scan.main(["--root", str(rroot), "--clone", "--set", sr.SET_NAME, "--weight", ",".join(pairs)]) == 0


def rrun(rroot, **kw):
    kw.setdefault("Force", True)
    return scan.run_scan(rroot / "database" / "datalayer.sqlite", sr.SET_NAME, None, **kw)


# ---------------------------------------------------------------- profile
def test_seed_rows_are_valid_and_complete():
    names = [r[0] for r in sr.seed_rows()]
    assert len(names) == len(set(names))
    assert sum(n.endswith("_weight") and n.startswith("rt_") for n in names) == 99
    assert sum(n.startswith("rt_") and n.endswith("_tier") for n in names) == 99 and sum(n.endswith("_direction") and n.startswith("rt_") for n in names) == 99
    assert len(sr.SCORED) == 99 and sum(t["Role"] == "Penalty" for t in sr.SCORED) == 17
    assert not any(n.startswith(("pen_", "ranked")) for n in names) and "p_mom60_weight" in names


def test_start_values_are_the_documented_guesses(rroot):
    init(rroot)
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    P = dl_params.load_set(c, sr.SET_NAME)
    c.close()
    assert (P.get_float("share_primary"), P.get_float("share_secondary"), P.get_float("share_speculative")) == (0.6, 0.3, 0.1)
    starters = {"Drawdown_252", "Range_Pos_252", "Mom_20", "Rel_Mom_60", "Dist_SMA_50", "Vol_Ratio", "ATR_Pct"}
    for t in sr.SCORED:
        w = P.get_float(sr.pid(t["ID"]) + "_weight")
        if t["ID"] in starters:
            assert w == 1.0 and P.get_text(sr.pid(t["ID"]) + "_tier") == "secondary"
        assert w > 0
    assert P.get_float("rt_m1_selling_exhaustion_weight") == 0.5 and P.get_text("rt_n4_breakout_volume_tier") == "speculative"
    assert P.get_float("rt_ae1_runs_z_weight") == 0.10 and P.get_float("rt_ad8_zero_volume_share_weight") == 0.5
    assert P.get_text("rt_range_pos_252_direction") == "lower" and P.get_text("rt_drawdown_252_direction") == "higher"


def test_init_twice_seeds_the_ranked_profile_once(rroot):
    init(rroot)
    init(rroot)
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    assert c.execute("SELECT COUNT(*) FROM parameter_sets WHERE name=?", (sr.SET_NAME,)).fetchone()[0] == 1
    assert c.execute("SELECT COUNT(*) FROM schema_migrations WHERE id=?", (ss.TESTS_MIGRATION_ID,)).fetchone()[0] == 1
    c.close()


def test_bars_are_not_touched_by_init_or_a_ranked_run(rroot):
    db = rroot / "database" / "datalayer.sqlite"
    before = {t: sha_table(db, t) for t in ("bars", "tickers", "indicator_state")}
    only(rroot, Drawdown_252=1)
    rrun(rroot)
    assert {t: sha_table(db, t) for t in before} == before


# ---------------------------------------------------------------- pure pieces
def test_percentiles_direction_ties_and_minimum_pool():
    vals = {t: {"X": v, "Y": 1.0} for t, v in zip("abcde", (1.0, 2.0, 3.0, 4.0, 5.0))}
    p = sv.percentiles(vals, [("X", 1, "secondary", 1), ("Y", 1, "secondary", 1)])
    assert [p[t]["X"] for t in "abcde"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert all(p[t]["Y"] == 0.5 for t in "abcde")                         # all tied: average rank
    p = sv.percentiles(vals, [("X", 1, "secondary", -1)])
    assert [p[t]["X"] for t in "abcde"] == [1.0, 0.75, 0.5, 0.25, 0.0]  # lower is better
    small = {t: {"X": v} for t, v in zip("abcd", (1.0, 2.0, 3.0, 4.0))}
    assert sv.percentiles(small, [("X", 1, "secondary", 1)]) == {t: {} for t in "abcd"}
    vals["a"]["X"] = float("nan")
    assert "X" not in sv.percentiles(vals, [("X", 1, "secondary", 1)])["a"]


def test_tier_score_drops_absent_ranks_and_flags_under_70_percent_weight():
    g = [("a", 1.0), ("b", 1.0), ("c", 1.0)]
    assert sv.tier_score({"a": 60.0, "b": 30.0, "c": 90.0}, g) == (60.0, False)
    assert sv.tier_score({"a": 60.0, "b": 30.0}, g) == (45.0, True)         # 2/3 of the weight < 70%
    assert sv.tier_score({"a": 60.0}, [("a", 3.0), ("b", 1.0)]) == (60.0, False)   # 75% present
    assert sv.tier_score({}, g) == (None, True)
    assert sv.tier_score({"x": 1.0}, g) == (None, True)


def test_combine_renormalises_over_the_tiers_that_have_a_score():
    sh = {"primary": 0.6, "secondary": 0.3, "speculative": 0.1}
    assert sv.combine(sh, {"primary": 1.0, "secondary": 0.5, "speculative": 0.0}) == pytest.approx(0.75)
    assert sv.combine(sh, {"primary": 1.0, "secondary": 0.5}) == pytest.approx(2.5 / 3, abs=1e-7)
    assert sv.combine(sh, {"primary": 0.8}) == pytest.approx(0.8)
    assert sv.combine(sh, {}) == 0.0
    assert sv.combine({**sh, "secondary": 0.0}, {"primary": 1.0, "secondary": 0.0}) == 1.0
    assert sv.combine(sh, {"primary": 1.2}) == 1.0 and sv.combine(sh, {"primary": -0.05}) == 0.0      # always within 0-1


def test_order_rounds_to_one_decimal_then_poor_then_net_potential():
    R = lambda s, poor, net: {"score": round(s / 100, 8), "poor": poor, "net": net}
    rows = {"AAA": R(80.04, False, 0.01), "BBB": R(80.02, False, 0.05), "CCC": R(80.03, True, 0.20),
            "DDD": R(80.01, False, float("nan")), "EEE": R(79.0, False, 0.5), "FFF": R(80.04, False, 0.01)}
    order = sorted(rows, key=lambda t: sv.order_key(rows[t], t))
    assert order == ["BBB", "AAA", "FFF", "DDD", "CCC", "EEE"]     # equal at 0.800: net potential, then nan, then poor; ticker last


def test_cost_model_and_target_move_follow_the_old_script():
    assert sv.round_trip_cost("VOD.L", "Stock", "GBp") == pytest.approx(0.001 + 0.005)
    assert sv.round_trip_cost("VWRL.L", "ETF", "GBp") == pytest.approx(0.001)
    assert sv.round_trip_cost("AAPL", "Stock", "USD") == pytest.approx(0.001 + 2 * 0.0058)
    assert sv.round_trip_cost("XYZ.L", "Stock", "") == pytest.approx(0.006) and sv.round_trip_cost("XYZ", "Stock", "") == pytest.approx(0.0126)
    R = sv.round_trip_cost
    assert R("IWDA.L", "ETF", "", "USD") == pytest.approx(0.0126) and R("IGLN.L", "ETC", "", "USD") == pytest.approx(0.0126)
    assert R("VWRL.L", "ETF", "", "GBP") == pytest.approx(0.001) and R("SGLN.L", "ETC", "", "GBP") == pytest.approx(0.001)
    assert R("ALW.L", "Investment Trust", "", "GBP") == pytest.approx(0.006) and R("III.L", "Stock", "", "GBP") == pytest.approx(0.006)
    assert R("AGBP.L", "", "", "") == pytest.approx(0.006) and R("ABC.L", "Weird", "", "GBP") == pytest.approx(0.006)
    assert R("VWRL.L", " etf ", "", "gbp") == pytest.approx(0.001)
    assert R("ASML", "Stock", "", "EUR") == pytest.approx(0.0126) and R("AAPL", "Stock", "", "USD") == pytest.approx(0.0126) and R("ACWI", "", "", "") == pytest.approx(0.0126)
    assert R("XYZ.L", "Stock", "", "CHF") == pytest.approx(0.006 + 0.0116)
    assert R("VOD.L", "Stock", "GBp", "USD") == pytest.approx(0.006) and R("IWDA.L", "ETF", "USD", "GBP") == pytest.approx(0.0126)
    assert R("XYZ.L", None, None, None) == pytest.approx(0.006)
    assert sv.net_potential(2.0, 0.01) == pytest.approx(0.25 - 0.01)                 # target capped at 25%
    assert sv.net_potential(0.05, 0.01) == pytest.approx(0.04 - 0.01)                # floored at 4%
    assert sv.net_potential(0.30, 0.01) == pytest.approx(1.5 * 0.30 / 252 ** 0.5 * 10 ** 0.5 - 0.01)   # annual vol -> daily -> 10 rows
    assert math.isnan(sv.net_potential(None, 0.01)) and math.isnan(sv.net_potential(0.0, 0.01))


# ---------------------------------------------------------------- a ranked run
def test_ranked_run_scores_stores_and_orders(rroot):
    only(rroot, Drawdown_252=1)
    s = snap(rroot, rrun(rroot))
    assert (s["set_name"], s["set_version"]) == (sr.SET_NAME, 2) and s["scored"] == 9 and len(s["results"]) == 9
    by = {r["ticker"]: r for r in s["results"]}
    assert "CRASH" not in dict(s["skipped_rows"]) and by["CRASH"]["flags"] == "CRASH"      # ranked profile: flagged, not skipped
    assert by["A4"]["score"] == pytest.approx(1.0) and by["A6"]["score"] == pytest.approx(0.6 / 0.9)      # deepest / shallowest drawdown
    main = [r["ticker"] for r in s["results"] if not r["flags"]]
    assert main[0] == "A4" and main[-1] == "A6" and [r["ticker"] for r in s["results"]][-1] == "CRASH"
    t = s["tests"]["A4"]
    assert set(t) == {"Drawdown_252", *sr.PSEUDO}
    assert t["Drawdown_252"] == (pytest.approx(0.35), pytest.approx(1.0)) and t["_primary"][0] == pytest.approx(1.0)
    assert t["_secondary"][0] == pytest.approx(1.0) and t["_speculative"][0] is None and "_penalty" not in t
    assert t["_shadow"][0] == pytest.approx(1.0) and t["_net_potential"][0] is None            # no Vol60 stored in this fixture


def test_weight_zero_means_not_computed_not_stored_no_poor_data(rroot, monkeypatch):
    only(rroot)
    monkeypatch.setattr(sv, "build_table", lambda *a, **k: (_ for _ in ()).throw(AssertionError("table built for a bypassed profile")))
    s = snap(rroot, rrun(rroot))
    assert all(set(v) == set(sr.PSEUDO) for v in s["tests"].values())
    assert all(r["score"] == pytest.approx(1.0) and not r["poor_data"] for r in s["results"])
    assert {k for v in s["tests"].values() for k in v if not k.startswith("_")} == set()


def test_one_missing_primary_rule_does_not_count_against_the_ticker(rroot):
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    add(c, "ZMISS", **good(Drawdown=-0.35, Mom20=0.2, MACDHist=None))
    c.close()
    only(rroot, Drawdown_252=1)
    s = snap(rroot, rrun(rroot))
    by = {r["ticker"]: r for r in s["results"]}
    assert by["ZMISS"]["rules"]["p_macdhist"] is None
    assert s["tests"]["ZMISS"]["_primary"][0] == pytest.approx(1.0)          # 6 of 6 judgeable rules passed
    assert by["ZMISS"]["score"] == pytest.approx(by["A4"]["score"]) and by["ZMISS"]["poor_data"] == 0   # 6 of 7 weight present = 86% >= 70%


def test_too_many_missing_primary_rules_flag_poor_data_and_lose_ties_but_not_points(rroot):
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    add(c, "ZPOOR", **good(Drawdown=-0.35, Mom20=None, MACDHist=None, RSI14=None))
    c.close()
    only(rroot, Drawdown_252=1)
    s = snap(rroot, rrun(rroot))
    by = {r["ticker"]: r for r in s["results"]}
    assert by["ZPOOR"]["poor_data"] == 1 and by["ZPOOR"]["score"] == pytest.approx(by["A4"]["score"])   # 4 of 7 = 57% < 70%
    order = [r["ticker"] for r in s["results"]]
    assert order.index("ZPOOR") > order.index("A4")


def test_missing_exclusion_input_still_flags_poor_data_in_ranked(rroot):
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    add(c, "ZATR", **good(Drawdown=-0.35, ATR14=None))
    c.close()
    only(rroot, Drawdown_252=1)
    by = {r["ticker"]: r for r in snap(rroot, rrun(rroot))["results"]}
    assert by["ZATR"]["poor_data"] == 1


def test_a_rank_test_needs_five_values(rroot):
    only(rroot, Drawdown_252=1)
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    c.execute("UPDATE tickers SET excluded=1 WHERE ticker IN ('A5','A6','A7','A8','CRASH')")
    c.commit()
    c.close()
    s = snap(rroot, rrun(rroot))
    assert s["scored"] == 4 and all(v["Drawdown_252"][1] is None for v in s["tests"].values())
    assert all(v["_secondary"][0] is None for v in s["tests"].values())
    assert all(r["poor_data"] == 1 for r in s["results"])        # an enabled tier with no ranks: flagged, scored on the other tiers


# ---------------------------------------------------------------- as-of date
def test_as_of_uses_only_bars_up_to_that_date_and_records_the_request(rroot):
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    add(c, "LAG.L", D[:-3], **good())
    c.close()
    init(rroot)
    sid = scan.run_scan(rroot / "database" / "datalayer.sqlite", AsOf=D[-3], Note="test")
    s = snap(rroot, sid)
    assert s["as_of_date"] == D[-3] and all(r["bar_date"] == D[-3] or r["ticker"] == "LAG.L" for r in s["results"])
    assert s["note"] == f"as-of requested {D[-3]} | test"
    assert {r["ticker"]: r["bar_date"] for r in s["results"]}["LAG.L"] == D[-4]


def test_as_of_changes_nothing_when_it_is_after_the_newest_bar(rroot):
    init(rroot)
    a = snap(rroot, scan.run_scan(rroot / "database" / "datalayer.sqlite"))
    b = snap(rroot, scan.run_scan(rroot / "database" / "datalayer.sqlite", AsOf="2099-01-01"))
    assert [(r["ticker"], r["score"], r["bar_date"]) for r in a["results"]] == [(r["ticker"], r["score"], r["bar_date"]) for r in b["results"]]


def test_bad_as_of_is_a_clear_error_and_writes_nothing(rroot):
    init(rroot)
    with pytest.raises(scan.ScanError, match="--as-of"):
        scan.run_scan(rroot / "database" / "datalayer.sqlite", AsOf="15/10/2026")
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    assert c.execute("SELECT COUNT(*) FROM scan_snapshots").fetchone()[0] == 0
    c.close()
    with pytest.raises(SystemExit) as exc:
        scan.main(["--root", str(rroot), "--run", "--as-of", "nonsense"])
    assert exc.value.code == 2


def test_ranked_run_with_as_of_reads_history_up_to_that_date(rroot):
    only(rroot, Drawdown_252=1)
    s = snap(rroot, rrun(rroot, AsOf=D[-5]))
    assert s["as_of_date"] == D[-5] and s["scored"] == 9                     # the crash value sits on the newest bar only: not visible yet
    assert all(r["poor_data"] == 1 for r in s["results"])                    # the indicators of that date are blank in this fixture
    assert "CRASH" not in dict(s["skipped_rows"])


# ---------------------------------------------------------------- new version (clone), listing, storage rules
def test_clone_saves_a_new_version_with_backup_and_old_versions_stay(rroot):
    init(rroot)
    assert scan.main(["--root", str(rroot), "--clone", "--set", sr.SET_NAME, "--weight", "Drawdown_252=2,ae1_runs_z=0",
                      "--tier", "M1_Selling_Exhaustion=speculative", "--direction", "Range_Pos_252=higher", "--share", "primary=0.5"]) == 0
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    v1, v2 = dl_params.load_set(c, sr.SET_NAME, 1), dl_params.load_set(c, sr.SET_NAME, 2)
    c.close()
    assert v1.get_float("rt_drawdown_252_weight") == 1.0 and v2.get_float("rt_drawdown_252_weight") == 2.0
    assert v2.get_float("rt_ae1_runs_z_weight") == 0.0 and v2.get_float("share_primary") == 0.5
    assert v2.get_text("rt_m1_selling_exhaustion_tier") == "speculative" and v2.get_text("rt_range_pos_252_direction") == "higher"
    assert len(list((rroot / "backups").glob("datalayer_backup_*.sqlite"))) >= 1     # backup names have one-second resolution, so init and clone may share a file


@pytest.mark.parametrize("args", [["--weight", "No_Such_Test=1"], ["--weight", "Drawdown_252=abc"], ["--weight", "Drawdown_252=500"],
                                  ["--tier", "Drawdown_252=primary"],
                                  ["--direction", "Drawdown_252=up"], ["--share", "tertiary=0.1"], ["--share", "primary=2"], []])
def test_clone_refuses_bad_input_and_leaves_no_new_version(rroot, args):
    init(rroot)
    with pytest.raises(SystemExit) as exc:
        scan.main(["--root", str(rroot), "--clone", "--set", sr.SET_NAME, *args])
    assert exc.value.code == 2
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    assert c.execute("SELECT COUNT(*) FROM parameter_sets WHERE name=? AND status='saved'", (sr.SET_NAME,)).fetchone()[0] == 1
    c.close()


def test_the_removed_profiles_are_refused(rroot, capsys):
    init(rroot)
    for old in ("recovery", "recovery_ranked"):
        with pytest.raises(SystemExit) as exc:
            scan.main(["--root", str(rroot), "--clone", "--set", old, "--weight", "Drawdown_252=1"])
        assert exc.value.code == 2
        with pytest.raises(SystemExit) as exc:
            scan.main(["--root", str(rroot), "--run", "--set", old])
        assert exc.value.code == 2


def test_tests_listing_shows_every_scored_test_and_weights(rroot, capsys):
    init(rroot)
    assert scan.main(["--root", str(rroot), "--tests"]) == 0
    out = capsys.readouterr().out
    assert all(t["ID"] in out for t in sr.SCORED) and "99 scored tests (82 reward, 17 former penalty)" in out and "Weights from recovery_score v1" in out


def test_tests_listing_works_without_a_database(tmp_path, capsys):
    assert scan.main(["--root", str(tmp_path), "--tests"]) == 0
    assert "99 scored tests" in capsys.readouterr().out


def test_test_values_are_immutable_and_pinned_snapshots_keep_them(rroot):
    only(rroot, Drawdown_252=1)
    sid = rrun(rroot)
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        c.execute("UPDATE scan_test_values SET value=0 WHERE snapshot_id=?", (sid,))
    c.execute("UPDATE scan_snapshots SET pinned=1 WHERE id=?", (sid,))
    with pytest.raises(sqlite3.DatabaseError, match="pinned"):
        c.execute("DELETE FROM scan_test_values WHERE snapshot_id=?", (sid,))
    c.close()


def test_prune_removes_the_test_values_of_deleted_snapshots(rroot):
    import ut_scan
    only(rroot, Drawdown_252=1)
    sid = rrun(rroot)
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    out = ut_scan.prune_apply(c, 0, rroot / "backups", Today=pd.Timestamp("2099-01-01").date(), Log=lambda _: None)
    assert out["deleted"] == 1
    assert c.execute("SELECT COUNT(*) FROM scan_test_values WHERE snapshot_id=?", (sid,)).fetchone()[0] == 0
    c.close()


def test_report_shows_the_ranked_columns(rroot, capsys):
    only(rroot, Drawdown_252=1)
    assert scan.main(["--root", str(rroot), "--run", "--set", sr.SET_NAME, "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "Ranked scoring: 1 rank tests enabled" in out and "prim" in out and "netpot" in out and " A4 " in out


# ---------------------------------------------------------------- the old-style table
def test_build_table_gives_the_old_column_names_and_all_tests_run(rroot):
    only(rroot)
    ro = scan_data.open_readonly(rroot / "database" / "datalayer.sqlite")
    try:
        t = sv.build_table(ro, "A1", "9999-12-31", 0.0126)
        assert sv.build_table(ro, "NOPE", "9999-12-31", 0.0) is None
        early = sv.build_table(ro, "A1", D[-3] + "T99", 0.0126)
    finally:
        ro.close()
    assert list(t.index) == sorted(t.index) and len(t) == 15 and len(early) == 13
    assert {"Open", "High", "Low", "Close", "Volume", "Drawdown", "Mom_20", "Vol_60", "Bench_Ret_1", "Trade_Cost"} <= set(t.columns)
    assert t["Trade_Cost"].iloc[-1] == 0.0126 and t["Drawdown"].iloc[-1] == -0.25 and t["Close"].dtype == float
    out = sv.run_tests(t, ALL_IDS)
    assert set(out) == set(ALL_IDS) and out["Drawdown_252"] == pytest.approx(0.25)


# ---------------------------------------------------------------- engine version
def test_every_snapshot_stores_the_engine_version_and_the_report_shows_it(rroot, capsys):
    init(rroot)
    s = snap(rroot, scan.run_scan(rroot / "database" / "datalayer.sqlite"))
    assert s["scan_version"] == scan.SCAN_VERSION == "4.0"
    assert scan.main(["--root", str(rroot), "--view", str(s["id"]), "--full", "--top", "1"]) == 0
    assert "engine 4.0" in capsys.readouterr().out
    assert scan.main(["--root", str(rroot), "--list"]) == 0
    assert "engine 4.0" in capsys.readouterr().out


def test_engine_version_cannot_be_changed_after_the_fact(rroot):
    init(rroot)
    sid = scan.run_scan(rroot / "database" / "datalayer.sqlite")
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        c.execute("UPDATE scan_snapshots SET scan_version='9' WHERE id=?", (sid,))
    c.close()


def test_init_adds_the_version_column_to_an_old_scan_table_and_keeps_old_snapshots(rroot):
    init(rroot)
    sid = scan.run_scan(rroot / "database" / "datalayer.sqlite")
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    c.execute("DROP TRIGGER tr_scan_snap_update")                       # simulate the Batch 1 table: no version column
    c.execute("ALTER TABLE scan_snapshots DROP COLUMN scan_version")
    c.execute("DELETE FROM schema_migrations WHERE id=?", (ss.VERSION_MIGRATION_ID,))
    c.commit()
    assert not ss.ready(c)
    c.close()
    with pytest.raises(scan.ScanError, match="--init"):
        scan.run_scan(rroot / "database" / "datalayer.sqlite")
    init(rroot)
    s = snap(rroot, sid)
    assert s["scan_version"] == "" and s["scored"] == 9                 # the old snapshot is kept, its engine version is unknown
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        c.execute("UPDATE scan_snapshots SET scan_version='9' WHERE id=?", (sid,))
    c.close()
    assert snap(rroot, scan.run_scan(rroot / "database" / "datalayer.sqlite"))["scan_version"] == "4.0"


# ---------------------------------------------------------------- manual tidy-up: --list, --delete, --keep-newest (approved 25 Dec 2026)
def test_list_shows_every_snapshot_and_is_read_only(root, capsys):
    three_snapshots(root)
    b0 = n_backups(root)
    before = (root / "database" / "datalayer.sqlite").stat().st_mtime_ns
    assert ut(root, "--list") == 0
    out = capsys.readouterr().out
    assert "Scan snapshots: 3" in out and "pinned" not in out.split("Scan snapshots: 3", 1)[1].split("\n", 2)[2]
    assert (root / "database" / "datalayer.sqlite").stat().st_mtime_ns == before
    assert n_backups(root) == b0


def test_list_with_no_snapshots_and_without_tables(root, capsys):
    init(root)
    assert ut(root, "--list") == 0
    assert "Scan snapshots: 0" in capsys.readouterr().out


def test_list_marks_pinned(root, capsys):
    three_snapshots(root)
    b0 = n_backups(root)
    assert ut(root, "--pin", "2") == 0
    capsys.readouterr()
    ut(root, "--list")
    lines = [l for l in capsys.readouterr().out.split("\n") if l.strip().startswith("2 ")]
    assert lines and lines[0].rstrip().endswith("pinned")


def test_delete_named_snapshot_asks_backs_up_and_removes_all_its_rows(root):
    three_snapshots(root)
    b0 = n_backups(root)
    assert ut(root, "--delete", "1", "3", ans="yes") == 0
    assert ids(root) == [2] and n_backups(root) >= max(b0, 1)
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    for t in ("scan_results", "scan_skipped", "scan_info", "scan_test_values"):
        assert c.execute(f"SELECT COUNT(*) FROM {t} WHERE snapshot_id IN (1,3)").fetchone()[0] == 0
    c.close()


@pytest.mark.parametrize("answer", [None, "no", "y", ""])
def test_delete_without_a_yes_deletes_nothing(root, answer):
    three_snapshots(root)
    b0 = n_backups(root)
    assert ut(root, "--delete", "1", ans=answer) == 0
    assert ids(root) == [1, 2, 3] and n_backups(root) == b0


def test_delete_refuses_pinned_or_unknown_and_deletes_nothing(root, capsys):
    three_snapshots(root)
    b0 = n_backups(root)
    ut(root, "--pin", "2")
    with pytest.raises(SystemExit) as exc:
        ut(root, "--delete", "1", "2", ans="yes")
    assert exc.value.code == 2
    assert "pinned" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        ut(root, "--delete", "1", "99", ans="yes")
    assert exc.value.code == 2
    assert ids(root) == [1, 2, 3] and n_backups(root) == b0


def test_delete_dry_run_and_yes_flag(root):
    three_snapshots(root)
    b0 = n_backups(root)
    assert ut(root, "--delete", "1", "--dry-run", ans="yes") == 0
    assert ids(root) == [1, 2, 3] and n_backups(root) == b0
    assert ut(root, "--delete", "1", "--yes") == 0
    assert ids(root) == [2, 3] and n_backups(root) >= max(b0, 1)


def test_keep_newest_keeps_n_unpinned_and_all_pinned(root, capsys):
    init(root)
    for _ in range(5):
        run(root)
    b0 = n_backups(root)
    ut(root, "--pin", "1")
    assert ut(root, "--keep-newest", "2", ans="yes") == 0
    assert ids(root) == [1, 4, 5] and n_backups(root) >= max(b0, 1)


def test_keep_newest_default_is_30_and_nothing_to_delete_makes_no_backup(root, capsys):
    three_snapshots(root)
    b0 = n_backups(root)
    assert ut(root, "--keep-newest", ans="yes") == 0
    assert "Nothing to delete" in capsys.readouterr().out
    assert ids(root) == [1, 2, 3] and n_backups(root) == b0


def test_keep_newest_dry_run_cancel_and_bad_number(root, capsys):
    three_snapshots(root)
    b0 = n_backups(root)
    assert ut(root, "--keep-newest", "1", "--dry-run") == 0
    assert ut(root, "--keep-newest", "1", ans="no") == 0
    assert ids(root) == [1, 2, 3] and n_backups(root) == b0
    with pytest.raises(SystemExit) as exc:
        ut(root, "--keep-newest", "0", ans="yes")
    assert exc.value.code == 2


def test_tidy_up_flags_cannot_be_combined(root):
    three_snapshots(root)
    b0 = n_backups(root)
    with pytest.raises(SystemExit) as exc:
        ut(root, "--list", "--delete", "1")
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut(root, "--delete", "1", "--keep-newest", "2")
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut(root, "--delete", "1", "--try", "RSI14<30")
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut(root, "--delete", "1", "--older-than", "90d")
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut(root, "--list", "--yes")
    assert exc.value.code == 2
    assert ids(root) == [1, 2, 3]


# ---------------------------------------------------------------- flagged block (Questions 1, 2, 10, 25 Dec 2026): crash / volatile / no drawdown
def test_volatile_and_no_drawdown_are_flagged_too_and_ranked_in_block_two(rroot):
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    add(c, "VOLAT", **good(Drawdown=-0.3, ATR14=1000.0))
    add(c, "NODD", **good(Drawdown=None))
    c.close()
    only(rroot, Drawdown_252=1)
    s = snap(rroot, rrun(rroot))
    by = {r["ticker"]: r for r in s["results"]}
    assert by["VOLAT"]["flags"] == "VOLATILE" and by["CRASH"]["flags"] == "CRASH" and by["NODD"]["flags"] == "NO_DRAWDOWN"
    assert by["NODD"]["poor_data"] == 1
    assert not any(k in dict(s["skipped_rows"]) for k in ("VOLAT", "CRASH", "NODD"))
    order = [r["ticker"] for r in s["results"]]
    clean = [T for T in order if not by[T]["flags"]]
    assert order[:len(clean)] == clean and set(order[len(clean):]) == {"VOLAT", "CRASH", "NODD"}
    assert [by[T]["rank"] for T in order] == list(range(1, len(order) + 1))


def test_flagged_names_do_not_move_the_clean_pool(rroot):
    only(rroot, Drawdown_252=1)
    with_flagged = snap(rroot, rrun(rroot))
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    c.execute("UPDATE tickers SET excluded=1 WHERE ticker='CRASH'")
    c.commit()
    c.close()
    without = snap(rroot, rrun(rroot))
    a = {r["ticker"]: r["score"] for r in with_flagged["results"] if not r["flags"]}
    b = {r["ticker"]: r["score"] for r in without["results"]}
    assert a == b and len(a) == 8
    pct = {T: v["Drawdown_252"][1] for T, v in with_flagged["tests"].items()}
    assert pct["CRASH"] == pytest.approx(1.0) and pct["A4"] == pytest.approx(1.0) and pct["A6"] == pytest.approx(0.0)  # outsider clipped to the pool's scale


def test_outsider_percentile_is_placed_on_the_pool_scale():
    pool = {f"T{i}": {"X": float(i)} for i in range(1, 6)}
    out = scan.percentiles(pool, [("X", 1, "primary", 1)], {"LOW": {"X": 0.0}, "MID": {"X": 3.0}, "HIGH": {"X": 9.0}, "NAN": {"X": float("nan")}})
    assert out["LOW"]["X"] == 0.0 and out["HIGH"]["X"] == 1.0 and out["MID"]["X"] == pytest.approx(0.5)
    assert "X" not in out["NAN"] and out["T1"]["X"] == 0.0 and out["T5"]["X"] == 1.0


def test_no_price_move_is_flagged_in_ranked_and_does_not_move_the_clean_pool(rroot):
    only(rroot, Drawdown_252=1)
    before = snap(rroot, rrun(rroot))
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    add(c, "MOVE", **good(Ret1=0.0))
    add(c, "MIX", **good(Drawdown=-0.6, Ret1=0.0))
    c.close()
    after = snap(rroot, rrun(rroot))
    by = {r["ticker"]: r for r in after["results"]}
    assert by["MOVE"]["flags"] == "NO_MOVE" and by["MIX"]["flags"] == "CRASH,NO_MOVE"
    assert not any(k in dict(after["skipped_rows"]) for k in ("MOVE", "MIX"))
    order = [r["ticker"] for r in after["results"]]
    clean = [T for T in order if not by[T]["flags"]]
    assert order[:len(clean)] == clean and {"MOVE", "MIX"} <= set(order[len(clean):])
    a = {r["ticker"]: r["score"] for r in before["results"] if not r["flags"]}
    assert a == {T: by[T]["score"] for T in clean}
    assert scan.sr.FLAG_TEXT["NO_MOVE"] == "[No Move]"


def _count(root, table="scan_snapshots"):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    try:
        return c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        c.close()


def test_identical_run_is_not_stored_again_unless_forced(rroot):
    init(rroot)
    db, log = rroot / "database" / "datalayer.sqlite", []
    a = scan.run_scan(db, Log=log.append)
    b = scan.run_scan(db, Note="another note", Log=log.append)      # the note and the creation time do not count
    assert b == a and _count(rroot) == 1 and any("Identical to snapshot %d" % a in x for x in log)
    c = scan.run_scan(db, Force=True, Log=log.append)
    assert c == a + 1 and _count(rroot) == 2


def test_identical_ranked_run_is_not_stored_again_and_pinning_does_not_matter(rroot):
    init(rroot)
    db = rroot / "database" / "datalayer.sqlite"
    a = scan.run_scan(db, sr.SET_NAME, None, Log=lambda _: None)
    rows = _count(rroot, "scan_test_values")
    c = sqlite3.connect(db)
    c.execute("UPDATE scan_snapshots SET pinned=1 WHERE id=?", (a,))
    c.commit()
    c.close()
    b = scan.run_scan(db, sr.SET_NAME, None, Log=lambda _: None)
    assert b == a and _count(rroot) == 1 and _count(rroot, "scan_test_values") == rows and rows > 0


def test_a_changed_run_is_stored_and_the_comparison_is_with_the_newest_snapshot_only(rroot):
    init(rroot)
    db = rroot / "database" / "datalayer.sqlite"
    quiet = lambda _: None
    a = scan.run_scan(db, Log=quiet)
    b = scan.run_scan(db, Exclude=["A4"], Log=quiet)               # another exclude list
    assert b == a + 1
    c = scan.run_scan(db, Log=quiet)                               # back to the first state: differs from the NEWEST snapshot, so it is stored
    assert c == b + 1 and scan.run_scan(db, Log=quiet) == c and _count(rroot) == 3
    w = dl_db.connect(db)
    add(w, "NEWCO", **good())
    w.close()
    assert scan.run_scan(db, Log=quiet) == c + 1                    # new data


def test_force_flag_on_the_command_line(rroot, capsys):
    init(rroot)
    db = rroot / "database" / "datalayer.sqlite"
    quiet = lambda _: None
    a = scan.run_scan(db, Log=quiet)
    assert scan.run_scan(db, sr.SET_NAME, None, Log=quiet) == a
    assert scan.main(["--root", str(rroot), "--run", "--top", "3"]) == 0
    assert "nothing stored" in capsys.readouterr().out and _count(rroot) == 1
    assert scan.main(["--root", str(rroot), "--run", "--top", "3", "--force"]) == 0
    assert "nothing stored" not in capsys.readouterr().out and _count(rroot) == 2


def test_fingerprint_treats_nan_none_and_negative_zero_alike():
    base = dict(ticker="X", rank=1, score=1.0, poor=False, category="c", bar_date="d", close=1.0, rules={"a": 1}, flags="")
    one = ss._digest([base], [("Y", "why")], [("X", "I", -0.0)], [("X", "T", float("nan"), -0.0)])
    two = ss._digest([dict(base, poor=0)], [("Y", "why")], [("X", "I", 0.0)], [("X", "T", None, 0.0)])
    assert one == two
    assert one != ss._digest([dict(base, score=1.5)], [("Y", "why")], [("X", "I", 0.0)], [("X", "T", None, 0.0)])


def test_flags_column_is_added_to_an_existing_database_and_old_rows_have_none(rroot):
    init(rroot)
    sid = scan.run_scan(rroot / "database" / "datalayer.sqlite")
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    c.execute("ALTER TABLE scan_results DROP COLUMN flags")
    c.execute("DELETE FROM schema_migrations WHERE id='d2_scan_flags_v1'")
    c.commit()
    c.close()
    assert scan.main(["--root", str(rroot), "--init"]) == 0
    s = snap(rroot, sid)
    assert all(r["flags"] == "" for r in s["results"])
    c = sqlite3.connect(rroot / "database" / "datalayer.sqlite")
    assert c.execute("SELECT COUNT(*) FROM schema_migrations WHERE id='d2_scan_flags_v1'").fetchone()[0] == 1
    c.close()


def test_report_prints_a_flagged_block_with_flag_names(rroot):
    c = dl_db.connect(rroot / "database" / "datalayer.sqlite")
    add(c, "NODD", **good(Drawdown=None))
    c.close()
    only(rroot, Drawdown_252=1)
    lines = []
    scan.format_report(snap(rroot, rrun(rroot)), 30, Out=lines.append)
    text = "\n".join(lines)
    assert "Top 8 of 8:" in text and "Flagged block - top 2 of 2" in text
    assert "[Crash]" in text and "[No Drawdown]" in text and "2 flagged" in text
    assert text.index("Top 8 of 8:") < text.index("Flagged block") < text.index("CRASH", text.index("Flagged block"))


# ---------------------------------------------------------------- ut_scan.py --compare (read-only)
def test_compare_reports_added_changed_and_skipped_and_writes_nothing(rroot, capsys):
    init(rroot)
    db = rroot / "database" / "datalayer.sqlite"
    quiet = lambda _: None
    a = scan.run_scan(db, sr.SET_NAME, None, Log=quiet)
    w = dl_db.connect(db)
    add(w, "NEWCO", **good())
    w.close()
    b = scan.run_scan(db, sr.SET_NAME, None, Log=quiet)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    capsys.readouterr()
    assert ut_scan.main(["--db", str(db), "--compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "only in new: 1 ['NEWCO']" in out and "only in old: 0" in out and "skipped changes" in out and "top 30" in out
    assert ut_scan.main(["--db", str(db), "--compare", str(a), str(a)]) == 0
    out = capsys.readouterr().out
    assert "changed (score, rank, flags, bar date or close): 0" in out and "top 30 identical" in out
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_compare_refusals(rroot, capsys):
    init(rroot)
    db = rroot / "database" / "datalayer.sqlite"
    a = scan.run_scan(db, sr.SET_NAME, None, Log=lambda _: None)
    with pytest.raises(SystemExit) as exc:
        ut_scan.main(["--db", str(db), "--compare", str(a), "99"])
    assert exc.value.code == 2
    assert "no snapshot 99" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        ut_scan.main(["--db", str(db), "--compare", str(a), str(a), "--list"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut_scan.main(["--db", str(db), "--compare", str(a), str(a), "--yes"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut_scan.main(["--db", str(db), "--top", "5", "--list"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        ut_scan.main(["--db", str(db), "--compare", str(a), str(a), "--top", "-1"])
    assert exc.value.code == 2
