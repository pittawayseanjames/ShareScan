"""Step 7 tests: parameter storage, strict typed values, immutable saved sets, loader, migration, dl_calc wiring.
Offline, disposable SQLite databases only."""
import dataclasses
import math
import sqlite3
import tempfile
from pathlib import Path

import pytest

import dl_calc
import dl_db
import dl_migrate as mg
import dl_params as dp
from test_incremental import assert_matches_full, db as calc_db, settle  # noqa: F401  (calc_db is a fixture)


@pytest.fixture
def pdb():
    with tempfile.TemporaryDirectory() as p:
        c = dl_db.connect(Path(p) / "t.sqlite")
        mg.migrate(c, Log=lambda _: None)
        yield c
        c.close()


def rows(c, sql, *a):
    return [tuple(r) for r in c.execute(sql, a)]


def pset(c, name, version):
    return c.execute("SELECT id, status, is_default FROM parameter_sets WHERE name=? AND version=?", (name, version)).fetchone()


# ---------------------------------------------------------------- migration
def test_migration_saves_v1_and_makes_v2_the_default(pdb):
    assert tuple(pset(pdb, "default", 1))[1:] == ("saved", 0)
    assert tuple(pset(pdb, "default", 2))[1:] == ("saved", 1)
    assert rows(pdb, "SELECT COUNT(*) FROM parameter_sets WHERE is_default=1") == [(1,)]
    v1 = {r[0]: r[1:] for r in pdb.execute("SELECT name, value, value_type, category, min_value, max_value FROM scan_parameters WHERE set_id=?", (pset(pdb, "default", 1)[0],))}
    v2 = {r[0]: r[1:] for r in pdb.execute("SELECT name, value, value_type, category, min_value, max_value FROM scan_parameters WHERE set_id=?", (pset(pdb, "default", 2)[0],))}
    assert len(v1) == 14 and len(v2) == 14 + len(dp.V2_EXTRA)
    assert all(v2[k] == v for k, v in v1.items())
    assert v1["sma_short_window"] == ("50", "int", "window", 1.0, 1000.0)
    assert v1["benchmark_category"] == ("Benchmark", "text", "setting", None, None)
    assert v2["bb_k"][:2] == ("2.0", "float")
    assert dl_calc.parameter_set_label(pdb) == "default v2"


def test_migration_twice_changes_nothing(pdb):
    before = rows(pdb, "SELECT * FROM scan_parameters ORDER BY 1,2") + rows(pdb, "SELECT * FROM parameter_sets ORDER BY 1")
    out = mg.migrate(pdb, Log=lambda _: None)
    assert out["step7"] == {"columns_added": [], "applied": False, "v2_created": False, "v2_default": False}
    assert rows(pdb, "SELECT * FROM scan_parameters ORDER BY 1,2") + rows(pdb, "SELECT * FROM parameter_sets ORDER BY 1") == before
    assert rows(pdb, "SELECT COUNT(*) FROM schema_migrations WHERE id=?", dp.STEP7_ID) == [(1,)]


def test_database_migrated_at_step_2_upgrades(monkeypatch):
    with tempfile.TemporaryDirectory() as p:
        c = dl_db.connect(Path(p) / "t.sqlite")
        monkeypatch.setattr(dp, "migrate_step7", lambda conn: {})
        mg.migrate(c, Log=lambda _: None)
        monkeypatch.undo()
        assert not dp.step7_ready(c) and dl_calc.parameter_set_label(c) == "default v1"
        assert dp.load_default(c) is None and dl_calc.active_params(c) == dl_calc.FREE_DEFAULTS
        out = mg.migrate(c, Log=lambda _: None)
        assert out["parameters_seeded"] == 0 and out["step7"]["applied"] and out["step7"]["v2_default"]
        assert dl_calc.parameter_set_label(c) == "default v2" and len(dp.load_set(c, "default", 1)) == 14
        c.close()


def test_step7_failure_rolls_back_and_can_be_repeated(monkeypatch):
    with tempfile.TemporaryDirectory() as p:
        c = dl_db.connect(Path(p) / "t.sqlite")
        monkeypatch.setattr(dp, "define_param", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError):
            mg.migrate(c, Log=lambda _: None)
        assert not c.in_transaction and "parameter_sets" not in mg.table_names(c)
        monkeypatch.undo()
        assert mg.migrate(c, Log=lambda _: None)["step7"]["v2_default"]
        c.close()


def test_existing_other_default_is_kept(monkeypatch):
    with tempfile.TemporaryDirectory() as p:
        c = dl_db.connect(Path(p) / "t.sqlite")
        monkeypatch.setattr(dp, "migrate_step7", lambda conn: {})
        mg.migrate(c, Log=lambda _: None)
        monkeypatch.undo()
        c.execute("INSERT INTO parameter_sets (name, version, is_default, created_utc) VALUES ('mine', 1, 1, 'x')")
        c.execute("UPDATE parameter_sets SET is_default=0 WHERE name='default'")
        c.execute("INSERT INTO scan_parameters (set_id, name, value, value_type) SELECT id, 'x', '1', 'int' FROM parameter_sets WHERE name='mine'")
        c.commit()
        out = mg.migrate(c, Log=lambda _: None)["step7"]
        assert out["v2_created"] and not out["v2_default"]
        assert dp.load_set(c).label == "mine v1"
        c.close()


# ---------------------------------------------------------------- strict values
@pytest.mark.parametrize("typ,text,want", [
    ("int", "14", 14), ("int", "-3", -3), ("int", "0", 0),
    ("float", "2.0", 2.0), ("float", "1e-05", 1e-05), ("float", "3", 3.0), ("float", "-0.5", -0.5),
    ("bool", "true", True), ("bool", "false", False), ("text", "Benchmark", "Benchmark"),
    ("choice", "higher_better", "higher_better")])
def test_parse_accepts(typ, text, want):
    assert dp.parse_value(typ, text, "higher_better,lower_better") == want


@pytest.mark.parametrize("typ,text", [
    ("int", "5.0"), ("int", "05"), ("int", "+5"), ("int", "-0"), ("int", " 5"), ("int", "5\n"), ("int", ""), ("int", "abc"),
    ("int", "9" * 30), ("float", "nan"), ("float", "inf"), ("float", "-inf"), ("float", "1e999"), ("float", ".5"), ("float", "1,5"),
    ("bool", "True"), ("bool", "1"), ("bool", "yes"), ("text", " x"), ("text", ""), ("choice", "sideways")])
def test_parse_rejects(typ, text):
    with pytest.raises(dp.ParameterError):
        dp.parse_value(typ, text, "higher_better,lower_better")


def test_parse_range_and_format():
    with pytest.raises(dp.ParameterError):
        dp.parse_value("int", "0", Min=1)
    with pytest.raises(dp.ParameterError):
        dp.parse_value("float", "11", Max=10)
    assert dp.format_value("int", 14) == "14" and dp.format_value("float", 2) == "2.0" and dp.format_value("float", 1.5) == "1.5"
    assert dp.format_value("bool", True) == "true" and dp.format_value("text", "abc") == "abc"
    for typ, v in [("int", True), ("int", 5.0), ("int", "5"), ("float", True), ("float", math.nan), ("float", math.inf),
                   ("bool", 1), ("text", 5), ("nope", 1)]:
        with pytest.raises(dp.ParameterError):
            dp.format_value(typ, v)


# ---------------------------------------------------------------- loader
def test_loader_default_and_by_name(pdb):
    ps = dp.load_set(pdb)
    assert (ps.name, ps.version, ps.status, ps.is_default, ps.label) == ("default", 2, "saved", True, "default v2")
    assert ps.get_int("sma_short_window") == 50 and ps.get_float("bb_k") == 2.0 and ps.get_text("benchmark_category") == "Benchmark"
    assert dp.load_set(pdb, "default").version == 2 and dp.load_set(pdb, "default", 1).version == 1
    assert "bb_k" in ps and "bb_k" not in dp.load_set(pdb, "default", 1) and len(dp.load_set(pdb, "default", 1)) == 14
    assert set(ps.names("window")) >= {"sma_short_window", "rsi_period"} and "bb_k" not in ps.names("window")


def test_loader_is_immutable_and_strict_about_names_and_types(pdb):
    ps = dp.load_set(pdb)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ps.name = "x"
    with pytest.raises(TypeError):
        ps.values["atr_period"] = 99
    for call in (lambda: ps.get("nope"), lambda: ps.get_int("benchmark_category"), lambda: ps.get_text("atr_period"),
                 lambda: ps.get_bool("atr_period"), lambda: ps.get_float("atr_period")):
        with pytest.raises(dp.ParameterError):
            call()
    assert ps.get_int("atr_period") == 14


def test_loader_drafts_and_missing(pdb):
    sid = dp.create_draft(pdb, "trial")
    dp.define_param(pdb, sid, "test_x_weight", 1.5, "float", "weight", 0, 10)
    with pytest.raises(dp.ParameterError):
        dp.load_set(pdb, "trial")
    with pytest.raises(dp.ParameterError):
        dp.load_set(pdb, "trial", 1)
    assert dp.load_set(pdb, "trial", 1, AllowDraft=True).get_float("test_x_weight") == 1.5
    assert dp.load_set(pdb, "trial", AllowDraft=True).status == "draft"
    for args in (("nope",), ("nope", 1), (None, 2)):
        with pytest.raises(dp.ParameterError):
            dp.load_set(pdb, *args)
    dp.save_set(pdb, sid)
    assert dp.load_set(pdb, "trial").label == "trial v1"


def test_latest_saved_version_by_name_ignores_newer_draft(pdb):
    s2 = dp.create_draft(pdb, "t", CopyFrom=("default", 2))
    dp.save_set(pdb, s2)
    dp.create_draft(pdb, "t", CopyFrom=("t", 1))
    assert dp.load_set(pdb, "t").version == 1 and dp.load_set(pdb, "t", AllowDraft=True).version == 2


def test_load_without_step7_tables():
    with tempfile.TemporaryDirectory() as p:
        c = dl_db.connect(Path(p) / "t.sqlite")
        assert dp.load_default(c) is None
        with pytest.raises(dp.ParameterError):
            dp.load_set(c)
        c.close()


def test_corrupt_stored_value_is_reported(pdb):
    sid = dp.create_draft(pdb, "t")
    dp.define_param(pdb, sid, "a", 5, "int", "window", 1, 10)
    dp.save_set(pdb, sid)
    pdb.execute("DROP TRIGGER tr_params_update")
    pdb.execute("UPDATE scan_parameters SET value='5.0' WHERE set_id=?", (sid,))
    pdb.commit()
    with pytest.raises(dp.ParameterError, match="stored value of a is invalid"):
        dp.load_set(pdb, "t", 1)


# ---------------------------------------------------------------- draft -> saved -> new version
def test_new_version_workflow(pdb):
    sid = dp.create_draft(pdb, "default", CopyFrom=("default", 2), Description="longer ATR")
    assert pset(pdb, "default", 3)[0] == sid
    dp.set_value(pdb, sid, "days_per_year", 260)
    dp.define_param(pdb, sid, "test_x_weight", 1, "float", "weight", 0, 10)
    dp.define_param(pdb, sid, "test_x_direction", "higher_better", "choice", "direction", Allowed=["higher_better", "lower_better"])
    dp.define_param(pdb, sid, "test_x_penalty", 0.25, "float", "penalty", 0, 1)
    dp.define_param(pdb, sid, "test_x_flag", True, "bool", "threshold")
    dp.remove_param(pdb, sid, "test_x_flag")
    assert dp.load_set(pdb, "default", 3, AllowDraft=True).get_float("test_x_weight") == 1.0
    dp.save_set(pdb, sid)
    assert dp.load_set(pdb, "default").version == 3 and dp.load_set(pdb, "default").is_default is False
    assert dp.load_set(pdb).version == 2
    dp.set_default(pdb, "default", 3)
    ps = dp.load_set(pdb)
    assert ps.version == 3 and ps.get_int("days_per_year") == 260 and ps.get_text("test_x_direction") == "higher_better"
    assert rows(pdb, "SELECT COUNT(*) FROM parameter_sets WHERE is_default=1") == [(1,)]
    assert dp.load_set(pdb, "default", 2).get_int("days_per_year") == 252      # old version untouched
    assert dl_calc.parameter_set_label(pdb) == "default v3"


def test_python_refuses_bad_changes(pdb):
    sid = dp.create_draft(pdb, "t", CopyFrom=("default", 1))
    saved = pset(pdb, "default", 1)[0]
    bad = [
        lambda: dp.set_value(pdb, sid, "atr_period", 0),                       # below min
        lambda: dp.set_value(pdb, sid, "atr_period", 14.0),                    # float for int
        lambda: dp.set_value(pdb, sid, "nope", 1),
        lambda: dp.set_value(pdb, saved, "atr_period", 15),                    # saved set
        lambda: dp.define_param(pdb, sid, "atr_period", 1, "int", "window"),   # exists
        lambda: dp.define_param(pdb, sid, "Bad Name", 1, "int", "window"),
        lambda: dp.define_param(pdb, sid, "w1", 1, "int", "colour"),
        lambda: dp.define_param(pdb, sid, "w2", "x", "choice", "direction"),   # no allowed list
        lambda: dp.define_param(pdb, sid, "w3", 1, "int", "weight", Allowed=["a"]),
        lambda: dp.define_param(pdb, sid, "w4", "a", "text", "weight", Min=1),
        lambda: dp.define_param(pdb, sid, "w5", 5, "int", "weight", Min=9, Max=1),
        lambda: dp.define_param(pdb, saved, "w6", 1, "int", "weight"),
        lambda: dp.remove_param(pdb, saved, "atr_period"),
        lambda: dp.remove_param(pdb, sid, "nope"),
        lambda: dp.save_set(pdb, saved),
        lambda: dp.create_draft(pdb, "default", 1),                            # exists
        lambda: dp.create_draft(pdb, " x"),
        lambda: dp.set_default(pdb, "t", 1),                                   # draft
        lambda: dp.set_default(pdb, "nope", 1)]
    for f in bad:
        with pytest.raises(dp.ParameterError):
            f()
    assert not pdb.in_transaction
    assert dp.load_set(pdb, "default", 1).get_int("atr_period") == 14


def test_empty_set_cannot_be_saved(pdb):
    sid = dp.create_draft(pdb, "empty")
    with pytest.raises(dp.ParameterError):
        dp.save_set(pdb, sid)
    with pytest.raises(sqlite3.IntegrityError, match="empty"):
        pdb.execute("UPDATE parameter_sets SET status='saved' WHERE id=?", (sid,))


def test_failed_write_leaves_no_half_set(pdb):
    n = rows(pdb, "SELECT COUNT(*) FROM scan_parameters")[0][0]
    sid = dp.create_draft(pdb, "x", CopyFrom=("default", 1))
    with pytest.raises(dp.ParameterError):
        dp.define_param(pdb, sid, "bad", 99, "int", "window", 1, 10)
    assert rows(pdb, "SELECT COUNT(*) FROM scan_parameters WHERE set_id=?", sid) == [(14,)]
    assert rows(pdb, "SELECT COUNT(*) FROM scan_parameters")[0][0] == n + 14


# ---------------------------------------------------------------- the database enforces it as well
@pytest.mark.parametrize("sql", [
    "UPDATE scan_parameters SET value='99' WHERE set_id={v1} AND name='atr_period'",
    "DELETE FROM scan_parameters WHERE set_id={v1}",
    "INSERT INTO scan_parameters (set_id, name, value, value_type, category) VALUES ({v1}, 'new', '1', 'int', 'window')",
    "UPDATE scan_parameters SET set_id={v1} WHERE name='rsi_period'",
    "UPDATE parameter_sets SET description='x' WHERE id={v1}",
    "UPDATE parameter_sets SET version=9 WHERE id={v1}",
    "UPDATE parameter_sets SET status='draft' WHERE id={v1}",
    "UPDATE parameter_sets SET name='other' WHERE id={v1}",
    "DELETE FROM parameter_sets WHERE id={v1}",
    "INSERT INTO parameter_sets (name, version, created_utc, status) VALUES ('s', 1, 'x', 'saved')",
    "INSERT INTO parameter_sets (name, version, created_utc, is_default) VALUES ('s', 1, 'x', 1)",
    "UPDATE parameter_sets SET is_default=2 WHERE id={v1}"])
def test_triggers_protect_saved_sets(pdb, sql):
    v1 = pset(pdb, "default", 1)[0]
    before = rows(pdb, "SELECT * FROM scan_parameters ORDER BY 1,2") + rows(pdb, "SELECT * FROM parameter_sets ORDER BY 1")
    with pytest.raises(sqlite3.IntegrityError):
        pdb.execute(sql.format(v1=v1))
    pdb.rollback()
    assert rows(pdb, "SELECT * FROM scan_parameters ORDER BY 1,2") + rows(pdb, "SELECT * FROM parameter_sets ORDER BY 1") == before


def test_only_the_default_flag_may_change_on_a_saved_set(pdb):
    v1 = pset(pdb, "default", 1)[0]
    pdb.execute("UPDATE parameter_sets SET is_default=0 WHERE is_default=1")
    pdb.execute("UPDATE parameter_sets SET is_default=1 WHERE id=?", (v1,))
    pdb.commit()
    assert dp.load_set(pdb).version == 1
    with pytest.raises(sqlite3.IntegrityError):         # a second default
        pdb.execute("UPDATE parameter_sets SET is_default=1 WHERE name='default' AND version=2")
    pdb.rollback()


def test_a_draft_cannot_be_the_default(pdb):
    sid = dp.create_draft(pdb, "t", CopyFrom=("default", 1))
    pdb.execute("UPDATE parameter_sets SET is_default=0")
    with pytest.raises(sqlite3.IntegrityError, match="saved set"):
        pdb.execute("UPDATE parameter_sets SET is_default=1 WHERE id=?", (sid,))
    pdb.rollback()


@pytest.mark.parametrize("name,value,typ,cat,lo,hi,allowed", [
    ("a", "5.0", "int", "window", None, None, ""), ("a", "x", "int", "window", None, None, ""),
    ("a", "0", "int", "window", 1, 10, ""), ("a", "11", "int", "window", 1, 10, ""),
    ("a", "nan", "float", "weight", None, None, ""), ("a", "abc", "float", "weight", None, None, ""),
    ("a", "TRUE", "bool", "setting", None, None, ""), ("a", "sideways", "choice", "direction", None, None, "up,down"),
    ("a", "up", "choice", "direction", None, None, ""), ("a", "1", "int", "colour", None, None, ""),
    ("a", "1", "decimal", "window", None, None, ""), ("a", "1", "int", "window", 5, 1, ""), ("a", "", "text", "setting", None, None, "")])
def test_triggers_validate_rows_in_a_draft(pdb, name, value, typ, cat, lo, hi, allowed):
    sid = dp.create_draft(pdb, "t")
    with pytest.raises(sqlite3.IntegrityError):
        pdb.execute("INSERT INTO scan_parameters (set_id, name, value, value_type, category, min_value, max_value, allowed) "
                    "VALUES (?,?,?,?,?,?,?,?)", (sid, name, value, typ, cat, lo, hi, allowed))
    pdb.rollback()


def test_raw_sql_can_fill_a_draft_and_save_it(pdb):
    sid = dp.create_draft(pdb, "raw")
    pdb.execute("INSERT INTO scan_parameters (set_id, name, value, value_type, category, min_value, max_value) VALUES (?,?,?,?,?,?,?)",
                (sid, "p", "3", "int", "window", 1, 5))
    pdb.execute("UPDATE scan_parameters SET value='4' WHERE set_id=?", (sid,))
    pdb.execute("UPDATE parameter_sets SET status='saved' WHERE id=?", (sid,))
    pdb.commit()
    assert dp.load_set(pdb, "raw", 1).get_int("p") == 4


def test_deleting_a_draft_removes_its_parameters(pdb):
    sid = dp.create_draft(pdb, "gone", CopyFrom=("default", 1))
    pdb.execute("DELETE FROM parameter_sets WHERE id=?", (sid,))
    pdb.commit()
    assert rows(pdb, "SELECT COUNT(*) FROM scan_parameters WHERE set_id=?", sid) == [(0,)]


# ---------------------------------------------------------------- dl_calc wiring (B-lite)
def test_default_set_matches_dl_calc_constants(pdb):
    ps = dp.load_set(pdb)
    assert {k: ps.values[k] for k in dl_calc.LOCKED} == dl_calc.LOCKED
    assert {k: ps.values[k] for k in dl_calc.FREE_DEFAULTS} == dl_calc.FREE_DEFAULTS
    assert dl_calc.active_params(pdb) == dl_calc.FREE_DEFAULTS
    assert set(ps.names()) == set(dl_calc.LOCKED) | set(dl_calc.FREE_DEFAULTS)


def make_default(c, **changes):
    sid = dp.create_draft(c, "default", CopyFrom=("default", dp.load_set(c).version))
    for k, v in changes.items():
        dp.set_value(c, sid, k, v)
    dp.save_set(c, sid)
    v = c.execute("SELECT version FROM parameter_sets WHERE id=?", (sid,)).fetchone()[0]
    dp.set_default(c, "default", v)


@pytest.mark.parametrize("change", [{"sma_short_window": 30}, {"atr_period": 10}, {"bb_k": 2.5}, {"macd_signal": 8},
                                    {"range_window": 200}, {"rsi_period": 21}])
def test_a_window_that_does_not_match_the_columns_is_refused(calc_db, change):
    make_default(calc_db, **change)
    with pytest.raises(dp.ParameterMismatch, match=next(iter(change))):
        dl_calc.active_params(calc_db)
    with pytest.raises(dp.ParameterMismatch):
        dl_calc.core_values(calc_db, "AAA")
    with pytest.raises(dp.ParameterMismatch):
        dl_calc.write_from(calc_db, "AAA", "")


def test_refused_set_does_not_crash_the_final_pass_and_leaves_work_dirty(calc_db):
    make_default(calc_db, atr_period=10)
    logs = []
    assert dl_calc.after_download(calc_db, logs.append) is None
    assert any("Indicators failed: ParameterMismatch" in m for m in logs)
    assert rows(calc_db, 'SELECT COUNT(*) FROM bars WHERE interval=\'1d\' AND "SMA50" IS NOT NULL') == [(0,)]


def test_beta_min_periods_above_range_is_refused(calc_db):
    make_default(calc_db, beta_min_periods=300)
    with pytest.raises(dp.ParameterMismatch, match="beta_min_periods"):
        dl_calc.active_params(calc_db)


def test_free_values_come_from_the_default_set(calc_db):
    settle(calc_db)
    old = dl_calc.core_values(calc_db, "AAA")
    make_default(calc_db, days_per_year=260, beta_min_periods=100, bench_tolerance_days=3)
    assert dl_calc.active_params(calc_db) == {"beta_min_periods": 100, "days_per_year": 260, "bench_tolerance_days": 3,
                                             "benchmark_category": "Benchmark"}
    new = dl_calc.core_values(calc_db, "AAA")
    i = dl_calc.BARS_COLS.index("Vol20")
    k = [t for t in old if old[t][i] is not None][-1]
    assert math.isclose(new[k][i] / old[k][i], math.sqrt(260 / 252), rel_tol=1e-9)
    j = dl_calc.BARS_COLS.index("SMA50")
    assert new[k][j] == old[k][j]
    assert len(dl_calc.outstanding(calc_db)) == 3        # the label changed
    settle(calc_db)
    assert dl_calc.outstanding(calc_db) == []
    assert_matches_full(calc_db)


def test_benchmark_category_comes_from_the_default_set(calc_db):
    calc_db.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('IDX','','Index')")
    calc_db.commit()
    assert "IDX" not in dl_calc.benchmark_map(calc_db)
    make_default(calc_db, benchmark_category="Index")
    m = dl_calc.benchmark_map(calc_db)
    assert m["IDX"] == "IDX" and "BMK" not in m and m["AAA"] == "BMK"     # BMK's category is "Benchmark", no longer the self-benchmark one


def test_v2_default_forces_one_recalculation_with_the_same_numbers():
    with tempfile.TemporaryDirectory() as p:
        from test_incremental import closes
        from test_calc_bars import prices
        c = dl_db.connect(Path(p) / "t.sqlite")
        c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('BMK','BMK','Benchmark')")
        c.execute("INSERT INTO tickers (ticker, benchmark, category) VALUES ('AAA','BMK','Stock')")
        c.commit()
        dl_db.replace_bars(c, "BMK", "1d", prices(closes=closes(0)))
        dl_db.replace_bars(c, "AAA", "1d", prices(closes=closes(1)))
        orig = dp.migrate_step7
        dp.migrate_step7 = lambda conn: {}
        try:
            mg.migrate(c, Log=lambda _: None)
        finally:
            dp.migrate_step7 = orig
        settle(c)
        assert dl_calc.outstanding(c) == []
        names = ",".join(f'"{x}"' for x in dl_calc.BARS_COLS)
        before = rows(c, f"SELECT ticker, ts, {names} FROM bars ORDER BY 1,2")
        mg.migrate(c, Log=lambda _: None)
        assert [t for t, _ in dl_calc.outstanding(c)] == ["AAA", "BMK"]
        settle(c)
        assert dl_calc.outstanding(c) == []
        after = rows(c, f"SELECT ticker, ts, {names} FROM bars ORDER BY 1,2")
        assert after == before
        c.close()


# ---------------------------------------------------------------- command line
def test_command_line_lists_and_shows(pdb, capsys):
    path = Path(pdb.execute("PRAGMA database_list").fetchone()[2])
    pdb.commit()
    assert dp.main(["--root", str(path.parent), "--db", path.name, "--list"]) == 0
    out = capsys.readouterr().out
    assert "default v1  saved  14 parameter(s)" in out and "default v2  saved  DEFAULT  23 parameter(s)" in out
    assert dp.main(["--root", str(path.parent), "--db", path.name, "--show"]) == 0
    assert "atr_period = 14  [int, window]" in capsys.readouterr().out
    assert dp.main(["--root", str(path.parent), "--db", path.name, "--show", "--profile", "default", "--version", "1"]) == 0
    with pytest.raises(SystemExit) as exc:
        dp.main(["--root", str(path.parent), "--db", path.name, "--show", "--profile", "nope"])
    assert exc.value.code == 2
    assert "no parameter set named 'nope'" in capsys.readouterr().err
