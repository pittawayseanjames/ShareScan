"""Offline checks for V2 independent per-test research (ut_tune_v2.py)."""
import json
import sqlite3
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

import dl_db
import scan_rules as sr
import ut_tune as t
import ut_tune_v2 as v2
from test_ut_tune import project_db


def test_sobol_is_deterministic_and_in_unit_range():
    a = v2.sobol_points(8, 2, seed=0)
    b = v2.sobol_points(8, 2, seed=0)
    assert a == b
    assert v2.sobol_points(8, 2, seed=3) != a
    assert all(0.0 <= x < 1.0 for point in a for x in point)
    # First dimension without a shift is the classic van der Corput / Sobol order.
    dirs = v2._direction_ints(0)
    assert dirs[0] == 1 << 31 and dirs[1] == 1 << 30
    with pytest.raises(ValueError):
        v2.sobol_points(2, 5)


def test_search_space_single_window_is_a_bounded_grid_with_baseline_first():
    configs = v2.search_space("Mom_20", None, None, budget=4, seed=0, step_pct=50)
    assert configs[0] == {"n": 20}
    assert len(configs) == 4 and len({tuple(c.items()) for c in configs}) == 4
    assert all(2 <= c["n"] <= sr.WINDOW_MAX for c in configs)
    assert sorted(c["n"] for c in configs) == [10, 20, 30, 40]


def test_search_space_multi_window_uses_sobol_keeps_order_and_budget():
    configs = v2.search_space("N7_Timeframe_Agreement", None, None, budget=10, seed=1, step_pct=20)
    assert configs[0] == {"short": 20, "mid": 60, "long": 120}
    assert 2 <= len(configs) <= 10
    assert len({tuple(sorted(c.items())) for c in configs}) == len(configs)
    for c in configs:
        assert c["short"] < c["mid"] < c["long"]
        assert all(2 <= v <= sr.WINDOW_MAX for v in c.values())
    assert v2.search_space("N7_Timeframe_Agreement", None, None, budget=10, seed=1) == configs
    pair_only = v2.search_space("Vol_Ratio", None, None, budget=8, seed=2)
    assert all(c["short"] < c["long"] for c in pair_only)
    with pytest.raises(ValueError):
        v2.search_space("Nope_Test", None)
    with pytest.raises(ValueError):
        v2.search_space("Mom_20", None, None, budget=0)


def test_accumulator_separates_good_and_bad_trades():
    acc = v2.BlockAccumulator()
    day = "1990-01-05"
    pairs = [(float(i), {"r4": i / 100.0, "r2": None, "r8": None, "market_rel": i / 200.0, "mae": -i / 100.0,
                         "recovery_days": None, "stop_out": i >= 17, "severe_loss": i >= 18})
             for i in range(20)]
    acc.add_day(day, pairs, signal_missing=1, outcome_missing=2)
    m = acc.metrics()
    assert m["weeks"] == 1 and m["signal_missing"] == 1 and m["outcome_missing"] == 2
    assert m["r4"]["spread_mean"] > 0 and m["r4"]["weeks"] == 1
    assert m["r4"]["spearman_mean"] > 0.5
    assert len(m["r4"]["quintile_means"]) == 5 and m["r4"]["spread_ci"] is None
    assert m["stop_out"]["auc_mean"] == 1.0
    assert m["stop_out"]["top_bad_rate"] > m["stop_out"]["bottom_bad_rate"]
    assert m["severe_loss"]["auc_mean"] == 1.0
    assert v2.spearman([1, 2, 3], [1, 2, 3]) is None and v2.auc([1, 2], [0, 1]) is None


def v2_options(**changes):
    data = dict(test=["Mom_20"], all_tests=False, list_tests=False,
                start_year=1990, end_year=1991, train_years=None, confirm_years=None,
                budget=3, seed=0, step_pct=50.0, resume=False, db=str(t.TUNING_DB),
                research_db=str(v2.RESEARCH_DB), set_name=None, set_version=None,
                output="reports/v2_test.json", threads=1)
    data.update(changes)
    return SimpleNamespace(**data)


def test_v2_run_stores_isolated_evidence_and_resumes(project_db):
    conn = dl_db.connect(t.FROZEN_DB)
    with conn:
        conn.execute("UPDATE bars SET ts=date(ts,'-30 years')")
    conn.close()

    def profile_state():
        import dl_db as _db
        with _db.connect(t.TUNING_DB) as tc:
            return (tc.execute("SELECT id, name, version, status FROM parameter_sets ORDER BY id").fetchall(),
                    tc.execute("SELECT set_id, name, value FROM scan_parameters ORDER BY set_id, name").fetchall())

    t.ensure_tuning_db()
    profiles_before = profile_state()
    report = v2.run(t, v2_options())
    assert report["run_key"] and report["note"].startswith("Independent per-test research only")
    item = report["tests"]["Mom_20"]
    assert item["purpose"] == "RECOVERY" and len(item["configs"]) == 3
    best = item["configs"][0]
    assert best["config"]["n"] in (10, 20, 40)
    assert best["purpose"] == "RECOVERY" and best["high_value"]
    assert best["empirical_direction"] in (None, -1, 1)
    assert item["role"] == "Reward" and item["registry_direction"] == best["intended_direction"]
    assert best["evidence"] and best["evidence"][0]["select"]["weeks"] >= 1
    lines = json.loads((project_db / "reports/v2_test.json").read_text())
    assert lines["run_key"] == report["run_key"]
    research_path = project_db / "database/datalayer_test_research.sqlite"
    rc = sqlite3.connect(research_path)
    assert rc.execute("SELECT COUNT(*) FROM v2_configs").fetchone()[0] == 3
    assert rc.execute("SELECT COUNT(*) FROM v2_evidence").fetchone()[0] == 3
    assert json.loads(rc.execute("SELECT meta FROM v2_runs").fetchone()[0])["status"] == "complete"
    rc.close()
    assert profile_state() == profiles_before
    with pytest.raises(ValueError, match="already stored"):
        v2.run(t, v2_options(output="reports/v2_test2.json"))
    again = v2.run(t, v2_options(resume=True, output=None))
    assert again["run_key"] == report["run_key"]
    assert profile_state() == profiles_before
    rc = sqlite3.connect(research_path)
    assert rc.execute("SELECT COUNT(*) FROM v2_evidence").fetchone()[0] == 3
    rc.close()


def test_v2_research_storage_must_be_separate(project_db):
    with pytest.raises(ValueError, match="separate"):
        v2.run(t, v2_options(research_db=str(t.TUNING_DB)))
    with pytest.raises(ValueError, match="Unknown registry test ID"):
        v2.run(t, v2_options(test=["No_Such_Test"]))
    with pytest.raises(ValueError, match="at least one"):
        v2.run(t, v2_options(test=[]))
    assert not (project_db / v2.RESEARCH_DB).exists()


def test_v2_list_tests_works_without_a_database(project_db, capsys):
    result = v2.run(t, v2_options(list_tests=True))
    out = capsys.readouterr().out
    assert result == {"listed": 106}
    assert "Mom_20" in out and "RECOVERY" in out
