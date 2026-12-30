"""ut_ticker tests: export incl. excluded, whole-universe import, missing -> excluded only, safety checks. Offline, disposable SQLite."""
import sqlite3

import pytest

import dl_db
import ut_ticker
from test_calc_bars import N, prices

HEAD = "Ticker,Name,Category,Currency,Price_Unit,Instrument_Type,Sector,Benchmark,PeerGroup\n"
OLD = HEAD + ("BMK,Bench,Benchmark,USD,,ETF,Fixed Income,,Bonds\n"
              "AAA,Alpha,Stock,USD,,Stock,Tech,BMK,G1\n"
              "BBB,Beta,Stock,USD,,Stock,Tech,BMK,G1\n"
              "CCC,Gamma,Stock,USD,,Stock,Health,BMK,G2\n"
              "DDD,Delta,Stock,USD,,Stock,Tech,BMK,G1\n")


@pytest.fixture
def root(tmp_path):
    (tmp_path / "universe.csv").write_text(OLD)
    (tmp_path / "excluded.csv").write_text("Ticker\nDDD\n")
    c = dl_db.connect(tmp_path / "t.sqlite")
    dl_db.load_universe(c, tmp_path / "universe.csv", tmp_path / "excluded.csv")
    for t in ("AAA", "BBB", "CCC", "DDD"):
        dl_db.replace_bars(c, t, "1d", prices(closes=[100 + i for i in range(N)]))
    c.close()
    return tmp_path


def run(root, text, *extra, name="in.csv"):
    f = root / name
    f.write_text(text)
    return ut_ticker.main(["--import", str(f), "--root", str(root), "--db", "t.sqlite", *extra])


def rows(root):
    c = sqlite3.connect(root / "t.sqlite")
    try:
        return {r[0]: r[1:] for r in c.execute("SELECT ticker, name, category, benchmark, excluded FROM tickers")}
    finally:
        c.close()


def bar_count(root):
    c = sqlite3.connect(root / "t.sqlite")
    try:
        return c.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    finally:
        c.close()


def test_export_includes_excluded_with_flag(root):
    out = root / "all.csv"
    assert ut_ticker.main(["--export", str(out), "--root", str(root), "--db", "t.sqlite"]) == 0
    lines = out.read_text().splitlines()
    assert lines[0].endswith("PeerGroup,ISIN,Excluded") and len(lines) == 6
    assert lines[-1].startswith("DDD,") and lines[-1].endswith(",1") and lines[1].endswith(",0")


def test_export_refuses_overwrite_without_force(root, capsys):
    out = root / "all.csv"
    out.write_text("keep")
    assert ut_ticker.main(["--export", str(out), "--root", str(root), "--db", "t.sqlite"]) == 1
    assert out.read_text() == "keep" and "Refused" in capsys.readouterr().out
    assert ut_ticker.main(["--export", str(out), "--root", str(root), "--db", "t.sqlite", "--force"]) == 0


def test_export_then_import_is_no_change(root, capsys):
    out = root / "all.csv"
    ut_ticker.main(["--export", str(out), "--root", str(root), "--db", "t.sqlite"])
    capsys.readouterr()
    before = rows(root)
    assert ut_ticker.main(["--import", str(out), "--root", str(root), "--db", "t.sqlite", "--apply"]) == 0
    assert rows(root) == before
    assert "Added: 0" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["", "   \n", HEAD, "Name,Category\nx,y\n"])
def test_blank_or_unusable_file_is_an_error(root, text, capsys):
    before = rows(root)
    assert run(root, text, "--apply") == 1
    assert "Nothing changed." in capsys.readouterr().out
    assert rows(root) == before and not (root / "backups").exists()


def test_missing_ticker_is_only_marked_excluded(root, capsys):
    before = rows(root)
    text = OLD.replace("CCC,Gamma,Stock,USD,,Stock,Health,BMK,G2\n", "")
    assert run(root, text) == 0
    out = capsys.readouterr().out
    assert "marked excluded: 1" in out and "CCC" in out and "(bars kept)" in out and "Dry run" in out
    assert rows(root) == before
    bars = bar_count(root)
    assert run(root, text, "--apply") == 0
    after = rows(root)
    assert after["CCC"] == ("Gamma", "Stock", "BMK", 1)
    assert {k: v for k, v in after.items() if k != "CCC"} == {k: v for k, v in before.items() if k != "CCC"}
    assert bar_count(root) == bars
    assert "CCC" in (root / "excluded.csv").read_text() and "CCC,Gamma" in (root / "universe.csv").read_text()
    assert list((root / "backups").glob("t_backup_*.sqlite")) and list(root.glob("universe.csv.bak_*"))


def test_state_survives_the_downloaders_reload(root):
    run(root, OLD.replace("CCC,Gamma,Stock,USD,,Stock,Health,BMK,G2\n", ""), "--apply")
    before = rows(root)
    c = dl_db.connect(root / "t.sqlite")
    dl_db.load_universe(c, root / "universe.csv", root / "excluded.csv")
    c.close()
    assert rows(root) == before


def test_excluded_column_excludes_and_reincludes(root):
    text = HEAD.rstrip("\n") + ",Excluded\n" + (
        "BMK,Bench,Benchmark,USD,,ETF,Fixed Income,,Bonds,\n"
        "AAA,Alpha,Stock,USD,,Stock,Tech,BMK,G1,1\n"
        "BBB,Beta,Stock,USD,,Stock,Tech,BMK,G1,\n"
        "CCC,Gamma,Stock,USD,,Stock,Health,BMK,G2,0\n"
        "DDD,Delta,Stock,USD,,Stock,Tech,BMK,G1,0\n")
    assert run(root, text, "--apply") == 0
    r = rows(root)
    assert (r["AAA"][3], r["BBB"][3], r["CCC"][3], r["DDD"][3], r["BMK"][3]) == (1, 0, 0, 0, 0)


def test_excluded_column_absent_keeps_flag(root):
    assert run(root, OLD, "--apply") == 0
    assert rows(root)["DDD"][3] == 1


def test_bad_excluded_value_is_an_error(root, capsys):
    text = HEAD.rstrip("\n") + ",Excluded\nAAA,Alpha,Stock,USD,,Stock,Tech,BMK,G1,maybe\n"
    assert run(root, text, "--apply") == 1 and "Excluded must be" in capsys.readouterr().out


def test_absent_column_leaves_field_alone_but_blank_cell_blanks(root):
    assert run(root, "Ticker,Name\nAAA,Alpha 2\nBMK,Bench\nBBB,Beta\nCCC,Gamma\nDDD,Delta\n", "--apply") == 0
    assert rows(root)["AAA"] == ("Alpha 2", "Stock", "BMK", 0)
    assert run(root, OLD.replace("BBB,Beta,Stock", "BBB,Beta,"), "--apply") == 0
    assert rows(root)["BBB"][1] == ""


def test_new_ticker_is_added_and_download_hint_shown(root, capsys):
    assert run(root, OLD + "EEE,Eps,Stock,usd,,Stock,Tech,bmk,G1\n", "--apply") == 0
    assert rows(root)["EEE"] == ("Eps", "Stock", "BMK", 0)
    assert "python download.py --tickers EEE" in capsys.readouterr().out


def test_dropping_most_active_tickers_needs_force(root, capsys):
    before = rows(root)
    small = HEAD + "AAA,Alpha,Stock,USD,,Stock,Tech,BMK,G1\n"
    assert run(root, small, "--apply") == 1
    assert "Refused" in capsys.readouterr().out and rows(root) == before
    assert run(root, small, "--apply", "--force") == 0
    r = rows(root)
    assert r["AAA"][3] == 0 and r["BMK"][3] == 1 and r["BBB"][3] == 1 and len(r) == 5


def test_mass_blanking_needs_force(root, capsys):
    text = "Ticker,Name,Category,Currency,Price_Unit,Instrument_Type,Sector,Benchmark,PeerGroup\n" + "".join(
        f"{t},,,,,,,,\n" for t in ("AAA", "BBB", "CCC", "DDD", "BMK"))
    before = rows(root)
    assert run(root, text, "--apply") == 1
    assert "would blank" in capsys.readouterr().out and rows(root) == before


def test_duplicates_warn_and_first_row_wins(root, capsys):
    assert run(root, OLD + "AAA,Other,Stock,USD,,Stock,Tech,BMK,G1\n") == 0
    assert "Duplicate tickers" in capsys.readouterr().out


def test_missing_file_and_database(root, capsys, tmp_path):
    assert ut_ticker.main(["--import", str(root / "nope.csv"), "--root", str(root), "--db", "t.sqlite"]) == 1
    assert ut_ticker.main(["--export", "--root", str(tmp_path / "x"), "--db", "t.sqlite"]) == 1


def test_needs_exactly_one_mode(root):
    assert ut_ticker.main(["--root", str(root)]) == 1
