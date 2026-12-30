"""download.py only downloads: it never reads universe.csv, and --tickers is a plain list. Offline, disposable SQLite."""
import sys

import dl_db
from test_calc_bars import N, prices


def make_root(tmp_path, rows):
    c = dl_db.connect(tmp_path / "t.sqlite")
    for t, ex in rows:
        c.execute("INSERT INTO tickers (ticker, benchmark, category, excluded) VALUES (?,?,?,?)", (t, "", "Stock", ex))
    c.commit()
    for t, _ in rows:
        dl_db.replace_bars(c, t, "1d", prices(closes=[100 + i for i in range(N)]))
    c.close()


def run(monkeypatch, root, *extra):
    import download
    monkeypatch.setattr(sys, "argv", ["download.py", "--root", str(root), "--db", "t.sqlite", "--no-download",
                                      "--no-backup", *extra])
    return download.main()


def test_universe_csv_is_not_read(tmp_path, monkeypatch, capsys):
    make_root(tmp_path, [("AAA", 0)])
    (tmp_path / "universe.csv").write_text("Ticker,Name\nBBB,b\nCCC,c\n")
    assert run(monkeypatch, tmp_path) == 0
    capsys.readouterr()
    c = dl_db.connect(tmp_path / "t.sqlite")
    assert [r[0] for r in c.execute("SELECT ticker FROM tickers")] == ["AAA"]
    c.close()


def test_universe_option_is_gone(tmp_path, monkeypatch):
    make_root(tmp_path, [("AAA", 0)])
    try:
        run(monkeypatch, tmp_path, "--universe", "universe.csv")
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("--universe should no longer exist")


def test_empty_tickers_table_points_to_ut_ticker(tmp_path, monkeypatch, capsys):
    make_root(tmp_path, [])
    assert run(monkeypatch, tmp_path) == 1
    assert "ut_ticker.py" in capsys.readouterr().out


def test_default_run_skips_excluded(tmp_path, monkeypatch, capsys):
    make_root(tmp_path, [("AAA", 0), ("BBB", 1)])
    assert run(monkeypatch, tmp_path) == 0
    capsys.readouterr()
    c = dl_db.connect(tmp_path / "t.sqlite")
    assert c.execute("SELECT tickers FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()[0] == 1
    c.close()


def test_list_downloads_only_listed_and_skips_excluded_with_message(tmp_path, monkeypatch, capsys):
    make_root(tmp_path, [("AAA", 0), ("BBB", 1), ("CCC", 0)])
    assert run(monkeypatch, tmp_path, "--tickers", "bbb, AAA") == 0
    out = capsys.readouterr().out
    assert "Skipped BBB: excluded" in out
    c = dl_db.connect(tmp_path / "t.sqlite")
    assert c.execute("SELECT tickers FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()[0] == 1
    c.close()


def test_list_of_only_excluded_tickers_stops(tmp_path, monkeypatch, capsys):
    make_root(tmp_path, [("BBB", 1)])
    assert run(monkeypatch, tmp_path, "--tickers", "BBB") == 1
    out = capsys.readouterr().out
    assert "Skipped BBB" in out and "Every listed ticker is excluded" in out


def test_unknown_ticker_in_list_warns_and_is_kept(tmp_path, monkeypatch, capsys):
    make_root(tmp_path, [("AAA", 0)])
    assert run(monkeypatch, tmp_path, "--tickers", "AAA,NEW.L") == 0
    out = capsys.readouterr().out
    assert "Warning: NEW.L is not in the tickers table" in out
    c = dl_db.connect(tmp_path / "t.sqlite")
    assert c.execute("SELECT tickers FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()[0] == 2
    c.close()
