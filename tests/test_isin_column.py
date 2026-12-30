"""The ISIN column of the tickers table: migration, universe.csv, ut_ticker export/import, providers that need it."""
import json
import sqlite3

import pytest

import dl_db
import dl_fallback as fb
import ut_ticker

HEAD = "Ticker,Name,Category,Currency,Price_Unit,Instrument_Type,Sector,Benchmark,PeerGroup\n"
BASE = HEAD + "ISF.L,Core,ETF,GBP,,ETF,X,,G\nSWDA.L,World USD,ETF,USD,,ETF,X,,G\nSWLD.L,World GBP,ETF,GBP,,ETF,X,,G\nNOIS.L,None,Stock,GBP,,Stock,X,,G\n"
W = "IE00B4L5Y983"


@pytest.fixture
def root(tmp_path):
    (tmp_path / "universe.csv").write_text(BASE)
    c = dl_db.connect(tmp_path / "t.sqlite")
    dl_db.load_universe(c, tmp_path / "universe.csv")
    c.close()
    return tmp_path


def isins(root):
    c = sqlite3.connect(root / "t.sqlite")
    try:
        return dict(c.execute("SELECT ticker, isin FROM tickers"))
    finally:
        c.close()


def run(root, text, *extra):
    f = root / "in.csv"
    f.write_text(text)
    return ut_ticker.main(["--import", str(f), "--root", str(root), "--db", "t.sqlite", *extra])


def test_database_made_before_the_column_is_migrated_without_touching_data(tmp_path):
    c = sqlite3.connect(tmp_path / "old.sqlite")
    c.execute("CREATE TABLE tickers (ticker TEXT PRIMARY KEY, name TEXT, category TEXT, currency TEXT, price_unit TEXT, "
              "instrument_type TEXT, sector TEXT, benchmark TEXT, peer_group TEXT, excluded INTEGER NOT NULL DEFAULT 0)")
    c.execute("INSERT INTO tickers (ticker, name, excluded) VALUES ('AAA.L', 'Alpha', 1)")
    c.commit(); c.close()
    c = dl_db.connect(tmp_path / "old.sqlite")
    assert c.execute("SELECT ticker, name, excluded, isin FROM tickers").fetchall()[0][:] == ("AAA.L", "Alpha", 1, "")
    c.close()
    dl_db.connect(tmp_path / "old.sqlite").close()  # second connect: no error, no second ALTER


def test_universe_csv_without_an_isin_column_gives_blanks_and_bad_isins_are_dropped(root, tmp_path):
    assert set(isins(root).values()) == {""}
    c = dl_db.connect(tmp_path / "t2.sqlite")
    (tmp_path / "u3.csv").write_text(HEAD.rstrip() + ",ISIN\nA.L,n,c,GBP,,s,x,,g,gb0007980591\nB.L,n,c,GBP,,s,x,,g,GB0007980592\n")
    dl_db.load_universe(c, tmp_path / "u3.csv")
    assert dict(c.execute("SELECT ticker, isin FROM tickers")) == {"A.L": "GB0007980591", "B.L": ""}
    c.close()


def test_export_has_the_isin_column_and_a_round_trip_changes_nothing(root, capsys):
    out = root / "all.csv"
    assert ut_ticker.main(["--export", str(out), "--root", str(root), "--db", "t.sqlite"]) == 0
    assert out.read_text().splitlines()[0].endswith("PeerGroup,ISIN,Excluded")
    assert ut_ticker.main(["--import", str(out), "--root", str(root), "--db", "t.sqlite"]) == 0
    assert "Changed fields: 0" in capsys.readouterr().out


def test_dry_run_shows_isins_and_writes_nothing_then_apply_survives_the_reload(root, capsys):
    text = HEAD.rstrip() + ",ISIN\nISF.L,Core,ETF,GBP,,ETF,X,,G,IE0005042456\nSWDA.L,World USD,ETF,USD,,ETF,X,,G," + W + "\nSWLD.L,World GBP,ETF,GBP,,ETF,X,,G," + W + "\nNOIS.L,None,Stock,GBP,,Stock,X,,G,\n"
    assert run(root, text) == 0
    assert "isin: '' -> 'IE0005042456'" in capsys.readouterr().out and set(isins(root).values()) == {""}
    assert run(root, text, "--apply") == 0
    assert isins(root) == {"ISF.L": "IE0005042456", "SWDA.L": W, "SWLD.L": W, "NOIS.L": ""}
    assert "IE0005042456" in (root / "universe.csv").read_text()
    c = dl_db.connect(root / "t.sqlite")
    dl_db.load_universe(c, root / "universe.csv", root / "excluded.csv")   # the downloader's reload on every run
    c.close()
    assert isins(root)["SWDA.L"] == W


def test_bad_check_digit_is_an_error_and_nothing_changes(root, capsys):
    text = HEAD.rstrip() + ",ISIN\nISF.L,Core,ETF,GBP,,ETF,X,,G,IE0005042457\n"
    assert run(root, text, "--apply") == 1
    out = capsys.readouterr().out
    assert "ISIN fails the format or check digit" in out and "ISF.L" in out and "Nothing changed" in out
    assert set(isins(root).values()) == {""}


def test_file_without_the_column_leaves_isins_alone_and_lowercase_is_accepted(root):
    full = HEAD.rstrip() + ",ISIN\nISF.L,Core,ETF,GBP,,ETF,X,,G,ie0005042456\nSWDA.L,a,ETF,USD,,ETF,X,,G,\nSWLD.L,b,ETF,GBP,,ETF,X,,G,\nNOIS.L,c,Stock,GBP,,Stock,X,,G,\n"
    assert run(root, full, "--apply") == 0
    assert isins(root)["ISF.L"] == "IE0005042456"
    run(root, BASE, "--apply")
    assert isins(root)["ISF.L"] == "IE0005042456"


def test_two_active_lines_with_the_same_isin_and_currency_warn(root, capsys):
    text = HEAD.rstrip() + ",ISIN\nSWDA.L,a,ETF,USD,,ETF,X,,G," + W + "\nSWLD.L,b,ETF,USD,,ETF,X,,G," + W + "\n"
    run(root, text)
    assert "sharing one ISIN and currency" in capsys.readouterr().out


def test_providers_use_only_tickers_whose_isin_is_set(root, monkeypatch):
    run(root, HEAD.rstrip() + ",ISIN\nISF.L,Core,ETF,GBP,,ETF,X,,G,IE0005042456\nSWDA.L,World USD,ETF,USD,,ETF,X,,G," + W + "\nSWLD.L,World GBP,ETF,GBP,,ETF,X,,G," + W + "\nNOIS.L,None,Stock,GBP,,Stock,X,,G,\n", "--apply")
    c = dl_db.connect(root / "t.sqlite")
    m = fb.isins_from_db(c)
    assert m == {"ISF.L": ("IE0005042456", ""), "SWDA.L": (W, "USD"), "SWLD.L": (W, "")}   # NOIS.L absent
    monkeypatch.setenv("SPARCERO_API_KEY", "K")
    p = fb.SparceroProvider(10, 2, lambda *_: None, None, Isins=m)
    calls = []
    p.fetch_authed = lambda u, k: calls.append(u) or json.dumps({})
    f, _ = p.history("NOIS.L", "1d", "2026-12-01", "2026-12-23")
    assert f.empty and calls == [] and "no ISIN set" in p.reason
    p.history("SWDA.L", "1d", "2026-12-01", "2026-12-23")
    assert calls and "isin=" + W in calls[0]
    c.close()
