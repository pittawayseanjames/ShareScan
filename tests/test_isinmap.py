"""Tests for dl_isinmap (build from the LSE Instrument List, check with OpenFIGI). Offline, mock workbook."""
import csv
import urllib.error

import openpyxl
import pandas as pd
import pytest

import dl_isinmap as M


@pytest.fixture
def xlsx(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = "Instrument List"
    ws.append(["Instrument List"]); ws.append([]); ws.append(["As at 1 December 2026"])
    ws.append(["TIDM", "Issuer Name", "Instrument Name", "ISIN", "Trading Currency"])
    ws.append(["BP.", "BP PLC", "BP ORD", "GB0007980591", "GBX"])
    ws.append(["BT.A", "BT GROUP", "BT ORD", "GB0030913577", "GBX"])
    ws.append(["BNKR", "BANKERS", "BNKR ORD", "GB00BQ5J1D90", "GBX"])
    ws.append(["TWIN", "TWIN CO", "TWIN ORD", "GB00TWIN0001", "GBX"])
    ws.append(["TWIN", "OTHER CO", "TWIN ORD", "GB00TWIN0019", "GBX"])
    ws.append(["JUNK", "X", "X", "NOT AN ISIN", "GBX"])
    ws.append(["CUR", "X", "X", "GB00CURR0007", "USD"])
    es = wb.create_sheet("ETFs")
    es.append([None, "Report"]); es.append([])
    es.append([None, "TIDM", None, "ISIN", "Instrument Name", "Trading Currency"])
    es.append([None, "SWDA", None, "IE00B4L5Y983", "ISHARES CORE MSCI WORLD", "USD"])
    es.append([None, "SWLD", None, "IE00B4L5Y983", "ISHARES CORE MSCI WORLD", "GBX"])
    es.append([None, "CMOD", None, "IE00BD6FTQ80", "INVESCO COMMODITY", "USD"])
    p = tmp_path / "instruments.xlsx"; wb.save(p)
    return p


UNI = pd.DataFrame({"Ticker": ["BP.L", "BT-A.L", "BNKR.L", "SWDA.L", "SWLD.L", "CMOD.L", "TWIN.L", "GONE.L", "CUR.L", "JUNK.L"],
                    "Currency": ["GBP", "GBP", "GBP", "USD", "GBP", "USD", "GBP", "GBP", "GBP", "GBP"]})


def test_currency_code_header_variant_is_read(tmp_path):
    wb = openpyxl.Workbook(); ws = wb.active
    for _ in range(7): ws.append([])
    ws.append(["TIDM", "Issuer Name", "Instrument Name", "ISIN", "Market Cap", "Currency Code"])
    ws.append(["AEWU", "AEW UK REIT", "ORD", "GB00BWD24154", 155.4, "GBX"])
    ws.append(["USDX", "X", "ORD", "GB00USDX0007", 1.0, "USD"])
    p = tmp_path / "reits.xlsx"; wb.save(p)
    d = M.load_lse(p).set_index("key")
    assert d.loc["AEWU", "currency"] == "" and d.loc["USDX", "currency"] == "USD"


def test_norm_handles_dots_dashes_and_suffix():
    assert [M.norm(x) for x in ("BP.L", "BP.", "BT-A.L", "BT.A", "bnkr.l")] == ["BP", "BP", "BTA", "BTA", "BNKR"]


def test_header_row_is_found_on_every_sheet_even_with_blank_columns(xlsx):
    d = M.load_lse(xlsx)
    assert set(d["sheet"]) == {"Instrument List", "ETFs"} and "NOT AN ISIN" not in set(d["isin"])
    assert set(d[d["key"] == "SWDA"]["currency"]) == {"USD"} and set(d[d["key"] == "SWLD"]["currency"]) == {""}


def table(rows):
    return pd.DataFrame(rows, columns=["Ticker", "Currency", "ISIN"])


UT = table([(t, c, "") for t, c in zip(UNI["Ticker"], UNI["Currency"])] + [("AAPL", "USD", "")])


def test_fill_matches_and_separates_what_needs_a_look(xlsx):
    new, review, n = M.fill(M.load_lse(xlsx), UT)
    assert new["BP.L"] == "GB0007980591" and new["BT-A.L"] == "GB0030913577"
    assert new["SWDA.L"] == "IE00B4L5Y983" and new["SWLD.L"] == "IE00B4L5Y983" and new["CMOD.L"] == "IE00BD6FTQ80"
    assert not {"TWIN.L", "GONE.L", "JUNK.L", "AAPL"} & set(new)
    why = {t: p for t, _, p in review}
    assert "several ISINs" in why["TWIN.L"] and "no TIDM match" in why["GONE.L"] and "differs from the Currency" in why["CUR.L"]
    assert n["matched"] == 7 and n["ambiguous"] == 1 and n["missing"] == 2 and n["currency_conflict"] == 1


def test_candidate_isins_are_listed_for_the_ambiguous_ticker(xlsx):
    _, review, _ = M.fill(M.load_lse(xlsx), UT)
    assert [c for t, c, _ in review if t == "TWIN.L"] == ["GB00TWIN0001;GB00TWIN0019"]


def test_isin_failing_the_check_digit_is_not_used(tmp_path):
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["TIDM", "ISIN", "Currency Code"])
    ws.append(["BADD", "GB0007980592", "GBX"])
    ws.append(["GOOD", "GB0007980591", "GBX"])
    p = tmp_path / "i.xlsx"; wb.save(p)
    new, review, n = M.fill(M.load_lse(p), table([("BADD.L", "GBP", ""), ("GOOD.L", "GBP", "")]))
    assert new == {"GOOD.L": "GB0007980591"} and n["bad_check_digit"] == 1
    assert review == [("BADD.L", "GB0007980592", "the ISIN in the sheet fails the check digit: not used")]


def test_existing_isins_are_kept_unless_refresh_and_a_difference_is_flagged(xlsx):
    t = table([("BP.L", "GBP", "GB00BQ5J1D90"), ("BT-A.L", "GBP", "")])
    new, review, n = M.fill(M.load_lse(xlsx), t)
    assert "BP.L" not in new and new["BT-A.L"] == "GB0030913577" and n["kept"] == 1 and n["kept_differs"] == 1
    assert review[0][0] == "BP.L" and "differs" in review[0][2]
    new, _, _ = M.fill(M.load_lse(xlsx), t, Refresh=True)
    assert new["BP.L"] == "GB0007980591"


def test_several_workbooks_are_combined(xlsx, tmp_path):
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["TIDM", "ISIN"]); ws.append(["EXTR", "IE0005042456"])
    p = tmp_path / "more.xlsx"; wb.save(p)
    d = M.load_lse([xlsx, p])
    assert "EXTR" in set(d["tidm"]) and "BP." in set(d["tidm"])


def test_cli_fills_the_isin_column_and_keeps_every_other_column(xlsx, tmp_path, capsys):
    src = tmp_path / "tickers.csv"
    src.write_text("Ticker,Name,Category,Currency,Price_Unit,Instrument_Type,Sector,Benchmark,PeerGroup,Excluded\r\n"
                   "BP.L,BP,FTSE 100,GBP,,Stock,Energy,ISF.L,G,0\r\nAAPL,Apple,US,USD,,Stock,Tech,SPY,G,0\r\nGONE.L,Gone,FTSE 250,GBP,,Stock,X,ISF.L,G,1\r\n")
    out, rev = tmp_path / "o.csv", tmp_path / "r.csv"
    assert M.main(["--build", "--in", str(src), "--xlsx", str(xlsx), "--out", str(out), "--review", str(rev)]) == 0
    o = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(o.columns)[-2:] == ["Excluded", "ISIN"] or "ISIN" in o.columns
    assert dict(zip(o["Ticker"], o["ISIN"])) == {"BP.L": "GB0007980591", "AAPL": "", "GONE.L": ""}
    assert o.loc[o.Ticker == "GONE.L", "Excluded"].item() == "1" and o.loc[o.Ticker == "AAPL", "Name"].item() == "Apple"
    assert "3 London" not in capsys.readouterr().out and "GONE.L" in rev.read_text()


# ---------------------------------------------------------------- OpenFIGI check
def fake_post(answers):
    calls = []
    def post(jobs, key=""):
        calls.append([j["idValue"] for j in jobs])
        assert all(j["idType"] == "ID_ISIN" and j["exchCode"] == "LN" for j in jobs)
        return [answers[j["idValue"]] for j in jobs]
    post.calls = calls
    return post


def test_check_confirms_flags_and_batches_ten_at_a_time():
    mp = {f"T{i}.L": (f"GB00000000{i:02d}"[:12].replace("GB", "GB"), "") for i in range(23)}
    ans = {i: {"data": [{"ticker": t.replace(".L", "")}]} for t, (i, _) in mp.items()}
    ans[mp["T1.L"][0]] = {"data": [{"ticker": "OTHER"}]}
    ans[mp["T2.L"][0]] = {"warning": "No identifier found."}
    post, sleeps = fake_post(ans), []
    res = M.check(mp, Post=post, Sleep=sleeps.append)
    v = {t: x for t, _, x in res}
    assert [len(c) for c in post.calls] == [10, 10, 3] and sum(x == "CONFIRMED" for x in v.values()) == 21
    assert v["T1.L"].startswith("NOT CONFIRMED") and "OTHER" in v["T1.L"] and v["T2.L"].startswith("NO RESULT")
    assert sleeps and min(sleeps) >= 2.5  # 25 requests a minute without a key


def test_check_with_a_key_uses_batches_of_100():
    mp = {f"T{i}.L": (f"GB0000000{i:03d}", "") for i in range(120)}
    post = fake_post({i: {"data": [{"ticker": t[:-2]}]} for t, (i, _) in mp.items()})
    M.check(mp, Post=post, Sleep=lambda s: None, Key="k")
    assert [len(c) for c in post.calls] == [100, 20]


def test_check_skips_blank_isins_and_retries_once_after_429():
    mp = {"A.L": ("GB00AAAAAAA1", ""), "B.L": ("", "")}
    n = {"c": 0}
    def post(jobs, key=""):
        n["c"] += 1
        if n["c"] == 1:
            raise urllib.error.HTTPError("u", 429, "slow", {}, None)
        return [{"data": [{"ticker": "A"}]}]
    sleeps = []
    res = M.check(mp, Post=post, Sleep=sleeps.append)
    assert res == [("A.L", "GB00AAAAAAA1", "CONFIRMED")] and 60 in sleeps and n["c"] == 2


# ---------------------------------------------------------------- download
from datetime import date  # noqa: E402


def fake_get(ok, calls):
    def get(url):
        calls.append(url)
        for key, body in ok.items():
            if key in url:
                if isinstance(body, int):
                    raise urllib.error.HTTPError(url, body, "x", {}, None)
                return body
        raise urllib.error.HTTPError(url, 404, "x", {}, None)
    return get


XL = b"PK" + b"0" * 5000


def test_months_go_back_across_the_new_year():
    assert list(M.months_back(date(2027, 1, 15), 3)) == [("January", 2027), ("December", 2026), ("November", 2026)]


def test_download_takes_the_newest_month_that_exists_and_saves_atomically(tmp_path):
    calls, logs = [], []
    get = fake_get({"Trading%20statistics%20December%202026": XL, "ETF%20and%20ETP%20Monthly%20trading%20data%20by%20security%20November%202026": XL,
                    "Listed%20Investment%20Funds%20List%20November%202026": XL}, calls)
    n = M.download(tmp_path, date(2026, 12, 26), 4, Get=get, Log=logs.append)
    assert n == 3 and sorted(p.name for p in tmp_path.iterdir()) == ["lse_equities.xlsx", "lse_etfs.xlsx", "lse_funds.xlsx"]
    assert any("etfs: November 2026" in l for l in logs) and any("reits: nothing found" in l for l in logs)
    assert not list(tmp_path.glob("*.part")) and "Trading%20statistics%20December%202026.xlsx" in calls[0] and calls[0].startswith("https://docs.londonstockexchange.com/reports/secondary-markets/equities/")


def test_an_error_page_is_not_saved_and_never_replaces_a_good_file(tmp_path):
    (tmp_path / "lse_equities.xlsx").write_bytes(b"GOOD")
    logs = []
    get = fake_get({"Trading%20statistics": b"<html>blocked</html>" * 500}, [])
    M.download(tmp_path, date(2026, 12, 26), 2, Get=get, Log=logs.append)
    assert (tmp_path / "lse_equities.xlsx").read_bytes() == b"GOOD" and any("not a spreadsheet" in l for l in logs)


def test_other_http_errors_stop_that_file_and_are_reported(tmp_path):
    logs, calls = [], []
    get = fake_get({"Trading%20statistics": 500}, calls)
    M.download(tmp_path, date(2026, 12, 26), 4, Get=get, Log=logs.append)
    assert any("equities: HTTP 500" in l for l in logs) and sum("Trading%20statistics" in c for c in calls) == 1


def test_extra_url_is_saved_as_lse_extra(tmp_path):
    get = fake_get({"Instrument": XL}, [])
    n = M.download(tmp_path, date(2026, 12, 26), 1, Extra=["https://x.example/Instrument.xlsx"], Get=get, Log=lambda s: None)
    assert n == 1 and (tmp_path / "lse_extra_1.xlsx").exists()


def test_build_without_xlsx_uses_every_lse_file_in_the_folder(xlsx, tmp_path, monkeypatch, capsys):
    (tmp_path / "lse_etfs.xlsx").write_bytes(xlsx.read_bytes())
    xlsx.rename(tmp_path / "other.xlsx")
    xlsx = tmp_path / "other.xlsx"
    src = tmp_path / "t.csv"
    src.write_text("Ticker,Currency\nBP.L,GBP\n")
    monkeypatch.chdir(tmp_path)
    assert M.main(["--build", "--in", str(src), "--out", "o.csv", "--review", "r.csv"]) == 0
    assert "Using: lse_etfs.xlsx" in capsys.readouterr().out and "GB0007980591" in (tmp_path / "o.csv").read_text()
    (tmp_path / "lse_etfs.xlsx").unlink()
    xlsx.unlink()
    with pytest.raises(SystemExit):
        M.main(["--build", "--in", str(src)])


def test_blank_cells_and_missing_values_do_not_crash_the_loader(tmp_path, monkeypatch):
    raw = pd.DataFrame([["Title", None, None, None, None], [None] * 5,
                        [None, "TIDM", None, "ISIN", "Trading Currency"],
                        [None, "AAA", None, "GB0007980591", None],      # blank currency
                        [None, "BBB", None, None, "GBX"],               # blank ISIN
                        [None, None, None, "GB0030913577", "GBX"],      # blank TIDM
                        [None, "CCC", None, "IE00B4L5Y983", "USD"]])
    for dtype in ("object", "string"):   # "string" keeps blanks as pd.NA, like the string dtype of pandas 3
        monkeypatch.setattr(pd, "read_excel", lambda *a, _r=raw.astype(dtype), **k: {"S": _r})
        d = M.load_lse(tmp_path / "x.xlsx")
        assert sorted(d["tidm"]) == ["AAA", "CCC"] and dict(zip(d["tidm"], d["currency"])) == {"AAA": "", "CCC": "USD"}


def test_cur_code_handles_every_kind_of_missing_value():
    assert [M.cur_code(x) for x in (None, float("nan"), pd.NA, "gbx", "GBp", "usd", " eur ")] == ["", "", "", "", "", "USD", "EUR"]


def test_show_prints_every_row_with_file_sheet_and_the_other_cells(xlsx, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert M.main(["--show", "--tickers", "TWIN.L", "NOPE", "--xlsx", str(xlsx)]) == 0
    out = capsys.readouterr().out
    assert "== TWIN.L: 2 row(s)" in out and "GB00TWIN0001" in out and "GB00TWIN0019" in out and "TWIN CO" in out and "OTHER CO" in out
    assert "instruments.xlsx / Instrument List" in out and "== NOPE: 0 row(s)" in out


def test_set_writes_only_the_chosen_cells_and_checks_each_isin(xlsx, tmp_path, capsys):
    f = tmp_path / "t.csv"
    f.write_text("Ticker,Name,Currency,ISIN,Excluded\r\nTWIN.L,Twin,GBP,,0\r\nBP.L,BP,GBP,GB0007980591,0\r\nAAPL,Apple,USD,,0\r\n")
    assert M.main(["--set", "--file", str(f), "--xlsx", str(xlsx), "--pairs", "TWIN=GB00TWIN0019"]) == 0   # TWIN -> TWIN.L
    o = pd.read_csv(f, dtype=str, keep_default_na=False)
    assert dict(zip(o["Ticker"], o["ISIN"])) == {"TWIN.L": "GB00TWIN0019", "BP.L": "GB0007980591", "AAPL": ""}
    assert list(o.columns) == ["Ticker", "Name", "Currency", "ISIN", "Excluded"] and o.loc[o.Ticker == "AAPL", "Name"].item() == "Apple"
    assert "TWIN.L: ISIN (blank) -> GB00TWIN0019" in capsys.readouterr().out


def test_set_is_all_or_nothing_and_refuses_unknown_bad_or_foreign_isins(xlsx, tmp_path, capsys):
    f = tmp_path / "t.csv"
    text = "Ticker,Name,Currency,ISIN\r\nTWIN.L,Twin,GBP,\r\nBP.L,BP,GBP,\r\n"
    f.write_bytes(text.encode())
    for pair, why in (("NOPE.L=GB0007980591", "not in"), ("TWIN.L=GB0007980592", "not a valid ISIN"), ("TWIN.L=GB0007980591", "not one of the spreadsheet")):
        assert M.main(["--set", "--file", str(f), "--xlsx", str(xlsx), "--pairs", "BP.L=GB0007980591", pair]) == 1
        assert why in capsys.readouterr().out and f.read_bytes() == text.encode()   # the good pair was not written either
    assert M.main(["--set", "--file", str(f), "--xlsx", str(xlsx), "--force", "--pairs", "TWIN.L=GB0007980591"]) == 0
