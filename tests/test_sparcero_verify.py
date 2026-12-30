"""Tests for dl_sparcero verify (read only, HTTP replaced)."""
import hashlib
import json
from pathlib import Path

import pytest

import dl_db
import dl_fallback as fb
import dl_sparcero as SP
from test_crosscheck import DAY, intraday, with_close
from test_sparcero import ISIN, payload, ts
from test_validation_patch import bars


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARCERO_API_KEY", "SECRET123")
    (tmp_path / "database").mkdir()
    c = dl_db.connect(tmp_path / "database" / "datalayer.sqlite")
    for t, close in (("AAA.L", 145.0), ("BBB.L", 145.0), ("CCC.L", 145.0), ("DDD.L", 145.0)):
        dl_db.replace_bars(c, t, "1d", with_close(bars(), DAY, close))
        dl_db.replace_bars(c, t, "15m", intraday())
    with c:
        for t, isin in (("AAA.L", "IE00AAAAAAA6"), ("BBB.L", "IE00BBBBBBB2"), ("CCC.L", "IE00CCCCCCC8"), ("DDD.L", "")):
            c.execute("INSERT OR REPLACE INTO tickers (ticker, name, currency, isin, excluded) VALUES (?,?,?,?,0)", (t, t, "GBP", isin))
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.close()
    return tmp_path


def reply(env_isin_close):
    series = []
    for isin, c in env_isin_close.items():
        series.append({"operatingVenue": "XLON", "isin": isin, "currency": "GBP",
                       "candles": [[ts(DAY), c, c + 0.2, c - 0.2, c, 4321, 9]]})
    return {"interval": "1d", "fields": ["t", "o", "h", "l", "c", "v", "n"], "series": series}


def test_verify_gives_a_verdict_per_ticker_and_writes_nothing(env, monkeypatch, capsys):
    seen = []
    def fake(self, url, key):
        seen.append(url)
        return json.dumps(reply({"IE00AAAAAAA6": 100.1, "IE00BBBBBBB2": 145.2}))  # CCC has no candle
    monkeypatch.setattr(fb.SparceroProvider, "fetch_authed", fake)
    db = env / "database" / "datalayer.sqlite"
    before = hashlib.md5(db.read_bytes()).hexdigest()
    assert SP.main(["--verify", "--root", str(env), "--date", DAY]) == 0
    out = capsys.readouterr().out
    line = {l.split()[0]: l for l in out.splitlines() if l.startswith(("AAA", "BBB", "CCC", "DDD"))}
    assert "SPARCERO AGREES WITH 15m" in line["AAA.L"] and "C100.1000" in line["AAA.L"]
    assert "SPARCERO CONFIRMS STORED CLOSE" in line["BBB.L"]
    assert "no Sparcero candle" in line["CCC.L"] and "no ISIN" in line["DDD.L"]
    assert "4 flagged row(s)" in out
    assert len(seen) == 1 and "pairs=XLON:IE00AAAAAAA6,XLON:IE00BBBBBBB2,XLON:IE00CCCCCCC8" in seen[0]
    assert f"from={DAY}&to={DAY}" in seen[0] and "SECRET123" not in seen[0]
    assert hashlib.md5(db.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in env.iterdir() if p.suffix == ".csv") == []  # no fix file written


def test_verify_unresolved_when_sparcero_matches_neither(env, monkeypatch, capsys):
    monkeypatch.setattr(fb.SparceroProvider, "fetch_authed", lambda s, u, k: json.dumps(reply({"IE00AAAAAAA6": 120.0})))
    SP.main(["--verify", "--root", str(env), "--date", DAY, "--tickers", "AAA.L"])
    out = capsys.readouterr().out
    assert "unresolved" in out and "1 flagged row(s)" in out


def test_verify_needs_the_key(env, monkeypatch, capsys):
    monkeypatch.delenv("SPARCERO_API_KEY")
    assert SP.main(["--verify", "--root", str(env), "--date", DAY]) == 1
    assert "SPARCERO_API_KEY is not set" in capsys.readouterr().out


def test_verdict_rules():
    assert "CONFIRMS" in SP.verdict(100, 90, 95, 100.5, 0.025)
    assert "AGREES WITH 15m" in SP.verdict(145, 99, 101, 100.2, 0.025)
    assert "unresolved" in SP.verdict(145, 99, 101, 120, 0.025)
    assert SP.verdict(145, 99, 101, None, 0.025) == "no Sparcero candle"
