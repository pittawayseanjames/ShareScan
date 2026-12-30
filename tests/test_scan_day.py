"""The second pass (scan_day.py): candles, course of the day, --look. Made-up prices and disposable databases only."""
import hashlib

import pytest

import dl_db
import scan
import scan_data
import scan_day as sd
from test_scan import root, init, run, snap  # noqa: F401


def bar(o, h, l, c, v=1000.0, codes=(), ts="2026-12-15"):
    return {"ts": ts, "codes": list(codes), "open": o, "high": h, "low": l, "close": c, "volume": v}


FALL = [bar(p + 0.5, p + 1, p - 1, p) for p in (106, 105, 104, 103, 102, 101)]
RISE = [bar(p - 0.5, p + 1, p - 1, p) for p in (95, 96, 97, 98, 99, 100)]
DOWN = bar(100, 100.5, 97.5, 98)


# ---------------------------------------------------------------- candles
def test_hammer_only_after_a_fall():
    h = bar(99.5, 100.2, 96, 100)
    assert sd.candle(FALL + [h]) == "hammer"
    assert sd.candle(RISE + [h]) == "-"
    assert sd.candle(FALL + [bar(99.5, 102, 96, 100)]) == "doji"       # upper wick too long for a hammer


def test_bullish_engulf():
    assert sd.candle(FALL + [DOWN, bar(97.5, 101.5, 97, 101)]) == "bullish engulf"
    assert sd.candle(FALL + [DOWN, bar(98.5, 101.5, 97, 101)]) == "-"   # opens above the first close
    assert sd.candle(FALL + [DOWN, bar(97.5, 101.5, 97, 99.5)]) == "-"  # does not cover the first body
    assert sd.candle(RISE + [bar(97, 97.5, 95.5, 96.0), bar(95.8, 98.5, 95.7, 98)]) == "-"


def test_doji_needs_no_fall_and_flat_or_untraded_days_are_nothing():
    assert sd.candle(RISE + [bar(100, 102, 98, 100.1)]) == "doji"
    assert sd.candle([bar(100, 102, 98, 100.1)]) == "doji"
    assert sd.candle(RISE + [bar(100, 100, 100, 100)]) == "-"
    assert sd.candle(RISE + [bar(100, 102, 98, 100.1, v=0)]) == "-"


def test_a_day_that_disagrees_with_its_15m_prices_is_marked():
    assert sd.candle(RISE + [bar(100, 102, 98, 100.1, codes=[sd.SUSPECT])]) == "doji ?"


# ---------------------------------------------------------------- through the day
def path(*closes, wick=0.05):
    """15-minute bars that join the given prices."""
    return [bar(a, max(a, b) + wick, min(a, b) - wick, b, ts=f"2026-12-15 {8 + i // 4:02d}:{i % 4 * 15:02d}:00")
            for i, (a, b) in enumerate(zip(closes, closes[1:]))]


def line(a, b, n=16):
    return [a + (b - a) * i / n for i in range(n + 1)]


UP = line(100, 102)
SHAPES = {
    "slow drift up": UP, "slow drift down": line(102, 100),
    "fell, then recovered": line(100, 98) + line(98, 100.2)[1:], "rose, then faded": line(100, 102) + line(102, 99.8)[1:],
}


@pytest.mark.parametrize("name", SHAPES)
def test_shapes(name):
    assert sd.shape(path(*SHAPES[name]), 0.02) == name


def test_the_same_day_is_judged_against_the_share_s_own_normal_day():
    assert sd.shape(path(*UP), 0.10) == "steady"
    assert sd.shape(path(*UP), 0.01) == "strong rise"
    swings = path(100, 103, 98, 102, 97.5, 102.5, 98, 101, 99, 100.2)
    assert sd.shape(swings, 0.02) == "volatile" and sd.shape(swings, 0.05) == "steady"


def test_one_big_step_is_not_a_slow_drift():
    assert sd.shape(path(*([100] * 8 + [98] * 8)), 0.02) == "strong fall"


def test_missing_data_is_said_plainly():
    assert sd.shape([], 0.02) == "no 15-minute prices"
    assert sd.shape(path(*UP)[:7], 0.02) == "too few trades"
    assert sd.shape(path(*UP), None) == "too little history"


# ---------------------------------------------------------------- database, watchlist and --look
def dbfile(root):
    return root / "database" / "datalayer.sqlite"


def put_15m(root, ticker, day, closes, zero=()):
    c = dl_db.connect(dbfile(root))
    for i, b in enumerate(path(*closes)):
        c.execute("INSERT INTO bars (ticker, interval, ts, open, high, low, close, volume, row_codes) VALUES (?,'15m',?,?,?,?,?,?,'')",
                  (ticker, day + b["ts"][10:], b["open"], b["high"], b["low"], b["close"], 0 if i in zero else 1000))
    c.commit()
    c.close()


def newest(root, ticker):
    c = scan_data.open_readonly(dbfile(root))
    d = c.execute("SELECT MAX(ts) FROM bars WHERE ticker=? AND interval='1d'", (ticker,)).fetchone()[0][:10]
    c.close()
    return d


def test_bars_without_trades_and_other_days_are_left_out(root):
    day = newest(root, "AAA")
    put_15m(root, "AAA", day, UP, zero=(0, 3))
    put_15m(root, "AAA", "2026-12-31", UP)
    c = scan_data.open_readonly(dbfile(root))
    assert len(sd.day_bars(c, "AAA", day)) == 14
    c.close()


def test_run_and_view_end_with_the_second_pass_and_store_nothing_extra(root, capsys):
    init(root)
    a = snap(root, run(root))
    put_15m(root, "AAA", newest(root, "AAA"), UP)
    capsys.readouterr()
    assert scan.main(["--root", str(root), "--run"]) == 0
    out = capsys.readouterr().out
    assert "Identical to snapshot 1" in out and "SECOND PASS" in out            # 15-minute prices never touch the stored scan
    before = hashlib.sha256(dbfile(root).read_bytes()).hexdigest()
    assert scan.main(["--root", str(root), "--view", "--top", "2"]) == 0
    out = capsys.readouterr().out
    rows = [ln.split()[1] for ln in out.split("SECOND PASS")[1].splitlines() if ln.split() and ln.split()[0].isdigit()]
    assert rows == [r["ticker"] for r in a["results"] if not r["flags"]][:2]
    assert hashlib.sha256(dbfile(root).read_bytes()).hexdigest() == before


def test_a_problem_in_the_second_pass_never_hides_the_watchlist(root, capsys, monkeypatch):
    init(root)
    run(root)
    monkeypatch.setattr(sd, "describe", lambda *a: 1 / 0)
    assert scan.main(["--root", str(root), "--view"]) == 0
    out = capsys.readouterr().out
    assert "WATCHLIST" in out and "Second pass skipped" in out


def test_look_shows_days_and_chart_and_respects_as_of(root, capsys):
    day = newest(root, "AAA")
    put_15m(root, "AAA", day, UP)
    assert scan.main(["--root", str(root), "--look", "aaa"]) == 0
    out = capsys.readouterr().out
    assert day in out and "in 15-minute steps" in out and "08:00" in out
    assert len([ln for ln in out.splitlines() if ln[:3] in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")]) == 5
    assert scan.main(["--root", str(root), "--look", "AAA", "--as-of", "2026-12-10"]) == 0
    out = capsys.readouterr().out
    assert day not in out and "2026-12-10" in out and "No chart" in out


def test_look_errors_are_clear(root, capsys):
    with pytest.raises(SystemExit) as exc:
        scan.main(["--root", str(root), "--look", "NOPE"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        scan.main(["--root", str(root), "--look", "AAA", "--as-of", "soon"])
    assert exc.value.code == 2


def test_chart_of_a_flat_day_and_of_a_rise():
    out = []
    sd.chart(path(*[100] * 10, wick=0), out.append)
    assert "stayed at 100" in out[0]
    out = []
    sd.chart(path(*UP), out.append)
    assert out[0].rstrip().endswith("o") and out[sd.CHART_ROWS - 1][12] == "o"
