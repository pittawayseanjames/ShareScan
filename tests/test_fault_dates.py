"""Confirmed fault dates (FAULT_DATE) and the Rule 4 London date-wide report. Offline."""
import pandas as pd

import dl_datewide as W
import dl_validate as V
from test_validation_patch import DAYS, bars, codes_of, settings

DAY = DAYS[-10]


def with_faults(value):
    s = settings()
    s.d["fault_dates"] = value
    return s


def test_fault_date_row_is_coded_and_not_usable_for_london_tickers_only():
    w = V.validate_bars(bars(), "AAA.L", "1d", with_faults(f"L:{DAY}"))
    assert "FAULT_DATE" in codes_of(w, DAY) and not V.is_full_row(w.at[DAY, "row_codes"])
    assert "FAULT_DATE" not in codes_of(V.validate_bars(bars(), "AAA", "1d", with_faults(f"L:{DAY}")), DAY)
    assert "FAULT_DATE" in codes_of(V.validate_bars(bars(), "AAA", "1d", with_faults(f"ALL:{DAY}")), DAY)


def test_fault_date_is_cleared_when_it_leaves_the_setting_and_empty_setting_changes_nothing():
    w = V.validate_bars(bars(), "AAA.L", "1d", with_faults(f"L:{DAY}"))
    w = V.validate_bars(w, "AAA.L", "1d", with_faults(""))
    assert "FAULT_DATE" not in codes_of(w, DAY) and V.is_full_row(w.at[DAY, "row_codes"])


def test_fault_row_is_not_the_baseline_for_the_next_day():
    close = [100.0 + (i % 3) * 0.1 for i in range(45)]
    pos = DAYS[-45:].index(DAY)
    close[pos] = 130.0
    w = V.validate_bars(bars(close=close), "AAA.L", "1d", with_faults(f"L:{DAY}"))
    nxt = DAYS[-45:][pos + 1]
    assert "LARGE_MOVE" not in codes_of(w, nxt) and "BAD_TICK" not in codes_of(w, nxt)


def test_fault_dates_setting_is_part_of_the_rules_hash():
    assert V.rules_hash(with_faults("L:2025-10-24")) != V.rules_hash(with_faults(""))


def test_fault_days_parser():
    s = with_faults(" L:2025-10-24 , ALL:2026-01-02, X:2026-03-03, junk")
    assert V.fault_days(s, "ABC.L") == {"2025-10-24", "2026-01-02"}
    assert V.fault_days(s, "ABC") == {"2026-01-02"}


def frame(day_moves, n_tickers=40, quiet=0.001):
    """40 .L tickers over 3 dates; on the middle date the first k tickers move by `move` (same direction)."""
    rows = []
    for t in range(n_tickers):
        close = 100.0
        for i, d in enumerate(("2026-01-01", "2026-01-02", "2026-01-05")):
            r = quiet if i != 1 else (day_moves[t] if t < len(day_moves) else quiet)
            close *= 1 + r
            rows.append({"ticker": f"T{t}.L", "ts": d, "close": close, "row_codes": ""})
    return pd.DataFrame(rows)


def tier_of(day_moves):
    T = W.date_table(W.daily_moves(frame(day_moves)))
    return T.set_index("d").at["2026-01-02", "tier"]


def test_rule4_strong_review_and_none():
    assert tier_of([0.12] * 12) == "strong"
    assert tier_of([0.12] * 6) == "review"
    assert tier_of([0.12] * 4) == ""
    assert tier_of([0.12] * 5 + [-0.12] * 5) == ""     # not one direction
    assert tier_of([0.09] * 20) == ""                    # below the mover size


def test_rule4_ignores_a_market_wide_move_and_bad_rows():
    assert tier_of([0.05] * 40) == ""                    # median move above 1%: a real market move
    f = frame([0.12] * 12)
    f["row_codes"] = ["UNIT_ERROR" if (i // 3) < 12 and i % 3 == 1 else "" for i in range(len(f))]
    T = W.date_table(W.daily_moves(f))
    assert T.set_index("d").at["2026-01-02", "tier"] == ""


def test_show_date_runs_and_reports_counts(capsys):
    f = frame([0.12] * 12)
    assert W.show_date(f, "2026-01-02", 0.10) == 0
    out = capsys.readouterr().out
    assert "moves of at least 10%: 12" in out and "median abs move" in out
