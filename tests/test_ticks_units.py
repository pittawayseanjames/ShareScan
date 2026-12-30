"""Regression: dl_ticks.plan must work whatever time unit pandas picks (pandas 3 reads text as microseconds)."""
import tempfile
from pathlib import Path

import pandas as pd

import dl_db
import dl_ticks
from test_calc_bars import frame

DAYS = ["2026-12-22 10:00:00", "2026-12-22 10:15:00", "2026-12-22 10:30:00"]


def test_missing_15m_tick_is_found_with_correct_timestamp():
    with tempfile.TemporaryDirectory() as path:
        c = dl_db.connect(Path(path) / "t.sqlite")
        for t in ("AAA", "BBB", "CCC"):
            dl_db.replace_bars(c, t, "15m", frame(DAYS if t != "AAA" else [DAYS[0], DAYS[2]]))
        missing, _ = dl_ticks.plan(c, 3, min_group=3)
        c.close()
    assert missing == [("AAA", DAYS[1])]
    assert pd.Timestamp(missing[0][1]).year == 2026
