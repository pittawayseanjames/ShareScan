import pandas as pd
import ut_download as U


class Fake:
    def __init__(self, Rows=None, Reason=""):
        self.rows, self.reason = Rows, Reason

    def history(self, Ticker, Interval, Start=None, End=None, Days=None):
        if self.rows is None:
            return pd.DataFrame(), ""
        F = pd.DataFrame(self.rows, columns=["Date", "Close", "Volume"]).set_index("Date")
        F.index = pd.to_datetime(F.index)
        return F, ""


def test_unit_match_pence_pounds():
    assert U.unit_match(3270.0, 32.7) == 32.7
    assert U.unit_match(32.7, 3270.0) == 3270.0
    assert U.unit_match(40.0, 32.7) == 40.0


def test_pct_diff_after_unit_match():
    assert abs(U.pct_diff(3270.0, 32.7)) < 1e-9
    assert abs(U.pct_diff(4392.82, 32.70) - 34.34) < 0.01
    assert U.pct_diff(None, 1.0) is None


def test_frame_closes_and_empty():
    F = pd.DataFrame({"Close": [1.5], "Volume": [10]}, index=pd.to_datetime(["2025-10-24"]))
    assert U.frame_closes(F) == {"2025-10-24": (1.5, 10.0)}
    assert U.frame_closes(pd.DataFrame()) == {}


def test_ask_provider_reason_and_error():
    assert U.ask_provider("not available: x", "A", "2025-10-24", "2025-10-25") == "not available: x"
    P = Fake(None)
    P.reason = "SKIP: no key"
    assert U.ask_provider(P, "A", "2025-10-24", "2025-10-25") == "SKIP: no key"

    class Boom:
        def history(self, *a):
            raise RuntimeError("boom")
    assert U.ask_provider(Boom(), "A", "x", "y").startswith("ERROR RuntimeError")


def test_run_flags_the_bad_bar_and_survives_a_failing_provider(tmp_path):
    Out = []
    Yahoo = lambda T, S, E: {"2025-10-23": (3270.0, 1.0), "2025-10-24": (4392.82, 0.0)}
    Good = Fake([("2025-10-23", 32.70, 5), ("2025-10-24", 32.9, 7)])
    Bad = Fake(None)
    Bad.reason = "FAIL: HTTP 403"
    import sqlite3 as _sq
    Db = tmp_path / "t.sqlite"
    Con = _sq.connect(Db)
    Con.execute("CREATE TABLE bars (ticker TEXT, interval TEXT, ts TEXT, close REAL)")
    Con.executemany("INSERT INTO bars VALUES (?,?,?,?)", [("HMWO.L", "1d", "2025-10-23 00:00:00", 32.70),
                                                          ("HMWO.L", "1d", "2025-10-24 00:00:00", 43.9282)])
    Con.commit()
    Con.close()
    Rc = U.run(["HMWO.L"], "2025-10-23", "2025-10-24", None, str(Db), True, "", 0.0,
               [("STOOQ", Good), ("FT", Bad)], Yahoo, Out.append)
    Text = "\n".join(Out)
    assert Rc == 0
    assert "32.90*" in Text
    assert "4392.82*" not in Text
    assert "FT: FAIL: HTTP 403" in Text
    assert "STOOQ: 2 day(s)" in Text


def test_provider_filter():
    Out = []
    Rc = U.run(["A"], "2025-10-23", "2025-10-24", {"stooq"}, "", False, "", 0.0,
               [("STOOQ", Fake([("2025-10-23", 1.0, 1)])), ("FT", Fake(None))], lambda *a: {}, Out.append)
    assert Rc == 0 and "YAHOO" not in "\n".join(Out) and "FT" not in "\n".join(Out)
    assert U.run(["A"], "2025-10-23", "2025-10-24", {"zzz"}, "", False, "", 0.0, [], lambda *a: {}, Out.append) == 2


def test_stored_closes_read_only(tmp_path):
    import sqlite3
    P = str(tmp_path / "t.sqlite")
    C = sqlite3.connect(P)
    C.execute('CREATE TABLE bars (ticker TEXT, "interval" TEXT, ts TEXT, close REAL)')
    C.execute("INSERT INTO bars VALUES ('A','1d','2025-10-24 00:00:00',32.7)")
    C.commit()
    C.close()
    D, Col = U.stored_closes(P, "A", "2025-10-24", "2025-10-25")
    assert D == {"2025-10-24": 32.7} and Col == "close"
    D2, Msg = U.stored_closes(P, "A", "2025-10-24", "2025-10-25", "nope")
    assert D2 == {} and "no close column" in Msg
