"""Profile recovery_score (SCAN_VERSION 4.0): the only profile. One 0-1 score, no point penalties, seven primary rules, every scored test ranks."""
import sqlite3

import dl_params
import scan
import scan_rules as sr
from test_scan import rroot, init, snap, rrun, only  # noqa: F401


def load(root):
    c = sqlite3.connect(root / "database" / "datalayer.sqlite")
    try:
        return dl_params.load_set(c, sr.SET_NAME)
    finally:
        c.close()


def test_version_is_4_and_one_profile_name():
    assert scan.SCAN_VERSION == "4.0" and sr.SET_NAME == "recovery_score"
    assert not hasattr(sr, "RANKED_SET_NAME") and not hasattr(sr, "PENALTY_ID") and not hasattr(scan, "calc_penalty")


def test_former_penalty_tests_start_as_rank_tests_with_derived_direction(rroot):
    init(rroot)
    P = load(rroot)
    pens = [t for t in sr.SCORED if t["Role"] == "Penalty"]
    assert len(pens) == 17
    for t in pens:
        p = sr.pid(t["ID"])
        assert P.get_float(p + "_weight") > 0 and P.get_text(p + "_tier") in sr.RANK_TIERS
        assert P.get_text(p + "_direction") == ("lower" if t["PenaltyFull"] > t["PenaltyStart"] else "higher")
    assert all(len(R) == 4 for R in scan.ranked_settings(P)["rewards"]) and len(scan.ranked_settings(P)["rewards"]) == 99


def test_a_run_stores_scores_within_0_1_and_no_penalty_part(rroot):
    init(rroot)
    S = snap(rroot, rrun(rroot))
    assert S["set_name"] == sr.SET_NAME and S["scan_version"] == "4.0"
    assert S["results"] and all(0.0 <= R["score"] <= 1.0 for R in S["results"])
    assert all("p_mom60" in R["rules"] and "pen_mom60" not in R["rules"] for R in S["results"])
    assert all("_penalty" not in parts for parts in S["tests"].values())


def test_report_has_no_penalty_column(rroot):
    init(rroot)
    out = []
    scan.format_report(snap(rroot, rrun(rroot)), 5, Out=out.append)
    text = "\n".join(out)
    assert "W=Mom60" in text and "P=penalty" not in text and " pen " not in text


def test_clone_can_change_a_former_penalty_test(rroot):
    init(rroot)
    pen = next(t["ID"] for t in sr.SCORED if t["Role"] == "Penalty")
    assert scan.main(["--root", str(rroot), "--clone", "--weight", f"{pen}=0", "--tier", f"{pen}=speculative", "--direction", f"{pen}=higher"]) == 0
    P = load(rroot)
    assert P.version == 2 and P.get_float(sr.pid(pen) + "_weight") == 0 and P.get_text(sr.pid(pen) + "_tier") == "speculative"
    assert P.get_text(sr.pid(pen) + "_direction") == "higher"
