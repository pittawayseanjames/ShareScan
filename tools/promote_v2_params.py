"""tools/promote_v2_params.py - build a reviewable promotion manifest from V2 summaries.

Reads <TestID>_topx.json from a V2 summary folder and writes one JSON manifest
that a person reviews before any parameter change is made. The helper never
saves, edits or promotes a profile and never opens a database. It only reads
the summary files and writes the manifest file.

Rules:
  * Score carry-forward: the score, peak score, stage, bounds and cumulative
    trial count from the summary are copied into the manifest entry, so a
    reviewer sees them without re-running the sweep.
  * hit_bound must be False: an entry whose best row sits on a window bound is
    not eligible for promotion.
  * Quarantine: Rel_Mom_60 and Range_Pos_252 are never eligible (open
    benchmark and direction issues; see docs/_v2_promotion_ledger.md).
  * Every summary test gets one entry (its best scored row, else its first row)
    with a status and a reason, so blocked tests stay visible.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v2_store import atomic_write_json, utc_now  # noqa: E402

MANIFEST_NAME = "promotion_manifest.json"
MANIFEST_SCHEMA = "sharescan_v2_promotion_manifest_1"

# Tests that stay quarantined until the named open issue is closed.
QUARANTINE = {
    "Rel_Mom_60": "quarantined: benchmark/missingness drift is open; do not promote until the real post_2010 sweep is re-run",
    "Range_Pos_252": "quarantined: raw direction handling is open; do not promote until the direction review is closed",
}


def _finite(Value: object) -> bool:
    try:
        F = float(Value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(F)


def _best_row(Rows: list[dict]) -> dict | None:
    """First scored ok row in the summary order, else the first row."""
    for Row in Rows:
        if Row.get("status") == "ok" and _finite(Row.get("top_x_avg_score")):
            return Row
    return Rows[0] if Rows else None


def build_entry(TestID: str, Data: dict) -> dict:
    """One manifest entry for one test summary payload."""
    Rows = Data.get("rows") or []
    Row = _best_row(Rows)
    HitBound = bool(Data.get("hit_bound", False))
    HitWindows = list(Data.get("hit_bound_windows") or [])
    Params = dict((Row or {}).get("params") or {})
    Score = (Row or {}).get("top_x_avg_score")
    Peak = (Row or {}).get("peak_score")
    CandidateHash = str((Row or {}).get("candidate_hash") or "")

    if TestID in QUARANTINE:
        Status, Eligible, Reason = "quarantined", False, QUARANTINE[TestID]
    elif Row is None:
        Status, Eligible, Reason = "blocked_unscored", False, "summary has no candidate rows"
    elif HitBound:
        Status, Eligible, Reason = "blocked_hit_bound", False, "hit_bound is True; best row sits on a window bound"
    elif Row.get("status") != "ok" or not _finite(Score):
        Status, Eligible, Reason = "blocked_unscored", False, "best row has no finite score"
    else:
        Status, Eligible, Reason = "eligible", True, "scored, hit_bound is False, not quarantined"

    return {
        "test_id": TestID,
        "candidate_hash": CandidateHash,
        "params": Params,
        "status": Status,
        "eligible": Eligible,
        "reason": Reason,
        "hit_bound": HitBound,
        "hit_bound_windows": HitWindows,
        "score_carry_forward": {
            "top_x_avg_score": Score,
            "peak_score": Peak,
            "score_source": f"{TestID}_topx.json",
            "stage": Data.get("stage", ""),
            "bounds_override": Data.get("bounds_override", {}),
            "bounds_fingerprint": Data.get("bounds_fingerprint", ""),
            "cumulative_trials": Data.get("cumulative_trials", 0),
        },
    }


def build_manifest(SummaryDir: str | Path) -> dict:
    """Read every <TestID>_topx.json in SummaryDir and build the manifest."""
    Folder = Path(SummaryDir)
    if not Folder.is_dir():
        raise FileNotFoundError(f"summary folder not found: {Folder}")
    Entries: list[dict] = []
    for Path_ in sorted(Folder.glob("*_topx.json")):
        TestID = Path_.name[: -len("_topx.json")]
        try:
            Data = json.loads(Path_.read_text(encoding="utf-8"))
        except (OSError, ValueError) as Exc:
            Entries.append({
                "test_id": TestID, "candidate_hash": "", "params": {},
                "status": "blocked_unreadable", "eligible": False,
                "reason": f"cannot read summary: {Exc}", "hit_bound": False,
                "hit_bound_windows": [], "score_carry_forward": {},
            })
            continue
        Entries.append(build_entry(TestID, Data))
    Counts: dict[str, int] = {"tests": len(Entries), "eligible": 0, "quarantined": 0,
                              "blocked_hit_bound": 0, "blocked_unscored": 0, "blocked_unreadable": 0}
    for Entry in Entries:
        Key = Entry["status"]
        if Key in Counts:
            Counts[Key] += 1
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": utc_now(),
        "summary_dir": str(Folder),
        "quarantine": dict(QUARANTINE),
        "counts": Counts,
        "entries": Entries,
    }


def main(Args: list[str] | None = None) -> int:
    Parser = argparse.ArgumentParser(
        prog="promote_v2_params.py",
        description="Build a reviewable promotion manifest from V2 top-x summaries. Never saves or promotes a profile.",
    )
    Parser.add_argument("--summary-dir", default="v2_summary", help="folder with <test>_topx.json summaries")
    Parser.add_argument("--out", default="", help=f"manifest path (default: <summary-dir>/{MANIFEST_NAME})")
    Opt = Parser.parse_args(Args)
    try:
        Manifest = build_manifest(Opt.summary_dir)
    except FileNotFoundError as Exc:
        print(str(Exc), file=sys.stderr)
        return 2
    Out = Path(Opt.out) if Opt.out else Path(Opt.summary_dir) / MANIFEST_NAME
    atomic_write_json(Out, Manifest)
    print(json.dumps({"manifest": str(Out), "counts": Manifest["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
