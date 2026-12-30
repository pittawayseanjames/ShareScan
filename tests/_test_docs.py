"""Documentation checks (offline): the notes and the code agree on file names. Skipped when the notes are not in the folder."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
REFERENCE = DOCS / "_reference.txt"
CHECKED = ("_start.txt", "_daily.txt", "_reference.txt", "_rules.txt", "_tuning.txt", "_history.txt")
NOT_KEPT = {"requirements.txt"}   # made by download.py --freeze; the notes mention it although it is not in the folder
OLD_NAMES = ("_dev_stages.txt", "_readme.txt", "_intro.txt", "_install.txt", "_tuning_handover.txt", "_scanner_tests_outline.txt")
TOKEN = re.compile(r"[A-Za-z_][\w-]*\.(?:py|txt|csv)\b")
PREFIXES = ("dl_", "ut_", "scan", "test_", "download", "time_tests", "_")

pytestmark = pytest.mark.skipif(not REFERENCE.is_file(), reason="notes are not in this folder")


def root_code():
    return sorted(P.name for P in ROOT.glob("*.py"))


def project_names():
    return {P.name for P in ROOT.iterdir()} | {P.name for P in (ROOT / "tests").glob("*.py")} | {P.name for P in DOCS.glob("*") if P.is_file()} | {P.name for P in (ROOT / "research").rglob("*") if P.is_file()}


def test_every_code_file_is_named_in_the_reference():
    Text = REFERENCE.read_text(encoding="utf-8")
    Missing = [N for N in root_code() if N not in Text]
    assert not Missing, f"not described in _reference.txt section 3: {Missing}"


def test_notes_name_only_files_that_exist():
    Known = project_names() | NOT_KEPT
    Bad = {}
    for Note in CHECKED:
        Path_ = DOCS / Note
        if not Path_.is_file():
            continue
        for Name in set(TOKEN.findall(Path_.read_text(encoding="utf-8"))):
            if Name.startswith(PREFIXES) and Name not in Known:
                Bad.setdefault(Note, []).append(Name)
    assert not Bad, f"notes name files that are not in the folder: {Bad}"


def test_old_note_names_are_gone():
    Found = {}
    for Note in CHECKED:
        Path_ = DOCS / Note
        if Path_.is_file():
            Text = Path_.read_text(encoding="utf-8")
            Hits = [N for N in OLD_NAMES if N in Text]
            if Hits:
                Found[Note] = Hits
    assert not Found, f"old note names still used: {Found}"
