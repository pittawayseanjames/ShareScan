"""ut_pack.py: only code, tests and docs go into the zip; the database only with --full. Every database here is made up in a temp folder."""
import sqlite3
import zipfile
from datetime import datetime

import pytest

import ut_pack


def test_only_code_tests_and_docs_are_packed(tmp_path):
    good = ["scan.py", "tests/test_a.py", "docs/_readme.txt", "pytest.ini", "_requirements.txt"]
    bad = ["database/datalayer.sqlite", "datalayer.sqlite-wal", "universe.csv", "api_keys.txt", "backups/x.sqlite", "old.zip", "_log/a.log",
           "tests/data.csv", "archive/old.py", "download.lock"]
    for n in good + bad:
        (tmp_path / n).parent.mkdir(exist_ok=True)
        (tmp_path / n).write_text("X = 1\n" if n.endswith(".py") else "text")
    files = ut_pack.wanted(tmp_path)
    out = tmp_path / "o.zip"
    ut_pack.pack(out, files, tmp_path)
    assert sorted(zipfile.ZipFile(out).namelist()) == sorted(good)


def test_default_name():
    assert ut_pack.default_name(datetime(2026, 12, 28, 7, 5, 9)) == "backup_261228_070509.zip"


def test_missing_module_and_bad_code_are_found(tmp_path):
    (tmp_path / "scan.py").write_text("import dl_db\nimport scan_data\n")
    (tmp_path / "dl_db.py").write_text("x = (\n")
    files = ut_pack.wanted(tmp_path)
    assert ut_pack.missing_modules(files, tmp_path) == ["scan_data"]
    assert len(ut_pack.compile_errors(files)) == 1


def test_an_existing_zip_is_never_overwritten(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ut_pack, "ROOT", tmp_path)
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "a.zip").write_text("keep")
    assert ut_pack.main(["--name", "a.zip"]) == 1
    assert (tmp_path / "archive" / "a.zip").read_text() == "keep"


def test_tests_run_only_when_asked_and_on_four_processes(tmp_path, monkeypatch, capsys):
    (tmp_path / "scan.py").write_text("X = 1\n")
    calls = []

    class Failed:
        returncode = 1

    monkeypatch.setattr(ut_pack, "ROOT", tmp_path)
    monkeypatch.setattr(ut_pack.wanted, "__defaults__", (tmp_path,))
    monkeypatch.setattr(ut_pack.missing_modules, "__defaults__", (tmp_path,))
    monkeypatch.setattr(ut_pack.pack, "__defaults__", (tmp_path,))
    monkeypatch.setattr(ut_pack.subprocess, "run", lambda cmd, **k: calls.append(cmd) or Failed)
    assert ut_pack.main(["--name", "a.zip"]) == 0 and (tmp_path / "archive" / "a.zip").exists() and not calls
    assert ut_pack.main(["--name", "b.zip", "--tests"]) == 1 and not (tmp_path / "archive" / "b.zip").exists()
    assert calls[0][1:] == ["-m", "pytest", "-q", "-n", "4"]


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "scan.py").write_text("X = 1\n")
    (tmp_path / "database").mkdir()
    (tmp_path / "database" / "notes.txt").write_text("n")
    monkeypatch.setattr(ut_pack, "ROOT", tmp_path)
    for fn in (ut_pack.wanted, ut_pack.missing_modules, ut_pack.pack):
        monkeypatch.setattr(fn, "__defaults__", (tmp_path,))
    conn = sqlite3.connect(tmp_path / "database" / "d.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (a)")
    conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(500)])
    conn.commit()
    yield tmp_path, conn
    conn.close()


def test_full_adds_a_complete_database_and_the_normal_zip_does_not(project, tmp_path_factory, capsys):
    root, _ = project                                                      # the rows are still in the -wal file here
    assert ut_pack.main(["--name", "n.zip"]) == 0 and ut_pack.main(["--name", "f.zip", "--full"]) == 0
    assert zipfile.ZipFile(root / "archive" / "n.zip").namelist() == ["scan.py"]
    z = zipfile.ZipFile(root / "archive" / "f.zip")
    assert sorted(z.namelist()) == ["database/d.sqlite", "database/notes.txt", "scan.py"]
    to = tmp_path_factory.mktemp("restored")
    z.extractall(to)
    c = sqlite3.connect(to / "database" / "d.sqlite")
    assert c.execute("SELECT COUNT(*), SUM(a) FROM t").fetchone() == (500, 124750)
    assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    c.close()
    assert not (root / "download.lock").exists()


def test_writers_are_locked_out_during_the_copy(project):
    root, conn = project
    conn.execute("PRAGMA busy_timeout=0")
    with ut_pack.held_still([root / "database" / "d.sqlite"]):
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (1)")
    conn.rollback()
    conn.execute("INSERT INTO t VALUES (1)")


def test_full_stops_when_something_else_is_running_or_space_is_short(project, monkeypatch, capsys):
    root, _ = project
    (root / "download.lock").write_text("host x pid 1")
    assert ut_pack.main(["--name", "a.zip", "--full"]) == 1
    (root / "download.lock").unlink()
    monkeypatch.setattr(ut_pack.shutil, "disk_usage", lambda p: type("U", (), {"free": 10}))
    assert ut_pack.main(["--name", "a.zip", "--full"]) == 1
    assert "GB free" in capsys.readouterr().out and not list((root / "archive").iterdir())


def test_full_stops_when_a_script_is_in_the_middle_of_writing(project, monkeypatch, capsys):
    root, conn = project
    real = sqlite3.connect
    monkeypatch.setattr(ut_pack.sqlite3, "connect", lambda p, **k: real(p, **{**k, "timeout": 0}))
    conn.execute("INSERT INTO t VALUES (1)")                               # not committed
    assert ut_pack.main(["--name", "a.zip", "--full"]) == 1
    assert "try again" in capsys.readouterr().out and not list((root / "archive").iterdir())


def test_full_name():
    assert ut_pack.default_name(datetime(2026, 12, 28, 7, 5, 9), True) == "full_261228_070509.zip"


def test_full_leaves_backups_out(project, capsys):
    root, _ = project
    old = ["database/datalayer_backup_20261228_100211.sqlite", "database/datalayer_before_fixes_1.sqlite", "database/datalayer.sqlite.pre1221fix_1",
           "database/datalayer_pre_download_1.sqlite", "database/backups/x.sqlite", "backups/y.sqlite"]
    for n in old:
        (root / n).parent.mkdir(exist_ok=True)
        (root / n).write_text("old")
    (root / "database" / "presets.txt").write_text("keep")
    assert ut_pack.main(["--name", "f.zip", "--full"]) == 0
    assert sorted(zipfile.ZipFile(root / "archive" / "f.zip").namelist()) == ["database/d.sqlite", "database/notes.txt", "database/presets.txt", "scan.py"]
    assert "Backups left out" in capsys.readouterr().out
