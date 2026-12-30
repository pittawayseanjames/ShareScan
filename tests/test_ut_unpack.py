"""ut_unpack.py: dry run by default, current code saved first, an existing database never replaced. Temp folders and made-up files only."""
import zipfile

import pytest

import ut_unpack


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "p"
    root.mkdir()
    for n, text in {"scan.py": "X = 1\n", "dl_a.py": "A = 1\n", "old.py": "O = 1\n"}.items():
        # Match ZipFile.writestr's bytes on Windows as well as POSIX.
        (root / n).write_bytes(text.encode("utf-8"))
    monkeypatch.setattr(ut_unpack, "ROOT", root)
    return root


def make(root, files, name="z.zip"):
    with zipfile.ZipFile(root / name, "w") as z:
        for n, text in files.items():
            z.writestr(n, text)
    return name


GOOD = {"scan.py": "X = 2\n", "dl_a.py": "A = 1\n", "docs/_start.txt": "hi", "database/d.sqlite": "DB"}


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_dry_run_writes_nothing(folder, capsys):
    name = make(folder, GOOD)
    before = snapshot(folder)
    assert ut_unpack.main(["--name", name]) == 0
    out = capsys.readouterr().out
    assert snapshot(folder) == before
    assert "New (1): docs/_start.txt" in out and "Changed (1): scan.py" in out and "The same: 1" in out and "left alone (1): old.py" in out


def test_apply_saves_the_old_code_and_leaves_the_database_out(folder):
    assert ut_unpack.main(["--name", make(folder, GOOD), "--apply"]) == 0
    assert (folder / "scan.py").read_text() == "X = 2\n" and (folder / "docs/_start.txt").read_text() == "hi"
    assert (folder / "old.py").exists() and not (folder / "database").exists() and not (folder / "download.lock").exists()
    saved = list((folder / "archive").glob("backup_*.zip"))
    assert len(saved) == 1 and zipfile.ZipFile(saved[0]).read("scan.py").replace(b"\r\n", b"\n") == b"X = 1\n"
    assert not list(folder.rglob("*.tmp"))


@pytest.mark.parametrize("there", ["d.sqlite", "d.sqlite-wal"])
def test_full_never_replaces_a_database(folder, there):
    name = make(folder, GOOD)
    (folder / "database").mkdir()
    (folder / "database" / there).write_text("LIVE")
    before = snapshot(folder)
    assert ut_unpack.main(["--name", name, "--full", "--apply"]) == 1
    assert snapshot(folder) == before


def test_full_restores_into_a_folder_without_one(folder):
    assert ut_unpack.main(["--name", make(folder, GOOD), "--full", "--apply"]) == 0
    assert (folder / "database" / "d.sqlite").read_text() == "DB"


@pytest.mark.parametrize("bad", ["../evil.py", "/evil.py", "database/../../evil.py", "C:/evil.py", "keys.env", "tests/a/b.py"])
def test_a_zip_with_anything_else_in_it_is_refused(folder, bad):
    name = make(folder, {**GOOD, bad: "X = 1\n"})
    before = snapshot(folder)
    assert ut_unpack.main(["--name", name, "--full", "--apply"]) == 1
    assert snapshot(folder) == before


def test_broken_code_a_damaged_zip_a_missing_zip_and_a_running_script_all_stop(folder):
    assert ut_unpack.main(["--name", make(folder, {"scan.py": "x = (\n"}), "--apply"]) == 1
    (folder / "bad.zip").write_text("no zip")
    assert ut_unpack.main(["--name", "bad.zip", "--apply"]) == 1 and ut_unpack.main(["--name", "none.zip", "--apply"]) == 1
    name = make(folder, GOOD)
    (folder / "download.lock").write_text("host x pid 1")
    assert ut_unpack.main(["--name", name, "--apply"]) == 1
    assert (folder / "scan.py").read_text() == "X = 1\n"
