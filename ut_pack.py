"""ut_pack.py - save the code, tests and docs as one zip; with --full the database folder too.

  python ut_pack.py                      check that the code compiles, then write archive/backup_yymmdd_hhmmss.zip
  python ut_pack.py --tests              run the tests first (python -m pytest -q -n 4; needs pytest-xdist)
  python ut_pack.py --full               add the database folder: archive/full_yymmdd_hhmmss.zip (large and slow)
  python ut_pack.py --name NAME.zip     use your own file name (also in archive/)

In the zip: *.py in the project folder, tests/*.py, docs/*.txt, pytest.ini and _requirements.txt. Nothing else is packed, so no log, backup or
key file can get in; the database only with --full. It stops, without a zip, at the first failed check or when a script needs a missing file.
--full holds download.lock and stops other scripts writing while it copies, needs free space for the databases uncompressed, and reads the
finished zip back to check it. No row is changed.
Backups are never packed: not the backups folder, nor copies inside database/ with backup, before, .bak or pre... in the name.
To put a zip back: ut_unpack.py.
"""
from ut_cli import HelpParser, add_input
import argparse
import re
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATTERNS = ("*.py", "tests/*.py", "docs/*.txt", "pytest.ini", "_requirements.txt")
SIDE = ("-wal", "-shm", "-journal")                                       # SQLite's own working files: empty or useless in a copy

BACKUP = re.compile(r"backup|before|\.bak|[._]pre[\d_]", re.I)               # names of backup copies, e.g. datalayer_before_fixes_..., x.sqlite.pre1221fix


class PackError(RuntimeError):
    pass


def wanted(Root: Path = ROOT) -> list:
    return sorted({P for Pat in PATTERNS for P in Root.glob(Pat) if P.is_file()})


def database_files(Root: Path) -> tuple:
    """(files to pack, backups left out) from database/, sub-folders too. SQLite's side files and half-written files are in neither."""
    Top = Root / "database"
    All = sorted(P for P in Top.rglob("*") if P.is_file() and not P.name.endswith(SIDE + (".tmp",)))
    Old = [P for P in All if BACKUP.search(P.relative_to(Top).as_posix())]
    return [P for P in All if P not in Old], Old


@contextmanager
def held_still(Files: list):
    """Keep every SQLite file complete and unchanged while it is copied: log written into the main file, writers locked out."""
    Conns = []
    try:
        for P in Files:
            with open(P, "rb") as F:
                if F.read(16) != b"SQLite format 3\x00":
                    continue
            try:
                Conn = sqlite3.connect(P, timeout=5, isolation_level=None)
                Conns.append(Conn)
                Conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                Conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as Exc:
                raise PackError(f"{P.name}: {Exc}; close whatever is using it and try again") from None
            Wal = P.with_name(P.name + "-wal")
            if Wal.exists() and Wal.stat().st_size:
                raise PackError(f"{P.name} is in use by another script; close it and try again")
        yield
    finally:
        for Conn in Conns:
            Conn.close()


def default_name(Now: datetime | None = None, Full: bool = False) -> str:
    return f"{'full' if Full else 'backup'}_{Now or datetime.now():%y%m%d_%H%M%S}.zip"


def missing_modules(Files: list, Root: Path = ROOT) -> list:
    """Project modules that a packed file imports but that are not in the folder."""
    Have = {P.stem for P in Files if P.parent == Root}
    Need = set()
    for P in Files:
        if P.suffix == ".py":
            Need |= set(re.findall(r"^\s*(?:import|from)\s+((?:dl|ut|scan)_\w+|scan|download)\b", P.read_text(encoding="utf-8", errors="ignore"), re.M))
    return sorted(Need - Have)


def compile_errors(Files: list) -> list:
    Bad = []
    for P in Files:
        if P.suffix == ".py":
            try:
                compile(P.read_bytes(), str(P), "exec")
            except (SyntaxError, ValueError) as Exc:
                Bad.append(f"{P.name}: {Exc}")
    return Bad


def pack(Out: Path, Files: list, Root: Path = ROOT) -> None:
    Tmp = Out.with_name(Out.name + ".tmp")
    try:
        with zipfile.ZipFile(Tmp, "w", zipfile.ZIP_DEFLATED) as Z:
            for P in Files:
                Z.write(P, P.relative_to(Root).as_posix())
        Tmp.replace(Out)
    finally:
        Tmp.unlink(missing_ok=True)


def pack_full(Out: Path, Files: list, Data: list, Root: Path) -> None:
    import dl_ops
    Need = sum(P.stat().st_size for P in Data)
    Free = shutil.disk_usage(Out.parent).free
    if Free < Need:
        raise PackError(f"needs up to {Need / 1e9:.1f} GB free, there is {Free / 1e9:.1f} GB")
    try:
        with dl_ops.run_lock(Root / "download.lock", 12.0, print), held_still(Data):
            print(f"Packing {Need / 1e9:.1f} GB of database; this takes a while ...", flush=True)
            pack(Out, Files + Data, Root)
    except dl_ops.LockError as Exc:
        raise PackError(str(Exc)) from None
    print("Checking the zip ...", flush=True)
    with zipfile.ZipFile(Out) as Z:
        Bad = Z.testzip()
    if Bad:
        Out.unlink()
        raise PackError(f"the zip was damaged at {Bad} and has been removed")


def main(Argv=None) -> int:
    A = HelpParser(description="Save the code, tests and docs (and with --full the database) as one zip, after the checks.", examples="""\
  python ut_pack.py
  python ut_pack.py --tests
  python ut_pack.py --full
  python ut_pack.py --name release_candidate.zip
""")
    add_input(A, "name", required=False, help="zip file name (default: timestamped name)")
    A.add_argument("--full", action="store_true", help="add the database folder (large and slow)")
    A.add_argument("--tests", action="store_true", help="run the tests first, on 4 processes; no zip if one fails")
    Args = A.parse_args(Argv)
    Out = ROOT / "archive" / Path(Args.name or default_name(Full=Args.full)).name
    if Out.suffix.lower() != ".zip":
        print("STOP: the name must end in .zip")
        return 1
    if Out.exists():
        print(f"STOP: archive/{Out.name} exists already; nothing written")
        return 1
    Files = wanted()
    Bad = [f"needs {N}.py, which is not in the folder" for N in missing_modules(Files)] + compile_errors(Files)
    if Bad:
        print("STOP, no zip written:\n  " + "\n  ".join(Bad))
        return 1
    Data, Old = database_files(ROOT) if Args.full else ([], [])
    if Args.full and not Data:
        print("STOP: nothing in the database folder, no zip written")
        return 1
    if Args.tests:
        print("Running the tests ...")
        if subprocess.run([sys.executable, "-m", "pytest", "-q", "-n", "4"], cwd=ROOT).returncode:
            print("STOP: the tests did not pass, no zip written")
            return 1
    Out.parent.mkdir(exist_ok=True)
    if Args.full:
        try:
            pack_full(Out, Files, Data, ROOT)
        except (PackError, OSError) as Exc:
            print(f"STOP, no zip written: {Exc}")
            return 1
        print("Database files: " + ", ".join(P.relative_to(ROOT).as_posix() for P in Data))
        if Old:
            print("Backups left out: " + ", ".join(P.relative_to(ROOT).as_posix() for P in Old))
    else:
        pack(Out, Files)
    Size = Out.stat().st_size
    print(f"archive/{Out.name}: {len(Files) + len(Data)} files, " + (f"{Size / 1e9:.2f} GB, checked" if Args.full else f"{Size / 1024:.0f} KB"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
