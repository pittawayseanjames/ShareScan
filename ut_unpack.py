"""ut_unpack.py - put a zip made by ut_pack.py into this project folder. A dry run unless --apply is given.

  python ut_unpack.py --name NAME.zip          show which files are new, changed or the same; writes nothing
  python ut_unpack.py --name NAME.zip --apply  save the current code as archive/backup_....zip, then write the new and changed files
  python ut_unpack.py --name NAME.zip --full [--apply]  the database folder too, for a zip made with ut_pack.py --full

NAME.zip can be a full path, or just the name of a file in this folder or in archive/. The zip is read and checked before anything is written.
Only the files ut_pack.py packs are accepted. A file that is in the folder but not in the zip is listed and left alone.
A database that exists already is NEVER replaced: --full stops and changes nothing; move the old one away first.
"""
from ut_cli import HelpParser, add_input
import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

import dl_ops
import ut_pack

ROOT = Path(__file__).resolve().parent
CODE = re.compile(r"[\w.-]+\.py|tests/[\w.-]+\.py|docs/[\w.-]+\.txt|pytest\.ini|_requirements\.txt")
NEW = ".unpack.tmp"


def find_zip(Name: str, Root: Path) -> Path | None:
    return next((P for P in (Path(Name), Root / Name, Root / "archive" / Name) if P.is_file()), None)


def plan(Z: zipfile.ZipFile, Root: Path, Full: bool) -> dict:
    """What the zip would do to the folder. Problems is not empty = nothing may be written."""
    Out = {"new": [], "changed": [], "same": [], "database": [], "skipped": [], "extra": [], "problems": []}
    Names = [I.filename for I in Z.infolist() if not I.is_dir()]
    for N in Names:
        IsDb = N.startswith("database/")
        if "\\" in N or ":" in N or ".." in PurePosixPath(N).parts or not (IsDb or CODE.fullmatch(N)):
            Out["problems"].append(f"{N}: not a file that ut_pack.py packs")
        elif IsDb and not Full:
            Out["skipped"].append(N)
        elif IsDb:
            Out["database"].append(N)
            if any((Root / (N + S)).exists() for S in ("",) + ut_pack.SIDE):
                Out["problems"].append(f"{N}: exists already and is never replaced; move it (and its -wal and -shm files) away first")
        elif not (Root / N).exists():
            Out["new"].append(N)
        else:
            Out["same" if (Root / N).read_bytes() == Z.read(N) else "changed"].append(N)
        if N.endswith(".py") and not IsDb:
            try:
                compile(Z.read(N), N, "exec")
            except (SyntaxError, ValueError) as Exc:
                Out["problems"].append(f"{N}: {Exc}")
    if len(set(Names)) != len(Names):
        Out["problems"].append("the zip holds the same file twice")
    if Full and not Out["database"]:
        Out["problems"].append("--full was given, but there is no database in this zip")
    Out["extra"] = sorted(P.relative_to(Root).as_posix() for P in ut_pack.wanted(Root) if P.relative_to(Root).as_posix() not in Names)
    return Out


def write(Z: zipfile.ZipFile, Names: list, Root: Path) -> None:
    """Every file is written next to its place first; only when all are complete do they take the real names."""
    Temps = [Root / (N + NEW) for N in Names]
    try:
        for N, T in zip(Names, Temps):
            T.parent.mkdir(parents=True, exist_ok=True)
            with Z.open(N) as Src, open(T, "wb") as Dst:
                shutil.copyfileobj(Src, Dst, 1 << 20)
        for N, T in zip(Names, Temps):
            T.replace(Root / N)
    finally:
        for T in Temps:
            T.unlink(missing_ok=True)


def main(Argv=None) -> int:
    A = HelpParser(description="Put a zip made by ut_pack.py into this project folder. Dry run unless --apply.", examples="""  python ut_unpack.py --name release_candidate.zip
  python ut_unpack.py --name release_candidate.zip --apply
  python ut_unpack.py --name full_backup.zip --full
""")
    add_input(A, "name", help="zip path or name in this folder or archive/")
    A.add_argument("--apply", action="store_true", help="write the files (the current code is saved in archive/ first)")
    A.add_argument("--full", action="store_true", help="the database folder too; stops if that database exists already")
    Args = A.parse_args(Argv)
    File = find_zip(Args.name, ROOT)
    if File is None:
        print(f"STOP: {Args.name} not found here or in archive/")
        return 1
    try:
        with zipfile.ZipFile(File) as Z:
            Bad = Z.testzip()
            if Bad:
                raise zipfile.BadZipFile(f"damaged at {Bad}")
            P = plan(Z, ROOT, Args.full)
            for Key, Text in (("new", "New"), ("changed", "Changed"), ("database", "Database"), ("skipped", "In the zip, left out without --full"),
                              ("extra", "In the folder but not in the zip, left alone")):
                if P[Key]:
                    print(f"{Text} ({len(P[Key])}): " + ", ".join(P[Key]))
            print(f"The same: {len(P['same'])}")
            if P["problems"]:
                print("STOP, nothing written:\n  " + "\n  ".join(P["problems"]))
                return 1
            Todo = P["new"] + P["changed"] + P["database"]
            if not Todo:
                print("Nothing to do.")
                return 0
            Need, Free = sum(Z.getinfo(N).file_size for N in Todo), shutil.disk_usage(ROOT).free
            if Free < Need:
                print(f"STOP, nothing written: needs {Need / 1e9:.1f} GB free, there is {Free / 1e9:.1f} GB")
                return 1
            if not Args.apply:
                print("Dry run: nothing written. Add --apply to write.")
                return 0
            with dl_ops.run_lock(ROOT / "download.lock", 12.0, print):
                if P["changed"]:
                    Save = ROOT / "archive" / ut_pack.default_name()
                    if Save.exists():
                        print(f"STOP, nothing written: archive/{Save.name} exists already; try again")
                        return 1
                    Save.parent.mkdir(exist_ok=True)
                    ut_pack.pack(Save, ut_pack.wanted(ROOT), ROOT)
                    print(f"Current code saved: archive/{Save.name}")
                write(Z, Todo, ROOT)
            print(f"Written: {len(Todo)} file(s).")
            return 0
    except (zipfile.BadZipFile, dl_ops.LockError, OSError) as Exc:
        print(f"STOP: {Exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
