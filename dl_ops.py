"""dl_ops.py - run lock, backups, housekeeping, log file."""
from __future__ import annotations
import errno
import os
import shutil
import sqlite3
import sys
import time
import socket
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dl_db import FMT, DEFAULT_SETTINGS
VERSION = "1.2.0"
DESCRIPTION = "Daily/15-minute price download, validation and repair into SQLite (Yahoo, with Stooq/FT/AlphaVantage/AKShare fallbacks)."
class LockError(Exception):
    pass
def pid_alive(Pid: int) -> bool:
    """True if a process with this id exists. Never signals it (os.kill(pid, 0) sends Ctrl+C on Windows)."""
    if os.name == "nt":
        import ctypes
        K = ctypes.windll.kernel32
        H = K.OpenProcess(0x1000, False, int(Pid))
        if not H:
            return K.GetLastError() == 5
        Code = ctypes.c_ulong()
        Ok = K.GetExitCodeProcess(H, ctypes.byref(Code))
        K.CloseHandle(H)
        return bool(Ok) and Code.value == 259
    try:
        os.kill(int(Pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
@contextmanager
def _run_lock_file(Path_: Path, StaleHours: float = 12.0, Log=print):
    """Exclusive lock with a heartbeat so long legitimate runs never become stale."""
    Path_ = Path(Path_)
    Host = socket.gethostname()
    for _ in range(2):
        try:
            Fd = os.open(str(Path_), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(Fd, f"host {Host} pid {os.getpid()} started {datetime.now(timezone.utc).strftime(FMT)} UTC\n".encode())
            os.close(Fd)
            break
        except FileExistsError:
            try:
                Age = (time.time() - Path_.stat().st_mtime) / 3600.0
            except FileNotFoundError:
                continue
            if Age < StaleHours:
                raise LockError(f"{Path_.name} exists ({Age:.1f} h old): another run is active. "
                                f"If you are sure none is, delete the file.")
            # A stale lock from this computer may still belong to a live process.
            try:
                Text = Path_.read_text().strip().split()
                if len(Text) >= 4 and Text[0] == "host" and Text[1] == Host and Text[2] == "pid":
                    Pid = int(Text[3])
                    if pid_alive(Pid):
                        raise LockError(f"{Path_.name} belongs to a running process {Pid}")
            except (OSError, ValueError):
                pass
            Log(f"Old lock ({Age:.1f} h) from a crashed run replaced.")
            Path_.unlink(missing_ok=True)
    else:
        raise LockError("could not take the run lock")
    # Check the identity before touching the file: do not refresh or unlink a lock
    # another process may have acquired in the meantime.
    Inode = Path_.stat().st_ino
    Stop = threading.Event()
    def Heartbeat():
        while not Stop.wait(max(1.0, min(StaleHours * 3600 / 4, 60.0))):
            try:
                if Path_.stat().st_ino != Inode:
                    break
                os.utime(Path_, None)
            except FileNotFoundError:
                break
    Worker = threading.Thread(target=Heartbeat, daemon=True)
    Worker.start()
    try:
        yield
    finally:
        Stop.set()
        Worker.join(timeout=1.0)
        try:
            if Path_.stat().st_ino == Inode:
                Path_.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def run_lock(Path_: Path, StaleHours: float = 12.0, Log=print):
    """Serialize lock-file recovery with an OS lock. The guard file stays on disk."""
    Path_ = Path(Path_)
    Guard = Path_.with_name(Path_.name + ".guard")
    with Guard.open("a+b") as Handle:
        Handle.seek(0)
        flock_held = False
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(Handle.fileno(), msvcrt.LK_NBLCK, 1)
                flock_held = True
            else:
                import fcntl
                fcntl.flock(Handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                flock_held = True
        except OSError as Exc:
            if Exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                raise LockError(f"Another run holds {Guard.name}.") from Exc
            if Exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
            Log(f"Warning: {Guard.name} flock unsupported (errno={Exc.errno}); falling back.")
        try:
            with _run_lock_file(Path_, StaleHours, Log):
                yield
        finally:
            if flock_held:
                Handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(Handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(Handle.fileno(), fcntl.LOCK_UN)


def backup_db(Conn: sqlite3.Connection, Dir: Path, Stem: str = "datalayer", Keep: int = 3, Now: datetime | None = None) -> Path:
    """Consistent copy of the live database (SQLite backup API), then prune to the newest Keep."""
    Dir = Path(Dir)
    Dir.mkdir(parents=True, exist_ok=True)
    Time = Now or datetime.now(timezone.utc)
    Time = Time.replace(tzinfo=timezone.utc) if Time.tzinfo is None else Time.astimezone(timezone.utc)
    Stamp = Time.strftime("%Y%m%d_%H%M%S")
    Base = Dir / f"{Stem}_backup_{Stamp}"
    for N in range(10000):
        Dest = Base.with_name(Base.name + (f"_{N:04d}" if N else "") + ".sqlite")
        try:
            with Dest.open("xb"):
                pass
            break
        except FileExistsError:
            continue
    else:
        raise OSError("Too many backups with the same timestamp")
    Target = sqlite3.connect(str(Dest))
    try:
        Conn.backup(Target)
    finally:
        Target.close()
    Old = sorted(Dir.glob(f"{Stem}_backup_*.sqlite"))
    for F in Old[: max(0, len(Old) - max(1, Keep))]:
        F.unlink()
    return Dest
def backup_if_due(Conn, Dir: Path, Stem: str, Keep: int, EveryHours: float, Now: datetime | None = None):
    """Back up unless a backup newer than EveryHours exists. Returns the new path, or None when none was needed."""
    Dir = Path(Dir)
    if EveryHours <= 0:
        return None
    Have = sorted(Dir.glob(f"{Stem}_backup_*.sqlite")) if Dir.exists() else []
    if Have and (time.time() - Have[-1].stat().st_mtime) / 3600.0 < EveryHours:
        return None
    return backup_db(Conn, Dir, Stem, Keep, Now)
def housekeeping(Conn: sqlite3.Connection, S, Now: datetime | None = None) -> dict:
    """Trim the logs. Price rows, bars_archive and audit_log are never deleted."""
    Cut = ((Now or datetime.now(timezone.utc)) - timedelta(days=S.i("log_keep_days"))).strftime(FMT)
    with Conn:
        A = Conn.execute("DELETE FROM fetch_log WHERE run_utc < ?", (Cut,)).rowcount
        B = Conn.execute("DELETE FROM issues WHERE created_utc < ?", (Cut,)).rowcount
    return {"fetch_log_deleted": A, "issues_deleted": B}
class Tee:
    """Print to the screen and to a log file."""
    def __init__(self, File: Path):
        File = Path(File)
        File.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(File, "a", encoding="utf-8")
        self.live = False  # a progress bar is on the current screen line
    def bar(self, Text: str) -> None:
        """Redraw one screen line in place. Screen only (not the log); does nothing when output is not a terminal."""
        if not sys.stdout.isatty():
            return
        Width = max(shutil.get_terminal_size((80, 20)).columns - 1, 20)
        print("\r" + Text[:Width].ljust(Width), end="", flush=True)
        self.live = True
    def __call__(self, *Args) -> None:
        Text = " ".join(str(A) for A in Args)
        if self.live:  # start the message on a clean line
            print("\r" + " " * (shutil.get_terminal_size((80, 20)).columns - 1) + "\r", end="")
            self.live = False
        print(Text, flush=True)
        self.f.write(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')}Z {Text}\n")
        self.f.flush()
    def close(self) -> None:
        self.f.close()
SUMMARY_KEYS = ("request_delay_1d", "request_delay_15m", "pace_from_reply", "adapt_slow_s", "adapt_factor", "adapt_max_delay_s", "retries", "max_consecutive_failures", "full_days_1d", "max_history_1d", "full_days_15m", "max_history_15m", "overlap_days_1d",
                "repair_max_attempts", "dormant_after_days", "fallback_max_calls_per_run", "allowed_units")
def banner(Settings, Info: dict) -> list[str]:
    """Header lines (layout 2): version, run options, settings, changed settings, fallback order, keys."""
    Rule = "=" * 60
    L = ["", Rule, "", f"Download layer v{VERSION}", "", "Run:",
         f"  Python: {Info.get('python', '?')}",
         f"  DB: {Info.get('db', '?')}",
         f"  Interval: {Info.get('interval', '?')}",
         f"  Tickers: {Info.get('tickers', '?')}",
         f"  Force: {Info.get('force', False)}",
           f"  Daily backfill days: {Info.get('backfill_days') or 'none'}",
         f"  Time limit: {Info.get('max_minutes') or 'none'}",
         f"  Mode: {Info.get('mode', 'download')}",
         "", "Settings:"]
    L += [f"  {K} = {Settings.d.get(K)}" for K in SUMMARY_KEYS if K in Settings.d]
    Changed = [f"{K}={V}" for K, V in sorted(Settings.d.items())
               if K in DEFAULT_SETTINGS and str(V) != DEFAULT_SETTINGS[K][0]]
    L += ["", "Changed from default:"] + ([f"  {C}" for C in Changed] if Changed else ["  none"]) + ["", "Fallback order:"]
    for K in sorted(Settings.d):
        if K.startswith("fallback_order"):
            L.append(f"  {K[len('fallback_order'):].lstrip('_')}:")
            L += [f"    {N.strip()}" for N in str(Settings.d.get(K, "")).split(",") if N.strip()]
    L += ["", "Keys:"]
    for N in ("STOOQ_API_KEY", "AV_API_KEY", "TWELVEDATA_API_KEY", "EODHD_API_KEY"):
        L.append(f"  {N}={'set' if Info.get('keys', {}).get(N) else 'not set'}")
    L += ["", Rule, ""]
    return L
def progress_line(N: int, Total: int, Ticker: str, Source: str, This: float, Elapsed: float,
                  Api: float | None = None, Idle: float | None = None, Sleep: float | None = None,
                  Db: float | None = None) -> str:
    # 98/934 CI, YAHOO, API: 0.3s, Idle Work: 0.2s, Sleep: 0.1s, DB: 0.1s, Tick: 0.7 s, Est. Left: 8m20s
    def Fmt(X: float) -> str:
        S = int(round(X))
        if S >= 3600:
            return f"{S // 3600}h{S % 3600 // 60:02d}m{S % 60:02d}s"
        return f"{S // 60}m{S % 60:02d}s" if S >= 60 else f"{S}s"
    Left = Fmt(Elapsed / N * (Total - N)) if N >= 5 and Total > N else "--"
    if Api is None:
        return f"{N}/{Total} {Ticker}, {Source}, Tick Time: {This:.1f} s, Est. Left: {Left}"
    D = f"DB: {Db:.1f}s, " if Db is not None else ""
    return f"{N}/{Total} {Ticker}, {Source}, API: {Api:.1f}s, Idle Work: {Idle or 0.0:.1f}s, Sleep: {Sleep or 0.0:.1f}s, {D}Tick: {This:.1f} s, Est. Left: {Left}"
