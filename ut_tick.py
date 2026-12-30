"""ut_tick.py - utility for price bars (ticks): export suspect rows, fix them by hand, import the fixes, and DROP rows (hard delete).

  python ut_tick.py --export --out bad_rows.csv [--tickers WEIR.L,AIGC.L] [--codes BAD_TICK,UNIT_ERROR] [--interval 1d]      rows with a problem code
  python ut_tick.py --export --any --tickers MNTN.L [--from 2026-12-01 --to 2026-12-24 | --last 30] [--interval 1d|15m]  ANY bars of those tickers
  (edit bad_rows.csv: fill Fix_Action and the Fix_* cells)
  python ut_tick.py --import --file bad_rows.csv              dry run: shows what would change, writes nothing
  python ut_tick.py --import --file bad_rows.csv --apply  backs up the database, applies, writes the audit log

  python ut_tick.py --drop --tickers WEIR.L --from 2026-12-01 --to 2026-12-24 [--interval 1d|15m]    dry run: lists what would be deleted
  python ut_tick.py --drop --tickers WEIR.L --from 2026-12-24 --apply                                 delete (from that date on)
  python ut_tick.py --drop --tickers WEIR.L --all --apply --yes-really                                delete the WHOLE history of the ticker
  python ut_tick.py --drop ... --force        also delete rows marked MANUAL / MANUAL_EXCLUDED (refused without it)

  python ut_tick.py --reset --tickers AIE.L --from 2026-12-21 --to 2026-12-21 [--interval 1d|15m] [--codes DAILY_15M_RANGE,BAD_TICK] [--retry]   dry run
  python ut_tick.py --reset ... --apply       clear the row state WITHOUT marking the bars MANUAL (values and source are not touched)
  python ut_tick.py --reset ... --force       also reset rows marked MANUAL / MANUAL_EXCLUDED

Fix_Action:
  FIX      replace the cells you filled in (blank Fix_* cells keep the current value). Same units as the
           *_Raw columns (pence for GBp tickers). A new Close without Fix_Adj_Close_Raw scales Adj Close by
           the same ratio.
  ACCEPT   the value is right (a real spike): the row is marked MANUAL and the rules leave it alone.
  EXCLUDE  the row is unusable: marked MANUAL_EXCLUDED (kept, never used).
  DROP     delete the row (hard delete).
A fixed row gets Source MANUAL: later downloads never overwrite it. Every change is in audit_log with the old
values, so nothing is lost. Neighbouring rows are re-checked at the next download run.

RESET and the reset command: for bars in a date range it clears row_codes (all of them, or only --codes), repair_attempts and retry_after_utc, and marks
the ticker dirty so the rules look at the bars again at the next download run. With --retry the codes stay and only repair_attempts / retry_after_utc are
cleared, so the downloader tries to repair the bars again. Prices, volume and Source are NOT changed and the bars are NOT protected (no MANUAL): if the
values are still wrong the rules flag them again, and a download may replace them. Rows with MANUAL / MANUAL_EXCLUDED are skipped unless --force.
Every reset row is written to audit_log (action RESET). Writing needs the download lock and makes a full backup first.

DROP and the drop command: the rows are copied to bars_archive (reason DROPPED) and to audit_log, then deleted; the indicator values of
the later rows of that ticker are cleared and marked for recalculation (also for tickers that use it as benchmark); the validation
state is marked dirty. Without --interval both intervals (1d and 15m) are dropped. Dates are compared on the first 10 characters of
the bar timestamp (--from inclusive, --to inclusive); without --from/--to, --all is required. A dropped bar is NOT protected: a later
download may fetch it again (the newest days, or a gap inside the history), and a dropped whole history is downloaded again unless the
ticker is excluded (ut_ticker.py). Existing scan snapshots are never changed. Writing needs the download lock and makes a full backup first.
"""
import sys
from ut_cli import HelpParser, add_input
import argparse
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import dl_db
import dl_ops
from dl_db import FMT, load_bars, replace_bars, mark_dirty
from dl_validate import ohlc_valid, split_codes

DEFAULT_CODES = ("BAD_TICK", "UNIT_ERROR", "INVALID_OHLC", "INVALID_VOLUME", "NO_DOWNLOAD",
                 "REPAIR_FAILED", "QUARANTINED", "WEEKEND", "FLAT_ZERO_VOL", "DAILY_15M_RANGE")
RAW = ["open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw"]
FIXCOL = {"open_raw": "Fix_Open_Raw", "high_raw": "Fix_High_Raw", "low_raw": "Fix_Low_Raw",
          "close_raw": "Fix_Close_Raw", "adj_close_raw": "Fix_Adj_Close_Raw", "volume": "Fix_Volume"}
ACTIONS = ("FIX", "ACCEPT", "EXCLUDE", "DROP")
HEAD = (["Ticker", "Interval", "Ts", "Row_Codes", "Source", "Repair_Attempts", "Price_Unit",
         "Open_Raw", "High_Raw", "Low_Raw", "Close_Raw", "Adj_Close_Raw", "Volume",
         "Prev_Close_Raw", "Next_Close_Raw", "Move_From_Prev_Pct", "Move_To_Next_Pct"]
        + ["Fix_Action"] + list(FIXCOL.values()) + ["Fix_Note"])


def _ts_key(Ts) -> tuple:
    T = pd.to_datetime(str(Ts), utc=True, errors="coerce")
    return (0, T.value, "") if not pd.isna(T) else (1, 0, str(Ts))


def export_rows(Conn, Out: Path, Tickers=None, Codes=DEFAULT_CODES, Interval=None, Any=False, Start: str = "", End: str = "", Last: int = 30) -> int:
    """Default: only rows carrying one of the problem Codes. Any=True: every bar of the named Tickers (required) in Start..End (first 10 characters
    of ts, inclusive), or the newest Last bars of each ticker/interval when neither date is given; Interval defaults to 1d."""
    if Any and not Tickers:
        raise ValueError("--any needs --tickers")
    if Any and not Interval:
        Interval = "1d"
    Sql = "SELECT DISTINCT ticker, interval FROM bars WHERE " + ("1=1" if Any else "row_codes <> ''")
    Args = []
    if Interval:
        Sql += " AND interval=?"
        Args.append(Interval)
    Pairs = [(R[0], R[1]) for R in Conn.execute(Sql, Args)]
    if Tickers:
        Pairs = [P for P in Pairs if P[0] in set(Tickers)]
    Want, Rows = set(Codes), []
    for T, I in sorted(Pairs):
        B = load_bars(Conn, T, I)
        Prev, Nxt = B["close_raw"].shift(1), B["close_raw"].shift(-1)
        if Any:
            D = [str(X)[:10] for X in B.index]
            Hit = [(not Start or X >= Start) and (not End or X <= End) for X in D]
            if not Start and not End:
                Hit = [Pos >= len(D) - Last for Pos in range(len(D))]
        else:
            Hit = [bool(Want & set(split_codes(V))) for V in B["row_codes"]]
        for Pos in np.flatnonzero(Hit):
            R = B.iloc[Pos]
            C = R["close_raw"]
            Rows.append([T, I, B.index[Pos], R["row_codes"], R["source"], int(R["repair_attempts"]), R["price_unit"],
                         R["open_raw"], R["high_raw"], R["low_raw"], C, R["adj_close_raw"], R["volume"],
                         Prev.iloc[Pos], Nxt.iloc[Pos],
                         round((C / Prev.iloc[Pos] - 1) * 100, 2) if Prev.iloc[Pos] else "",
                         round((Nxt.iloc[Pos] / C - 1) * 100, 2) if C else "",
                         "", "", "", "", "", "", "", ""])
    Rows.sort(key=lambda R: (R[0], R[1], _ts_key(R[2])))      # ticker, interval, then time (parsed, not text order)
    pd.DataFrame(Rows, columns=HEAD).to_csv(Out, index=False)
    return len(Rows)


def _num(V):
    if V is None or (isinstance(V, float) and np.isnan(V)) or str(V).strip() == "":
        return None
    return float(str(V).strip().replace(",", ""))


def _move(B, Ts, Close) -> str:
    """Move of the new close from the last usable close before it, for the dry run: a wrong price or a pounds/pence mix-up shows at once."""
    Skip = ("MANUAL_EXCLUDED", "QUARANTINED", "REPAIR_FAILED", "FAULT_DATE")
    Prev = B.iloc[:B.index.get_loc(Ts)].tail(15)
    Prev = [C for C, V in zip(Prev["close_raw"], Prev["row_codes"]) if C and not pd.isna(C) and not set(Skip) & set(split_codes(V))]
    return f"   [close {(Close / Prev[-1] - 1) * 100:+.1f}% from the bar before]" if Prev and Close and not pd.isna(Close) else ""


def plan_fixes(Conn, Csv: Path, S):
    """Check every filled-in row. Returns (accepted plans, rejected list of (line, reason))."""
    F = pd.read_csv(Csv, dtype=str, keep_default_na=False)
    Need = {"Ticker", "Interval", "Ts", "Fix_Action"}
    if not Need <= set(F.columns):
        raise ValueError(f"{Csv} is missing columns {sorted(Need - set(F.columns))}")
    Plans, Bad, Cache = [], [], {}
    for N, Row in enumerate(F.itertuples(index=False), start=2):
        D = Row._asdict()
        Act = D["Fix_Action"].strip().upper()
        if not Act:
            continue
        Key = (D["Ticker"].strip().upper(), D["Interval"].strip(), D["Ts"].strip())
        if Act not in ACTIONS:
            Bad.append((N, f"{Key}: Fix_Action '{Act}' is not one of {ACTIONS}"))
            continue
        if Key[:2] not in Cache:
            Cache[Key[:2]] = load_bars(Conn, *Key[:2])
        B = Cache[Key[:2]]
        if Key[2] not in B.index:
            Bad.append((N, f"{Key}: row not found"))
            continue
        Old = B.loc[Key[2]]
        New = {C: Old[C] for C in RAW + ["volume"]}
        if Act == "DROP":
            Plans.append({"line": N, "key": Key, "action": Act, "old": Old, "new": None, "note": D.get("Fix_Note", "")})
            continue
        if Act == "FIX":
            try:
                Given = {C: _num(D.get(FIXCOL[C], "")) for C in FIXCOL}
            except ValueError as Exc:
                Bad.append((N, f"{Key}: not a number ({Exc})"))
                continue
            if all(V is None for V in Given.values()):
                Bad.append((N, f"{Key}: FIX with no Fix_* value"))
                continue
            for C, V in Given.items():
                if V is not None:
                    New[C] = V
            if Given["close_raw"] is not None and Given["adj_close_raw"] is None and Old["close_raw"]:
                New["adj_close_raw"] = Old["adj_close_raw"] * Given["close_raw"] / Old["close_raw"]
            Scale = 100.0 if Old["price_unit"] == "GBp" else 1.0
            O, H, L, C = (pd.Series([New[X] / Scale]) for X in ("open_raw", "high_raw", "low_raw", "close_raw"))
            Vol = New["volume"]
            if not bool(ohlc_valid(O, H, L, C, S.f("ohlc_tolerance")).iloc[0]) or Vol is None or Vol < 0:
                Bad.append((N, f"{Key}: the fixed values are not a valid bar (check High >= Open/Close >= Low, volume >= 0)"))
                continue
        Plans.append({"line": N, "key": Key, "action": Act, "old": Old, "new": New, "note": D.get("Fix_Note", ""), "move": _move(B, Key[2], New["close_raw"])})
    return Plans, Bad


def apply_fixes(Conn, Csv: Path, S, Apply: bool = False, BackupTo: Path | None = None, Log=print):
    Plans, Bad = plan_fixes(Conn, Csv, S)
    for Line, Why in Bad:
        Log(f"  line {Line} REJECTED: {Why}")
    for P in Plans:
        if P["action"] == "DROP":
            Log(f"  line {P['line']} DROP {P['key']}: the row is deleted (close {P['old']['close_raw']:g}, source {P['old']['source']}, codes '{P['old']['row_codes']}')")
            continue
        Log(f"  line {P['line']} {P['action']} {P['key']}: " + (", ".join(
            f"{C} {P['old'][C]:g} -> {P['new'][C]:g}" for C in RAW + ['volume'] if P['new'][C] != P['old'][C]) or "no value change") + (P["move"] if P["action"] == "FIX" else ""))
    if not Apply:
        Log(f"Dry run: {len(Plans)} change(s) ready, {len(Bad)} rejected. Nothing written. Add --apply to write.")
        return len(Plans), len(Bad)
    if not Plans:
        Log("Nothing to apply.")
        return 0, len(Bad)
    if BackupTo is not None:
        Dest = sqlite3.connect(str(BackupTo))
        Conn.backup(Dest)
        Dest.close()
        Log(f"Backup written: {BackupTo}")
    Now = datetime.now(timezone.utc).strftime(FMT)
    ByPair, Drops = {}, {}
    for P in Plans:
        (Drops if P["action"] == "DROP" else ByPair).setdefault(P["key"][:2], []).append(P)
    for (T, I), Group in ByPair.items():
        B = load_bars(Conn, T, I)
        Audit, Earliest = [], None
        for P in Group:
            Ts, Old = P["key"][2], P["old"]
            Scale = 100.0 if Old["price_unit"] == "GBp" else 1.0
            for C in RAW:
                B.at[Ts, C] = P["new"][C]
                B.at[Ts, C.replace("_raw", "")] = P["new"][C] / Scale
            B.at[Ts, "volume"] = P["new"]["volume"]
            B.at[Ts, "row_codes"] = "MANUAL_EXCLUDED" if P["action"] == "EXCLUDE" else "MANUAL"
            B.at[Ts, "source"] = "MANUAL"
            B.at[Ts, "downloaded_utc"] = Now
            B.at[Ts, "retry_after_utc"] = ""
            B.at[Ts, "repair_attempts"] = 0
            Audit.append((Now, T, I, Ts, P["action"], P["note"], Csv.name,
                          json.dumps({C: Old[C] for C in RAW + ["volume", "row_codes", "source"]}, default=str),
                          json.dumps({C: P["new"][C] for C in RAW + ["volume"]} | {"row_codes": B.at[Ts, "row_codes"]}, default=str)))
            Earliest = Ts if Earliest is None else min(Earliest, Ts)
        mark_dirty(Conn, T, I, Earliest)
        replace_bars(Conn, T, I, B)
        with Conn:
            Conn.executemany("INSERT INTO audit_log (utc,ticker,interval,ts,action,note,file,old_values,new_values) "
                             "VALUES (?,?,?,?,?,?,?,?,?)", Audit)
    for (T, I), Group in Drops.items():
        drop_bars(Conn, T, I, [P["key"][2] for P in Group], Now, Csv.name, "; ".join(sorted({P["note"] for P in Group if P["note"]})), Log)
    Log(f"Applied {len(Plans)} change(s), {len(Bad)} rejected. Neighbouring rows are re-checked at the next download run.")
    return len(Plans), len(Bad)


LOCKED_RE = re.compile(r"(?:^|;)MANUAL(?:_EXCLUDED)?(?:;|$)")


def _in_range(From: str, To: str):
    Sql, Args = "", []
    if From:
        Sql += " AND substr(ts,1,10)>=?"
        Args.append(From)
    if To:
        Sql += " AND substr(ts,1,10)<=?"
        Args.append(To)
    return Sql, Args


def select_rows(Conn, Ticker: str, Interval: str, From: str = "", To: str = "") -> list:
    """(ts, source, row_codes) of the bars of Ticker/Interval inside the date range, oldest first. Interval '' = every interval present."""
    Sql, Args = _in_range(From, To)
    Base = "SELECT interval, ts, source, row_codes FROM bars WHERE ticker=?" + (" AND interval=?" if Interval else "")
    return [tuple(R) for R in Conn.execute(Base + Sql + " ORDER BY interval, ts", [Ticker] + ([Interval] if Interval else []) + Args)]


def drop_bars(Conn, Ticker: str, Interval: str, Tss: list, Now: str, File: str = "", Note: str = "", Log=print) -> int:
    """Hard delete of the given bars in ONE transaction: copy to bars_archive (reason DROPPED), audit_log rows, delete, clear the indicator values of
    the later rows and mark recalculation (the ticker and tickers using it as benchmark), mark the validation state dirty. A whole history that is
    removed also resets validation_state / indicator_state of that ticker and interval. Returns the number of rows deleted."""
    Tss = sorted(set(Tss))
    if not Tss:
        return 0
    Cols = dl_db.indicator_columns(Conn) if Interval in dl_db.INDICATOR_INTERVALS else []
    Has = dl_db._has_table
    Reason = "DROPPED" + (f": {Note}" if Note else "")
    with Conn:
        Old = {}
        for K in range(0, len(Tss), 400):
            Chunk = Tss[K:K + 400]
            Mark = ",".join("?" * len(Chunk))
            for R in Conn.execute(f"SELECT ts,{','.join(RAW)},volume,row_codes,source FROM bars WHERE ticker=? AND interval=? AND ts IN ({Mark})", [Ticker, Interval] + Chunk):
                Old[R[0]] = {C: R[N + 1] for N, C in enumerate(RAW + ["volume", "row_codes", "source"])}
            Conn.execute("INSERT INTO bars_archive (ticker, interval, ts," + ",".join(dl_db.BAR_COLUMNS) + ", replaced_utc, reason) "
                         "SELECT ticker, interval, ts," + ",".join(dl_db.BAR_COLUMNS) + f", ?, ? FROM bars WHERE ticker=? AND interval=? AND ts IN ({Mark})",
                         [Now, Reason, Ticker, Interval] + Chunk)
            Conn.execute(f"DELETE FROM bars WHERE ticker=? AND interval=? AND ts IN ({Mark})", [Ticker, Interval] + Chunk)
        Conn.executemany("INSERT INTO audit_log (utc,ticker,interval,ts,action,note,file,old_values,new_values) VALUES (?,?,?,?,?,?,?,?,?)",
                         [(Now, Ticker, Interval, T, "DROP", Note, File, json.dumps(Old.get(T, {}), default=str), "") for T in Tss])
        First = Tss[0]
        if Cols:
            Conn.execute("UPDATE bars SET " + ",".join(f'"{C}"=NULL' for C in Cols) + " WHERE ticker=? AND interval=? AND ts>=?", (Ticker, Interval, First))
        Left = Conn.execute("SELECT COUNT(*) FROM bars WHERE ticker=? AND interval=?", (Ticker, Interval)).fetchone()[0]
        if Left == 0:
            Conn.execute("DELETE FROM validation_state WHERE ticker=? AND interval=?", (Ticker, Interval))
            if Has(Conn, "indicator_state"):
                Conn.execute("DELETE FROM indicator_state WHERE ticker=? AND interval=?", (Ticker, Interval))
                if Cols:
                    dl_db.mark_indicators_dirty(Conn, *dl_db.MARKET_KEY, First)       # the day averages lose this ticker
        else:
            Conn.execute("INSERT INTO validation_state (ticker, interval, rules_hash, dirty_from) VALUES (?,?,'',?) ON CONFLICT(ticker, interval) DO UPDATE SET "
                         "dirty_from = CASE WHEN validation_state.dirty_from = '' OR excluded.dirty_from < validation_state.dirty_from "
                         "THEN excluded.dirty_from ELSE validation_state.dirty_from END", (Ticker, Interval, First))
            if Cols:
                dl_db.mark_indicators_dirty(Conn, Ticker, Interval, First)
        if Cols:                                                  # as replace_bars: indicators exist for the daily interval only
            for (Dep,) in Conn.execute("SELECT ticker FROM tickers WHERE benchmark=? AND ticker<>?", (Ticker, Ticker)).fetchall():
                dl_db.mark_indicators_dirty(Conn, Dep, Interval, First)
    Log(f"  dropped {len(Tss)} bar(s) of {Ticker} {Interval} ({Tss[0][:10]} .. {Tss[-1][:10]}); {Left} left")
    return len(Tss)


def drop_command(Conn, Tickers: list, Interval: str = "", From: str = "", To: str = "", All: bool = False, Apply: bool = False,
                 Force: bool = False, YesReally: bool = False, Note: str = "", BackupFn=None, Log=print) -> int:
    """Dry run unless Apply. Returns the number of bars deleted (or that would be). Raises ValueError for a request that is not allowed."""
    if not Tickers:
        raise ValueError("--tickers is required")
    if Interval not in ("", "1d", "15m"):
        raise ValueError("--interval must be 1d or 15m (default: both)")
    for D in (From, To):
        if D and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", D):
            raise ValueError(f"dates must look like 2026-12-24, got {D!r}")
    if From and To and From > To:
        raise ValueError("--from is after --to")
    if All and (From or To):
        raise ValueError("--all cannot be combined with --from/--to")
    if not All and not (From or To):
        raise ValueError("give --from and/or --to, or --all for the whole history")
    Plan, Refused, Total = {}, [], 0
    for T in Tickers:
        Rows = select_rows(Conn, T, Interval, From, To)
        if not Rows:
            Log(f"{T}: no bars in that range")
            continue
        for I in sorted({R[0] for R in Rows}):
            Mine = [R for R in Rows if R[0] == I]
            Locked = [R[1] for R in Mine if R[2] == "MANUAL" or LOCKED_RE.search(R[3] or "")]
            Log(f"{T} {I}: {len(Mine)} bar(s) {Mine[0][1][:10]} .. {Mine[-1][1][:10]}" + (f", {len(Locked)} of them MANUAL/MANUAL_EXCLUDED" if Locked else ""))
            if Locked and not Force:
                Refused.append(f"{T} {I}")
                continue
            Plan[(T, I)] = [R[1] for R in Mine]
            Total += len(Mine)
    for R in Refused:
        Log(f"  REFUSED {R}: it contains MANUAL rows (add --force to delete them too)")
    if All and Apply and not YesReally and Plan:
        raise ValueError("deleting a whole history needs --yes-really")
    if not Apply:
        Log(f"Dry run: {Total} bar(s) would be deleted. Nothing written. Add --apply to delete. A dropped bar is not protected: a later download may fetch it again.")
        return Total
    if not Plan:
        Log("Nothing to delete.")
        return 0
    if BackupFn is not None:
        Log(f"Backup: {BackupFn()}")
    Now = datetime.now(timezone.utc).strftime(FMT)
    Done = sum(drop_bars(Conn, T, I, Tss, Now, "drop", Note, Log) for (T, I), Tss in Plan.items())
    Log(f"Deleted {Done} bar(s); copies are in bars_archive (reason DROPPED) and audit_log. Indicators of the later rows are marked for recalculation. "
        "A later download may fetch dropped bars again; exclude the ticker in ut_ticker.py to keep it out.")
    return Done


def reset_command(Conn, Tickers: list, Interval: str = "1d", From: str = "", To: str = "", Codes=(), Retry: bool = False,
                  Apply: bool = False, Force: bool = False, Note: str = "", BackupFn=None, Log=print) -> int:
    """Clear the row state of bars in a date range WITHOUT marking them MANUAL: row_codes (all, or only Codes), repair_attempts, retry_after_utc.
    Retry=True keeps the codes and only clears repair_attempts / retry_after_utc (the downloader repairs the bars again). Values and source stay.
    MANUAL / MANUAL_EXCLUDED rows are skipped unless Force. Dry run unless Apply. Returns the number of bars reset (or that would be)."""
    if not Tickers:
        raise ValueError("--tickers is required")
    if Interval not in ("1d", "15m"):
        raise ValueError("--interval must be 1d or 15m")
    for D in (From, To):
        if D and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", D):
            raise ValueError(f"dates must look like 2026-12-24, got {D!r}")
    if not (From or To):
        raise ValueError("give --from and/or --to")
    if From and To and From > To:
        raise ValueError("--from is after --to")
    if Retry and Codes:
        raise ValueError("--retry keeps the codes, so it cannot be combined with --codes")
    Plan, Total = {}, 0
    for T in Tickers:
        B = load_bars(Conn, T, Interval)
        if B.empty:
            Log(f"{T}: no {Interval} bars")
            continue
        for Pos, Ts in enumerate(B.index):
            D = str(Ts)[:10]
            if (From and D < From) or (To and D > To):
                continue
            Cur = split_codes(B["row_codes"].iloc[Pos])
            Attempts = int(B["repair_attempts"].iloc[Pos])
            Wait = str(B["retry_after_utc"].iloc[Pos] or "")
            if LOCKED_RE.search(";".join(Cur)) or B["source"].iloc[Pos] == "MANUAL":
                if Cur or Attempts or Wait:
                    if not Force:
                        Log(f"  skipped {T} {Interval} {D}: MANUAL row (add --force)")
                        continue
            Keep = list(Cur) if Retry else [C for C in Cur if Codes and C not in Codes]
            if Keep == Cur and not Attempts and not Wait:
                continue
            Plan.setdefault(T, []).append((Ts, Cur, Keep, Attempts, Wait))
            Log(f"  {T} {Interval} {D}: codes '{';'.join(Cur)}' -> '{';'.join(Keep)}', repair_attempts {Attempts} -> 0" + (", retry_after cleared" if Wait else ""))
            Total += 1
    if not Apply:
        Log(f"Dry run: {Total} bar(s) would be reset. Nothing written. Add --apply to write.")
        return Total
    if not Plan:
        Log("Nothing to reset.")
        return 0
    if BackupFn is not None:
        Log(f"Backup: {BackupFn()}")
    Now = datetime.now(timezone.utc).strftime(FMT)
    for T, Items in Plan.items():
        B = load_bars(Conn, T, Interval)
        Audit = []
        for Ts, Cur, Keep, Attempts, Wait in Items:
            Audit.append((Now, T, Interval, str(Ts), "RESET", Note, "reset",
                          json.dumps({"row_codes": ";".join(Cur), "repair_attempts": Attempts, "retry_after_utc": Wait}),
                          json.dumps({"row_codes": ";".join(Keep), "repair_attempts": 0, "retry_after_utc": ""})))
            B.at[Ts, "row_codes"] = ";".join(Keep)
            B.at[Ts, "repair_attempts"] = 0
            B.at[Ts, "retry_after_utc"] = ""
        mark_dirty(Conn, T, Interval, str(min(str(I[0]) for I in Items)))
        replace_bars(Conn, T, Interval, B)
        with Conn:
            Conn.executemany("INSERT INTO audit_log (utc,ticker,interval,ts,action,note,file,old_values,new_values) VALUES (?,?,?,?,?,?,?,?,?)", Audit)
    Log(f"Reset {Total} bar(s). Values and source are unchanged and the bars are not MANUAL; the rules look at them again at the next download run.")
    return Total


def main(Argv=None) -> int:
    A = HelpParser(description="Price bars: export suspects, import fixes, drop bars.", examples="""  python ut_tick.py --export --out bad_rows.csv
  python ut_tick.py --import --file bad_rows_reviewed.csv
  python ut_tick.py --import --file bad_rows_reviewed.csv --apply
  python ut_tick.py --drop --tickers BP.L --interval 1d --from 2024-01-01 --to 2024-01-31
  python ut_tick.py --reset --tickers BP.L --interval 1d --retry
""")
    A.add_argument("--root", default=str(Path(__file__).resolve().parent))
    A.add_argument("--db", default=dl_db.DB_NAME)
    Sub = A.add_subparsers(dest="cmd", required=True)
    E = Sub.add_parser("export", help="write suspect bars (or any bars with --any) to a csv for review", examples="  python ut_tick.py --export --out bad_rows.csv")
    E.add_argument("--out", default="bad_rows.csv", help="csv file to write (default bad_rows.csv)")
    E.add_argument("--tickers", default="", help="comma separated tickers")
    E.add_argument("--codes", default=",".join(DEFAULT_CODES), help="comma separated row codes to export (default: the suspect codes)")
    E.add_argument("--interval", default="", help="1d or 15m (with --any the default is 1d)")
    E.add_argument("--any", action="store_true", help="export ANY bars of --tickers (not only problem rows); interval 1d unless --interval; newest --last bars unless --from/--to")
    E.add_argument("--from", dest="from_", default="", help="--any: first date YYYY-MM-DD")
    E.add_argument("--to", default="", help="--any: last date YYYY-MM-DD")
    E.add_argument("--last", type=int, default=30, help="--any without dates: newest N bars per ticker/interval (default 30)")
    I = Sub.add_parser("import", help="apply FIX / ACCEPT / EXCLUDE / DROP rows from an edited csv (dry run unless --apply)", examples="""\
  python ut_tick.py --import --file bad_rows.csv
  python ut_tick.py --import --file bad_rows.csv --apply
""")
    add_input(I, "file", help="the edited csv written by --export")
    I.add_argument("--apply", action="store_true", help="write the changes (without it: dry run)")
    D = Sub.add_parser("drop", help="hard delete bars (dry run unless --apply)", examples="  python ut_tick.py --drop --tickers BP.L --interval 1d --from 2024-01-01 --to 2024-01-31")
    D.add_argument("--tickers", default="", help="comma separated")
    D.add_argument("--interval", default="", help="1d or 15m (default both)")
    D.add_argument("--from", dest="from_", default="", help="first date to delete, YYYY-MM-DD")
    D.add_argument("--to", default="", help="last date to delete, YYYY-MM-DD")
    D.add_argument("--all", action="store_true", help="the whole history of the tickers")
    D.add_argument("--apply", action="store_true", help="delete (without it: dry run)")
    D.add_argument("--force", action="store_true", help="also delete MANUAL / MANUAL_EXCLUDED rows")
    D.add_argument("--yes-really", action="store_true", help="needed with --all --apply")
    D.add_argument("--note", default="")
    R = Sub.add_parser("reset", help="clear row codes / repair state of bars WITHOUT marking them MANUAL (dry run unless --apply)", examples="  python ut_tick.py --reset --tickers BP.L --interval 1d --retry")
    R.add_argument("--tickers", default="", help="comma separated")
    R.add_argument("--interval", default="1d", help="1d (default) or 15m")
    R.add_argument("--from", dest="from_", default="", help="first date, YYYY-MM-DD")
    R.add_argument("--to", default="", help="last date, YYYY-MM-DD")
    R.add_argument("--codes", default="", help="remove only these row codes (default: all codes)")
    R.add_argument("--retry", action="store_true", help="keep the codes; only clear repair_attempts / retry_after_utc so the downloader repairs the bars again")
    R.add_argument("--apply", action="store_true", help="write (without it: dry run)")
    R.add_argument("--force", action="store_true", help="also reset MANUAL / MANUAL_EXCLUDED rows")
    R.add_argument("--note", default="")
    Args = A.parse_args(Argv)
    Root, Log = Path(Args.root), print
    DbPath = Root / Args.db
    if not DbPath.is_file():
        Log(f"Database not found: {DbPath}")
        return 1
    Conn = dl_db.connect(DbPath)
    try:
        S = dl_db.load_settings(Conn)
        Names = [T.strip().upper() for T in getattr(Args, "tickers", "").split(",") if T.strip()]
        if Args.cmd == "export":
            N = export_rows(Conn, Path(Args.out), Names or None, tuple(C.strip() for C in Args.codes.split(",") if C.strip()), Args.interval or None,
                            Args.any, Args.from_, Args.to, Args.last)
            Log(f"{N} row(s) written to {Args.out}. Fill Fix_Action (FIX / ACCEPT / EXCLUDE / DROP) and the Fix_* cells, then import.")
            return 0
        Write = getattr(Args, "apply", False)
        Backup = lambda: dl_ops.backup_db(Conn, Root / "backups", DbPath.stem, 999)
        try:
            with (dl_ops.run_lock(Root / "download.lock", S.f("lock_stale_hours"), Log) if Write else _NoLock()):
                if Args.cmd == "import":
                    apply_fixes(Conn, Path(Args.file), S, Args.apply, Backup_path(Conn, Root, DbPath) if Args.apply else None)
                elif Args.cmd == "reset":
                    reset_command(Conn, Names, Args.interval, Args.from_, Args.to, tuple(C.strip() for C in Args.codes.split(",") if C.strip()),
                                  Args.retry, Args.apply, Args.force, Args.note, Backup, Log)
                else:
                    drop_command(Conn, Names, Args.interval, Args.from_, Args.to, Args.all, Args.apply, Args.force, Args.yes_really, Args.note, Backup, Log)
        except ValueError as Exc:
            Log(f"Error: {Exc}. Nothing changed.")
            A.print_help(sys.stderr)
            return 1
        return 0
    finally:
        Conn.close()


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *Exc):
        return False


def Backup_path(Conn, Root: Path, DbPath: Path) -> Path:
    (Root / "backups").mkdir(exist_ok=True)
    return Root / "backups" / f"{DbPath.stem}_before_fixes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sqlite"


if __name__ == "__main__":
    raise SystemExit(main())
