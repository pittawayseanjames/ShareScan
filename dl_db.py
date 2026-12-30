"""dl_db.py - SQLite store for the download layer (tables, settings, load/save)."""
from __future__ import annotations
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
FMT = "%Y-%m-%d %H:%M:%S"
DB_NAME = "database/datalayer.sqlite"                                   # inside the project folder; every script uses this unless --db is given
DEFAULT_DB = str(Path(__file__).resolve().parent / DB_NAME)
def project_root(Db: str | Path) -> Path:
    """Folder that holds download.lock and backups/ for this database: the folder above database/, else the folder of the file itself."""
    Folder = Path(Db).resolve().parent
    return Folder.parent if Folder.name.lower() == "database" else Folder
def need_db(Db: str | Path) -> str:
    """The path, or stop: SQLite would otherwise make an empty database under a mistyped name."""
    if not Path(Db).is_file():
        raise SystemExit(f"Database not found: {Path(Db).resolve()}")
    return str(Db)
PRICE_COLS = [
    "open_raw", "high_raw", "low_raw", "close_raw", "adj_close_raw", "dividends_raw",
    "open", "high", "low", "close", "adj_close", "dividends",
]
TEXT_COLS = ["price_unit", "row_codes", "source", "downloaded_utc", "retry_after_utc"]
BAR_COLUMNS = PRICE_COLS + ["volume", "stock_splits"] + TEXT_COLS + ["repair_attempts"]
def _bar_defs() -> str:
    parts = []
    for C in BAR_COLUMNS:
        if C in TEXT_COLS:
            parts.append(f"{C} TEXT NOT NULL DEFAULT ''")
        elif C == "repair_attempts":
            parts.append("repair_attempts INTEGER NOT NULL DEFAULT 0")
        else:
            parts.append(f"{C} REAL")
    return ",\n    ".join(parts)
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL, note TEXT NOT NULL DEFAULT '');\n"
    "CREATE TABLE IF NOT EXISTS tickers (\n"
    "    ticker TEXT PRIMARY KEY, name TEXT, category TEXT, currency TEXT, price_unit TEXT,\n"
    "    instrument_type TEXT, sector TEXT, benchmark TEXT, peer_group TEXT,\n"
    "    excluded INTEGER NOT NULL DEFAULT 0, isin TEXT NOT NULL DEFAULT '');\n"
    "CREATE TABLE IF NOT EXISTS bars (\n"
    "    ticker TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL,\n    " + _bar_defs() + ",\n"
    "    PRIMARY KEY (ticker, interval, ts)) WITHOUT ROWID;\n"
    "CREATE INDEX IF NOT EXISTS idx_bars_codes ON bars(row_codes) WHERE row_codes <> '';\n"
    "CREATE TABLE IF NOT EXISTS bars_archive (\n"
    "    ticker TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL,\n    " + _bar_defs() + ",\n"
    "    replaced_utc TEXT NOT NULL, reason TEXT NOT NULL);\n"
    "CREATE TABLE IF NOT EXISTS fetch_log (\n"
    "    id INTEGER PRIMARY KEY AUTOINCREMENT, run_utc TEXT NOT NULL, ticker TEXT NOT NULL,\n"
    "    interval TEXT NOT NULL, status TEXT NOT NULL, new_rows INTEGER NOT NULL DEFAULT 0,\n"
    "    source TEXT NOT NULL DEFAULT '', message TEXT NOT NULL DEFAULT '');\n"
    "CREATE TABLE IF NOT EXISTS validation_state (\n"
    "    ticker TEXT NOT NULL, interval TEXT NOT NULL, rules_hash TEXT NOT NULL DEFAULT '',\n"
    "    dirty_from TEXT NOT NULL DEFAULT '', PRIMARY KEY (ticker, interval));\n"
    "CREATE INDEX IF NOT EXISTS idx_fetch_log ON fetch_log(ticker, interval, run_utc);\n"
    "CREATE TABLE IF NOT EXISTS audit_log (\n"
    "    id INTEGER PRIMARY KEY AUTOINCREMENT, utc TEXT NOT NULL, ticker TEXT NOT NULL, interval TEXT NOT NULL,\n"
    "    ts TEXT NOT NULL, action TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', file TEXT NOT NULL DEFAULT '',\n"
    "    old_values TEXT NOT NULL DEFAULT '', new_values TEXT NOT NULL DEFAULT '');\n"
    "CREATE TABLE IF NOT EXISTS provider_state (name TEXT PRIMARY KEY, paused_until TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '');\n"
    "CREATE TABLE IF NOT EXISTS runs (\n"
    "    id INTEGER PRIMARY KEY AUTOINCREMENT, started_utc TEXT NOT NULL, seconds REAL NOT NULL DEFAULT 0,\n"
    "    interval TEXT NOT NULL DEFAULT '', tickers INTEGER NOT NULL DEFAULT 0, due INTEGER NOT NULL DEFAULT 0,\n"
    "    downloaded INTEGER NOT NULL DEFAULT 0, up_to_date INTEGER NOT NULL DEFAULT 0, requests INTEGER NOT NULL DEFAULT 0,\n"
    "    new_rows INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0, outcomes TEXT NOT NULL DEFAULT '',\n"
    "    ended TEXT NOT NULL DEFAULT '', version TEXT NOT NULL DEFAULT '');\n"
    "CREATE TABLE IF NOT EXISTS issues (\n"
    "    id INTEGER PRIMARY KEY AUTOINCREMENT, created_utc TEXT NOT NULL, ticker TEXT NOT NULL,\n"
    "    interval TEXT NOT NULL, rule TEXT NOT NULL, detail TEXT NOT NULL,\n"
    "    UNIQUE (ticker, interval, rule, detail));\n"
)
# name: (value, note). Values are text; Settings parses them.
DEFAULT_SETTINGS = {
    "flat_zero_vol_move": ("0.10", "Flat zero-volume bar further than this from the last valid close gets FLAT_ZERO_VOL (repairable)."),
    "flat_zero_vol_lookback": ("20", "Rows before the bar that are checked for zero volume."),
    "fault_dates": ("", "Confirmed fault dates, e.g. L:2025-10-24,L:2026-12-21 (L = tickers ending .L, ALL = every ticker). Those rows get FAULT_DATE, are not usable and are not a baseline."),
    "volume_spike_ratio": ("12", "Flag-only VOLUME_SPIKE: daily volume above this many times the ticker's median positive daily volume of the window before it."),
    "volume_spike_window": ("250", "Rows before the bar whose positive volumes give the median for VOLUME_SPIKE (at least 60 needed)."),
    "flat_zero_vol_max_prior": ("2", "FLAT_ZERO_VOL needs at most this many zero-volume rows among the lookback rows."),
    "d15_enabled": ("1", "Flag daily closes outside that day's 15m range (flag only, DAILY_15M_RANGE)."),
    "d15_tolerance": ("0.025", "A daily close this far (fraction) beyond the day's 15m high/low is flagged."),
    "d15_min_bars": ("8", "Traded 15m bars a day needs before the check applies."),
    "d15_skip_tickers": ("IP", "Comma list never checked: TICKER, or TICKER<YYYY-MM-DD to skip only dates before it."),
    "d15_lookback_days": ("5", "Validation jobs also re-check this many days back from the newest 15m day (late 15m bars)."),
    "d15_date_fault_min_tickers": ("8", "A date is a date-wide fault only with at least this many flagged tickers."),
    "d15_date_fault_percentile": ("0.95", "...and a flagged share above this percentile of the other dates' shares."),
    "fallback_sparcero_max_calls": ("200", "Sparcero calls per run (free plan allows 50,000 requests a day)."),
    "sparcero_isin_file": ("isin_map.csv", "CSV Ticker,ISIN[,Currency] next to dl_fetch.py; Sparcero is addressed by ISIN."),
    "full_days_1d": ("2922", "Days of history for a full daily download (8 years)."),
    "max_history_1d": ("0", "Daily retention in days; 0 disables automatic purging."),
    "full_days_15m": ("60", "Default days for a full 15-minute download; Yahoo supports about 60 days."),
    "max_history_15m": ("0", "15-minute retention in days; 0 disables automatic purging."),
    "overlap_days_1d": ("2", "Incremental daily download starts this many days before the newest full row."),
    "overlap_days_15m": ("1", "Same for 15-minute bars."),
    "intraday_due_minutes": ("20", "Intraday ticker is due when its newest full bar is older than this."),
    "overlap_tolerance": ("0.05", "Overlap Close differing by more than this fraction triggers a refresh (split, unit change)."),
    "adj_ratio_tolerance": ("0.001", "Overlap Adj Close / Close ratio change above this triggers a refresh."),
    "ohlc_tolerance": ("0.005", "Open/Close may break High/Low by this fraction before INVALID_OHLC."),
    "ohlc_widen_max": ("0.05", "Breaks up to this fraction are widened into High/Low. 0 switches it off."),
    "bad_tick_threshold": ("0.50", "Single-day spike above this that reverts is BAD_TICK (daily only)."),
    "large_move_threshold": ("0.40", "Daily move above this gets LARGE_MOVE (daily only)."),
    "unit_error_ratio": ("50", "Close / prior Close at or above this (or its inverse) is UNIT_ERROR (daily only)."),
    "stale_run_length": ("5", "This many identical closes in a row gets STALE_PRICE (daily only)."),
    "max_gap_days": ("5", "Calendar days between rows above this flag the row before the hole NO_DOWNLOAD."),
    "repair_max_attempts": ("3", "Attempts per problem row before it becomes REPAIR_FAILED / GAP_ACCEPTED."),
    "repair_retry_days": ("1", "Days to wait between attempts on the same row."),
    "repair_max_requests": ("3", "Repair requests per ticker per run (rows left over wait for the next run)."),
    "max_error_delay_s": ("10", "The delay after failed requests doubles from error_delay_s up to this."),
    "dormant_after_days": ("30", "Newest full row older than this: the ticker is dormant (delisted, halted)."),
    "dormant_recheck_days": ("7", "A dormant ticker is asked at most once in this many days."),
    "session_quorum": ("0.5", "A date is a trading session for an exchange group when this share of its tickers have a row."),
    "min_group_size": ("5", "Exchange groups with fewer active tickers are not checked for missing sessions."),
    "missing_session_window_days": ("15", "How far back the missing-session check looks."),
    "log_keep_days": ("180", "fetch_log and issues older than this are deleted at the end of a run."),
    "backup_every_hours": ("20", "download.py makes a database backup first when the newest one is older than this (0 = never; --backup forces one, --no-backup skips)."),
    "provider_pause_hours": ("12", "A fallback that hit its daily limit (Alpha Vantage: 25 requests a day) stays off for this many hours. The reset time is not verified."),
    "backup_keep": ("2", "Database backups kept by download.py --backup."),
    "null_check_days_15m": ("3", "dl_ticks.py checks this many recent days for omitted 15-minute ticks (--all: the whole full_days_15m window)."),
    "intraday_gap_repair_max_requests": ("30", "Max targeted 15-minute gap repair requests per run; 0 disables automatic gap repair."),
    "lock_stale_hours": ("12", "A run lock older than this is treated as left over from a crash."),
    "log_slow_ticker_s": ("5", "A ticker that takes longer than this many seconds gets a timing breakdown in the run output and in fetch_log (0 = every ticker)."),
    "request_delay_1d": ("0.25", "Minimum delay after a successful daily request, in seconds."),
    "request_delay_15m": ("0.25", "Minimum delay after a successful 15-minute request, in seconds."),
    "idle_work_soft_s": ("2", "Soft seconds of queued work per ticker in request waits; 0 disables the time limit."),
    "adapt_slow_s": ("2.0", "Requests taking longer than this (smoothed) add extra delay between requests."),
    "pace_from_reply": ("0", "0 = the delay counts from the start of a request (a slow reply eats into it); 1 = from the end of the reply, so every gap between requests is at least the delay."),
    "adapt_factor": ("1.0", "Extra delay = (smoothed request time - adapt_slow_s) x this. 0 turns the adaptive delay off."),
    "adapt_max_delay_s": ("10", "The most extra delay the adaptive delay adds."),
    "error_delay_s": ("2.0", "Delay after a failed request."),
    "retries": ("3", "Attempts per request."),
    "max_consecutive_failures": ("25", "Stop the run after this many tickers in a row fail every attempt."),
    "repair_request_retries": ("1", "Attempts per repair request. An empty answer is an answer, so no repeats."),
    "recheck_grace_minutes": ("60", "A daily ticker is not asked again after a check made this long after its session became final."),
    "fallback_order_US": ("STOOQ,AKSHARE,ALPHAVANTAGE", "Fallback providers tried for US tickers, in order (the old scan's order)."),
    "fallback_order_UK": ("STOOQ,ALPHAVANTAGE,FT", "Fallback providers tried for .L tickers, in order (the old scan's order)."),
    "fallback_order_OTHER": ("STOOQ", "Fallback providers tried for other suffixes."),
    "fallback_ft_max_age_days": ("49", "FT page only holds recent weeks: skipped when the rows needed are older than this (49 = 7 weeks)."),
    "fallback_ft_max_requests_per_ticker": ("6", "Most FT page requests for one ticker (currency and page-type variants)."),
    "fallback_max_calls_per_run": ("150", "All fallback requests together in one run (the old scan's cap)."),
    "fallback_stooq_max_calls": ("100", "Stooq calls per run (the old scan's cap)."),
    "fallback_ft_max_calls": ("30", "FT page requests per run (the old scan's cap)."),
    "fallback_av_max_calls": ("20", "Alpha Vantage calls per run (the old scan's cap)."),
    "fallback_akshare_max_calls": ("40", "AKShare calls per run (the old scan's cap)."),
    "fallback_twelvedata_max_calls": ("100", "Twelve Data calls per run (free plan: 800 credits a day, 8 a minute, US only; calls are spaced 7.6 s apart)."),
    "fallback_eodhd_max_calls": ("15", "EODHD calls per run. The provider supports US and London daily bars; account access varies."),
    "fallback_max_failures": ("2", "A fallback that fails this many times in a row stops for the run."),
    "fallback_min_overlap_rows": ("5", "Fallback rows need this many overlapping dates with cached full rows."),
    "fallback_overlap_days": ("45", "Fallback requests start this many days before the newest full row."),
    "fallback_rescale_factors": ("100,1000", "Decimal unit factors a fallback may be rescaled by."),
    "default_ready_hour_utc": ("21.5", "UTC hour after which a US daily bar is final."),
    "ready_hours_utc": (".L=17.0,.PA=17.5,.DE=17.5,.AS=17.5,.MI=17.5,.MC=17.5,.SW=17.5,.ST=17.5,.CO=17.5,"
                        ".HE=17.5,.OL=17.5,.BR=17.5,.LS=17.5,.IR=17.5,.VI=17.5",
                        "UTC hour after which a daily bar is final, by ticker suffix."),
    "weekend_tickers": ("-USD,-EUR,-GBP,=X", "Ticker endings that trade on weekends."),
    "validation_margin_rows": ("50", "Rows before the first new/changed row that the neighbour checks re-read."),
    "non_trading_dates": ("", "Comma list of YYYY-MM-DD exchange holidays (optional)."),
    "allowed_units": ("GBp,GBP,USD,EUR", "Price units the layer accepts."),
}
class Settings:
    """Typed access to the settings table."""
    def __init__(self, Values: dict[str, str]):
        self.d = dict(Values)
    def s(self, K: str) -> str:
        return str(self.d[K])
    def f(self, K: str) -> float:
        return float(self.d[K])
    def i(self, K: str) -> int:
        return int(float(self.d[K]))
    def tup(self, K: str) -> tuple[str, ...]:
        return tuple(X.strip() for X in str(self.d.get(K, "")).split(",") if X.strip())
    def get_interval(self, Name: str, Interval: str, Default: str) -> str:
        return str(self.d.get(f"{Name}_{Interval}", Default))
    def ready_hour(self, Ticker: str) -> float:
        for Item in self.tup("ready_hours_utc"):
            Suffix, _, Hour = Item.partition("=")
            if Suffix and Ticker.upper().endswith(Suffix.upper()):
                return float(Hour)
        return self.f("default_ready_hour_utc")
def connect(Path_: str | Path) -> sqlite3.Connection:
    Conn = sqlite3.connect(str(Path_), timeout=30)
    Conn.row_factory = sqlite3.Row
    Conn.execute("PRAGMA journal_mode=WAL")
    Conn.execute("PRAGMA synchronous=NORMAL")
    Conn.executescript(SCHEMA)
    if "isin" not in {R[1] for R in Conn.execute("PRAGMA table_info(tickers)")}:
        with Conn:   # one additive step for databases made before the ISIN column existed; no data is touched
            Conn.execute("ALTER TABLE tickers ADD COLUMN isin TEXT NOT NULL DEFAULT ''")
    # Carry the most conservative legacy delay into both new settings on first use.
    with Conn:
        old = dict(Conn.execute("SELECT name, value FROM settings WHERE name IN "
                                "('request_delay_s','request_delay_usd_s','request_delay_eur_s','request_delay_gbp_s')"))
        if old:
            import math
            values = []
            for value in old.values():
                try:
                    n = float(value)
                    if math.isfinite(n) and n >= 0:
                        values.append(n)
                except (ValueError, TypeError):
                    pass
            if values:
                for key in ("request_delay_1d", "request_delay_15m"):
                    Conn.execute("INSERT OR IGNORE INTO settings(name,value,note) VALUES (?,?,?)",
                                 (key, str(max(values)), DEFAULT_SETTINGS[key][1]))
    with Conn:
        for K, (V, N) in DEFAULT_SETTINGS.items():
            Conn.execute("INSERT OR IGNORE INTO settings (name, value, note) VALUES (?,?,?)", (K, V, N))
        if old and values:
            Conn.execute("DELETE FROM settings WHERE name IN "
                         "('request_delay_s','request_delay_usd_s','request_delay_eur_s','request_delay_gbp_s')")
    return Conn
def pause_provider(Conn, Name: str, Hours: float, Now: datetime | None = None) -> None:
    Now = Now or datetime.now(timezone.utc)
    Until = (Now + timedelta(hours=Hours)).strftime(FMT)
    with Conn:
        Conn.execute("INSERT INTO provider_state (name, paused_until, note) VALUES (?,?,?) "
                     "ON CONFLICT(name) DO UPDATE SET paused_until=excluded.paused_until, note=excluded.note",
                     (Name, Until, f"daily limit hit {Now.strftime(FMT)}"))
def paused_until(Conn, Name: str, Now: datetime | None = None) -> str:
    """The time (UTC text) a provider is paused until, or '' when it may be used."""
    R = Conn.execute("SELECT paused_until FROM provider_state WHERE name=?", (Name,)).fetchone()
    Text = (R["paused_until"] if R else "") or ""
    return Text if Text > (Now or datetime.now(timezone.utc)).strftime(FMT) else ""
def record_run(Conn, Row: dict) -> None:
    Cols = ["started_utc", "seconds", "interval", "tickers", "due", "downloaded", "up_to_date", "requests",
            "new_rows", "failed", "outcomes", "ended", "version"]
    with Conn:
        Conn.execute(f"INSERT INTO runs ({','.join(Cols)}) VALUES ({','.join('?' * len(Cols))})",
                     [Row.get(C, "" if C in ("started_utc", "interval", "outcomes", "ended", "version") else 0) for C in Cols])
def load_settings(Conn: sqlite3.Connection) -> Settings:
    return Settings({R["name"]: R["value"] for R in Conn.execute("SELECT name, value FROM settings")})

def history_days(Settings_, Name: str) -> int:
    try:
        value = float(Settings_.d[Name])
        if not value.is_integer() or value < 0:
            raise ValueError
        return int(value)
    except (KeyError, ValueError, TypeError, OverflowError):
        raise ValueError(f"Invalid setting {Name}: expected nonnegative whole days") from None


def extend_daily_history(Conn, Days: int) -> list[str]:
    """Extend the daily download depth without enabling disabled retention."""
    if Days <= 0:
        return []
    changes = []
    settings = load_settings(Conn)
    full = history_days(settings, "full_days_1d")
    limit = history_days(settings, "max_history_1d")
    if min(full, limit) < 0:
        raise ValueError("History settings must be nonnegative")
    if Days <= full:
        return []
    with Conn:
        Conn.execute("UPDATE settings SET value=? WHERE name='full_days_1d'", (str(Days),))
        changes.append(f"full_days_1d: {full} -> {Days}")
        if 0 < limit < Days:
            Conn.execute("UPDATE settings SET value=? WHERE name='max_history_1d'", (str(Days + 100),))
            changes.append(f"max_history_1d: {limit} -> {Days + 100}")
    return changes

def normalise_unit(Value: object) -> str:
    """GBp (pence) and GBP (pounds) differ only by case, so case is kept for GBp."""
    if Value is None or (not isinstance(Value, str) and pd.isna(Value)):
        return ""
    Text = str(Value).strip()
    if Text == "GBp" or Text.upper() == "GBX":
        return "GBp"
    if Text.upper() in ("GBP", "USD", "EUR"):
        return Text.upper()
    return Text
def empty_bars() -> pd.DataFrame:
    Frame = pd.DataFrame(columns=BAR_COLUMNS, index=pd.Index([], name="ts", dtype=object))
    for C in PRICE_COLS + ["volume", "stock_splits"]:
        Frame[C] = Frame[C].astype(float)
    for C in TEXT_COLS:
        Frame[C] = Frame[C].astype(object)
    Frame["repair_attempts"] = Frame["repair_attempts"].astype(int)
    return Frame
def load_bars(Conn, Ticker: str, Interval: str, Start: str | None = None, End: str | None = None) -> pd.DataFrame:
    Sql = "SELECT ts," + ",".join(BAR_COLUMNS) + " FROM bars WHERE ticker=? AND interval=?"
    Args: list = [Ticker, Interval]
    if Start:
        Sql += " AND ts>=?"
        Args.append(Start)
    if End:
        Sql += " AND ts<?"
        Args.append(End)
    Frame = pd.read_sql_query(Sql + " ORDER BY ts", Conn, params=Args)
    if Frame.empty:
        return empty_bars()
    Frame = Frame.set_index("ts")
    for C in TEXT_COLS:
        Frame[C] = Frame[C].fillna("").astype(str)
    Frame["repair_attempts"] = pd.to_numeric(Frame["repair_attempts"], errors="coerce").fillna(0).astype(int)
    for C in PRICE_COLS + ["volume", "stock_splits"]:
        Frame[C] = pd.to_numeric(Frame[C], errors="coerce").astype(float)
    return Frame
def _py(V):
    if V is None or V is pd.NA:
        return None
    if isinstance(V, (float, np.floating)):
        return None if np.isnan(V) else float(V)
    if isinstance(V, (int, np.integer)):
        return int(V)
    return str(V)
def bar_rows(Ticker: str, Interval: str, Frame: pd.DataFrame):
    Values = Frame[BAR_COLUMNS].itertuples(index=False, name=None)
    return [(Ticker, Interval, str(Ts), *[_py(V) for V in Row]) for Ts, Row in zip(Frame.index, Values)]
INSERT_BARS = (
    "INSERT OR REPLACE INTO bars (ticker, interval, ts," + ",".join(BAR_COLUMNS) + ") VALUES (?,?,?,"
    + ",".join("?" * len(BAR_COLUMNS)) + ")"
)
INDICATOR_INTERVALS = ("1d",)
MARKET_KEY = ("(all)", "market")   # the indicator_state row of MarketAvg, which every ticker of a day shares
_KEY_COLS = ("ticker", "interval", "ts")
_FINGERPRINT_COLS = PRICE_COLS + ["volume", "row_codes"]
def indicator_columns(Conn) -> list:
    """Columns of bars that hold calculated indicators (everything that is neither a key nor a downloaded bar column)."""
    return [R[1] for R in Conn.execute("PRAGMA table_xinfo(bars)") if R[1] not in _KEY_COLS and R[1] not in BAR_COLUMNS]
def _has_table(Conn, Name: str) -> bool:
    return Conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (Name,)).fetchone() is not None
def mark_indicators_dirty(Conn, Ticker: str, Interval: str, FromTs: str) -> None:
    """Indicators of Ticker need recalculating from FromTs on (earliest wins). Needs the Step 2 indicator_state table."""
    if FromTs and _has_table(Conn, "indicator_state"):
        Conn.execute(
            "INSERT INTO indicator_state (ticker, interval, dirty_from) VALUES (?,?,?) "
            "ON CONFLICT(ticker, interval) DO UPDATE SET dirty_from = CASE "
            "WHEN indicator_state.dirty_from = '' OR excluded.dirty_from < indicator_state.dirty_from "
            "THEN excluded.dirty_from ELSE indicator_state.dirty_from END", (Ticker, Interval, FromTs))
        if Interval in INDICATOR_INTERVALS:
            mark_indicators_dirty(Conn, *MARKET_KEY, FromTs)
def _old_rows(Conn, Ticker: str, Interval: str, Cols: list) -> dict:
    Sql = "SELECT ts," + ",".join(_FINGERPRINT_COLS) + "," + ",".join(f'"{C}"' for C in Cols) + " FROM bars WHERE ticker=? AND interval=?"
    K = len(_FINGERPRINT_COLS)
    return {R[0]: (tuple(R[1:1 + K]), tuple(R[1 + K:])) for R in Conn.execute(Sql, (Ticker, Interval))}
def _new_fingerprints(Frame: pd.DataFrame) -> dict:
    Values = Frame[_FINGERPRINT_COLS].itertuples(index=False, name=None)
    return {str(Ts): tuple(_py(V) for V in Row) for Ts, Row in zip(Frame.index, Values)}
def replace_bars(Conn, Ticker: str, Interval: str, Frame: pd.DataFrame,
                 ArchiveFrom: str | None = None, Reason: str = "", NowText: str = "") -> None:
    """Write one ticker/interval in a single transaction. With ArchiveFrom the
    cached rows from that ts on are copied to bars_archive first.
    Step 5: indicator values of rows before the earliest changed bar (price, volume or row_codes) are carried over;
    from that bar on they are NULL and indicator_state.dirty_from says where recalculation must start. Dependents
    (tickers using this one as benchmark) are marked from the same bar."""
    with Conn:
        Cols = indicator_columns(Conn) if Interval in INDICATOR_INTERVALS and _has_table(Conn, "indicator_state") else []
        Old = _old_rows(Conn, Ticker, Interval, Cols) if Cols else {}
        if ArchiveFrom is not None:
            Conn.execute(
                "INSERT INTO bars_archive (ticker, interval, ts," + ",".join(BAR_COLUMNS) + ", replaced_utc, reason) "
                "SELECT ticker, interval, ts," + ",".join(BAR_COLUMNS) + ", ?, ? FROM bars "
                "WHERE ticker=? AND interval=? AND ts>=?",
                (NowText, Reason, Ticker, Interval, ArchiveFrom),
            )
        Conn.execute("DELETE FROM bars WHERE ticker=? AND interval=?", (Ticker, Interval))
        Conn.executemany(INSERT_BARS, bar_rows(Ticker, Interval, Frame))
        if not Cols:
            return
        New = _new_fingerprints(Frame)
        First = next((T for T in sorted(set(Old) | set(New)) if (Old[T][0] if T in Old else None) != New.get(T)), None)
        Keep = [(*Old[T][1], Ticker, Interval, T) for T in Old if (First is None or T < First) and any(V is not None for V in Old[T][1])]
        if Keep:
            Conn.executemany("UPDATE bars SET " + ",".join(f'"{C}"=?' for C in Cols) + " WHERE ticker=? AND interval=? AND ts=?", Keep)
        if First is not None:
            mark_indicators_dirty(Conn, Ticker, Interval, First)
            for (Dep,) in Conn.execute("SELECT ticker FROM tickers WHERE benchmark=? AND ticker<>?", (Ticker, Ticker)).fetchall():
                mark_indicators_dirty(Conn, Dep, Interval, First)


def _changed_common(Old: pd.DataFrame, New: pd.DataFrame, Common: pd.Index, Cols: list) -> pd.Index:
    if not len(Common):
        return Common
    A, B = Old.loc[Common, Cols], New.loc[Common, Cols]
    Equal = (A.eq(B) | (A.isna() & B.isna())).fillna(False).all(axis=1)
    return Common[~Equal.to_numpy(dtype=bool)]


def replace_bars_delta(Conn, Ticker: str, Interval: str, Frame: pd.DataFrame, Previous: pd.DataFrame,
                       ArchiveFrom: str | None = None, Reason: str = "", NowText: str = "") -> None:
    """Apply changes to a previously loaded daily frame without rewriting unchanged bars.

    Previous must be the complete, current frame from load_bars on this connection.
    The legacy replacement path remains available for other callers.
    """
    if (Interval not in INDICATOR_INTERVALS or not _has_table(Conn, "indicator_state")
            or not Previous.index.is_unique or not Frame.index.is_unique):
        return replace_bars(Conn, Ticker, Interval, Frame, ArchiveFrom, Reason, NowText)
    Cols = indicator_columns(Conn)
    if not Cols:
        return replace_bars(Conn, Ticker, Interval, Frame, ArchiveFrom, Reason, NowText)
    Common = Previous.index.intersection(Frame.index, sort=False)
    Added = Frame.index.difference(Previous.index)
    Removed = Previous.index.difference(Frame.index)
    Changed = _changed_common(Previous, Frame, Common, BAR_COLUMNS)
    ChangedPrices = _changed_common(Previous, Frame, Common, _FINGERPRINT_COLS)
    Dirty = Added.union(Removed).union(ChangedPrices)
    First = str(Dirty.min()) if len(Dirty) else None
    Write = Added.union(Changed)
    Upsert = ("INSERT INTO bars (ticker,interval,ts," + ",".join(BAR_COLUMNS) + ") VALUES (?,?,?,"
              + ",".join("?" * len(BAR_COLUMNS)) + ") ON CONFLICT(ticker,interval,ts) DO UPDATE SET "
              + ",".join(f'"{C}"=excluded."{C}"' for C in BAR_COLUMNS))
    with Conn:
        if ArchiveFrom is not None:
            Conn.execute(
                "INSERT INTO bars_archive (ticker, interval, ts," + ",".join(BAR_COLUMNS) + ", replaced_utc, reason) "
                "SELECT ticker, interval, ts," + ",".join(BAR_COLUMNS) + ", ?, ? FROM bars "
                "WHERE ticker=? AND interval=? AND ts>=?", (NowText, Reason, Ticker, Interval, ArchiveFrom))
        if len(Removed):
            Conn.executemany("DELETE FROM bars WHERE ticker=? AND interval=? AND ts=?",
                             ((Ticker, Interval, str(T)) for T in Removed))
        if len(Write):
            Conn.executemany(Upsert, bar_rows(Ticker, Interval, Frame.loc[Write]))
        if First is not None:
            # All later indicators depend on the first changed input, even on untouched bars.
            Nulls = ",".join(f'"{C}"=NULL' for C in Cols)
            Present = " OR ".join(f'"{C}" IS NOT NULL' for C in Cols)
            Conn.execute(f"UPDATE bars SET {Nulls} WHERE ticker=? AND interval=? AND ts>=? AND ({Present})",
                         (Ticker, Interval, First))
            mark_indicators_dirty(Conn, Ticker, Interval, First)
            for (Dep,) in Conn.execute("SELECT ticker FROM tickers WHERE benchmark=? AND ticker<>?", (Ticker, Ticker)).fetchall():
                mark_indicators_dirty(Conn, Dep, Interval, First)
def note_issue(Conn, Ticker: str, Interval: str, Rule: str, Detail: str, NowText: str = "") -> None:
    from datetime import datetime, timezone
    Stamp = NowText or datetime.now(timezone.utc).strftime(FMT)
    with Conn:
        Conn.execute(
            "INSERT OR IGNORE INTO issues (created_utc, ticker, interval, rule, detail) VALUES (?,?,?,?,?)",
            (Stamp, Ticker, Interval, Rule, Detail),
        )
def get_ticker(Conn, Ticker: str):
    return Conn.execute("SELECT * FROM tickers WHERE ticker=?", (Ticker,)).fetchone()
def clean_isin(Value) -> str:
    """Upper-case ISIN with a valid format and check digit, else '' (a wrong ISIN would fetch another instrument)."""
    V = str(Value or "").strip().upper()
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}\d", V):
        return ""
    Digits = "".join(str(int(C, 36)) for C in V)
    return V if sum(sum(divmod(int(D) * (1 + K % 2), 10)) for K, D in enumerate(reversed(Digits))) % 10 == 0 else ""
def load_universe(Conn, UniversePath: Path, ExcludedPath: Path | None = None) -> tuple[int, int]:
    """Read universe.csv into the tickers table. excluded.csv (column Ticker) is
    optional: no file means nothing is excluded. Returns (tickers, excluded)."""
    Raw = pd.read_csv(UniversePath, keep_default_na=False, na_values=[""], dtype=str).fillna("")
    if "Ticker" not in Raw.columns:
        raise ValueError("universe.csv needs a Ticker column.")
    for C in ("Name", "Category", "Currency", "Price_Unit", "Instrument_Type", "Sector", "Benchmark", "PeerGroup", "ISIN"):
        if C not in Raw.columns:
            Raw[C] = ""
    Raw["Ticker"] = Raw["Ticker"].str.strip().str.upper()
    Raw = Raw[(Raw["Ticker"] != "") & (Raw["Ticker"] != "TICKER")].drop_duplicates("Ticker")
    Skip: set[str] = set()
    if ExcludedPath is not None and Path(ExcludedPath).exists():
        Ex = pd.read_csv(ExcludedPath, keep_default_na=False, dtype=str)
        Skip = {T.strip().upper() for T in Ex["Ticker"] if T.strip()}
    Rows = [
        (R.Ticker, R.Name.strip(), R.Category.strip(), R.Currency.strip().upper(), normalise_unit(R.Price_Unit),
         R.Instrument_Type.strip(), R.Sector.strip(), R.Benchmark.strip().upper(), R.PeerGroup.strip(),
         1 if R.Ticker in Skip else 0, clean_isin(R.ISIN))
        for R in Raw.itertuples(index=False)
    ]
    with Conn:
        Conn.execute("DELETE FROM tickers")
        Conn.executemany(
            "INSERT INTO tickers (ticker,name,category,currency,price_unit,instrument_type,sector,benchmark,peer_group,excluded,isin) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)", Rows)
    return len(Rows), sum(1 for R in Rows if R[9])
# ---- validation state: which rows the neighbour-dependent checks still have to look at
def get_state(Conn, Ticker: str, Interval: str):
    return Conn.execute("SELECT * FROM validation_state WHERE ticker=? AND interval=?", (Ticker, Interval)).fetchone()
def mark_dirty(Conn, Ticker: str, Interval: str, FromTs: str | None) -> None:
    """Rows from FromTs on need the neighbour checks. A ticker with no state yet gets an empty
    rules_hash, which forces one full pass (new download, or rows imported from prices.csv)."""
    if not FromTs:
        return
    with Conn:
        Conn.execute(
            "INSERT INTO validation_state (ticker, interval, rules_hash, dirty_from) VALUES (?,?,'',?) "
            "ON CONFLICT(ticker, interval) DO UPDATE SET dirty_from = CASE "
            "WHEN validation_state.dirty_from = '' OR excluded.dirty_from < validation_state.dirty_from "
            "THEN excluded.dirty_from ELSE validation_state.dirty_from END",
            (Ticker, Interval, FromTs))
def set_clean(Conn, Ticker: str, Interval: str, RulesHash: str) -> None:
    with Conn:
        Conn.execute(
            "INSERT INTO validation_state (ticker, interval, rules_hash, dirty_from) VALUES (?,?,?,'') "
            "ON CONFLICT(ticker, interval) DO UPDATE SET rules_hash=excluded.rules_hash, dirty_from=''",
            (Ticker, Interval, RulesHash))
