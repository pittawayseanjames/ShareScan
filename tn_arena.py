"""tn_arena.py - ShareScan read-once snapshot loader, venue/quarantine flags, and purged/embargoed fold slicer.

No legacy imports. The database is opened read-only, read once, and closed
immediately. All later work uses in-memory numpy arrays with one shared layout:

  Arena.dates       sorted unique daily dates (int, date.toordinal())
  Arena.tickers     TickerSeries, each with parallel arrays on the same layout:
                    day, open, high, low, close, volume, usable, codes,
                    quarantine, pre_validation, right_censored, era

A row is usable when its row_codes are all allowed flags (the legacy
ALLOWED_FLAGS rule) and its close is a positive finite number. A non-usable row
is flagged QUARANTINED. Bars before ValidatedFrom are flagged PRE_VALIDATION
(suspect era). The last bar of a ticker that stops trading before the snapshot
end (by more than DelistGapDays) is flagged RIGHT_CENSORED: a delisting or exit.
"""
from __future__ import annotations

import datetime as _dt
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Copied from legacy dl_validate.py (reference contract; no runtime import).
ALLOWED_FLAGS: tuple[str, ...] = (
    "ZERO_VOLUME", "GAP_ACCEPTED", "LARGE_MOVE", "STALE_PRICE", "MANUAL",
    "DAILY_15M_RANGE", "ZERO_VOL_15M", "VOLUME_SPIKE",
)

DECADE_LABELS: dict[int, str] = {
    1970: "1970s", 1980: "1980s", 1990: "1990s", 2000: "2000s",
    2010: "2010s", 2020: "2020s",
}


# ---------------------------------------------------------------- helpers ----

def to_day(Value: str | _dt.date) -> int:
    """ISO date string or date -> ordinal day number."""
    if isinstance(Value, _dt.date):
        return Value.toordinal()
    return _dt.date.fromisoformat(str(Value)[:10]).toordinal()


def to_iso(Day: int) -> str:
    return _dt.date.fromordinal(int(Day)).isoformat()


def venue_of(Ticker: str) -> str:
    """'UK' for London-listed (.L), 'US' otherwise."""
    return "UK" if str(Ticker).upper().endswith(".L") else "US"


def default_currency(Venue: str) -> str:
    return "GBP" if Venue == "UK" else "USD"


def era_of_year(Year: int) -> int:
    """Decade start year: 1975 -> 1970, 2003 -> 2000."""
    return (Year // 10) * 10


def era_label(Era: int) -> str:
    return DECADE_LABELS.get(int(Era), f"{int(Era)}s")


def split_codes(Value: object) -> list[str]:
    if Value is None:
        return []
    return [C for C in str(Value).split(";") if C]


# ------------------------------------------------------------------ arena ----

@dataclass
class TickerSeries:
    """Contiguous numpy arrays for one ticker, sorted by day."""
    ticker: str
    venue: str
    currency: str
    price_unit: str = ""
    category: str = ""
    instrument_type: str = ""
    benchmark: str = ""
    day: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    open: np.ndarray = field(default_factory=lambda: np.empty(0))
    high: np.ndarray = field(default_factory=lambda: np.empty(0))
    low: np.ndarray = field(default_factory=lambda: np.empty(0))
    close: np.ndarray = field(default_factory=lambda: np.empty(0))
    volume: np.ndarray = field(default_factory=lambda: np.empty(0))
    usable: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    quarantine: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    pre_validation: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    right_censored: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    era: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    codes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=object))

    def __len__(self) -> int:
        return int(self.day.size)

    def index_on_or_after(self, Day: int) -> int:
        return int(np.searchsorted(self.day, Day, side="left"))

    def index_after(self, Day: int) -> int:
        return int(np.searchsorted(self.day, Day, side="right"))

    def positions_between(self, StartDay: int, EndDay: int) -> np.ndarray:
        """Positions of bars with StartDay <= day <= EndDay."""
        Lo = self.index_on_or_after(StartDay)
        Hi = self.index_after(EndDay)
        return np.arange(Lo, Hi, dtype=np.int64)

    def last_usable(self, EndPos: int, Depth: int) -> np.ndarray:
        """Up to Depth usable positions strictly before EndPos, oldest first."""
        if EndPos <= 0 or Depth <= 0:
            return np.empty(0, dtype=np.int64)
        Pool = np.arange(max(0, int(EndPos) - max(Depth * 8, Depth + 16)), int(EndPos), dtype=np.int64)
        Pool = Pool[self.usable[Pool]]
        return Pool[-Depth:]


@dataclass
class Arena:
    dates: np.ndarray                      # sorted unique day numbers (int64)
    tickers: dict[str, TickerSeries]
    validated_from: int | None = None      # day number; None = no pre-validation era
    delist_gap_days: int = 21
    source: str = ""
    benchmark_ticker: str | None = None    # optional fallback benchmark ticker
    cache_key: str = field(default_factory=lambda: uuid.uuid4().hex, repr=False, compare=False)

    @property
    def last_day(self) -> int:
        return int(self.dates[-1]) if self.dates.size else 0

    @property
    def first_day(self) -> int:
        return int(self.dates[0]) if self.dates.size else 0

    def eras(self) -> tuple[int, ...]:
        return tuple(sorted({int(E) for S in self.tickers.values() for E in report_eras(S)}))

    def venues(self) -> tuple[str, ...]:
        return tuple(sorted({S.venue for S in self.tickers.values()}))

    def quarantine_summary(self) -> dict[str, int]:
        Quarantined = sum(int(S.quarantine.sum()) for S in self.tickers.values())
        PreVal = sum(int(S.pre_validation.sum()) for S in self.tickers.values())
        Censored = sum(int(S.right_censored.sum()) for S in self.tickers.values())
        Rows = sum(len(S) for S in self.tickers.values())
        return {"rows": Rows, "quarantined": Quarantined, "pre_validation": PreVal, "right_censored": Censored}


def report_eras(S: TickerSeries) -> tuple[int, ...]:
    return tuple(sorted(set(int(E) for E in S.era.tolist())))


def benchmark_name(Arena_: Arena, Ticker: str) -> str | None:
    """Benchmark ticker for one share, or None when there is no usable benchmark.

    The share's own benchmark field is used first. When it is blank, equal to the
    share, or not loaded in the arena, Arena_.benchmark_ticker is the fallback.
    The benchmark must be another loaded ticker; a share never benchmarks itself.
    """
    S = Arena_.tickers.get(Ticker)
    Name = (S.benchmark or "").strip() if S is not None else ""
    if Name and Name != Ticker and Name in Arena_.tickers:
        return Name
    Default = (Arena_.benchmark_ticker or "").strip()
    if Default and Default != Ticker and Default in Arena_.tickers:
        return Default
    return None


def benchmark_close(Arena_: Arena, Ticker: str, Days: np.ndarray) -> np.ndarray | None:
    """Trailing as-of benchmark close on each given day, or None when unavailable.

    For each day, the value is the close of the last usable benchmark bar on or
    before that day (never a later bar). Days before the first benchmark bar get
    NaN. Returns None when the share has no benchmark in the arena or the
    benchmark has no usable close at all.
    """
    Name = benchmark_name(Arena_, Ticker)
    if Name is None:
        return None
    S = Arena_.tickers[Name]
    Ok = S.usable & np.isfinite(S.close) & (S.close > 0)
    if not bool(Ok.any()):
        return None
    BDay = S.day[Ok]
    BClose = S.close[Ok].astype(float)
    Query = np.asarray(Days, dtype=np.int64)
    Idx = np.searchsorted(BDay, Query, side="right") - 1
    Out = np.full(Query.size, np.nan)
    Has = Idx >= 0
    Out[Has] = BClose[Idx[Has]]
    return Out if bool(np.isfinite(Out).any()) else None


def benchmark_available(Arena_: Arena, Ticker: str) -> bool:
    """True when the share resolves a benchmark ticker with at least one usable close."""
    Name = benchmark_name(Arena_, Ticker)
    if Name is None:
        return False
    S = Arena_.tickers[Name]
    return bool((S.usable & np.isfinite(S.close) & (S.close > 0)).any())


def benchmark_usable_bars(Arena_: Arena, Name: str) -> int:
    """Count usable bars of one ticker (0 when the ticker is not loaded)."""
    S = Arena_.tickers.get(str(Name or "").strip())
    if S is None:
        return 0
    Ok = S.usable & np.isfinite(S.close) & (S.close > 0)
    return int(Ok.sum())


def benchmark_coverage(Arena_: Arena) -> dict:
    """How many loaded tickers resolve a usable benchmark vs fall back to NaN."""
    Missing: list[str] = []
    Resolved = 0
    for T in sorted(Arena_.tickers):
        if benchmark_available(Arena_, T):
            Resolved += 1
        else:
            Missing.append(T)
    Total = len(Arena_.tickers)
    return {
        "schema": "sharescan_v2_benchmark_coverage_v1",
        "tickers": Total,
        "resolved": Resolved,
        "nan": Total - Resolved,
        "missing": Missing,
        "fallback": (Arena_.benchmark_ticker or None),
    }


def load_snapshot(
    DbPath: str | Path,
    Start: str | None = None,
    End: str | None = None,
    Tickers: list[str] | None = None,
    ValidatedFrom: str | None = None,
    DelistGapDays: int = 21,
    BenchmarkTicker: str | None = None,
) -> Arena:
    """Read the daily bars once from a read-only SQLite file, then close it.

    Raises FileNotFoundError when the database file does not exist; the file is
    never created or written.
    """
    Path_ = Path(DbPath)
    if not Path_.is_file():
        raise FileNotFoundError(f"database not found: {Path_}")
    Uri = f"file:{Path_.resolve().as_posix()}?mode=ro"
    Conn = sqlite3.connect(Uri, uri=True)
    try:
        Conn.row_factory = sqlite3.Row
        TickerRows = Conn.execute(
            "SELECT ticker, currency, price_unit, category, instrument_type, benchmark, excluded FROM tickers"
        ).fetchall()
        Meta = {R["ticker"]: R for R in TickerRows}
        Sql = "SELECT ticker, ts, open, high, low, close, volume, row_codes FROM bars WHERE interval='1d'"
        Args: list = []
        if Start is not None:
            Sql += " AND ts >= ?"
            Args.append(to_iso(to_day(Start)))
        if End is not None:
            Sql += " AND ts <= ?"
            Args.append(to_iso(to_day(End)))
        if Tickers:
            LoadSet = set(Tickers)
            for T in Tickers:
                M = Meta.get(T)
                B = (M["benchmark"] or "").strip() if M else ""
                if B and B != T:
                    LoadSet.add(B)
            if BenchmarkTicker:
                LoadSet.add(str(BenchmarkTicker).strip())
            LoadList = sorted(LoadSet)
            Marks = ",".join("?" for _ in LoadList)
            Sql += f" AND ticker IN ({Marks})"
            Args.extend(LoadList)
        Sql += " ORDER BY ticker, ts"
        Rows = Conn.execute(Sql, Args).fetchall()
    finally:
        Conn.close()

    ValidatedDay = to_day(ValidatedFrom) if ValidatedFrom else None
    Wanted = set(Tickers) if Tickers else None
    # Benchmark tickers are needed even when excluded or outside the Tickers list.
    BenchNames: set[str] = set()
    for T, M in Meta.items():
        B = (M["benchmark"] or "").strip()
        if B and B != T and (Wanted is None or T in Wanted):
            BenchNames.add(B)
    if BenchmarkTicker:
        BenchNames.add(str(BenchmarkTicker).strip())

    Buckets: dict[str, list[sqlite3.Row]] = {}
    for R in Rows:
        T = R["ticker"]
        if Wanted is not None and T not in Wanted and T not in BenchNames:
            continue
        if Meta and T in Meta and int(Meta[T]["excluded"] or 0) == 1 and T not in BenchNames:
            continue
        Buckets.setdefault(T, []).append(R)

    AllDays: set[int] = set()
    Built: dict[str, TickerSeries] = {}
    for T, Items in Buckets.items():
        M = Meta.get(T)
        Venue = venue_of(T)
        Currency = (M["currency"] if M and M["currency"] else default_currency(Venue)) or default_currency(Venue)
        N = len(Items)
        Day = np.empty(N, dtype=np.int64)
        Open = np.full(N, np.nan)
        High = np.full(N, np.nan)
        Low = np.full(N, np.nan)
        Close = np.full(N, np.nan)
        Vol = np.full(N, np.nan)
        Usable = np.zeros(N, dtype=bool)
        Quar = np.zeros(N, dtype=bool)
        Codes = np.empty(N, dtype=object)
        for I, R in enumerate(Items):
            D = to_day(R["ts"])
            Day[I] = D
            Cs = split_codes(R["row_codes"])
            Codes[I] = ";".join(Cs)
            C = R["close"]
            Ok = (not Cs or all(X in ALLOWED_FLAGS for X in Cs)) and C is not None and np.isfinite(C) and float(C) > 0
            Usable[I] = bool(Ok)
            Quar[I] = not Ok
            for Arr, Key in ((Open, "open"), (High, "high"), (Low, "low"), (Close, "close"), (Vol, "volume")):
                V = R[Key]
                if V is not None and np.isfinite(V):
                    Arr[I] = float(V)
        Pre = np.zeros(N, dtype=bool)
        if ValidatedDay is not None:
            Pre = Day < ValidatedDay
        Era = np.array([era_of_year(_dt.date.fromordinal(int(D)).year) for D in Day], dtype=np.int64)
        Built[T] = TickerSeries(
            ticker=T, venue=Venue, currency=Currency,
            price_unit=(M["price_unit"] or "") if M else "",
            category=(M["category"] or "") if M else "",
            instrument_type=(M["instrument_type"] or "") if M else "",
            benchmark=(M["benchmark"] or "") if M else "",
            day=Day, open=Open, high=High, low=Low, close=Close, volume=Vol,
            usable=Usable, quarantine=Quar, pre_validation=Pre,
            right_censored=np.zeros(N, dtype=bool), era=Era, codes=Codes,
        )
        AllDays.update(int(D) for D in Day)

    Dates = np.array(sorted(AllDays), dtype=np.int64)
    LastDay = int(Dates[-1]) if Dates.size else 0
    for S in Built.values():
        if len(S) and LastDay and (LastDay - int(S.day[-1])) > DelistGapDays:
            S.right_censored[-1] = True

    return Arena(dates=Dates, tickers=Built, validated_from=ValidatedDay, delist_gap_days=DelistGapDays,
                 source=str(Path_), benchmark_ticker=BenchmarkTicker)


# ----------------------------------------------------------- folds / slices ---

@dataclass(frozen=True)
class Fold:
    """Purged, embargoed walk-forward fold. All bounds are day numbers, inclusive.

    train:  first training day .. train_end (expanding window)
    test:   test_start .. test_end (the evaluation block)
    purge:  the gap [train_end+1, test_start-1]; labels made during it are never
            used for training and its dates are not tested
    """
    index: int
    train: tuple[int, int]
    test: tuple[int, int]
    purge_days: int = 0
    embargo_days: int = 0
    embargo: tuple[int, int] | None = None


def make_folds(
    Dates: np.ndarray,
    NFolds: int = 5,
    HorizonDays: int = 28,
    EmbargoDays: int = 5,
    SealedYears: float = 2.0,
    MinTrainDays: int = 252,
) -> list[Fold]:
    """Walk-forward expanding folds over the unsealed part of the calendar.

    The last SealedYears of the calendar are never part of any fold. The rest is
    split into NFolds + 1 equal date blocks: block 0 is the first training
    block, block k (1..NFolds) is test fold k-1.

    Purge: a training day must be at least HorizonDays before the test start,
    so no training label overlaps the test window. Train end is moved back to
    the last date on or before test_start - HorizonDays, with at least
    MinTrainDays of training. Embargo: training never includes the EmbargoDays
    after a previous test block ends.
    """
    Days = np.asarray(Dates, dtype=np.int64)
    if Days.size == 0 or NFolds < 1:
        return []
    Last = int(Days[-1])
    SealCut = Last - int(round(SealedYears * 365.25))
    Usable = Days[Days < SealCut]   # same cut as sealed_range(): sealed dates start at SealCut
    if Usable.size == 0:
        return []
    First, End = int(Usable[0]), int(Usable[-1])
    Span = End - First + 1
    Block = Span / (NFolds + 1)
    Folds: list[Fold] = []
    PrevTestEnd: int | None = None
    for I in range(NFolds):
        TestStart = First + int(round(Block * (I + 1)))
        TestEnd = End if I == NFolds - 1 else First + int(round(Block * (I + 2))) - 1
        TrainEndLimit = TestStart - HorizonDays
        TrainEnds = Usable[Usable <= TrainEndLimit]
        if TrainEnds.size == 0:
            continue
        TrainEnd = int(TrainEnds[-1])
        Embargo = None
        TrainStart = First
        if PrevTestEnd is not None:
            Embargo = (PrevTestEnd + 1, min(PrevTestEnd + EmbargoDays, TestStart - 1)) if EmbargoDays > 0 else None
        if TrainEnd < TrainStart or (TrainEnd - TrainStart + 1) < MinTrainDays:
            PrevTestEnd = TestEnd
            continue
        Folds.append(Fold(
            index=len(Folds), train=(TrainStart, TrainEnd), test=(TestStart, TestEnd),
            purge_days=HorizonDays, embargo_days=EmbargoDays, embargo=Embargo,
        ))
        PrevTestEnd = TestEnd
    return Folds


def sealed_range(Dates: np.ndarray, SealedYears: float = 2.0) -> tuple[int, int] | None:
    """The sealed (never selected on) date range: last SealedYears of dates."""
    Days = np.asarray(Dates, dtype=np.int64)
    if Days.size == 0:
        return None
    Last = int(Days[-1])
    Cut = Last - int(round(SealedYears * 365.25))
    Sealed = Days[Days >= Cut]
    return (int(Sealed[0]), Last) if Sealed.size else None


@dataclass
class FoldSlice:
    """One ticker cut to a fold with lookback padding in front of the test block.

    positions:  ticker bar positions = pad positions followed by test positions
    pad_len:    number of pad positions at the start
    signal_len: number of positions in the test block (padded or missing)
    missing_rate: share of test-block dates on which the ticker has no usable
                  bar. Padding bars never count in missing_rate.
    """
    fold: Fold
    ticker: str
    positions: np.ndarray
    pad_len: int
    signal_positions: np.ndarray
    signal_usable: np.ndarray
    missing_rate: float


def slice_fold(Arena_: Arena, Ticker: str, Fold_: Fold, PadBars: int = 260) -> FoldSlice:
    """Cut one ticker to the fold: PadBars usable bars before the test start, then
    the test block. missing_rate is measured on the test block only."""
    S = Arena_.tickers[Ticker]
    TestPos = S.positions_between(Fold_.test[0], Fold_.test[1])
    TestUsable = S.usable[TestPos]
    TestDates = len(Arena_.dates[(Arena_.dates >= Fold_.test[0]) & (Arena_.dates <= Fold_.test[1])])
    Miss = 0 if TestDates == 0 else float(1.0 - TestUsable.sum() / TestDates)
    BeforeStart = TestPos[0] if TestPos.size else S.index_on_or_after(Fold_.test[0])
    Pad = S.last_usable(int(BeforeStart), PadBars)
    Positions = np.concatenate([Pad, TestPos]).astype(np.int64)
    return FoldSlice(
        fold=Fold_, ticker=Ticker, positions=Positions, pad_len=int(Pad.size),
        signal_positions=TestPos, signal_usable=TestUsable, missing_rate=Miss,
    )
