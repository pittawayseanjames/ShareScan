"""tn_arena.py - ShareScan read-once snapshot loader, venue/quarantine flags, and purged/embargoed fold slicer.

No legacy imports. The database is opened read-only, read once, and closed
immediately. All later work uses in-memory numpy arrays with one shared layout:

  Arena.dates       sorted unique daily dates (int, date.toordinal())
  Arena.tickers     TickerSeries, each with parallel arrays on the same layout:
                    day, open, high, low, close, volume, usable, codes,
                    quarantine, pre_validation, right_censored, era

A row is usable when its row_codes are all allowed flags (the legacy
ALLOWED_FLAGS rule), its close is a positive finite number, and it is not in
the pre-validation era. A row that fails the flag/close test is flagged
QUARANTINED. Bars before ValidatedFrom are flagged PRE_VALIDATION (suspect
era) and are never usable. The last bar of a ticker that stops trading before
the snapshot end (by more than DelistGapDays) is flagged RIGHT_CENSORED: a
delisting or exit.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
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

# FAKEDATA contract (CR-FINSCAN-V2-FAKEDATA-001). FAKEDATA is a row-state code
# in bars.row_codes. It is separate from the data-quality allowed flags.
FAKEDATA_CODE = "FAKEDATA"
FAKEDATA_GENERATOR_VERSION = "sharescan_fakedata_v1"
FAKEDATA_GENERATOR_METHOD = "peer_proxy_then_seeded_fallback"
FAKEDATA_CUTOFF_YEARS = 5
FAKEDATA_FULL_THRESHOLD = 0.80
FAKEDATA_MODE_PROXY = "proxy"
FAKEDATA_MODE_FALLBACK = "fallback"
FAKEDATA_MODE_ANCHOR_100 = "anchor_100"
STAGE_INITIAL_TUNING = "initial_tuning"
BENCHMARK_REASON_FAKEDATA = "fakedata_masked"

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
    fakedata: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))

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
    scan_skipped: dict[str, str] = field(default_factory=dict)  # bench ticker -> skip reason
    fakedata_enabled: bool = False
    fakedata_seed: int = 0
    fakedata_generator_version: str = FAKEDATA_GENERATOR_VERSION
    fakedata_audit: dict = field(default_factory=dict)
    fakedata_series: dict[str, np.ndarray] = field(default_factory=dict)
    _raw_cache_key: str = field(default_factory=lambda: uuid.uuid4().hex, repr=False, compare=False)

    def fakedata_cache_signature(self) -> str:
        """Stable signature for cache isolation of FAKEDATA provenance."""
        Modes = ",".join(
            f"{T}:{D.get('mode', '')}:{D.get('eligible_bars', 0)}"
            for T, D in sorted((self.fakedata_audit or {}).items())
        )
        return (f"fake={int(bool(self.fakedata_enabled))};stage={STAGE_INITIAL_TUNING};"
                f"ver={self.fakedata_generator_version};method={FAKEDATA_GENERATOR_METHOD};"
                f"seed={int(self.fakedata_seed)};modes={Modes}")

    @property
    def cache_key(self) -> str:
        return f"{self._raw_cache_key}|{self.fakedata_cache_signature()}"

    def snapshot_id(self) -> str:
        return f"{self.source}:{self.first_day}:{self.last_day}:{len(self.tickers)}"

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
        Usable = sum(int(S.usable.sum()) for S in self.tickers.values())
        CodesNonempty = sum(int(sum(1 for C in S.codes.tolist() if C)) for S in self.tickers.values())
        Fake = sum(int(fakedata_mask(S).sum()) for S in self.tickers.values())
        Rows = sum(len(S) for S in self.tickers.values())
        return {
            "tickers": len(self.tickers), "rows": Rows, "usable": Usable,
            "quarantined": Quarantined, "pre_validation": PreVal,
            "right_censored": Censored, "codes_nonempty": CodesNonempty,
            "fakedata": Fake,
        }


def validate_arena_flags(Arena_: Arena) -> None:
    """Assert usable rows never overlap quarantine or pre_validation flags.

    Raises ValueError with ticker, count, positions, and dates for diagnosis.
    """
    for Name, S in sorted(Arena_.tickers.items()):
        for FlagName, Flag in (("quarantine", S.quarantine), ("pre_validation", S.pre_validation)):
            FlagArr = np.asarray(Flag, dtype=bool)
            if FlagArr.shape != S.usable.shape:
                raise ValueError(
                    f"flag length mismatch: ticker={Name} flag={FlagName} "
                    f"usable={S.usable.size} {FlagName}={FlagArr.size}"
                )
            Overlap = S.usable & FlagArr
            if bool(Overlap.any()):
                Positions = np.where(Overlap)[0][:5].tolist()
                Days = [to_iso(int(S.day[P])) if P < S.day.size else "?" for P in Positions]
                raise ValueError(
                    f"usable overlaps {FlagName}: ticker={Name} count={int(Overlap.sum())} "
                    f"first_positions={Positions} first_days={Days}"
                )


def report_eras(S: TickerSeries) -> tuple[int, ...]:
    return tuple(sorted(set(int(E) for E in S.era.tolist())))


# ------------------------------------------------------------ fakedata ------

def fakedata_mask(S: TickerSeries) -> np.ndarray:
    """Boolean FAKEDATA row mask for one series (all False when absent)."""
    Arr = getattr(S, "fakedata", None)
    if Arr is None:
        return np.zeros(len(S), dtype=bool)
    Arr = np.asarray(Arr, dtype=bool)
    if Arr.size != len(S):
        return np.zeros(len(S), dtype=bool)
    return Arr


def fakedata_cutoff_day(ReferenceDay: int | None) -> int | None:
    """Calendar-date cutoff: rows strictly before this day are older than 5 years.

    The reference is the snapshot's latest date. Exactly 5 calendar years back
    is the cutoff; a row on that date is not older than 5 years. A missing or
    invalid reference date fails closed (returns None).
    """
    try:
        Ref = int(ReferenceDay or 0)
        if Ref <= 0:
            return None
        Date = _dt.date.fromordinal(Ref)
        try:
            Cut = Date.replace(year=Date.year - FAKEDATA_CUTOFF_YEARS)
        except ValueError:                 # 29 Feb -> 28 Feb
            Cut = Date.replace(year=Date.year - FAKEDATA_CUTOFF_YEARS, day=28)
        return Cut.toordinal()
    except (ValueError, OverflowError):
        return None


def fakedata_eligible_mask(Days: np.ndarray, ReferenceDay: int | None) -> np.ndarray:
    """True only for row days strictly older than the 5-year cutoff."""
    Arr = np.asarray(Days, dtype=np.int64)
    Cut = fakedata_cutoff_day(ReferenceDay)
    if Cut is None:
        return np.zeros(Arr.size, dtype=bool)
    return Arr < int(Cut)


def _proxy_return_map(Arena_: Arena, BenchmarkTicker: str) -> tuple[dict[int, float], list[str]]:
    """Point-in-time equal-weighted peer returns on exact trading days.

    Peers are non-FAKEDATA shares in the same venue and currency. Each daily
    return uses only that peer's current and previous usable close. No future
    row is read and no survivorship filter is applied.
    """
    B = Arena_.tickers.get(BenchmarkTicker)
    if B is None:
        return {}, []
    PeerNames: list[str] = []
    PerDay: dict[int, list[float]] = {}
    for Name, S in sorted(Arena_.tickers.items()):
        if Name == BenchmarkTicker:
            continue
        if S.venue != B.venue or S.currency != B.currency:
            continue
        Fake = fakedata_mask(S)
        Ok = S.usable & ~Fake & np.isfinite(S.close) & (S.close > 0)
        if int(Ok.sum()) < 2:
            continue
        D = S.day[Ok]
        C = S.close[Ok].astype(float)
        R = C[1:] / C[:-1] - 1.0
        X = D[1:]
        Good = np.isfinite(R)
        if not bool(Good.any()):
            continue
        PeerNames.append(Name)
        for Day, Ret in zip(X[Good].tolist(), R[Good].tolist()):
            PerDay.setdefault(int(Day), []).append(float(Ret))
    if not PeerNames:
        return {}, []
    Out = {int(D): float(np.median(Vals)) for D, Vals in PerDay.items() if Vals}
    return Out, PeerNames


def _seed_int(*Parts: object) -> int:
    Text = "|".join(str(P) for P in Parts)
    return int(hashlib.sha256(Text.encode("utf-8")).hexdigest()[:16], 16)


def synthesize_fakedata_benchmark(Arena_: Arena, BenchmarkTicker: str, Seed: int | None = None) -> dict:
    """Synthesize a deterministic, no-lookahead benchmark close for FAKEDATA rows.

    Mode order:
      proxy      clean same-venue same-currency peer median returns
      fallback   seeded drift/vol returns anchored to last pre-cutoff close
      anchor_100 seeded drift/vol returns anchored to 100.0 when no anchor

    Missing/unusable rows stay NaN. Values are in memory only and are never
    written back to the database.
    """
    B = Arena_.tickers[BenchmarkTicker]
    Fake = fakedata_mask(B)
    Cut = fakedata_cutoff_day(Arena_.last_day)
    Eligible = Fake & B.usable & ~B.quarantine & ~B.pre_validation
    if Cut is not None:
        Eligible = Eligible & fakedata_eligible_mask(B.day, Arena_.last_day)
    else:
        Eligible = np.zeros(len(B), dtype=bool)
    SeedVal = int(Arena_.fakedata_seed if Seed is None else Seed)
    Version = Arena_.fakedata_generator_version
    CleanUsable = B.usable & ~Fake & np.isfinite(B.close) & (B.close > 0)
    AnchorPos: int | None = None
    for I in range(len(B)):
        if CleanUsable[I] and (Cut is None or int(B.day[I]) < int(Cut)):
            AnchorPos = I
    Anchor = float(B.close[AnchorPos]) if AnchorPos is not None else 100.0
    AnchorDay = int(B.day[AnchorPos]) if AnchorPos is not None else None

    Synth = np.full(len(B), np.nan)
    # Clean usable rows keep their real close; all gaps/halts stay NaN.
    Synth[CleanUsable] = B.close[CleanUsable].astype(float)
    Idx = np.where(Eligible)[0]
    if Idx.size == 0:
        return {
            "ticker": BenchmarkTicker, "mode": FAKEDATA_MODE_ANCHOR_100 if AnchorPos is None else FAKEDATA_MODE_FALLBACK,
            "generator_version": Version, "generator_method": FAKEDATA_GENERATOR_METHOD,
            "seed": SeedVal, "anchor": Anchor, "anchor_day": AnchorDay,
            "eligible_bars": 0, "proxy_peers": [], "proxy_reason": "no eligible fakedata rows",
            "series": Synth,
        }

    Proxy, Peers = _proxy_return_map(Arena_, BenchmarkTicker)
    ProxyOk = bool(Proxy) and all(int(B.day[I]) in Proxy for I in Idx)
    Mode = FAKEDATA_MODE_PROXY if ProxyOk else (FAKEDATA_MODE_FALLBACK if AnchorPos is not None else FAKEDATA_MODE_ANCHOR_100)
    ProxyReason = "" if ProxyOk else ("no peer proxy available" if not Proxy else "proxy missing on fakedata days")
    if ProxyOk:
        Rets = np.array([float(Proxy[int(B.day[I])]) for I in Idx], dtype=float)
    else:
        # Drift/vol matched to clean pre-cutoff benchmark returns when present.
        Prior = np.where(CleanUsable & (B.day < (Cut if Cut is not None else B.day.max() + 1)))[0]
        if Prior.size >= 2:
            C = B.close[Prior].astype(float)
            R = C[1:] / C[:-1] - 1.0
            R = R[np.isfinite(R)]
        else:
            R = np.empty(0)
        Drift = float(np.mean(R)) if R.size else 0.0
        Vol = float(np.std(R)) if R.size else 0.01
        Rng = np.random.default_rng(_seed_int(Arena_.snapshot_id(), BenchmarkTicker, SeedVal, Version))
        Rets = Rng.normal(Drift, Vol, size=Idx.size)

    Prev = Anchor
    for J, I in enumerate(Idx):
        Ret = float(Rets[J])
        if not np.isfinite(Ret):
            Synth[I] = np.nan
            continue
        Prev = Prev * (1.0 + Ret)
        Synth[I] = Prev if np.isfinite(Prev) and Prev > 0 else np.nan
    return {
        "ticker": BenchmarkTicker, "mode": Mode,
        "generator_version": Version, "generator_method": FAKEDATA_GENERATOR_METHOD,
        "seed": SeedVal, "anchor": Anchor, "anchor_day": AnchorDay,
        "eligible_bars": int(Idx.size), "proxy_peers": Peers, "proxy_reason": ProxyReason,
        "series": Synth,
    }


def apply_fakedata_synthesis(Arena_: Arena) -> dict:
    """Synthesize every benchmark ticker that has FAKEDATA rows; return the audit."""
    Audit: dict[str, dict] = {}
    for Name, S in sorted(Arena_.tickers.items()):
        if not bool(fakedata_mask(S).any()):
            continue
        Info = synthesize_fakedata_benchmark(Arena_, Name, Seed=Arena_.fakedata_seed)
        Series = Info.pop("series")
        Arena_.fakedata_series[Name] = Series
        Audit[Name] = Info
    Arena_.fakedata_audit = Audit
    return Audit


def ensure_fakedata_synthesized(Arena_: Arena) -> dict:
    if not Arena_.fakedata_audit:
        return apply_fakedata_synthesis(Arena_)
    return Arena_.fakedata_audit


BENCHMARK_REASON_ABSENT = "absent_in_arena"
BENCHMARK_REASON_ZERO = "zero_usable_bars"
BENCHMARK_REASON_STALE = "stale_or_short_coverage"
BENCHMARK_REASON_SCAN_SKIPPED = "scan_skipped"


def _benchmark_candidate(Arena_: Arena, Ticker: str) -> tuple[str, str]:
    """(candidate ticker name, source) from the share field or arena fallback."""
    S = Arena_.tickers.get(Ticker)
    Own = (S.benchmark or "").strip() if S is not None else ""
    if Own and Own != Ticker:
        return Own, "ticker_field"
    Default = (Arena_.benchmark_ticker or "").strip()
    if Default and Default != Ticker:
        return Default, "fallback"
    return "", ""


def benchmark_name(Arena_: Arena, Ticker: str) -> str | None:
    """Benchmark ticker for one share, or None when there is no usable benchmark.

    The share's own benchmark field is used first. When it is blank, equal to the
    share, or not loaded in the arena, Arena_.benchmark_ticker is the fallback.
    The benchmark must be another loaded ticker; a share never benchmarks itself.
    """
    Name, _Source = _benchmark_candidate(Arena_, Ticker)
    if Name and Name in Arena_.tickers:
        return Name
    return None


def benchmark_close(Arena_: Arena, Ticker: str, Days: np.ndarray, AllowFakeData: bool | None = None) -> np.ndarray | None:
    """Trailing as-of benchmark close on each given day, or None when unavailable.

    For each day, the value is the close of the last usable benchmark bar on or
    before that day (never a later bar). Days before the first benchmark bar get
    NaN. Returns None when the share has no benchmark in the arena or the
    benchmark has no usable close at all.

    FAKEDATA rows are masked unless AllowFakeData is true (default: the arena
    tuning flag). Scanner paths pass AllowFakeData=False. Synthetic FAKEDATA
    closes use exact-day alignment: halts and missing bars stay NaN and are
    never forward-filled.
    """
    Name = benchmark_name(Arena_, Ticker)
    if Name is None:
        return None
    S = Arena_.tickers[Name]
    Allow = bool(Arena_.fakedata_enabled) if AllowFakeData is None else bool(AllowFakeData)
    HasFake = bool(fakedata_mask(S).any())
    Query = np.asarray(Days, dtype=np.int64)
    if HasFake and Allow:
        ensure_fakedata_synthesized(Arena_)
        Synth = Arena_.fakedata_series.get(Name)
        if Synth is None:
            return None
        Ok = S.usable & np.isfinite(Synth)
        if not bool(Ok.any()):
            return None
        BDay = S.day[Ok]
        BClose = Synth[Ok].astype(float)
        Idx = np.searchsorted(BDay, Query, side="left")
        Out = np.full(Query.size, np.nan)
        In = Idx < BDay.size
        Match = np.zeros(Query.size, dtype=bool)
        Match[In] = BDay[Idx[In]] == Query[In]
        Out[Match] = BClose[Idx[Match]]
        return Out if bool(np.isfinite(Out).any()) else None
    if HasFake and not Allow:
        # Scanner mask: FAKEDATA benchmark rows are missing data, never carried.
        return None
    Ok = S.usable & np.isfinite(S.close) & (S.close > 0)
    if not bool(Ok.any()):
        return None
    BDay = S.day[Ok]
    BClose = S.close[Ok].astype(float)
    Idx = np.searchsorted(BDay, Query, side="right") - 1
    Out = np.full(Query.size, np.nan)
    Has = Idx >= 0
    Out[Has] = BClose[Idx[Has]]
    return Out if bool(np.isfinite(Out).any()) else None


def benchmark_diagnostics(Arena_: Arena, Ticker: str) -> dict:
    """Resolve one share's benchmark and record the concrete failure reason."""
    Name, Source = _benchmark_candidate(Arena_, Ticker)
    Out: dict = {
        "ticker": Ticker, "candidate": Name or None, "source": Source or None,
        "status": "unresolved", "resolved": False, "reason": "", "detail": "",
        "usable_bars": 0, "overlap_bars": 0, "trailing_gap_days": None,
    }
    if not Name:
        Out["reason"] = BENCHMARK_REASON_ABSENT
        Out["detail"] = "no benchmark field and no fallback ticker (or self-benchmark only)"
        return Out
    if Name in Arena_.scan_skipped:
        Out["reason"] = BENCHMARK_REASON_SCAN_SKIPPED
        Out["detail"] = f"scan_skipped: {Arena_.scan_skipped[Name]}"
        return Out
    B = Arena_.tickers.get(Name)
    if B is None:
        Out["reason"] = BENCHMARK_REASON_ABSENT
        Out["detail"] = f"benchmark ticker {Name} is not loaded in the arena"
        return Out
    if bool(fakedata_mask(B).any()) and not bool(Arena_.fakedata_enabled):
        Out["reason"] = BENCHMARK_REASON_FAKEDATA
        Out["detail"] = f"benchmark ticker {Name} has FAKEDATA rows and is masked"
        return Out
    Ok = B.usable & np.isfinite(B.close) & (B.close > 0)
    if bool(fakedata_mask(B).any()) and bool(Arena_.fakedata_enabled):
        ensure_fakedata_synthesized(Arena_)
        Synth = Arena_.fakedata_series.get(Name)
        Ok = Ok & np.isfinite(Synth) if Synth is not None else np.zeros(len(B), dtype=bool)
    UsableBars = int(Ok.sum())
    Out["usable_bars"] = UsableBars
    if UsableBars == 0:
        Out["reason"] = BENCHMARK_REASON_ZERO
        Out["detail"] = f"benchmark ticker {Name} has zero usable bars"
        return Out
    S = Arena_.tickers.get(Ticker)
    if S is not None and len(S) and B.day.size:
        InRange = Ok & (B.day >= int(S.day[0])) & (B.day <= int(S.day[-1]))
        OverlapBars = int(InRange.sum())
        Out["overlap_bars"] = OverlapBars
        LastUsable = int(B.day[Ok][-1])
        Gap = int(S.day[-1]) - LastUsable
        Out["trailing_gap_days"] = int(Gap)
        if OverlapBars < 2:
            Out["reason"] = BENCHMARK_REASON_STALE
            Out["detail"] = f"benchmark ticker {Name} has {OverlapBars} usable bars in the share range"
            return Out
        if Gap > int(Arena_.delist_gap_days):
            Out["reason"] = BENCHMARK_REASON_STALE
            Out["detail"] = f"benchmark ticker {Name} ends {Gap} days before the share"
            return Out
    Out["status"] = "resolved"
    Out["resolved"] = True
    return Out


def benchmark_available(Arena_: Arena, Ticker: str) -> bool:
    """True when the share resolves a benchmark ticker with usable coverage."""
    return bool(benchmark_diagnostics(Arena_, Ticker)["resolved"])


def benchmark_usable_bars(Arena_: Arena, Name: str) -> int:
    """Count usable bars of one ticker (0 when the ticker is not loaded)."""
    S = Arena_.tickers.get(str(Name or "").strip())
    if S is None:
        return 0
    Ok = S.usable & np.isfinite(S.close) & (S.close > 0)
    return int(Ok.sum())


def benchmark_coverage(Arena_: Arena) -> dict:
    """How many loaded tickers resolve a usable benchmark vs fall back to NaN.

    An unresolved fallback lookup is reported separately from a real proxy
    fallback: fallback_requested keeps the configured name, fallback_resolved is
    set only when that ticker actually resolves as a usable proxy, and
    fallback_status carries the concrete failure reason.
    """
    Missing: list[str] = []
    FailureReasons: dict[str, str] = {}
    ReasonCounts: dict[str, int] = {}
    Diagnostics: dict[str, dict] = {}
    Resolved = 0
    for T in sorted(Arena_.tickers):
        D = benchmark_diagnostics(Arena_, T)
        Diagnostics[T] = D
        if D["resolved"]:
            Resolved += 1
        else:
            Missing.append(T)
            Reason = str(D["reason"] or BENCHMARK_REASON_ABSENT)
            FailureReasons[T] = Reason
            ReasonCounts[Reason] = ReasonCounts.get(Reason, 0) + 1
    Total = len(Arena_.tickers)
    Requested = (Arena_.benchmark_ticker or "").strip() or None
    FallbackStatus = "none"
    FallbackReason = ""
    FallbackResolved: str | None = None
    if Requested is not None:
        FallbackReason = ""
        if Requested in Arena_.scan_skipped:
            FallbackStatus = "configured_scan_skipped"
            FallbackReason = BENCHMARK_REASON_SCAN_SKIPPED
        elif Requested not in Arena_.tickers:
            FallbackStatus = "configured_absent_in_arena"
            FallbackReason = BENCHMARK_REASON_ABSENT
        elif benchmark_usable_bars(Arena_, Requested) == 0:
            FallbackStatus = "configured_zero_usable_bars"
            FallbackReason = BENCHMARK_REASON_ZERO
        else:
            Used = any(
                D["candidate"] == Requested and D["source"] == "fallback" and D["resolved"]
                for D in Diagnostics.values()
            )
            if Used:
                FallbackStatus = "configured_usable"
                FallbackResolved = Requested
            else:
                FallbackStatus = "configured_stale_or_short_coverage"
                FallbackReason = BENCHMARK_REASON_STALE
    return {
        "schema": "sharescan_v2_benchmark_coverage_v2",
        "tickers": Total,
        "resolved": Resolved,
        "nan": Total - Resolved,
        "missing": Missing,
        "fallback": Requested,
        "fallback_requested": Requested,
        "fallback_resolved": FallbackResolved,
        "fallback_status": FallbackStatus,
        "fallback_reason": FallbackReason,
        "failure_reasons": FailureReasons,
        "reason_counts": ReasonCounts,
    }


def load_snapshot(
    DbPath: str | Path,
    Start: str | None = None,
    End: str | None = None,
    Tickers: list[str] | None = None,
    ValidatedFrom: str | None = None,
    DelistGapDays: int = 21,
    BenchmarkTicker: str | None = None,
    FakeData: bool = False,
    FakeDataSeed: int = 0,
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
        ScanSkipped: dict[str, str] = {}
        try:
            for R in Conn.execute("SELECT ticker, reason FROM scan_skipped ORDER BY rowid"):
                ScanSkipped[str(R["ticker"])] = str(R["reason"] or "")
        except sqlite3.Error:
            ScanSkipped = {}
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
        Fake = np.zeros(N, dtype=bool)
        Codes = np.empty(N, dtype=object)
        for I, R in enumerate(Items):
            D = to_day(R["ts"])
            Day[I] = D
            Cs = split_codes(R["row_codes"])
            Codes[I] = ";".join(Cs)
            Fake[I] = FAKEDATA_CODE in Cs
            CheckCodes = [X for X in Cs if X != FAKEDATA_CODE]
            C = R["close"]
            Ok = (not CheckCodes or all(X in ALLOWED_FLAGS for X in CheckCodes)) and C is not None and np.isfinite(C) and float(C) > 0
            Usable[I] = bool(Ok)
            Quar[I] = not Ok
            for Arr, Key in ((Open, "open"), (High, "high"), (Low, "low"), (Close, "close"), (Vol, "volume")):
                V = R[Key]
                if V is not None and np.isfinite(V):
                    Arr[I] = float(V)
        Pre = np.zeros(N, dtype=bool)
        if ValidatedDay is not None:
            Pre = Day < ValidatedDay
        # Pre-validation bars are suspect: never usable, never counted as a
        # usable benchmark bar or event anchor. Quarantine stays the data-quality
        # flag (bad row_codes or bad close).
        Usable = Usable & ~Pre
        Era = np.array([era_of_year(_dt.date.fromordinal(int(D)).year) for D in Day], dtype=np.int64)
        Built[T] = TickerSeries(
            ticker=T, venue=Venue, currency=Currency,
            price_unit=(M["price_unit"] or "") if M else "",
            category=(M["category"] or "") if M else "",
            instrument_type=(M["instrument_type"] or "") if M else "",
            benchmark=(M["benchmark"] or "") if M else "",
            day=Day, open=Open, high=High, low=Low, close=Close, volume=Vol,
            usable=Usable, quarantine=Quar, pre_validation=Pre,
            right_censored=np.zeros(N, dtype=bool), era=Era, codes=Codes, fakedata=Fake,
        )
        AllDays.update(int(D) for D in Day)

    Dates = np.array(sorted(AllDays), dtype=np.int64)
    LastDay = int(Dates[-1]) if Dates.size else 0
    for S in Built.values():
        if len(S) and LastDay and (LastDay - int(S.day[-1])) > DelistGapDays:
            S.right_censored[-1] = True
        # FAKEDATA precedence: quarantine/pre-validation always win. Default
        # readers never see FAKEDATA as usable. Tuning opt-in sees only rows
        # strictly older than 5 years from the snapshot reference date.
        Fake = fakedata_mask(S)
        if bool(Fake.any()):
            Eligible = fakedata_eligible_mask(S.day, LastDay) & ~S.quarantine & ~S.pre_validation
            if FakeData:
                S.usable = S.usable & (~Fake | Eligible)
            else:
                S.usable = S.usable & ~Fake

    Arena_ = Arena(
        dates=Dates, tickers=Built, validated_from=ValidatedDay, delist_gap_days=DelistGapDays,
        source=str(Path_), benchmark_ticker=BenchmarkTicker, scan_skipped=ScanSkipped,
        fakedata_enabled=bool(FakeData), fakedata_seed=int(FakeDataSeed),
    )
    if FakeData:
        apply_fakedata_synthesis(Arena_)
    validate_arena_flags(Arena_)
    return Arena_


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
