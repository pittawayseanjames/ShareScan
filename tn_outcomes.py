"""tn_outcomes.py - independent forward outcome and path metrics for ShareScan.

One anchor bar and a horizon (in trading bars of the same ticker, default 28
bars = about 4 weeks) give:

  gross_ret   exit close / entry close - 1
  net_ret     gross_ret minus the round-trip cost of the venue/instrument
  bench_ret   the share's benchmark return over the same two dates (None if
              the benchmark is absent from the arena)
  rel_ret     net_ret minus bench_ret (venue-relative return), None if no bench
  mae, mfe    worst low and best high in the forward window, against entry
  hit_stop    stop level touched first, hit_target target level touched first,
              first_touch: "stop", "target" or "none"
  n_obs       usable forward bars seen (<= horizon)
  available   True when all `horizon` forward bars exist (not censored)

Censoring (available=False, censored=True): the ticker runs out of usable bars
before the horizon ends (end of history, delisting, or long gap). reason says
which: "end_of_history".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tn_arena import Arena, TickerSeries, benchmark_close, benchmark_name

FUND_WORDS = ("etf", "etc", "fund", "trust", "closed-end", "investment")


@dataclass(frozen=True)
class Costs:
    """Round-trip cost fractions (buy and sell together)."""
    us: float = 0.0126
    uk_share: float = 0.0060
    uk_fund: float = 0.0010

    def round_trip(self, Series: TickerSeries) -> float:
        if Series.venue == "UK":
            Kind = f"{Series.instrument_type} {Series.category}".lower()
            return self.uk_fund if any(W in Kind for W in FUND_WORDS) else self.uk_share
        return self.us


@dataclass(frozen=True)
class Outcome:
    ticker: str
    anchor_pos: int
    anchor_day: int
    horizon: int
    entry: float
    exit: float
    gross_ret: float
    net_ret: float
    cost: float
    bench_ret: float | None
    rel_ret: float | None
    mae: float
    mfe: float
    hit_stop: bool
    hit_target: bool
    first_touch: str
    n_obs: int
    available: bool
    censored: bool
    reason: str


def _benchmark_return(Arena_: Arena, Series: TickerSeries, StartDay: int, EndDay: int) -> float | None:
    """Benchmark close-to-close return between two dates, or None if not available.

    Uses the same resolution as benchmark_close(), including the share's own
    benchmark field, the arena fallback ticker, and the no-self-benchmark rule.
    Trailing as-of closes make this agree with benchmark_close().
    """
    if benchmark_name(Arena_, Series.ticker) is None:
        return None
    Close = benchmark_close(Arena_, Series.ticker, np.array([int(StartDay), int(EndDay)], dtype=np.int64))
    if Close is None or not bool(np.all(np.isfinite(Close))):
        return None
    A, Z = float(Close[0]), float(Close[1])
    if A <= 0:
        return None
    return Z / A - 1.0


def compute_outcome(
    Arena_: Arena,
    Series: TickerSeries,
    AnchorPos: int,
    Horizon: int = 28,
    Cost: float | None = None,
    Stop: float = 0.10,
    Target: float = 0.08,
) -> Outcome | None:
    """Forward outcome from one anchor bar. Returns None when the anchor is unusable."""
    N = len(Series)
    AnchorPos = int(AnchorPos)
    if AnchorPos < 0 or AnchorPos >= N or not Series.usable[AnchorPos]:
        return None
    if Horizon < 1:
        raise ValueError("horizon must be >= 1")
    Entry = float(Series.close[AnchorPos])
    AnchorDay = int(Series.day[AnchorPos])
    if not np.isfinite(Entry) or Entry <= 0:
        return None

    Later = np.arange(AnchorPos + 1, N, dtype=np.int64)
    Later = Later[Series.usable[Later]]
    Forward = Later[:Horizon]
    NObs = int(Forward.size)
    Available = NObs == Horizon
    Ceil = Cost if Cost is not None else Costs().round_trip(Series)

    if NObs == 0:
        return Outcome(
            ticker=Series.ticker, anchor_pos=AnchorPos, anchor_day=AnchorDay, horizon=int(Horizon),
            entry=Entry, exit=float("nan"), gross_ret=float("nan"), net_ret=float("nan"), cost=float(Ceil),
            bench_ret=None, rel_ret=None, mae=float("nan"), mfe=float("nan"),
            hit_stop=False, hit_target=False, first_touch="none", n_obs=0,
            available=False, censored=True, reason="end_of_history",
        )

    Exit = float(Series.close[Forward[-1]])
    Gross = Exit / Entry - 1.0
    Net = Gross - Ceil
    Low = Series.low[Forward]
    High = Series.high[Forward]
    Low = Low[np.isfinite(Low)]
    High = High[np.isfinite(High)]
    Mae = float(np.min(Low) / Entry - 1.0) if Low.size else float("nan")
    Mfe = float(np.max(High) / Entry - 1.0) if High.size else float("nan")
    StopLevel = Entry * (1.0 - Stop)
    TargetLevel = Entry * (1.0 + Target)
    FirstTouch = "none"
    HitStop = HitTarget = False
    for J in Forward:
        HitS = bool(np.isfinite(Series.low[J]) and Series.low[J] <= StopLevel)
        HitT = bool(np.isfinite(Series.high[J]) and Series.high[J] >= TargetLevel)
        HitStop = HitStop or HitS
        HitTarget = HitTarget or HitT
        if FirstTouch == "none" and (HitS or HitT):
            FirstTouch = "stop" if HitS else "target"
    ExitDay = int(Series.day[Forward[-1]])
    Bench = _benchmark_return(Arena_, Series, AnchorDay, ExitDay)
    Rel = (Net - Bench) if Bench is not None else None
    Reason = "" if Available else "end_of_history"
    return Outcome(
        ticker=Series.ticker, anchor_pos=AnchorPos, anchor_day=AnchorDay, horizon=int(Horizon),
        entry=Entry, exit=Exit, gross_ret=Gross, net_ret=Net, cost=float(Ceil),
        bench_ret=Bench, rel_ret=Rel, mae=Mae, mfe=Mfe,
        hit_stop=HitStop, hit_target=HitTarget, first_touch=FirstTouch,
        n_obs=NObs, available=Available, censored=not Available, reason=Reason,
    )
