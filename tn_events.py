"""tn_events.py - immutable ternary event table for ShareScan, plus matched sampling and null labels.

Every anchor bar (ticker, anchor date, horizon, venue) gets one label:

    GOOD = +1   forward net return >= +threshold
    FLAT =  0   inside the band
    BAD  = -1   forward net return <= -threshold

Thresholds come from one of two scales:

    vol     threshold = max(min_move, k_sigma * trailing daily vol * sqrt(horizon))
            (trailing volatility of the same share; tests its own move size)
    cohort  threshold = the share's cross-section rank among all valid shares on
            the same anchor date and venue: top cohort_top share GOOD, bottom
            cohort_bottom share BAD, the rest FLAT. Small groups are censored.

Censoring is explicit (censored=True, label 0) and never counts as FLAT:
    REASON_OK = 0
    END_OF_HISTORY = 1      fewer than horizon usable forward bars (delisting,
                            end of data, long gap)
    MISSING_VOL = 2         not enough trailing returns for the volatility
    SMALL_COHORT = 3        cohort group below min_cohort on that date
    MISSING_BENCHMARK = 4   use_relative=True and rel_ret is non-finite

Labels are computed once and frozen: every candidate is scored on the same
ground truth. Rows stay in a canonical order: ticker, anchor_pos.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field, replace

import numpy as np

from tn_arena import (
    Arena, TickerSeries, era_of_year, fakedata_mask, FAKEDATA_FULL_THRESHOLD,
)
from tn_outcomes import Costs, compute_outcome

GOOD = 1
FLAT = 0
BAD = -1
REASON_OK = 0
END_OF_HISTORY = 1
MISSING_VOL = 2
SMALL_COHORT = 3
MISSING_BENCHMARK = 4
NO_USABLE_BARS = 5
REASON_NAMES = {
    REASON_OK: "ok",
    END_OF_HISTORY: "end_of_history",
    MISSING_VOL: "missing_vol",
    SMALL_COHORT: "small_cohort",
    MISSING_BENCHMARK: "missing_benchmark",
    NO_USABLE_BARS: "no_usable_bars",
}

FAKEDATA_CLEAN = "CLEAN"
FAKEDATA_PARTIAL = "PARTIAL_FAKEDATA"
FAKEDATA_FULL = "FULL_FAKEDATA"
FAKEDATA_CENSORED = "CENSORED_NO_USABLE_BARS"
FAKEDATA_TAGS = (FAKEDATA_CLEAN, FAKEDATA_PARTIAL, FAKEDATA_FULL, FAKEDATA_CENSORED)
BLOCKED_FAKEDATA_TAGS = (FAKEDATA_PARTIAL, FAKEDATA_FULL, FAKEDATA_CENSORED)


@dataclass(frozen=True)
class EventConfig:
    horizon: int = 28
    scale: str = "vol"             # "vol" or "cohort"
    k_sigma: float = 0.75
    min_move: float = 0.02
    vol_window: int = 60
    cohort_top: float = 0.30
    cohort_bottom: float = 0.30
    min_cohort: int = 20
    stop: float = 0.10
    target: float = 0.08
    use_relative: bool = False     # label on venue-relative return when a benchmark exists
    costs: Costs = field(default_factory=Costs)

    def __post_init__(self) -> None:
        if self.scale not in ("vol", "cohort"):
            raise ValueError("scale must be 'vol' or 'cohort'")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.scale == "cohort":
            if not (0.0 < self.cohort_top < 0.5 and 0.0 < self.cohort_bottom < 0.5):
                raise ValueError("cohort_top and cohort_bottom must be in (0, 0.5)")


@dataclass
class EventTable:
    """Column store of frozen events. Build with build_events(); do not edit in place."""
    ticker: np.ndarray            # object (str)
    anchor_pos: np.ndarray        # int64, bar index inside the ticker's arrays
    anchor_day: np.ndarray        # int64, ordinal day
    horizon: np.ndarray           # int64
    venue: np.ndarray             # object (str)
    decade: np.ndarray            # int64, decade start year
    label: np.ndarray             # int8: GOOD/FLAT/BAD (0 when censored)
    censored: np.ndarray          # bool
    reason: np.ndarray            # int8: REASON_*
    net_ret: np.ndarray           # float64 (NaN when no forward bar)
    rel_ret: np.ndarray           # float64 (NaN when no benchmark)
    sigma: np.ndarray             # float64, forward volatility scale
    threshold: np.ndarray         # float64, label band half-width
    mae: np.ndarray               # float64
    mfe: np.ndarray               # float64
    n_obs: np.ndarray             # int16
    fakedata_tag: np.ndarray      # object: CLEAN/PARTIAL_FAKEDATA/FULL_FAKEDATA/CENSORED_NO_USABLE_BARS
    fakedata_bars: np.ndarray     # int16, FAKEDATA bars in the forward window
    usable_bars: np.ndarray       # int16, usable bars in the forward window
    config: EventConfig | None = None

    def __len__(self) -> int:
        return int(self.label.size)

    def valid_mask(self) -> np.ndarray:
        return ~self.censored

    def freeze(self) -> "EventTable":
        for Name, Arr in self.__dict__.items():
            if isinstance(Arr, np.ndarray):
                Arr.setflags(write=False)
        return self

    def class_counts(self) -> dict[str, int]:
        V = self.valid_mask()
        return {
            "good": int(np.sum(self.label[V] == GOOD)),
            "flat": int(np.sum(self.label[V] == FLAT)),
            "bad": int(np.sum(self.label[V] == BAD)),
            "censored": int(np.sum(~V)),
        }

    def reason_counts(self) -> dict[str, int]:
        Out: dict[str, int] = {}
        for Code in self.reason.tolist():
            Name = REASON_NAMES.get(int(Code), str(int(Code)))
            Out[Name] = Out.get(Name, 0) + 1
        return dict(sorted(Out.items()))

    def fakedata_tag_counts(self) -> dict[str, int]:
        Out: dict[str, int] = {}
        for Tag in self.fakedata_tag.tolist():
            Name = str(Tag)
            Out[Name] = Out.get(Name, 0) + 1
        return dict(sorted(Out.items()))

    def clean_mask(self) -> np.ndarray:
        """Valid events with no FAKEDATA bars in the horizon window."""
        return self.valid_mask() & (self.fakedata_tag == FAKEDATA_CLEAN)

    def accept_eligible_mask(self) -> np.ndarray:
        """Only CLEAN valid events may ever reach final Accept/promotion."""
        return self.clean_mask()

    def counts_by_decade(self) -> dict[int, dict[str, int]]:
        Out: dict[int, dict[str, int]] = {}
        for Dec in sorted(set(int(D) for D in self.decade.tolist())):
            M = self.decade == Dec
            V = M & self.valid_mask()
            Out[Dec] = {
                "good": int(np.sum(self.label[V] == GOOD)),
                "flat": int(np.sum(self.label[V] == FLAT)),
                "bad": int(np.sum(self.label[V] == BAD)),
                "censored": int(np.sum(M & ~V)),
                "events": int(np.sum(M)),
            }
        return Out

    def __getitem__(self, Mask: np.ndarray) -> "EventTable":
        return self.subset(Mask)

    def subset(self, Mask: np.ndarray) -> "EventTable":
        Mask = np.asarray(Mask, dtype=bool)
        Kw = {}
        for Name, Arr in self.__dict__.items():
            if isinstance(Arr, np.ndarray):
                Kw[Name] = Arr[Mask].copy()
        Kw["config"] = self.config
        return EventTable(**Kw).freeze()


def _sigma_forward(Series: TickerSeries, Horizon: int, VolWindow: int) -> np.ndarray:
    """Forward volatility scale per bar position (NaN when not usable or too short)."""
    Out = np.full(len(Series), np.nan)
    Up = np.where(Series.usable)[0]
    C = Series.close[Up].astype(np.float64)
    M = C.size
    if M < 3:
        return Out
    R = C[1:] / C[:-1] - 1.0
    CS = np.concatenate([[0.0], np.cumsum(R)])
    CS2 = np.concatenate([[0.0], np.cumsum(R * R)])
    I = np.arange(1, M)
    Lo = np.maximum(1, I - VolWindow + 1)
    Count = I - Lo + 1
    S1 = CS[I] - CS[Lo - 1]
    S2 = CS2[I] - CS2[Lo - 1]
    Var = (S2 - S1 * S1 / Count) / np.maximum(Count - 1, 1)
    Sig = np.sqrt(np.maximum(Var, 0.0)) * np.sqrt(Horizon)
    Sig[Count < max(2, VolWindow // 2)] = np.nan
    Out[Up[1:]] = Sig
    return Out


def _decade_of_day(Day: int) -> int:
    return era_of_year(_dt.date.fromordinal(int(Day)).year)


def _cohort_labels(Net: np.ndarray, Valid: np.ndarray, Years: np.ndarray, Venue: object, Top: float, Bottom: float, MinCohort: int):
    """Cohort labels on net return for one anchor date and venue."""
    Labels = np.zeros(Net.size, dtype=np.int8)
    Censored = ~Valid
    Reason = np.where(Valid, REASON_OK, END_OF_HISTORY).astype(np.int8)
    Idx = np.where(Valid)[0]
    if Idx.size < MinCohort:
        Censored[Idx] = True
        Reason[Idx] = SMALL_COHORT
        return Labels, Censored, Reason
    Order = Idx[np.argsort(Net[Idx], kind="mergesort")]
    NTop = max(1, int(np.floor(Idx.size * Top)))
    NBot = max(1, int(np.floor(Idx.size * Bottom)))
    if NTop + NBot > Idx.size:
        NTop = NBot = Idx.size // 2
    Labels[Order[-NTop:]] = GOOD
    Labels[Order[:NBot]] = BAD
    return Labels, Censored, Reason


def build_events(
    Arena_: Arena,
    Config: EventConfig | None = None,
    Tickers: list[str] | None = None,
) -> EventTable:
    """Build the immutable event table for every usable anchor bar in the arena."""
    Cfg = Config or EventConfig()
    Names = [T for T in (Tickers or Arena_.tickers.keys()) if T in Arena_.tickers]

    Blocks = []   # per ticker arrays + per-anchor info
    for T in Names:
        S = Arena_.tickers[T]
        Usable = np.where(S.usable)[0]
        if Usable.size == 0:
            continue
        Sig = _sigma_forward(S, Cfg.horizon, Cfg.vol_window) if Cfg.scale == "vol" else np.zeros(len(S))
        Pos, Day, Net, Rel, Mae, Mfe, NObs, Cens, Rsn, MfeKeep = [], [], [], [], [], [], [], [], [], []
        Tags, FakeBars, UsableBars = [], [], []
        FakeMask = fakedata_mask(S)
        for P in Usable:
            P = int(P)
            O = compute_outcome(Arena_, S, P, Cfg.horizon, Cfg.costs.round_trip(S), Cfg.stop, Cfg.target)
            if O is None:
                continue
            Pos.append(P)
            Day.append(O.anchor_day)
            Mfe.append(O.mae)
            MfeKeep.append(O.mfe)
            Net.append(O.net_ret)
            Rel.append(np.nan if O.rel_ret is None else O.rel_ret)
            NObs.append(O.n_obs)
            Cens.append(O.censored)
            Rsn.append(END_OF_HISTORY if O.censored else REASON_OK)
            Follow = np.where(S.usable[P + 1:])[0] + P + 1
            Win = Follow[: Cfg.horizon]
            NUsable = int(Win.size)
            NFake = int(FakeMask[Win].sum()) if NUsable else 0
            UsableBars.append(NUsable)
            FakeBars.append(NFake)
            if NUsable == 0:
                Tags.append(FAKEDATA_CENSORED)
            elif NFake == 0:
                Tags.append(FAKEDATA_CLEAN)
            elif NFake / float(NUsable) >= FAKEDATA_FULL_THRESHOLD:
                Tags.append(FAKEDATA_FULL)
            else:
                Tags.append(FAKEDATA_PARTIAL)
        if not Pos:
            continue
        Blocks.append({
            "ticker": T, "venue": S.venue,
            "pos": np.array(Pos, dtype=np.int64), "day": np.array(Day, dtype=np.int64),
            "net": np.array(Net, dtype=np.float64), "rel": np.array(Rel, dtype=np.float64),
            "mae": np.array(Mfe, dtype=np.float64), "mfe": np.array(MfeKeep, dtype=np.float64),
            "n_obs": np.array(NObs, dtype=np.int16),
            "cens": np.array(Cens, dtype=bool), "reason": np.array(Rsn, dtype=np.int8),
            "sigma": Sig[np.array(Pos, dtype=np.int64)] if Cfg.scale == "vol" else np.full(len(Pos), np.nan),
            "tags": np.array(Tags, dtype=object), "fake_bars": np.array(FakeBars, dtype=np.int16),
            "usable_bars": np.array(UsableBars, dtype=np.int16),
        })

    # Column assembly
    Cols = {K: [] for K in ("ticker", "pos", "day", "venue", "label", "cens", "reason", "net", "rel",
                            "sigma", "threshold", "mae", "mfe", "n_obs", "tags", "fake_bars", "usable_bars")}
    for B in Blocks:
        n = B["pos"].size
        Cols["ticker"].append(np.full(n, B["ticker"], dtype=object))
        Cols["pos"].append(B["pos"])
        Cols["day"].append(B["day"])
        Cols["venue"].append(np.full(n, B["venue"], dtype=object))
        Cols["net"].append(B["net"])
        Cols["rel"].append(B["rel"])
        Cols["mae"].append(B["mae"])
        Cols["mfe"].append(B["mfe"])
        Cols["n_obs"].append(B["n_obs"])
        Cols["cens"].append(B["cens"])
        Cols["reason"].append(B["reason"])
        Cols["sigma"].append(B["sigma"])
        Cols["label"].append(np.zeros(n, dtype=np.int8))
        Cols["threshold"].append(np.full(n, np.nan))
        Cols["tags"].append(B["tags"])
        Cols["fake_bars"].append(B["fake_bars"])
        Cols["usable_bars"].append(B["usable_bars"])
    if not Blocks:
        Empty = np.empty(0)
        return EventTable(
            ticker=np.empty(0, dtype=object), anchor_pos=np.empty(0, dtype=np.int64), anchor_day=np.empty(0, dtype=np.int64),
            horizon=np.empty(0, dtype=np.int64), venue=np.empty(0, dtype=object), decade=np.empty(0, dtype=np.int64),
            label=np.empty(0, dtype=np.int8), censored=np.empty(0, dtype=bool), reason=np.empty(0, dtype=np.int8),
            net_ret=Empty, rel_ret=Empty, sigma=Empty, threshold=Empty, mae=Empty, mfe=Empty,
            n_obs=np.empty(0, dtype=np.int16),
            fakedata_tag=np.empty(0, dtype=object), fakedata_bars=np.empty(0, dtype=np.int16),
            usable_bars=np.empty(0, dtype=np.int16), config=Cfg,
        ).freeze()
    for K in Cols:
        Cols[K] = np.concatenate(Cols[K]) if Cols[K] else np.empty(0)

    Day = Cols["day"]
    Venue = Cols["venue"]
    Label = Cols["label"]
    Cens = Cols["cens"].copy()
    Reason = Cols["reason"].copy()
    Net = Cols["net"]
    Rel = Cols["rel"]
    Sigma = Cols["sigma"]
    Threshold = Cols["threshold"]

    if Cfg.use_relative:
        # Relative-labelled tables never silently fall back to net_ret: a
        # non-finite rel_ret is an explicit MISSING_BENCHMARK censoring.
        NoBench = (~Cens) & ~np.isfinite(Rel)
        Cens[NoBench] = True
        Reason[NoBench] = MISSING_BENCHMARK

    if Cfg.scale == "vol":
        BadScale = (~Cens) & ~np.isfinite(Sigma)
        Cens[BadScale] = True
        Reason[BadScale] = MISSING_VOL
        for I in np.where(~Cens)[0]:
            Use = Rel[I] if Cfg.use_relative else Net[I]
            Thr = max(Cfg.min_move, Cfg.k_sigma * Sigma[I])
            Threshold[I] = Thr
            Label[I] = GOOD if Use >= Thr else (BAD if Use <= -Thr else FLAT)
    else:
        Use = np.where(Cfg.use_relative, Rel, Net)
        for D in np.unique(Day):
            for V in np.unique(Venue[Day == D]):
                Group = np.where((Day == D) & (Venue == V))[0]
                WasCens = Cens[Group].copy()
                L, C_, R_ = _cohort_labels(Use[Group], ~WasCens, np.zeros(Group.size), V,
                                           Cfg.cohort_top, Cfg.cohort_bottom, Cfg.min_cohort)
                Label[Group] = L
                Cens[Group] = WasCens | C_
                Reason[Group] = np.where(WasCens, Reason[Group], R_)
                # record the effective band for the diagnostics
                if np.any(L == GOOD):
                    Threshold[Group[L == GOOD]] = np.nanmin(Use[Group[L == GOOD]])
                if np.any(L == BAD):
                    Threshold[Group[L == BAD]] = np.nanmax(Use[Group[L == BAD]])
        # keep only the threshold of good/bad rows meaningful; flat rows carry NaN
        Threshold[(Label == FLAT)] = np.nan

    Decade = np.array([_decade_of_day(int(D)) for D in Day.tolist()], dtype=np.int64)
    # canonical order: ticker then anchor_pos (already sorted), guarantee with a stable sort
    KeyOrder = np.lexsort((Cols["pos"], Cols["ticker"]))
    return EventTable(
        ticker=Cols["ticker"][KeyOrder],
        anchor_pos=Cols["pos"][KeyOrder],
        anchor_day=Day[KeyOrder],
        horizon=np.full(Day.size, Cfg.horizon, dtype=np.int64)[KeyOrder],
        venue=Venue[KeyOrder],
        decade=Decade[KeyOrder],
        label=Label[KeyOrder],
        censored=Cens[KeyOrder],
        reason=Reason[KeyOrder],
        net_ret=Net[KeyOrder],
        rel_ret=Rel[KeyOrder],
        sigma=Sigma[KeyOrder],
        threshold=Threshold[KeyOrder],
        mae=Cols["mae"][KeyOrder],
        mfe=Cols["mfe"][KeyOrder],
        n_obs=Cols["n_obs"][KeyOrder],
        fakedata_tag=Cols["tags"][KeyOrder],
        fakedata_bars=Cols["fake_bars"][KeyOrder],
        usable_bars=Cols["usable_bars"][KeyOrder],
        config=Cfg,
    ).freeze()


# --------------------------------------------------- sampling and nulls ------

def matched_sample(
    Table: EventTable,
    Seed: int = 0,
    Balance: str = "good_bad",
    PerClassPerDecade: int | None = None,
) -> EventTable:
    """Deterministic matched subsample of valid events.

    Balance="good_bad": inside each venue and decade, downsample the larger of
    GOOD and BAD to the size of the smaller, and FLAT to the same size.
    Balance="none": no balancing.
    PerClassPerDecade caps each class in each decade (after balancing).
    Censored rows are dropped (they are not training events).
    """
    Rng = np.random.default_rng(int(Seed))
    V = Table.valid_mask()
    Keep = np.zeros(len(Table), dtype=bool)
    for Dec in sorted(set(int(D) for D in Table.decade.tolist())):
        for Ven in sorted(set(str(X) for X in Table.venue.tolist())):
            Base = V & (Table.decade == Dec) & (Table.venue == Ven)
            IdxGood = np.where(Base & (Table.label == GOOD))[0]
            IdxBad = np.where(Base & (Table.label == BAD))[0]
            IdxFlat = np.where(Base & (Table.label == FLAT))[0]
            if Balance == "good_bad":
                Small = min(IdxGood.size, IdxBad.size, IdxFlat.size)
                for Idx in (IdxGood, IdxBad, IdxFlat):
                    Cap = Small
                    if PerClassPerDecade is not None:
                        Cap = min(Cap, int(PerClassPerDecade))
                    if Idx.size > Cap:
                        Idx = np.sort(Rng.choice(Idx, size=Cap, replace=False))
                    Keep[Idx] = True
            else:
                for Idx in (IdxGood, IdxBad, IdxFlat):
                    if PerClassPerDecade is not None and Idx.size > int(PerClassPerDecade):
                        Idx = np.sort(Rng.choice(Idx, size=int(PerClassPerDecade), replace=False))
                    Keep[Idx] = True
    return Table.subset(Keep)


def shuffle_null(Table: EventTable, Seed: int = 0) -> EventTable:
    """Shuffled labels: valid labels are permuted across the whole table.

    Class counts are preserved exactly; the link between a label and its date,
    ticker, venue or era is broken.
    """
    Rng = np.random.default_rng(int(Seed))
    Labels = Table.label.copy()
    V = np.where(Table.valid_mask())[0]
    if V.size > 1:
        Labels[V] = Rng.permutation(Labels[V])
    return replace(Table, label=Labels).freeze()


def circular_shift_null(Table: EventTable, Seed: int = 0) -> EventTable:
    """Circular-shift null: inside each ticker the valid label sequence is rotated
    by a random offset (1..n-1). Label runs and class counts stay intact; the
    timing of each label against its own anchor date moves."""
    Rng = np.random.default_rng(int(Seed))
    Labels = Table.label.copy()
    V = np.where(Table.valid_mask())[0]
    if V.size == 0:
        return replace(Table, label=Labels).freeze()
    Tickers_ = Table.ticker[V]
    for Name in sorted(set(str(X) for X in Tickers_.tolist())):
        Idx = V[Tickers_ == Name]
        if Idx.size < 2:
            continue
        Shift = int(Rng.integers(1, Idx.size))
        Labels[Idx] = np.roll(Labels[Idx], Shift)
    return replace(Table, label=Labels).freeze()
