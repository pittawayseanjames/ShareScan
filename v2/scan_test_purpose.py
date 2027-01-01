"""scan_test_purpose.py - V2 metadata: the purpose of each of the 106 ShareScan test IDs.

Frozen data, no runtime import of scan_tests.py. The parity test
(v2/tests/test_v2_parity.py) checks these IDs against scan_tests.REGISTRY.

PURPOSE says what a test is for, which is not the same as its ranking Direction
or its legacy Role:

  RECOVERY       the test measures the bounce or the setup for it (fall depth,
                 higher low, recovery speed, momentum take-off).
  FAILURE_RISK   the test measures the risk of another fall, a false move, an
                 overextended entry, or a cost/quality penalty.
  CONTEXT        the test describes the environment (market, regime, volume
                 and liquidity, session habits, data coverage), not the share's
                 own recovery.
  MIXED          the test mixes recovery and risk, or its reading can help or
                 hurt depending on the situation.

Info-only tests (7, legacy Role "Info") are never scored or ranked. They are
listed here with purpose CONTEXT.
"""
from __future__ import annotations

RECOVERY = "RECOVERY"
FAILURE_RISK = "FAILURE_RISK"
CONTEXT = "CONTEXT"
MIXED = "MIXED"
PURPOSES = (RECOVERY, FAILURE_RISK, CONTEXT, MIXED)

# (TestID, PURPOSE). Order follows scan_tests.REGISTRY.
_BASE: tuple[tuple[str, str], ...] = (
    # Recovery, Turn, Trend, Risk
    ("Drawdown_252", RECOVERY),
    ("Range_Pos_252", RECOVERY),
    ("Mom_20", RECOVERY),
    ("Rel_Mom_60", RECOVERY),
    ("Dist_SMA_50", RECOVERY),
    ("Vol_Ratio", FAILURE_RISK),
    ("ATR_Pct", FAILURE_RISK),
    ("Trend_SMA50_Falling", FAILURE_RISK),
    ("T3_Close_Location_Weak", FAILURE_RISK),
    ("T_Open_Close_Fade", FAILURE_RISK),
    # RecoveryQuality
    ("M1_Selling_Exhaustion", RECOVERY),
    ("M2_Down_Volume_Dryup", RECOVERY),
    ("M4_Higher_Low", RECOVERY),
    ("M5_Failed_Breakdown", RECOVERY),
    ("M6_Support_Touches", RECOVERY),
    ("M7_Bounce_Failure_Freq", FAILURE_RISK),
    ("M8_Recovery_Speed", RECOVERY),
    ("M9_Drawdown_Duration", RECOVERY),
    ("M10_Vol_Compression", RECOVERY),
    ("M11_Downside_Mom_Divergence", RECOVERY),
    ("M12_Recovery_Persistence", RECOVERY),
    ("M13_Capitulation", RECOVERY),
    ("M14_ATR_Floor", MIXED),
    ("M15_Rebound_Giveback", FAILURE_RISK),
    ("M17_Recovery_Consistency", RECOVERY),
    ("M18_New_Low_Count", FAILURE_RISK),
    ("M18_New_Low_Severity", FAILURE_RISK),
    ("M20_Recovery_Age", RECOVERY),
    ("M21_Fall_Recovery_Asymmetry", RECOVERY),
    ("M23_Stabilisation", RECOVERY),
    # TakeOff, Momentum
    ("N1_Mom_Acceleration", RECOVERY),
    ("N2_RelStrength_Accel", RECOVERY),
    ("N3_Range_Compression", RECOVERY),
    ("N4_Breakout_Volume", RECOVERY),
    ("N5_Breakout_Retention", RECOVERY),
    ("N6_Dist_Breakout_ATR", FAILURE_RISK),
    ("N7_Timeframe_Agreement", RECOVERY),
    ("N8_Consecutive_Up", MIXED),
    ("N9_Trend_Efficiency", RECOVERY),
    ("N11_Accel_Exhaustion", FAILURE_RISK),
    ("N12_False_Breakout_Freq", FAILURE_RISK),
    ("N15_Positive_Share_20", RECOVERY),
    ("N15_Positive_Share_60", RECOVERY),
    ("N16_Rows_Above_SMA50", FAILURE_RISK),
    ("N17_Momentum_Persistence", RECOVERY),
    ("N19_Vol_Adj_Mom", RECOVERY),
    ("N20_SMA_Slope_Accel", RECOVERY),
    ("N21_Trend_Reversal", RECOVERY),
    ("N22_ShortLong_Divergence", MIXED),
    # Market, Shared
    ("Beta_252", CONTEXT),
    ("O1_Market_Adj_Recovery", RECOVERY),
    ("O2_Beta_Adj_Mom", RECOVERY),
    ("O3_Bench_Trend", CONTEXT),
    ("O4_Bench_Vol", CONTEXT),
    ("O5_Rel_Drawdown", MIXED),
    ("O6_Rel_Recovery_Speed", RECOVERY),
    ("O10_Shock_Resilience", RECOVERY),
    ("O13_RS_Persistence", RECOVERY),
    ("O14_RS_Reversal", RECOVERY),
    ("O15_Residual_Vol", FAILURE_RISK),
    ("O15_Rel_Vol", FAILURE_RISK),
    ("O16_Beta_Stability", FAILURE_RISK),
    # Fall
    ("AB1_Idiosyncratic_Fall", RECOVERY),
    ("AB2_Drawdown_Percentile", RECOVERY),
    ("AB3_Drift_Shift", RECOVERY),
    ("AB4_Dist_SMA200", RECOVERY),
    ("AB4_SMA200_Slope", MIXED),
    ("AB5_Post_Drop_Bounce", RECOVERY),
    ("AB6_Vol_Norm_Drawdown", RECOVERY),
    ("AB11_Recovery_Percentile", RECOVERY),
    # Volume
    ("AG1_Amihud_20", CONTEXT),
    ("AG1_Amihud_Change", CONTEXT),
    ("AG2_UpDown_Volume_20", RECOVERY),
    ("AG2_UpDown_Change", RECOVERY),
    ("AG5_OBV_Flow_20", RECOVERY),
    # Behaviour
    ("AE1_Autocorr_1", CONTEXT),
    ("AE1_Variance_Ratio_5", CONTEXT),
    ("AE1_Runs_Z", CONTEXT),
    ("AE3_Downside_Upside_Vol", FAILURE_RISK),
    ("AE10_Return_Z", MIXED),
    ("AE10_Downside_Tail_Freq", FAILURE_RISK),
    # Overhead
    ("U2_Overhead_Volume_Share", FAILURE_RISK),
    ("U3_Round_Number_Dist", CONTEXT),
    ("U5_Time_At_Level", CONTEXT),
    ("U6_Share_Below_Price", FAILURE_RISK),
    # Session
    ("T1_Gap_Direction", MIXED),
    ("T2_Gap_Fade", FAILURE_RISK),
    ("T3_Close_Location", MIXED),
    ("T4_Range_Expansion", FAILURE_RISK),
    ("T6_Shadow_Asymmetry", FAILURE_RISK),
    ("T8_Reversal_Freq", CONTEXT),
    ("T9_Up_Down_Size", RECOVERY),
    ("T9_Skew_60", MIXED),
    ("T10_Gain_Concentration", FAILURE_RISK),
    # Regime
    ("W1_Vol_Percentile", CONTEXT),
    ("W1_Bench_Vol_Percentile", CONTEXT),
    # Liquidity
    ("AC3_Roll_Spread", CONTEXT),
    ("AC12_Cost_Share", CONTEXT),
    ("AC12b_Round_Trip_Cost", CONTEXT),
    ("AC7_Turnover_Ratio", CONTEXT),
    ("AC7_Turnover_Persistence", CONTEXT),
    ("AC9_Liquidity_Change", CONTEXT),
    # Data
    ("AD1_Max_Return_Z_60", FAILURE_RISK),
    ("AD8_Zero_Volume_Share", CONTEXT),
    ("AD11_Zero_Return_Share", CONTEXT),
    # Capacity
    ("Z3_Median_Traded_Value", CONTEXT),
)

# The 7 Info-only tests (legacy Role "Info"): stored, never scored or ranked.
INFO_IDS: frozenset[str] = frozenset({
    "Beta_252",
    "O3_Bench_Trend",
    "O4_Bench_Vol",
    "U3_Round_Number_Dist",
    "W1_Bench_Vol_Percentile",
    "AC12b_Round_Trip_Cost",
    "Z3_Median_Traded_Value",
})

PURPOSE_BY_ID: dict[str, str] = dict(_BASE)

ALL_IDS: tuple[str, ...] = tuple(Ident for Ident, _ in _BASE)
SCORED_IDS: tuple[str, ...] = tuple(Ident for Ident in ALL_IDS if Ident not in INFO_IDS)


def purpose_of(TestID: str) -> str:
    """Purpose of one registry ID. Raises KeyError for an unknown ID."""
    return PURPOSE_BY_ID[TestID]


def is_info(TestID: str) -> bool:
    return TestID in INFO_IDS


def is_scored(TestID: str) -> bool:
    return TestID in PURPOSE_BY_ID and TestID not in INFO_IDS


def ids_with_purpose(Purpose: str) -> tuple[str, ...]:
    return tuple(Ident for Ident in SCORED_IDS if PURPOSE_BY_ID[Ident] == Purpose)


def summary() -> dict[str, int]:
    """Counts per purpose (scored IDs only), plus the Info count."""
    Counts = {P: 0 for P in PURPOSES}
    for Ident in SCORED_IDS:
        Counts[PURPOSE_BY_ID[Ident]] += 1
    Counts["INFO"] = len(INFO_IDS)
    return Counts
