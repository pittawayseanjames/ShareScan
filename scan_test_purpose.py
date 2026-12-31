"""scan_test_purpose.py - purpose catalogue for the 106 scan_tests.REGISTRY tests (V2 research).

Each exact registry ID maps to one of RECOVERY, FAILURE_RISK, CONTEXT or MIXED, with a short
reason and the meaning of a high raw value. These are semantic labels read from the formulas
and names in scan_tests.py. They are NOT a statistically validated result, and they never
change the registry Role or Direction: those fields stay in scan_tests.py and are read here
only as separate metadata (see annotated_registry).

Role=Info tests stay info-only; their purpose here does not change scanner behaviour.
Role=Penalty is a historical label only (scan_rules.py V4.0 ranks those tests like the others).

The catalogue must cover every registry ID exactly once. validate() raises ValueError when a
registry ID is missing, duplicated or unknown, so a new test cannot enter research unclassified.

  python scan_test_purpose.py --list
  python scan_test_purpose.py --show Mom_20
"""
from __future__ import annotations
from ut_cli import HelpParser

import sys

PURPOSES = ("RECOVERY", "FAILURE_RISK", "CONTEXT", "MIXED")

# ID: (purpose, why it is in this purpose, meaning of a high raw value)
CATALOGUE = {
    # ---- RECOVERY (48): signs of a fall that may recover, or of recovery starting
    "Drawdown_252": ("RECOVERY", "Size of the fall from the 252-row high; a deeper fall leaves more room to recover.",
                     "a deeper fall below the 252-row highest close"),
    "Range_Pos_252": ("RECOVERY", "Position in the 252-row high-low range; the bottom of the range is where recovery candidates trade.",
                      "a higher place in the 252-row range (near the high)"),
    "Mom_20": ("RECOVERY", "Short 20-row momentum; first sign that a share is turning up.",
               "a stronger 20-row price rise"),
    "Rel_Mom_60": ("RECOVERY", "60-row momentum against its benchmark; recovery after a fall relative to the market.",
                   "a larger 60-row return than the benchmark"),
    "Dist_SMA_50": ("RECOVERY", "Distance from the 50-row average; recovery usually starts pulling the price back toward it.",
                    "a price farther above its 50-row average"),
    "M1_Selling_Exhaustion": ("RECOVERY", "Compares recent down-day size with the earlier down days; sharper recent down days can mark seller exhaustion.",
                              "recent down days are larger than the earlier down days"),
    "M2_Down_Volume_Dryup": ("RECOVERY", "Volume on down days in the recent window against the longer base; dry-up of sellers is the recovery idea.",
                             "higher down-day volume in the recent window than the base (less dry-up)"),
    "M4_Higher_Low": ("RECOVERY", "Recent lowest close against the earlier lowest close; a higher low is a basic sign that a fall has stopped.",
                      "the recent low is higher above the earlier low"),
    "M5_Failed_Breakdown": ("RECOVERY", "Price after a break below the prior base low; a quick recovery above that low is a failed breakdown.",
                            "a stronger recovery above the broken prior low"),
    "M6_Support_Touches": ("RECOVERY", "Counts separate touches near the 120-row low; repeated support tests can mark an accumulation floor.",
                           "more separate touches near the low"),
    "M8_Recovery_Speed": ("RECOVERY", "How far and how fast the price has risen from its cycle trough toward the cycle high.",
                          "a faster and larger recovery from the trough"),
    "M10_Vol_Compression": ("RECOVERY", "Recent volatility against its own recent maximum; compression is the pre-breakout recovery idea.",
                            "volatility near its recent maximum (less compressed)"),
    "M11_Downside_Mom_Divergence": ("RECOVERY", "Downside momentum at a new low against the prior low; a smaller fall on the new low is positive divergence.",
                                    "downside momentum improved more versus the prior low"),
    "M12_Recovery_Persistence": ("RECOVERY", "Share of recent rows that hold at least 2% above the trough; persistence of the base.",
                                 "more recent rows holding above the trough"),
    "M13_Capitulation": ("RECOVERY", "Volume spike on the worst down day against the volume after it; a climax of sellers.",
                         "a larger volume spike relative to the volume that follows"),
    "M14_ATR_Floor": ("RECOVERY", "Rise of the recent lowest close above the prior lowest close, in ATR units; a high low in volatility terms.",
                      "a higher low relative to recent daily range"),
    "M17_Recovery_Consistency": ("RECOVERY", "Share of up days since the trough; steady positive days support a recovery.",
                                 "more up days since the trough"),
    "M21_Fall_Recovery_Asymmetry": ("RECOVERY", "Speed of the rise from the trough against the speed of the fall into it.",
                                    "recovery faster relative to the fall"),
    "M23_Stabilisation": ("RECOVERY", "Rows since the last new low in the window; a long gap without a new low is stabilisation.",
                          "a longer time since the last new low"),
    "N1_Mom_Acceleration": ("RECOVERY", "Change in momentum over n rows; momentum that is speeding up.",
                            "momentum accelerating upward"),
    "N2_RelStrength_Accel": ("RECOVERY", "Change in relative momentum against the benchmark; relative strength speeding up.",
                             "relative strength accelerating"),
    "N3_Range_Compression": ("RECOVERY", "Current ATR against ATR n rows ago; compression before a take-off.",
                             "ATR expanded versus n rows ago (less compressed)"),
    "N4_Breakout_Volume": ("RECOVERY", "Recent volume against the base window; volume backing a move up.",
                           "heavier recent volume than the base"),
    "N5_Breakout_Retention": ("RECOVERY", "How much of a breakout above the prior base high is kept.",
                              "the breakout is held further above the base high"),
    "N7_Timeframe_Agreement": ("RECOVERY", "Share of short, mid and long momentum windows that are positive; agreement across timeframes.",
                               "more timeframes with positive momentum"),
    "N8_Consecutive_Up": ("RECOVERY", "Run length of consecutive up days.",
                          "a longer run of up days"),
    "N17_Momentum_Persistence": ("RECOVERY", "Historical correlation between momentum and the next n-row return; whether momentum has worked for this share.",
                                 "momentum has been more persistent historically"),
    "N19_Vol_Adj_Mom": ("RECOVERY", "Momentum divided by its own volatility; risk-adjusted momentum.",
                        "stronger volatility-adjusted momentum"),
    "N20_SMA_Slope_Accel": ("RECOVERY", "Change in the 50-row average slope; a trend that is turning up faster.",
                            "the 50-row average slope accelerating upward"),
    "N21_Trend_Reversal": ("RECOVERY", "Positive slope now after a negative slope before; a trend reversal sign.",
                           "a reversal from falling to rising slope is present"),
    "N22_ShortLong_Divergence": ("RECOVERY", "Short momentum minus long momentum; short-term strength against the longer trend.",
                                 "short momentum stronger than long momentum"),
    "O1_Market_Adj_Recovery": ("RECOVERY", "Recovery from the trough less beta times the benchmark move; recovery not explained by the market.",
                               "a larger market-adjusted recovery"),
    "O2_Beta_Adj_Mom": ("RECOVERY", "Momentum less beta times the benchmark move; market-adjusted momentum.",
                        "larger beta-adjusted momentum"),
    "O6_Rel_Recovery_Speed": ("RECOVERY", "Recovery speed against the benchmark per row.",
                               "a faster market-relative recovery"),
    "O10_Shock_Resilience": ("RECOVERY", "Mean return on the benchmark's worst days less the benchmark return on those days; resilience to market shocks.",
                              "the share held up better than the benchmark on shock days"),
    "O13_RS_Persistence": ("RECOVERY", "Share of weeks with positive relative strength; persistent relative strength.",
                           "more weeks with positive relative strength"),
    "O14_RS_Reversal": ("RECOVERY", "Relative strength positive now after negative before; a relative reversal.",
                        "a reversal to positive relative strength is present"),
    "AB3_Drift_Shift": ("RECOVERY", "Recent mean daily return against the earlier window, in standard errors; a shift in drift.",
                        "a stronger recent upward drift"),
    "AB4_SMA200_Slope": ("RECOVERY", "Slope of the 200-row average; the long trend turning up.",
                         "a steeper rising 200-row average"),
    "AB5_Post_Drop_Bounce": ("RECOVERY", "Average 5-row return after big historical drops for this share; its bounce tendency.",
                             "a stronger historical bounce after big drops"),
    "AB11_Recovery_Percentile": ("RECOVERY", "Share of history with a lower range position than now.",
                                 "the current range position is higher than most of its history"),
    "AG2_UpDown_Volume_20": ("RECOVERY", "Up-day volume against down-day volume in the last 20 rows; buying pressure.",
                             "more volume on up days than on down days"),
    "AG2_UpDown_Change": ("RECOVERY", "Recent up/down volume ratio against the prior window; buying pressure improving.",
                          "the up/down volume ratio improved versus the prior window"),
    "AG5_OBV_Flow_20": ("RECOVERY", "Signed volume share over 20 rows; on-balance flow.",
                        "more volume on up days (positive flow)"),
    "U6_Share_Below_Price": ("RECOVERY", "Share of the window that closed below the current price; overhead supply is above, support below.",
                             "more of the window traded below the current price"),
    "T1_Gap_Direction": ("RECOVERY", "Gap-ups minus gap-downs over 60 rows; opening demand.",
                         "more gap-ups than gap-downs"),
    "T3_Close_Location": ("RECOVERY", "Where closes sit inside the day's range; closes near the high show demand.",
                          "closes nearer the high of each day"),
    "T9_Up_Down_Size": ("RECOVERY", "Mean up-day gain against mean down-day loss.",
                        "up days larger than down days"),
    # ---- FAILURE_RISK (28): signs of further loss, bad trade risk or data-quality caution
    "Vol_Ratio": ("FAILURE_RISK", "Short volatility against long volatility; recently raised volatility is a risk sign.",
                  "volatility recently higher than its longer window"),
    "ATR_Pct": ("FAILURE_RISK", "ATR as a share of price; larger daily swings mean more risk.",
                "larger daily range relative to price"),
    "Trend_SMA50_Falling": ("FAILURE_RISK", "Negative change of the 50-row average; a falling trend.",
                            "a steeper falling 50-row average"),
    "T3_Close_Location_Weak": ("FAILURE_RISK", "One minus close location; closes near the low show selling.",
                               "closes nearer the low of each day"),
    "T_Open_Close_Fade": ("FAILURE_RISK", "Negative mean close-to-open move; gains given back within the day.",
                          "closes below the open more strongly"),
    "M7_Bounce_Failure_Freq": ("FAILURE_RISK", "Share of 8% bounces in history that fell back below the pre-bounce low; failed bounces.",
                              "a higher share of bounces failed"),
    "M15_Rebound_Giveback": ("FAILURE_RISK", "Share of the rebound already given back since the peak.",
                             "more of the rebound given back"),
    "M18_New_Low_Count": ("FAILURE_RISK", "Number of new 20-row lows in the last 20 rows; fresh lows.",
                          "more new lows"),
    "M18_New_Low_Severity": ("FAILURE_RISK", "Deepest new low against the prior 20-row low; how far below the old low.",
                             "a deeper break below the prior low"),
    "N11_Accel_Exhaustion": ("FAILURE_RISK", "Short move against long move; a sudden move too large for its base can be exhaustion.",
                             "the recent short-term move is large against the long move"),
    "N12_False_Breakout_Freq": ("FAILURE_RISK", "Share of breakouts in history that failed within fwd rows; false breakouts.",
                                "a higher share of breakouts failed"),
    "O15_Residual_Vol": ("FAILURE_RISK", "Volatility of the return not explained by the market.",
                         "higher residual (share-specific) volatility"),
    "O15_Rel_Vol": ("FAILURE_RISK", "Share volatility against benchmark volatility.",
                    "more volatile than the benchmark"),
    "O16_Beta_Stability": ("FAILURE_RISK", "Absolute change in beta between two windows; an unstable market link.",
                           "a larger beta change (less stable beta)"),
    "AG1_Amihud_20": ("FAILURE_RISK", "Amihud illiquidity: mean absolute return per unit of traded value.",
                      "more price move per unit of traded value (less liquid)"),
    "AG1_Amihud_Change": ("FAILURE_RISK", "Recent Amihud value against the prior window; liquidity getting worse.",
                          "illiquidity rose versus the prior window"),
    "AE3_Downside_Upside_Vol": ("FAILURE_RISK", "Downside volatility against upside volatility.",
                                "downside moves are more volatile than upside moves"),
    "AE10_Downside_Tail_Freq": ("FAILURE_RISK", "Share of returns below two standard deviations; tail losses.",
                                "more deep one-day losses"),
    "U2_Overhead_Volume_Share": ("FAILURE_RISK", "Share of window volume traded at prices above the current close; overhead supply.",
                                 "more volume sits above the current price"),
    "T2_Gap_Fade": ("FAILURE_RISK", "Share of large gaps that closed back through the gap; weak opens.",
                    "more gaps faded during the day"),
    "T4_Range_Expansion": ("FAILURE_RISK", "Recent daily range against the base range; widening ranges.",
                           "wider recent daily ranges than the base"),
    "T6_Shadow_Asymmetry": ("FAILURE_RISK", "Upper shadow minus lower shadow over the window; selling into highs.",
                            "longer upper shadows (sellers push price back down)"),
    "T10_Gain_Concentration": ("FAILURE_RISK", "Share of all up-day gain that came from the three best days; a fragile gain.",
                               "gains concentrated in fewer days"),
    "AC3_Roll_Spread": ("FAILURE_RISK", "Estimated bid-ask roll spread as a share of price; trading cost.",
                        "a wider estimated spread"),
    "AC12_Cost_Share": ("FAILURE_RISK", "Round-trip cost as a share of the target move; cost eats the gain.",
                        "cost is a larger share of the target move"),
    "AD1_Max_Return_Z_60": ("FAILURE_RISK", "Largest one-day move in standard deviations; operational/data-quality warning, not a proven loss predictor.",
                            "a more extreme one-day return (check the data)"),
    "AD8_Zero_Volume_Share": ("FAILURE_RISK", "Share of rows with zero volume; operational/data-quality warning, not a proven loss predictor.",
                              "more zero-volume rows (check the data)"),
    "AD11_Zero_Return_Share": ("FAILURE_RISK", "Share of rows with no price change; operational/data-quality warning, not a proven loss predictor.",
                               "more unchanged closes (check the data)"),
    # ---- CONTEXT (7): market, cost or size conditions, not a share signal by themselves
    "Beta_252": ("CONTEXT", "Market sensitivity of the share; context for market-relative tests. Role=Info, never ranked.",
                 "higher sensitivity to the benchmark"),
    "O3_Bench_Trend": ("CONTEXT", "Benchmark level against its n-row average; market trend. Role=Info.",
                       "the benchmark is further above its average (uptrend)"),
    "O4_Bench_Vol": ("CONTEXT", "Benchmark return volatility. Role=Info.",
                     "a more volatile market"),
    "U3_Round_Number_Dist": ("CONTEXT", "Distance from the price to the nearest round number; behaviour context. Role=Info.",
                             "the price is farther from a round number"),
    "W1_Bench_Vol_Percentile": ("CONTEXT", "Benchmark volatility percentile in history. Role=Info.",
                                "market volatility is high relative to its history"),
    "AC12b_Round_Trip_Cost": ("CONTEXT", "Round-trip trading cost; context for whether a move can pay. Role=Info.",
                              "a more expensive round trip"),
    "Z3_Median_Traded_Value": ("CONTEXT", "Median daily value traded; size and liquidity context. Role=Info.",
                               "a larger, more liquid share"),
    # ---- MIXED (23): uncertain, nonlinear or regime-dependent meaning
    "M9_Drawdown_Duration": ("MIXED", "Rows since the highest close in the window; an old high can mean a long base or a broken trend.",
                             "the highest close is further back (longer drawdown)"),
    "M20_Recovery_Age": ("MIXED", "Rows since the trough; an older trough means a longer recovery or a stalled one.",
                         "the trough is further back in the past"),
    "N6_Dist_Breakout_ATR": ("MIXED", "Distance above the prior high in ATR units; a breakout can be early or overextended.",
                             "the price is further above the prior range high"),
    "N9_Trend_Efficiency": ("MIXED", "Net move divided by total absolute move; a straight trend or a choppy one.",
                            "a more efficient (straighter) trend"),
    "N15_Positive_Share_20": ("MIXED", "Share of up days in 20 rows; steady demand or a short-term overbought state.",
                              "more up days in the last 20 rows"),
    "N15_Positive_Share_60": ("MIXED", "Share of up days in 60 rows; persistence or overbought state.",
                               "more up days in the last 60 rows"),
    "N16_Rows_Above_SMA50": ("MIXED", "Run of rows above the 50-row average; strength or a late, stretched run.",
                             "a longer run above the 50-row average"),
    "O5_Rel_Drawdown": ("MIXED", "Share drawdown against benchmark drawdown; relative weakness or a larger rebound field.",
                        "the share's drawdown is smaller than the benchmark's"),
    "AB1_Idiosyncratic_Fall": ("MIXED", "Fall not explained by the market, in residual volatility units; deep or simply normal for the share.",
                               "a larger share-specific fall relative to its volatility"),
    "AB2_Drawdown_Percentile": ("MIXED", "Share of history with a deeper drawdown than now; a rare fall or a normal one for the share.",
                                "the current drawdown is deeper than most of its history"),
    "AB4_Dist_SMA200": ("MIXED", "Distance from the 200-row average; long-term strength or a stretched price.",
                        "the price is further above its 200-row average"),
    "AB6_Vol_Norm_Drawdown": ("MIXED", "Drawdown divided by its own volatility; fall size in risk units.",
                              "a larger drawdown in volatility units"),
    "AE1_Autocorr_1": ("MIXED", "Lag-one autocorrelation of returns; trending or mean-reverting behaviour.",
                       "returns are more inclined to follow their last direction"),
    "AE1_Variance_Ratio_5": ("MIXED", "Five-row return variance against one-row variance; trend or noise.",
                             "returns are more trending than random walk"),
    "AE1_Runs_Z": ("MIXED", "Runs test statistic of up and down days; choppy or persistent price action.",
                   "more runs than random (choppier direction changes)"),
    "AE10_Return_Z": ("MIXED", "Latest one-day return in standard deviations; a breakout or an outlier.",
                      "a larger latest one-day move"),
    "U5_Time_At_Level": ("MIXED", "Rows since the price was more than 5% away from the current level; a base or a stalled price.",
                         "the price has stayed near this level longer"),
    "T8_Reversal_Freq": ("MIXED", "How often the return sign changes; choppy or one-directional trading.",
                         "more sign changes (choppier returns)"),
    "T9_Skew_60": ("MIXED", "Skew of 60-row returns; many small losses with few large gains or the reverse.",
                   "returns are skewed toward large positive days"),
    "W1_Vol_Percentile": ("MIXED", "Own volatility percentile in history; calm or stressed.",
                          "volatility is high relative to its own history"),
    "AC7_Turnover_Ratio": ("MIXED", "Recent volume against median volume; a burst of activity or a short squeeze.",
                            "recent volume is higher than the median"),
    "AC7_Turnover_Persistence": ("MIXED", "Share of rows with volume above 1.5 times the median; lasting interest or a burst.",
                                 "more rows with high volume"),
    "AC9_Liquidity_Change": ("MIXED", "Recent traded value against the longer window; liquidity rising or falling.",
                             "traded value rose versus the base window"),
}


def purpose_of(TestId: str) -> str:
    """Purpose of one registry test ID. Raises KeyError for an unknown ID."""
    return CATALOGUE[TestId][0]


def rationale(TestId: str) -> str:
    return CATALOGUE[TestId][1]


def high_value(TestId: str) -> str:
    return CATALOGUE[TestId][2]


def validate(Registry=None) -> dict:
    """Check the catalogue against scan_tests.REGISTRY. Returns {ID: entry}. Raises ValueError on any gap."""
    import scan_tests as st
    Registry = st.REGISTRY if Registry is None else Registry
    ids = [T["ID"] for T in Registry]
    problems = []
    if len(ids) != len(set(ids)):
        problems.append("registry has duplicate IDs")
    missing = sorted(set(ids) - set(CATALOGUE))
    extra = sorted(set(CATALOGUE) - set(ids))
    if missing:
        problems.append("unclassified registry IDs: " + ", ".join(missing))
    if extra:
        problems.append("catalogue IDs not in the registry: " + ", ".join(extra))
    for Id in sorted(set(ids) & set(CATALOGUE)):
        entry = CATALOGUE[Id]
        if len(entry) != 3 or entry[0] not in PURPOSES or not entry[1] or not entry[2]:
            problems.append(f"bad catalogue entry for {Id}")
    if problems:
        raise ValueError("; ".join(problems))
    return {Id: CATALOGUE[Id] for Id in ids}


def annotated_registry(Registry=None) -> list:
    """Registry metadata with the purpose catalogue added as separate fields. Role and Direction are copied, never changed."""
    import scan_tests as st
    Registry = st.REGISTRY if Registry is None else Registry
    validate(Registry)
    out = []
    for T in Registry:
        entry = CATALOGUE[T["ID"]]
        out.append({"ID": T["ID"], "Group": T["Group"], "Model": T["Model"], "Role": T["Role"],
                    "Direction": T["Direction"], "Windows": dict(T["Windows"]),
                    "purpose": entry[0], "rationale": entry[1], "high_value": entry[2]})
    return out


def main(Argv=None) -> int:
    A = HelpParser(description=__doc__, examples="  python scan_test_purpose.py --list\n  python scan_test_purpose.py --show Mom_20")
    A.add_argument("--list", action="store_true", help="list all registry tests with their purpose")
    A.add_argument("--show", help="show one registry test ID")
    A.add_argument("--check", action="store_true", help="validate complete, unique coverage")
    Args = A.parse_args(Argv)
    try:
        rows = annotated_registry()
    except ValueError as exc:
        A.error(str(exc))
    if Args.show:
        row = next((R for R in rows if R["ID"] == Args.show), None)
        if row is None:
            A.error(f"unknown registry test ID: {Args.show}")
        for key, value in row.items():
            print(f"{key}: {value}")
    if Args.list or Args.check or (not Args.show):
        counts = {P: 0 for P in PURPOSES}
        for R in rows:
            counts[R["purpose"]] += 1
        if Args.check:
            print("OK: " + ", ".join(f"{P}={counts[P]}" for P in PURPOSES) + f", total={len(rows)}")
        if Args.list:
            for R in rows:
                print(f"{R['ID']:<32} {R['purpose']:<13} role={R['Role']:<8} dir={R['Direction']:+d}  {R['high_value']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
