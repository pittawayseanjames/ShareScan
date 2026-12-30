"""scan_rules.py - the recovery-score rule catalogue, the seed values, and the evaluation of one ticker.

ONE profile, "recovery_score", ONE score on a 0-1 scale (0-100 before SCAN_VERSION 4.0; the 0-6 point profile "recovery" and the penalty profile
"recovery_ranked" were removed on 26 Dec 2026). The WHAT (which indicator) is fixed here. The VALUES (thresholds, weights, tiers, shares) live in a
named parameter set in the database (dl_params): the profile. A new version = a cloned parameter set run through the same engine.

Primary tier (7 point rules, 1 each at the start): Drawdown < -0.2 ; MACDHist > 0 ; Mom20 > 0 ; C_LowKnife20 > 0.03 ; C_SMA50 > -0.05 ;
  40 < RSI14 < 60 ; Mom60 > -0.23 (this was a 1-point penalty; there are no point penalties any more).
Hard checks: Drawdown < -0.45 -> [Crash]; ATR_pct > 0.055 -> [Volatile]; Ret1 == 0 -> [No Move]. They flag the ticker into its own block; it is still scored.
All comparisons are strict. A missing (NULL) value gives no point, never excludes, and flags [Poor Data].
Windows (lookbacks, in rows) are optional settings: <rule>_win_<name>, e.g. p_mom20_win_n or rt_m4_higher_low_win_n. A profile that has none runs on the
defaults (WINDOWS below), which are the windows of the stored indicators. A changed window is calculated from the bars during the scan.
All start values are GUESSES, not protected values. Nothing here changes an indicator formula. The set is NOT the default set.
"""
from __future__ import annotations

import math

import scan_tests as st

SET_NAME = "recovery_score"
FLAG = "[Poor Data]"
FLAG_TEXT = {"CRASH": "[Crash]", "VOLATILE": "[Volatile]", "NO_DRAWDOWN": "[No Drawdown]", "NO_MOVE": "[No Move]"}   # block-2 flags (stored in scan_results.flags)
SKIP_TO_FLAG = {"drawdown_crash": "CRASH", "too_volatile": "VOLATILE", "no_price_move": "NO_MOVE"}

# id, short code, indicator column, default direction, default threshold
POINT_RULES = (
    ("p_depth", "D", "Drawdown", "below", -0.2),
    ("p_macdhist", "H", "MACDHist", "above", 0.0),
    ("p_mom20", "M", "Mom20", "above", 0.0),
    ("p_lowknife", "K", "C_LowKnife20", "above", 0.03),
    ("p_sma50", "S", "C_SMA50", "above", -0.05),
    ("p_mom60", "W", "Mom60", "above", -0.23),
)
BAND_RULES = (("p_rsi", "R", "RSI14", 40.0, 60.0),)   # low < value < high
ORDER = ("p_depth", "p_macdhist", "p_mom20", "p_lowknife", "p_sma50", "p_rsi", "p_mom60")
CODES = {R[0]: R[1] for R in POINT_RULES} | {R[0]: R[1] for R in BAND_RULES}
COLUMN = {R[0]: R[2] for R in POINT_RULES} | {R[0]: R[2] for R in BAND_RULES}

TIERS = ("primary", "secondary", "speculative")
RANK_TIERS = ("secondary", "speculative")
SHARE_START = {"primary": 0.60, "secondary": 0.30, "speculative": 0.10}
SCORED = [T for T in st.REGISTRY if T["Role"] in ("Reward", "Penalty")]    # "Penalty" is the old registry role: every one of them now ranks like a reward test
BY_ID = {T["ID"]: T for T in SCORED}
PSEUDO = ("_primary", "_secondary", "_speculative", "_shadow", "_net_potential")
# GUESSED starting values (owner, 25-26 Dec 2026: "we are inventing this; less confidence, less weight; tune later"). By test group: (tier, weight).
START_REWARD = {"Recovery": ("secondary", 1.0), "Turn": ("secondary", 1.0), "Trend": ("secondary", 1.0), "Risk": ("secondary", 1.0),
                "RecoveryQuality": ("secondary", 0.5), "Fall": ("secondary", 0.5),
                "TakeOff": ("speculative", 0.25), "Market": ("speculative", 0.25), "Volume": ("speculative", 0.25),
                "Liquidity": ("speculative", 0.25), "Regime": ("speculative", 0.25),
                "Behaviour": ("speculative", 0.10), "Overhead": ("speculative", 0.10), "Session": ("speculative", 0.10)}
# groups whose tests used to be point penalties (17 tests)
START_FORMER_PENALTY = {"BarPattern": ("secondary", 0.5), "RecoveryQuality": ("secondary", 0.5), "Data": ("secondary", 0.5),
                        "TakeOff": ("speculative", 0.25), "Market": ("speculative", 0.25), "Behaviour": ("speculative", 0.25),
                        "Liquidity": ("speculative", 0.25)}


def pid(TestId: str) -> str:
    return "rt_" + TestId.lower()


# ---------------------------------------------------------------- windows
WINDOW_MIN, WINDOW_MAX = 2, 1500
WINDOWS = {"p_depth": {"n": 252}, "p_macdhist": {"fast": 12, "slow": 26, "signal": 9}, "p_mom20": {"n": 20}, "p_lowknife": {"n": 20},
           "p_sma50": {"n": 50}, "p_rsi": {"n": 14}, "p_mom60": {"n": 60}} | {T["ID"]: T["Windows"] for T in SCORED}


def window_param(Id: str, Win: str) -> str:
    return (pid(Id) if Id in BY_ID else Id) + "_win_" + Win


WINDOW_PARAMS = {window_param(I, W): (I, W) for I, Ws in WINDOWS.items() for W in Ws}


def changed_windows(P) -> dict:
    """{rule or test id: all its windows} for those where the profile differs from the defaults."""
    Out = {}
    for Name, (Id, Win) in WINDOW_PARAMS.items():
        if Name in P and P.get_int(Name) != WINDOWS[Id][Win]:
            Out.setdefault(Id, dict(WINDOWS[Id]))[Win] = P.get_int(Name)
    return Out


def point_value(Table, Id: str, Win: dict):
    """Newest value of a primary rule's indicator at another window, from the bars table (scan.build_table); None when it cannot be calculated."""
    C = Table["Close"]
    if Id == "p_depth":
        S = st.Drawdown(Table, Win["n"])
    elif Id == "p_macdhist":
        S = st.MacdHist(Table, Win["fast"], Win["slow"], Win["signal"])
    elif Id in ("p_mom20", "p_mom60"):
        S = st.Mom(Table, Win["n"])
    elif Id == "p_lowknife":
        S = C / C.rolling(Win["n"]).min() - 1
    elif Id == "p_sma50":
        S = C / st.Sma(Table, Win["n"]) - 1
    else:
        S = st.Rsi(Table, Win["n"])
    V = float(S.iloc[-1])
    return V if math.isfinite(V) else None


def seed_rows() -> list:
    """(name, value, type, category, min, max, note, allowed) for the whole profile."""
    Rows = []
    for Id, _, Col, Dir, Thr in POINT_RULES:
        Rows += [(f"{Id}_threshold", Thr, "float", "threshold", None, None, f"{Col} compared with this value", ()),
                 (f"{Id}_direction", Dir, "choice", "direction", None, None, f"{Col}: above or below the threshold", "above,below"),
                 (f"{Id}_weight", 1.0, "float", "weight", 0.0, 100.0, f"points when {Col} passes", ())]
    for Id, _, Col, Lo, Hi in BAND_RULES:
        Rows += [(f"{Id}_low", Lo, "float", "threshold", None, None, f"{Col} must be above this value", ()),
                 (f"{Id}_high", Hi, "float", "threshold", None, None, f"{Col} must be below this value", ()),
                 (f"{Id}_weight", 1.0, "float", "weight", 0.0, 100.0, f"points when {Col} is inside the band", ())]
    Rows += [("ex_drawdown_floor", -0.45, "float", "threshold", None, None, "Drawdown below this value: [Crash] block", ()),
             ("ex_atr_pct_max", 0.055, "float", "threshold", 0.0, 10.0, "ATR14/close above this value: [Volatile] block", ()),
             ("ex_no_move", True, "bool", "setting", None, None, "Ret1 exactly 0: [No Move] block", ())]
    for Tier, V in SHARE_START.items():
        Rows.append((f"share_{Tier}", V, "float", "weight", 0.0, 1.0, f"share of the final score for the {Tier} tier", ()))
    for T in SCORED:
        P = pid(T["ID"])
        if T["Role"] == "Penalty":
            Tier, W = START_FORMER_PENALTY[T["Group"]]
            Dir = "lower" if T["PenaltyFull"] > T["PenaltyStart"] else "higher"
            Note = "was a penalty test; ranks like the others"
        else:
            Tier, W = START_REWARD[T["Group"]]
            Dir = "higher" if T["Direction"] == 1 else "lower"
            Note = "weight in its tier"
        Rows.append((P + "_weight", W, "float", "weight", 0.0, 100.0, f"{T['ID']}: {Note}; 0 = bypassed (start value is a guess)", ()))
        Rows.append((P + "_tier", Tier, "choice", "setting", None, None, f"{T['ID']}: tier (start value is a guess)", "secondary,speculative"))
        Rows.append((P + "_direction", Dir, "choice", "direction", None, None, f"{T['ID']}: which end of its values ranks best", "higher,lower"))
    return Rows


class RuleError(ValueError):
    pass


def check_set(P) -> None:
    """The parameter set must hold every value the engine reads."""
    Miss = [R[0] for R in seed_rows() if R[0] not in P.names()]
    if Miss:
        raise RuleError(f"{P.label} is not a scan profile; missing: {', '.join(Miss[:6])}")
    Odd = [N for N in P.names() if "_win_" in N and N not in WINDOW_PARAMS]
    if Odd:
        raise RuleError(f"{P.label}: unknown window setting(s): {', '.join(Odd[:6])}")
    M = changed_windows(P).get("p_macdhist")
    if M and M["fast"] >= M["slow"]:
        raise RuleError(f"{P.label}: p_macdhist fast window must be below the slow window")


def _pass(Value, Direction, Thr):
    if Value is None:
        return None
    return 1 if (Value < Thr if Direction == "below" else Value > Thr) else 0


def evaluate(P, Values: dict, Other: dict | None = None) -> dict:
    """One ticker. Values = indicator and ratio values of its newest usable bar. Other = {rule id: value} of rules with a changed window.
    Returns skip (hard-check reasons; empty = none), points (rule id -> 1/0/None), score (sum of weights passed), poor."""
    Other = Other or {}
    Skip, Used = [], {"Drawdown", "ATR_pct"}
    Missing = False
    V = Values.get("Drawdown")
    if V is not None and V < P.get_float("ex_drawdown_floor"):
        Skip.append("drawdown_crash")
    V = Values.get("ATR_pct")
    if V is not None and V > P.get_float("ex_atr_pct_max"):
        Skip.append("too_volatile")
    if P.get_bool("ex_no_move"):
        Used.add("Ret1")
        V = Values.get("Ret1")
        if V is not None and V == 0:
            Skip.append("no_price_move")
    Points, Score = {}, 0.0
    for Id, _, Col, _, _ in POINT_RULES:
        W = P.get_float(f"{Id}_weight")
        V = Other[Id] if Id in Other else Values.get(Col)
        Missing = Missing or (W > 0 and V is None)
        R = _pass(V, P.get_text(f"{Id}_direction"), P.get_float(f"{Id}_threshold"))
        Points[Id] = R
        Score += W * (R or 0)
    for Id, _, Col, _, _ in BAND_RULES:
        W = P.get_float(f"{Id}_weight")
        V = Other[Id] if Id in Other else Values.get(Col)
        Missing = Missing or (W > 0 and V is None)
        R = None if V is None else (1 if P.get_float(f"{Id}_low") < V < P.get_float(f"{Id}_high") else 0)
        Points[Id] = R
        Score += W * (R or 0)
    Poor = Missing or any(Values.get(C) is None for C in Used)
    return {"skip": Skip, "points": Points, "score": round(Score, 6), "poor": Poor}


def marks(Points: dict) -> str:
    """Compact pass string in catalogue order: letter = passed, '.' = failed, '?' = missing."""
    return "".join((CODES[I] if Points.get(I) == 1 else ("?" if Points.get(I) is None else ".")) for I in ORDER)
