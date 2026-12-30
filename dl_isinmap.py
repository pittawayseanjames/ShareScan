"""dl_isinmap.py - fill the ISIN column of a ut_ticker export from LSE spreadsheets, and check ISINs with OpenFIGI.

  python ut_ticker.py --export tickers.csv
  python dl_isinmap.py --download                         (fetches the monthly LSE files into lse_*.xlsx; no browser needed)
  python dl_isinmap.py --build --in tickers.csv [--xlsx a.xlsx b.xlsx ...] [--out tickers_isin.csv] [--refresh]
  python ut_ticker.py --import tickers_isin.csv            (dry run: shows every ISIN that would be set)
  python ut_ticker.py --import tickers_isin.csv --apply
  python dl_isinmap.py --check --file tickers_isin.csv       (optional second opinion from OpenFIGI)

download Fetches four monthly LSE reports from docs.londonstockexchange.com: the equities trading statistics, the ETF/ETP trading
        by security (has a trading-currency column, one row per currency line), the Listed Investment Funds list and the REITs list.
        It tries this month, then earlier months (the newest published file is the latest full month). A reply that is not
        a spreadsheet is rejected. --extra URL adds any other LSE spreadsheet (for example the Instrument List) as lse_extra_N.xlsx.
build   Reads LSE spreadsheets (default: every lse_*.xlsx plus instruments.xlsx; needs openpyxl): every sheet with a TIDM and an ISIN column is used.
        A .L ticker is matched to a TIDM after removing '.L' and every non-alphanumeric character (BT-A.L = BT.A).
        Written into the ISIN column: only an ISIN that passes the check digit and is the only one for that ticker.
        NOT written, listed in isin_review.csv: no match, several different valid ISINs, a bad check digit, a sheet currency
        that differs from the Currency column (ISIN still written, flagged), or a kept ISIN that differs from the sheet's.
        An ISIN already in the file is kept unless --refresh. Other columns and non-.L tickers are left untouched.
show    Prints every spreadsheet row (file, sheet, ISIN, the row's other cells) for tickers in isin_review.csv.
check   Sends every ISIN to OpenFIGI (exchange LN) and confirms a returned London ticker matches. Free: 25 requests a minute,
        10 ISINs each (OPENFIGI_API_KEY allows 100). Prints failures; writes nothing.
Neither command touches the database; ut_ticker.py does that, with its own dry run and backup.
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import csv
import json
import os
import re
import glob
import time
import warnings
import urllib.error
import urllib.parse
import urllib.request

from datetime import date
from pathlib import Path

import pandas as pd

from dl_fallback import isin_ok

ISIN_RE = re.compile(r"[A-Z]{2}[A-Z0-9]{9}\d")
GBP_LIKE = {"GBP", "GBX", "GBP ", "GBPENCE", "GBP/GBX", ""}


def norm(Ticker: str) -> str:
    T = str(Ticker).upper().strip()
    T = T[:-2] if T.endswith(".L") else T
    return re.sub(r"[^A-Z0-9]", "", T)


def cur_code(Text) -> str:
    C = "" if Text is None or pd.isna(Text) else str(Text).strip().upper()
    return "" if C in GBP_LIKE or C == "NAN" else C


def load_lse(Paths, Dedup: bool = True) -> pd.DataFrame:
    """tidm, isin, currency (sheet currency, '' if the sheet has none), sheet. Header row = first of 30 rows holding TIDM and ISIN."""
    Paths = [Paths] if isinstance(Paths, (str, os.PathLike)) else list(Paths)
    Out = []
    for Path_ in Paths:
        with warnings.catch_warnings():   # LSE files have no default style: openpyxl warns once per file, harmlessly
            warnings.filterwarnings("ignore", message="Workbook contains no default style")
            Sheets = pd.read_excel(Path_, sheet_name=None, header=None, dtype=str)
        for Sheet, Raw in Sheets.items():
            for I, Row in Raw.head(30).iterrows():
                Cols = [str(C).strip().upper() for C in Row]
                if "TIDM" in Cols and "ISIN" in Cols:
                    Cc = next((Cols.index(N) for N in ("TRADING CURRENCY", "CURRENCY CODE", "CURRENCY", "TRADED CURRENCY") if N in Cols), None)
                    Body = Raw.iloc[I + 1:]
                    F = pd.DataFrame({"tidm": Body.iloc[:, Cols.index("TIDM")], "isin": Body.iloc[:, Cols.index("ISIN")],
                                      "currency": Body.iloc[:, Cc] if Cc is not None else ""})
                    F["sheet"] = Sheet
                    F["file"] = Path(Path_).name
                    F["info"] = [" | ".join(str(X) for X in R if pd.notna(X) and str(X).strip()) for R in Body.itertuples(index=False)]
                    Out.append(F)
                    break
    if not Out:
        raise SystemExit("No sheet with TIDM and ISIN columns found in " + ", ".join(map(str, Paths)))
    D = pd.concat(Out, ignore_index=True)
    for Col in ("tidm", "isin"):   # blank cells are NaN (pandas 3 keeps them missing under astype(str)): make them ""
        D[Col] = D[Col].fillna("").astype(str).str.strip().str.upper()
    D = D[D["isin"].map(lambda X: bool(ISIN_RE.fullmatch(str(X)))) & (D["tidm"] != "") & (D["tidm"] != "NAN")].copy()
    D["currency"] = D["currency"].map(cur_code)
    D["key"] = D["tidm"].map(norm)
    D["valid"] = D["isin"].map(isin_ok)
    return D.drop_duplicates(["key", "isin", "currency"]) if Dedup else D


def fill(Lse: pd.DataFrame, Table: pd.DataFrame, Refresh: bool = False):
    """Table: Ticker, Currency[, ISIN]. -> ({ticker: isin to write}, review rows, counts). Only .L tickers are looked at."""
    New, Review = {}, []
    N = {"matched": 0, "kept": 0, "missing": 0, "ambiguous": 0, "currency_conflict": 0, "bad_check_digit": 0, "kept_differs": 0}
    By = {K: G for K, G in Lse.groupby("key")}
    for _, U in Table.iterrows():
        T = str(U["Ticker"]).strip().upper()
        if not T.endswith(".L"):
            continue
        UCur, Old = cur_code(U.get("Currency")), str(U.get("ISIN", "") or "").strip().upper()
        G = By.get(norm(T))
        if Old and isin_ok(Old) and not Refresh:
            N["kept"] += 1
            Good = set(G.loc[G["valid"], "isin"]) if G is not None else set()
            if len(Good) == 1 and Old not in Good:
                Review.append((T, ";".join(sorted(Good)), f"kept ISIN {Old} differs from the list's ISIN"))
                N["kept_differs"] += 1
            continue
        if G is None:
            Review.append((T, "", "no TIDM match in the instrument list"))
            N["missing"] += 1
            continue
        Bad = sorted(set(G.loc[~G["valid"], "isin"]))
        G = G[G["valid"]]
        if G.empty:
            Review.append((T, ";".join(Bad), "the ISIN in the sheet fails the check digit: not used"))
            N["bad_check_digit"] += 1
            continue
        Isins = sorted(set(G["isin"]))
        if len(Isins) > 1:
            Review.append((T, ";".join(Isins), "several ISINs for this ticker: choose by hand"))
            N["ambiguous"] += 1
            continue
        SheetCur = sorted(set(G["currency"]))
        if len(SheetCur) == 1 and SheetCur[0] != UCur:
            Review.append((T, Isins[0], f"sheet currency {SheetCur[0] or 'GBP/GBX'} differs from the Currency column {UCur or 'GBP'}; ISIN written, check the line"))
            N["currency_conflict"] += 1
        New[T] = Isins[0]
        N["matched"] += 1
    return New, Review, N


def write_csv(Path_, Header, Rows) -> None:
    with open(Path_, "w", newline="", encoding="utf-8") as F:
        W = csv.writer(F)
        W.writerow(Header)
        W.writerows(Rows)


# ------------------------------------------------------------------ OpenFIGI
def figi_post(Jobs: list[dict], Key: str = "") -> list[dict]:
    Req = urllib.request.Request("https://api.openfigi.com/v3/mapping", data=json.dumps(Jobs).encode(),
                                 headers={"Content-Type": "application/json", **({"X-OPENFIGI-APIKEY": Key} if Key else {})})
    with urllib.request.urlopen(Req, timeout=30) as R:
        return json.loads(R.read().decode())


def check(Map: dict, Post=figi_post, Sleep=time.sleep, Key: str = "") -> list[tuple[str, str, str]]:
    """[(ticker, isin, verdict)] for every ticker with an ISIN. Verdict: CONFIRMED, NOT CONFIRMED (...), NO RESULT."""
    Items = [(T, I) for T, (I, _) in Map.items() if I]
    Batch, Gap = (100, 0.3) if Key else (10, 2.6)
    Out = []
    for S in range(0, len(Items), Batch):
        Chunk = Items[S:S + Batch]
        Jobs = [{"idType": "ID_ISIN", "idValue": I, "exchCode": "LN"} for _, I in Chunk]
        try:
            Res = Post(Jobs, Key)
        except urllib.error.HTTPError as Exc:
            if Exc.code != 429:
                raise
            Sleep(60)
            Res = Post(Jobs, Key)
        for (T, I), R in zip(Chunk, Res):
            Data = R.get("data") or []
            Seen = sorted({norm(D.get("ticker", "")) for D in Data})
            if not Data:
                Out.append((T, I, "NO RESULT: " + str(R.get("warning") or R.get("error") or "")[:60]))
            elif norm(T) in Seen:
                Out.append((T, I, "CONFIRMED"))
            else:
                Out.append((T, I, f"NOT CONFIRMED: OpenFIGI London tickers for this ISIN are {','.join(Seen)}"))
        Sleep(Gap)
    return Out


# ------------------------------------------------------------------ download
BASE = "https://docs.londonstockexchange.com/reports/"
MONTHLY = (
    ("equities", "secondary-markets/equities/Trading statistics {M} {Y}.xlsx"),
    ("etfs", "secondary-markets/etfs-and-etps/ETF and ETP Monthly trading data by security {M} {Y}.xlsx"),
    ("funds", "listed-investment-funds/Listed Investment Funds List {M} {Y}.xlsx"),
    ("reits", "listed-investment-funds/REITs List {M} {Y}.xlsx"),
)
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
UA = "Mozilla/5.0"


def months_back(Today: date, Count: int):
    Y, M = Today.year, Today.month
    for _ in range(Count):
        yield MONTH_NAMES[M - 1], Y
        M -= 1
        if M == 0:
            Y, M = Y - 1, 12


def http_get(Url: str) -> bytes:
    Req = urllib.request.Request(Url, headers={"User-Agent": UA})
    with urllib.request.urlopen(Req, timeout=60) as R:
        return R.read()


def is_xlsx(Body: bytes) -> bool:
    return len(Body) > 4000 and Body[:2] == b"PK"   # a spreadsheet is a zip; an error page is not


def save_atomic(Path_: Path, Body: bytes) -> None:
    Tmp = Path_.with_name(Path_.name + ".part")
    Tmp.write_bytes(Body)
    os.replace(Tmp, Path_)


def download(Dest: Path, Today: date, Back: int = 4, Extra=(), Get=http_get, Log=print) -> int:
    """-> number of files saved. A file is replaced only by a complete, valid spreadsheet."""
    Saved = 0
    for Kind, Pattern in MONTHLY:
        for Mon, Year in months_back(Today, Back):
            Url = BASE + urllib.parse.quote(Pattern.format(M=Mon, Y=Year))
            try:
                Body = Get(Url)
            except urllib.error.HTTPError as Exc:
                if Exc.code in (403, 404):
                    continue
                Log(f"{Kind}: HTTP {Exc.code} for {Mon} {Year}, stopped trying this file")
                break
            except OSError as Exc:
                Log(f"{Kind}: {type(Exc).__name__}: {Exc}")
                break
            if not is_xlsx(Body):
                Log(f"{Kind}: {Mon} {Year} answered but is not a spreadsheet ({len(Body)} bytes), not saved")
                continue
            save_atomic(Dest / f"lse_{Kind}.xlsx", Body)
            Log(f"{Kind}: {Mon} {Year}, {len(Body):,} bytes -> lse_{Kind}.xlsx")
            Saved += 1
            break
        else:
            Log(f"{Kind}: nothing found for the last {Back} months")
    for N, Url in enumerate(Extra, 1):
        try:
            Body = Get(Url)
        except Exception as Exc:
            Log(f"extra {N}: {type(Exc).__name__}: {Exc}")
            continue
        if not is_xlsx(Body):
            Log(f"extra {N}: not a spreadsheet ({len(Body)} bytes), not saved")
            continue
        save_atomic(Dest / f"lse_extra_{N}.xlsx", Body)
        Log(f"extra {N}: {len(Body):,} bytes -> lse_extra_{N}.xlsx")
        Saved += 1
    return Saved


def set_isins(File, Pairs, Xlsx=None, Force=False, Log=print) -> int:
    """All-or-nothing: every pair must name a ticker in the file, carry a valid ISIN, and (unless Force) be one of the
    spreadsheet's own ISINs for that ticker. Only the ISIN cells of those tickers change."""
    T = read_table(File)
    Files = Xlsx or sorted(glob.glob("lse_*.xlsx")) + (["instruments.xlsx"] if os.path.exists("instruments.xlsx") else [])
    D = load_lse(Files, Dedup=False) if Files else None
    Have = {str(X).strip().upper(): I for I, X in enumerate(T["Ticker"])}
    Todo, Errors = {}, []
    for P in Pairs:
        Tk, _, Isin = P.partition("=")
        Tk, Isin = Tk.strip().upper(), Isin.strip().upper()
        if Tk not in Have and Tk + ".L" in Have:
            Tk += ".L"
        if Tk not in Have:
            Errors.append(f"{Tk}: not in {File}")
        elif not isin_ok(Isin):
            Errors.append(f"{Tk}: {Isin!r} is not a valid ISIN (format or check digit)")
        elif not Force and (D is None or Isin not in set(D.loc[D["key"] == norm(Tk), "isin"])):
            Errors.append(f"{Tk}: {Isin} is not one of the spreadsheet's ISINs for this ticker (--force to override)")
        else:
            Todo[Tk] = Isin
    if Errors:
        for E in Errors:
            Log("Error: " + E)
        Log("Nothing changed.")
        return 1
    if "ISIN" not in T.columns:
        T["ISIN"] = ""
    for Tk, Isin in Todo.items():
        Log(f"{Tk}: ISIN {T.at[Have[Tk], 'ISIN'] or '(blank)'} -> {Isin}")
        T.at[Have[Tk], "ISIN"] = Isin
    T.to_csv(File, index=False, lineterminator="\r\n")
    Log(f"{len(Todo)} ISIN(s) written to {File}. Next: python ut_ticker.py --import {File}")
    return 0


def read_table(Path_) -> pd.DataFrame:
    T = pd.read_csv(Path_, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    T.columns = [str(C).strip() for C in T.columns]
    if "Ticker" not in T.columns:
        raise SystemExit(f"{Path_} needs a Ticker column (use a ut_ticker.py export).")
    if "Currency" not in T.columns:
        T["Currency"] = ""
    return T


def main(Argv=None) -> int:
    A = HelpParser(description="Fill the ISIN column of a ut_ticker export; check ISINs", examples="""\
  python dl_isinmap.py --download --dir . --months 4
  python dl_isinmap.py --build --in tickers.csv --out tickers_isin.csv
  python dl_isinmap.py --show --tickers FCIT.L SMT.L
  python dl_isinmap.py --set --file tickers_isin.csv --pairs FCIT.L=GB00BS88V647
  python dl_isinmap.py --check --file tickers_isin.csv
""")
    Sub = A.add_subparsers(dest="cmd", required=True)
    B = Sub.add_parser("build", examples="  python dl_isinmap.py --build --in tickers.csv --out tickers_isin.csv")
    B.add_argument("--in", dest="infile", required=True)
    B.add_argument("--xlsx", nargs="+", default=None, help="default: every lse_*.xlsx and instruments.xlsx in this folder")
    B.add_argument("--out", default="tickers_isin.csv")
    B.add_argument("--review", default="isin_review.csv")
    B.add_argument("--refresh", action="store_true")
    D = Sub.add_parser("download", examples="  python dl_isinmap.py --download --dir . --months 4")
    D.add_argument("--dir", default=".")
    D.add_argument("--months", type=int, default=4, help="how many months back to try (default 4)")
    D.add_argument("--extra", action="append", default=[], metavar="URL", help="another LSE spreadsheet to save as lse_extra_N.xlsx")
    P = Sub.add_parser("set", help="enter chosen ISINs into a build output file using --file and --pairs", examples="  python dl_isinmap.py --set --file tickers_isin.csv --pairs FCIT.L=GB00BS88V647")
    P.add_argument("--file", required=True)
    add_input(P, "pairs", many=True, help="TICKER=ISIN pairs")
    P.add_argument("--xlsx", action="append", default=None, help="repeat for several files (default: every lse_*.xlsx and instruments.xlsx)")
    P.add_argument("--force", action="store_true", help="allow an ISIN that is not one of the spreadsheet's candidates for that ticker")
    W = Sub.add_parser("show", help="print every spreadsheet row for the given tickers/TIDMs, to choose between several ISINs", examples="  python dl_isinmap.py --show --tickers FCIT.L SMT.L")
    add_input(W, "tickers", many=True, help="ticker symbols separated by spaces")
    W.add_argument("--xlsx", nargs="+", default=None)
    C = Sub.add_parser("check", examples="  python dl_isinmap.py --check --file tickers_isin.csv")
    C.add_argument("--file", required=True)
    Args = A.parse_args(Argv)
    if Args.cmd == "download":
        N = download(Path(Args.dir), date.today(), Args.months, Args.extra)
        print(f"{N} file(s) saved. Next: python dl_isinmap.py --build --in tickers.csv")
        return 0 if N else 1
    if Args.cmd == "set":
        return set_isins(Args.file, Args.pairs, Args.xlsx, Args.force)
    if Args.cmd == "show":
        Files = Args.xlsx or sorted(glob.glob("lse_*.xlsx")) + (["instruments.xlsx"] if os.path.exists("instruments.xlsx") else [])
        D = load_lse(Files, Dedup=False)
        for T in Args.tickers:
            G = D[D["key"] == norm(T)]
            print(f"== {T}: {len(G)} row(s)")
            for _, R in G.iterrows():
                print(f"  {R['file']} / {R['sheet']}: {R['isin']} {'(check digit ok)' if R['valid'] else '(BAD CHECK DIGIT)'}  {R['info'][:170]}")
        return 0
    if Args.cmd == "build":
        T = read_table(Args.infile)
        Files = Args.xlsx or sorted(glob.glob("lse_*.xlsx")) + (["instruments.xlsx"] if os.path.exists("instruments.xlsx") else [])
        if not Files:
            raise SystemExit("No spreadsheets found: run  python dl_isinmap.py --download  first.")
        print("Using: " + ", ".join(Files))
        New, Review, N = fill(load_lse(Files), T, Args.refresh)
        if "ISIN" not in T.columns:
            T["ISIN"] = ""
        T["ISIN"] = [New.get(str(X).strip().upper(), Y) for X, Y in zip(T["Ticker"], T["ISIN"])]
        T.to_csv(Args.out, index=False, lineterminator="\r\n")
        write_csv(Args.review, ["Ticker", "Candidate_ISINs", "Problem"], Review)
        Lt = int(T["Ticker"].str.upper().str.endswith(".L").sum())
        print(f"{Lt} London tickers -> {Args.out}: " + ", ".join(f"{K} {V}" for K, V in N.items()))
        print(f"{len(Review)} row(s) need a look in {Args.review}. Next: python ut_ticker.py --import {Args.out}")
        return 0
    T = read_table(Args.file)
    Map = {str(X).strip().upper(): (str(Y).strip().upper(), "") for X, Y in zip(T["Ticker"], T.get("ISIN", [""] * len(T))) if str(Y).strip()}
    Res = check(Map, Key=os.environ.get("OPENFIGI_API_KEY", "").strip())
    for X, Y, V in Res:
        if V != "CONFIRMED":
            print(f"{X:10} {Y}  {V}")
    print(f"{sum(V == 'CONFIRMED' for _, _, V in Res)} confirmed of {len(Res)} checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
