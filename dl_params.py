"""dl_params.py - named, versioned, typed parameter sets in SQLite (Delivery 1, Step 7).

  python dl_params.py --list                 every set: name, version, status, default flag, parameter count
  python dl_params.py --show [NAME [VER]]    the parameters of one set (default: the default set)

A set is created as a DRAFT, filled, then SAVED. A saved set can never change (SQLite triggers refuse it, and the
functions here check first); a change means a new version: create_draft(CopyFrom=...), edit, save_set, set_default.
Only is_default can change on a saved set, and only a saved set can be the default. Exactly one default is allowed.

The rules for every value live in the database (scan_parameters): value_type (int, float, text, bool, choice),
category, min_value, max_value and allowed (comma list for choice). Values are stored as text in a strict normal form
(14, 2.0, true, abc) and parsed back strictly: "5.0" is not an int, nan and inf are not floats.

No weights, directions or penalties are defined here yet; they are added when the scanner needs them (define_param).
dl_calc reads the default set (dl_calc.active_params). Nothing here changes an indicator formula.
"""
from __future__ import annotations
from ut_cli import HelpParser, add_input

import argparse
import math
import re
import sqlite3
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType

import dl_db

STEP7_ID = "step7_parameter_storage_v1"
DEFAULT_NAME = "default"
TYPES = ("int", "float", "text", "bool", "choice")
CATEGORIES = ("window", "threshold", "weight", "direction", "penalty", "setting")
STATUSES = ("draft", "saved")
NEW_SET_COLUMNS = (("parameter_sets", "status", "TEXT NOT NULL DEFAULT 'draft'"),)
NEW_PARAM_COLUMNS = (("scan_parameters", "category", "TEXT NOT NULL DEFAULT 'setting'"),
                     ("scan_parameters", "min_value", "REAL"),
                     ("scan_parameters", "max_value", "REAL"),
                     ("scan_parameters", "allowed", "TEXT NOT NULL DEFAULT ''"))

# category, min, max for the 14 values of default v1 (seeded by dl_migrate.py from dl_calc.py)
V1_META = {
    "sma_short_window": ("window", 1, 1000), "sma_long_window": ("window", 1, 1000),
    "mom_window_1": ("window", 1, 1000), "mom_window_2": ("window", 1, 1000), "mom_window_3": ("window", 1, 1000),
    "vol_window_1": ("window", 2, 1000), "vol_window_2": ("window", 2, 1000),
    "atr_period": ("window", 1, 1000), "range_window": ("window", 2, 1000), "beta_min_periods": ("window", 2, 1000),
    "low_knife_window": ("window", 1, 1000),
    "days_per_year": ("setting", 1, 366), "bench_tolerance_days": ("setting", 0, 30),
    "benchmark_category": ("setting", None, None),
}
# Added by default v2: the Step 4 indicator parameters (name, value, type, category, min, max, source)
V2_EXTRA = (
    ("rsi_period", 14, "int", "window", 1, 1000, "dl_calc.RSI_N"),
    ("bb_window", 20, "int", "window", 2, 1000, "dl_calc.BB_N"),
    ("bb_k", 2.0, "float", "setting", 0.1, 10.0, "dl_calc.BB_K"),
    ("adx_period", 14, "int", "window", 1, 1000, "dl_calc.DMI_N"),
    ("macd_fast", 12, "int", "window", 1, 1000, "dl_calc.MACD_FAST"),
    ("macd_slow", 26, "int", "window", 1, 1000, "dl_calc.MACD_SLOW"),
    ("macd_signal", 9, "int", "window", 1, 1000, "dl_calc.MACD_SIG"),
    ("vol_ratio_window", 20, "int", "window", 1, 1000, "dl_calc.VOLR_N"),
    ("move_sev_window", 20, "int", "window", 2, 1000, "dl_calc.SEV_N"),
)

_INT_RE = re.compile(r"(0|-?[1-9][0-9]*)")
_FLOAT_RE = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?")
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


class ParameterError(ValueError):
    pass


class ParameterMismatch(ParameterError):
    """A stored value that the fixed indicator columns cannot honour (see dl_calc.active_params)."""


# ---------------------------------------------------------------- values
def split_allowed(Allowed) -> tuple:
    """'a,b' or ['a','b'] -> ('a','b'). Each item non-empty, no commas or edge spaces, no duplicates."""
    Items = tuple(Allowed.split(",")) if isinstance(Allowed, str) and Allowed != "" else \
        (() if isinstance(Allowed, str) else tuple(Allowed))
    for I in Items:
        if not isinstance(I, str) or not I or I != I.strip() or "," in I:
            raise ParameterError(f"bad allowed item {I!r}")
    if len(set(Items)) != len(Items):
        raise ParameterError("allowed list has duplicates")
    return Items


def parse_value(Type: str, Text, Allowed="", Min=None, Max=None):
    """Strict text -> typed value. Raises ParameterError."""
    if Type not in TYPES:
        raise ParameterError(f"unknown value_type {Type!r}")
    if not isinstance(Text, str) or Text == "":
        raise ParameterError(f"value must be non-empty text, got {Text!r}")
    if Type == "int":
        if not _INT_RE.fullmatch(Text):
            raise ParameterError(f"not an int: {Text!r}")
        V = int(Text)
        if abs(V) >= 2 ** 62:
            raise ParameterError(f"int out of range: {Text!r}")
    elif Type == "float":
        if not _FLOAT_RE.fullmatch(Text):
            raise ParameterError(f"not a float: {Text!r}")
        V = float(Text)
        if not math.isfinite(V):
            raise ParameterError(f"float not finite: {Text!r}")
    elif Type == "bool":
        if Text not in ("true", "false"):
            raise ParameterError(f"bool must be true or false, got {Text!r}")
        V = Text == "true"
    elif Type == "text":
        if Text != Text.strip():
            raise ParameterError(f"text has leading or trailing spaces: {Text!r}")
        V = Text
    else:
        if Text not in split_allowed(Allowed):
            raise ParameterError(f"{Text!r} is not one of {split_allowed(Allowed)}")
        V = Text
    if Type in ("int", "float"):
        if Min is not None and V < Min:
            raise ParameterError(f"{Text} is below the minimum {Min}")
        if Max is not None and V > Max:
            raise ParameterError(f"{Text} is above the maximum {Max}")
    return V


def format_value(Type: str, Value, Allowed="", Min=None, Max=None) -> str:
    """Python value -> the strict text that is stored. The value is validated on the way."""
    if Type == "int":
        if isinstance(Value, bool) or not isinstance(Value, int):
            raise ParameterError(f"int expected, got {Value!r}")
        Text = str(Value)
    elif Type == "float":
        if isinstance(Value, bool) or not isinstance(Value, (int, float)) or not math.isfinite(Value):
            raise ParameterError(f"finite number expected, got {Value!r}")
        Text = repr(float(Value))
    elif Type == "bool":
        if not isinstance(Value, bool):
            raise ParameterError(f"bool expected, got {Value!r}")
        Text = "true" if Value else "false"
    elif Type in ("text", "choice"):
        if not isinstance(Value, str):
            raise ParameterError(f"text expected, got {Value!r}")
        Text = Value
    else:
        raise ParameterError(f"unknown value_type {Type!r}")
    parse_value(Type, Text, Allowed, Min, Max)
    return Text


# ---------------------------------------------------------------- the loaded set
@dataclass(frozen=True)
class ParameterSet:
    """One complete set, read into memory. Nothing in it can be changed."""
    set_id: int
    name: str
    version: int
    status: str
    is_default: bool
    description: str
    values: object        # read-only mapping name -> typed value
    types: object         # read-only mapping name -> value_type
    categories: object    # read-only mapping name -> category

    @property
    def label(self) -> str:
        return f"{self.name} v{self.version}"

    def __contains__(self, Name) -> bool:
        return Name in self.values

    def __len__(self) -> int:
        return len(self.values)

    def names(self, Category: str | None = None) -> tuple:
        return tuple(N for N in self.values if Category is None or self.categories[N] == Category)

    def get(self, Name: str):
        if Name not in self.values:
            raise ParameterError(f"{self.label} has no parameter {Name!r}")
        return self.values[Name]

    def _typed(self, Name: str, Type: str):
        V = self.get(Name)
        if self.types[Name] != Type:
            raise ParameterError(f"{self.label}: {Name} is {self.types[Name]}, not {Type}")
        return V

    def get_int(self, Name: str) -> int:
        return self._typed(Name, "int")

    def get_float(self, Name: str) -> float:
        return self._typed(Name, "float")

    def get_bool(self, Name: str) -> bool:
        return self._typed(Name, "bool")

    def get_text(self, Name: str) -> str:
        V = self.get(Name)
        if self.types[Name] not in ("text", "choice"):
            raise ParameterError(f"{self.label}: {Name} is {self.types[Name]}, not text")
        return V


# ---------------------------------------------------------------- helpers
def _now() -> str:
    return datetime.now(timezone.utc).strftime(dl_db.FMT)


def _columns(Conn, Table: str) -> set:
    return {R[1] for R in Conn.execute(f'PRAGMA table_info("{Table}")')}


def step7_ready(Conn) -> bool:
    return (dl_db._has_table(Conn, "parameter_sets") and dl_db._has_table(Conn, "scan_parameters")
            and "status" in _columns(Conn, "parameter_sets") and "allowed" in _columns(Conn, "scan_parameters"))


def _require_ready(Conn) -> None:
    if not step7_ready(Conn):
        raise ParameterError("parameter tables are missing or not at Step 7; run dl_migrate.py")


@contextmanager
def _tx(Conn):
    """One transaction. Joins one that is already open (the caller then commits)."""
    if Conn.in_transaction:
        yield
        return
    Conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        Conn.commit()
    except BaseException:
        Conn.rollback()
        raise


def _set_row(Conn, SetId: int):
    R = Conn.execute("SELECT id, name, version, status, is_default, description FROM parameter_sets WHERE id=?",
                     (SetId,)).fetchone()
    if R is None:
        raise ParameterError(f"no parameter set with id {SetId}")
    return tuple(R)


def _require_draft(Conn, SetId: int) -> None:
    R = _set_row(Conn, SetId)
    if R[3] != "draft":
        raise ParameterError(f"{R[1]} v{R[2]} is {R[3]}; saved sets cannot change (create a new version)")


def set_id_of(Conn, Name: str, Version: int) -> int:
    R = Conn.execute("SELECT id FROM parameter_sets WHERE name=? AND version=?", (Name, Version)).fetchone()
    if R is None:
        raise ParameterError(f"no parameter set {Name} v{Version}")
    return R[0]


# ---------------------------------------------------------------- loader
def load_set(Conn, Name: str | None = None, Version: int | None = None, AllowDraft: bool = False) -> ParameterSet:
    """load_set(Conn) = the default set; load_set(Conn, 'x') = the latest saved version of x; load_set(Conn, 'x', 2) = that version.
    A draft loads only with AllowDraft=True. Every stored value is parsed strictly; a bad row raises ParameterError."""
    _require_ready(Conn)
    Cols = "id, name, version, status, is_default, description"
    if Name is None:
        if Version is not None:
            raise ParameterError("a version needs a name")
        R = Conn.execute(f"SELECT {Cols} FROM parameter_sets WHERE is_default=1 ORDER BY id LIMIT 1").fetchone()
        if R is None:
            raise ParameterError("no default parameter set")
    elif Version is None:
        R = Conn.execute(f"SELECT {Cols} FROM parameter_sets WHERE name=? AND (status='saved' OR ?) "
                         "ORDER BY version DESC LIMIT 1", (Name, 1 if AllowDraft else 0)).fetchone()
        if R is None:
            raise ParameterError(f"no {'' if AllowDraft else 'saved '}parameter set named {Name!r}")
    else:
        R = Conn.execute(f"SELECT {Cols} FROM parameter_sets WHERE name=? AND version=?", (Name, Version)).fetchone()
        if R is None:
            raise ParameterError(f"no parameter set {Name} v{Version}")
    SetId, SName, SVersion, Status, IsDefault, Description = tuple(R)
    if Status != "saved" and not AllowDraft:
        raise ParameterError(f"{SName} v{SVersion} is a {Status}; pass AllowDraft=True to load it")
    Values, Types, Cats = {}, {}, {}
    for N, V, T, C, Lo, Hi, A in Conn.execute(
            "SELECT name, value, value_type, category, min_value, max_value, allowed FROM scan_parameters "
            "WHERE set_id=? ORDER BY name", (SetId,)).fetchall():
        try:
            Values[N] = parse_value(T, V, A, Lo, Hi)
        except ParameterError as Exc:
            raise ParameterError(f"{SName} v{SVersion}: stored value of {N} is invalid: {Exc}") from None
        Types[N], Cats[N] = T, C
    return ParameterSet(SetId, SName, SVersion, Status, bool(IsDefault), Description,
                        MappingProxyType(Values), MappingProxyType(Types), MappingProxyType(Cats))


def load_default(Conn) -> ParameterSet | None:
    """The default set, or None when the parameter tables are not at Step 7 or no set is the default."""
    if not step7_ready(Conn):
        return None
    if Conn.execute("SELECT 1 FROM parameter_sets WHERE is_default=1 LIMIT 1").fetchone() is None:
        return None
    return load_set(Conn)


# ---------------------------------------------------------------- writer
def create_draft(Conn, Name: str, Version: int | None = None, CopyFrom: tuple | None = None, Description: str = "") -> int:
    """New draft set. Version defaults to the next one for Name. CopyFrom=(name, version) copies all its parameters."""
    _require_ready(Conn)
    if not isinstance(Name, str) or not Name or Name != Name.strip():
        raise ParameterError(f"bad set name {Name!r}")
    with _tx(Conn):
        Top = Conn.execute("SELECT MAX(version) FROM parameter_sets WHERE name=?", (Name,)).fetchone()[0] or 0
        if Version is None:
            Version = Top + 1
        elif not isinstance(Version, int) or Version < 1 or Conn.execute(
                "SELECT 1 FROM parameter_sets WHERE name=? AND version=?", (Name, Version)).fetchone():
            raise ParameterError(f"bad or existing version {Version!r} for {Name}")
        Src = set_id_of(Conn, *CopyFrom) if CopyFrom else None
        SetId = Conn.execute("INSERT INTO parameter_sets (name, version, description, is_default, created_utc, status) "
                             "VALUES (?,?,?,0,?,'draft')", (Name, Version, Description, _now())).lastrowid
        if Src is not None:
            Conn.execute("INSERT INTO scan_parameters (set_id, name, value, value_type, category, min_value, max_value, "
                         "allowed, source, note) SELECT ?, name, value, value_type, category, min_value, max_value, "
                         "allowed, source, note FROM scan_parameters WHERE set_id=?", (SetId, Src))
    return SetId


def define_param(Conn, SetId: int, Name: str, Value, Type: str, Category: str, Min=None, Max=None, Allowed=(),
                 Source: str = "", Note: str = "") -> None:
    """Add a NEW parameter (with its rules) to a draft."""
    _require_ready(Conn)
    if not isinstance(Name, str) or not _NAME_RE.fullmatch(Name):
        raise ParameterError(f"parameter names are lower case letters, digits and _, got {Name!r}")
    if Type not in TYPES:
        raise ParameterError(f"unknown value_type {Type!r}")
    if Category not in CATEGORIES:
        raise ParameterError(f"unknown category {Category!r}; one of {CATEGORIES}")
    Items = split_allowed(Allowed)
    if (Type == "choice") != bool(Items):
        raise ParameterError("a choice parameter needs an allowed list, and no other type may have one")
    if (Min is not None or Max is not None) and Type not in ("int", "float"):
        raise ParameterError("min and max apply to int and float only")
    for B in (Min, Max):
        if B is not None and (isinstance(B, bool) or not isinstance(B, (int, float)) or not math.isfinite(B)):
            raise ParameterError(f"bad bound {B!r}")
    if Min is not None and Max is not None and Min > Max:
        raise ParameterError("min is above max")
    Text = format_value(Type, Value, ",".join(Items), Min, Max)
    with _tx(Conn):
        _require_draft(Conn, SetId)
        if Conn.execute("SELECT 1 FROM scan_parameters WHERE set_id=? AND name=?", (SetId, Name)).fetchone():
            raise ParameterError(f"{Name} already exists in this set")
        Conn.execute("INSERT INTO scan_parameters (set_id, name, value, value_type, category, min_value, max_value, "
                     "allowed, source, note) VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (SetId, Name, Text, Type, Category, Min, Max, ",".join(Items), Source, Note))


def set_value(Conn, SetId: int, Name: str, Value) -> None:
    """Change the value of an existing parameter in a draft; its type and rules stay."""
    _require_ready(Conn)
    with _tx(Conn):
        _require_draft(Conn, SetId)
        R = Conn.execute("SELECT value_type, min_value, max_value, allowed FROM scan_parameters WHERE set_id=? AND name=?",
                         (SetId, Name)).fetchone()
        if R is None:
            raise ParameterError(f"no parameter {Name!r} in this set")
        Conn.execute("UPDATE scan_parameters SET value=? WHERE set_id=? AND name=?",
                     (format_value(R[0], Value, R[3], R[1], R[2]), SetId, Name))


def remove_param(Conn, SetId: int, Name: str) -> None:
    _require_ready(Conn)
    with _tx(Conn):
        _require_draft(Conn, SetId)
        if Conn.execute("DELETE FROM scan_parameters WHERE set_id=? AND name=?", (SetId, Name)).rowcount != 1:
            raise ParameterError(f"no parameter {Name!r} in this set")


def save_set(Conn, SetId: int) -> None:
    """draft -> saved, for good. Every value is checked again; an empty set is refused."""
    _require_ready(Conn)
    with _tx(Conn):
        _require_draft(Conn, SetId)
        Rows = Conn.execute("SELECT name, value, value_type, min_value, max_value, allowed FROM scan_parameters "
                            "WHERE set_id=?", (SetId,)).fetchall()
        if not Rows:
            raise ParameterError("an empty set cannot be saved")
        for N, V, T, Lo, Hi, A in Rows:
            try:
                parse_value(T, V, A, Lo, Hi)
            except ParameterError as Exc:
                raise ParameterError(f"cannot save: {N}: {Exc}") from None
        Conn.execute("UPDATE parameter_sets SET status='saved' WHERE id=?", (SetId,))


def set_default(Conn, Name: str, Version: int) -> None:
    """Make a saved set the default (the one dl_calc uses). Changing the default changes calc_version, so every ticker is
    recalculated on the next run."""
    _require_ready(Conn)
    with _tx(Conn):
        SetId = set_id_of(Conn, Name, Version)
        if _set_row(Conn, SetId)[3] != "saved":
            raise ParameterError(f"{Name} v{Version} is a draft; only a saved set can be the default")
        Conn.execute("UPDATE parameter_sets SET is_default=0 WHERE is_default=1 AND id<>?", (SetId,))
        Conn.execute("UPDATE parameter_sets SET is_default=1 WHERE id=?", (SetId,))


# ---------------------------------------------------------------- migration (called by dl_migrate.migrate)
def _trigger_sql() -> list:
    Types, Cats = ",".join(f"'{T}'" for T in TYPES), ",".join(f"'{C}'" for C in CATEGORIES)
    Row = (
        f"SELECT RAISE(ABORT,'parameter value_type is not one of {','.join(TYPES)}') WHERE NEW.value_type NOT IN ({Types});\n"
        f"SELECT RAISE(ABORT,'parameter category is not one of {','.join(CATEGORIES)}') WHERE NEW.category NOT IN ({Cats});\n"
        "SELECT RAISE(ABORT,'min_value is above max_value') WHERE NEW.min_value IS NOT NULL AND NEW.max_value IS NOT NULL AND NEW.min_value > NEW.max_value;\n"
        "SELECT RAISE(ABORT,'value is not a strict int') WHERE NEW.value_type='int' AND NEW.value IS NOT CAST(CAST(NEW.value AS INTEGER) AS TEXT);\n"
        "SELECT RAISE(ABORT,'value is not a number') WHERE NEW.value_type='float' AND (NEW.value NOT GLOB '*[0-9]*' OR NEW.value GLOB '*[^0-9eE.+-]*');\n"
        "SELECT RAISE(ABORT,'value is not true or false') WHERE NEW.value_type='bool' AND NEW.value NOT IN ('true','false');\n"
        "SELECT RAISE(ABORT,'value is not in the allowed list') WHERE NEW.value_type='choice' AND (NEW.allowed='' OR instr(','||NEW.allowed||',', ','||NEW.value||',')=0);\n"
        "SELECT RAISE(ABORT,'value is below min_value or above max_value') WHERE NEW.value_type IN ('int','float') AND "
        "((NEW.min_value IS NOT NULL AND CAST(NEW.value AS REAL) < NEW.min_value) OR (NEW.max_value IS NOT NULL AND CAST(NEW.value AS REAL) > NEW.max_value));\n"
        "SELECT RAISE(ABORT,'parameter value is empty') WHERE NEW.value = '';\n")
    Draft = "(SELECT status FROM parameter_sets WHERE id=%s) IS NOT 'draft'"
    return [
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_parameter_sets_one_default ON parameter_sets (is_default) WHERE is_default=1",
        "CREATE TRIGGER IF NOT EXISTS tr_params_insert BEFORE INSERT ON scan_parameters BEGIN\n"
        f"SELECT RAISE(ABORT,'parameter set is not a draft') WHERE {Draft % 'NEW.set_id'};\n{Row}END",
        "CREATE TRIGGER IF NOT EXISTS tr_params_update BEFORE UPDATE ON scan_parameters BEGIN\n"
        f"SELECT RAISE(ABORT,'parameter set is not a draft') WHERE {Draft % 'OLD.set_id'} OR {Draft % 'NEW.set_id'};\n{Row}END",
        "CREATE TRIGGER IF NOT EXISTS tr_params_delete BEFORE DELETE ON scan_parameters BEGIN\n"
        f"SELECT RAISE(ABORT,'parameter set is not a draft') WHERE {Draft % 'OLD.set_id'};\nEND",
        "CREATE TRIGGER IF NOT EXISTS tr_sets_insert BEFORE INSERT ON parameter_sets BEGIN\n"
        "SELECT RAISE(ABORT,'a new parameter set starts as a draft and not as the default') WHERE NEW.status IS NOT 'draft' OR NEW.is_default IS NOT 0;\nEND",
        "CREATE TRIGGER IF NOT EXISTS tr_sets_update BEFORE UPDATE ON parameter_sets BEGIN\n"
        "SELECT RAISE(ABORT,'a saved parameter set is immutable (only is_default may change)') WHERE OLD.status='saved' AND "
        "(NEW.id IS NOT OLD.id OR NEW.name IS NOT OLD.name OR NEW.version IS NOT OLD.version OR NEW.description IS NOT OLD.description "
        "OR NEW.created_utc IS NOT OLD.created_utc OR NEW.status IS NOT 'saved');\n"
        "SELECT RAISE(ABORT,'status is draft or saved') WHERE NEW.status NOT IN ('draft','saved');\n"
        "SELECT RAISE(ABORT,'is_default is 0 or 1') WHERE NEW.is_default NOT IN (0,1);\n"
        "SELECT RAISE(ABORT,'only a saved set can be the default') WHERE NEW.is_default=1 AND NEW.status IS NOT 'saved';\n"
        "SELECT RAISE(ABORT,'an empty parameter set cannot be saved') WHERE OLD.status='draft' AND NEW.status='saved' AND "
        "NOT EXISTS (SELECT 1 FROM scan_parameters WHERE set_id=OLD.id);\nEND",
        "CREATE TRIGGER IF NOT EXISTS tr_sets_delete BEFORE DELETE ON parameter_sets BEGIN\n"
        "SELECT RAISE(ABORT,'a saved parameter set cannot be deleted') WHERE OLD.status='saved';\n"
        "DELETE FROM scan_parameters WHERE set_id=OLD.id;\nEND",
    ]


def migrate_step7(Conn) -> dict:
    """Additive and safe to repeat. Adds the columns and triggers, then ONCE: classifies the 14 values of default v1, saves
    v1, and creates default v2 (v1 + the Step 4 indicator parameters). v2 becomes the default only if v1 (or nothing) was."""
    Out = {"columns_added": [], "applied": False, "v2_created": False, "v2_default": False}
    if not (dl_db._has_table(Conn, "parameter_sets") and dl_db._has_table(Conn, "scan_parameters")):
        raise ParameterError("parameter_sets / scan_parameters are missing; run the Step 2 migration first")
    with _tx(Conn):
        Have = {T: _columns(Conn, T) for T in ("parameter_sets", "scan_parameters")}
        for Table, Col, Decl in NEW_SET_COLUMNS + NEW_PARAM_COLUMNS:
            if Col not in Have[Table]:
                Conn.execute(f'ALTER TABLE "{Table}" ADD COLUMN "{Col}" {Decl}')
                Out["columns_added"].append(f"{Table}.{Col}")
        First = Conn.execute("SELECT 1 FROM schema_migrations WHERE id=?", (STEP7_ID,)).fetchone() is None
        if First:
            for N, (Cat, Lo, Hi) in V1_META.items():
                Conn.execute("UPDATE scan_parameters SET category=?, min_value=?, max_value=? WHERE name=? AND set_id IN "
                             "(SELECT id FROM parameter_sets WHERE name=? AND version=1)", (Cat, Lo, Hi, N, DEFAULT_NAME))
            Conn.execute("UPDATE parameter_sets SET status='saved'")
        for Sql in _trigger_sql():
            Conn.execute(Sql)
        if First:
            Out["applied"] = True
            V1 = Conn.execute("SELECT id, is_default FROM parameter_sets WHERE name=? AND version=1", (DEFAULT_NAME,)).fetchone()
            V2 = Conn.execute("SELECT 1 FROM parameter_sets WHERE name=? AND version=2", (DEFAULT_NAME,)).fetchone()
            if V1 is not None and V2 is None:
                Current = Conn.execute("SELECT id FROM parameter_sets WHERE is_default=1").fetchone()
                SetId = create_draft(Conn, DEFAULT_NAME, 2, (DEFAULT_NAME, 1),
                                     "default v1 plus the Step 4 indicator parameters (dl_calc.py constants). No scan thresholds.")
                for N, V, T, C, Lo, Hi, S in V2_EXTRA:
                    define_param(Conn, SetId, N, V, T, C, Lo, Hi, Source=S)
                save_set(Conn, SetId)
                Out["v2_created"] = True
                if Current is None or Current[0] == V1[0]:
                    set_default(Conn, DEFAULT_NAME, 2)
                    Out["v2_default"] = True
            Conn.execute("INSERT OR IGNORE INTO schema_migrations (id, applied_utc, detail) VALUES (?,?,?)",
                         (STEP7_ID, _now(), "parameter storage: status, category, min/max, allowed, triggers; default v2"))
    return Out


# ---------------------------------------------------------------- command line (read-only)
def main(Argv=None) -> int:
    A = HelpParser(description="Parameter sets (read-only)", examples="""\
  python dl_params.py --list
  python dl_params.py --show
  python dl_params.py --show --profile recovery_score --version 1
""")
    A.add_argument("--root", default=str(Path(__file__).resolve().parent))
    A.add_argument("--db", default=dl_db.DB_NAME)
    A.add_argument("--list", action="store_true", help="list saved parameter profiles")
    A.add_argument("--show", action="store_true", help="show a profile; defaults to the default profile")
    A.add_argument("--profile", default=None, help="profile name used with --show")
    A.add_argument("--version", type=int, default=None, help="profile version used with --show")
    Args = A.parse_args(Argv)
    if Args.version is not None and not Args.profile:
        A.error("--version requires --profile")
    if Args.version is not None and Args.version < 1:
        A.error("--version must be positive")
    Db = Path(Args.root) / Args.db
    if not Db.exists():
        print(f"No database at {Db}")
        return 1
    Conn = sqlite3.connect(f"file:{Db}?mode=ro", uri=True)
    try:
        if not step7_ready(Conn):
            print("Parameter tables are not at Step 7; run dl_migrate.py")
            return 2
        if Args.list:
            for R in Conn.execute("SELECT s.name, s.version, s.status, s.is_default, COUNT(p.name) FROM parameter_sets s "
                                  "LEFT JOIN scan_parameters p ON p.set_id=s.id GROUP BY s.id ORDER BY s.name, s.version"):
                print(f"{R[0]} v{R[1]}  {R[2]}{'  DEFAULT' if R[3] else ''}  {R[4]} parameter(s)")
        if Args.show:
            Ps = load_set(Conn, Args.profile, Args.version, AllowDraft=True)
            print(f"{Ps.label} ({Ps.status}{', default' if Ps.is_default else ''})")
            for N in Ps.names():
                print(f"  {N} = {Ps.values[N]!r}  [{Ps.types[N]}, {Ps.categories[N]}]")
        if not Args.list and not Args.show:
            A.print_help()
        return 0
    except ParameterError as Exc:
        A.error(str(Exc))
    finally:
        Conn.close()


if __name__ == "__main__":
    sys.exit(main())
