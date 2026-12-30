"""Calendar-aware download estimates. Exchange calendars are optional."""
from datetime import datetime, timedelta
from functools import lru_cache

from dl_validate import is_24x7

SUFFIX_CALENDARS = {
    ".L": "XLON", ".DE": "XETR", ".PA": "XPAR", ".AS": "XAMS",
    ".MI": "XMIL", ".MC": "XMAD", ".BR": "XBRU", ".SW": "XSWX",
    ".ST": "XSTO", ".CO": "XCSE", ".HK": "XHKG", ".T": "XTKS",
    ".AX": "XASX", ".TO": "XTSE", ".V": "XTSE",
}


def always_open(Ticker, Settings):
    return is_24x7(Ticker, Settings)


def calendar_name(Ticker, Settings):
    if always_open(Ticker, Settings):
        return None
    suffix = "." + Ticker.rsplit(".", 1)[1].upper() if "." in Ticker else ""
    return SUFFIX_CALENDARS.get(suffix) if suffix else "XNYS"


@lru_cache(maxsize=128)
def _calendar(Name, Year):
    if not Name:
        return None
    try:
        import exchange_calendars as xcals
        return xcals.get_calendar(Name, start=f"{Year - 1:04d}-01-01", end=f"{Year + 1:04d}-12-31")
    except Exception:  # optional calendar unavailable or outside its supported range
        return None


def next_ready(Name, Hour, Always, Now: datetime, Closed=()):
    """Return the next configured ready time and whether a calendar covered the estimate.

    Now is a naive UTC datetime. Unknown exchanges use weekdays and configured closures.
    """
    Closed = set(Closed)
    Known = True
    for Offset in range(370):
        Day = (Now + timedelta(days=Offset)).date()
        Ready = datetime.combine(Day, datetime.min.time()) + timedelta(hours=Hour)
        if Ready <= Now:
            continue
        if Always:
            return Ready, True
        if Day.isoformat() in Closed:
            continue
        Cal = _calendar(Name, Day.year)
        if Cal is None:
            Known = False
            Session = Day.weekday() < 5
        else:
            try:
                Session = bool(Cal.is_session(Day.isoformat()))
            except Exception:  # calendar does not cover this date
                Known = False
                Session = Day.weekday() < 5
        if Session:
            return Ready, Known
    raise ValueError("No scheduled session found within 370 days")
