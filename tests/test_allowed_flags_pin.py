"""Guard: ALLOWED_FLAGS decides which bars are usable, so it feeds every stored indicator, but calc_version() does not include it.
If this test fails, a flag was added or removed. Bump dl_calc.BARS_CALC_VERSION by hand (this marks all indicators stale),
then update PINNED_FLAGS and PINNED_CALC_VERSION here. Reads constants only; never opens the database."""
import dl_calc
import dl_validate

PINNED_FLAGS = ("ZERO_VOLUME", "GAP_ACCEPTED", "LARGE_MOVE", "STALE_PRICE", "MANUAL", "DAILY_15M_RANGE", "ZERO_VOL_15M", "VOLUME_SPIKE")
PINNED_CALC_VERSION = 1


def test_allowed_flags_are_unchanged():
    assert tuple(dl_validate.ALLOWED_FLAGS) == PINNED_FLAGS, "ALLOWED_FLAGS changed: bump BARS_CALC_VERSION, then update this test"


def test_flags_and_calc_version_move_together():
    Changed = tuple(dl_validate.ALLOWED_FLAGS) != PINNED_FLAGS
    Bumped = dl_calc.BARS_CALC_VERSION != PINNED_CALC_VERSION
    assert Changed == Bumped, "ALLOWED_FLAGS and BARS_CALC_VERSION must change in the same commit"
