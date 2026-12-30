"""Offline tests of the FT volume parser: the full number and the abbreviation (423.66k) can arrive glued together."""
import math

import pytest

from dl_fallback import parse_ft_volume


@pytest.mark.parametrize("text,want", [
    ("423,657423.66k", 423657.0),            # seen on 21 Dec 2026: MNTN.L, was stored as 423,657,423
    ("388,297388.30k", 388297.0),
    ("174,202174.20k", 174202.0),
    ("423,657 423.66k", 423657.0),
    ("1,234,5671.23m", 1234567.0),
    ("92,04092.04k", 92040.0),
    ("1,234", 1234.0),
    ("989989", 989.0),                       # old rule: a repeated number without separators is cut to its first half
    ("850", 850.0),
])
def test_ft_volume(text, want):
    assert parse_ft_volume(text) == want


def test_ft_volume_empty():
    assert math.isnan(parse_ft_volume("")) and math.isnan(parse_ft_volume("-"))
