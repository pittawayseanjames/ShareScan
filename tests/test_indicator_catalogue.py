"""Offline checks for the indicator catalogue (Step 1). No database, no calculation."""
import dl_calc
import dl_db
import dl_indicators as ind


def test_catalogue_is_consistent():
    assert ind.problems() == []


def test_existing_indicators_match_dl_calc_exactly():
    assert list(ind.EXISTING_COLUMNS) == list(dl_calc.COLS)


def test_no_column_clashes_with_bars():
    bars = {c.lower() for c in dl_db.BAR_COLUMNS} | {"ticker", "interval", "ts"}
    assert not bars & {c.lower() for c in ind.ALL_COLUMNS}


def test_dependencies_are_defined_earlier():
    order = {c: i for i, c in enumerate(ind.ALL_COLUMNS)}
    for i in ind.INDICATORS:
        for d in i.depends_on:
            assert order[d] < order[i.column]


def test_hash_is_stable():
    assert ind.catalogue_hash() == ind.catalogue_hash()
