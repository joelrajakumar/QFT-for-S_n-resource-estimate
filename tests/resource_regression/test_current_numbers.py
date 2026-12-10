"""Pin live counts separately from the immutable manuscript baseline."""

import json
from pathlib import Path

import pytest

from snqft.costs import estimate

CURRENT = json.loads((Path(__file__).parent / 'current.json').read_text())['rows']


@pytest.mark.parametrize('row', CURRENT, ids=lambda r: f"{r['n']}-{r['angle']}")
def test_exact_counts_are_unchanged(row):
    got = estimate(row['n'], row['eps'], row['angle'])
    assert {k: got[k] for k in row} == row

