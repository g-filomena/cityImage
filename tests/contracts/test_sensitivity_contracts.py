"""Contracts of ``landmark_weight_sensitivity``.

Whatever the buildings (ties, missing indexes, one building, no heights, all alike): the input is
not modified; the result does not depend on the order of the rows or on the index; every measure
is a share in [0, 1] (``spearman`` in [-1, 1]) or NaN where it is undefined; buildings tied with
the ``top_k``-th are all in the top.

A perturbation however small can move a building whose rescaled score sits exactly on a Lynch
threshold (common with whole-number indexes) to the next class: the classes are steps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import cityImage as ci
from tests.contracts import invariants as inv

INDEXES = ["area", "2dvis", "neigh", "road", "cult", "prag", "height", "3dvis", "fac"]


@st.composite
def building_indexes(draw):
    n = draw(st.integers(1, 30))
    heights = draw(st.booleans())
    columns = {}
    for name in INDEXES:
        if name in ("height", "3dvis", "fac") and not heights:
            continue
        kind = draw(st.sampled_from(["ties", "spread", "with_nan", "constant"]))
        if kind == "ties":
            values = [float(draw(st.integers(0, 3))) for _ in range(n)]
        elif kind == "spread":
            values = [draw(st.floats(0, 1000)) for _ in range(n)]
        elif kind == "with_nan":
            values = [np.nan if k % 3 == 0 else float(k) for k in range(n)]
        else:
            values = [5.0] * n
        columns[name] = values
    return pd.DataFrame(columns)


@settings(max_examples=100, deadline=None)
@given(
    buildings=building_indexes(),
    method=st.sampled_from(["random", "one_at_a_time"]),
    top_k=st.integers(1, 10),
)
def test_landmark_weight_sensitivity(buildings, method, top_k):
    copies = inv.snapshot(buildings)
    runs = ci.landmark_weight_sensitivity(buildings, method=method, n_samples=5, top_k=top_k)
    inv.assert_unchanged([buildings], copies)

    for column in ("top_k_overlap", "same_class", "strong_kept"):
        values = runs[column].dropna()
        assert ((values >= 0) & (values <= 1)).all(), column
    spearman = runs["spearman"].dropna()
    assert ((spearman >= -1 - 1e-12) & (spearman <= 1 + 1e-12)).all()

    shuffled = buildings.sample(frac=1, random_state=4)
    shuffled.index = 500 + 7 * np.arange(len(shuffled))
    again = ci.landmark_weight_sensitivity(shuffled, method=method, n_samples=5, top_k=top_k)
    pd.testing.assert_frame_equal(again, runs, check_exact=False, rtol=1e-9)


def test_one_building():
    runs = ci.landmark_weight_sensitivity(pd.DataFrame({"area": [10.0], "road": [3.0]}))
    assert (runs["top_k_overlap"] == 1).all() and (runs["same_class"] == 1).all()


@pytest.mark.parametrize("frame", [pd.DataFrame({"area": []}), pd.DataFrame({"name": ["a"]})])
def test_nothing_to_score_is_refused(frame):
    with pytest.raises(ValueError):
        ci.landmark_weight_sensitivity(frame)


def test_a_tie_at_the_top_k_does_not_depend_on_the_row_order():
    # buildings 0 and 2 share the best score, from different indexes: a weight separates them
    frame = pd.DataFrame({"area": [10.0, 0.0, 30.0, 1.0], "road": [0.0, 10.0, 30.0, 1.0]})
    runs = [
        ci.landmark_weight_sensitivity(frame.iloc[order], method="one_at_a_time", top_k=1)
        for order in ([0, 1, 2, 3], [2, 0, 1, 3], [3, 2, 1, 0])
    ]
    for other in runs[1:]:
        pd.testing.assert_frame_equal(other, runs[0])
    assert set(runs[0]["top_k_overlap"]) == {0.5, 1.0}
