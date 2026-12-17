"""Contracts of the landmark scores.

- ``scaling_columnDF``: values in [0, 1], NaN where the input is NaN, the order kept (reversed
  with ``inverse``), the least 0 and the greatest 1; constant values 0 (1 with ``inverse``).
- The components: ``road`` is the distance to the nearest street, ``neigh`` counts the building
  itself and its neighbours, ``2dvis`` is an area; ``fac`` is NaN exactly where the height is
  unknown; ``3dvis`` is in [0, 1], NaN where the height is unknown, 0 for a building no sight line
  reaches; ``cult`` counts the historic elements, NaN only when no building has any; ``prag`` is in
  [0, 1].
- ``compute_global_scores``: every ``*_sc`` in [0, 1] or NaN; ``gScore`` the weighted sum of the
  rescaled components, a NaN component counting 0; a building without a height has no visual
  score.
- ``compute_local_scores`` with a radius that takes in every building is the global score.
- None of them modifies its input; each building's score does not depend on the order of the rows
  or on the index.
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, Point, box

import cityImage as ci
from cityImage.landmarks import COMPONENT_INDEXES
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

pytestmark = pytest.mark.timeout(300)
GLOBAL = (ci.DEFAULT_GLOBAL_INDEX_WEIGHTS, ci.DEFAULT_GLOBAL_COMPONENT_WEIGHTS)


# --- scaling_columnDF -----------------------------------------------------------------------

values = st.lists(
    st.one_of(st.floats(-1e6, 1e6, allow_nan=False), st.just(np.nan)), min_size=0, max_size=30
)


@given(values=values, inverse=st.booleans())
def test_scaling(values, inverse):
    series = pd.Series(values, index=[f"r{k}" for k in range(len(values))], dtype=float)
    scaled = ci.scaling_columnDF(series, inverse=inverse)
    assert scaled.index.equals(series.index)
    assert (scaled.isna() == series.isna()).all(), "NaN moved"
    known, out = series.dropna(), scaled.dropna()
    assert ((out >= 0) & (out <= 1)).all()
    if known.empty:
        return
    if known.max() == known.min():
        assert (out == (1.0 if inverse else 0.0)).all()
        return
    order = known.sort_values(kind="stable").index
    ranked = out[order].to_numpy()
    assert (np.diff(ranked) <= 1e-12).all() if inverse else (np.diff(ranked) >= -1e-12).all()
    assert np.isclose(out[known.idxmin()], 1.0 if inverse else 0.0)
    assert np.isclose(out[known.idxmax()], 0.0 if inverse else 1.0)


# --- the buildings ----------------------------------------------------------------------------


def _buildings():
    rng = np.random.default_rng(11)
    footprints, heights = [], []
    for k in range(70):
        x, y = rng.uniform(5, 380), rng.uniform(5, 380)
        w, h = rng.uniform(6, 30), rng.uniform(6, 30)
        footprints.append(box(x, y, x + w, y + h))
        heights.append(
            [np.nan, 0.0, -3.0, "12 m", None][k % 5] if k % 4 == 0 else float(rng.uniform(3, 50))
        )
    uses = [["residential"], ["retail"], ["education", "retail"], [], None]
    overlaps = [[1.0], [1.0], [0.6, 0.4], [], None]
    return gpd.GeoDataFrame(
        {
            "buildingID": np.arange(9000, 9070, dtype="int64")[::-1],
            "height": pd.Series(heights, dtype=object),
            "land_uses": [uses[k % 5] for k in range(70)],
            "land_uses_overlap": [overlaps[k % 5] for k in range(70)],
        },
        geometry=footprints,
        crs=cat.CRS,
    ).assign(area=lambda g: g.geometry.area)


BUILDING_LAYOUTS = {
    "id_index": lambda b: b.set_index("buildingID", drop=False).rename_axis(None),
    "range_index": lambda b: b.reset_index(drop=True),
    "shuffled": lambda b: b.iloc[np.random.default_rng(5).permutation(len(b))],
}


def _streets():
    _, edges = cat.network("grid")
    return edges


def _sight_lines(buildings):
    """A few sight lines to some of the buildings, from points around them."""
    rows = []
    for k, (bid, geom) in enumerate(zip(buildings["buildingID"], buildings.geometry, strict=True)):
        if k % 3:
            continue
        c = geom.centroid
        for j in range(k % 4 + 1):
            rows.append(
                {
                    "nodeID": j,
                    "buildingID": bid,
                    "geometry": LineString([(c.x - 50 - 20 * j, c.y), (c.x, c.y)]),
                }
            )
    return gpd.GeoDataFrame(rows, crs=cat.CRS)


def _historic():
    """Three historic elements, inside three of the buildings (two in the same one)."""
    buildings = _buildings().geometry
    points = [buildings.iloc[0].centroid, buildings.iloc[10].centroid, buildings.iloc[10].centroid]
    return gpd.GeoDataFrame({"importance": [1.0, 2.0, 3.0]}, geometry=points, crs=cat.CRS)


def _by_id(frame, column):
    return dict(zip(frame["buildingID"], frame[column], strict=True))


def _same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        x, y = a[key], b[key]
        assert (pd.isna(x) and pd.isna(y)) or np.isclose(x, y, rtol=1e-12, atol=1e-12), (key, x, y)


COMPONENTS = {
    "structural": lambda b: ci.structural_score(b, None, _streets()),
    "visibility": lambda b: ci.visibility_score(b, _sight_lines(_buildings())),
    "cultural": lambda b: ci.cultural_score(b, _historic()),
    "pragmatic": lambda b: ci.pragmatic_score(b),
}
WRITES = {
    "structural": ["road", "2dvis", "neigh"],
    "visibility": ["fac", "3dvis"],
    "cultural": ["cult"],
    "pragmatic": ["prag"],
}


@pytest.mark.parametrize("layout", list(BUILDING_LAYOUTS))
@pytest.mark.parametrize("component", list(COMPONENTS))
def test_component(component, layout):
    buildings = BUILDING_LAYOUTS[layout](_buildings())
    copies = inv.snapshot(buildings)
    out = COMPONENTS[component](buildings)
    inv.assert_unchanged([buildings], copies)
    assert out.index.equals(buildings.index), "the index changed"
    assert list(out["buildingID"]) == list(buildings["buildingID"])
    for column in WRITES[component]:
        assert column in out.columns
    if component == "structural":
        streets = _streets().geometry.union_all()
        assert np.allclose(out["road"], buildings.geometry.distance(streets))
        assert (out["neigh"] >= 1).all() and (out["2dvis"] >= 0).all()
    elif component == "visibility":
        known = ci.buildings.known_heights(buildings["height"]).notna()
        assert (out["fac"].notna() == known).all(), "fac known where the height is not, or not"
        assert out.loc[~known, "3dvis"].isna().all()
        vis = out.loc[known, "3dvis"]
        assert vis.notna().all() and ((vis >= 0) & (vis <= 1)).all()
    elif component == "cultural":
        assert out["cult"].notna().all() and (out["cult"] >= 0).all()
    else:
        assert ((out["prag"] >= 0) & (out["prag"] <= 1)).all()


@pytest.mark.parametrize("component", list(COMPONENTS))
def test_component_does_not_depend_on_the_layout(component):
    reference = COMPONENTS[component](BUILDING_LAYOUTS["id_index"](_buildings()))
    for layout in ("range_index", "shuffled"):
        out = COMPONENTS[component](BUILDING_LAYOUTS[layout](_buildings()))
        for column in WRITES[component]:
            _same(_by_id(out, column), _by_id(reference, column))


def test_cultural_is_nan_when_no_building_has_anything():
    out = ci.cultural_score(_buildings(), _historic().assign(geometry=[Point(-1e4, -1e4)] * 3))
    assert out["cult"].isna().all()


def _scored(layout="id_index"):
    buildings = BUILDING_LAYOUTS[layout](_buildings())
    for component in COMPONENTS.values():
        buildings = component(buildings)
    return buildings


@pytest.mark.parametrize("layout", list(BUILDING_LAYOUTS))
def test_global_scores(layout):
    buildings = _scored(layout)
    copies = inv.snapshot(buildings)
    out = ci.compute_global_scores(buildings, *GLOBAL)
    inv.assert_unchanged([buildings], copies)
    assert out.index.equals(buildings.index)
    for column in out.columns:
        if str(column).endswith("_sc"):
            known = out[column].dropna()
            assert ((known >= -1e-12) & (known <= 1 + 1e-12)).all(), column
    known = out["height"].notna()
    assert out.loc[~known, "vScore"].isna().all(), "a building without a height has a visual score"
    weights = GLOBAL[1]
    expected = sum(out[f"{c}_sc"].fillna(0.0) * w for c, w in weights.items() if f"{c}_sc" in out)
    assert np.allclose(out["gScore"], expected)
    assert out["gScore_sc"].between(0, 1).all()


def test_global_scores_do_not_depend_on_the_layout():
    reference = ci.compute_global_scores(_scored("id_index"), *GLOBAL)
    for layout in ("range_index", "shuffled"):
        out = ci.compute_global_scores(_scored(layout), *GLOBAL)
        for column in ("gScore", "gScore_sc", "vScore", "sScore", "cScore", "pScore"):
            _same(_by_id(out, column), _by_id(reference, column))


@pytest.mark.parametrize("layout", list(BUILDING_LAYOUTS))
def test_local_scores_over_every_building_are_the_global_ones(layout):
    buildings = _scored(layout)
    copies = inv.snapshot(buildings)
    local = ci.compute_local_scores(buildings, *GLOBAL, rescaling_radius=1e7)
    inv.assert_unchanged([buildings], copies)
    glob = ci.compute_global_scores(buildings, *GLOBAL)
    assert np.allclose(local["lScore"], glob["gScore"], rtol=0, atol=1e-12)


def test_local_scores_do_not_depend_on_the_layout():
    reference = ci.compute_local_scores(_scored("id_index"), *GLOBAL, rescaling_radius=120)
    assert reference["lScore_sc"].between(0, 1).all()
    for layout in ("range_index", "shuffled"):
        out = ci.compute_local_scores(_scored(layout), *GLOBAL, rescaling_radius=120)
        _same(_by_id(out, "lScore"), _by_id(reference, "lScore"))


def test_every_index_belongs_to_a_component():
    indexes = {i for group in COMPONENT_INDEXES.values() for i in group}
    assert indexes == set(ci.DEFAULT_GLOBAL_INDEX_WEIGHTS) | {"cult", "prag"}


def test_weight_sensitivity_is_reproducible_and_in_range():
    scores = ci.compute_global_scores(_scored(), *GLOBAL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = ci.landmark_weight_sensitivity(scores, n_samples=20)
        again = ci.landmark_weight_sensitivity(scores, n_samples=20)
    pd.testing.assert_frame_equal(first, again)
    assert first["spearman"].between(-1, 1).all()
    for column in ("top_k_overlap", "same_class", "strong_kept"):
        known = first[column].dropna()
        assert known.between(0, 1).all(), column


def test_score_buildings_local_is_compute_local_scores_with_the_default_weights():
    buildings = _scored()
    copies = inv.snapshot(buildings)
    out = ci.score_buildings_local(buildings, rescaling_radius=120)
    inv.assert_unchanged([buildings], copies)
    expected = ci.compute_local_scores(
        buildings,
        ci.DEFAULT_LOCAL_INDEX_WEIGHTS,
        ci.DEFAULT_LOCAL_COMPONENT_WEIGHTS,
        rescaling_radius=120,
    )
    pd.testing.assert_frame_equal(out, expected)
    negative = {name: -1.0 for name in ci.DEFAULT_LOCAL_COMPONENT_WEIGHTS}
    with pytest.raises(ValueError):
        ci.score_buildings_local(buildings, component_weights=negative)
