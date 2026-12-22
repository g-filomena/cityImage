"""Contracts of the landmark scores.

- ``rescale``: values in [0, 1], NaN where the input is NaN, the order kept (reversed
  with ``inverse``), the least 0 and the greatest 1; constant values 0 (1 with ``inverse``).
- Every function that writes scores keeps to the schema's rules on unknown values
  (``schema._SCORE_NAN_RULES``: NaN, never 0, and only where the rule allows), over hard inputs.
- The components: ``road`` is the distance to the nearest street, ``neigh`` counts the building
  itself and its neighbours, ``2dvis`` is an area; ``3dvis`` is in [0, 1] where the height is
  known, above 0 for a building a sight line reaches (1 for the most visible), 0 for one none
  reaches; ``fac`` is the height times the side of the
  building's minimum rotated rectangle facing its nearest street (the shorter side without
  streets), the same however the buildings and streets are turned; ``cult`` sums the readable scores of the historic
  elements on a building, NaN where all are unreadable, 0 where there is none; ``prag`` is in
  [0, 1], NaN for a building without a known land use.
- ``score_buildings_global``: ``gScore`` the sum of the weighted rescaled components, an unknown
  component skipped.
- ``score_buildings_local`` with a radius that takes in every building is the global score.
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
from cityImage.schema import _score_problems
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

pytestmark = pytest.mark.timeout(300)
GLOBAL = (ci.scoring.DEFAULT_GLOBAL_INDEX_WEIGHTS, ci.scoring.DEFAULT_GLOBAL_COMPONENT_WEIGHTS)


def _global(buildings, weights=GLOBAL):
    return ci.score_buildings_global(
        buildings, index_weights=weights[0], component_weights=weights[1]
    )


def _local(buildings, radius, weights=GLOBAL):
    return ci.score_buildings_local(
        buildings, index_weights=weights[0], component_weights=weights[1], rescaling_radius=radius
    )


# --- rescale -----------------------------------------------------------------------

values = st.lists(
    st.one_of(st.floats(-1e6, 1e6, allow_nan=False), st.just(np.nan)), min_size=0, max_size=30
)


@given(values=values, inverse=st.booleans())
def test_scaling(values, inverse):
    series = pd.Series(values, index=[f"r{k}" for k in range(len(values))], dtype=float)
    scaled = ci.rescale(series, inverse=inverse)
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
    "visibility_streets": lambda b: ci.visibility_score(
        b, _sight_lines(_buildings()), edges_gdf=_streets()
    ),
    "cultural": lambda b: ci.cultural_score(b, _historic()),
    "pragmatic": lambda b: ci.pragmatic_score(b),
}
WRITES = {
    "structural": ["road", "2dvis", "neigh"],
    "visibility": ["fac", "3dvis"],
    "visibility_streets": ["fac", "3dvis"],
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
    assert _score_problems(out) == []
    if component == "structural":
        streets = _streets().geometry.union_all()
        assert np.allclose(out["road"], buildings.geometry.distance(streets))
        assert (out["neigh"] >= 1).all() and (out["2dvis"] >= 0).all()
    elif component.startswith("visibility"):
        known = ci.buildings.known_heights(buildings["height"]).notna()
        vis = out.loc[known, "3dvis"]
        assert vis.notna().all() and ((vis >= 0) & (vis <= 1)).all()
        reached = out.loc[known, "buildingID"].isin(_sight_lines(_buildings())["buildingID"])
        assert (vis[reached] > 0).all() and (vis[~reached] == 0).all()
        assert not reached.any() or np.isclose(vis.max(), 1.0)
    elif component == "cultural":
        assert out["cult"].notna().all() and (out["cult"] >= 0).all()
    else:
        known = out["prag"].dropna()
        assert ((known >= 0) & (known <= 1)).all()
        no_land_use = ~buildings["land_uses"].map(ci.schema._has_known_land_use)
        assert out.loc[no_land_use.to_numpy(), "prag"].isna().all()


@pytest.mark.parametrize("streets", [True, False])
@pytest.mark.parametrize("angle", [17.0, 45.0, 90.0, 161.0])
def test_facade_does_not_depend_on_the_orientation(angle, streets):
    """Turning the buildings, and their streets with them, leaves ``fac`` as it was."""
    buildings, edges = _buildings(), (_streets() if streets else None)

    def turned(frame):
        return frame.assign(geometry=frame.geometry.rotate(angle, origin=(0, 0)))

    before = _by_id(ci.visibility_score(buildings, edges_gdf=edges), "fac")
    after = _by_id(
        ci.visibility_score(turned(buildings), edges_gdf=None if edges is None else turned(edges)),
        "fac",
    )
    assert before.keys() == after.keys()
    for key in before:
        x, y = before[key], after[key]
        assert (pd.isna(x) and pd.isna(y)) or np.isclose(x, y, rtol=1e-7), (key, x, y)


def test_facade_is_the_side_facing_the_street():
    """A 10 x 40 m building, 10 m high: 400 m² facing a street along its long side, 100 m²
    facing one along its short side, 100 m² without streets."""
    building = gpd.GeoDataFrame(
        {"buildingID": [0], "height": [10.0]}, geometry=[box(0, 0, 40, 10)], crs=cat.CRS
    )

    def street(line):
        return gpd.GeoDataFrame({"edgeID": [0]}, geometry=[line], crs=cat.CRS)

    along_long = street(LineString([(-20, -8), (60, -8)]))
    along_short = street(LineString([(-8, -30), (-8, 40)]))
    assert ci.visibility_score(building, edges_gdf=along_long)["fac"].iloc[0] == pytest.approx(400)
    assert ci.visibility_score(building, edges_gdf=along_short)["fac"].iloc[0] == pytest.approx(100)
    assert ci.visibility_score(building)["fac"].iloc[0] == pytest.approx(100)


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
    out = _global(buildings)
    inv.assert_unchanged([buildings], copies)
    assert out.index.equals(buildings.index)
    assert _score_problems(out) == []
    weights = GLOBAL[1]
    terms = [out[f"{c}_sc"] * w for c, w in weights.items() if f"{c}_sc" in out]
    expected = pd.concat(terms, axis=1).sum(axis=1, min_count=1)  # an unknown term is skipped
    assert np.allclose(out["gScore"], expected, equal_nan=True)
    assert out["gScore_sc"].between(0, 1).all()


def test_global_scores_do_not_depend_on_the_layout():
    reference = _global(_scored("id_index"))
    for layout in ("range_index", "shuffled"):
        out = _global(_scored(layout))
        for column in ("gScore", "gScore_sc", "vScore", "sScore", "cScore", "pScore"):
            _same(_by_id(out, column), _by_id(reference, column))


@pytest.mark.parametrize("layout", list(BUILDING_LAYOUTS))
def test_local_scores_over_every_building_are_the_global_ones(layout):
    buildings = _scored(layout)
    copies = inv.snapshot(buildings)
    local = _local(buildings, 1e7)
    inv.assert_unchanged([buildings], copies)
    glob = _global(buildings)
    assert np.allclose(local["lScore"], glob["gScore"], rtol=0, atol=1e-12)


def test_local_scores_do_not_depend_on_the_layout():
    reference = _local(_scored("id_index"), 120)
    assert reference["lScore_sc"].between(0, 1).all()
    for layout in ("range_index", "shuffled"):
        out = _local(_scored(layout), 120)
        _same(_by_id(out, "lScore"), _by_id(reference, "lScore"))


def test_every_index_belongs_to_a_component():
    indexes = {i for group in COMPONENT_INDEXES.values() for i in group}
    assert indexes == set(ci.scoring.DEFAULT_GLOBAL_INDEX_WEIGHTS) | {"cult", "prag"}


def test_weight_sensitivity_is_reproducible_and_in_range():
    scores = _global(_scored())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = ci.landmark_weight_sensitivity(scores, n_samples=20)
        again = ci.landmark_weight_sensitivity(scores, n_samples=20)
    pd.testing.assert_frame_equal(first, again)
    assert first["spearman"].between(-1, 1).all()
    for column in ("top_k_overlap", "same_class", "strong_kept"):
        known = first[column].dropna()
        assert known.between(0, 1).all(), column


def test_score_buildings_local_without_weights_takes_the_default_ones():
    buildings = _scored()
    copies = inv.snapshot(buildings)
    out = ci.score_buildings_local(buildings, rescaling_radius=120)
    inv.assert_unchanged([buildings], copies)
    defaults = (ci.scoring.DEFAULT_LOCAL_INDEX_WEIGHTS, ci.scoring.DEFAULT_LOCAL_COMPONENT_WEIGHTS)
    expected = _local(buildings, 120, weights=defaults)
    pd.testing.assert_frame_equal(out, expected)
    negative = {name: -1.0 for name in ci.scoring.DEFAULT_LOCAL_COMPONENT_WEIGHTS}
    with pytest.raises(ValueError):
        ci.score_buildings_local(buildings, component_weights=negative)


# --- unknown is NaN, never 0, wherever a score is written -----------------------------------
#
# Every function that writes building scores keeps to ``schema._SCORE_NAN_RULES``: a score is NaN
# only where its rule allows, every ``*_sc`` is in [0, 1], and the columns are float (``neigh``
# an integer), over hard inputs: heights missing, unreadable or not positive, no height at all,
# historic elements with unreadable scores, no historic element on any building, and only the
# visual component (where a building without a height has no known score at all).


def _historic_unreadable():
    """Historic elements in three buildings: one with a readable and an unreadable score, one
    with only an unreadable score, one with none."""
    buildings = _buildings().geometry
    points = [buildings.iloc[k].centroid for k in (0, 0, 10, 20)]
    return gpd.GeoDataFrame(
        {"importance": pd.Series([2.0, "n/a", None, np.nan], dtype=object)},
        geometry=points,
        crs=cat.CRS,
    )


SCORE_INPUTS = {
    "hard heights": lambda: _buildings(),
    "no heights": lambda: _buildings().assign(height=np.nan),
}
CULTURE = {
    "counted": {"historic_elements_gdf": _historic()},
    "unreadable scores": {
        "historic_elements_gdf": _historic_unreadable(),
        "cultural_score_column": "importance",
    },
    "none on a building": {
        "historic_elements_gdf": _historic().assign(geometry=[Point(-1e4, -1e4)] * 3)
    },
}


def _components(buildings, culture):
    return ci.scoring._score_building_components(
        buildings,
        edges_gdf=_streets(),
        sight_lines=_sight_lines(_buildings()),
        compute_structural=True,
        **CULTURE[culture],
    )


SCORERS = {
    "score_building_components": lambda b, c: _components(b, c),
    "score_buildings_global": lambda b, c: ci.score_buildings_global(_components(b, c)),
    "score_buildings_local": lambda b, c: ci.score_buildings_local(
        _components(b, c), rescaling_radius=120
    ),
    "score_cityimage_buildings": lambda b, c: ci.scoring._score_cityimage_buildings(
        b,
        compute_local=True,
        edges_gdf=_streets(),
        sight_lines=_sight_lines(_buildings()),
        compute_structural=True,
        **CULTURE[c],
    ),
    "score_buildings_global, visual only": lambda b, c: _global(
        ci.visibility_score(b, _sight_lines(_buildings())),
        ({"fac": 0.5, "height": 0.25, "3dvis": 0.25}, {"vScore": 1.0}),
    ),
}


@pytest.mark.parametrize("layout", list(BUILDING_LAYOUTS))
@pytest.mark.parametrize("culture", list(CULTURE))
@pytest.mark.parametrize("inputs", list(SCORE_INPUTS))
@pytest.mark.parametrize("scorer", list(SCORERS))
def test_unknown_scores_are_nan_as_the_schema_says(scorer, inputs, culture, layout):
    buildings = BUILDING_LAYOUTS[layout](SCORE_INPUTS[inputs]())
    copies = inv.snapshot(buildings)
    out = SCORERS[scorer](buildings, culture)
    inv.assert_unchanged([buildings], copies)
    assert _score_problems(out) == []


def test_an_unreadable_cultural_score_is_unknown_not_zero():
    buildings, historic = _buildings(), _historic_unreadable()
    out = ci.cultural_score(buildings, historic, score_column="importance")
    scores = pd.to_numeric(historic["importance"], errors="coerce")
    for geometry, cult in zip(buildings.geometry, out["cult"], strict=True):
        touching = scores[historic.geometry.intersects(geometry).to_numpy()]
        if touching.empty:
            assert cult == 0, "a building with no historic element is 0"
        elif touching.isna().all():
            assert np.isnan(cult), "a building with only unreadable scores is unknown"
        else:
            assert cult == touching.sum(), "the readable scores are summed"
