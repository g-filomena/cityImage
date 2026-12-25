"""Contracts of the 2D visibility.

- ``visibility_polygon2d``: an area, never negative; with no obstruction, the polygon through the
  36 ray tips at the full reach less the footprint; another obstruction never makes it larger;
  the same whatever the order, index or columns of the obstructions, and after shifting the whole
  scene; the building itself among the obstructions changes nothing; the input is not modified.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shapely import affinity
from shapely.geometry import Polygon

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

REACH = 600
# centred off the integer grid the obstructions are drawn on: a ray running exactly along an
# obstruction's edge is a tangency, blocked or not as rounding falls
_BUILDING = Polygon([(-10.3, -8.7), (9.7, -8.7), (9.7, 7.3), (-10.3, 7.3)])


def _box(x, y, w, h):
    return Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


boxes = st.builds(
    _box,
    st.integers(-400, 400),
    st.integers(-400, 400),
    st.integers(2, 120),
    st.integers(2, 120),
)


@st.composite
def scenes(draw):
    building = _BUILDING
    obstructions = draw(st.lists(boxes, max_size=8))
    obstructions = [o for o in obstructions if not o.intersects(building.buffer(1))]
    frame = gpd.GeoDataFrame(
        {"name": [f"o{k}" for k in range(len(obstructions))]},
        geometry=obstructions or [_box(5000, 5000, 1, 1)],
        crs=cat.CRS,
    )
    return building, frame


def _full_reach_area(building):
    origin = building.centroid
    reach = REACH + origin.distance(building.envelope.exterior)
    tips = [ci.angles._get_coord_angle((origin.x, origin.y), reach, a) for a in range(0, 360, 10)]
    return Polygon(tips).difference(building).area


@given(scene=scenes())
def test_visibility_polygon2d_is_bounded_and_shrinks_with_obstructions(scene):
    building, obstructions = scene
    copies = inv.snapshot(obstructions)
    area = ci.visibility_polygon2d(building, obstructions, max_expansion_distance=REACH)
    inv.assert_unchanged([obstructions], copies)
    assert 0.0 <= area <= _full_reach_area(building) + 1e-6
    for k in range(len(obstructions)):
        fewer = obstructions.drop(index=obstructions.index[k])
        if fewer.empty:
            continue
        assert ci.visibility_polygon2d(building, fewer, max_expansion_distance=REACH) >= (
            area - 1e-6
        ), "removing an obstruction made the view smaller"


def test_visibility_polygon2d_without_obstructions_is_the_full_fan():
    building = _BUILDING
    far = gpd.GeoDataFrame(geometry=[_box(5000, 5000, 1, 1)], crs=cat.CRS)
    area = ci.visibility_polygon2d(building, far, max_expansion_distance=REACH)
    assert area == pytest.approx(_full_reach_area(building))


@given(scene=scenes(), dx=st.integers(-10_000, 10_000), dy=st.integers(-10_000, 10_000))
def test_visibility_polygon2d_does_not_depend_on_the_frame_or_the_place(scene, dx, dy):
    building, obstructions = scene
    reference = ci.visibility_polygon2d(building, obstructions, max_expansion_distance=REACH)
    shuffled = obstructions.sample(frac=1, random_state=1)
    shuffled.index = 1000 + 7 * np.arange(len(shuffled))
    shuffled["extra"] = "x"
    assert ci.visibility_polygon2d(
        building, shuffled, max_expansion_distance=REACH
    ) == pytest.approx(reference, rel=1e-9, abs=1e-6)
    moved = obstructions.copy()
    moved["geometry"] = moved.geometry.translate(dx, dy)
    assert ci.visibility_polygon2d(
        affinity.translate(building, dx, dy), moved, max_expansion_distance=REACH
    ) == pytest.approx(reference, rel=1e-7, abs=1e-3)


@given(scene=scenes())
def test_visibility_polygon2d_ignores_the_building_itself(scene):
    building, obstructions = scene
    reference = ci.visibility_polygon2d(building, obstructions, max_expansion_distance=REACH)
    with_itself = gpd.GeoDataFrame(
        geometry=[building, *obstructions.geometry], crs=obstructions.crs
    )
    assert ci.visibility_polygon2d(
        building, with_itself, max_expansion_distance=REACH
    ) == pytest.approx(reference)
