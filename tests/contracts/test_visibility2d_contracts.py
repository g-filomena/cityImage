"""Contracts of the 2D visibility.

- ``visibility_polygon2d``: an area, never negative; with no obstruction, the polygon through the
  36 ray tips at the full reach less the footprint; another obstruction never makes it larger;
  the same whatever the order, index or columns of the obstructions, and after shifting the whole
  scene; the building itself among the obstructions changes nothing; the input is not modified.
- ``isovist_measures``: the area is that of the polygon through the ray tips; the compactness is
  in (0, 1]; nothing changes when the rays are numbered from another one; an occluding edge is
  exactly a pair of neighbouring rays at different obstructions whose lengths differ by more than
  ``min_jump`` and ``jump_ratio`` times the shorter.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pytest
from hypothesis import assume, given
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


# --- isovist measures -----------------------------------------------------------------------


@st.composite
def fans(draw):
    k = draw(st.integers(4, 72))
    radii = draw(st.lists(st.floats(0.5, 500), min_size=k, max_size=k))
    hits = draw(st.lists(st.integers(-1, 4), min_size=k, max_size=k))
    return np.array(radii), np.array(hits)


@given(fan=fans())
def test_isovist_area_and_compactness(fan):
    radii, hits = fan
    area, compactness, occlusions, occlusivity = ci.isovist_measures(radii, hits)
    k = len(radii)
    angles = np.arange(k) * 2 * math.pi / k
    polygon = Polygon(np.column_stack([radii * np.cos(angles), radii * np.sin(angles)]))
    assert area == pytest.approx(polygon.area, rel=1e-9)
    assert 0.0 < compactness <= 1.0 + 1e-12
    assert occlusions >= 0 and occlusivity >= 0.0


@given(fan=fans(), shift=st.integers(0, 71))
def test_isovist_does_not_depend_on_the_first_ray(fan, shift):
    radii, hits = fan
    shift %= len(radii)
    reference = ci.isovist_measures(radii, hits)
    rolled = ci.isovist_measures(np.roll(radii, shift), np.roll(hits, shift))
    assert rolled[0] == pytest.approx(reference[0], rel=1e-9)
    assert rolled[1] == pytest.approx(reference[1], rel=1e-9)
    assert rolled[2] == reference[2]
    assert rolled[3] == pytest.approx(reference[3], rel=1e-9)


@given(fan=fans(), min_jump=st.floats(0, 50), ratio=st.floats(0, 2))
def test_isovist_occluding_edges_are_as_defined(fan, min_jump, ratio):
    radii, hits = fan
    _, _, occlusions, occlusivity = ci.isovist_measures(
        radii, hits, min_jump=min_jump, jump_ratio=ratio
    )
    expected, length = 0, 0.0
    for i in range(len(radii)):
        j = (i + 1) % len(radii)
        jump = abs(radii[j] - radii[i])
        if hits[i] != hits[j] and jump > min_jump and jump > ratio * min(radii[i], radii[j]):
            expected += 1
            length += jump
    assert occlusions == expected
    assert occlusivity == pytest.approx(length)


def test_isovist_of_a_circle_is_nearly_round():
    area, compactness, occlusions, _ = ci.isovist_measures(np.full(360, 10.0), np.full(360, -1))
    assert compactness == pytest.approx(1.0, abs=1e-4)
    assert area == pytest.approx(math.pi * 100, rel=1e-3)
    assert occlusions == 0


@given(fan=fans())
def test_isovist_walls_only_remove_occluding_edges(fan):
    """Walls can only tell a jump along a facade from one past a corner: never add an edge."""
    radii, hits = fan
    assume(len(radii) >= 4)
    k = len(radii)
    angles = np.arange(k) * 2 * math.pi / k
    # each ray's wall: a segment square to the ray at its tip
    walls = np.column_stack(
        [
            radii * np.cos(angles) - np.sin(angles),
            radii * np.sin(angles) + np.cos(angles),
            radii * np.cos(angles) + np.sin(angles),
            radii * np.sin(angles) - np.cos(angles),
        ]
    )
    without = ci.isovist_measures(radii, hits)
    with_walls = ci.isovist_measures(radii, hits, walls=walls)
    assert with_walls[2] <= without[2]
    assert with_walls[0] == without[0] and with_walls[1] == without[1]
