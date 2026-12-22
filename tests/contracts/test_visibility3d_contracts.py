"""Contracts of the 3D sight lines.

``compute_3d_sight_lines`` against a brute-force oracle written with plain shapely, one
observer-target pair at a time:

- observers stand at node ``z`` (0 when no node has one) plus ``observer_height``; targets are the
  roof points ``_downsample_coords`` picks on the roof outline (``base + height``) of each building
  at least ``min_target_height`` tall;
- a pair at least ``min_observer_target_distance`` apart (2D) is visible unless some building with
  a height (the target included) blocks it: the line's plan crosses the building's footprint, holes
  filled, for more than 1e-6 m, and over that crossing the line comes down to the roof or below;
- the result has one line per visible (building, node) pair, the longest, from the observer's eye
  to the roof point.

Independently of that rule, no point of a visible line lies inside a building's volume. The result
is the same with one process or several, with small chunks or one, whatever the order of the rows;
no input is modified. ``_downsample_coords`` and ``_filter_distance`` keep to their docstrings.
"""

from __future__ import annotations

import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

import cityImage as ci
from cityImage.buildings import known_bases, known_heights
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

_LONG = os.environ.get("HYPOTHESIS_PROFILE") in ("thorough", "noshrink")
pytestmark = pytest.mark.timeout(0 if _LONG else 1200)

EYE = 1.6
MIN_TARGET = 5.0


def _box(x, y, w, h):
    return Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


# --- scenes ---------------------------------------------------------------------------------


@st.composite
def scenes(draw):
    n_buildings = draw(st.integers(1, 6))
    geometries, heights, bases = [], [], []
    for _ in range(n_buildings):
        x, y = draw(st.integers(0, 8)) * 25, draw(st.integers(0, 8)) * 25
        w, h = draw(st.integers(4, 20)), draw(st.integers(4, 20))
        shape = draw(st.sampled_from(["box", "courtyard", "two_parts"]))
        footprint = _box(x, y, w, h)
        if shape == "courtyard" and w > 8 and h > 8:
            footprint = Polygon(footprint.exterior, [_box(x + 3, y + 3, w - 6, h - 6).exterior])
        elif shape == "two_parts":
            footprint = MultiPolygon([footprint, _box(x + w + 3, y, 3, h)])
        geometries.append(footprint)
        heights.append(draw(st.sampled_from([None, 2.37, 6.37, 12.37, 25.37, 40.37])))
        bases.append(draw(st.sampled_from([0.0, 0.0, 1.5, None])))
    buildings = gpd.GeoDataFrame(
        {"buildingID": [10 + 3 * k for k in range(n_buildings)], "height": heights, "base": bases},
        geometry=geometries,
        crs=cat.CRS,
    )
    n_nodes = draw(st.integers(1, 5))
    points = [
        Point(draw(st.integers(-2, 10)) * 25 + 12.3, draw(st.integers(-2, 10)) * 25 + 7.9)
        for _ in range(n_nodes)
    ]
    z = draw(st.sampled_from([None, "flat", "varied"]))
    nodes = gpd.GeoDataFrame(
        {
            "nodeID": [100 + k for k in range(n_nodes)],
            "x": [p.x for p in points],
            "y": [p.y for p in points],
        },
        geometry=points,
        crs=cat.CRS,
    )
    if z == "flat":
        nodes["z"] = 0.0
    elif z == "varied":
        nodes["z"] = [0.4 * k for k in range(n_nodes)]
    return nodes, buildings


def _oracle(nodes, buildings, min_distance, distance_along=10):
    """The visible (buildingID, nodeID) pairs and, for each, the longest line's 2D length."""
    heights, bases = known_heights(buildings["height"]), known_bases(buildings["base"])
    known = heights.notna()
    obstacles = []
    for geometry, height, base in zip(
        buildings.geometry[known], heights[known], bases[known], strict=True
    ):
        parts = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
        filled = shapely.union_all([Polygon(part.exterior) for part in parts])
        obstacles.append((filled, base + height))

    targets = []
    for building_id, geometry, height, base in zip(
        buildings["buildingID"], buildings.geometry, heights, bases, strict=True
    ):
        if not (height >= MIN_TARGET):
            continue
        outline = geometry if isinstance(geometry, Polygon) else geometry.convex_hull
        roof = LineString([(x, y, base + height) for x, y, *_ in outline.exterior.coords])
        targets += [
            (building_id, point)
            for point in ci.visibility3d._downsample_coords(roof, distance_along)
        ]

    z = nodes["z"] if "z" in nodes.columns else pd.Series(np.nan, index=nodes.index)
    if z.isna().all():
        z = pd.Series(0.0, index=nodes.index)
    best = {}
    for node_id, point, node_z in zip(nodes["nodeID"], nodes.geometry, z, strict=True):
        if np.isnan(node_z):
            continue
        eye = (point.x, point.y, node_z + EYE)
        for building_id, target in targets:
            plan = LineString([eye[:2], target[:2]])
            if plan.length < min_distance:
                continue
            if not _blocked(eye, target, plan, obstacles):
                key = (int(building_id), int(node_id))
                best[key] = max(best.get(key, 0.0), plan.length)
    return best


def _blocked(eye, target, plan, obstacles):
    for footprint, top in obstacles:
        crossing = plan.intersection(footprint)
        if crossing.length <= 1e-6:
            continue
        for x, y in shapely.get_coordinates(crossing):
            t = Point(x, y).distance(Point(eye[:2])) / plan.length
            if eye[2] + t * (target[2] - eye[2]) <= top + 1e-6:
                return True
    return False


def _run(nodes, buildings, min_distance=0.0, **kwargs):
    pytest.importorskip("dask")
    pytest.importorskip("psutil")
    kwargs.setdefault("num_workers", 1)
    return ci.compute_3d_sight_lines(
        nodes,
        buildings,
        buildings,
        min_observer_target_distance=min_distance,
        observer_height=EYE,
        min_target_height=MIN_TARGET,
        **kwargs,
    )


def _as_pairs(lines):
    return {
        (int(b), int(n)): length
        for b, n, length in zip(lines["buildingID"], lines["nodeID"], lines["length"], strict=True)
    }


@settings(max_examples=400 if _LONG else 25)
@given(scene=scenes(), min_distance=st.sampled_from([0.0, 60.0]))
def test_compute_3d_sight_lines_is_the_brute_force_result(scene, min_distance, tmp_path_factory):
    nodes, buildings = scene
    if known_heights(buildings["height"]).isna().all():
        with pytest.raises(ValueError):
            _run(nodes, buildings, min_distance, tmp_dir=tmp_path_factory.mktemp("v3d"))
        return
    copies = inv.snapshot(nodes, buildings)
    lines = _run(nodes, buildings, min_distance, tmp_dir=tmp_path_factory.mktemp("v3d"))
    inv.assert_unchanged([nodes, buildings], copies)
    expected = _oracle(nodes, buildings, min_distance)
    got = _as_pairs(lines) if len(lines) else {}
    assert set(got) == set(expected), (
        f"only here {sorted(set(got) - set(expected))}, "
        f"only in the oracle {sorted(set(expected) - set(got))}"
    )
    for key, length in expected.items():
        assert got[key] == pytest.approx(length, abs=1e-6), key
    if len(lines):
        _assert_lines_clear(lines, nodes, buildings)


def _assert_lines_clear(lines, nodes, buildings):
    """No point of a visible line inside a building's volume (a margin of 1 mm), and each line
    from the observer's eye to a roof point of its building."""
    heights, bases = known_heights(buildings["height"]), known_bases(buildings["base"])
    volumes = [
        (shapely.union_all([Polygon(p.exterior) for p in getattr(g, "geoms", [g])]), b + h)
        for g, h, b in zip(buildings.geometry, heights, bases, strict=True)
        if not np.isnan(h)
    ]
    roofs = dict(zip(buildings["buildingID"], bases + heights, strict=True))
    eye_xy = dict(
        zip(nodes["nodeID"], zip(nodes.geometry.x, nodes.geometry.y, strict=True), strict=True)
    )
    for building_id, node_id, line in zip(
        lines["buildingID"], lines["nodeID"], lines.geometry, strict=True
    ):
        start, end = line.coords[0], line.coords[-1]
        assert start[:2] == pytest.approx(eye_xy[node_id])
        assert end[2] == pytest.approx(roofs[building_id])
        for t in np.linspace(0.0025, 0.9975, 400):
            x, y, z = (np.array(start) + t * (np.array(end) - np.array(start))).tolist()
            for footprint, top in volumes:
                inside = (
                    footprint.contains(Point(x, y))
                    and footprint.boundary.distance(Point(x, y)) > 1e-3
                )
                assert not (inside and z < top - 1e-3), (
                    f"line {node_id}->{building_id} goes through a building at ({x}, {y}, {z})"
                )


def _fixed_scene():
    buildings = gpd.GeoDataFrame(
        {
            "buildingID": [1, 2, 3, 4, 5],
            "height": [30.37, 8.37, 12.37, "20 m", 3.37],
            "base": [0.0, 0.0, 2.0, 0.0, 0.0],
            "name": list("abcde"),
        },
        geometry=[
            _box(0, 0, 20, 20),
            _box(60, 0, 10, 40),
            Polygon(_box(120, 0, 30, 30).exterior, [_box(125, 5, 20, 20).exterior]),
            MultiPolygon([_box(0, 80, 15, 15), _box(30, 80, 15, 15)]),
            _box(90, 60, 10, 10),
        ],
        crs=cat.CRS,
    )
    points = [Point(x + 0.3, y + 0.7) for x in (-40, 40, 100, 180) for y in (-40, 50, 120)]
    nodes = gpd.GeoDataFrame(
        {"nodeID": range(len(points)), "x": [p.x for p in points], "y": [p.y for p in points]},
        geometry=points,
        crs=cat.CRS,
    )
    nodes["z"] = [0.1 * k for k in range(len(points))]
    return nodes, buildings


def _sorted(lines):
    return lines.sort_values(["buildingID", "nodeID"]).reset_index(drop=True)


@pytest.mark.parametrize("workers, chunk", [(1, 3), (2, 3), (2, 500000)])
def test_compute_3d_sight_lines_does_not_depend_on_chunks_or_workers(
    workers, chunk, tmp_path, monkeypatch
):
    nodes, buildings = _fixed_scene()
    reference = _sorted(_run(nodes, buildings, tmp_dir=tmp_path))
    monkeypatch.setattr(ci.visibility3d, "_SIGHT_LINES_CHUNK_SIZE", chunk)
    got = _sorted(_run(nodes, buildings, tmp_dir=tmp_path, num_workers=workers))
    assert list(got.columns) == list(reference.columns)
    assert got[["buildingID", "nodeID"]].equals(reference[["buildingID", "nodeID"]])
    assert np.allclose(got["length"], reference["length"])
    assert [g.wkb for g in got.geometry] == [g.wkb for g in reference.geometry]
    assert _as_pairs(reference) == pytest.approx(_oracle(nodes, buildings, 0.0))


def test_compute_3d_sight_lines_does_not_depend_on_the_row_order(tmp_path):
    nodes, buildings = _fixed_scene()
    reference = _as_pairs(_run(nodes, buildings, tmp_dir=tmp_path))
    shuffled_nodes = nodes.sample(frac=1, random_state=3)
    shuffled_nodes.index = 500 + np.arange(len(nodes))
    shuffled_buildings = buildings.sample(frac=1, random_state=4)
    got = _as_pairs(_run(shuffled_nodes, shuffled_buildings, tmp_dir=tmp_path))
    assert got == pytest.approx(reference)


def test_compute_3d_sight_lines_with_nothing_visible_has_the_columns(tmp_path):
    nodes, buildings = _fixed_scene()
    lines = _run(nodes, buildings, min_distance=10_000, tmp_dir=tmp_path)
    assert lines.empty and lines.crs == buildings.crs
    some = _run(nodes, buildings, tmp_dir=tmp_path)
    assert lines.dtypes.to_dict() == some.dtypes.to_dict()


# --- helpers without dask -------------------------------------------------------------------


def _blocks_by_intersection(endpoint, footprint, top, eps=1e-6):
    """The rule of ``_footprint_blocks`` read off GEOS's intersection of the line's plan with
    the footprint: more than ``eps`` long, and one of its vertices at or under the roof."""
    crossing = LineString(endpoint[:, :2]).intersection(footprint)
    if crossing.length <= eps:
        return False
    start, direction = endpoint[0, :2], endpoint[1, :2] - endpoint[0, :2]
    t = (shapely.get_coordinates(crossing) - start) @ direction / (direction @ direction)
    z = endpoint[0, 2] + t * (endpoint[1, 2] - endpoint[0, 2])
    return bool((z <= top + eps).any())


def test_a_footprint_blocks_a_line_as_their_intersection_says():
    # Lines between the footprints' own vertices (along an edge, through a corner, touching
    # one, across a hole, between two parts) and points around them, at heights about the
    # roofs: the footprint test agrees with the intersection, pair by pair.
    from cityImage.visibility3d import _AnalyticOccluders, _footprint_blocks

    square = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    footprints = [
        square,
        Polygon([(20, 0), (30, 0), (30, 4), (24, 4), (24, 10), (20, 10)]),  # an L
        Polygon(
            [(40, 0), (52, 0), (52, 12), (40, 12)], [[(44, 4), (48, 4), (48, 8), (44, 8)]]
        ),  # a courtyard
        MultiPolygon(
            [Polygon([(0, 20), (5, 20), (5, 25)]), Polygon([(5, 25), (10, 25), (10, 30)])]
        ),
        Polygon([(20, 20), (30, 20), (30, 20.0000001), (20, 20.0000001)]),  # a sliver
    ]
    tops = [10.0, 12.0, 8.0, 9.0, 11.0]
    buildings = gpd.GeoDataFrame(
        {"buildingID": [1, 2, 3, 4, 5], "height": tops, "base": 0.0}, geometry=footprints
    )
    occluders = _AnalyticOccluders(buildings)

    rng = np.random.default_rng(0)
    vertices = np.unique(shapely.get_coordinates(np.array(footprints, dtype=object)), axis=0)
    points = np.vstack([vertices, rng.uniform(-5, 57, size=(40, 2)), [[5, -5], [5, 15], [-5, 0]]])
    a, b = np.triu_indices(len(points), 1)
    plans = np.stack([points[a], points[b]], axis=1)
    heights = rng.choice([0.0, 8.0, 9.0, 10.0, 12.0, 15.0], size=(len(plans), 2, 1))
    endpoint = np.concatenate([plans, heights], axis=2)

    for k, (footprint, top) in enumerate(zip(footprints, tops, strict=True)):
        blocks = _footprint_blocks(endpoint, np.full(len(endpoint), k), occluders)
        expected = [_blocks_by_intersection(line, footprint, top) for line in endpoint]
        assert blocks.tolist() == expected, k
    assert not _footprint_blocks(endpoint[:5], np.full(5, -1), occluders).any()


@st.composite
def rings(draw):
    n = draw(st.integers(3, 12))
    angles = sorted(draw(st.lists(st.floats(0, 6.28), min_size=n, max_size=n, unique=True)))
    radius = draw(st.floats(2, 80))
    coords = [(radius * np.cos(a), radius * np.sin(a), 7.0) for a in angles]
    return LineString([*coords, coords[0]])


@given(line=rings(), distance=st.floats(0.5, 200))
def test_downsample_coords(line, distance):
    picked = ci.visibility3d._downsample_coords(line, distance)
    coords = list(line.coords)
    assert picked, "a line gives at least one point"
    assert all(tuple(p) in [tuple(c) for c in coords] for p in picked)
    # walking the line, a vertex is picked each time it has run at least `distance` since the
    # last pick (or the start)
    expected, run = [], 0.0
    for a, b in zip(coords[:-1], coords[1:], strict=True):
        run += float(np.linalg.norm(np.subtract(b, a)))
        if run >= distance:
            expected.append(tuple(b))
            run = 0.0
    if expected:
        assert [tuple(p) for p in picked] == expected
    else:
        midpoint = line.interpolate(line.length / 2)
        nearest = min(coords, key=lambda c: Point(c[:2]).distance(Point(midpoint.x, midpoint.y)))
        assert [tuple(p) for p in picked] == [tuple(nearest)]


@given(
    observers=st.lists(
        st.tuples(st.integers(-50, 50), st.integers(-50, 50)), min_size=1, max_size=6
    ),
    targets=st.lists(st.tuples(st.integers(-50, 50), st.integers(-50, 50)), min_size=1, max_size=6),
    minimum=st.sampled_from([0.0, 10.0, 40.0]),
    maximum=st.sampled_from([None, 30.0, 80.0]),
)
def test_filter_distance(observers, targets, minimum, maximum):
    chunk = gpd.GeoDataFrame(
        {"nodeID": range(len(observers)), "observer_geo": [Point(*o, 1.6) for o in observers]},
        geometry=[Point(o) for o in observers],
    )
    target_frame = pd.DataFrame(
        {"buildingID": range(len(targets)), "target_geo": [Point(*t, 9.0) for t in targets]}
    )
    out = ci.visibility3d._filter_distance(chunk, target_frame, minimum, maximum)
    got = sorted(zip(out["nodeID"], out["buildingID"], strict=True))
    expected = sorted(
        (i, j)
        for i, o in enumerate(observers)
        for j, t in enumerate(targets)
        if np.hypot(o[0] - t[0], o[1] - t[1]) >= minimum
        and (maximum is None or np.hypot(o[0] - t[0], o[1] - t[1]) <= maximum)
    )
    assert got == expected
    for node, building, line in zip(out["nodeID"], out["buildingID"], out["geometry"], strict=True):
        assert line.coords[0] == tuple(map(float, observers[node]))
        assert line.coords[-1] == tuple(map(float, targets[building]))
