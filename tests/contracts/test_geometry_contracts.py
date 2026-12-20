"""Contracts of the geometry and angle helpers, as properties over random lines.

- ``angle_line_geometries``: in [0, pi] (or [0, 180] degrees, the same angle); the same whichever
  line comes first, whichever way each runs, and after a rotation or a shift of both; for
  straight segments ``vectors`` and ``deflection`` add up to 180 degrees and ``angular_change`` is
  ``deflection``; on lines with bends ``angular_change`` looks only at the segments at the shared
  end. Lines without a shared end raise ``AngleError``.
- ``center_line``: of a line and itself, that line; of a line and a shifted copy, the line shifted
  half way; the same whatever the copies' vertex counts and directions; its ends are the means of
  the ends; 3D only when every line is.
- ``split_line_at_points``: one piece more than the distinct points inside the line, the
  pieces in order along it, end to end, none of zero length, their lengths adding up to the line's.
- ``fix_multilinestrings``: only LineStrings left, every row's length and attributes kept.
- ``multipolygons_to_polygons``: only Polygons left, the area kept, IDs kept unless a row was
  split (then unique).
- None modifies its input.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon

import cityImage as ci
from cityImage.angles import _round_coord
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

MODES = ("vectors", "deflection", "angular_change")
coordinate = st.floats(-1000, 1000, allow_nan=False).map(lambda v: round(v, 3))


@st.composite
def polylines(draw, min_points=2, max_points=6, start=None, z=None):
    """A line of 2..6 vertices, no two consecutive ones closer than 1 m."""
    n = draw(st.integers(min_points, max_points))
    points = [start] if start is not None else [(draw(coordinate), draw(coordinate))]
    while len(points) < n:
        # a step of 1..300 m in any direction, so the smallest example is a valid line too
        step, heading = draw(st.floats(1.0, 300.0)), draw(st.floats(0, 2 * math.pi))
        x, y = points[-1]
        points.append(
            (round(x + step * math.cos(heading), 3), round(y + step * math.sin(heading), 3))
        )
    assume(all(math.dist(p, q) >= 0.999 for p, q in zip(points[:-1], points[1:], strict=True)))
    if z is None:
        z = draw(st.booleans())
    if z:
        points = [(x, y, round(0.01 * x - 0.02 * y, 3)) for x, y in points]
    return LineString(points)


@st.composite
def joined_lines(draw, max_points=6):
    """Two lines sharing one end (and only one), each run either way."""
    shared = (draw(coordinate), draw(coordinate))
    a = draw(polylines(start=shared, max_points=max_points, z=False))
    b = draw(polylines(start=shared, max_points=max_points, z=False))
    assume(a.coords[-1] != b.coords[-1])
    if draw(st.booleans()):
        a = LineString(a.coords[::-1])
    if draw(st.booleans()):
        b = LineString(b.coords[::-1])
    return a, b


def _reversed(line):
    return LineString(line.coords[::-1])


def _first_segment_from(line, shared):
    """The segment of ``line`` at its end ``shared``, as a line from there."""
    coords = list(line.coords)
    if coords[-1][:2] == shared:
        coords = coords[::-1]
    return LineString(coords[:2])


def _shared_end(a, b):
    ends = {a.coords[0][:2], a.coords[-1][:2]}
    return next(end for end in (b.coords[0][:2], b.coords[-1][:2]) if end in ends)


# --- angles ---------------------------------------------------------------------------------


@given(lines=joined_lines(), mode=st.sampled_from(MODES))
def test_angle_range_and_units(lines, mode):
    a, b = lines
    radians = ci.angles.angle_line_geometries(a, b, degree=False, calculation_type=mode)
    degrees = ci.angles.angle_line_geometries(a, b, degree=True, calculation_type=mode)
    assert 0.0 <= radians <= math.pi
    assert 0.0 <= degrees <= 180.0
    assert math.isclose(math.degrees(radians), degrees, abs_tol=1e-9)


@given(
    lines=joined_lines(), mode=st.sampled_from(MODES), flip_a=st.booleans(), flip_b=st.booleans()
)
def test_angle_is_symmetric_and_does_not_depend_on_direction(lines, mode, flip_a, flip_b):
    a, b = lines
    reference = ci.angles.angle_line_geometries(a, b, degree=True, calculation_type=mode)
    a2 = _reversed(a) if flip_a else a
    b2 = _reversed(b) if flip_b else b
    assert math.isclose(
        ci.angles.angle_line_geometries(b2, a2, degree=True, calculation_type=mode),
        reference,
        abs_tol=1e-7,
    )


@given(
    lines=joined_lines(),
    mode=st.sampled_from(MODES),
    rotation=st.floats(0, 360),
    dx=st.integers(-5000, 5000),
    dy=st.integers(-5000, 5000),
)
def test_angle_does_not_change_with_a_rotation_or_a_shift(lines, mode, rotation, dx, dy):
    a, b = lines
    reference = ci.angles.angle_line_geometries(a, b, degree=True, calculation_type=mode)
    origin = Point(_shared_end(a, b))
    # moved as one, so the shared end stays exactly shared
    both = affinity.translate(
        affinity.rotate(MultiLineString([a, b]), rotation, origin=origin), dx, dy
    )
    a2, b2 = both.geoms
    assume(_shared_end_exact(a2, b2))
    moved = ci.angles.angle_line_geometries(a2, b2, degree=True, calculation_type=mode)
    assert math.isclose(moved, reference, abs_tol=1e-6)


def _shared_end_exact(a, b):
    return bool({a.coords[0], a.coords[-1]} & {b.coords[0], b.coords[-1]})


@given(lines=joined_lines(max_points=2))
def test_angle_modes_agree_on_straight_segments(lines):
    a, b = lines
    vectors = ci.angles.angle_line_geometries(a, b, degree=True, calculation_type="vectors")
    deflection = ci.angles.angle_line_geometries(a, b, degree=True, calculation_type="deflection")
    change = ci.angles.angle_line_geometries(a, b, degree=True, calculation_type="angular_change")
    assert math.isclose(vectors + deflection, 180.0, abs_tol=1e-7)
    assert math.isclose(change, deflection, abs_tol=1e-7)


@given(lines=joined_lines())
def test_angular_change_looks_at_the_segments_at_the_shared_end(lines):
    a, b = lines
    shared = _shared_end(a, b)
    local = [_first_segment_from(a, shared), _first_segment_from(b, shared)]
    expected = 180.0 - ci.angles.angle_line_geometries(
        *local, degree=True, calculation_type="vectors"
    )
    got = ci.angles.angle_line_geometries(a, b, degree=True, calculation_type="angular_change")
    assert math.isclose(got, expected, abs_tol=1e-7)


@given(a=polylines(z=False), b=polylines(z=False), mode=st.sampled_from(MODES))
def test_angle_of_lines_without_a_shared_end_raises(a, b, mode):
    assume(not ({a.coords[0], a.coords[-1]} & {b.coords[0], b.coords[-1]}))
    with pytest.raises(ci.angles.AngleError):
        ci.angles.angle_line_geometries(a, b, calculation_type=mode)


def test_angle_refuses_other_input():
    a, b = LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])
    with pytest.raises(TypeError):
        ci.angles.angle_line_geometries(Point(0, 0), b)
    with pytest.raises(ValueError):
        ci.angles.angle_line_geometries(a, b, calculation_type="bearing")


@given(
    x=coordinate,
    y=coordinate,
    distance=st.floats(0, 1000),
    angle=st.floats(-720, 720),
)
def test_get_coord_angle_is_at_the_distance_and_bearing(x, y, distance, angle):
    px, py = ci.angles._get_coord_angle((x, y), distance, angle)
    assert math.isclose(math.dist((x, y), (px, py)), distance, abs_tol=1e-6)
    if distance > 1:
        bearing = math.degrees(math.atan2(px - x, py - y)) % 360  # from the y-axis, clockwise
        delta = (bearing - angle % 360 + 180) % 360 - 180
        assert abs(delta) < 1e-6


# --- center_line ----------------------------------------------------------------------------


def _hausdorff(a, b):
    return LineString([c[:2] for c in a.coords]).hausdorff_distance(
        LineString([c[:2] for c in b.coords])
    )


@given(line=polylines())
def test_center_line_of_a_line_and_itself_is_the_line(line):
    center = ci.center_line([line, line])
    assert _hausdorff(center, line) < 1e-6
    assert center.coords[0][:2] == pytest.approx(line.coords[0][:2])
    assert center.has_z == line.has_z


@given(line=polylines(), dx=st.floats(-3, 3), dy=st.floats(-3, 3), flip=st.booleans())
def test_center_line_of_a_shifted_copy_is_half_way(line, dx, dy, flip):
    assume(line.length > 20)
    copy = affinity.translate(line, dx, dy)
    center = ci.center_line([line, _reversed(copy) if flip else copy])
    expected = affinity.translate(line, dx / 2, dy / 2)
    assert _hausdorff(center, expected) < 1e-6
    assert center.coords[0][:2] == pytest.approx(expected.coords[0][:2], abs=1e-6)


@given(line=polylines(), cuts=st.lists(st.floats(0.05, 0.95), min_size=1, max_size=4))
def test_center_line_does_not_depend_on_the_vertex_count(line, cuts):
    """A copy with extra vertices on its own segments is the same line."""
    denser = ci.split_line_at_points(
        line, [line.interpolate(f, normalized=True) for f in cuts], z=None
    )
    denser = LineString([c for k, piece in enumerate(denser) for c in piece.coords[k > 0 :]])
    assert _hausdorff(ci.center_line([line, denser]), line) < 1e-6


@given(
    lines=st.lists(polylines(z=True), min_size=2, max_size=4),
    offsets=st.lists(
        st.tuples(st.floats(-1, 1), st.floats(-1, 1), st.floats(-5, 5)), min_size=3, max_size=3
    ),
)
def test_center_line_ends_are_the_means_of_the_ends(lines, offsets):
    # All from the first line's start and ending within a third of its start-end distance from
    # its end, so nearer that end than the start: none is reversed against the first.
    start, end = lines[0].coords[0], lines[0].coords[-1]
    reach = math.dist(start[:2], end[:2])
    assume(reach > 1)
    scale = reach / 3 / math.sqrt(2) * 0.99
    lines = [lines[0]] + [
        LineString(
            [start]
            + list(line.coords[1:-1])
            + [(end[0] + dx * scale, end[1] + dy * scale, end[2] + dz)]
        )
        for line, (dx, dy, dz) in zip(lines[1:], offsets, strict=False)
    ]
    center = ci.center_line(lines)
    ends = np.array([line.coords[-1] for line in lines])
    assert center.coords[0] == pytest.approx(start)
    assert center.coords[-1] == pytest.approx(tuple(ends.mean(axis=0)))
    assert center.has_z


def test_center_line_is_2d_unless_every_line_is_3d_and_needs_two_lines():
    flat = LineString([(0, 0), (10, 0)])
    high = LineString([(0, 1, 5), (10, 1, 5)])
    assert not ci.center_line([flat, high]).has_z
    with pytest.raises(ValueError):
        ci.center_line([flat])


# --- split_line_at_points ---------------------------------------------------------------


@given(
    line=polylines(z=False),
    fractions=st.lists(st.floats(0, 1), min_size=1, max_size=5),
    at_vertices=st.booleans(),
)
def test_split_line_at_points(line, fractions, at_vertices):
    if at_vertices:
        points = [Point(c) for c in line.coords]  # every vertex, ends included
    else:
        points = [line.interpolate(f, normalized=True) for f in fractions]
        points += points[:1]  # a point given twice
    pieces = ci.split_line_at_points(line, points, z=None)
    assert all(isinstance(p, LineString) for p in pieces)
    assert all(p.length > 0 for p in pieces), "a piece of zero length"
    assert sum(p.length for p in pieces) == pytest.approx(line.length, rel=1e-9)
    assert pieces[0].coords[0] == pytest.approx(line.coords[0])
    assert pieces[-1].coords[-1] == pytest.approx(line.coords[-1])
    for before, after in zip(pieces[:-1], pieces[1:], strict=True):
        assert before.coords[-1] == pytest.approx(after.coords[0])
    # one point as the network builders see it: rounded to 1e-10
    ends = {_round_coord(line.coords[0]), _round_coord(line.coords[-1])}
    inside = {_round_coord(p.coords[0]) for p in points} - ends
    assert len(pieces) == len(inside) + 1


@given(line=polylines(z=True), fraction=st.floats(0.1, 0.9))
def test_split_line_z_argument(line, fraction):
    point = line.interpolate(fraction, normalized=True)
    kept = ci.split_line_at_points(line, [point], z=None)
    assert all(p.has_z == line.has_z for p in kept)
    flat = ci.split_line_at_points(line, [point], z=7.0)
    assert all(c[2] == 7.0 for p in flat for c in p.coords)


# --- multipart geometries -------------------------------------------------------------------


def _multipart_lines():
    geometries = [
        LineString([(0, 0), (10, 0)]),
        MultiLineString([[(0, 10), (10, 10)], [(10, 10), (20, 15)]]),  # merges into one line
        MultiLineString([[(0, 20), (10, 20)], [(30, 20), (40, 25)]]),  # two pieces apart
        MultiLineString([[(0, 30), (5, 30)]]),  # a single part
        LineString([(0, 40, 1), (10, 40, 2)]),
    ]
    return gpd.GeoDataFrame(
        {"name": list("abcde"), "lanes": [1, 2, 3, 4, 5]}, geometry=geometries, crs=cat.CRS
    )


def test_fix_multiparts_linestring_gdf():
    gdf = _multipart_lines()
    copies = inv.snapshot(gdf)
    out = ci.fix_multilinestrings(gdf)
    inv.assert_unchanged([gdf], copies)
    assert out.crs == gdf.crs
    assert (out.geometry.geom_type == "LineString").all()
    for name, lanes, geometry in zip(gdf["name"], gdf["lanes"], gdf.geometry, strict=True):
        rows = out[out["name"] == name]
        assert len(rows), f"row {name} was lost"
        assert (rows["lanes"] == lanes).all()
        assert rows.geometry.length.sum() == pytest.approx(geometry.length)
    assert len(out[out["name"] == "c"]) == 2 and len(out[out["name"] == "b"]) == 1


def test_fix_multiparts_linestring_gdf_without_multiparts_keeps_the_frame():
    _, edges = cat.network_in("grid", "sparse_ids")
    out = ci.fix_multilinestrings(edges)
    assert out.index.equals(edges.index) and out.geometry.equals(edges.geometry)
    assert out is not edges


def _multipolygons(ids):
    square = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    geometries = [
        square,
        MultiPolygon([affinity.translate(square, 20, 0)]),  # one part
        MultiPolygon([affinity.translate(square, 40, 0), affinity.translate(square, 60, 0)]),
        Polygon(square.exterior, [[(2, 2), (4, 2), (4, 4), (2, 4)]]),  # with a hole
    ]
    return gpd.GeoDataFrame(
        {"buildingID": ids, "height": [5.0, 6.0, 7.0, 8.0]}, geometry=geometries
    )


@pytest.mark.parametrize("split", [False, True])
def test_gdf_multipolygon_to_polygon(split):
    gdf = _multipolygons([70, 71, 72, 73])
    if not split:
        gdf = gdf.drop(index=2)
    copies = inv.snapshot(gdf)
    out = ci.multipolygons_to_polygons(gdf)
    inv.assert_unchanged([gdf], copies)
    assert (out.geometry.geom_type == "Polygon").all()
    assert out.geometry.area.sum() == pytest.approx(gdf.geometry.area.sum())
    assert np.allclose(out["area"], out.geometry.area)
    assert out["buildingID"].is_unique
    if split:
        assert len(out) == len(gdf) + 1
    else:
        assert list(out["buildingID"]) == list(gdf["buildingID"])
        assert list(out["height"]) == list(gdf["height"])
