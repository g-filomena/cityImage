"""Contracts of the barriers.

Assignment (PedSimCity's: private bodies, their public names deprecated until 4.0), checked
pair by pair against plain shapely on a scene of hard barriers laid over the
catalogue's networks:

- ``_assign_structuring_barriers``: ``sep_barr`` is true exactly for the streets that cross a
  structuring barrier (any but a park): a barrier ID
  crosses a street when one of its rows intersects it and none only touches it.
- ``_barriers_along_edges`` / ``_barriers_along_one``: a barrier is along a street when it comes within
  ``offset`` of it without touching or crossing it (any row of its ID), and the straight line from
  the street's midpoint to the barrier's nearest point crosses no other street near this one;
  each ID is listed once. ``_barriers_along_one`` is ``_barriers_along_edges`` for one street.
- ``_along_water``: ``bridge`` is true for a street crossing water; ``a_rivers`` is the water
  along it within 200 m, never the water it crosses.
- ``_along_within_parks``: ``w_parks`` lists the parks whose area (the polygon of each park's own
  outline, its inner rings holes) a street enters, and not those it only touches.
- None depends on the order or index of streets and barriers, none modifies its input, and an
  empty network gives an empty answer.

Extraction from OSM features (``*_from_osm_features``), on synthetic longitude/latitude frames:
tunnels and the values the extractors do not keep are left out, the output is projected, line
features only, an empty input gives an empty frame with the columns, ``barrierID`` is 0..n-1, and
the result does not depend on the input's row order. The combined layer, from the features the
barrier queries fetch (``barrier_osm_feature_tags``), holds no park; the park barriers
(deprecated, PedSimCity's) are checked through their private body. The water barriers are the shore of one
water area: a river with its surface mapped is a barrier along its banks, one mapped as a line
only is water 10 m wide, its sides the shore wherever it runs on land; small islands are water and
small lakes no barrier; a lock is a canal like any other; with the download area, the sea is on
the coastline's right, and a mouth, a gap under 50 m (a dam) and the area's edge are no shore; a
coastline
stopping within it tells no sea and is the shore. With the download
area every barrier stops at its edge (``test_osm_contracts``). In the combined layer a road or a
railway is a barrier on land only, not over the water area (a bridge across a river).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon, box
from shapely.ops import nearest_points

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

pytestmark = pytest.mark.timeout(300)
LAYOUTS = list(cat.LAYOUTS)
SHAPES = ("clean_grid", "grid", "crescent", "loop_street", "three_d", "unnoded_crossing")
STRUCTURING = ("water", "railway", "road", "secondary_road")


# --- the scene ------------------------------------------------------------------------------


def _ring(x0, y0, x1, y1):
    return LineString([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])


def barrier_scene() -> gpd.GeoDataFrame:
    """Barriers over the catalogue's grids (junctions 100 m apart, from the origin).

    IDs are neither 0..n-1 nor in row order; ID 20 has two rows, one crossing the street
    x = 100 between y = 0 and 100, the other only touching it.
    """
    rows = [
        (10, "water", LineString([(150, -50), (150, 350)])),  # crosses the streets it meets
        (11, "water", LineString([(-50, -30), (350, -30)])),  # a coastline 30 m south of the grid
        (3, "railway", _ring(210, 210, 290, 290)),  # inside a block, 10 m from its streets
        (7, "road", LineString([(120, -80), (120, 0)])),  # ends on a street: touches only
        (20, "road", LineString([(60, 50), (140, 50)])),
        (20, "road", LineString([(100, 80), (60, 80)])),
        (30, "secondary_road", LineString([(-50, 150), (50, 150)])),
        (41, "park", _ring(90, 190, 210, 210)),  # around the street y = 200, x 100..200
        # a park astride the street x = 0, with an enclave (a hole of its outline) ...
        (50, "park", MultiLineString([_ring(-80, 120, 80, 280), _ring(-40, 160, 40, 240)])),
        (51, "park", _ring(-20, 250, 20, 270)),  # ... and a park within it, not a hole of it
        (40, "water", MultiLineString([[(330, 50), (330, 250)], [(500, 0), (500, 10)]])),
    ]
    ids, kinds, geometries = zip(*rows, strict=True)
    return gpd.GeoDataFrame(
        {"barrierID": list(ids), "barrier_type": list(kinds)},
        geometry=list(geometries),
        crs=cat.CRS,
    )


def _barriers_id_index(barriers):
    barriers = barriers.set_index("barrierID", drop=False)
    barriers.index.name = None
    return barriers


def _barriers_shuffled(barriers):
    rng = np.random.default_rng(11)
    return barriers.iloc[rng.permutation(len(barriers))]


BARRIER_LAYOUTS = {
    "range_index": lambda b: b.reset_index(drop=True),
    "id_index": _barriers_id_index,
    "shuffled": _barriers_shuffled,
    "reversed": lambda b: b.iloc[::-1].reset_index(drop=True),
}


def _scene(shape, layout, barrier_layout="range_index"):
    nodes, edges = cat.network_in(shape, layout)
    return nodes, edges, BARRIER_LAYOUTS[barrier_layout](barrier_scene())


# --- oracles --------------------------------------------------------------------------------


def _crossing_ids(line, barriers) -> set[int]:
    """IDs with a row intersecting ``line`` and no row only touching it."""
    intersecting, touching = set(), set()
    for barrier_id, geometry in zip(barriers["barrierID"], barriers.geometry, strict=True):
        if line.intersects(geometry):
            intersecting.add(int(barrier_id))
            if line.touches(geometry):
                touching.add(int(barrier_id))
    return intersecting - touching


def _along_ids(position, edges, barriers, offset) -> tuple[set[int], set[int]]:
    """IDs along the street at ``position``, and those too near ``offset`` to call (the buffer is
    a polygon, so a barrier a hair inside the offset may fall outside it)."""
    lines = list(edges.geometry)
    line = lines[position]
    buffer_bounds = line.buffer(offset).bounds
    midpoint = shapely.force_2d(line.interpolate(0.5, normalized=True))
    meeting = {
        int(barrier_id)
        for barrier_id, geometry in zip(barriers["barrierID"], barriers.geometry, strict=True)
        if line.intersects(geometry)
    }
    along, unsure = set(), set()
    for barrier_id, geometry in zip(barriers["barrierID"], barriers.geometry, strict=True):
        distance = line.distance(geometry)
        if distance > offset or int(barrier_id) in meeting:
            continue
        sight = LineString([midpoint, nearest_points(midpoint, geometry)[1]])
        blocked = any(
            other.intersects(sight) and box(*other.bounds).intersects(box(*buffer_bounds))
            for k, other in enumerate(lines)
            if k != position
        )
        if blocked:
            continue
        if distance >= offset * (1 - 2e-3):
            unsure.add(int(barrier_id))
        else:
            along.add(int(barrier_id))
    return along, unsure


def _assert_along(got, edges, barriers, offset):
    for position, ids in enumerate(got):
        assert all(isinstance(i, int) for i in ids), "barrier IDs are not Python ints"
        assert len(ids) == len(set(ids)), f"a barrier is listed twice: {ids}"
        along, unsure = _along_ids(position, edges, barriers, offset)
        edge_id = edges["edgeID"].iloc[position]
        assert along <= set(ids) <= along | unsure, (
            f"edge {edge_id}: got {sorted(ids)}, expected {sorted(along)} (+ maybe {sorted(unsure)})"
        )


def _by_edge_id(edges, column):
    return {
        int(edge_id): value for edge_id, value in zip(edges["edgeID"], edges[column], strict=True)
    }


# --- assignment -----------------------------------------------------------------------------


@pytest.mark.parametrize("barrier_layout", list(BARRIER_LAYOUTS))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_assign_structuring_barriers(shape, layout, barrier_layout):
    _, edges, barriers = _scene(shape, layout, barrier_layout)
    copies = inv.snapshot(edges, barriers)
    out = ci.barriers._assign_structuring_barriers(edges, barriers)
    inv.assert_unchanged([edges, barriers], copies)
    assert out.index.equals(edges.index) and list(out["edgeID"]) == list(edges["edgeID"])
    assert out["sep_barr"].dtype == bool
    structuring = barriers[barriers["barrier_type"].isin(STRUCTURING)]
    pd.testing.assert_frame_equal(ci.structuring_barriers(barriers), structuring)
    for edge_id, line, flag in zip(out["edgeID"], out.geometry, out["sep_barr"], strict=True):
        assert flag == bool(_crossing_ids(line, structuring)), f"edge {edge_id}"


def test_assign_structuring_barriers_counts_a_crossing_once_an_id_only_touches():
    """The scene's ID 20 crosses x = 100 with one row and touches it with the other: no crossing;
    a street crossed by the river is, and so is one crossed by a secondary road."""
    nodes, edges = cat.network_in("clean_grid", "id_index")
    out = ci.barriers._assign_structuring_barriers(edges, barrier_scene())
    flags = {
        tuple(sorted(c[:2] for c in (line.coords[0], line.coords[-1]))): flag
        for line, flag in zip(out.geometry, out["sep_barr"], strict=True)
    }
    assert not flags[((100.0, 0.0), (100.0, 100.0))]
    assert flags[((100.0, 100.0), (200.0, 100.0))]  # the river at x = 150
    assert flags[((0.0, 100.0), (0.0, 200.0))]  # the secondary road at y = 150


@pytest.mark.parametrize("offset", [25, 100])
@pytest.mark.parametrize("barrier_layout", list(BARRIER_LAYOUTS))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_barriers_along_edges(shape, layout, barrier_layout, offset):
    _, edges, barriers = _scene(shape, layout, barrier_layout)
    copies = inv.snapshot(edges, barriers)
    out = ci.barriers._barriers_along_edges(edges, barriers, offset=offset)
    inv.assert_unchanged([edges, barriers], copies)
    assert isinstance(out, pd.Series) and out.index.equals(edges.index)
    _assert_along(list(out), edges, barriers, offset)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", ("clean_grid", "crescent"))
def test_barriers_along_is_barriers_along_edges_for_one_street(shape, layout):
    _, edges, barriers = _scene(shape, layout, "shuffled")
    whole = ci.barriers._barriers_along_edges(edges, barriers, offset=100)
    for index in edges.index:
        assert (
            ci.barriers._barriers_along_one(index, edges, barriers, offset=100) == whole.loc[index]
        )


@pytest.mark.parametrize("barrier_layout", list(BARRIER_LAYOUTS))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_along_water(shape, layout, barrier_layout):
    _, edges, barriers = _scene(shape, layout, barrier_layout)
    copies = inv.snapshot(edges, barriers)
    out = ci.barriers._along_water(edges, barriers)
    inv.assert_unchanged([edges, barriers], copies)
    assert sorted(out["edgeID"]) == sorted(edges["edgeID"])
    inv.assert_index_convention(out, "edgeID", always_ids=True)
    water = barriers[barriers["barrier_type"] == "water"]
    # the oracle's positions are those of the output's rows
    out_edges = out[["edgeID", "geometry"]]
    for position, (edge_id, line, bridge, rivers) in enumerate(
        zip(out["edgeID"], out.geometry, out["bridge"], out["a_rivers"], strict=True)
    ):
        crossed = _crossing_ids(line, water)
        assert bridge == bool(crossed), f"edge {edge_id}"
        assert not crossed & set(rivers), f"edge {edge_id}: the water it crosses is along it"
        along, unsure = _along_ids(position, out_edges, water, 200)
        assert along <= set(rivers) <= along | unsure, f"edge {edge_id}: {rivers}"
        assert len(rivers) == len(set(rivers))


@pytest.mark.parametrize("barrier_layout", list(BARRIER_LAYOUTS))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_along_within_parks(shape, layout, barrier_layout):
    _, edges, barriers = _scene(shape, layout, barrier_layout)
    copies = inv.snapshot(edges, barriers)
    out = ci.barriers._along_within_parks(edges, barriers)
    inv.assert_unchanged([edges, barriers], copies)
    assert out.index.equals(edges.index) and list(out["edgeID"]) == list(edges["edgeID"])
    parks = _park_areas_oracle(barriers)
    for edge_id, line, ids in zip(out["edgeID"], out.geometry, out["w_parks"], strict=True):
        assert set(ids) == _crossing_ids(line, parks), f"edge {edge_id}: {ids}"


def _park_areas_oracle(barriers):
    """Each park filled from its own outline (one row per park, as in the scene): its largest
    ring, less its other rings. Another park is never a hole."""
    parks = barriers[barriers["barrier_type"] == "park"]
    areas = {}
    for barrier_id, outline in zip(parks["barrierID"], parks.geometry, strict=True):
        rings = sorted(
            (Polygon(ring.coords) for ring in shapely.get_parts(outline)),
            key=lambda ring: ring.area,
            reverse=True,
        )
        areas[int(barrier_id)] = shapely.difference(rings[0], shapely.union_all(rings[1:]))
    return gpd.GeoDataFrame(
        {"barrierID": list(areas)}, geometry=list(areas.values()), crs=barriers.crs
    )


def test_along_within_parks_flags_a_street_inside_a_park_and_not_one_in_its_hole():
    """A street in a park within another is in both; one in the enclave of a park, in neither."""
    _, edges, barriers = _scene("clean_grid", "id_index")
    streets = gpd.GeoDataFrame(
        {"edgeID": [1, 2, 3, 4, 5]},
        geometry=[
            LineString([(100, 200), (200, 200)]),  # inside park 41
            LineString([(-20, 180), (20, 220)]),  # in the enclave of park 50
            LineString([(0, 130), (0, 200)]),  # from park 50 into its enclave
            LineString([(-40, 160), (40, 160)]),  # along the enclave's edge
            LineString([(0, 245), (0, 265)]),  # into park 51, within park 50
        ],
        crs=cat.CRS,
    )
    out = ci.barriers._along_within_parks(streets, barriers)
    assert [sorted(ids) for ids in out["w_parks"]] == [[41], [], [50], [], [50, 51]]


@pytest.mark.parametrize(
    "function, column",
    [
        (ci.barriers._assign_structuring_barriers, "sep_barr"),
        (lambda e, b: e.assign(along=ci.barriers._barriers_along_edges(e, b, offset=100)), "along"),
        (ci.barriers._along_water, "bridge"),
        (ci.barriers._along_water, "a_rivers"),
        (ci.barriers._along_within_parks, "w_parks"),
    ],
    ids=["sep_barr", "along", "bridge", "a_rivers", "w_parks"],
)
@pytest.mark.parametrize("shape", SHAPES)
def test_assignment_does_not_depend_on_the_layout(shape, function, column):
    """Per street (by geometry), the same answer whatever the order and index of both inputs;
    lists of IDs compared as sets (they follow the barriers' order)."""

    def answer(edges, barriers):
        out = function(edges, barriers)
        return {
            line.wkb: frozenset(value) if isinstance(value, list) else value
            for line, value in zip(out.geometry, out[column], strict=True)
        }

    reference = None
    for layout in LAYOUTS:
        for barrier_layout in BARRIER_LAYOUTS:
            _, edges, barriers = _scene(shape, layout, barrier_layout)
            got = answer(edges, barriers)
            if reference is None:
                reference = got
            assert got == reference, f"{layout} / {barrier_layout} give another answer"


def test_assignment_on_an_empty_network_or_without_barriers():
    _, edges = cat.empty_network()
    barriers = barrier_scene()
    assert ci.barriers._assign_structuring_barriers(edges, barriers)["sep_barr"].tolist() == []
    assert ci.barriers._barriers_along_edges(edges, barriers).tolist() == []
    out = ci.barriers._along_water(edges, barriers)
    assert out["bridge"].tolist() == [] and out["a_rivers"].tolist() == []
    assert ci.barriers._along_within_parks(edges, barriers)["w_parks"].tolist() == []

    _, edges = cat.network_in("clean_grid", "id_index")
    none = barrier_scene().iloc[:0]
    assert not ci.barriers._assign_structuring_barriers(edges, none)["sep_barr"].any()
    assert all(ids == [] for ids in ci.barriers._barriers_along_edges(edges, none))
    out = ci.barriers._along_water(edges, none)
    assert not out["bridge"].any() and all(ids == [] for ids in out["a_rivers"])
    assert all(ids == [] for ids in ci.barriers._along_within_parks(edges, none)["w_parks"])


# --- extraction from OSM features -----------------------------------------------------------

LON, LAT = 7.68, 45.07  # Turin: UTM zone 32N
M = 1 / 111_000  # about a metre, in degrees of latitude


def _ll(x, y):
    """Metres east/north of the origin, as longitude/latitude."""
    return (LON + x * M / np.cos(np.radians(LAT)), LAT + y * M)


def _line(*points):
    return LineString([_ll(x, y) for x, y in points])


def _polygon(x0, y0, x1, y1):
    return Polygon([_ll(x0, y0), _ll(x1, y0), _ll(x1, y1), _ll(x0, y1)])


def _osm(rows, columns):
    data = {column: [row[k] for row in rows] for k, column in enumerate(columns)}
    geometry = data.pop("geometry")
    return gpd.GeoDataFrame(data, geometry=geometry, crs="EPSG:4326")


def osm_roads():
    return _osm(
        [
            ("motorway", None, _line((0, 0), (2000, 0))),
            ("trunk", "no", _line((0, 500), (2000, 500))),
            ("primary", np.nan, _line((0, 1000), (2000, 1000))),
            ("secondary", None, _line((0, 1500), (2000, 1500))),
            ("residential", None, _line((0, 1800), (2000, 1800))),
            ("motorway", "yes", _line((0, 3000), (2000, 3000))),  # a tunnel
        ],
        ["highway", "tunnel", "geometry"],
    )


def osm_waterways():
    return _osm(
        [
            ("river", _line((5000, 0), (5000, 2000))),
            ("canal", _line((5500, 0), (5500, 2000))),
            ("stream", _line((6000, 0), (6000, 2000))),
        ],
        ["waterway", "geometry"],
    )


def osm_water():
    return _osm(
        [
            (None, _polygon(7000, 0, 7300, 300)),  # a lake, 90 000 m2
            ("pond", _polygon(7500, 0, 7520, 20)),  # 400 m2: too small
            ("river", _polygon(8000, 0, 8300, 2000)),  # a river's surface: its banks are
        ],
        ["water", "geometry"],
    )


def osm_coastline():
    # drawn westward, as OSM draws it with the land on its left: the sea lies north of it
    return _osm([("coastline", _line((2000, 7000), (0, 7000)))], ["natural", "geometry"])


def osm_railways():
    return _osm(
        [
            ("rail", None, _line((0, 4000), (2000, 4000))),
            ("rail", "yes", _line((0, 4500), (2000, 4500))),  # a tunnel
            ("light_rail", None, _line((0, 5000), (2000, 5000))),
            ("tram", None, _line((0, 5500), (2000, 5500))),
            ("abandoned", None, _line((0, 6000), (2000, 6000))),
        ],
        ["railway", "tunnel", "geometry"],
    )


def osm_parks():
    return _osm(
        [
            ("park", _polygon(10000, 0, 10500, 500)),  # 250 000 m2
            ("park", _polygon(10515, 0, 11000, 500)),  # 15 m from the first: a park of its own
            ("park", _polygon(12000, 0, 12100, 100)),  # 10 000 m2: too small
            ("garden", _polygon(13000, 0, 13600, 600)),
        ],
        ["leisure", "geometry"],
    )


def _features():
    return {
        "roads_gdf": osm_roads(),
        "waterways_gdf": osm_waterways(),
        "water_gdf": osm_water(),
        "coastline_gdf": osm_coastline(),
        "railways_gdf": osm_railways(),
        "parks_gdf": osm_parks(),
    }


EXTRACTORS = {
    "road": lambda f, **kw: ci.barriers.road_barriers_from_osm_features(f["roads_gdf"], **kw),
    "water": lambda f, **kw: ci.barriers.water_barriers_from_osm_features(
        waterways_gdf=f["waterways_gdf"],
        water_gdf=f["water_gdf"],
        coastline_gdf=f["coastline_gdf"],
        **kw,
    ),
    "railway": lambda f, **kw: ci.barriers.railway_barriers_from_osm_features(
        f["railways_gdf"], **kw
    ),
    "park": lambda f, **kw: ci.barriers._park_barriers_from_osm_features(f["parks_gdf"], **kw),
    "all": lambda f, **kw: ci.barriers_from_osm_features(
        **{name: f[name] for name in ci.barriers.barrier_osm_feature_tags()}, **kw
    ),
}


def _assert_barrier_frame(out, crs=None):
    assert isinstance(out, gpd.GeoDataFrame) and "barrier_type" in out.columns
    if crs is None:
        assert out.crs is not None, "the barriers have no CRS"
    else:
        assert out.crs == crs
    inv.assert_in_metres(out)
    assert out.geometry.geom_type.isin(["LineString", "MultiLineString"]).all(), set(
        out.geometry.geom_type
    )
    assert not out.geometry.is_empty.any() and out.geometry.is_valid.all()
    if "barrierID" in out.columns:
        assert pd.api.types.is_integer_dtype(out["barrierID"])
        assert list(out["barrierID"]) == list(range(len(out)))


def _projected(gdf, crs):
    return gdf.to_crs(crs).geometry.union_all()


@pytest.mark.parametrize("kind", list(EXTRACTORS))
def test_extractors_on_osm_features(kind):
    features = _features()
    copies = inv.snapshot(*features.values())
    out = EXTRACTORS[kind](features)
    inv.assert_unchanged(list(features.values()), copies)
    _assert_barrier_frame(out)
    assert len(out), "nothing was extracted"
    if kind != "all":
        assert set(out["barrier_type"]) <= {kind, "secondary_road"}


def _near(out, geometry, crs, tolerance=1.0) -> bool:
    shape = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs(crs).iloc[0]
    return bool(len(out)) and out.geometry.distance(shape).min() < tolerance


@pytest.mark.parametrize("include_secondary", [False, True])
@pytest.mark.parametrize("include_primary", [False, True])
def test_road_barriers_keep_the_major_roads_and_no_tunnel(include_primary, include_secondary):
    roads = osm_roads()
    out = ci.barriers.road_barriers_from_osm_features(
        roads, include_primary=include_primary, include_secondary=include_secondary
    )
    _assert_barrier_frame(out)
    expected = {"motorway": True, "trunk": True, "primary": include_primary}
    expected |= {"secondary": include_secondary, "residential": False}
    for highway, tunnel, geometry in zip(
        roads["highway"], roads["tunnel"], roads.geometry, strict=True
    ):
        keep = expected[highway] and tunnel != "yes"
        assert _near(out, geometry, out.crs) == keep, f"{highway} (tunnel={tunnel})"
    kinds = set(out["barrier_type"])
    assert kinds == ({"road", "secondary_road"} if include_secondary else {"road"})


def _sides(x, y_from, y_to, half_width=5):
    """The two sides of water ``half_width`` m to either side of the meridian ``x``."""
    return [_line((x + d, y_from), (x + d, y_to)) for d in (-half_width, half_width)]


def test_water_barriers_keep_rivers_canals_and_lakes():
    """Rivers and canals mapped as lines are water 10 m wide, their sides the shore; mapped as a
    surface, their banks are (a line within the surface adds nothing, beyond it it is water 10 m
    wide again, as for the river leaving the surface here); lakes by their outline."""
    waterways, water = osm_waterways(), osm_water()
    axis = _osm([("river", _line((8150, 0), (8150, 2500)))], ["waterway", "geometry"])
    out = ci.barriers.water_barriers_from_osm_features(
        waterways_gdf=pd.concat([waterways, axis], ignore_index=True), water_gdf=water
    )
    _assert_barrier_frame(out)
    for value, x in zip(waterways["waterway"], (5000, 5500, 6000), strict=True):
        if value in ("river", "canal"):
            assert all(_near(out, side, out.crs) for side in _sides(x, 100, 1900)), value
            assert not _near(out, _line((x, 100), (x, 1900)), out.crs, tolerance=4.0), value
        else:
            assert not _near(out, _line((x, 0), (x, 2000)), out.crs, tolerance=10.0), value
    lake, pond, surface = water.geometry
    assert _near(out, lake.exterior, out.crs)
    assert not _near(out, pond.exterior, out.crs)
    assert _near(out, surface.exterior, out.crs)
    # within the surface (8000-8300 x 0-2000) the line adds no barrier, beyond it it is water
    assert not any(_near(out, side, out.crs) for side in _sides(8150, 100, 1900))
    assert all(_near(out, side, out.crs) for side in _sides(8150, 2100, 2400))


def _corners(x0, y0, x1, y1):
    return [_ll(x0, y0), _ll(x1, y0), _ll(x1, y1), _ll(x0, y1)]


def _along_parallel(y, x_from, x_to, step=250):
    """A line along the parallel ``y`` from ``x_from`` to ``x_to``, a vertex every ``step`` m, so
    that its projection follows the parallel (a straight line in longitude/latitude bends away
    from it by metres over kilometres)."""
    xs = np.linspace(x_from, x_to, int(abs(x_to - x_from) // step) + 1)
    return LineString([_ll(x, y) for x in xs])


def _dense_polygon(x0, y0, x1, y1):
    ring = [
        *_along_parallel(y0, x0, x1).coords,
        *_along_parallel(y1, x1, x0).coords,
    ]
    return Polygon(ring)


def test_small_islands_in_a_river_and_small_lakes_are_no_barriers():
    """An island under 1 ha in a river is part of it, a larger one has its shore; a lake, pond or
    lagoon of 5 ha or less is no barrier, a larger one is."""
    islet, island = _corners(10100, 200, 10150, 250), _corners(10200, 1000, 10400, 1200)
    river = Polygon(_corners(10000, 0, 10600, 2000), [islet, island])
    lagoon, lake = _polygon(12000, 0, 12200, 195), _polygon(12500, 0, 12800, 300)
    water = _osm([("river", river), ("lagoon", lagoon), (None, lake)], ["water", "geometry"])
    out = ci.barriers.water_barriers_from_osm_features(water_gdf=water)
    _assert_barrier_frame(out)
    assert not _near(out, LineString(islet + islet[:1]), out.crs)
    assert _near(out, LineString(island + island[:1]), out.crs)
    assert not _near(out, lagoon.exterior, out.crs)
    assert _near(out, lake.exterior, out.crs)


def test_a_lock_is_a_canal_like_any_other():
    """A lock (``lock=yes``) is a canal like any other, its ``lock`` and ``width`` not read:
    mapped as a line, it is water 10 m wide joining the waters at its ends, its sides the shore,
    its mouths no barrier."""
    water = _osm(
        [("river", _polygon(14000, 0, 14300, 1000)), ("river", _polygon(14000, 1300, 14300, 2300))],
        ["water", "geometry"],
    )
    waterways = _osm(
        [
            ("canal", "yes", "30", _line((14150, 1000), (14150, 1300))),
            ("canal", None, None, _line((16000, 0), (16000, 1000))),
        ],
        ["waterway", "lock", "width", "geometry"],
    )
    out = ci.barriers.water_barriers_from_osm_features(waterways_gdf=waterways, water_gdf=water)
    _assert_barrier_frame(out)
    for x, y_from, y_to in ((14150, 1050, 1250), (16000, 100, 900)):  # the lock, the other canal
        assert all(_near(out, side, out.crs) for side in _sides(x, y_from, y_to)), x
        assert not _near(out, _line((x, y_from), (x, y_to)), out.crs, tolerance=4.0), x
    for y in (1000, 1300):  # its mouths
        assert not _near(out, _line((14148, y), (14152, y)), out.crs), y
    assert _near(out, _line((14000, 1000), (14090, 1000)), out.crs)  # the banks beside it
    plain = ci.barriers.water_barriers_from_osm_features(
        waterways_gdf=waterways.drop(columns=["lock", "width"]), water_gdf=water
    )
    assert plain.geometry.union_all().symmetric_difference(out.geometry.union_all()).length < 1e-6


def test_the_sea_is_on_the_right_of_the_coastline_within_the_download_area():
    """With the area the features were downloaded over, the sea is the part of it on the
    coastline's right: the coastline is the shore where it meets land; its stretch across a
    river's mouth, a river's face 40 m short of the sea (at a dam), a river's line in the sea and
    the area's own edge are no barriers, and the water stops at that edge (a river's surface and
    line reaching beyond it). An island, its coastline a closed line round it, is land: its coastline
    is a shore."""
    area = _dense_polygon(18000, -1000, 24000, 3000)
    # drawn westward across the area, as OSM draws it with the land on its left: the sea is north;
    # the island's counterclockwise, the land within
    island = _line((18600, 2000), (19000, 2000), (19000, 2400), (18600, 2400), (18600, 2000))
    coastline = _osm(
        [("coastline", _along_parallel(1040, 26000, 16000)), ("coastline", island)],
        ["natural", "geometry"],
    )
    water = _osm(
        [
            ("river", _polygon(20000, 0, 20300, 1000)),
            ("river", _polygon(22000, -2000, 22300, 1040)),  # from beyond the area's edge
        ],
        ["water", "geometry"],
    )
    # from beyond the area's edge (y = -1000)
    waterways = _osm([("river", _line((20150, -1500), (20150, 1600)))], ["waterway", "geometry"])
    out = ci.barriers.water_barriers_from_osm_features(
        waterways_gdf=waterways, water_gdf=water, coastline_gdf=coastline, area=area
    )
    _assert_barrier_frame(out)
    across = [
        ((20050, 1000), (20250, 1000)),  # the river's face at the dam
        ((20050, 1040), (20250, 1040)),  # the coastline across the dam
        ((20150, 1200), (20150, 1500)),  # the river's line in the sea
        ((22050, 1040), (22250, 1040)),  # the mouth
    ]
    for line in across:
        assert not _near(out, _line(*line), out.crs), line
    assert not _near(out, _along_parallel(3000, 18500, 23500), out.crs)  # the area's edge
    within = gpd.GeoSeries([area], crs="EPSG:4326").to_crs(out.crs).iloc[0].buffer(1.0)
    assert out.geometry.within(within).all()
    along = [
        ((20000, 200), (20000, 800)),  # the banks
        ((22300, 200), (22300, 800)),
        ((20145, -400), (20145, -100)),  # the river's line on land: water 10 m wide
        ((20155, -400), (20155, -100)),
    ]
    for line in along:
        assert _near(out, _line(*line), out.crs), line
    for x_from, x_to in ((18200, 19800), (20500, 21800)):
        assert _near(out, _along_parallel(1040, x_from, x_to), out.crs), (x_from, x_to)
    for line in (((18700, 2000), (18900, 2000)), ((19000, 2100), (19000, 2300))):  # the island
        assert _near(out, _line(*line), out.crs), line


def test_without_the_download_area_the_coastline_is_the_shore_but_at_a_mouth():
    """Without the area the sea is not known: the coastline is a barrier where it meets land, but
    not across a river's mouth, and nor is the river's face along it."""
    coastline = _osm([("coastline", _along_parallel(1040, 26000, 16000))], ["natural", "geometry"])
    water = _osm([("river", _polygon(22000, 0, 22300, 1040))], ["water", "geometry"])
    out = ci.barriers.water_barriers_from_osm_features(water_gdf=water, coastline_gdf=coastline)
    _assert_barrier_frame(out)
    assert not _near(out, _line((22050, 1040), (22250, 1040)), out.crs)
    assert _near(out, _along_parallel(1040, 20500, 21800), out.crs)
    assert _near(out, _line((22000, 200), (22000, 800)), out.crs)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_coastline_stopping_within_the_download_area_tells_no_sea(reverse):
    """A coastline that stops within the download area (an error in OSM, the edge of an
    extract) cuts it into no faces of one side: whichever way it is drawn, no part of the area
    is sea and the coastline is the shore, as without the area; the area's edge is no shore."""
    area = _dense_polygon(18000, -1000, 24000, 3000)
    # from beyond the area's north edge to its middle, with a bend: its two sides differ a little
    points = [(21000, 3500), (21000, 1500), (20500, 1000)]
    coastline = _osm(
        [("coastline", _line(*(points[::-1] if reverse else points)))], ["natural", "geometry"]
    )
    out = ci.barriers.water_barriers_from_osm_features(coastline_gdf=coastline, area=area)
    _assert_barrier_frame(out)
    assert _near(out, _line((21000, 2800), (21000, 1600)), out.crs)
    assert _near(out, _line((20900, 1400), (20600, 1100)), out.crs)
    # the area's edge, but where the coastline comes in across it (x = 21000, y = 3000)
    for y, x_from, x_to in ((-1000, 18500, 23500), (3000, 18500, 20500), (3000, 21500, 23500)):
        assert not _near(out, _along_parallel(y, x_from, x_to), out.crs), (y, x_from)


def test_a_river_mapped_as_a_line_is_water_10_m_wide():
    """A river or a canal mapped as a line only is water 10 m wide: within a lake it is part of
    it, on land its two sides are the shore, however short its stretch (between two lakes, off
    one), and never the line itself."""
    water = _osm(
        [
            (None, _polygon(24000, 0, 24300, 300)),
            (None, _polygon(24000, 400, 24300, 700)),
            (None, _polygon(25000, 0, 25300, 300)),
            (None, _polygon(25000, 900, 25300, 1200)),
            (None, _polygon(26000, 0, 26300, 300)),
        ],
        ["water", "geometry"],
    )
    waterways = _osm(
        [
            ("canal", _line((24150, 150), (24150, 550))),  # 100 m between two lakes
            ("canal", _line((25150, 150), (25150, 1050))),  # 600 m between two lakes
            ("river", _line((26150, 150), (26150, 380))),  # 80 m off a lake
        ],
        ["waterway", "geometry"],
    )
    out = ci.barriers.water_barriers_from_osm_features(waterways_gdf=waterways, water_gdf=water)
    _assert_barrier_frame(out)
    for x, y_from, y_to in ((24150, 330, 370), (25150, 400, 800), (26150, 330, 370)):
        assert all(_near(out, side, out.crs) for side in _sides(x, y_from, y_to)), x
        assert not _near(out, _line((x, y_from), (x, y_to)), out.crs, tolerance=4.0), x
    assert not any(_near(out, side, out.crs) for side in _sides(25150, 50, 250))  # in a lake


def test_the_coastline_is_a_water_barrier():
    out = ci.barriers.water_barriers_from_osm_features(
        waterways_gdf=osm_waterways(), coastline_gdf=osm_coastline()
    )
    _assert_barrier_frame(out)
    assert _near(out, osm_coastline().geometry.iloc[0], out.crs)
    assert all(_near(out, side, out.crs) for side in _sides(5000, 100, 1900))  # the river
    assert set(out["barrier_type"]) == {"water"}


@pytest.mark.parametrize("keep_light_rail", [False, True])
def test_railway_barriers_keep_rail_and_no_tunnel(keep_light_rail):
    railways = osm_railways()
    out = ci.barriers.railway_barriers_from_osm_features(railways, keep_light_rail=keep_light_rail)
    _assert_barrier_frame(out)
    for value, tunnel, geometry in zip(
        railways["railway"], railways["tunnel"], railways.geometry, strict=True
    ):
        keep = tunnel != "yes" and (
            value == "rail" or (keep_light_rail and value in ("light_rail", "tram"))
        )
        # the outline runs 10 m off the line
        assert _near(out, geometry, out.crs, tolerance=12) == keep, f"{value} (tunnel={tunnel})"


def test_park_barriers_keep_each_large_park_apart():
    """Two parks 15 m apart are two barriers, each its park's outline; small parks and other
    leisure values are left out."""
    parks = osm_parks()
    out = ci.barriers._park_barriers_from_osm_features(parks)
    _assert_barrier_frame(out)
    assert len(out) == 2, "each park is a barrier of its own"
    projected = gpd.GeoSeries(list(parks.geometry[:2]), crs="EPSG:4326").to_crs(out.crs)
    for outline, park in zip(out.geometry, projected, strict=True):
        filled = Polygon(outline.coords)
        # the closing's arcs are polygons inscribed in circles: corners move in by millimetres
        assert filled.buffer(0.05).covers(park) and park.buffer(0.05).covers(filled)
    for geometry in parks.geometry[2:]:
        assert not _near(out, geometry.exterior, out.crs)


def test_park_barriers_keep_a_wide_hole_and_close_a_narrow_one():
    """An enclave 200 m across stays a hole, its ring a park barrier; a gap of 10 m closes."""
    outer = [_ll(x, y) for x, y in [(0, 0), (600, 0), (600, 600), (0, 600)]]
    wide = [_ll(x, y) for x, y in [(200, 200), (400, 200), (400, 400), (200, 400)]]
    narrow = [_ll(x, y) for x, y in [(50, 50), (60, 50), (60, 550), (50, 550)]]
    parks = _osm([("park", Polygon(outer, [wide, narrow]))], ["leisure", "geometry"])
    out = ci.barriers._park_barriers_from_osm_features(parks)
    _assert_barrier_frame(out)
    assert len(out) == 1, "one park: its outline, the enclave's ring included"
    shapes = gpd.GeoSeries([Polygon(wide).exterior, Polygon(narrow).exterior], crs="EPSG:4326")
    wide_ring, narrow_ring = shapes.to_crs(out.crs)
    assert out.geometry.distance(wide_ring).min() < 0.05
    assert out.geometry.distance(narrow_ring).min() > 1
    out["barrierID"] = range(len(out))
    street = gpd.GeoSeries([_line((280, 300), (320, 300))], crs="EPSG:4326").to_crs(out.crs)
    edges = gpd.GeoDataFrame({"edgeID": [0]}, geometry=street.to_numpy(), crs=out.crs)
    assert ci.barriers._along_within_parks(edges, out)["w_parks"].tolist() == [[]]


@pytest.mark.parametrize("kind", list(EXTRACTORS))
def test_extractors_on_empty_or_missing_input(kind):
    empty = {name: frame.iloc[:0] for name, frame in _features().items()}
    for features in (empty, dict.fromkeys(empty)):
        out = EXTRACTORS[kind](features, crs="EPSG:32632")
        assert out.empty and "barrier_type" in out.columns and out.crs == "EPSG:32632"
        if kind == "all":
            assert "barrierID" in out.columns


@pytest.mark.parametrize("kind", list(EXTRACTORS))
def test_extractors_take_the_crs_given(kind):
    out = EXTRACTORS[kind](_features(), crs="EPSG:3035")
    _assert_barrier_frame(out, crs="EPSG:3035")
    utm = EXTRACTORS[kind](_features())
    assert utm.crs == "EPSG:32632", "longitude/latitude near Turin is UTM zone 32N"


@pytest.mark.parametrize("kind", list(EXTRACTORS))
def test_extractors_do_not_depend_on_the_row_order(kind):
    def by_type(out):
        return {
            kind: out.loc[out["barrier_type"] == kind].geometry.union_all()
            for kind in set(out["barrier_type"])
        }

    reference = by_type(EXTRACTORS[kind](_features()))
    rng = np.random.default_rng(3)
    for _ in range(3):
        shuffled = {
            name: frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
            for name, frame in _features().items()
        }
        got = by_type(EXTRACTORS[kind](shuffled))
        assert set(got) == set(reference)
        for barrier_type, geometry in got.items():
            difference = geometry.symmetric_difference(reference[barrier_type])
            assert difference.length < 1e-6, f"{barrier_type} changes with the row order"


def test_combined_barriers_have_one_crs_and_every_kind():
    tags = ci.barriers.barrier_osm_feature_tags(include_secondary=True)
    features = _features()
    out = ci.barriers_from_osm_features(
        **{name: features[name] for name in tags}, include_secondary=True
    )
    _assert_barrier_frame(out)
    assert set(out["barrier_type"]) == {"road", "secondary_road", "water", "railway"}
    assert shapely.get_num_geometries(out.geometry.to_numpy()).min() >= 1


def test_roads_and_railways_are_barriers_on_land_only():
    """In the combined layer a road or a railway is no barrier over the water area (a bridge
    across a river: the edge there is the shore); on land, within the download area, it is one
    all along, a bridge over land (a viaduct) too. A way all over the water (a bridge mapped on
    its own) or all beyond the area leaves no row. ``bridge`` is not read."""
    area = _polygon(-2000, -1000, 2000, 2800)
    water = _osm([("river", _polygon(0, 0, 300, 2000))], ["water", "geometry"])
    roads = _osm(
        [
            ("motorway", None, "yes", _line((-1000, 1000), (1300, 1000))),  # across the river
            ("trunk", None, "yes", _line((-1000, 1500), (-200, 1500))),  # a viaduct on land
            ("motorway", None, "yes", _line((50, 1200), (250, 1200))),  # all over the river
            ("trunk", None, None, _line((-1000, 3000), (-200, 3000))),  # all beyond the area
            ("trunk", None, None, _line((1500, 2000), (2500, 2000))),  # across the area's edge
        ],
        ["highway", "tunnel", "bridge", "geometry"],
    )
    railways = _osm(
        [("rail", None, "yes", _line((-1000, 500), (1300, 500)))],
        ["railway", "tunnel", "bridge", "geometry"],
    )
    out = ci.barriers_from_osm_features(
        roads_gdf=roads, water_gdf=water, railways_gdf=railways, area=area
    )
    _assert_barrier_frame(out)  # no empty geometry
    river, within = _projected(water, out.crs), _projected(gpd.GeoSeries([area], crs=4326), out.crs)
    land = out[out["barrier_type"].isin(["road", "railway"])]
    assert set(land["barrier_type"]) == {"road", "railway"}
    assert land.geometry.intersection(river.buffer(-1.0)).length.sum() < 1e-6, "over the water"
    road = land[land["barrier_type"] == "road"]
    # on land within the area, every metre: the motorway either side of the river, the viaduct
    on_land = roads.to_crs(out.crs).geometry.intersection(within).difference(river)
    assert abs(road.length.sum() - on_land.length.sum()) < 0.1, (road.length.sum(), on_land)
    assert len(road) == (on_land.length > 0).sum(), "a row for each way with land in the area"
    for line in (((-900, 500), (-100, 500)), ((400, 500), (1200, 500))):
        assert _near(land[land["barrier_type"] == "railway"], _line(*line), out.crs, 11.0), line
    assert _near(out[out["barrier_type"] == "water"], _line((0, 200), (0, 800)), out.crs)
