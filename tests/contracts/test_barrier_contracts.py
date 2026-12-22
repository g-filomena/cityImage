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
the result does not depend on the input's row order.
"""

from __future__ import annotations

from collections import defaultdict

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
            ("river", _polygon(8000, 0, 8300, 2000)),  # a riverbank: the waterway is the barrier
        ],
        ["water", "geometry"],
    )


def osm_coastline():
    return _osm([("coastline", _line((0, 7000), (2000, 7000)))], ["natural", "geometry"])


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
    "park": lambda f, **kw: ci.barriers.park_barriers_from_osm_features(f["parks_gdf"], **kw),
    "all": lambda f, **kw: ci.barriers_from_osm_features(**f, **kw),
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


def test_water_barriers_keep_rivers_canals_and_lakes():
    waterways, water = osm_waterways(), osm_water()
    out = ci.barriers.water_barriers_from_osm_features(waterways_gdf=waterways, water_gdf=water)
    _assert_barrier_frame(out)
    for value, geometry in zip(waterways["waterway"], waterways.geometry, strict=True):
        assert _near(out, geometry, out.crs) == (value in ("river", "canal")), value
    lake, pond, riverbank = water.geometry
    assert _near(out, lake.exterior, out.crs)
    assert not _near(out, pond.exterior, out.crs)
    assert not _near(out, riverbank.exterior, out.crs)


def test_the_coastline_is_a_water_barrier():
    out = ci.barriers.water_barriers_from_osm_features(
        waterways_gdf=osm_waterways(), coastline_gdf=osm_coastline()
    )
    _assert_barrier_frame(out)
    assert _near(out, osm_coastline().geometry.iloc[0], out.crs)
    assert _near(out, osm_waterways().geometry.iloc[0], out.crs)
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
    out = ci.barriers.park_barriers_from_osm_features(parks)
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
    out = ci.barriers.park_barriers_from_osm_features(parks)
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
    out = ci.barriers_from_osm_features(**_features(), include_secondary=True)
    _assert_barrier_frame(out)
    assert set(out["barrier_type"]) == {
        "road",
        "secondary_road",
        "water",
        "railway",
        "park",
    }
    by_kind = defaultdict(int)
    for kind in out["barrier_type"]:
        by_kind[kind] += 1
    assert by_kind["park"] == 2
    assert shapely.get_num_geometries(out.geometry.to_numpy()).min() >= 1
