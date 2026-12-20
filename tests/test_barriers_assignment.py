"""Offline tests for barrier assignment and OSM-feature builder options.

Complements ``test_barriers_module.py`` by covering the park-assignment path,
``barriers_along`` directly, and the less-common builder branches.
"""

from __future__ import annotations

import math

import geopandas as gpd
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
)

import cityImage as ci
from cityImage.barriers import _simplify_barrier

CRS = "EPSG:32632"


def test_simplify_barrier_handles_every_geometry_type():
    line = LineString([(0, 0), (1, 1)])
    poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])

    assert _simplify_barrier(None) == []  # missing
    assert _simplify_barrier(Polygon()) == []  # empty
    assert _simplify_barrier(line) == [line]  # line passes through
    assert len(_simplify_barrier(poly)) == 1  # polygon -> its boundary
    assert len(_simplify_barrier(MultiLineString([[(0, 0), (1, 0)], [(2, 2), (3, 3)]]))) == 2
    assert (
        len(_simplify_barrier(MultiPolygon([poly, Polygon([(5, 5), (6, 5), (6, 6), (5, 6)])]))) == 2
    )
    collection = _simplify_barrier(GeometryCollection([poly, line]))
    assert len(collection) == 2  # polygon -> boundary, line kept
    assert _simplify_barrier(Point(0, 0)) == []  # unsupported type -> dropped


def _park_barriers():
    parks = gpd.GeoDataFrame(
        {"leisure": ["park"]},
        geometry=[Polygon([(0, 0), (400, 0), (400, 400), (0, 400)])],
        crs=CRS,
    )
    return ci.barriers_from_osm_features(parks_gdf=parks, crs=CRS)  # adds barrierID


def test_along_within_parks_flags_edges_inside_a_park():
    barriers = _park_barriers()
    edges = gpd.GeoDataFrame(
        {"edgeID": [1, 2]},
        geometry=[
            LineString([(50, 50), (350, 350)]),  # crosses the park
            LineString([(1000, 1000), (1010, 1010)]),  # far outside
        ],
        crs=CRS,
    )

    out = ci.along_within_parks(edges.copy(), barriers)

    by_id = out.set_index("edgeID")["w_parks"]
    assert len(by_id[1]) > 0  # inside the park -> at least one park barrier
    assert by_id[2] == []  # outside -> none


def test_along_within_parks_without_park_barriers_yields_empty_lists():
    barriers = gpd.GeoDataFrame(
        {"barrierID": [1], "barrier_type": ["water"]},
        geometry=[LineString([(0, 0), (10, 0)])],
        crs=CRS,
    )
    edges = gpd.GeoDataFrame({"edgeID": [1]}, geometry=[LineString([(0, 0), (5, 5)])], crs=CRS)

    out = ci.along_within_parks(edges.copy(), barriers)
    assert out["w_parks"].tolist() == [[]]


def test_barriers_along_returns_unblocked_nearby_barrier():
    barriers = gpd.GeoDataFrame(
        {"barrierID": [7], "barrier_type": ["water"]},
        geometry=[LineString([(0, 100), (300, 100)])],  # parallel, ~100 away
        crs=CRS,
    )
    edges = gpd.GeoDataFrame(
        {"edgeID": [10]},
        geometry=[LineString([(0, 0), (300, 0)])],
        crs=CRS,
    ).set_index("edgeID", drop=False)
    sindex = edges.sindex

    assert ci.barriers_along(10, edges, barriers, sindex, offset=200) == [7]


def test_barriers_along_empty_barriers_returns_empty():
    edges = gpd.GeoDataFrame(
        {"edgeID": [10]}, geometry=[LineString([(0, 0), (10, 0)])], crs=CRS
    ).set_index("edgeID", drop=False)
    empty = gpd.GeoDataFrame({"barrierID": [], "barrier_type": []}, geometry=[], crs=CRS)
    assert ci.barriers_along(10, edges, empty, edges.sindex, offset=100) == []


def test_road_barriers_include_secondary_and_drop_tunnels():
    roads = gpd.GeoDataFrame(
        {
            "highway": ["motorway", "secondary", "residential", "trunk"],
            "tunnel": [0, 0, 0, "yes"],
        },
        geometry=[LineString([(0, i), (10, i)]) for i in range(4)],
        crs=CRS,
    )

    barriers = ci.barriers.road_barriers_from_osm_features(roads, crs=CRS, include_secondary=True)

    # motorway + secondary kept; residential excluded; tunnelled trunk dropped.
    assert len(barriers) == 2
    assert sorted(barriers["barrier_type"]) == ["road", "secondary_road"]


def test_secondary_roads_are_not_structuring():
    roads = gpd.GeoDataFrame(
        {"highway": ["motorway", "secondary"]},
        geometry=[LineString([(3, -5), (3, 5)]), LineString([(7, -5), (7, 5)])],
        crs=CRS,
    )
    barriers = ci.barriers.road_barriers_from_osm_features(roads, crs=CRS, include_secondary=True)
    barriers["barrierID"] = range(len(barriers))
    edges = gpd.GeoDataFrame(
        {"edgeID": [1, 2]},
        geometry=[LineString([(0, 0), (5, 0)]), LineString([(5, 1), (10, 1)])],
        crs=CRS,
    )

    assigned = ci.assign_structuring_barriers(edges, barriers)

    # Only the street crossing the motorway is cut off; the secondary road is an edge only.
    assert assigned["sep_barr"].tolist() == [True, False]


def test_railway_barriers_keep_light_rail_and_empty_when_none_match():
    railways = gpd.GeoDataFrame(
        {"railway": ["rail", "light_rail"]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 50), (100, 50)])],
        crs=CRS,
    )
    kept = ci.barriers.railway_barriers_from_osm_features(railways, crs=CRS, keep_light_rail=True)
    assert not kept.empty and set(kept["barrier_type"]) == {"railway"}

    none = gpd.GeoDataFrame(
        {"railway": ["subway"]}, geometry=[LineString([(0, 0), (1, 0)])], crs=CRS
    )
    assert ci.barriers.railway_barriers_from_osm_features(none, crs=CRS).empty


def test_assign_structuring_barriers_excludes_parks_and_secondary_roads():
    edges = gpd.GeoDataFrame({"edgeID": [1]}, geometry=[LineString([(0, 0), (10, 0)])], crs=CRS)
    barriers = gpd.GeoDataFrame(
        {"barrierID": [1, 2], "barrier_type": ["park", "secondary_road"]},
        geometry=[LineString([(5, -5), (5, 5)]), LineString([(7, -5), (7, 5)])],
        crs=CRS,
    )

    assigned = ci.assign_structuring_barriers(edges, barriers)
    # Both crossing barriers are of excluded types -> no structuring separation.
    assert assigned["sep_barr"].tolist() == [False]


def _street_grid():
    """Three parallel streets under a river: the middle one between the others and the water."""
    edges = gpd.GeoDataFrame(
        {"edgeID": [1, 2, 3, 4]},
        geometry=[
            LineString([(0, 0), (100, 0)]),  # far street, behind street 2
            LineString([(0, 50), (100, 50)]),  # along the river, nothing in between
            LineString([(200, 0), (300, 0)]),  # along the river, nothing in between
            LineString([(400, 0), (400, 200)]),  # crosses the river: a bridge
        ],
        crs=CRS,
    ).set_index("edgeID", drop=False)
    edges.index.name = None
    barriers = gpd.GeoDataFrame(
        {"barrierID": [5, 6], "barrier_type": ["water", "railway"]},
        geometry=[LineString([(-50, 100), (450, 100)]), LineString([(2000, 0), (2100, 0)])],
        crs=CRS,
    )
    return edges, barriers


def test_barriers_along_edges_is_barriers_along_for_every_edge():
    edges, barriers = _street_grid()
    whole = ci.barriers_along_edges(edges, barriers, offset=120)
    one_by_one = [ci.barriers_along(i, edges, barriers, offset=120) for i in edges.index]
    assert whole.tolist() == one_by_one
    assert whole.index.tolist() == edges.index.tolist()
    # street 1 sees the river only across street 2; street 4 crosses it, so it is not along
    assert whole.tolist() == [[], [5], [5], []]


def test_along_water_marks_bridges_and_streets_along_the_river():
    edges, barriers = _street_grid()
    out = ci.along_water(edges, barriers)
    assert out["bridge"].tolist() == [False, False, False, True]
    assert out["a_rivers"].tolist() == [[], [5], [5], []]


def test_a_barrier_only_touching_a_street_neither_crosses_it_nor_runs_along_it():
    edges = gpd.GeoDataFrame(
        {"edgeID": [1]}, geometry=[LineString([(0, 0), (0, 100)])], crs=CRS
    ).set_index("edgeID", drop=False)
    barriers = gpd.GeoDataFrame(
        {"barrierID": [9], "barrier_type": ["road"]},
        geometry=[LineString([(0, 100), (100, 100)])],  # starts at the street's end
        crs=CRS,
    )
    assert ci.assign_structuring_barriers(edges, barriers)["sep_barr"].tolist() == [False]
    assert ci.barriers_along_edges(edges, barriers, offset=50).tolist() == [[]]


def test_barrier_ids_are_python_ints_and_the_offset_reaches_round_the_ends():
    # A short barrier 24.95 m from the street's end, square to the direction 5.625 degrees off
    # the street's axis: halfway between two vertices of a buffer drawn with 8 segments per
    # quarter circle, which leaves it out, and on a vertex of one drawn with 16.
    edges = gpd.GeoDataFrame(
        {"edgeID": [1]}, geometry=[LineString([(0, 0), (10, 0)])], crs=CRS
    ).set_index("edgeID", drop=False)
    angle = math.radians(5.625)
    cx, cy = 10 + 24.95 * math.cos(angle), 24.95 * math.sin(angle)
    tx, ty = -3 * math.sin(angle), 3 * math.cos(angle)
    barriers = gpd.GeoDataFrame(
        {"barrierID": [4], "barrier_type": ["road"]},
        geometry=[LineString([(cx - tx, cy - ty), (cx + tx, cy + ty)])],
        crs=CRS,
    )
    along = ci.barriers_along_edges(edges, barriers, offset=25).iloc[0]
    assert along == [4]
    assert type(along[0]) is int  # written as "[4]" when the lists are exported as text
