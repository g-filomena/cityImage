"""Offline tests for barrier crossings and OSM-feature builder options.

Complements ``test_barriers_module.py`` by covering the less-common builder branches and a
barrier only touching a street.
"""

from __future__ import annotations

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


def test_a_barrier_only_touching_a_street_does_not_cross_it():
    edges = gpd.GeoDataFrame(
        {"edgeID": [1]}, geometry=[LineString([(0, 0), (0, 100)])], crs=CRS
    ).set_index("edgeID", drop=False)
    barriers = gpd.GeoDataFrame(
        {"barrierID": [9], "barrier_type": ["road"]},
        geometry=[LineString([(0, 100), (100, 100)])],  # starts at the street's end
        crs=CRS,
    )
    assert ci.barriers._assign_structuring_barriers(edges, barriers)["sep_barr"].tolist() == [False]
