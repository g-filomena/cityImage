"""Tests for hard barrier delegation.

These tests lock cityImage-specific barrier semantics while keeping OSM feature
retrieval outside the core library.
"""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import LineString, Polygon

import cityImage as ci

CRS = "EPSG:32632"


def test_road_barriers_from_osm_features_filters_major_roads_and_tunnels():
    roads = gpd.GeoDataFrame(
        {
            "highway": ["motorway", "primary", "secondary", "residential", "trunk"],
            "tunnel": [0, 0, 0, 0, "yes"],
        },
        geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(0, 1), (1, 1)]),
            LineString([(0, 2), (1, 2)]),
            LineString([(0, 3), (1, 3)]),
            LineString([(0, 4), (1, 4)]),
        ],
        crs=CRS,
    )

    barriers = ci.barriers.road_barriers_from_osm_features(
        roads,
        crs=CRS,
        include_primary=True,
        include_secondary=False,
    )

    assert barriers["barrier_type"].tolist() == ["road", "road"]
    assert len(barriers) == 2


def test_tunnel_no_is_not_a_tunnel():
    # OSM tags are strings: tunnel=no is an explicit "not a tunnel" and must be kept.
    roads = gpd.GeoDataFrame(
        {"highway": ["motorway", "motorway", "motorway"], "tunnel": [None, "no", "yes"]},
        geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(0, 100), (1, 100)]),
            LineString([(0, 200), (1, 200)]),
        ],
        crs=CRS,
    )
    railways = roads.rename(columns={"highway": "railway"}).assign(railway="rail")

    assert len(ci.barriers.road_barriers_from_osm_features(roads, crs=CRS)) == 2
    railway = ci.barriers.railway_barriers_from_osm_features(railways, crs=CRS).geometry.union_all()
    assert railway.distance(LineString([(0, 100), (1, 100)])) < 11
    assert railway.distance(LineString([(0, 200), (1, 200)])) > 11


def test_water_barriers_from_osm_features_combines_rivers_and_large_lakes():
    waterways = gpd.GeoDataFrame(
        {"waterway": ["river", "stream", "canal"]},
        geometry=[
            LineString([(0, 0), (10, 0)]),
            LineString([(0, 1), (1, 1)]),
            LineString([(0, 2), (10, 2)]),
        ],
        crs=CRS,
    )
    water = gpd.GeoDataFrame(
        {"water": ["lake", "river"]},
        geometry=[
            Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]),
            Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
        ],
        crs=CRS,
    )

    barriers = ci.barriers.water_barriers_from_osm_features(
        waterways_gdf=waterways,
        water_gdf=water,
        crs=CRS,
        lakes_area=1000,
        min_lake_boundary_length=1,
    )

    assert not barriers.empty
    assert set(barriers["barrier_type"]) == {"water"}


def test_barriers_from_osm_features_assigns_barrier_ids_and_types():
    roads = gpd.GeoDataFrame(
        {"highway": ["motorway"]},
        geometry=[LineString([(0, 0), (1, 0)])],
        crs=CRS,
    )
    railways = gpd.GeoDataFrame(
        {"railway": ["rail"]},
        geometry=[LineString([(0, 1), (1, 1)])],
        crs=CRS,
    )
    barriers = ci.barriers_from_osm_features(roads_gdf=roads, railways_gdf=railways, crs=CRS)

    assert barriers["barrierID"].tolist() == list(range(len(barriers)))
    assert set(barriers["barrier_type"]) == {"road", "railway"}


def test_existing_barrier_assignment_semantics_still_work():
    edges = gpd.GeoDataFrame(
        {"edgeID": [1], "u": [1], "v": [2]},
        geometry=[LineString([(0, 0), (10, 0)])],
        crs=CRS,
    )
    barriers = gpd.GeoDataFrame(
        {"barrierID": [10], "barrier_type": ["water"]},
        geometry=[LineString([(5, -5), (5, 5)])],
        crs=CRS,
    )

    assigned = ci.barriers._assign_structuring_barriers(edges, barriers)

    assert assigned["sep_barr"].tolist() == [True]


def test_barrier_osm_feature_tags_request_only_the_values_the_extractors_keep():
    tags = ci.barriers.barrier_osm_feature_tags()
    assert all(value is not True for query in tags.values() for value in query.values())
    assert set(tags["roads_gdf"]["highway"]) == {"motorway", "trunk", "primary"}
    assert set(tags["railways_gdf"]["railway"]) == {"rail"}
    assert "parks_gdf" not in tags, "parks are no barriers"
    assert set(tags["waterways_gdf"]["waterway"]) == {"river", "canal", "dock"}

    wider = ci.barriers.barrier_osm_feature_tags(
        include_primary=False, include_secondary=True, keep_light_rail=True
    )
    assert set(wider["roads_gdf"]["highway"]) == {"motorway", "trunk", "secondary"}
    assert set(wider["railways_gdf"]["railway"]) == {"rail", "light_rail", "tram"}
