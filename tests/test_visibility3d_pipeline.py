"""End-to-end offline test for ``compute_3d_sight_lines``.

Drives the full 3D sight-line orchestrator (distance filter -> 2D obstruction
split via dask -> analytic 3D visibility test -> chunked GeoPackage merge) on a
tiny synthetic city. No live data; the chunk temp dir is redirected into tmp_path.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon

import cityImage as ci

pytest.importorskip("dask")
pytest.importorskip("psutil")

CRS = "EPSG:32632"


def _nodes():
    # Two observers well to the east of the buildings (distance ~490-500 units).
    return gpd.GeoDataFrame(
        {"nodeID": [1, 2], "x": [500.0, 500.0], "y": [5.0, 25.0], "z": [2.0, 2.0]},
        geometry=[Point(500, 5), Point(500, 25)],
        crs=CRS,
    )


def _buildings():
    return gpd.GeoDataFrame(
        {"buildingID": [1, 2], "height": [20.0, 25.0], "base": [1.0, 1.0]},
        geometry=[
            Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
            Polygon([(0, 20), (10, 20), (10, 30), (0, 30)]),
        ],
        crs=CRS,
    )


def _edges():
    return gpd.GeoDataFrame(
        {"edgeID": [1], "u": [1], "v": [2]},
        geometry=[LineString([(500, 5), (500, 25)])],
        crs=CRS,
    )


def test_compute_3d_sight_lines_end_to_end(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # chunk files go to tmp_path/sight_lines_tmp
    buildings = _buildings()

    out = ci.compute_3d_sight_lines(
        nodes_gdf=_nodes(),
        target_buildings_gdf=buildings.copy(),
        obstructions_buildings_gdf=buildings.copy(),
        edges_gdf=_edges(),
        city_name="Test",
        distance_along=5,
        min_observer_target_distance=100,
        num_workers=1,
    )

    assert isinstance(out, gpd.GeoDataFrame)
    # Near-edge roof points are unobstructed, so at least one visible line is found,
    # and every returned row is a genuine 3D LineString.
    assert len(out) > 0
    assert (out.geometry.geom_type == "LineString").all()
    assert out.geometry.iloc[0].has_z


def test_compute_3d_sight_lines_with_consolidation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    buildings = _buildings()

    out = ci.compute_3d_sight_lines(
        nodes_gdf=_nodes(),
        target_buildings_gdf=buildings.copy(),
        obstructions_buildings_gdf=buildings.copy(),
        edges_gdf=_edges(),
        city_name="TestC",
        distance_along=5,
        min_observer_target_distance=100,
        consolidate=True,
        consolidate_tolerance=5.0,
        num_workers=1,
    )

    # The consolidate path additionally runs consolidate_nodes and the final _last_check;
    # it must still yield genuine 3D sight lines (observers are 20 units apart, so the
    # 5-unit tolerance merges nothing and visible lines are still found).
    assert isinstance(out, gpd.GeoDataFrame)
    assert len(out) > 0
    assert (out.geometry.geom_type == "LineString").all()
    assert out.geometry.iloc[0].has_z


def test_compute_3d_sight_lines_splits_into_multiple_chunks(monkeypatch, tmp_path):
    # Regression: a small sight_lines_chunk_size forces the multi-chunk branch, which used to
    # np.array_split the observers GeoDataFrame into bare ndarrays and crash in _prepare_chunk_data
    # ("'numpy.ndarray' object has no attribute 'drop'"). Real cities always hit this branch.
    monkeypatch.chdir(tmp_path)
    buildings = _buildings()

    out = ci.compute_3d_sight_lines(
        nodes_gdf=_nodes(),  # 2 observers
        target_buildings_gdf=buildings.copy(),
        obstructions_buildings_gdf=buildings.copy(),
        edges_gdf=_edges(),
        city_name="TestChunked",
        distance_along=5,
        min_observer_target_distance=100,
        sight_lines_chunk_size=1,  # << projected lines (2 x n_targets) exceeds this -> chunking
        num_workers=1,
    )

    assert isinstance(out, gpd.GeoDataFrame)
    assert len(out) > 0
    assert (out.geometry.geom_type == "LineString").all()
    assert out.geometry.iloc[0].has_z


def test_compute_3d_sight_lines_no_visible_returns_empty(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    buildings = _buildings()

    # An impossibly large minimum distance drops every candidate pair.
    out = ci.compute_3d_sight_lines(
        nodes_gdf=_nodes(),
        target_buildings_gdf=buildings.copy(),
        obstructions_buildings_gdf=buildings.copy(),
        edges_gdf=_edges(),
        city_name="TestEmpty",
        distance_along=5,
        min_observer_target_distance=100000,
        num_workers=1,
    )

    assert isinstance(out, gpd.GeoDataFrame)
    assert out.empty


def test_observer_eye_height_clears_a_wall_ground_level_does_not(monkeypatch, tmp_path):
    # A 10 m wall halfway to a 20 m building. From the ground (z 0) every sight line
    # meets the wall below its roof (<= 10.71 against 11.0); from 1.6 m every line
    # passes above it (>= 11.26).
    monkeypatch.chdir(tmp_path)
    nodes = gpd.GeoDataFrame(
        {"nodeID": [1], "x": [500.0], "y": [5.0], "z": [0.0]},
        geometry=[Point(500, 5)],
        crs=CRS,
    )
    target = gpd.GeoDataFrame(
        {"buildingID": [1], "height": [20.0], "base": [1.0]},
        geometry=[Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])],
        crs=CRS,
    )
    wall = gpd.GeoDataFrame(
        {"buildingID": [2], "height": [10.0], "base": [1.0]},
        geometry=[Polygon([(249, -50), (251, -50), (251, 50), (249, 50)])],
        crs=CRS,
    )
    obstructions = gpd.GeoDataFrame(
        gpd.pd.concat([target, wall], ignore_index=True), geometry="geometry", crs=CRS
    )

    def run(observer_height):
        return ci.compute_3d_sight_lines(
            nodes_gdf=nodes.copy(),
            target_buildings_gdf=target.copy(),
            obstructions_buildings_gdf=obstructions.copy(),
            edges_gdf=_edges(),
            city_name="Test",
            distance_along=5,
            min_observer_target_distance=100,
            observer_height=observer_height,
            num_workers=1,
        )

    assert run(0.0).empty
    at_eye = run(1.6)
    assert len(at_eye) > 0
    assert at_eye.geometry.iloc[0].coords[0][2] == pytest.approx(1.6)


def _city_for_chunks():
    """Twelve observers east of a block of buildings, so a small chunk size splits them into one
    chunk each and some lines are obstructed in 2D, some in 3D, some visible."""
    nodes = gpd.GeoDataFrame(
        {
            "nodeID": range(12),
            "x": [500.0 + 10 * (i % 3) for i in range(12)],
            "y": [5.0 + 8 * i for i in range(12)],
            "z": [2.0] * 12,
        },
        geometry=[Point(500.0 + 10 * (i % 3), 5.0 + 8 * i) for i in range(12)],
        crs=CRS,
    )
    heights = [20.0, 25.0, 8.0, 40.0, 12.0, 30.0]
    buildings = gpd.GeoDataFrame(
        {"buildingID": range(6), "height": heights, "base": [1.0] * 6},
        geometry=[
            Polygon([(x, y), (x + 10, y), (x + 10, y + 10), (x, y + 10)])
            for x, y in [(0, 0), (0, 20), (150, 10), (0, 60), (200, 40), (0, 90)]
        ],
        crs=CRS,
    )
    edges = gpd.GeoDataFrame(
        {"edgeID": [1], "u": [0], "v": [1]}, geometry=[LineString([(500, 5), (510, 13)])], crs=CRS
    )
    return nodes, buildings, edges


def test_sight_lines_are_the_same_computed_in_parallel(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    nodes, buildings, edges = _city_for_chunks()

    def run(workers):
        return ci.compute_3d_sight_lines(
            nodes_gdf=nodes,
            target_buildings_gdf=buildings.copy(),
            obstructions_buildings_gdf=buildings.copy(),
            edges_gdf=edges,
            city_name="Test",
            distance_along=5,
            min_observer_target_distance=100,
            sight_lines_chunk_size=10,
            num_workers=workers,
        )

    serial, parallel = run(1), run(3)
    assert len(serial) > 0
    assert list(serial.columns) == list(parallel.columns)
    assert serial.drop(columns="geometry").equals(parallel.drop(columns="geometry"))
    assert (serial.geometry.to_wkb() == parallel.geometry.to_wkb()).all()
