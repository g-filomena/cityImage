"""Offline tests for the tractable helpers in ``cityImage.visibility3d``.

The heavy orchestrator (``compute_3d_sight_lines``) drives dask and is covered by
the network-marked integration run. These tests target the pure/geometry helpers
that can run deterministically offline.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
import shapely
from shapely.geometry import LineString, Point

import cityImage as ci

CRS = "EPSG:32632"


def test_downsample_coords_spacing_and_midpoint_fallback():
    line = LineString([(0, 0), (5, 0), (10, 0), (15, 0)])
    # Spacing of 10 selects roughly every 10 units of accumulated length.
    sampled = ci.visibility3d._downsample_coords(line, distance_along=10)
    assert sampled == [(10.0, 0.0)]

    # When nothing reaches the spacing, the coordinate nearest the midpoint is returned.
    short = LineString([(0, 0), (1, 0)])
    fallback = ci.visibility3d._downsample_coords(short, distance_along=100)
    assert len(fallback) == 1


def test_filter_distance_keeps_pairs_beyond_threshold():
    chunk = gpd.GeoDataFrame(
        {"nodeID": [1], "observer_geo": [Point(0, 0)]},
        geometry=[Point(0, 0)],
        crs=CRS,
    )
    targets = gpd.GeoDataFrame(
        {"buildingID": [1, 2], "target_geo": [Point(100, 0), Point(5, 0)]},
        geometry=[Point(100, 0), Point(5, 0)],
        crs=CRS,
    )

    out = ci.visibility3d._filter_distance(chunk, targets, min_observer_target_distance=50)

    # Only the 100-unit pair survives the 50-unit minimum; the 5-unit pair is dropped.
    assert len(out) == 1
    assert out.iloc[0]["buildingID"] == 1
    assert out.iloc[0]["geometry"].length == pytest.approx(100.0)


def test_filter_distance_cap_matches_the_uncapped_pairs_within_it():
    # The capped path uses a spatial-index radius query (no scipy); it must return the same
    # pairs, in the same order, as the uncapped path filtered to the cap.
    chunk = gpd.GeoDataFrame(
        {"nodeID": [1, 2], "observer_geo": [Point(0, 0), Point(300, 0)]},
        geometry=[Point(0, 0), Point(300, 0)],
        crs=CRS,
    )
    xs = [10, 60, 120, 200, 260, 400]
    targets = gpd.GeoDataFrame(
        {"buildingID": list(range(len(xs))), "target_geo": [Point(x, 0) for x in xs]},
        geometry=[Point(x, 0) for x in xs],
        crs=CRS,
    )

    capped = ci.visibility3d._filter_distance(
        chunk, targets, min_observer_target_distance=50, max_observer_target_distance=150
    )
    uncapped = ci.visibility3d._filter_distance(chunk, targets, min_observer_target_distance=50)
    expected = uncapped[shapely.length(uncapped["geometry"].to_numpy()) <= 150]

    assert list(zip(capped["nodeID"], capped["buildingID"], strict=True)) == list(
        zip(expected["nodeID"], expected["buildingID"], strict=True)
    )


def test_merge_gpkg_chunks_to_gdf(tmp_path):
    a = gpd.GeoDataFrame({"v": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs=CRS)
    b = gpd.GeoDataFrame({"v": [3]}, geometry=[Point(2, 2)], crs=CRS)
    fa, fb = tmp_path / "a.gpkg", tmp_path / "b.gpkg"
    a.to_file(fa, driver="GPKG")
    b.to_file(fb, driver="GPKG")

    merged = ci.visibility3d._merge_gpkg_chunks_to_gdf(
        [str(fa), str(fb)], potential_obstructions_column="obs"
    )
    assert len(merged) == 3
    assert sorted(merged["v"]) == [1, 2, 3]


def test_obstruction_candidates_do_not_depend_on_the_query_pieces():
    # The broad phase queries the index with pieces of each line; the candidates must be those
    # of the whole line in one piece (np.inf), and include every building the line crosses
    # under its roof.
    import numpy as np

    from cityImage.visibility3d import _obstruction_candidates_slice

    rng = np.random.default_rng(4)
    corners = rng.uniform(0, 2000, size=(400, 2))
    sizes = rng.uniform(5, 40, size=(400, 2))
    footprints = shapely.box(*corners.T, *(corners + sizes).T)
    tops = rng.uniform(5, 60, size=400)
    obstructions = gpd.GeoDataFrame({"buildingID": np.arange(400) + 1000}, geometry=footprints)
    ends = rng.uniform(0, 2000, size=(300, 2, 2))
    heights = rng.uniform(1, 50, size=(300, 2, 1))
    endpoint_xyz = np.concatenate([ends, heights], axis=2)
    endpoint_xyz[0, 1, :2] = endpoint_xyz[0, 0, :2] + [0.0, 500.0]  # axis-parallel line

    def candidates(piece_length):
        return _obstruction_candidates_slice(
            endpoint_xyz,
            obstructions.sindex,
            obstructions.bounds.to_numpy(),
            tops,
            obstructions["buildingID"].to_numpy(),
            piece_length=piece_length,
        )

    whole = candidates(np.inf)
    for piece_length in (7.0, 50.0, 200.0):
        assert candidates(piece_length) == whole
    assert all(type(i) is int for ids in whole for i in ids)

    for n, (start, end) in enumerate(endpoint_xyz):
        line = LineString([start[:2], end[:2]])
        for b, footprint in enumerate(footprints):
            crossing = line.intersection(footprint)
            if crossing.length <= 0:
                continue
            t = [line.project(Point(xy)) / line.length for xy in crossing.coords]
            z_low = min(start[2] + ti * (end[2] - start[2]) for ti in t)
            if z_low <= tops[b]:
                assert 1000 + b in whole[n]
