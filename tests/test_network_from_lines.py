"""Offline tests for ``network_from_lines`` edge cases and the OSMnx list-attr resolver."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString

import cityImage as ci
from cityImage.network import _resolve_list_edges_gdf

CRS = "EPSG:32632"


def test_resolve_list_edges_gdf_flattens_and_scores_list_attributes():
    edges = gpd.GeoDataFrame(
        {
            "highway": [["secondary", "primary"]],  # the most important kept
            "name": [["Main St"]],
            "lanes": [["2", "10"]],  # the largest number kept
            "bridge": [["yes"]],  # any truthy -> 1
            "tunnel": [np.nan],  # missing -> 0
        },
        geometry=[LineString([(0, 0), (1, 0)])],
        crs=CRS,
    )

    out = _resolve_list_edges_gdf(edges)

    assert out["highway"].iloc[0] == "primary"  # the most important, not the first
    assert out["name"].iloc[0] == "Main St"
    assert out["lanes"].iloc[0] == "10"  # by number, not as text ("2" > "10")
    assert out["bridge"].iloc[0] == 1  # truthy bridge flagged
    assert out["tunnel"].iloc[0] == 0  # NaN -> 0


@pytest.mark.parametrize("reverse", [False, True])
def test_resolve_list_edges_gdf_is_the_same_in_either_direction(reverse):
    lists = {
        "highway": ["path", "steps", "trunk_link", "trunk"],
        "name": ["Stühlingerbrücke", "Bertoldstraße"],
        "maxspeed": ["50", "5", "walk", "30 mph"],
        "lanes": ["2", "10", "x"],
        "surface": ["paved", "asphalt"],
    }
    edges = gpd.GeoDataFrame(
        {k: [v[::-1] if reverse else v] for k, v in lists.items()},
        geometry=[LineString([(0, 0), (1, 0)])],
        crs=CRS,
    )

    out = _resolve_list_edges_gdf(edges).iloc[0]

    assert out["highway"] == "trunk"
    assert out["name"] == "Bertoldstraße; Stühlingerbrücke"
    assert out["maxspeed"] == "5; 30 mph; 50; walk"
    assert out["lanes"] == "10"
    assert out["surface"] == "asphalt; paved"


@pytest.mark.parametrize(
    "value, flag",
    [
        ("no", 0),
        ("No", 0),
        (False, 0),
        (0, 0),
        ("0", 0),
        (np.nan, 0),
        (None, 0),
        (["no"], 0),
        ("yes", 1),
        ("viaduct", 1),
        ("building_passage", 1),
        (True, 1),
        (1, 1),
        (["no", "yes"], 1),
    ],
)
def test_resolve_list_edges_gdf_bridge_and_tunnel_no_is_untagged(value, flag):
    edges = gpd.GeoDataFrame(
        {"bridge": [value], "tunnel": [value]},
        geometry=[LineString([(0, 0), (1, 0)])],
        crs=CRS,
    )

    out = _resolve_list_edges_gdf(edges).iloc[0]

    assert out["bridge"] == flag and out["tunnel"] == flag


def _lines():
    return gpd.GeoDataFrame(
        {"road": ["a", "b"]},
        geometry=[LineString([(0, 0), (10, 0)]), LineString([(10, 0), (10, 10)])],
        crs=CRS,
    )


def test_network_from_lines_rejects_non_geodataframe():
    with pytest.raises(TypeError, match="must be a GeoDataFrame"):
        ci.network_from_lines([1, 2, 3], CRS)


def test_network_from_lines_empty_returns_empty_network():
    empty = gpd.GeoDataFrame({"road": []}, geometry=[], crs=CRS)
    nodes, edges = ci.network_from_lines(empty, CRS)
    assert nodes.empty and edges.empty
    assert "nodeID" in nodes.columns and "edgeID" in edges.columns


def test_network_from_lines_dict_and_other_column_errors():
    with pytest.raises(ValueError, match="missing column"):
        ci.network_from_lines(_lines(), CRS, dict_columns={"type": "nonexistent"})
    with pytest.raises(ValueError, match="missing columns"):
        ci.network_from_lines(_lines(), CRS, other_columns=["nonexistent"])


def test_network_from_lines_builds_nodes_and_edges_with_mapped_columns():
    nodes, edges = ci.network_from_lines(
        _lines(), CRS, dict_columns={"road_type": "road"}, other_columns=["road"]
    )
    assert len(nodes) == 3 and len(edges) == 2
    assert {"u", "v", "edgeID", "length", "road_type", "road"}.issubset(edges.columns)
    node_ids = set(nodes["nodeID"])
    assert set(edges["u"]).issubset(node_ids) and set(edges["v"]).issubset(node_ids)


def test_network_from_lines_merges_multilinestring_geometry():
    gdf = gpd.GeoDataFrame(
        {"road": ["a"]},
        geometry=[MultiLineString([[(0, 0), (1, 0)], [(1, 0), (2, 0)]])],
        crs=CRS,
    )
    nodes, edges = ci.network_from_lines(gdf, CRS)
    assert (edges.geometry.geom_type == "LineString").all()  # multipart merged/exploded
