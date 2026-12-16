"""Behaviour-lock tests for centrality semantics used downstream by scoring."""

from __future__ import annotations

import pytest

import cityImage as ci
from tests.fixtures.cityimage_minimal import path_network_with_opportunities


def test_weight_nodes_assigns_local_opportunity_counts_when_centrality_extra_is_available():
    pytest.importorskip("igraph")

    nodes_gdf, edges_gdf = path_network_with_opportunities()
    graph = ci.graph_fromGDF(nodes_gdf.copy(), edges_gdf.copy())
    nodes_indexed = nodes_gdf.copy().set_index("nodeID", drop=False)
    services = nodes_gdf.copy()

    weighted = ci.weight_nodes(nodes_indexed, services, graph, field_name="n_services", radius=0.25)

    assert {node: weighted.nodes[node]["n_services"] for node in weighted.nodes()} == {
        1: 1,
        2: 1,
        3: 1,
    }


def test_reach_centrality_preserves_node_id_mapping_when_centrality_extra_is_available():
    pytest.importorskip("igraph")

    nodes_gdf, edges_gdf = path_network_with_opportunities()
    graph = ci.graph_fromGDF(nodes_gdf.copy(), edges_gdf.copy())

    reach = ci.calculate_centrality(
        graph,
        measure="reach",
        weight="weight",
        radius=1.0,
        attribute="opportunity",
    )

    assert reach == {1: 20.0, 2: 40.0, 3: 20.0}


def test_straightness_centrality_preserves_path_symmetry_when_centrality_extra_is_available():
    pytest.importorskip("igraph")

    nodes_gdf, edges_gdf = path_network_with_opportunities()
    graph = ci.graph_fromGDF(nodes_gdf.copy(), edges_gdf.copy())

    straightness = ci.calculate_centrality(
        graph,
        measure="straightness",
        weight="weight",
        normalized=True,
    )

    assert straightness[1] == pytest.approx(1.0)
    assert straightness[2] == pytest.approx(1.0)
    assert straightness[3] == pytest.approx(1.0)


def test_weight_nodes_counts_the_services_within_the_radius_of_each_node():
    import geopandas as gpd
    import networkx as nx
    from shapely.geometry import Point

    nodes = gpd.GeoDataFrame(
        {"nodeID": [10, 20]}, geometry=[Point(0, 0), Point(1000, 0)], crs="EPSG:3857"
    )
    services = gpd.GeoDataFrame(
        geometry=[Point(100, 0), Point(0, 399), Point(0, 401), Point(1000, 50)], crs="EPSG:3857"
    )
    graph = nx.Graph()
    graph.add_nodes_from([10, 20])

    ci.weight_nodes(nodes, services, graph, field_name="n", radius=400)

    assert nodes["n"].tolist() == [2, 1]  # the service 401 m away is out
    assert graph.nodes[10]["n"] == 2 and graph.nodes[20]["n"] == 1
