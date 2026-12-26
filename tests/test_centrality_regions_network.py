"""Offline tests for centrality helpers, polygon->node districting, and network builders."""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

import cityImage as ci
from cityImage.centrality import append_edges_metrics, weight_nodes

CRS = "EPSG:32632"


def _path_graph():
    graph = nx.Graph()
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=1.0, y=0.0)
    graph.add_node(3, x=2.0, y=0.0)
    graph.add_edge(1, 2, weight=1.0, edgeID=10)
    graph.add_edge(2, 3, weight=1.0, edgeID=11)
    return graph


# --------------------------------------------------------------------------- centrality


def test_calculate_centrality_igraph_betweenness_and_closeness():
    pytest.importorskip("igraph")
    graph = _path_graph()

    betweenness = ci.calculate_centrality(graph, measure="betweenness")  # default igraph backend
    closeness = ci.calculate_centrality(graph, measure="closeness")

    assert betweenness[2] > betweenness[1]  # the middle node is most between
    assert closeness[2] > closeness[1]


def test_calculate_centrality_reach_requires_radius_and_attribute():
    pytest.importorskip("igraph")
    with pytest.raises(ValueError, match="radius and attribute"):
        ci.calculate_centrality(_path_graph(), measure="reach")


def test_calculate_centrality_rejects_unknown_measure():
    pytest.importorskip("igraph")
    with pytest.raises(ValueError, match="Unsupported centrality type"):
        ci.calculate_centrality(_path_graph(), measure="nonsense")


def test_weight_nodes_counts_services_within_radius():
    nodes = gpd.GeoDataFrame(
        {"nodeID": [1, 2]}, geometry=[Point(0, 0), Point(500, 0)], crs=CRS
    ).set_index("nodeID", drop=False)
    services = gpd.GeoDataFrame(
        {"s": [1, 2, 3]},
        geometry=[Point(1, 1), Point(2, 2), Point(499, 0)],
        crs=CRS,
    )
    graph = nx.Graph()
    graph.add_node(1)
    graph.add_node(2)

    out_graph = weight_nodes(nodes, services, graph, "opp", radius=50)

    assert nodes.at[1, "opp"] == 2 and nodes.at[2, "opp"] == 1
    assert out_graph.nodes[1]["opp"] == 2


def test_append_edges_metrics_merges_values_by_edge_id():
    graph = _path_graph()
    edges_gdf = pd.DataFrame({"edgeID": [10, 11]})
    metric = {(1, 2): 0.5, (2, 3): 0.7}

    out = append_edges_metrics(edges_gdf, graph, [metric], ["betw"])

    assert out.loc[10, "betw"] == 0.5
    assert out.loc[11, "betw"] == 0.7


def test_append_edges_metrics_gives_0_to_edges_missing_from_a_graph():
    graph = _path_graph()
    edges_gdf = pd.DataFrame({"edgeID": [10, 11, 99]})  # 99 is not in the graph

    out = append_edges_metrics(edges_gdf, graph, [{(1, 2): 0.5, (2, 3): np.nan}], ["betw"])

    assert out.loc[99, "betw"] == 0.0
    assert np.isnan(out.loc[11, "betw"])  # a value missing for an edge in the graph stays NaN


# --------------------------------------------------------------------------- regions
