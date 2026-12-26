"""Tests for delegated region/district semantics."""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import pytest
from shapely.geometry import LineString

import cityImage as ci
from tests.fixtures.cityimage_minimal import CRS, minimal_network, york_network


def test_regions_from_dual_partition_maps_dual_partition_to_primal_edges():
    _, edges_gdf = minimal_network()

    dual_graph = nx.Graph()
    dual_graph.add_node("a", edgeID=101)
    dual_graph.add_node("b", edgeID=102)
    dual_graph.add_node("c", edgeID=103)
    dual_graph.add_node("d", edgeID=104)
    partition = {"a": 7, "b": 7, "c": 8, "d": 8}

    regions = ci.regions._regions_from_dual_partition(
        partition, dual_graph, edges_gdf, column="district"
    )

    assert regions.sort_values("edgeID")["district"].tolist() == [7, 7, 8, 8]


def test_regions_from_primal_partition_maps_partition_to_nodes():
    nodes_gdf, _ = minimal_network()
    partition = {1: 10, 2: 10, 3: 11, 4: 11}

    regions = ci.regions._regions_from_primal_partition(partition, nodes_gdf, column="district")

    assert regions.sort_values("nodeID")["district"].tolist() == [10, 10, 11, 11]


def test_identify_regions_resolution_sets_the_scale_of_the_regions():
    nodes, edges = york_network()
    nodes_dual, edges_dual = ci.dual_gdf(nodes, edges, edges.crs)
    dual = ci.dual_graph_from_gdf(nodes_dual, edges_dual)

    def regions(resolution):
        partition = ci.identify_regions_dual(dual, edges, weight="rad", resolution=resolution)
        return partition["p_rad"].nunique()

    assert regions(0.3) < regions(1.0) < regions(3.0)


def test_identify_regions_gives_every_edge_a_region():
    nodes_gdf, edges_gdf = minimal_network()
    nodes_dual, edges_dual = ci.dual_gdf(nodes_gdf.copy(), edges_gdf.copy(), CRS, angle="degree")
    dual_graph = ci.dual_graph_from_gdf(nodes_dual.copy(), edges_dual.copy())

    regions = ci.identify_regions_dual(dual_graph, edges_gdf.copy())

    assert "p_topo" in regions.columns
    assert len(regions) == len(edges_gdf)


def test_identify_regions_is_reproducible_by_default():
    nodes_gdf, edges_gdf = york_network()
    graph = ci.graph_from_gdf(nodes_gdf.copy(), edges_gdf.copy())

    first = ci.identify_regions_primal(graph, nodes_gdf.copy(), weight="length")
    second = ci.identify_regions_primal(graph, nodes_gdf.copy(), weight="length")

    assert first["p_length"].tolist() == second["p_length"].tolist()


def _york_dual_graph():
    nodes_gdf, edges_gdf = york_network()
    nodes_dual, edges_dual = ci.dual_gdf(nodes_gdf, edges_gdf, "EPSG:2019")
    return ci.dual_graph_from_gdf(nodes_dual, edges_dual), edges_gdf


def test_identify_regions_weights_by_the_angle_the_dual_graph_carries():
    dual_graph, edges_gdf = _york_dual_graph()

    angular = ci.identify_regions_dual(dual_graph, edges_gdf.copy(), weight="rad")
    topological = ci.identify_regions_dual(dual_graph, edges_gdf.copy())

    # The weight is read: an angular partition is not the topological one under another name.
    assert angular["p_rad"].tolist() != topological["p_topo"].tolist()


@pytest.mark.parametrize("weight", ["radians", "angle"])
def test_identify_regions_rejects_a_weight_no_edge_has(weight):
    dual_graph, edges_gdf = _york_dual_graph()

    with pytest.raises(ValueError, match="no edge of the graph has"):
        ci.identify_regions_dual(dual_graph, edges_gdf.copy(), weight=weight)


def test_identify_regions_primal_rejects_a_weight_no_edge_has():
    nodes_gdf, edges_gdf = york_network()
    graph = ci.graph_from_gdf(nodes_gdf, edges_gdf)

    with pytest.raises(ValueError, match="'rad'"):
        ci.identify_regions_primal(graph, nodes_gdf, weight="rad")


def _city_across_a_river():
    """A 12 x 6 grid of 100 m blocks, cut by a river at x = 250 that a bridge crosses on every
    row: the river is no bottleneck, so the street pattern alone does not stop a region at it."""
    lines = []
    for row in range(6):
        for col in range(12):
            x, y = col * 100, row * 100
            if col < 11:
                lines.append(LineString([(x, y), (x + 100, y)]))
            if row < 5:
                lines.append(LineString([(x, y), (x, y + 100)]))
    nodes, edges = ci.network_from_lines(gpd.GeoDataFrame(geometry=lines, crs=CRS), CRS)
    river = gpd.GeoDataFrame(
        {"barrier_type": ["water"], "barrierID": [0]},
        geometry=[LineString([(250, -100), (250, 600)])],
        crs=CRS,
    )
    edges = ci.barriers._assign_structuring_barriers(edges, river)
    return nodes, edges


def _banks(regions, column):
    """For each region, the banks of the river its streets (bridges aside) lie on."""
    streets = regions[~regions["sep_barr"]]
    bank = streets.geometry.centroid.x.gt(250).map({False: "west", True: "east"})
    return bank.groupby(streets[column]).agg(set)


def test_identify_regions_does_not_reach_across_barriers():
    nodes, edges = _city_across_a_river()
    assert edges["sep_barr"].sum() == 6
    nodes_dual, edges_dual = ci.dual_gdf(nodes, edges, edges.crs)
    dual = ci.dual_graph_from_gdf(nodes_dual, edges_dual)

    # at a coarse resolution the river does not stop a region...
    spanning = ci.identify_regions_dual(dual, edges, resolution=0.05)
    assert (_banks(spanning, "p_topo").map(len) == 2).any()

    # ...unless the bridges are left out of the partition
    bounded = ci.identify_regions_dual(dual, edges, resolution=0.05, barrier_field="sep_barr")
    assert (_banks(bounded, "p_topo").map(len) == 1).all()
    assert bounded.loc[bounded["sep_barr"], "p_topo"].isna().all()
    assert bounded.loc[~bounded["sep_barr"], "p_topo"].notna().all()


def test_identify_regions_primal_does_not_reach_across_barriers():
    nodes, edges = _city_across_a_river()
    graph = ci.graph_from_gdf(nodes, edges)
    regions = ci.identify_regions_primal(graph, nodes, resolution=0.05, barrier_field="sep_barr")
    bank = regions.geometry.x.gt(250)
    assert regions.groupby("p_topo").apply(lambda g: bank[g.index].nunique()).eq(1).all()
    assert regions["p_topo"].notna().all()


def test_identify_regions_needs_the_barrier_column():
    nodes, edges = _city_across_a_river()
    nodes_dual, edges_dual = ci.dual_gdf(nodes, edges, edges.crs)
    dual = ci.dual_graph_from_gdf(nodes_dual, edges_dual)
    with pytest.raises(KeyError, match="no 'crossing' column"):
        ci.identify_regions_dual(dual, edges.drop(columns="sep_barr"), barrier_field="crossing")
