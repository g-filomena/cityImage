"""Contracts of the graph conversions and of the dual graph, over the catalogue.

- ``graph_from_gdf``: one node per ``nodeID``, one edge per pair of joined nodes, the shortest of
  parallel streets; ``graph_from_gdf(..., multi=True)``: one edge per street; ``node_degrees`` agrees with it.
- ``dual_gdf``: one dual node per street, at its centroid, one dual edge per pair of streets
  sharing a junction (each pair once), lengths the mean of the two, angles in [0, 180] degrees
  and the same in radians; with ``oneway`` only the moves one-way streets allow.
- ``dual_graph_from_gdf`` and ``gdfs_from_graph`` keep every node and edge.
- After ``clean_network``, the dual graph meets GeoMason's needs: no two dual nodes on one point,
  every dual edge from one dual node's point to the other's.
- None of them modifies its input or depends on its index, IDs or row order.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
import pytest

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

SHAPES = list(cat.SHAPES)
LAYOUTS = list(cat.LAYOUTS)

pytestmark = pytest.mark.timeout(120)


def _pairs(edges):
    return Counter(frozenset((u, v)) for u, v in zip(edges["u"], edges["v"], strict=True))


def _edge_geometries(graph):
    return sorted(data["geometry"].wkb for _, _, data in graph.edges(data=True))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_graph_fromGDF(shape, layout):
    nodes, edges = cat.network_in(shape, layout)
    copies = inv.snapshot(nodes, edges)
    graph = ci.graph_from_gdf(nodes, edges)
    inv.assert_unchanged([nodes, edges], copies)
    assert set(graph.nodes) == set(nodes["nodeID"])
    assert graph.number_of_edges() == len(_pairs(edges))
    lengths = edges.geometry.length
    for u, v, data in graph.edges(data=True):
        between = lengths[_pairs_mask(edges, u, v)]
        assert np.isclose(data["geometry"].length, between.min()), "not the shortest street"
        assert {data["u"], data["v"]} == {u, v}


def _pairs_mask(edges, u, v):
    return ((edges["u"] == u) & (edges["v"] == v)) | ((edges["u"] == v) & (edges["v"] == u))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_graph_from_gdf_multi(shape, layout):
    nodes, edges = cat.network_in(shape, layout)
    copies = inv.snapshot(nodes, edges)
    graph = ci.graph_from_gdf(nodes, edges, multi=True)
    inv.assert_unchanged([nodes, edges], copies)
    assert set(graph.nodes) == set(nodes["nodeID"])
    assert graph.number_of_edges() == len(edges), "a street was lost or added"
    assert sorted(d["edgeID"] for _, _, d in graph.edges(data=True)) == sorted(edges["edgeID"])
    degree = ci.node_degrees(edges)
    assert {n: d for n, d in graph.degree() if d} == degree


@pytest.mark.parametrize("shape", SHAPES)
def test_graphs_do_not_depend_on_the_layout(shape):
    reference = cat.network_in(shape, "id_index")
    simple = _edge_geometries(ci.graph_from_gdf(*reference))
    multi = _edge_geometries(ci.graph_from_gdf(*reference, multi=True))
    for layout in LAYOUTS[1:]:
        nodes, edges = cat.network_in(shape, layout)
        assert _edge_geometries(ci.graph_from_gdf(nodes, edges)) == simple, layout
        assert _edge_geometries(ci.graph_from_gdf(nodes, edges, multi=True)) == multi, layout


@pytest.mark.parametrize("shape", SHAPES)
def test_from_nx_to_gdf_round_trip(shape):
    nodes, edges = cat.network_in(shape, "range_index")
    graph = ci.graph_from_gdf(nodes, edges, multi=True)
    nodes_back, edges_back = ci.gdfs_from_graph(graph, cat.CRS)
    assert sorted(nodes_back["nodeID"]) == sorted(nodes["nodeID"])
    assert sorted(edges_back["edgeID"]) == sorted(edges["edgeID"])
    assert nodes_back.crs == cat.CRS and edges_back.crs == cat.CRS
    by_id = edges.set_index("edgeID")
    for eid, u, v, line in zip(
        edges_back["edgeID"], edges_back["u"], edges_back["v"], edges_back.geometry, strict=True
    ):
        assert (u, v) == (by_id.at[eid, "u"], by_id.at[eid, "v"]), "an edge's direction changed"
        assert line.equals_exact(by_id.at[eid, "geometry"], 0)


def test_graphs_of_an_empty_network():
    nodes, edges = cat.empty_network()
    assert ci.graph_from_gdf(nodes, edges).number_of_nodes() == 0
    assert ci.graph_from_gdf(nodes, edges, multi=True).number_of_nodes() == 0
    assert ci.node_degrees(edges) == {}


# --- the dual graph -------------------------------------------------------------------------


def _allowed_moves(edges, oneway=False):
    """Every move from a street into another sharing a junction with it; with ``oneway``, a
    one-way street is left only at its v and entered only at its u."""
    ends = {eid: (u, v) for eid, u, v in zip(edges["edgeID"], edges["u"], edges["v"], strict=True)}
    one = dict.fromkeys(ends, False)
    if oneway:
        one = {
            eid: str(flag).strip().lower() in ("true", "1", "yes")
            for eid, flag in zip(edges["edgeID"], edges["oneway"], strict=True)
        }
    moves = set()
    for a, b in combinations(ends, 2):
        for first, second in ((a, b), (b, a)):
            exits = {ends[first][1]} if one[first] else set(ends[first])
            entries = {ends[second][0]} if one[second] else set(ends[second])
            if exits & entries:
                moves.add((first, second))
    return moves


@pytest.mark.parametrize("oneway", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_dual_gdf(shape, layout, oneway):
    nodes, edges = cat.network_in(shape, layout)
    copies = inv.snapshot(nodes, edges)
    nodes_dual, edges_dual = ci.dual_gdf(nodes, edges, cat.CRS, oneway=oneway)
    inv.assert_unchanged([nodes, edges], copies)

    assert sorted(nodes_dual["edgeID"]) == sorted(edges["edgeID"])
    assert list(nodes_dual.index) == list(nodes_dual["edgeID"]), "dual nodes not indexed by edgeID"
    centroid = dict(zip(edges["edgeID"], edges.geometry.centroid, strict=True))
    for eid, point in zip(nodes_dual["edgeID"], nodes_dual.geometry, strict=True):
        assert point.equals_exact(centroid[eid], 1e-9)

    moves = _allowed_moves(edges, oneway)
    expected = {frozenset(move) for move in moves}
    found = Counter(
        frozenset((u, v)) for u, v in zip(edges_dual["u"], edges_dual["v"], strict=True)
    )
    assert all(count == 1 for count in found.values()), "a pair of streets has two dual edges"
    assert set(found) == expected, (
        f"missing {list(expected - set(found))[:3]}, extra {list(set(found) - expected)[:3]}"
    )
    for u, v, flag in zip(edges_dual["u"], edges_dual["v"], edges_dual["oneway"], strict=True):
        assert (u, v) in moves, f"dual edge {u}->{v} points against the only allowed move"
        assert flag == (0 if (v, u) in moves else 1)

    length = dict(zip(edges["edgeID"], edges["length"], strict=True))
    assert np.allclose(
        edges_dual["length"],
        [
            (length[u] + length[v]) / 2
            for u, v in zip(edges_dual["u"], edges_dual["v"], strict=True)
        ],
    )
    assert ((edges_dual["rad"] >= 0) & (edges_dual["rad"] <= np.pi + 1e-12)).all()
    assert np.allclose(np.degrees(edges_dual["rad"]), edges_dual["deg"])
    for u, v, line in zip(edges_dual["u"], edges_dual["v"], edges_dual.geometry, strict=True):
        assert line.coords[0] == centroid[u].coords[0] and line.coords[-1] == centroid[v].coords[0]

    graph = ci.dual_graph_from_gdf(nodes_dual, edges_dual)
    assert set(graph.nodes) == set(edges["edgeID"])
    assert graph.number_of_edges() == len(edges_dual)


@pytest.mark.parametrize("shape", SHAPES)
def test_dual_gdf_does_not_depend_on_the_layout(shape):
    def signature(nodes, edges):
        _, edges_dual = ci.dual_gdf(nodes, edges, cat.CRS)
        geometry = dict(zip(edges["edgeID"], edges.geometry, strict=True))
        return sorted(
            (
                min(geometry[u].wkb, geometry[v].wkb),
                max(geometry[u].wkb, geometry[v].wkb),
                round(rad, 9),
            )
            for u, v, rad in zip(edges_dual["u"], edges_dual["v"], edges_dual["rad"], strict=True)
        )

    reference = signature(*cat.network_in(shape, "id_index"))
    for layout in LAYOUTS[1:]:
        assert signature(*cat.network_in(shape, layout)) == reference, layout


@pytest.mark.parametrize("shape", SHAPES)
def test_the_dual_graph_of_a_clean_network_suits_geomason(shape):
    nodes, edges = ci.clean_network(*cat.network_in(shape, "range_index"), fix_topology=True)
    nodes_dual, edges_dual = ci.dual_gdf(nodes, edges, cat.CRS)
    points = Counter((p.x, p.y) for p in nodes_dual.geometry)
    assert all(count == 1 for count in points.values()), "two dual nodes share a point"
    junctions = Counter((p.x, p.y) for p in nodes.geometry)
    assert all(count == 1 for count in junctions.values()), "two junctions share a point"
