"""Contracts of ``StreetNetwork``, over every shape and layout of the catalogue.

A ``StreetNetwork``:

- is made from any network ``network_from_lines`` builds, in any layout, without changing the
  caller's frames; it keeps the same network, indexed by ID, with ``x``/``y``/``length`` in step
  with the geometry;
- refuses a pair that is not a network (see ``BREAKS``), with a ``SchemaError``;
- comes back the same from a GeoPackage;
- is clean, with given options, exactly when ``clean_network`` with those options leaves it as it
  is, and ``clean_network`` always returns a network clean with the options it was given.

Every network function that takes the pair takes a ``StreetNetwork`` too, and answers with the
network the pair's answer makes (or, for the graph functions, the same answer).
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Point

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

SHAPES = list(cat.SHAPES)
LAYOUTS = list(cat.LAYOUTS)

pytestmark = pytest.mark.timeout(120)


def _frames_equal(left, right):
    pd.testing.assert_frame_equal(left.nodes, right.nodes)
    pd.testing.assert_frame_equal(left.edges, right.edges)


# --- making one -----------------------------------------------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_made_from_any_network(shape, layout):
    nodes, edges = cat.network_in(shape, layout)
    copies = inv.snapshot(nodes, edges)
    network = ci.StreetNetwork(nodes, edges)
    inv.assert_unchanged([nodes, edges], copies)
    inv.assert_valid_network(
        network.nodes, network.edges, cat.CRS, three_d=shape in cat.THREE_D_SHAPES
    )
    inv.assert_index_convention(network.nodes, "nodeID", always_ids=True)
    inv.assert_index_convention(network.edges, "edgeID", always_ids=True)
    assert inv.network_signature(*network) == inv.network_signature(nodes, edges)
    assert sorted(network.nodes["nodeID"]) == sorted(nodes["nodeID"])
    assert sorted(network.edges["edgeID"]) == sorted(edges["edgeID"])
    assert network.crs == cat.CRS


def test_made_from_an_empty_network():
    network = ci.StreetNetwork(*cat.empty_network())
    assert network.nodes.empty and network.edges.empty
    assert network.is_clean()


def test_columns_that_repeat_the_geometry_are_brought_in_step():
    nodes, edges = cat.network_in("grid", "range_index")
    nodes, edges = nodes.copy(), edges.copy()
    nodes["x"], nodes["y"], edges["length"] = 0.0, 0.0, -1.0
    network = ci.StreetNetwork(nodes, edges)
    inv.assert_valid_network(network.nodes, network.edges, cat.CRS)
    inv.assert_index_convention(network.nodes, "nodeID", always_ids=True)


def _no_crs(frame):
    return gpd.GeoDataFrame(
        frame.drop(columns="geometry"),
        geometry=gpd.GeoSeries(list(frame.geometry), index=frame.index),
    )


def _set(frame, row, column, value):
    frame = frame.copy()
    frame.loc[frame.index[row], column] = value
    return frame


def _moved_end(edges):
    line = edges.geometry.iloc[0]
    coords = list(line.coords)
    coords[-1] = (coords[-1][0] + 1e-9, *coords[-1][1:])
    return _set(edges, 0, "geometry", LineString(coords))


# Pairs that are not a network: name -> (nodes, edges) -> (nodes, edges).
BREAKS = {
    "nodes not a GeoDataFrame": lambda n, e: (pd.DataFrame(n), e),
    "no nodeID": lambda n, e: (n.drop(columns="nodeID"), e),
    "no u": lambda n, e: (n, e.drop(columns="u")),
    "repeated nodeID": lambda n, e: (_set(n, 1, "nodeID", n["nodeID"].iloc[0]), e),
    "repeated edgeID": lambda n, e: (n, _set(e, 1, "edgeID", e["edgeID"].iloc[0])),
    "float edgeID": lambda n, e: (n, e.astype({"edgeID": "float64"})),
    "u not a node": lambda n, e: (n, _set(e, 0, "u", 10**9)),
    "an end off its node": lambda n, e: (n, _moved_end(e)),
    "edge reversed against u, v": lambda n, e: (
        n,
        _set(e, 0, "geometry", LineString(list(e.geometry.iloc[0].coords)[::-1])),
    ),
    "a MultiLineString edge": lambda n, e: (
        n,
        _set(e, 0, "geometry", MultiLineString([e.geometry.iloc[0]])),
    ),
    "a node that is not a Point": lambda n, e: (
        _set(n, 0, "geometry", n.geometry.iloc[0].buffer(1)),
        e,
    ),
    "nodes without a CRS": lambda n, e: (_no_crs(n), e),
    "frames in different CRSs": lambda n, e: (n.to_crs(3857), e),
}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("brk", list(BREAKS))
def test_refuses_what_is_not_a_network(brk, layout):
    nodes, edges = cat.network_in("grid", layout)
    with pytest.raises(ci.SchemaError):
        ci.StreetNetwork(*BREAKS[brk](nodes, edges))


def test_check_finds_a_network_changed_in_place():
    network = ci.StreetNetwork(*cat.network_in("grid", "id_index"))
    network.check()
    network.edges.loc[network.edges.index[0], "u"] = 10**9
    with pytest.raises(ci.SchemaError):
        network.check()


@pytest.mark.parametrize("shape", SHAPES)
def test_comes_back_the_same_from_a_geopackage(shape, tmp_path):
    nodes, edges = cat.network_in(shape, "sparse_ids")
    lists = [[], [3, None], [1, 2]]
    edges = edges.assign(a_rivers=[lists[k % 3] for k in range(len(edges))])
    network = ci.StreetNetwork(nodes, edges)
    path = str(tmp_path / "network.gpkg")
    network.to_file(path)
    back = ci.StreetNetwork.from_file(path)
    assert inv.network_signature(*back) == inv.network_signature(*network)
    for frame, again, name in zip(network, back, ("nodes", "edges"), strict=True):
        assert list(frame.index) == list(again.index)
        inv.assert_same_after_geopackage(frame, again, name=name)


def test_made_from_lines():
    lines = cat.SHAPES["grid"]()
    network = ci.StreetNetwork.from_lines(lines, crs=cat.CRS)
    nodes, edges = ci.network_from_lines(lines, cat.CRS)
    _frames_equal(network, ci.StreetNetwork(nodes, edges))


# --- clean or not ---------------------------------------------------------------------------


def _with_shared_point(n, e):
    """A second node on node 0's point, with one of node 0's edges moved to it."""
    extra = n.iloc[[0]].copy()
    extra["nodeID"] = new = n["nodeID"].max() + 1
    e = e.copy()
    first = e.index[e["u"] == n["nodeID"].iloc[0]][0]
    e.loc[first, "u"] = new
    return pd.concat([n, extra]), e


def _with_orphan(n, e):
    extra = n.iloc[[0]].copy()
    extra["nodeID"] = n["nodeID"].max() + 1
    extra["geometry"] = [Point(-5000.0, -5000.0)]
    return pd.concat([n, extra]), e


def _with_flat_edge(n, e):
    extra = e.iloc[[0]].copy()
    node = n.iloc[0]
    extra["edgeID"] = e["edgeID"].max() + 1
    extra["u"] = extra["v"] = node["nodeID"]
    extra["geometry"] = [LineString([node.geometry, node.geometry])]
    return n, pd.concat([e, extra])


def _with_elevator(n, e):
    """An elevator beside a street, between its two nodes, far enough not to be the same street:
    removing it is the only change."""
    extra = e.iloc[[0]].copy()
    start, end = (n.loc[n["nodeID"] == e[side].iloc[0]].geometry.iloc[0] for side in ("u", "v"))
    bend = Point((start.x + end.x) / 2 + 30.0, (start.y + end.y) / 2 + 30.0)
    extra["edgeID"] = e["edgeID"].max() + 1
    extra["geometry"] = [LineString([start, bend, end])]
    e = e.assign(highway="residential")
    extra["highway"] = "elevator"
    return n, pd.concat([e, extra])


UNCLEAN = {
    "two nodes on one point": _with_shared_point,
    "a node without an edge": _with_orphan,
    "an edge of zero length": _with_flat_edge,
    "an elevator": _with_elevator,
}


@pytest.mark.parametrize("shape", cat.CLEAN_SHAPES)
@pytest.mark.parametrize("problem", list(UNCLEAN))
def test_is_clean_says_what_is_not(problem, shape):
    clean = ci.StreetNetwork(*cat.network_in(shape, "id_index"))
    assert clean.is_clean(), clean.clean_problems()
    dirty = ci.StreetNetwork(*UNCLEAN[problem](*cat.network_in(shape, "id_index")))
    assert not dirty.is_clean()
    assert dirty.clean_problems()


CLEAN_OPTIONS = {
    "default": {},
    "everything": {
        "dead_ends": True,
        "remove_islands": True,
        "fix_topology": True,
        "self_loops": True,
    },
    "keep_all_streets": {"remove_islands": False, "self_loops": False, "fix_topology": True},
    "preserve_direction": {"preserve_direction": True, "fix_topology": True},
    "no_same_vertices": {"same_vertices_edges": False},
}


def _same_network(left, right):
    """The same nodes and edges: IDs, ends and geometries (attributes may differ in dtype)."""
    if set(left.nodes["nodeID"]) != set(right.nodes["nodeID"]):
        return False
    if set(left.edges["edgeID"]) != set(right.edges["edgeID"]):
        return False
    edges = right.edges.loc[left.edges.index]
    return (
        (left.edges["u"] == edges["u"]).all()
        and (left.edges["v"] == edges["v"]).all()
        and (left.edges.geometry.to_wkb() == edges.geometry.to_wkb()).all()
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("options", list(CLEAN_OPTIONS))
def test_clean_network_returns_a_clean_network(options, shape, layout):
    network = ci.StreetNetwork(*cat.network_in(shape, layout))
    cleaned = ci.clean_network(network, **CLEAN_OPTIONS[options])
    assert isinstance(cleaned, ci.StreetNetwork)
    assert cleaned.is_clean(**CLEAN_OPTIONS[options]), cleaned.clean_problems(
        **CLEAN_OPTIONS[options]
    )


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("options", list(CLEAN_OPTIONS))
def test_is_clean_exactly_when_clean_network_changes_nothing(options, shape):
    for network in (
        ci.StreetNetwork(*cat.network_in(shape, "sparse_ids")),
        ci.clean_network(ci.StreetNetwork(*cat.network_in(shape, "sparse_ids"))),
    ):
        unchanged = _same_network(network, ci.clean_network(network, **CLEAN_OPTIONS[options]))
        assert network.is_clean(**CLEAN_OPTIONS[options]) == unchanged
        assert bool(network.clean_problems(**CLEAN_OPTIONS[options])) == (not unchanged)


# --- every network function takes one ------------------------------------------------------


def _districts(nodes, edges):
    nodes, edges = nodes.copy(), edges.copy()
    middle = nodes.geometry.x.median()
    nodes["district"] = (nodes.geometry.x >= middle).astype(int)
    edges["district"] = (edges.geometry.centroid.x >= middle).astype(int)
    return nodes, edges


# name -> (function, keyword arguments, what it returns for the pair)


def _quiet(function):
    """``function`` without its deprecation warning (find_gateways and amend_nodes_membership
    moved to PedSimCity, test_deprecations checks the warning)."""

    def call(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return function(*args, **kwargs)

    return call


CALLS = {
    "fix_network_topology": (ci.fix_network_topology, {}, "network"),
    "fix_fake_self_loops": (ci.fix_fake_self_loops, {}, "network"),
    "simplify_graph": (ci.simplify_graph, {"preserve_direction": True}, "network"),
    "clean_duplicate_nodes": (ci.clean_duplicate_nodes, {}, "network"),
    "clean_duplicate_edges": (ci.clean_duplicate_edges, {}, "network"),
    "clean_same_vertices_edges": (ci.clean_same_vertices_edges, {}, "network"),
    "fix_dead_ends": (ci.fix_dead_ends, {}, "network"),
    "remove_disconnected_islands": (ci.remove_disconnected_islands, {}, "network"),
    "clean_network": (ci.clean_network, {"dead_ends": True}, "network"),
    "consolidate_nodes": (
        ci.consolidate_nodes,
        {"consolidate_edges_too": True, "tolerance": 5},
        "network",
    ),
    "correct_edge_geometries": (ci.correct_edge_geometries, {}, "edges"),
    "districts_to_nodes_from_edges": (
        ci.regions._districts_to_nodes_from_edges,
        {"column": "district"},
        "nodes",
    ),
    "districts_to_edges_from_nodes": (
        ci.regions._districts_to_edges_from_nodes,
        {"column": "district"},
        "edges",
    ),
    "find_gateways": (_quiet(ci.find_gateways), {"column": "district"}, "nodes"),
    "amend_nodes_membership": (
        _quiet(ci.amend_nodes_membership),
        {"column": "district", "min_size_district": 2},
        "nodes",
    ),
}
# The graph functions answer the same, whichever they are given.
GRAPH_CALLS = {
    "graph_from_gdf": (ci.graph_from_gdf, {}),
    "graph_from_gdf multi": (ci.graph_from_gdf, {"multi": True}),
}
# amend_nodes_membership needs one connected network.
CONNECTED_ONLY = {"amend_nodes_membership"}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("call", list(CALLS))
def test_function_takes_a_network(call, shape):
    if call in CONNECTED_ONLY and shape not in cat.CLEAN_SHAPES:
        pytest.skip("needs a connected network")
    function, kwargs, returns = CALLS[call]
    nodes, edges = _districts(*cat.network_in(shape, "sparse_ids"))
    network = ci.StreetNetwork(nodes, edges)
    copies = inv.snapshot(*network)
    answer = function(network, **kwargs)
    inv.assert_unchanged(list(network), copies)
    assert isinstance(answer, ci.StreetNetwork)

    pair = function(network.nodes, network.edges, **kwargs)
    expected = {
        "network": lambda: ci.StreetNetwork(*pair),
        "nodes": lambda: ci.StreetNetwork(pair, network.edges),
        "edges": lambda: ci.StreetNetwork(network.nodes, pair),
    }[returns]()
    _frames_equal(answer, expected)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("call", list(GRAPH_CALLS))
def test_graph_function_takes_a_network(call, shape):
    function, kwargs = GRAPH_CALLS[call]
    network = ci.StreetNetwork(*cat.network_in(shape, "sparse_ids"))
    assert nx.utils.graphs_equal(
        function(network, **kwargs), function(network.nodes, network.edges, **kwargs)
    )


def test_dual_gdf_takes_a_network():
    network = ci.StreetNetwork(*cat.network_in("grid", "id_index"))
    answer = ci.dual_gdf(network, crs=cat.CRS)
    for got, want in zip(answer, ci.dual_gdf(*network, crs=cat.CRS), strict=True):
        pd.testing.assert_frame_equal(got, want)


def test_a_network_stands_for_both_frames():
    network = ci.StreetNetwork(*cat.network_in("grid", "id_index"))
    with pytest.raises(TypeError, match="by name"):
        ci.clean_network(network, True)
    with pytest.raises(TypeError, match="by name"):
        ci.clean_network(network, network.edges)
    with pytest.raises(ValueError, match="consolidate_edges_too"):
        ci.consolidate_nodes(network, consolidate_edges_too=False)
    nodes, edges = network
    assert nodes is network.nodes and edges is network.edges


def test_moving_a_node_breaks_the_network():
    nodes, edges = cat.network_in("grid", "id_index")
    nodes = _set(nodes, 0, "geometry", affinity.translate(nodes.geometry.iloc[0], 1.0))
    with pytest.raises(ci.SchemaError, match="exactly"):
        ci.StreetNetwork(nodes, edges)
    repaired = ci.StreetNetwork(nodes, ci.correct_edge_geometries(nodes, edges))
    inv.assert_valid_network(repaired.nodes, repaired.edges, cat.CRS)
