"""Contracts of network building and cleaning, over every shape and layout of the catalogue.

Each cleaning step, and ``clean_network`` with each set of options, must:

- leave the caller's frames as they were;
- return a valid network (see ``invariants.assert_valid_network``), 3D where the input was;
- put nodes only on vertices of the input, never a midpoint or any other new point;
- keep a node's ID wherever a node of the input stood on the same point;
- give the same network whatever the input's index, IDs or row order;
- return an empty network for an empty one;
- leave a network that is already clean as it is;

and ``clean_network`` must in addition be idempotent, lose no street that no option asked it to
drop, invent none, and deliver what each option promises (no self-loops, no islands, no dead
ends).
"""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import pytest

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

SHAPES = list(cat.SHAPES)
LAYOUTS = list(cat.LAYOUTS)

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

# One step at a time: name -> call(nodes, edges) -> (nodes, edges).
STEPS = {
    "fix_network_topology": ci.fix_network_topology,
    "fix_fake_self_loops": ci.fix_fake_self_loops,
    "simplify_graph": ci.simplify_graph,
    "clean_duplicate_nodes": ci.clean_duplicate_nodes,
    "clean_duplicate_edges": ci.clean_duplicate_edges,
    "clean_same_vertices_edges": ci.clean_same_vertices_edges,
    "fix_dead_ends": ci.fix_dead_ends,
    "remove_disconnected_islands": ci.remove_disconnected_islands,
    "correct_edge_geometries": lambda nodes, edges: (
        nodes,
        ci.correct_edge_geometries(nodes, edges),
    ),
}
# Steps that only drop what is not needed may leave nodes whose edges they dropped to the caller.
ORPHANS_ALLOWED = {"remove_disconnected_islands"}

pytestmark = pytest.mark.timeout(120)


def _assert_ids_kept(nodes_out, nodes_in):
    """A node on the point of an input node carries that node's ID (or, after merging, one of
    the IDs of the input nodes on that point)."""
    by_point: dict[tuple, set] = {}
    for node_id, point in zip(nodes_in["nodeID"], nodes_in.geometry, strict=True):
        by_point.setdefault((point.x, point.y), set()).add(node_id)
    for node_id, point in zip(nodes_out["nodeID"], nodes_out.geometry, strict=True):
        ids = by_point.get((point.x, point.y))
        if ids is not None:
            assert node_id in ids, f"node at {point.x, point.y} was {sorted(ids)}, is now {node_id}"
        else:
            assert node_id not in set(nodes_in["nodeID"]), (
                f"a new node reuses the ID {node_id} of another input node"
            )


def _check_result(nodes_in, edges_in, nodes_out, edges_out, shape, *, orphans_allowed=False):
    inv.assert_valid_network(
        nodes_out,
        edges_out,
        cat.CRS,
        three_d=shape in cat.THREE_D_SHAPES,
        orphans_allowed=orphans_allowed,
    )
    inv.assert_no_new_points(nodes_out, edges_in)
    _assert_ids_kept(nodes_out, nodes_in)


# --- network_from_lines ---------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
def test_network_from_lines(shape):
    lines = cat.SHAPES[shape]()
    copies = inv.snapshot(lines)
    other = [c for c in lines.columns if c != "geometry"]
    nodes, edges = ci.network_from_lines(lines, cat.CRS, other_columns=other)
    inv.assert_unchanged([lines], copies)
    inv.assert_valid_network(nodes, edges, cat.CRS, three_d=shape in cat.THREE_D_SHAPES)
    assert len(edges) == len(lines), "a line was dropped or added"
    inv.assert_no_new_points(nodes, lines)
    for column in other:
        assert column in edges.columns, f"{column!r} was not carried over"


def test_network_from_lines_empty():
    lines = cat.lines_grid().iloc[:0]
    nodes, edges = ci.network_from_lines(lines, cat.CRS)
    assert nodes.empty and edges.empty
    assert nodes.crs == cat.CRS and edges.crs == cat.CRS


# --- each cleaning step ---------------------------------------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("step", list(STEPS))
def test_cleaning_step(step, shape, layout):
    nodes, edges = cat.network_in(shape, layout)
    copies = inv.snapshot(nodes, edges)
    nodes_out, edges_out = STEPS[step](nodes, edges)
    inv.assert_unchanged([nodes, edges], copies)
    _check_result(
        nodes, edges, nodes_out, edges_out, shape, orphans_allowed=step in ORPHANS_ALLOWED
    )
    inv.assert_index_convention(nodes_out, "nodeID", original=nodes)
    inv.assert_index_convention(edges_out, "edgeID", original=edges)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("step", list(STEPS))
def test_cleaning_step_does_not_depend_on_the_layout(step, shape):
    reference = inv.network_signature(*STEPS[step](*cat.network_in(shape, "id_index")))
    for layout in LAYOUTS[1:]:
        result = inv.network_signature(*STEPS[step](*cat.network_in(shape, layout)))
        assert result == reference, f"{layout} gives another network"


@pytest.mark.parametrize("step", list(STEPS))
def test_cleaning_step_on_an_empty_network(step):
    nodes, edges = cat.empty_network()
    nodes_out, edges_out = STEPS[step](nodes, edges)
    assert nodes_out.empty and edges_out.empty


@pytest.mark.parametrize("shape", cat.CLEAN_SHAPES)
@pytest.mark.parametrize("step", list(STEPS))
def test_cleaning_step_leaves_a_clean_network_as_it_is(step, shape):
    nodes, edges = cat.network_in(shape, "id_index")
    nodes_out, edges_out = STEPS[step](nodes, edges)
    assert sorted(nodes_out["nodeID"]) == sorted(nodes["nodeID"])
    assert sorted(edges_out["edgeID"]) == sorted(edges["edgeID"])
    assert inv.network_signature(nodes_out, edges_out) == inv.network_signature(nodes, edges)


# --- clean_network --------------------------------------------------------------------------


def _clean(shape, layout, options):
    return ci.clean_network(*cat.network_in(shape, layout), **CLEAN_OPTIONS[options])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("options", list(CLEAN_OPTIONS))
def test_clean_network(options, shape, layout):
    nodes, edges = cat.network_in(shape, layout)
    copies = inv.snapshot(nodes, edges)
    nodes_out, edges_out = ci.clean_network(nodes, edges, **CLEAN_OPTIONS[options])
    inv.assert_unchanged([nodes, edges], copies)
    _check_result(nodes, edges, nodes_out, edges_out, shape)
    inv.assert_index_convention(nodes_out, "nodeID", always_ids=True)
    inv.assert_index_convention(edges_out, "edgeID", always_ids=True)

    opts = {
        "dead_ends": False,
        "remove_islands": True,
        "self_loops": True,
        **CLEAN_OPTIONS[options],
    }
    graph = nx.MultiGraph()
    graph.add_nodes_from(nodes_out["nodeID"])
    graph.add_edges_from(zip(edges_out["u"], edges_out["v"], strict=True))
    if opts["self_loops"]:
        assert not (edges_out["u"] == edges_out["v"]).any(), "a self-loop is left"
    if opts["remove_islands"] and len(nodes_out):
        assert nx.is_connected(graph), "an island is left"
    if opts["dead_ends"]:
        for component in nx.connected_components(graph):
            sub = graph.subgraph(component)
            if nx.cycle_basis(nx.Graph(sub)) or any(u == v for u, v in sub.edges()):
                dead = [n for n in component if graph.degree(n) == 1]
                assert not dead, f"dead ends left: {dead[:5]}"


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("options", list(CLEAN_OPTIONS))
def test_clean_network_does_not_depend_on_the_layout(options, shape):
    reference = inv.network_signature(*_clean(shape, "id_index", options))
    for layout in LAYOUTS[1:]:
        assert inv.network_signature(*_clean(shape, layout, options)) == reference, layout


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("options", list(CLEAN_OPTIONS))
def test_clean_network_is_idempotent(options, shape):
    nodes, edges = _clean(shape, "id_index", options)
    again_nodes, again_edges = ci.clean_network(nodes, edges, **CLEAN_OPTIONS[options])
    assert sorted(again_nodes["nodeID"]) == sorted(nodes["nodeID"])
    assert sorted(again_edges["edgeID"]) == sorted(edges["edgeID"])
    assert inv.network_signature(again_nodes, again_edges) == inv.network_signature(nodes, edges)


@pytest.mark.parametrize("shape", SHAPES)
def test_clean_network_loses_and_invents_no_street(shape):
    """With nothing asked to be dropped, every input street is still there (within the tolerance
    of a street mapped twice) and every output street was in the input."""
    nodes, edges = cat.network_in(shape, "id_index")
    nodes_out, edges_out = ci.clean_network(nodes, edges, **CLEAN_OPTIONS["keep_all_streets"])
    tolerance = 5.0 + 1e-6
    kept = edges[edges["highway"] != "elevator"] if "highway" in edges.columns else edges
    near_output = edges_out.geometry.union_all().buffer(tolerance)
    lost = {
        eid: round(line.difference(near_output).length, 3)
        for eid, line in zip(kept["edgeID"], kept.geometry, strict=True)
        if line.difference(near_output).length > 1e-6
    }
    assert not lost, f"streets lost (edgeID: metres): {lost}"
    near_input = edges.geometry.union_all().buffer(tolerance)
    invented = [
        eid
        for eid, line in zip(edges_out["edgeID"], edges_out.geometry, strict=True)
        if line.difference(near_input).length > 1e-6
    ]
    assert not invented, f"streets not in the input: {invented[:5]}"


@pytest.mark.parametrize("shape", SHAPES)
def test_clean_network_keeps_the_nodes_it_is_asked_to(shape):
    nodes, edges = cat.network_in(shape, "id_index")
    keep = list(nodes["nodeID"].iloc[:: max(1, len(nodes) // 4)])
    nodes_out, _ = ci.clean_network(
        nodes, edges, dead_ends=True, fix_topology=True, nodes_to_keep_regardless=keep
    )
    connected = set(nodes_out["nodeID"])
    # A protected node is kept unless it is on an island, which goes as a whole: only nodes of a
    # component larger than every other are certain to stay.
    components = sorted(nx.connected_components(ci.graph_from_gdf(nodes, edges)), key=len)
    if len(components) > 1 and len(components[-1]) == len(components[-2]):
        components = []
    main = components[-1] if components else set()
    missing = [n for n in keep if n in main and n not in connected]
    assert not missing, f"protected nodes dropped: {missing}"


def test_clean_network_on_an_empty_network():
    nodes, edges = ci.clean_network(*cat.empty_network())
    assert nodes.empty and edges.empty


# --- consolidate_nodes / consolidate_edges ----------------------------------------------------


@pytest.mark.parametrize("tolerance", [15.0, 60.0])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_consolidate_nodes(shape, layout, tolerance):
    """Every input node in exactly one consolidated node, every member within ``tolerance`` of
    every other, the network still valid, and a street lost only where its two ends merged."""
    nodes, edges = ci.clean_network(*cat.network_in(shape, layout), self_loops=False)
    nodes, edges = cat.LAYOUTS[layout](nodes, edges)
    copies = inv.snapshot(nodes, edges)
    out_nodes, out_edges = ci.consolidate_nodes(
        nodes, edges, consolidate_edges_too=True, tolerance=tolerance
    )
    inv.assert_unchanged([nodes, edges], copies)
    inv.assert_valid_network(
        out_nodes, out_edges, cat.CRS, three_d=shape in cat.THREE_D_SHAPES, orphans_allowed=True
    )
    members = [n for group in out_nodes["old_nodeID"] for n in group]
    assert sorted(members) == sorted(nodes["nodeID"]), "a node is in no cluster, or in two"
    point = dict(zip(nodes["nodeID"], nodes.geometry, strict=True))
    for group in out_nodes["old_nodeID"]:
        for a, b in combinations(group, 2):
            assert point[a].distance(point[b]) <= tolerance + 1e-9
    cluster = {
        n: k
        for k, group in zip(out_nodes["nodeID"], out_nodes["old_nodeID"], strict=True)
        for n in group
    }
    for eid, u, v in zip(edges["edgeID"], edges["u"], edges["v"], strict=True):
        if cluster[u] != cluster[v] or u == v:
            assert eid in set(out_edges["edgeID"]) or _same_line(edges, eid, out_edges, cluster), (
                f"edge {eid} was dropped though its ends did not merge"
            )


def _same_line(edges, eid, out_edges, cluster):
    """Whether edge ``eid`` was dropped as another edge's twin (both ends merged into the same
    clusters and no inner vertex)."""
    row = edges.set_index("edgeID").loc[eid]
    if len(row.geometry.coords) > 2:
        return False
    ends = {cluster[row["u"]], cluster[row["v"]]}
    return any({u, v} == ends for u, v in zip(out_edges["u"], out_edges["v"], strict=True))


@pytest.mark.parametrize("shape", SHAPES)
def test_consolidate_nodes_does_not_depend_on_the_layout(shape):
    def signature(layout):
        nodes, edges = ci.clean_network(*cat.network_in(shape, layout))
        nodes, edges = cat.LAYOUTS[layout](nodes, edges)
        out_nodes, out_edges = ci.consolidate_nodes(nodes, edges, True, tolerance=40.0)
        return inv.network_signature(out_nodes, out_edges)

    reference = signature("id_index")
    for layout in LAYOUTS[1:]:
        assert signature(layout) == reference, layout
