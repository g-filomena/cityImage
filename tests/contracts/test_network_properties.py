"""Network cleaning on random networks: the contracts of ``test_network_contracts`` on shapes
nobody wrote down.

A network is drawn as a grid of junctions with streets missing, then roughened the ways OSM and
street files are: streets cut into several ways, mapped twice a little apart, dead-end spurs, a
long way crossing others at their junctions without being cut there, crescents between two
neighbouring junctions, one-way streets drawn either way, heights. It is cleaned with random
options and handed over in a random layout (index, IDs, row order).
"""

from __future__ import annotations

import math
import os

import geopandas as gpd
import networkx as nx
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from shapely.geometry import LineString

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

# The limit covers a whole property, every example: none for the long profiles.
_LONG = os.environ.get("HYPOTHESIS_PROFILE") in ("thorough", "noshrink")
pytestmark = pytest.mark.timeout(0 if _LONG else 600)


def _lines(*lines, oneway=None):
    """Street lines as a frame, for an explicit example."""
    return gpd.GeoDataFrame(
        {
            "name": [f"s{k}" for k in range(len(lines))],
            "highway": "residential",
            "oneway": oneway or [False] * len(lines),
        },
        geometry=[LineString(line) for line in lines],
        crs=cat.CRS,
    )


@st.composite
def street_lines(draw):
    n = draw(st.integers(2, 5))
    size = draw(st.sampled_from([40.0, 100.0]))
    grid = []
    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                grid.append(((i, j), (i + 1, j)))
            if j + 1 < n:
                grid.append(((i, j), (i, j + 1)))
    kept = [edge for edge in grid if draw(st.booleans()) or draw(st.booleans())]
    if not kept:
        kept = grid[:1]

    def xy(node):
        return (node[0] * size, node[1] * size)

    lines = []
    for a, b in kept:
        (x0, y0), (x1, y1) = xy(a), xy(b)
        roughness = draw(st.sampled_from(["plain", "cut", "twice", "crescent", "reversed"]))
        if roughness == "cut":
            k = draw(st.integers(2, 4))
            points = [(x0 + (x1 - x0) * t / k, y0 + (y1 - y0) * t / k) for t in range(k + 1)]
            lines += [[points[t], points[t + 1]] for t in range(k)]
        elif roughness == "twice":
            lines.append([(x0, y0), (x1, y1)])
            offset = draw(st.floats(0.1, 3.0))
            mid = (
                (x0 + x1) / 2 + offset * (y1 - y0) / size,
                (y0 + y1) / 2 + offset * (x0 - x1) / size,
            )
            lines.append([(x0, y0), mid, (x1, y1)])
        elif roughness == "crescent":
            lines.append([(x0, y0), (x1, y1)])
            centre, radius = ((x0 + x1) / 2, (y0 + y1) / 2), size / 2
            start = math.atan2(y0 - centre[1], x0 - centre[0])
            arc = [
                (
                    centre[0] + radius * math.cos(start + math.pi * t / 8),
                    centre[1] + radius * math.sin(start + math.pi * t / 8),
                )
                for t in range(9)
            ]
            arc[0], arc[-1] = (x0, y0), (x1, y1)
            lines.append(arc)
        elif roughness == "reversed":
            lines.append([(x1, y1), (x0, y0)])
        else:
            lines.append([(x0, y0), (x1, y1)])

    for _ in range(draw(st.integers(0, 3))):  # dead-end spurs
        a = draw(st.sampled_from(kept))[0]
        x, y = xy(a)
        dx, dy = draw(st.sampled_from([(-0.4, 0.3), (0.3, -0.4), (0.25, 0.25)]))
        lines.append([(x, y), (x + dx * size, y + dy * size)])

    if n >= 3 and draw(st.booleans()):  # a long way through junctions, not cut at them
        j = draw(st.integers(0, n - 1))
        lines.append([xy((i, j)) for i in range(n)])

    if draw(st.booleans()):  # an island
        x = (n + 3) * size
        lines += [[(x, 0), (x + size, 0)], [(x + size, 0), (x + size, size)]]

    oneway = [draw(st.booleans()) for _ in lines]
    if draw(st.booleans()):  # heights
        lines = [[(x, y, round(0.03 * x + 0.01 * y, 3)) for x, y in line] for line in lines]
    return gpd.GeoDataFrame(
        {
            "name": [f"s{k}" for k in range(len(lines))],
            "highway": "residential",
            "oneway": oneway,
        },
        geometry=[LineString(line) for line in lines],
        crs=cat.CRS,
    )


options = st.fixed_dictionaries(
    {
        "dead_ends": st.booleans(),
        "remove_islands": st.booleans(),
        "same_vertices_edges": st.booleans(),
        "self_loops": st.booleans(),
        "fix_topology": st.booleans(),
        "preserve_direction": st.booleans(),
    }
)


def _build(lines):
    return ci.network_from_lines(lines, cat.CRS, other_columns=["name", "highway", "oneway"])


@given(lines=street_lines(), opts=options, layout=st.sampled_from(list(cat.LAYOUTS)))
def test_clean_network_on_random_networks(lines, opts, layout):
    nodes, edges = cat.LAYOUTS[layout](*_build(lines))
    three_d = bool(lines.geometry.has_z.any())
    copies = inv.snapshot(nodes, edges)
    nodes_out, edges_out = ci.clean_network(nodes, edges, **opts)
    inv.assert_unchanged([nodes, edges], copies)

    inv.assert_valid_network(nodes_out, edges_out, cat.CRS, three_d=three_d)
    inv.assert_no_new_points(nodes_out, edges)
    inv.assert_index_convention(nodes_out, "nodeID", always_ids=True)
    inv.assert_index_convention(edges_out, "edgeID", always_ids=True)

    graph = nx.MultiGraph()
    graph.add_nodes_from(nodes_out["nodeID"])
    graph.add_edges_from(zip(edges_out["u"], edges_out["v"], strict=True))
    if opts["self_loops"]:
        assert not (edges_out["u"] == edges_out["v"]).any()
    if opts["remove_islands"] and len(nodes_out):
        assert nx.is_connected(graph)

    near_input = edges.geometry.union_all().buffer(5.0 + 1e-6)
    assert all(line.difference(near_input).length < 1e-6 for line in edges_out.geometry), (
        "a street not in the input"
    )

    again = ci.clean_network(nodes_out, edges_out, **opts)
    assert inv.network_signature(*again) == inv.network_signature(nodes_out, edges_out), (
        "a second cleaning changes the network"
    )


@given(lines=street_lines(), opts=options)
# found by the thorough profile: merged pieces of equal length tied on their name, and the tie
# went by ID; the name then chose which copy of a street mapped twice was kept (a one-way over
# two-way pieces), and so whether the next pseudo-node could merge
@example(
    lines=_lines(
        *[
            [(0, 0), (20, 0)],
            [(20, 0), (40, 0)],
            [(0, 40), (20, 40)],
            [(20, 40), (40, 40)],
            [(0, 40), (0, 80)],
            [(40, 40), (40, 80)],
            [(40, 80), (80, 80)],
            [(40, 80), (40, 120)],
            [(40, 120), (80, 120)],
            [(80, 0), (120, 0)],
            [(80, 0), (80, 40)],
            [(80, 40), (120, 40)],
            [(80, 40), (80, 80)],
            [(80, 80), (120, 80)],
            [(80, 80), (80, 120)],
            [(80, 120), (120, 120)],
            [(120, 0), (120, 20)],
            [(120, 20), (120, 40)],
            [(120, 40), (120, 60)],
            [(120, 60), (120, 80)],
            [(120, 80), (120, 100)],
            [(120, 100), (120, 120)],
            [(0, 40), (40, 40), (80, 40), (120, 40)],
        ],
        oneway=[False] * 22 + [True],
    ),
    opts={
        "dead_ends": False,
        "remove_islands": False,
        "same_vertices_edges": True,
        "self_loops": False,
        "fix_topology": False,
        "preserve_direction": True,
    },
)
def test_clean_network_on_random_networks_does_not_depend_on_the_layout(lines, opts):
    nodes, edges = _build(lines)
    reference = inv.network_signature(
        *ci.clean_network(*cat.LAYOUTS["id_index"](nodes, edges), **opts)
    )
    for layout in ("range_index", "sparse_ids", "shuffled"):
        result = inv.network_signature(
            *ci.clean_network(*cat.LAYOUTS[layout](nodes, edges), **opts)
        )
        assert result == reference, (
            f"{layout}: nodes only here {result[0] - reference[0]}, only in id_index "
            f"{reference[0] - result[0]}; edges only here {result[1] - reference[1]}, only in "
            f"id_index {reference[1] - result[1]}; lines {[list(g.coords) for g in lines.geometry]}"
        )


@given(lines=street_lines(), preserve_direction=st.booleans())
def test_simplify_graph_loses_no_name(lines, preserve_direction):
    # merging joins names (every one, once, with "; "), never drops one: it removes no street
    nodes, edges = _build(lines)
    _, out = ci.simplify_graph(nodes, edges, preserve_direction=preserve_direction)

    def names(frame):
        return sorted(part for value in frame["name"].dropna() for part in value.split("; "))

    assert names(out) == names(edges)
    assert all(len(set(v.split("; "))) == len(v.split("; ")) for v in out["name"].dropna())


@given(lines=street_lines())
def test_clean_network_keeping_everything_loses_no_street(lines):
    nodes, edges = _build(lines)
    nodes_out, edges_out = ci.clean_network(
        nodes, edges, remove_islands=False, self_loops=False, dead_ends=False, fix_topology=True
    )
    near_output = edges_out.geometry.union_all().buffer(5.0 + 1e-6)
    lost = [
        eid
        for eid, line in zip(edges["edgeID"], edges.geometry, strict=True)
        if line.difference(near_output).length > 1e-6
    ]
    assert not lost, f"streets lost: {lost}"


@given(lines=street_lines(), tolerance=st.sampled_from([5.0, 15.0, 30.0]))
# found by the thorough profile: cleaning leaves one 20 m spur, whose ends merge into a node
# with no street
@example(
    lines=_lines(
        [(0, 0), (40, 0)],
        [(0, 0), (0, 40)],
        [(0, 40), (40, 40)],
        [(40, 0), (40, 20)],
        [(40, 20), (40, 40)],
        [(0, 0), (-16, 12)],
    ),
    tolerance=30.0,
)
def test_consolidate_nodes_on_random_networks(lines, tolerance):
    nodes, edges = ci.clean_network(*_build(lines), fix_topology=True)
    copies = inv.snapshot(nodes, edges)
    out_nodes, out_edges = ci.consolidate_nodes(
        nodes, edges, consolidate_edges_too=True, tolerance=tolerance
    )
    inv.assert_unchanged([nodes, edges], copies)
    inv.assert_valid_network(
        out_nodes, out_edges, cat.CRS, three_d=bool(lines.geometry.has_z.any())
    )
