"""Contracts of the districts.

- ``identify_regions_dual``: every street gets an integer district, except those crossing a barrier
  (``barrier_field``), which get none; the same seed gives the same partition; the partition, as
  sets of streets, does not depend on the input's IDs, index or row order.
- ``identify_regions_primal``: the same, for nodes.
- ``polygonise_partitions``: one valid polygon per district, covering its streets (with the
  convex hull) or lying within reach of them (``blocks=True``); with ``blocks=True`` the
  districts do not overlap and every block of the network at least ``min_block_width`` wide
  lies in one of them.
- ``district_polygons``: the districts tile the area (they cover it and do not overlap); each
  street's centroid lies in its district's polygon; streets without a district are left out;
  the polygons do not depend on the input's IDs, index or row order.
- ``_districts_to_nodes_from_edges``: a node takes the district of one of its nearest streets.
- ``_districts_to_edges_from_nodes``: ``_u``/``_v`` are the ends' districts, ``_uv`` theirs when
  they agree and ``INVALID_DISTRICT`` otherwise.
- ``_find_gateways`` (behind the deprecated ``find_gateways``): exactly the nodes with a neighbour in another district.
- ``_amend_nodes_membership`` (behind the deprecated ``amend_nodes_membership``): afterwards every district has at least ``min_size_district`` nodes
  and is connected; a node of a valid district is left where it was.
- None modifies its input.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pytest
import shapely
from shapely.ops import polygonize_full

import cityImage as ci
from cityImage.regions import INVALID_DISTRICT
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

pytestmark = pytest.mark.timeout(300)
LAYOUTS = list(cat.LAYOUTS)


def _clean_city(layout="id_index"):
    nodes, edges = ci.clean_network(*cat.network("city"), fix_topology=True)
    edges = edges.copy()
    edges["sep_barr"] = edges["highway"] == "primary"
    return cat.LAYOUTS[layout](nodes, edges)


def _dual(nodes, edges):
    nodes_dual, edges_dual = ci.dual_gdf(nodes, edges, cat.CRS)
    return ci.dual_graph_from_gdf(nodes_dual, edges_dual)


def _as_street_sets(edges, column):
    """The partition as a set of frozensets of street geometries, whatever the labels."""
    groups = defaultdict(set)
    for district, line in zip(edges[column], edges.geometry, strict=True):
        if not np.isnan(district):
            groups[district].add(line.wkb)
    return {frozenset(group) for group in groups.values()}


@pytest.mark.parametrize("barriers", [False, True])
@pytest.mark.parametrize("weight", [None, "rad"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_identify_regions(layout, weight, barriers):
    nodes, edges = _clean_city(layout)
    dual = _dual(nodes, edges)
    copies = inv.snapshot(edges)
    field = "sep_barr" if barriers else None
    out = ci.identify_regions_dual(dual, edges, weight=weight, barrier_field=field)
    inv.assert_unchanged([edges], copies)
    column = f"p_{weight or 'topo'}"
    assert sorted(out["edgeID"]) == sorted(edges["edgeID"])
    crossing = out["sep_barr"].to_numpy() if barriers else np.zeros(len(out), bool)
    assert out.loc[~crossing, column].notna().all(), "a street got no district"
    assert out.loc[crossing, column].isna().all(), "a street crossing a barrier got a district"
    known = out[column].dropna()
    assert (known == known.round()).all() and (known >= 0).all()
    again = ci.identify_regions_dual(dual, edges, weight=weight, barrier_field=field)
    assert again[column].equals(out[column]), "the same seed gave another partition"


@pytest.mark.parametrize("weight", [None, "rad"])
def test_identify_regions_does_not_depend_on_the_layout(weight):
    column = f"p_{weight or 'topo'}"
    reference = None
    for layout in LAYOUTS:
        nodes, edges = _clean_city(layout)
        out = ci.identify_regions_dual(_dual(nodes, edges), edges, weight=weight)
        partition = _as_street_sets(out, column)
        if reference is None:
            reference = partition
        assert partition == reference, f"{layout} gives other districts"


def test_identify_regions_primal_does_not_depend_on_the_layout():
    reference = None
    for layout in LAYOUTS:
        nodes, edges = _clean_city(layout)
        out = ci.identify_regions_primal(ci.graph_from_gdf(nodes, edges), nodes)
        groups = defaultdict(set)
        for district, point in zip(out["p_topo"], out.geometry, strict=True):
            groups[district].add(point.wkb)
        partition = {frozenset(g) for g in groups.values()}
        if reference is None:
            reference = partition
        assert partition == reference, f"{layout} gives other districts"


@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_polygonise_partitions(layout, blocks):
    nodes, edges = _clean_city(layout)
    regions = ci.identify_regions_dual(_dual(nodes, edges), edges)
    copies = inv.snapshot(regions)
    polygons = ci.regions._polygonise_partitions(regions, "p_topo", blocks=blocks)
    inv.assert_unchanged([regions], copies)
    assert polygons.crs == cat.CRS
    assert sorted(polygons["p_topo"]) == sorted(regions["p_topo"].dropna().unique())
    assert polygons.geometry.is_valid.all() and not polygons.geometry.is_empty.any()
    assert polygons.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    for district, polygon in zip(polygons["p_topo"], polygons.geometry, strict=True):
        streets = regions.loc[regions["p_topo"] == district].geometry.union_all()
        if blocks:
            assert polygon.distance(streets) == 0
        else:
            assert polygon.buffer(1e-6).covers(streets), f"district {district} leaves out a street"
    if blocks:
        union = polygons.geometry.union_all()
        assert union.area == pytest.approx(polygons.geometry.area.sum(), rel=1e-9, abs=1e-3)
        network = regions.loc[regions["p_topo"].notna()].geometry.union_all()
        for block in shapely.get_parts(polygonize_full(network)[0]):
            if not block.buffer(-10).is_empty:  # min_block_width 20
                assert union.buffer(1e-6).covers(block), "a block is in no district"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_district_to_nodes_from_edges_takes_a_nearest_street(layout):
    nodes, edges = _clean_city(layout)
    regions = ci.identify_regions_dual(_dual(nodes, edges), edges)
    copies = inv.snapshot(nodes, regions)
    out = ci.regions._districts_to_nodes_from_edges(nodes, regions, "p_topo")
    inv.assert_unchanged([nodes, regions], copies)
    assert list(out["nodeID"]) == list(nodes["nodeID"])
    for point, district in zip(out.geometry, out["p_topo"], strict=True):
        distances = regions.geometry.distance(point)
        nearest = regions.loc[np.isclose(distances, distances.min()), "p_topo"]
        assert district in set(nearest), "a node took the district of a street further away"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_district_to_nodes_from_edges_does_not_depend_on_the_layout(layout):
    def by_point(nodes_out):
        return {(p.x, p.y): d for p, d in zip(nodes_out.geometry, nodes_out["p_topo"], strict=True)}

    nodes, edges = _clean_city("id_index")
    regions = ci.identify_regions_dual(_dual(nodes, edges), edges)
    reference = by_point(ci.regions._districts_to_nodes_from_edges(nodes, regions, "p_topo"))
    nodes_l, regions_l = cat.LAYOUTS[layout](nodes, regions)
    assert (
        by_point(ci.regions._districts_to_nodes_from_edges(nodes_l, regions_l, "p_topo"))
        == reference
    )


def _nodes_with_districts(layout):
    nodes, edges = _clean_city(layout)
    regions = ci.identify_regions_dual(_dual(nodes, edges), edges)
    return ci.regions._districts_to_nodes_from_edges(nodes, regions, "p_topo"), edges


@pytest.mark.parametrize("layout", LAYOUTS)
def test_districts_to_edges_from_nodes(layout):
    nodes, edges = _nodes_with_districts(layout)
    copies = inv.snapshot(nodes, edges)
    out = ci.regions._districts_to_edges_from_nodes(nodes, edges, "p_topo")
    inv.assert_unchanged([nodes, edges], copies)
    district = dict(zip(nodes["nodeID"], nodes["p_topo"], strict=True))
    for u, v, du, dv, duv in zip(
        out["u"], out["v"], out["p_topo_u"], out["p_topo_v"], out["p_topo_uv"], strict=True
    ):
        assert (du, dv) == (district[u], district[v])
        assert duv == (du if du == dv else INVALID_DISTRICT)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_find_gateways(layout):
    nodes, edges = _nodes_with_districts(layout)
    copies = inv.snapshot(nodes, edges)
    out = ci.regions._find_gateways(nodes, edges, "p_topo")
    inv.assert_unchanged([nodes, edges], copies)
    district = dict(zip(nodes["nodeID"], nodes["p_topo"], strict=True))
    boundary = set()
    for u, v in zip(edges["u"], edges["v"], strict=True):
        if district[u] != district[v]:
            boundary |= {u, v}
    assert set(out.loc[out["gateway"] == 1, "nodeID"]) == boundary
    assert set(out["gateway"]) <= {0, 1}


@pytest.mark.parametrize("barriers", [False, True])
@pytest.mark.parametrize("min_size", [5, 10])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_amend_nodes_membership(layout, min_size, barriers):
    nodes, edges = _nodes_with_districts(layout)
    copies = inv.snapshot(nodes, edges)
    out = ci.regions._amend_nodes_membership(
        nodes, edges, "p_topo", min_size, barrier_field="sep_barr" if barriers else None
    )
    inv.assert_unchanged([nodes, edges], copies)
    assert list(out["nodeID"]) == list(nodes["nodeID"])
    graph = ci.graph_from_gdf(nodes, edges)
    district = dict(zip(out["nodeID"], out["p_topo"], strict=True))
    members = defaultdict(set)
    for node, d in district.items():
        members[d].add(node)
    for d, group in members.items():
        assert len(group) >= min_size, f"district {d} has {len(group)} nodes"
        assert nx.is_connected(graph.subgraph(group)), f"district {d} is in pieces"
    before = dict(zip(nodes["nodeID"], nodes["p_topo"], strict=True))
    valid_before = {
        d
        for d in set(before.values())
        if len(group := {n for n, x in before.items() if x == d}) >= min_size
        and nx.is_connected(graph.subgraph(group))
    }
    moved = [n for n, d in before.items() if d in valid_before and district[n] != d]
    assert not moved, f"nodes of valid districts moved: {moved[:5]}"


def test_amend_nodes_membership_refuses_an_island():
    nodes, edges = cat.network("islands")
    nodes = nodes.assign(p_topo=0)
    with pytest.raises(ValueError):
        ci.regions._amend_nodes_membership(nodes, edges, "p_topo", 2)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_district_polygons(layout):
    nodes, edges = _clean_city(layout)
    edges = edges.assign(d=np.arange(len(edges)) % 4)
    edges.loc[edges.index[0], "d"] = INVALID_DISTRICT  # left out: its area goes to the others
    area = edges.geometry.union_all().convex_hull.buffer(20)
    copies = inv.snapshot(edges)
    out = ci.district_polygons(edges, "d", area)
    inv.assert_unchanged([edges], copies)

    assert out.crs == edges.crs and out.geometry.is_valid.all()
    assert list(out["d"]) == sorted(out["d"]) and INVALID_DISTRICT not in set(out["d"])
    assert area.difference(out.geometry.union_all()).area < 1e-6 * area.area
    assert abs(out.geometry.area.sum() - area.area) < 1e-6 * area.area
    polygon = dict(zip(out["d"], out.geometry, strict=True))
    drawn = edges[edges["d"] != INVALID_DISTRICT]
    for centroid, district in zip(drawn.geometry.centroid, drawn["d"], strict=True):
        assert polygon[district].distance(centroid) < 1e-6

    shuffled = edges.sample(frac=1, random_state=1)
    again = ci.district_polygons(shuffled, "d", area)
    for a, b in zip(out.geometry, again.geometry, strict=True):
        assert a.symmetric_difference(b).area < 1e-6 * area.area
