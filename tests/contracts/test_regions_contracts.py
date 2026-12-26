"""Contracts of the districts.

- ``identify_regions_dual``: every street gets an integer district, except those crossing a barrier
  (``barrier_field``), which get none; the same seed gives the same partition; the partition, as
  sets of streets, does not depend on the input's IDs, index or row order.
- ``identify_regions_primal``: the same, for nodes.
- ``district_polygons``: the districts tile the area (they cover it and do not overlap); each
  street's centroid lies in its district's polygon; streets without a district are left out;
  the polygons do not depend on the input's IDs, index or row order.
- None modifies its input.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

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
