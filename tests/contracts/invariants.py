"""Checks that hold for every output of a kind, whatever produced it."""

from __future__ import annotations

from collections import Counter

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkb

# --- inputs are left as they were -----------------------------------------------------------


def snapshot(*frames):
    """Deep copies of the frames, to compare with after a call."""
    return [frame.copy(deep=True) for frame in frames]


def assert_unchanged(frames, copies):
    """The caller's frames have the same index, columns, dtypes and values as before the call."""
    for frame, copy in zip(frames, copies, strict=True):
        assert frame.index.equals(copy.index), "the caller's index was changed"
        assert list(frame.columns) == list(copy.columns), (
            f"the caller's columns were changed: {sorted(set(frame.columns) ^ set(copy.columns))}"
        )
        for column in frame.columns:
            left, right = frame[column], copy[column]
            assert left.dtype == right.dtype, f"the caller's {column!r} dtype was changed"
            if isinstance(left, gpd.GeoSeries):
                assert list(left.to_wkb()) == list(right.to_wkb()), (
                    f"the caller's {column!r} geometries were changed"
                )
            else:
                pd.testing.assert_series_equal(left, right, check_names=False, obj=column)


# --- networks -------------------------------------------------------------------------------


def _xy(point) -> tuple[float, float]:
    return (point.x, point.y)


def assert_valid_network(nodes, edges, crs, *, three_d=False, orphans_allowed=False):
    """What GeoMason, NetworkX and every later step take for granted of a network.

    IDs unique and integer, every ``u``/``v`` a node, every edge a LineString of non-zero length
    whose ends are exactly its nodes' points, ``x``/``y``/``length`` in step with the geometry, no
    two nodes on the same point, the CRS kept and, for 3D input, the heights.
    """
    for column in ("nodeID", "geometry"):
        assert column in nodes.columns, f"nodes lack {column!r}"
    for column in ("edgeID", "u", "v", "geometry"):
        assert column in edges.columns, f"edges lack {column!r}"
    assert nodes.crs == crs and edges.crs == crs, "the CRS was lost or changed"
    for frame, column in ((nodes, "nodeID"), (edges, "edgeID"), (edges, "u"), (edges, "v")):
        assert pd.api.types.is_integer_dtype(frame[column]), f"{column} is {frame[column].dtype}"
    assert nodes["nodeID"].is_unique, "nodeID repeats"
    assert edges["edgeID"].is_unique, "edgeID repeats"
    assert not nodes["nodeID"].isna().any() and not edges[["u", "v"]].isna().any().any()

    ids = set(nodes["nodeID"])
    dangling = set(edges["u"]) | set(edges["v"])
    assert dangling <= ids, f"edges refer to missing nodes {sorted(dangling - ids)[:5]}"
    if not orphans_allowed:
        orphans = ids - dangling
        assert not orphans, f"nodes without an edge: {sorted(orphans)[:5]}"

    assert (nodes.geometry.geom_type == "Point").all(), "a node is not a Point"
    assert (edges.geometry.geom_type == "LineString").all(), "an edge is not a LineString"
    assert not edges.geometry.is_empty.any(), "an edge is empty"
    assert (edges.geometry.length > 0).all(), "an edge has zero length"

    position = {
        node_id: _xy(point) for node_id, point in zip(nodes["nodeID"], nodes.geometry, strict=True)
    }
    for edge_id, u, v, line in zip(
        edges["edgeID"], edges["u"], edges["v"], edges.geometry, strict=True
    ):
        start, end = line.coords[0][:2], line.coords[-1][:2]
        assert start == position[u], (
            f"edge {edge_id} starts at {start}, node {u} is at {position[u]}"
        )
        assert end == position[v], f"edge {edge_id} ends at {end}, node {v} is at {position[v]}"

    if {"x", "y"} <= set(nodes.columns):
        assert np.array_equal(nodes["x"].to_numpy(float), nodes.geometry.x.to_numpy()), (
            "x != geometry"
        )
        assert np.array_equal(nodes["y"].to_numpy(float), nodes.geometry.y.to_numpy()), (
            "y != geometry"
        )
    if "length" in edges.columns:
        assert np.allclose(edges["length"].to_numpy(float), edges.geometry.length, rtol=1e-9), (
            "length != geometry length"
        )

    keys = list(zip(nodes.geometry.x, nodes.geometry.y, _node_z(nodes), strict=True))
    shared = [key for key, count in Counter(keys).items() if count > 1]
    assert not shared, f"nodes share a point: {shared[:3]}"

    if three_d and len(edges):
        assert edges.geometry.has_z.all(), "3D edges lost their heights"
        assert "z" in nodes.columns, "3D nodes lost their z"
        z = dict(zip(nodes["nodeID"], nodes["z"], strict=True))
        for u, v, line in zip(edges["u"], edges["v"], edges.geometry, strict=True):
            assert np.isclose(line.coords[0][2], z[u]) and np.isclose(line.coords[-1][2], z[v]), (
                "an edge's end heights differ from its nodes' z"
            )


def _node_z(nodes):
    """Each node's z as ``clean_duplicate_nodes`` tells points apart: an unknown z (missing, or
    no z column) is one value, the same as another unknown z and as no known one."""
    if "z" not in nodes.columns:
        return [None] * len(nodes)
    return [None if pd.isna(z) else float(z) for z in nodes["z"]]


def assert_index_convention(frame, id_column, *, original=None, always_ids=False):
    """The index is the ID column, or positional; an ID index is kept when the input had one."""
    is_ids = frame.index.equals(pd.Index(frame[id_column]))
    if always_ids:
        assert is_ids, f"the index is not {id_column}"
        return
    is_positional = frame.index.equals(pd.RangeIndex(len(frame)))
    assert is_ids or is_positional, f"the index is neither {id_column} nor positional"
    if (
        original is not None
        and len(original)
        and original.index.equals(pd.Index(original[id_column]))
    ):
        assert is_ids, f"the input was indexed by {id_column}, the output is not"


def input_points(edges) -> set[tuple[float, float]]:
    """Every vertex of the input edges, in 2D."""
    return {coord[:2] for line in edges.geometry for coord in line.coords}


def assert_no_new_points(nodes, edges_in, *, tolerance=0.0):
    """Every node stands on a vertex of the input: no midpoint or other artificial node."""
    points = input_points(edges_in)
    if tolerance == 0:
        new = [_xy(p) for p in nodes.geometry if _xy(p) not in points]
    else:
        array = np.array(sorted(points))
        new = [
            _xy(p)
            for p in nodes.geometry
            if np.min(np.hypot(array[:, 0] - p.x, array[:, 1] - p.y)) > tolerance
        ]
    assert not new, f"nodes away from every input vertex: {new[:3]}"


def network_signature(nodes, edges, *, decimals=6):
    """The network as sets of rounded node points and undirected edge geometries.

    Two calls that differ only in the input's IDs, index or row order should give the same
    signature.
    """
    node_points = Counter((round(p.x, decimals), round(p.y, decimals)) for p in nodes.geometry)
    lines = Counter()
    for line in edges.geometry:
        coords = tuple((round(c[0], decimals), round(c[1], decimals)) for c in line.coords)
        lines[min(coords, coords[::-1])] += 1
    return node_points, lines


def geometry_union_length(edges) -> float:
    return float(edges.geometry.union_all().length) if len(edges) else 0.0


def roundtrip_wkb(geom):
    return wkb.loads(wkb.dumps(geom))


def _plain(value):
    """A value as compared after a GeoPackage round trip: a list-like a list of plain items (a
    set sorted by text), a missing value None, a number or bool its Python self."""
    if isinstance(value, (list, tuple, set, np.ndarray)):
        items = sorted(value, key=str) if isinstance(value, set) else list(value)
        return [_plain(item) for item in items]
    if value is None or value is pd.NA or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def assert_same_after_geopackage(frame, again, *, name=""):
    """``again``, read back from a GeoPackage, has ``frame``'s rows and columns, its geometries,
    and its values: lists as lists, item by item, a missing item where it was; numbers, bools and
    text as they were, a column of mixed types as text. Values a GeoPackage has no type for
    (durations, dicts) are only present."""
    assert len(again) == len(frame), f"{name}: rows lost"
    assert [str(c) for c in frame.columns if c != frame.geometry.name] == [
        c for c in again.columns if c != again.geometry.name
    ], f"{name}: columns differ"
    assert list(frame.geometry.to_wkb()) == list(again.geometry.to_wkb()), f"{name}: geometry"
    for column in frame.columns:
        if column == frame.geometry.name:
            continue
        values = frame[column]
        if pd.api.types.is_timedelta64_dtype(values):
            continue
        if values.dtype == object and any(isinstance(v, dict) for v in values):
            continue
        mine = [_plain(v) for v in values]
        theirs = [_plain(v) for v in again[str(column)]]
        kinds = {type(v) for v in mine if v is not None and not isinstance(v, list)}
        if len(kinds) > 1:  # one type to a column: mixed values are written as text
            mine = [v if v is None else str(v) for v in mine]
        assert mine == theirs, f"{name}: column {column!r} differs"


def assert_in_metres(*frames):
    """Each non-empty frame is in a CRS that measures in metres (cityImage works in nothing
    else): projected, in metres, not a world Mercator."""
    from cityImage.geometry import _is_metric

    for frame in frames:
        if len(frame):
            assert frame.crs is not None and _is_metric(frame.crs), f"not in metres: {frame.crs}"
