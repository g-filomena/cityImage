"""A catalogue of small, hard street networks, each built from lines by ``network_from_lines``.

Every case is a shape that has broken a street-network library somewhere: parallel streets
between the same two junctions, a loop street, a street mapped twice, chains of pseudo-nodes, dead
ends, islands, ways that cross at a shared vertex without ending there, one-way streets, 3D lines,
end points a float's noise apart. Each comes in the layouts a caller may hand over (see
``LAYOUTS``): indexed by ID or by position, IDs that are not 0..n-1, rows in another order.

The contracts in this folder run every function over every case and layout, so a new function, or
a new shape, is checked against all the others without a test of its own.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

CRS = "EPSG:32632"
SIZE = 100.0  # block side, metres


def _grid_lines(n: int = 4, size: float = SIZE, z: Callable[[float, float], float] | None = None):
    """The streets of an n x n grid of junctions, one line per block side."""
    lines = []
    for i in range(n):
        for j in range(n):
            x, y = i * size, j * size
            if i + 1 < n:
                lines.append([(x, y), (x + size, y)])
            if j + 1 < n:
                lines.append([(x, y), (x, y + size)])
    if z is not None:
        lines = [[(x, y, z(x, y)) for x, y in line] for line in lines]
    return lines


def _frame(lines, **columns) -> gpd.GeoDataFrame:
    data = {"name": [f"street {i}" for i in range(len(lines))], **columns}
    return gpd.GeoDataFrame(data, geometry=[LineString(line) for line in lines], crs=CRS)


def _with_defaults(lines, **columns):
    columns.setdefault("highway", ["residential"] * len(lines))
    columns.setdefault("oneway", [False] * len(lines))
    return _frame(lines, **columns)


def _arc(centre, radius, start, end, steps=12):
    return [
        (
            centre[0] + radius * math.cos(start + (end - start) * k / steps),
            centre[1] + radius * math.sin(start + (end - start) * k / steps),
        )
        for k in range(steps + 1)
    ]


# --- the shapes -----------------------------------------------------------------------------


def lines_single_edge():
    return _with_defaults([[(0, 0), (SIZE, 0)]])


def lines_triangle():
    return _with_defaults([[(0, 0), (SIZE, 0)], [(SIZE, 0), (50, 80)], [(50, 80), (0, 0)]])


def lines_grid():
    return _with_defaults(_grid_lines())


def _clean_grid_lines(z=None):
    """A 4 x 4 grid with its corners cut by diagonals: every junction joins three streets or more,
    and every street is in a loop, so no cleaning step has anything to do."""
    corners = {(0, 0), (3 * SIZE, 0), (0, 3 * SIZE), (3 * SIZE, 3 * SIZE)}
    lines = [line for line in _grid_lines(4) if not ({line[0], line[-1]} & corners)]
    lines += [
        [(SIZE, 0), (0, SIZE)],
        [(2 * SIZE, 0), (3 * SIZE, SIZE)],
        [(0, 2 * SIZE), (SIZE, 3 * SIZE)],
        [(3 * SIZE, 2 * SIZE), (2 * SIZE, 3 * SIZE)],
    ]
    if z is not None:
        lines = [[(x, y, z(x, y)) for x, y in line] for line in lines]
    return lines


def lines_clean_grid():
    return _with_defaults(_clean_grid_lines())


def lines_clean_grid_3d():
    return _with_defaults(_clean_grid_lines(z=lambda x, y: 0.05 * x + 0.02 * y))


def lines_clean_grid_oneway():
    lines = _clean_grid_lines()
    return _with_defaults(lines, oneway=[i % 3 == 0 for i in range(len(lines))])


def lines_city():
    """A 10 x 10 grid with a diagonal avenue through it and a river-side road along its south
    edge: large enough for districts, with a few junctions of more than four streets."""
    lines = _grid_lines(10)
    lines += [[(k * SIZE, k * SIZE), ((k + 1) * SIZE, (k + 1) * SIZE)] for k in range(9)]
    lines.append([(0, -60.0), (4.5 * SIZE, -60.0), (9 * SIZE, -60.0)])
    lines += [[(0, 0), (0, -60.0)], [(9 * SIZE, 0), (9 * SIZE, -60.0)]]
    highway = ["residential"] * len(lines)
    for k in range(9):
        highway[-(k + 4)] = "primary"
    return _with_defaults(lines, highway=highway)


def lines_crescent():
    """A straight street and a crescent between the same two junctions of a grid."""
    lines = _grid_lines(3)
    lines.append(_arc((50, 0), 50, math.pi, 2 * math.pi))  # (0, 0) -> (100, 0), below the grid
    return _with_defaults(lines)


def lines_loop_street():
    """A street leaving a junction of a grid and coming back to it, mapped with three nodes."""
    lines = _grid_lines(3)
    ring = _arc((200, -40), 40, math.pi / 2, math.pi / 2 + 2 * math.pi, steps=24)
    ring[0] = ring[-1] = (200.0, 0.0)  # the loop starts and ends at the grid's corner
    third = len(ring) // 3
    lines += [ring[: third + 1], ring[third : 2 * third + 1], ring[2 * third :]]
    return _with_defaults(lines)


def lines_mapped_twice():
    """Two streets of a grid each mapped a second time, a metre apart."""
    lines = _grid_lines(3)
    lines.append([(0, 0), (50, 1), (100, 0)])
    lines.append([(100, 100), (100.5, 150), (100, 200)])
    return _with_defaults(lines)


def lines_pseudo_nodes():
    """A grid whose streets are cut into several ways, as OSM often maps them."""
    lines = []
    for line in _grid_lines(3):
        (x0, y0), (x1, y1) = line
        cuts = [(x0 + (x1 - x0) * k / 3, y0 + (y1 - y0) * k / 3) for k in range(4)]
        lines += [[cuts[k], cuts[k + 1]] for k in range(3)]
    return _with_defaults(lines)


def lines_dead_ends():
    """A grid with three spurs, one of them two segments long."""
    lines = _grid_lines(3)
    lines += [[(0, 0), (-40, 0)], [(200, 200), (240, 240)], [(240, 240), (280, 240)]]
    lines += [[(100, 200), (100, 260)]]
    return _with_defaults(lines)


def lines_islands():
    """A grid and, 1 km away, a small triangle not connected to it."""
    lines = _grid_lines(3)
    lines += [[(1200, 0), (1300, 0)], [(1300, 0), (1250, 80)], [(1250, 80), (1200, 0)]]
    return _with_defaults(lines)


def lines_unnoded_crossing():
    """Two long ways that cross at a vertex both have, without either ending there."""
    lines = _grid_lines(3)
    lines.append([(-100, 100), (100, 100), (300, 100)])  # through the grid's centre junction
    lines.append([(100, -100), (100, 100), (100, 300)])
    return _with_defaults(lines)


def lines_oneway():
    """A grid with one-way streets in both directions and two-way streets."""
    lines = _grid_lines(4)
    oneway = [i % 3 == 0 for i in range(len(lines))]
    lines = [line[::-1] if i % 6 == 0 else line for i, line in enumerate(lines)]
    return _with_defaults(lines, oneway=oneway)


def lines_three_d():
    """A grid on a slope, with heights in the line coordinates."""
    return _with_defaults(_grid_lines(4, z=lambda x, y: 0.05 * x + 0.02 * y))


def lines_float_noise():
    """A grid whose ways end a float's noise away from where the next one starts."""
    lines = _grid_lines(3)
    lines = [[(x + 1e-9 * (k % 2), y) for k, (x, y) in enumerate(line)] for line in lines]
    return _with_defaults(lines)


def lines_mixed_attributes():
    """A grid with missing names, mixed-type columns and an elevator, as OSM data has."""
    lines = _grid_lines(3)
    n = len(lines)
    names = [None if i % 4 == 0 else f"street {i}" for i in range(n)]
    highway = ["residential"] * n
    highway[1] = "elevator"
    highway[2] = None
    return _frame(
        lines,
        highway=highway,
        oneway=["yes" if i % 5 == 0 else "no" for i in range(n)],
        maxspeed=["30" if i % 2 else 50 for i in range(n)],
        lanes=[np.nan if i % 3 else 2.0 for i in range(n)],
    ).assign(name=names)


SHAPES: dict[str, Callable[[], gpd.GeoDataFrame]] = {
    "single_edge": lines_single_edge,
    "triangle": lines_triangle,
    "grid": lines_grid,
    "clean_grid": lines_clean_grid,
    "clean_grid_3d": lines_clean_grid_3d,
    "clean_grid_oneway": lines_clean_grid_oneway,
    "crescent": lines_crescent,
    "loop_street": lines_loop_street,
    "mapped_twice": lines_mapped_twice,
    "pseudo_nodes": lines_pseudo_nodes,
    "dead_ends": lines_dead_ends,
    "islands": lines_islands,
    "unnoded_crossing": lines_unnoded_crossing,
    "oneway": lines_oneway,
    "three_d": lines_three_d,
    "float_noise": lines_float_noise,
    "mixed_attributes": lines_mixed_attributes,
}
# Larger shapes, for the measures that need room (districts); not in SHAPES, so the per-shape
# matrices stay fast.
LARGE_SHAPES: dict[str, Callable[[], gpd.GeoDataFrame]] = {"city": lines_city}
# Shapes no cleaning step should change: distinct, properly noded streets, every junction of
# degree 3 or more, every street in a loop.
CLEAN_SHAPES = ("clean_grid", "clean_grid_3d", "clean_grid_oneway")
THREE_D_SHAPES = ("three_d", "clean_grid_3d")


def network(shape: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The shape's nodes and edges, as ``network_from_lines`` builds them."""
    import cityImage as ci

    lines = {**SHAPES, **LARGE_SHAPES}[shape]()
    other = [c for c in lines.columns if c not in ("geometry",)]
    return ci.network_from_lines(lines, CRS, other_columns=other)


# --- the layouts ----------------------------------------------------------------------------


def _id_index(nodes, edges):
    nodes = nodes.set_index("nodeID", drop=False)
    edges = edges.set_index("edgeID", drop=False)
    nodes.index.name = edges.index.name = None
    return nodes, edges


def _range_index(nodes, edges):
    return nodes.reset_index(drop=True), edges.reset_index(drop=True)


def _sparse_ids(nodes, edges):
    """IDs that are neither 0..n-1 nor in the order of the rows, as after a GeoPackage reload."""
    node_map = {old: 1000 + 7 * (len(nodes) - k) for k, old in enumerate(nodes["nodeID"])}
    nodes, edges = nodes.copy(), edges.copy()
    nodes["nodeID"] = nodes["nodeID"].map(node_map).astype("int64")
    edges["u"] = edges["u"].map(node_map).astype("int64")
    edges["v"] = edges["v"].map(node_map).astype("int64")
    edges["edgeID"] = (5000 + 11 * np.arange(len(edges))[::-1]).astype("int64")
    return _range_index(nodes, edges)


def _shuffled(nodes, edges):
    rng = np.random.default_rng(7)
    nodes, edges = _id_index(nodes, edges)
    return nodes.iloc[rng.permutation(len(nodes))], edges.iloc[rng.permutation(len(edges))]


LAYOUTS: dict[str, Callable] = {
    "id_index": _id_index,
    "range_index": _range_index,
    "sparse_ids": _sparse_ids,
    "shuffled": _shuffled,
}


def network_in(shape: str, layout: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    nodes, edges = network(shape)
    return LAYOUTS[layout](nodes, edges)


def empty_network() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    nodes = gpd.GeoDataFrame(
        {"nodeID": pd.Series(dtype="int64"), "x": [], "y": [], "z": []},
        geometry=gpd.GeoSeries([], crs=CRS),
        crs=CRS,
    )
    edges = gpd.GeoDataFrame(
        {
            "edgeID": pd.Series(dtype="int64"),
            "u": pd.Series(dtype="int64"),
            "v": pd.Series(dtype="int64"),
            "length": pd.Series(dtype="float64"),
        },
        geometry=gpd.GeoSeries([], crs=CRS),
        crs=CRS,
    )
    return nodes, edges
