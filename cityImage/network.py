"""Network GeoDataFrame adapters for cityImage.

This module keeps only the non-OSM, schema-level network construction that is
specific enough to be useful inside cityImage. Live OSM acquisition is delegated
to OSMnx; file IO is delegated to GeoPandas. Use this module when you already
have a line GeoDataFrame and need cityImage-style ``nodes_gdf``/``edges_gdf``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from .angles import _round_coord as _coord_key
from .geometry import fix_multiparts_LineString_gdf


def _resolve_list_edges_gdf(edges_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Resolve list-valued edge attributes commonly returned by OSMnx."""
    edges_gdf = edges_gdf.copy()

    for column in ["highway", "name", "oneway"]:
        if column in edges_gdf.columns:
            edges_gdf[column] = [x[0] if isinstance(x, list) else x for x in edges_gdf[column]]

    for column in ["lanes", "bridge", "tunnel"]:
        if column in edges_gdf.columns:
            edges_gdf[column] = [max(x) if isinstance(x, list) else x for x in edges_gdf[column]]
            if column in {"bridge", "tunnel"}:
                edges_gdf[column] = edges_gdf[column].apply(
                    lambda x: 0 if pd.isna(x) or x is False else 1
                )

    return edges_gdf


def network_from_lines(
    edges_gdf: gpd.GeoDataFrame,
    crs: Any,
    *,
    dict_columns: Mapping[str, str | None] | None = None,
    other_columns: Sequence[str] | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build cityImage nodes/edges from a line GeoDataFrame.

    This replaces the old ``get_network_fromGDF`` route without owning file IO
    or OSM download. Load files with ``geopandas.read_file`` and download OSM
    networks with OSMnx, then pass the resulting line GeoDataFrame here when
    endpoint-derived node construction is actually needed.
    """
    if other_columns is None:
        other_columns = []
    if dict_columns is None:
        dict_columns = {}

    if not isinstance(edges_gdf, gpd.GeoDataFrame):
        raise TypeError("edges_gdf must be a GeoDataFrame")
    if edges_gdf.empty:
        empty_edges = gpd.GeoDataFrame(
            {
                "edgeID": pd.Series(dtype="int64"),
                "u": pd.Series(dtype="int64"),
                "v": pd.Series(dtype="int64"),
                "length": pd.Series(dtype="float64"),
            },
            geometry=gpd.GeoSeries([], crs=crs),
            crs=crs,
        )
        empty_nodes = gpd.GeoDataFrame(
            {
                "nodeID": pd.Series(dtype="int64"),
                "x": pd.Series(dtype="float64"),
                "y": pd.Series(dtype="float64"),
                "z": pd.Series(dtype="float64"),
            },
            geometry=gpd.GeoSeries([], crs=crs),
            crs=crs,
        )
        return empty_nodes, empty_edges

    edges = edges_gdf.to_crs(crs).copy()
    edges["key"] = 0

    new_columns: list[str] = []
    for key, value in dict_columns.items():
        if value is not None:
            if value not in edges.columns:
                raise ValueError(f"dict_columns maps {key!r} to missing column {value!r}")
            edges[key] = edges[value]
            new_columns.append(key)

    missing_other = [column for column in other_columns if column not in edges.columns]
    if missing_other:
        raise ValueError(f"other_columns contains missing columns: {missing_other}")

    edges = edges[["geometry", "key", *new_columns, *other_columns]].copy()
    edges = fix_multiparts_LineString_gdf(edges)
    edges = edges.reset_index(drop=True)
    edges["edgeID"] = edges.index.to_numpy(dtype="int64")

    nodes, edges = _nodes_from_line_ends(edges, crs)
    edges["length"] = edges.geometry.length

    if "z" not in nodes.columns:
        nodes["z"] = 0.0  # 2D lines: ground level, as a building without a base

    nodes = nodes[nodes.nodeID.isin(np.unique(edges[["u", "v"]].values))].copy()
    return nodes, edges


def _end_key(coord: tuple[float, ...]) -> tuple[float, ...]:
    """The key two line ends share when they are one junction: x and y as ``_coord_key`` rounds
    them, and z, rounded the same way, for a 3D end (a bridge over a street is not a junction)."""
    key = _coord_key(coord)
    if len(coord) > 2:
        return (*key, round(float(coord[2]), 10))
    return key


def _nodes_from_line_ends(
    edges_gdf: gpd.GeoDataFrame, crs: Any
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """One node per distinct line end, numbered in order of appearance, and the lines with their
    ``u``/``v`` and their ends moved exactly onto their nodes.

    Ends are one node when ``_end_key`` matches, as everywhere else in cityImage; the node takes
    the coordinates of the first end met. A line whose ends both fall on one node and that has no
    other vertex has no length and is dropped.
    """
    position: dict[tuple[float, ...], int] = {}
    node_coords: list[tuple[float, ...]] = []
    us, vs, lines = [], [], []
    for line in edges_gdf.geometry:
        coords = list(line.coords)
        ends = []
        for coord in (coords[0], coords[-1]):
            key = _end_key(coord)
            if key not in position:
                position[key] = len(node_coords)
                node_coords.append(tuple(float(c) for c in coord))
            ends.append(position[key])
        coords[0], coords[-1] = node_coords[ends[0]], node_coords[ends[1]]
        us.append(ends[0])
        vs.append(ends[1])
        lines.append(LineString(coords))

    edges = edges_gdf.copy()
    edges["u"] = np.asarray(us, dtype="int64")
    edges["v"] = np.asarray(vs, dtype="int64")
    edges = edges.set_geometry(gpd.GeoSeries(lines, index=edges.index, crs=crs))
    edges = edges[edges.geometry.length > 0].copy()

    three_d = any(len(coords) > 2 for coords in node_coords)
    nodes = pd.DataFrame(
        {
            "x": [c[0] for c in node_coords],
            "y": [c[1] for c in node_coords],
            "z": [c[2] if len(c) > 2 else 0.0 for c in node_coords],
        }
    )
    if not three_d:
        nodes = nodes.drop(columns="z")
    nodes_gdf = gpd.GeoDataFrame(
        nodes, geometry=[Point(x, y) for x, y in zip(nodes.x, nodes.y, strict=True)], crs=crs
    )
    nodes_gdf["nodeID"] = nodes_gdf.index.to_numpy(dtype="int64")
    return nodes_gdf, edges


def reset_index_graph_gdfs(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    nodeID: str = "nodeID",
    edgeID: str = "edgeID",
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Reset node/edge IDs while preserving the edge-node relationship."""
    nodes = nodes_gdf.copy()
    edges = edges_gdf.copy()

    edges["u"], edges["v"] = edges["u"].astype("int64"), edges["v"].astype("int64")
    edges = edges.rename(columns={"u": "old_u", "v": "old_v"})
    nodes["old_nodeID"] = nodes[nodeID].to_numpy(dtype="int64")
    nodes = nodes.reset_index(drop=True)
    nodes[nodeID] = nodes.index.to_numpy(dtype="int64")

    edges = pd.merge(
        edges,
        nodes[["old_nodeID", nodeID]],
        how="left",
        left_on="old_u",
        right_on="old_nodeID",
    ).rename(columns={nodeID: "u"})
    edges = pd.merge(
        edges,
        nodes[["old_nodeID", nodeID]],
        how="left",
        left_on="old_v",
        right_on="old_nodeID",
    ).rename(columns={nodeID: "v"})

    edges = edges.drop(columns=["old_u", "old_nodeID_x", "old_nodeID_y", "old_v"])
    nodes = nodes.drop(columns=["old_nodeID", "index"], errors="ignore")
    edges = edges.reset_index(drop=True)
    edges[edgeID] = edges.index.to_numpy(dtype="int64")
    return nodes, edges
