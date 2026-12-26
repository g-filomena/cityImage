"""Contracts of the OSM bridge, on what OSMnx hands over (only the download is mocked).

- ``network_from_osm``: from any simplified OSMnx graph (two-way and one-way streets, parallel
  streets, loop streets, list-valued tags from simplification, edges with and without a geometry,
  nodes off the network) a valid cityImage network (see ``invariants.assert_valid_network``) in
  the CRS asked for, or the local UTM one, ``length`` included (the projected geometry's, not
  OSMnx's metres along the ground); every edge of the graph is one edge, with its
  ``u``/``v`` the nodes of its OSM ends; list tags come out as single values, ``highway`` the
  most important type of the list and ``name`` all the names in alphabetical order, whatever the
  order of the list; nothing from the
  graph is modified.
- ``buildings_from_osm``: from any feature frame (polygons with points and lines among them,
  MultiPolygons, the same id on a node and a way, heights as text, no feature at all) the
  polygonal buildings at least ``min_area`` large, valid for ``validate_buildings_gdf``, IDs
  0..n-1, heights only with ``keep_osm_heights``.
- ``barriers_from_osm``: one query, split by kind, gives the barriers of the separate queries
  over the download area, none a park, none beyond the area's edge.
- ``features_from_osm`` and ``network_from_osm``: an area with nothing to download is an empty
  layer; a server answering without data (a busy page, not JSON) is an error, never an empty
  layer.
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

import cityImage as ci
from cityImage import osm
from tests.contracts import invariants as inv

ox = pytest.importorskip("osmnx")

LON, LAT = 7.68, 45.07
DEG = 1e-4  # about 8 m east, 11 m north


def _lonlat(i, j):
    return LON + i * DEG * 3, LAT + j * DEG * 3


@st.composite
def osm_graphs(draw):
    """A simplified OSMnx MultiDiGraph in lon/lat: a few street ends and the streets between."""
    n = draw(st.integers(2, 7))
    cells = draw(
        st.lists(
            st.tuples(st.integers(0, 6), st.integers(0, 6)), min_size=n, max_size=n, unique=True
        )
    )
    graph = nx.MultiDiGraph(crs="EPSG:4326", simplified=True)  # as OSMnx marks a simplified graph
    osm_ids = [1000 + 37 * k for k in range(n)]
    for osm_id, (i, j) in zip(osm_ids, cells, strict=True):
        x, y = _lonlat(i, j)
        graph.add_node(osm_id, x=x, y=y, street_count=2)
    lonely = draw(st.booleans())
    if lonely:
        graph.add_node(99, x=LON - 0.01, y=LAT, street_count=0)

    n_streets = draw(st.integers(1, 9))
    for s in range(n_streets):
        a, b = draw(st.sampled_from(osm_ids)), draw(st.sampled_from(osm_ids))
        (xa, ya), (xb, yb) = (
            (graph.nodes[a]["x"], graph.nodes[a]["y"]),
            (graph.nodes[b]["x"], graph.nodes[b]["y"]),
        )
        bend = draw(st.sampled_from([None, 0.5, -0.7]))
        if a == b:  # a loop street: always drawn
            coords = [(xa, ya), (xa + DEG, ya + DEG), (xa - DEG, ya + DEG), (xa, ya)]
        elif bend is None:
            coords = None
        else:
            mx, my = (xa + xb) / 2 + bend * DEG, (ya + yb) / 2 - bend * DEG
            coords = [(xa, ya), (mx, my), (xb, yb)]
        highway = draw(
            st.sampled_from(
                ["residential", "primary", ["primary", "secondary"], ["secondary", "primary"]]
            )
        )
        name = draw(
            st.sampled_from([None, f"Via {s}", [f"Via {s}", "Corso"], ["Corso", f"Via {s}"]])
        )
        oneway = draw(st.booleans())
        attrs = {
            "osmid": 5000 + s,
            "highway": highway,
            "oneway": oneway,
            "reversed": False,
            "length": 1.0,
        }
        if name is not None:
            attrs["name"] = name
        if coords is not None:
            attrs["geometry"] = LineString(coords)
        attrs["length"] = _metres(coords or [(xa, ya), (xb, yb)])
        graph.add_edge(a, b, **attrs)
        if not oneway and a != b:
            back = dict(attrs, reversed=True)
            if coords is not None:
                back["geometry"] = LineString(coords[::-1])
            graph.add_edge(b, a, **back)
    return graph


def _metres(coords):
    xy = np.array(coords)
    dx = np.diff(xy[:, 0]) * 111_320 * np.cos(np.radians(LAT))
    dy = np.diff(xy[:, 1]) * 110_540
    return float(np.hypot(dx, dy).sum())


@settings(max_examples=150, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(graph=osm_graphs(), crs=st.sampled_from([None, "EPSG:32632", "EPSG:3035"]))
def test_network_from_osm(graph, crs, monkeypatch):
    before = nx.MultiDiGraph(graph)
    monkeypatch.setattr(osm.ox, "graph_from_place", lambda *a, **k: graph)
    nodes, edges = ci.network_from_osm("Torino", crs=crs)
    assert nx.utils.graphs_equal(graph, before), "the graph was modified"
    expected_crs = (
        crs or ox.projection.project_gdf(gpd.GeoDataFrame(geometry=[Point(LON, LAT)], crs=4326)).crs
    )
    inv.assert_valid_network(nodes, edges, expected_crs)  # length: the geometry's, in the CRS
    inv.assert_in_metres(nodes, edges)

    # every OSM edge is one edge, between the nodes at its OSM ends
    osm_of = dict(zip(nodes["nodeID"], nodes.geometry, strict=True))
    projected = ox.project_graph(graph, to_crs=expected_crs)
    position = {n: (d["x"], d["y"]) for n, d in projected.nodes(data=True)}
    got = sorted(
        (round(osm_of[u].x, 3), round(osm_of[u].y, 3), round(osm_of[v].x, 3), round(osm_of[v].y, 3))
        for u, v in zip(edges["u"], edges["v"], strict=True)
    )
    want = sorted(
        (
            round(position[a][0], 3),
            round(position[a][1], 3),
            round(position[b][0], 3),
            round(position[b][1], 3),
        )
        for a, b, _ in graph.edges(keys=True)
    )
    assert got == want
    for column in ("highway", "name"):
        if column in edges.columns:
            assert not edges[column].map(lambda v: isinstance(v, list | tuple | set)).any(), column
    # a merged edge's road type is its most important one, in either order of the list
    assert "highway" in edges.columns and set(edges["highway"]) <= {"residential", "primary"}
    # and its name all the names, in alphabetical order
    names = edges["name"].dropna() if "name" in edges.columns else []  # no street named, no column
    merged = [name for name in names if "; " in name]
    assert all(name.startswith("Corso; Via ") for name in merged), merged


# --- buildings ------------------------------------------------------------------------------


def _square(i, j, size):
    x, y = _lonlat(i, j)
    return Polygon(
        [(x, y), (x + size * DEG, y), (x + size * DEG, y + size * DEG), (x, y + size * DEG)]
    )


@st.composite
def building_features(draw):
    n = draw(st.integers(0, 8))
    rows, index = [], []
    for k in range(n):
        kind = draw(st.sampled_from(["polygon", "polygon", "multi", "point", "line"]))
        i, j = draw(st.integers(0, 20)), draw(st.integers(0, 20))
        size = draw(st.sampled_from([0.5, 2, 4]))
        geometry = {
            "polygon": _square(i, j, size),
            "multi": MultiPolygon([_square(i, j, size), _square(i + size + 1, j, size)]),
            "point": Point(_lonlat(i, j)),
            "line": LineString([_lonlat(i, j), _lonlat(i + 1, j)]),
        }[kind]
        rows.append(
            {
                "geometry": geometry,
                "building": draw(st.sampled_from(["yes", "house", "church", "retail"])),
                "amenity": draw(st.sampled_from([np.nan, "school", "place_of_worship"])),
                "height": draw(st.sampled_from([np.nan, "12", "12.5 m", "about 10", "-3"])),
                "building:levels": draw(st.sampled_from([np.nan, "3"])),
            }
        )
        element = "node" if kind == "point" else draw(st.sampled_from(["way", "relation"]))
        index.append((element, 7 if k < 2 else 100 + k))  # the same id on two elements
    if not rows:
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326), crs=4326)
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)
    frame.index = pd.MultiIndex.from_tuples(index, names=["element", "id"])
    return frame


@settings(max_examples=150, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    features=building_features(),
    crs=st.sampled_from([None, "EPSG:32632"]),
    min_area=st.sampled_from([None, 0, 200]),
    keep_heights=st.booleans(),
)
def test_buildings_from_osm(features, crs, min_area, keep_heights, monkeypatch):
    copies = inv.snapshot(features)
    monkeypatch.setattr(osm.ox, "features_from_place", lambda *a, **k: features.copy())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        buildings = ci.buildings_from_osm(
            "Torino", crs=crs, min_area=min_area, keep_osm_heights=keep_heights
        )
    # nothing is measured in degrees, not even an empty frame's areas
    assert not [w for w in caught if "geographic CRS" in str(w.message)]
    inv.assert_in_metres(buildings)
    inv.assert_unchanged([features], copies)
    assert ci.validate_buildings_gdf(buildings).ok
    assert buildings["buildingID"].tolist() == list(range(len(buildings)))
    assert (buildings.geometry.geom_type == "Polygon").all()
    if min_area and len(buildings):
        assert (buildings.geometry.area >= min_area - 1e-9).all()

    # each building is a polygon (or a part of a MultiPolygon) of the features, projected
    target = buildings.crs
    parts = []
    if not features.empty:
        projected = features.to_crs(target)
        for geometry in projected.geometry:
            if geometry.geom_type in ("Polygon", "MultiPolygon"):
                parts += list(getattr(geometry, "geoms", [geometry]))
    expected = [p for p in parts if min_area is None or p.area >= min_area]
    assert len(buildings) == len(expected)
    if not keep_heights:
        assert buildings["height"].isna().all()
    else:
        assert not (buildings["height"] <= 0).any()


# --- barriers -------------------------------------------------------------------------------


def _osm_response(rows):
    """One OSMnx response: the rows of every kind together, indexed by (element, id)."""
    from tests.contracts import test_barrier_contracts as bc

    kinds = {
        "roads": bc.osm_roads(),
        "waterways": bc.osm_waterways(),
        "water": bc.osm_water().assign(natural="water"),
        "railways": bc.osm_railways(),
        "parks": bc._osm(
            [
                ("park", bc._polygon(10000, 0, 10500, 500)),
                ("park", bc._polygon(10515, 0, 11000, 500)),
                ("park", bc._polygon(12000, 0, 12100, 100)),
                ("garden", bc._polygon(13000, 0, 13600, 600)),
            ],
            ["leisure", "geometry"],
        ),
        "coastline": gpd.GeoDataFrame(
            {"natural": ["coastline"]},
            geometry=[bc._line((0, 9000), (3000, 9000))],
            crs="EPSG:4326",
        ),
        "other": gpd.GeoDataFrame(
            {"amenity": ["bench"], "highway": ["footway"]},
            geometry=[bc._line((0, 9500), (100, 9500))],
            crs="EPSG:4326",
        ),
    }
    frames = [kinds[kind].iloc[[k]] for kind, k in rows]
    frame = pd.concat(frames, ignore_index=True)
    frame.index = pd.MultiIndex.from_tuples(
        [("way", 10 + k) for k in range(len(frame))], names=["element", "id"]
    )
    return gpd.GeoDataFrame(frame, geometry="geometry", crs="EPSG:4326")


def _as_osmnx_returns(features, tags):
    """What an OSMnx query with ``tags`` returns from ``features``: the rows matching any tag,
    then the columns left all empty dropped."""
    keep = pd.Series(False, index=features.index)
    for key in set(features.columns) & tags.keys():
        value = tags[key]
        if value is True:
            keep |= features[key].notna()
        elif isinstance(value, str):
            keep |= features[key] == value
        else:
            keep |= features[key].isin(set(value))
    kept = features[keep]
    empty = [c for c in kept.columns if c != "geometry" and kept[c].isna().all()]
    return kept.drop(columns=empty)


ROW_CHOICES = (
    [("roads", k) for k in range(6)]
    + [("waterways", k) for k in range(3)]
    + [("water", k) for k in range(3)]
    + [("railways", k) for k in range(5)]
    + [("parks", k) for k in range(4)]
    + [("coastline", 0), ("other", 0)]
)


@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    rows=st.lists(st.sampled_from(ROW_CHOICES), min_size=1, max_size=10, unique=True),
    primary=st.booleans(),
    secondary=st.booleans(),
)
def test_barriers_from_osm_is_the_separate_queries(rows, primary, secondary, monkeypatch):
    features = _osm_response(rows)
    copies = inv.snapshot(features)
    from tests.contracts import test_barrier_contracts as bc

    # it cuts the roads and railways (x 0..2000) at x = 1000; the coastline (y = 9000) lies beyond
    place = bc._polygon(1000, -1000, 16000, 8000)
    monkeypatch.setattr(
        osm.ox, "geocode_to_gdf", lambda *a, **k: gpd.GeoDataFrame(geometry=[place], crs=4326)
    )
    monkeypatch.setattr(osm.ox, "features_from_polygon", lambda *a, **k: features.copy())
    crs = "EPSG:32632"
    got = ci.barriers_from_osm(
        "Torino", crs=crs, include_primary=primary, include_secondary=secondary
    )
    inv.assert_unchanged([features], copies)

    tags = ci.barriers.barrier_osm_feature_tags(
        include_primary=primary, include_secondary=secondary
    )
    separate = {
        name: _as_osmnx_returns(features, query).to_crs(crs) for name, query in tags.items()
    }
    expected = ci.barriers_from_osm_features(
        **separate, crs=crs, include_primary=primary, include_secondary=secondary, area=place
    )
    assert got.crs == expected.crs
    assert len(got) == len(expected)
    assert "park" not in set(got["barrier_type"]), "the parks among the features are no barriers"
    within = gpd.GeoSeries([place], crs=4326).to_crs(crs).iloc[0].buffer(1.0)
    assert got.geometry.within(within).all(), "a barrier reaches beyond the download area"
    assert got["barrierID"].is_unique
    pd.testing.assert_frame_equal(
        pd.DataFrame(got.drop(columns="geometry")).reset_index(drop=True),
        pd.DataFrame(expected.drop(columns="geometry")).reset_index(drop=True),
        check_like=True,
    )
    assert all(
        a.equals_exact(b, 1e-6) for a, b in zip(got.geometry, expected.geometry, strict=True)
    )


def _insufficient(busy):
    """The error OSMnx raises: from the JSON decoding of a busy page, or for no matching data."""
    from osmnx._errors import InsufficientResponseError

    error = InsufficientResponseError("busy" if busy else "No matching features")
    if busy:
        try:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        except ValueError as cause:
            error.__cause__ = cause
    return error


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize(
    ("download", "osmnx_call"),
    [
        (lambda: osm.features_from_osm("Torino", {"building": True}), "features_from_place"),
        (lambda: osm.network_from_osm("Torino", network_type="drive"), "graph_from_place"),
    ],
)
def test_a_server_without_data_is_an_error_and_an_empty_area_an_empty_layer(
    download, osmnx_call, busy, monkeypatch
):
    def answer(*args, **kwargs):
        raise _insufficient(busy)

    monkeypatch.setattr(osm.ox, osmnx_call, answer)
    if busy:
        with pytest.raises(RuntimeError, match="without data"):
            download()
        return
    out = download()
    layers = out if isinstance(out, tuple) else (out,)
    assert all(layer.empty for layer in layers)
