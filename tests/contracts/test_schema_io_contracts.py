"""Contracts of the schema helpers, the adapters and the file loaders.

- ``standardize_nodes_gdf`` / ``standardize_edges_gdf`` / ``standardize_buildings_gdf``: the
  result passes its ``validate_*``; a second call changes nothing; with ``copy=True`` the input is
  left as it was; ``x``/``y``/``length``/``area`` come from the geometry where absent; OSMnx edges
  (``u``, ``v``, ``key`` in a MultiIndex) work as they are. Buildings: ``height`` a float column,
  NaN where unknown; ``base`` a float column, 0 where missing; ``land_uses_raw`` list cells.
- ``validate_*`` reports missing columns without raising, and raises ``SchemaError`` on missing
  or empty geometries.
- ``network_from_file`` gives what ``network_from_lines`` gives on the same lines, whatever the
  file format and the file's CRS; heights survive a GeoPackage.
- ``buildings_from_file``: Polygons only, every building at least ``min_area``, none lower than
  ``min_height`` (a building without a height is kept, NaN), unique ``buildingID``, the target
  CRS, and only buildings within the study area when one is given.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon

import cityImage as ci
from cityImage.buildings import known_heights
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

LAYOUTS = list(cat.LAYOUTS)
FILE_SHAPES = ("grid", "crescent", "loop_street", "three_d", "oneway", "unnoded_crossing")


def _frames_equal(a, b):
    assert list(a.columns) == list(b.columns)
    assert a.index.equals(b.index)
    for column in a.columns:
        if isinstance(a[column], gpd.GeoSeries):
            assert list(a[column].to_wkb()) == list(b[column].to_wkb()), column
        else:
            pd.testing.assert_series_equal(a[column], b[column], obj=column)


# --- nodes and edges ------------------------------------------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", ("grid", "three_d", "mixed_attributes"))
def test_standardize_nodes_and_edges(shape, layout):
    nodes, edges = cat.network_in(shape, layout)
    copies = inv.snapshot(nodes, edges)
    out_nodes = ci.standardize_nodes_gdf(nodes)
    out_edges = ci.standardize_edges_gdf(edges)
    inv.assert_unchanged([nodes, edges], copies)
    assert ci.validate_nodes_gdf(out_nodes).ok and ci.validate_edges_gdf(out_edges).ok
    assert list(out_nodes["nodeID"]) == list(nodes["nodeID"])
    assert list(out_edges["edgeID"]) == list(edges["edgeID"])
    _frames_equal(ci.standardize_nodes_gdf(out_nodes), out_nodes)
    _frames_equal(ci.standardize_edges_gdf(out_edges), out_edges)


def test_standardize_fills_what_the_geometry_gives():
    nodes, edges = cat.network_in("grid", "range_index")
    bare_nodes = nodes[["geometry"]].copy()
    bare_nodes.index = 100 + np.arange(len(nodes))  # the index becomes the nodeID
    out = ci.standardize_nodes_gdf(bare_nodes)
    assert list(out["nodeID"]) == list(bare_nodes.index)
    assert np.array_equal(out["x"], out.geometry.x) and np.array_equal(out["y"], out.geometry.y)

    bare_edges = edges[["u", "v", "geometry"]].copy()
    out = ci.standardize_edges_gdf(bare_edges)
    assert list(out["edgeID"]) == list(range(len(edges)))
    assert np.allclose(out["length"], out.geometry.length)


def test_standardize_edges_takes_osmnx_multiindex():
    _, edges = cat.network_in("grid", "range_index")
    osmnx_like = edges.drop(columns=["edgeID", "u", "v"]).copy()
    osmnx_like.index = pd.MultiIndex.from_arrays(
        [edges["u"], edges["v"], np.zeros(len(edges), int)], names=["u", "v", "key"]
    )
    osmnx_like = osmnx_like.drop(columns="key", errors="ignore")
    out = ci.standardize_edges_gdf(osmnx_like)
    assert list(out["u"]) == list(edges["u"]) and list(out["v"]) == list(edges["v"])
    assert ci.validate_edges_gdf(out).ok


def test_standardize_with_named_id_columns():
    nodes, edges = cat.network_in("grid", "sparse_ids")
    nodes = nodes.rename(columns={"nodeID": "osmid"})
    edges = edges.rename(columns={"edgeID": "way"})
    out_nodes = ci.standardize_nodes_gdf(nodes, node_id_column="osmid")
    out_edges = ci.standardize_edges_gdf(edges, edge_id_column="way")
    assert list(out_nodes["nodeID"]) == list(nodes["osmid"])
    assert list(out_edges["edgeID"]) == list(edges["way"])


def test_validate_reports_and_raises():
    nodes, edges = cat.network_in("grid", "id_index")
    report = ci.validate_edges_gdf(edges.drop(columns=["u"]))
    assert not report.ok and report.missing_columns == ("u",)
    assert ci.schema.missing_columns(nodes, ["nodeID", "z", "w"]) == ("w",)
    broken = nodes.copy()
    broken.loc[broken.index[0], "geometry"] = Point()
    with pytest.raises(ci.SchemaError):
        ci.validate_nodes_gdf(broken)
    with pytest.raises(ci.SchemaError):
        ci.schema.require_columns(nodes, ["nodeID", "w"])
    with pytest.raises(TypeError):
        ci.standardize_nodes_gdf(pd.DataFrame(nodes.drop(columns="geometry")))


@pytest.mark.parametrize("problem", ["repeated", "missing"])
@pytest.mark.parametrize("kind", ["nodes", "edges", "buildings"])
def test_validate_refuses_unusable_ids(kind, problem):
    nodes, edges = cat.network_in("grid", "range_index")
    frame, column = {
        "nodes": (nodes, "nodeID"),
        "edges": (edges, "edgeID"),
        "buildings": (ci.standardize_buildings_gdf(_buildings()), "buildingID"),
    }[kind]
    frame = frame.copy()
    if problem == "repeated":
        frame.loc[frame.index[1], column] = frame[column].iloc[0]
    else:
        frame[column] = frame[column].astype(float)
        frame.loc[frame.index[1], column] = np.nan
    validate = getattr(ci, f"validate_{kind}_gdf")
    standardize = getattr(ci, f"standardize_{kind}_gdf")
    report = validate(frame)
    assert not report.ok and column in report.message
    with pytest.raises(ValueError, match=column):
        standardize(frame)


def test_standardize_nodes_refuses_a_repeated_index_as_nodeid():
    nodes, _ = cat.network_in("grid", "range_index")
    bare = nodes[["geometry"]].copy()
    bare.index = [0] * len(bare)
    with pytest.raises(ValueError, match="nodeID"):
        ci.standardize_nodes_gdf(bare)


# --- buildings ------------------------------------------------------------------------------

HEIGHTS = [12.0, "15 m", "40'", None, 0, -3, "tall", 7]
BASES = [0.0, None, "2", np.nan, -1.5, "x", 3, 0]


def _buildings():
    square = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    geometries = [affinity.translate(square, 40 * k, 0) for k in range(len(HEIGHTS))]
    return gpd.GeoDataFrame(
        {
            "height": HEIGHTS,
            "base": BASES,
            "land_use": ["residential", ["shop", "office"], None, "", "school", "a;b", 3, "park"],
        },
        geometry=geometries,
        crs=cat.CRS,
    )


def test_standardize_buildings():
    buildings = _buildings()
    copies = inv.snapshot(buildings)
    out = ci.standardize_buildings_gdf(buildings, land_uses_raw_column="land_use")
    inv.assert_unchanged([buildings], copies)
    assert ci.validate_buildings_gdf(out).ok
    assert out["buildingID"].is_unique
    assert out["height"].dtype == float and out["base"].dtype == float
    expected_heights = known_heights(pd.Series(HEIGHTS, dtype=object))
    pd.testing.assert_series_equal(out["height"], expected_heights, check_names=False)
    assert not out["base"].isna().any(), "a missing base is 0"
    assert out["base"].tolist() == [0.0, 0.0, 2.0, 0.0, -1.5, 0.0, 3.0, 0.0]
    assert np.allclose(out["area"], out.geometry.area)
    assert all(isinstance(cell, list) for cell in out["land_uses_raw"])
    _frames_equal(ci.standardize_buildings_gdf(out), out)


def test_standardize_buildings_refuses_overlaps_without_land_uses():
    buildings = _buildings().assign(land_uses_overlap=[[1.0]] * len(HEIGHTS))
    with pytest.raises(ValueError):
        ci.standardize_buildings_gdf(buildings)


def test_standardize_cityimage_inputs_returns_only_what_was_given():
    nodes, edges = cat.network_in("grid", "id_index")
    out = ci.standardize_cityimage_inputs(edges_gdf=edges, buildings_gdf=_buildings())
    assert set(out) == {"edges_gdf", "buildings_gdf"}


# --- files ----------------------------------------------------------------------------------

FORMATS = {"gpkg": "GPKG", "geojson": "GeoJSON", "shp": "ESRI Shapefile"}


def _lines(shape):
    lines = cat.SHAPES[shape]()
    lines["oneway"] = lines["oneway"].astype(int)  # a Shapefile has no boolean
    return lines


@pytest.mark.parametrize("extension", list(FORMATS))
@pytest.mark.parametrize("shape", FILE_SHAPES)
def test_network_from_file_is_network_from_lines(shape, extension, tmp_path):
    lines = _lines(shape)
    path = tmp_path / f"lines.{extension}"
    lines.to_crs("EPSG:4326" if extension == "geojson" else cat.CRS).to_file(
        path, driver=FORMATS[extension]
    )
    columns = ["name", "highway", "oneway"]
    nodes_f, edges_f = ci.network_from_file(str(path), 32632, other_columns=columns)
    nodes_l, edges_l = ci.network_from_lines(lines, cat.CRS, other_columns=columns)
    assert nodes_f.crs == cat.CRS and edges_f.crs == cat.CRS
    # GeoJSON goes through longitude/latitude: positions come back within a millimetre
    decimals = 3 if extension == "geojson" else 6
    assert inv.network_signature(nodes_f, edges_f, decimals=decimals) == inv.network_signature(
        nodes_l, edges_l, decimals=decimals
    )
    inv.assert_valid_network(nodes_f, edges_f, cat.CRS, three_d=shape == "three_d")
    assert sorted(edges_f["name"]) == sorted(edges_l["name"])
    assert sorted(edges_f["oneway"]) == sorted(edges_l["oneway"])


def _building_file(tmp_path):
    square = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    geometries = [affinity.translate(square, 40 * k, 0) for k in range(len(HEIGHTS))]
    geometries[1] = MultiPolygon(
        [affinity.translate(square, 40, 0), affinity.translate(square, 40, 400)]
    )
    geometries[2] = Polygon([(80, 0), (85, 0), (85, 5), (80, 5)])  # 25 m2: too small
    buildings = gpd.GeoDataFrame(
        {
            "h": [str(h) if h is not None else None for h in HEIGHTS],
            "b": [str(b) if b is not None else None for b in BASES],
            "use": ["residential", "shop", None, "", "school", "a", "3", "park"],
        },
        geometry=geometries,
        crs=cat.CRS,
    ).to_crs("EPSG:4326")
    path = tmp_path / "buildings.gpkg"
    buildings.to_file(path, driver="GPKG")
    return path


@pytest.mark.parametrize("study_area", [None, "polygon", "distance"])
def test_buildings_from_file(tmp_path, study_area):
    path = _building_file(tmp_path)
    kwargs = {}
    if study_area == "polygon":
        kwargs["case_study_area"] = Polygon([(-10, -10), (150, -10), (150, 100), (-10, 100)])
    elif study_area == "distance":
        kwargs["distance_from_center"] = 150
    out = ci.buildings_from_file(
        str(path),
        32632,
        height_field="h",
        base_field="b",
        land_uses_raw_field="use",
        min_area=200,
        min_height=5,
        **kwargs,
    )
    assert out.crs == cat.CRS
    assert (out.geometry.geom_type == "Polygon").all()
    assert (out.geometry.area >= 200 - 1e-6).all(), "a building below min_area"
    assert not (out["height"] < 5).any(), "a building lower than min_height"
    assert out["height"].isna().any(), "buildings without a height are kept"
    assert out["buildingID"].is_unique
    assert out["base"].dtype == float and not out["base"].isna().any()
    assert all(isinstance(cell, list) for cell in out["land_uses_raw"])
    assert out.index.equals(pd.RangeIndex(len(out)))
    if study_area == "polygon":
        assert out.geometry.within(kwargs["case_study_area"]).all()
        assert len(out) < len(ci.buildings_from_file(str(path), 32632, height_field="h"))
