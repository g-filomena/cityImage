"""Contracts of land uses.

From another layer (``land_use_from_polygons`` / ``land_use_from_points`` /
``land_use_from_other_gdf``), checked against plain shapely:

- polygons: a building takes the labels of every polygon covering at least
  ``min_overlap_threshold`` of its area, each polygon's share split evenly among its labels,
  summed by label and rescaled to add up to 1 (to three decimals); labels in decreasing overlap;
- points: the labels of the points on the building, each once, in the points' order;
- a building with no match gets ``[default_land_use]`` (and an overlap of ``[1.0]``) or ``[]``;
- the result does not depend on the order or index of either layer; neither input is modified;
  the output keeps the buildings' index and rows.

The classification of OSM tags (``raw_land_uses_from_osm`` ->
``classify_raw_land_uses_into_osm_groups`` -> ``classify_land_uses_into_dmas``): every row gets a
list, none is lost, the index is kept, the input is not modified, and the same tags give the same
labels whatever the row order.
"""

from __future__ import annotations

from collections import defaultdict

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import affinity
from shapely.geometry import MultiPoint, Point, Polygon

import cityImage as ci
from cityImage.landuse.utils import _to_list
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

SQUARE = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])


def _buildings():
    geometries = [affinity.translate(SQUARE, 20 * i, 20 * j) for i in range(4) for j in range(3)]
    geometries.append(Polygon([(200, 200), (200, 200), (200, 200)]).buffer(0) or SQUARE)
    return gpd.GeoDataFrame(
        {
            "buildingID": np.arange(len(geometries[:12])) * 5 + 3,
            "name": [f"b{k}" for k in range(12)],
        },
        geometry=geometries[:12],
        crs=cat.CRS,
    )


def _polygons():
    rows = [
        (["residential"], Polygon([(-5, -5), (35, -5), (35, 55), (-5, 55)])),  # the left half
        ("commercial", Polygon([(25, -5), (85, -5), (85, 30), (25, 30)])),  # the lower right
        (["shop", "office"], SQUARE),  # exactly building 0
        ("school", SQUARE),  # exactly building 0 too, another label
        (["park", "park"], affinity.translate(SQUARE, 60, 40)),  # a repeated label
        (None, affinity.translate(SQUARE, 60, 20)),  # no label
        ("sliver", Polygon([(60, 0), (61, 0), (61, 10), (60, 10)])),  # 10 % of a building
    ]
    labels, geometries = zip(*rows, strict=True)
    return gpd.GeoDataFrame({"use": list(labels)}, geometry=list(geometries), crs=cat.CRS)


def _points():
    rows = [
        ("cafe", Point(5, 5)),
        (["bank", "cafe"], Point(6, 6)),
        ("bar", MultiPoint([(25, 5), (45, 5)])),
        ("museum", Point(30, 30)),  # on no building
        ("kiosk", Point(10, 5)),  # on building 0's edge
        (None, Point(65, 65)),
    ]
    labels, geometries = zip(*rows, strict=True)
    return gpd.GeoDataFrame({"use": list(labels)}, geometry=list(geometries), crs=cat.CRS)


def _layout(gdf, layout):
    if layout == "shuffled":
        return gdf.sample(frac=1, random_state=5)
    if layout == "reversed":
        out = gdf.iloc[::-1].copy()
        out.index = 100 + np.arange(len(out)) * 3
        return out
    return gdf


def _expected_polygons(building, polygons, threshold):
    shares = defaultdict(float)
    for labels, polygon in zip(polygons["use"], polygons.geometry, strict=True):
        fraction = polygon.intersection(building).area / building.area
        labels = list(dict.fromkeys(_to_list(labels)))
        if fraction <= 0 or fraction < threshold or not labels:
            continue
        for label in labels:
            shares[label] += fraction / len(labels)
    total = sum(shares.values())
    return {label: share / total for label, share in shares.items()}


LAYOUTS = ["as_is", "shuffled", "reversed"]


@pytest.mark.parametrize("threshold", [0.0, 0.2, 0.5])
@pytest.mark.parametrize("other_layout", LAYOUTS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_land_use_from_polygons(layout, other_layout, threshold):
    buildings, polygons = _layout(_buildings(), layout), _layout(_polygons(), other_layout)
    copies = inv.snapshot(buildings, polygons)
    out = ci.land_use_from_polygons(
        buildings, polygons, "lu", "use", min_overlap_threshold=threshold, overlap_column_name="ov"
    )
    inv.assert_unchanged([buildings, polygons], copies)
    assert out.index.equals(buildings.index)
    for name, building, labels, overlaps in zip(
        out["name"], out.geometry, out["lu"], out["ov"], strict=True
    ):
        expected = _expected_polygons(building, polygons, threshold)
        assert set(labels) == set(expected), f"{name}: {labels} vs {sorted(expected)}"
        assert len(labels) == len(overlaps) == len(set(labels))
        for label, overlap in zip(labels, overlaps, strict=True):
            assert overlap == pytest.approx(expected[label], abs=1.5e-3), f"{name} {label}"
        if labels:
            assert sum(overlaps) == pytest.approx(1.0, abs=1e-9)
            assert list(overlaps) == sorted(overlaps, reverse=True)


@pytest.mark.parametrize("other_layout", LAYOUTS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_land_use_from_points(layout, other_layout):
    buildings, points = _layout(_buildings(), layout), _layout(_points(), other_layout)
    copies = inv.snapshot(buildings, points)
    out = ci.land_use_from_points(buildings, points, "lu", "use")
    inv.assert_unchanged([buildings, points], copies)
    assert out.index.equals(buildings.index)
    for name, building, labels in zip(out["name"], out.geometry, out["lu"], strict=True):
        expected = {
            label
            for value, point in zip(points["use"], points.geometry, strict=True)
            if point.intersects(building)
            for label in _to_list(value)
        }
        assert set(labels) == expected and len(labels) == len(set(labels)), name


@pytest.mark.parametrize("fill", [True, False])
@pytest.mark.parametrize("kind", ["points", "polygons"])
def test_land_use_from_other_gdf_defaults(kind, fill):
    buildings = _buildings()
    other = _points() if kind == "points" else _polygons()
    out = ci.land_use_from_other_gdf(
        buildings,
        other,
        "lu",
        "use",
        overlap_column_name="ov",
        fill_default_when_no_match=fill,
        default_land_use="unknown",
    )
    direct = (
        ci.land_use_from_points(buildings, other, "lu", "use")
        if kind == "points"
        else ci.land_use_from_polygons(buildings, other, "lu", "use", overlap_column_name="ov")
    )
    for labels, matched in zip(out["lu"], direct["lu"], strict=True):
        if matched:
            assert labels == matched
        else:
            assert labels == (["unknown"] if fill else [])
    if kind == "points":
        assert "ov" not in out.columns
    else:
        for labels, overlaps in zip(out["lu"], out["ov"], strict=True):
            assert len(labels) == len(overlaps)


def test_land_use_from_other_gdf_refuses_mixed_or_empty_layers():
    buildings = _buildings()
    mixed = pd.concat([_points(), _polygons()], ignore_index=True)
    with pytest.raises(ValueError):
        ci.land_use_from_other_gdf(buildings, mixed, "lu", "use")
    with pytest.raises(ValueError):
        ci.land_use_from_other_gdf(buildings, _points().iloc[:0], "lu", "use")
    with pytest.raises(ValueError):
        ci.land_use_from_other_gdf(buildings, _points().to_crs("EPSG:4326"), "lu", "use")


# --- classification of OSM tags -------------------------------------------------------------

from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

TAG_COLUMNS = (*ci.landuse.OSM_DOMAINS, "building:use:retail", "building:use:residential")


def _registry_values(domain):
    return sorted(ci.landuse.OSM_DOMAIN_VALUE_TO_GROUP.get(domain, {}))


def _messy(value):
    """A value as OSM data carries it: case, spaces, several values in one tag."""
    return st.sampled_from([value, value.upper(), f" {value} ", value.replace("_", " ")])


def tag_value(column):
    known = _registry_values(column) or ["yes"]
    single = st.sampled_from(known).flatmap(_messy)
    return st.one_of(
        st.none(),
        st.just(np.nan),
        single,
        st.lists(st.sampled_from(known), min_size=1, max_size=3).map("; ".join),
        st.lists(st.sampled_from(known), max_size=3),
        st.sampled_from(["yes", "no", "0", "false", "", "n/a", "unknown_value_xyz", "NULL"]),
    )


@st.composite
def osm_buildings(draw):
    n = draw(st.integers(1, 12))
    columns = draw(st.lists(st.sampled_from(TAG_COLUMNS), min_size=1, max_size=5, unique=True))
    data = {column: [draw(tag_value(column)) for _ in range(n)] for column in columns}
    data["buildingID"] = list(range(10, 10 + 3 * n, 3))
    gdf = gpd.GeoDataFrame(
        data,
        geometry=[affinity.translate(SQUARE, 20 * k, 0) for k in range(n)],
        crs=cat.CRS,
    )
    gdf.index = draw(st.sampled_from([pd.RangeIndex(n), pd.Index(data["buildingID"])]))
    return gdf


def _chain(buildings, default="residential"):
    derived = ci.raw_land_uses_from_osm(buildings, default=default)
    grouped = ci.classify_raw_land_uses_into_osm_groups(derived)
    return ci.classify_land_uses_into_dmas(grouped)


@given(buildings=osm_buildings(), default=st.sampled_from(["residential", ""]))
def test_land_use_chain_on_osm_tags(buildings, default):
    copies = inv.snapshot(buildings)
    out = _chain(buildings, default)
    inv.assert_unchanged([buildings], copies)
    assert out.index.equals(buildings.index)
    groups = set(ci.landuse.OSM_MACRO_GROUP_LABELS) | {ci.landuse.UNCLASSIFIED}
    for raw, labels, dma in zip(out["land_uses_raw"], out["land_uses"], out["DMA"], strict=True):
        assert isinstance(raw, list) and isinstance(labels, list) and isinstance(dma, str)
        assert all(isinstance(t, str) and t.count(":") == 2 for t in raw), raw
        assert len(labels) == len(set(labels)), labels
        assert set(labels) <= groups, sorted(set(labels) - groups)
        if default:
            assert raw, "a building without tags gets the default"


@given(buildings=osm_buildings())
def test_land_use_chain_classifies_each_building_on_its_own(buildings):
    """No building's labels depend on the others: alone, or in another order, the same."""
    whole = _chain(buildings)
    shuffled = _chain(buildings.sample(frac=1, random_state=2))
    for column in ("land_uses_raw", "land_uses", "DMA"):
        assert shuffled[column].loc[whole.index].tolist() == whole[column].tolist(), column
    for position in range(min(len(buildings), 3)):
        alone = _chain(buildings.iloc[[position]])
        for column in ("land_uses_raw", "land_uses", "DMA"):
            assert alone[column].iloc[0] == whole[column].iloc[position], column


# --- sparse (non-OSM) land uses -------------------------------------------------------------

MAPPING = {"Retail": "shop", "OFFICES": ["office", "commercial"], "home": "residential"}


def _sparse_layer():
    rows = [
        ("home", Polygon([(-5, -5), (35, -5), (35, 55), (-5, 55)])),
        (["Retail", "offices"], Polygon([(25, -5), (85, -5), (85, 30), (25, 30)])),
        ("Unmapped thing", affinity.translate(SQUARE, 60, 40)),
        (None, affinity.translate(SQUARE, 40, 40)),
        ("n/a", affinity.translate(SQUARE, 20, 40)),
    ]
    labels, geometries = zip(*rows, strict=True)
    return gpd.GeoDataFrame({"use": list(labels)}, geometry=list(geometries), crs=cat.CRS)


def _mapped(value, preserve):
    lookup = {k.lower(): v for k, v in MAPPING.items()}
    out = []
    for raw in _to_list(value):
        if raw is None or str(raw).strip().lower() in ci.landuse.NULL_STRINGS:
            continue
        target = lookup.get(str(raw).strip().lower(), str(raw).strip() if preserve else "unknown")
        out += [t for t in _to_list(target) if t not in out]
    return out


@pytest.mark.parametrize("preserve", [True, False])
@pytest.mark.parametrize("other_layout", LAYOUTS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_attach_sparse_land_uses(layout, other_layout, preserve):
    buildings, layer = _layout(_buildings(), layout), _layout(_sparse_layer(), other_layout)
    copies = inv.snapshot(buildings, layer)
    out = ci.attach_sparse_land_uses(
        buildings, layer, "use", mapping=MAPPING, preserve_unmapped=preserve
    )
    inv.assert_unchanged([buildings, layer], copies)
    assert out.index.equals(buildings.index)
    for name, building, labels, overlaps in zip(
        out["name"], out.geometry, out["land_uses"], out["land_uses_overlap"], strict=True
    ):
        shares = defaultdict(float)
        for value, polygon in zip(layer["use"], layer.geometry, strict=True):
            area = polygon.intersection(building).area
            groups = _mapped(value, preserve)
            if area > 0 and groups:
                for group in groups:
                    shares[group] += area / len(groups)
        total = sum(shares.values())
        expected = {g: s / total for g, s in shares.items()} if total else {"unknown": 1.0}
        got = dict(zip(labels, overlaps, strict=True))
        assert set(got) == set(expected), f"{name}: {labels} vs {sorted(expected)}"
        for group, share in expected.items():
            assert got[group] == pytest.approx(share, abs=1e-9), f"{name} {group}"
        assert list(overlaps) == sorted(overlaps, reverse=True), f"{name}: not by weight"


@pytest.mark.parametrize("preserve", [True, False])
def test_classify_sparse_land_uses(preserve):
    values = ["home", ["Retail", "OFFICES"], None, "n/a", "Unmapped thing", " retail "]
    buildings = _buildings().iloc[: len(values)].assign(use=values)
    copies = inv.snapshot(buildings)
    out = ci.classify_sparse_land_uses(
        buildings, "use", mapping=MAPPING, preserve_unmapped=preserve
    )
    inv.assert_unchanged([buildings], copies)
    for value, labels in zip(values, out["land_uses"], strict=True):
        assert labels == (_mapped(value, preserve) or ["unknown"]), value
