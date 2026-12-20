"""Tests for the hard building loading split."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

import cityImage as ci


def test_select_buildings_by_study_area_with_polygon():
    buildings = gpd.GeoDataFrame(
        {"buildingID": [1, 2]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(5, 5), (6, 5), (6, 6), (5, 6)]),
        ],
        crs="EPSG:32632",
    )
    study_area = Polygon([(-1, -1), (2, -1), (2, 2), (-1, 2)])

    selected = ci.select_buildings_by_study_area(buildings, method="polygon", polygon=study_area)

    assert selected["buildingID"].tolist() == [1]


def test_standardize_buildings_preserves_raw_land_use_provenance():
    raw = gpd.GeoDataFrame(
        {"height_m": [10.0], "kind": ["retail"]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
        crs="EPSG:32632",
    )

    standardized = ci.standardize_buildings_gdf(
        raw,
        land_uses_raw_column="kind",
        add_area=True,
    )

    assert standardized["buildingID"].tolist() == [0]
    assert standardized["land_uses_raw"].tolist() == [["retail"]]
    assert "land_uses" not in standardized.columns
    assert "land_uses_overlap" not in standardized.columns
    assert standardized["area"].tolist() == [1.0]


@pytest.mark.parametrize(
    ("value", "metres"),
    [
        ("12", 12.0),
        ("12,5 m", 12.5),
        ("40'", 40 * 0.3048),
        ("40 ft", 40 * 0.3048),
        ("40'6\"", 40 * 0.3048 + 6 * 0.0254),
        ('6"', 6 * 0.0254),
        ("40 Ft", 40 * 0.3048),
        ("40FT", 40 * 0.3048),
        ("40 ft.", 40 * 0.3048),
        ("40 ft 6 in.", 40 * 0.3048 + 6 * 0.0254),
        ("40'6''", 40 * 0.3048 + 6 * 0.0254),
        ("40′", 40 * 0.3048),
        ("40′6″", 40 * 0.3048 + 6 * 0.0254),
        ("40 m", 40.0),
        ("40 metres", 40.0),
        ("12'5", 12 * 0.3048 + 5 * 0.0254),
        ("40 in", 40 * 0.0254),
        ("about 30", 30.0),
        ("tall", None),
    ],
)
def test_parse_height_reads_metres_and_feet(value, metres):
    from cityImage.buildings import parse_height

    assert parse_height(value) == (pytest.approx(metres) if metres is not None else None)
