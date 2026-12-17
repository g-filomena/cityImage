"""Contracts of the building helpers.

- ``select_buildings_by_study_area``: exactly the buildings within the area, with their index,
  columns and dtypes; the input left as it was; an empty input comes back empty, as it was;
  ``method="polygon"`` without a polygon, or another method, raises.
- The one reading of heights (``parse_height``, ``known_heights``, ``known_bases``): a number,
  written in any of the ways OSM tags carry it, reads as that number in metres; feet and inches
  are converted; a height is NaN unless above zero, a base is 0 when unknown; both are float
  columns on the input's index.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shapely import affinity
from shapely.geometry import Polygon

import cityImage as ci
from cityImage.buildings import known_bases, known_heights, parse_height
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv


def _buildings(index=None):
    square = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    geometries = [affinity.translate(square, 30 * i, 30 * j) for i in range(5) for j in range(5)]
    gdf = gpd.GeoDataFrame(
        {
            "buildingID": np.arange(len(geometries)) * 3 + 7,
            "height": np.linspace(3, 30, len(geometries)),
            "name": [f"b{k}" for k in range(len(geometries))],
        },
        geometry=geometries,
        crs=cat.CRS,
    )
    if index is not None:
        gdf.index = index
    return gdf


AREAS = {
    "inside": Polygon([(-5, -5), (75, -5), (75, 75), (-5, 75)]),
    "cutting": Polygon([(5, 5), (65, 5), (65, 65), (5, 65)]),  # crosses the outer buildings
    "nothing": Polygon([(1000, 1000), (1100, 1000), (1100, 1100)]),
}


@pytest.mark.parametrize("index", ["range", "ids", "shuffled"])
@pytest.mark.parametrize("area", list(AREAS))
def test_select_buildings_by_polygon(area, index):
    buildings = _buildings()
    if index == "ids":
        buildings = buildings.set_index("buildingID", drop=False)
    elif index == "shuffled":
        buildings = buildings.sample(frac=1, random_state=4)
    copies = inv.snapshot(buildings)
    out = ci.select_buildings_by_study_area(buildings, method="polygon", polygon=AREAS[area])
    inv.assert_unchanged([buildings], copies)
    expected = buildings[[g.within(AREAS[area]) for g in buildings.geometry]]
    assert out.index.equals(expected.index)
    assert list(out.columns) == list(buildings.columns)
    assert (out.dtypes == buildings.dtypes).all()
    assert out.crs == buildings.crs


@pytest.mark.parametrize("distance", [0, 15, 40, 1000])
def test_select_buildings_by_distance(distance):
    buildings = _buildings()
    out = ci.select_buildings_by_study_area(buildings, method="distance", distance=distance)
    circle = buildings.geometry.union_all().centroid.buffer(distance)
    assert list(out.index) == [i for i, g in buildings.geometry.items() if g.within(circle)]


def test_select_buildings_refuses_a_missing_polygon_or_method():
    buildings = _buildings()
    with pytest.raises(ValueError, match="needs a polygon"):
        ci.select_buildings_by_study_area(buildings)
    with pytest.raises(ValueError):
        ci.select_buildings_by_study_area(buildings, method="bbox")


def test_select_buildings_on_an_empty_frame_keeps_its_dtypes():
    empty = _buildings().iloc[:0]
    out = ci.select_buildings_by_study_area(empty, method="polygon", polygon=AREAS["inside"])
    assert out.empty and (out.dtypes == empty.dtypes).all() and out.crs == empty.crs


# --- heights --------------------------------------------------------------------------------

metres = st.floats(-500, 1000, allow_nan=False).map(lambda v: round(v, 2))


@given(value=metres, form=st.sampled_from(["{}", "{} m", "{}m", " {} ", "{} metres", "~{}"]))
def test_parse_height_reads_a_number_however_written(value, form):
    assert parse_height(form.format(value)) == pytest.approx(value)
    assert parse_height(value) == pytest.approx(value)
    assert parse_height([value, 99]) == pytest.approx(value)


@given(value=st.floats(0, 1000, allow_nan=False).map(lambda v: round(v, 2)))
def test_parse_height_reads_a_decimal_comma(value):
    assert parse_height(f"{value}".replace(".", ",")) == pytest.approx(value)


@given(feet=st.integers(0, 300), inches=st.integers(0, 11))
def test_parse_height_converts_feet_and_inches(feet, inches):
    metres_ = feet * 0.3048 + inches * 0.0254
    for text in (f"{feet}'{inches}\"", f"{feet}′{inches}″", f"{feet} ft {inches} in"):
        assert parse_height(text) == pytest.approx(metres_), text
    assert parse_height(f"{feet} ft") == pytest.approx(feet * 0.3048)
    assert parse_height(f"{feet}'") == pytest.approx(feet * 0.3048)


@pytest.mark.parametrize("value", [None, np.nan, "", "tall", "unknown", [], pd.NA])
def test_parse_height_of_no_number_is_none(value):
    assert parse_height(value) is None


@given(
    values=st.lists(
        st.one_of(
            st.none(),
            metres,
            metres.map(str),
            metres.map(lambda v: f"{v} m"),
            st.sampled_from(["", "tall", "12;14", "n/a"]),
        ),
        max_size=20,
    ),
    offset=st.integers(0, 1000),
)
def test_known_heights_and_bases(values, offset):
    series = pd.Series(values, dtype=object, index=pd.RangeIndex(offset, offset + len(values)))
    copy = series.copy()
    heights, bases = known_heights(series), known_bases(series)
    pd.testing.assert_series_equal(series, copy)
    for out in (heights, bases):
        assert out.dtype == float and out.index.equals(series.index)
    for value, height, base in zip(values, heights, bases, strict=True):
        read = parse_height(value)
        if read is None:
            assert math.isnan(height) and base == 0.0
        else:
            assert base == read
            assert (height == read) if read > 0 else math.isnan(height)
