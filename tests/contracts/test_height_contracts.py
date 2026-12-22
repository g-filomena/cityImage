"""Contracts of the elevations and heights.

Rasters (synthetic GeoTIFFs, against numpy/shapely oracles):

- ``_buildings_height_from_dem_dtm``: ``base`` is the ``base_stat`` of the valid DTM cells of a
  footprint (centre inside it, or every cell it touches with ``all_touched``), or, when it has
  none (a DTM leaving out the buildings), of every valid cell touching a ring around it, 5 m or
  two cells wide, whichever is wider; NaN without any. ``height`` is the ``top_stat`` of the
  valid DSM cells minus ``base``; a cell with nodata or below ``min_valid_elev`` is left out.
  Buildings that do not reach the raster are left out of the result.
- ``_buildings_base_from_dtm``: the same ``base``, on every row; NaN outside the raster.
- ``_assign_height_from_dtm``: ``z`` is the cell under the node, NaN where it is not valid or the
  node is off the raster.
- ``assign_elevations_from_rasters``: these together, every row kept.

All: the input frames are not modified, the geometry of a returned row is the input's, and
buildings given in another CRS than the raster's get the same values.

``assign_building_heights_from_other_gdf`` (vector): a building takes the lowest ``base`` and the
highest ``height`` of the detailed buildings it contains, those containing it, those whose own
best match it is with at least ``min_overlap`` of their area, and its own best match with at least
``min_overlap`` of its area; NaN without any, and a base is NaN when the layer has no
``base_field``. Every row and its index, geometry and other columns
are kept; the order of the rows does not matter.
"""

from __future__ import annotations

import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from shapely.geometry import MultiPolygon, Point, box

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

NODATA = -9999.0
_LONG = os.environ.get("HYPOTHESIS_PROFILE") in ("thorough", "noshrink")
MIN_VALID = -50.0


# --- rasters --------------------------------------------------------------------------------


@st.composite
def grids(draw):
    """A raster as a dict: values (rows from the north), origin, cell size, nodata."""
    rows, cols = draw(st.integers(3, 12)), draw(st.integers(3, 12))
    cell = draw(st.sampled_from([1.0, 2.5]))
    values = np.array(
        draw(
            st.lists(
                st.one_of(
                    st.integers(0, 60).map(float),
                    st.just(NODATA),
                    st.just(-120.0),  # below MIN_VALID
                ),
                min_size=rows * cols,
                max_size=rows * cols,
            )
        )
    ).reshape(rows, cols)
    nodata = draw(st.sampled_from([NODATA, None]))
    return {"values": values, "west": 100.0, "north": 200.0, "cell": cell, "nodata": nodata}


def _write(path, grid, crs=cat.CRS):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    rows, cols = grid["values"].shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        dtype="float64",
        crs=crs,
        transform=from_origin(grid["west"], grid["north"], grid["cell"], grid["cell"]),
        nodata=grid["nodata"],
    ) as dst:
        dst.write(grid["values"], 1)
    return str(path)


def _cells(grid):
    """(row, col, cell box, valid value or NaN) for every cell."""
    rows, cols = grid["values"].shape
    for r in range(rows):
        for c in range(cols):
            x0 = grid["west"] + c * grid["cell"]
            y1 = grid["north"] - r * grid["cell"]
            value = grid["values"][r, c]
            valid = value != NODATA if grid["nodata"] is not None else True
            valid = valid and value >= MIN_VALID
            yield (
                r,
                c,
                box(x0, y1 - grid["cell"], x0 + grid["cell"], y1),
                (value if valid else np.nan),
            )


def _zonal(grid, footprint, stat, all_touched):
    values = []
    for _, _, cell, value in _cells(grid):
        taken = cell.intersects(footprint) if all_touched else footprint.contains(cell.centroid)
        if taken and not np.isnan(value):
            values.append(value)
    if not values:
        return np.nan
    return float(np.mean(values) if stat == "mean" else np.max(values))


def _terrain(grid, footprint, stat, all_touched):
    """The terrain under a footprint, or else in the ring around it."""
    under = _zonal(grid, footprint, stat, all_touched)
    if not np.isnan(under):
        return under
    ring = footprint.buffer(max(5.0, 2 * grid["cell"])).difference(footprint)
    return _zonal(grid, ring, stat, True)


def _extent(grid):
    rows, cols = grid["values"].shape
    return box(
        grid["west"],
        grid["north"] - rows * grid["cell"],
        grid["west"] + cols * grid["cell"],
        grid["north"],
    )


# Footprints and points off the cell grid by 0.1 m, so no cell centre or cell edge lies on a
# footprint's outline (on it, whether a cell counts is a matter of rounding).
@st.composite
def footprints(draw):
    n = draw(st.integers(1, 6))
    shapes = []
    for _ in range(n):
        x = 90 + draw(st.integers(0, 40)) + 0.1
        y = 160 + draw(st.integers(0, 50)) + 0.1
        w, h = draw(st.integers(1, 12)) + 0.3, draw(st.integers(1, 12)) + 0.3
        shape = box(x, y, x + w, y + h)
        if draw(st.booleans()) and w > 3 and h > 3:
            shape = MultiPolygon([box(x, y, x + 1.3, y + h), box(x + 2.3, y, x + w, y + h)])
        shapes.append(shape)
    return shapes


BUILDING_LAYOUTS = ["id_index", "range_index", "shuffled", "sparse_index"]


def _layout(frame, layout):
    """A building frame as a caller may hand it over."""
    if layout == "id_index":
        return frame.set_index("buildingID", drop=False).rename_axis(None)
    if layout == "shuffled":
        return frame.sample(frac=1, random_state=5)
    if layout == "sparse_index":
        out = frame.iloc[::-1].copy()
        out.index = 100 + 3 * np.arange(len(out))
        return out
    return frame


def _buildings_frame(shapes, layout):
    frame = gpd.GeoDataFrame(
        {"buildingID": [7 + 5 * k for k in range(len(shapes))], "name": "x"},
        geometry=shapes,
        crs=cat.CRS,
    )
    return _layout(frame, layout)


@settings(max_examples=1000 if _LONG else 60, deadline=None)
@given(
    dtm=grids(),
    dsm=grids(),
    shapes=footprints(),
    layout=st.sampled_from(BUILDING_LAYOUTS),
    all_touched=st.booleans(),
    stats=st.sampled_from([("mean", "max"), ("max", "mean")]),
)
def test_building_bases_and_heights_from_rasters(
    dtm, dsm, shapes, layout, all_touched, stats, tmp_path_factory
):
    pytest.importorskip("rasterstats")
    folder = tmp_path_factory.mktemp("rasters")
    dsm = {**dsm, "values": np.resize(dsm["values"], dtm["values"].shape), "cell": dtm["cell"]}
    dtm_path, dsm_path = _write(folder / "dtm.tif", dtm), _write(folder / "dsm.tif", dsm)
    buildings = _buildings_frame(shapes, layout)
    copies = inv.snapshot(buildings)
    base_stat, top_stat = stats
    extent = _extent(dtm)

    expected_base = {
        b: _terrain(dtm, g, base_stat, all_touched)
        for b, g in zip(buildings["buildingID"], buildings.geometry, strict=True)
    }
    expected_top = {
        b: _zonal(dsm, g, top_stat, all_touched)
        for b, g in zip(buildings["buildingID"], buildings.geometry, strict=True)
    }
    reached = [
        b
        for b, g in zip(buildings["buildingID"], buildings.geometry, strict=True)
        if g.intersects(extent)
    ]

    # base only, every row
    based = (
        ci.height._buildings_base_from_dtm(buildings, dtm_path, base_stat, all_touched, MIN_VALID)
        if reached
        else None
    )
    if reached:
        assert based.index.equals(buildings.index)
        assert based.geometry.geom_equals_exact(buildings.geometry, 0).all()
        for b, value in zip(based["buildingID"], based["base"], strict=True):
            _close(value, expected_base[b] if b in reached else np.nan)

    # base and height, rows reaching the raster
    if not reached:
        with pytest.raises(ValueError):
            ci.height._buildings_height_from_dem_dtm(buildings, dsm_path, dtm_path)
        inv.assert_unchanged([buildings], copies)
        return
    out = ci.height._buildings_height_from_dem_dtm(
        buildings, dsm_path, dtm_path, base_stat, top_stat, all_touched, MIN_VALID
    )
    assert sorted(out["buildingID"]) == sorted(reached)
    source = buildings.set_index("buildingID", drop=False)
    for b, geometry, base, height in zip(
        out["buildingID"], out.geometry, out["base"], out["height"], strict=True
    ):
        assert geometry.equals_exact(source.loc[b, "geometry"], 0), "geometry changed"
        _close(base, expected_base[b])
        _close(height, expected_top[b] - expected_base[b])
    assert (out["name"] == "x").all()

    # all together: every row kept
    _, together = ci.assign_elevations_from_rasters(
        None,
        buildings,
        dtm_path,
        dsm_path,
        base_stat=base_stat,
        top_stat=top_stat,
        all_touched=all_touched,
        min_valid_elev=MIN_VALID,
    )
    assert together.index.equals(buildings.index)
    for b, base, height in zip(
        together["buildingID"], together["base"], together["height"], strict=True
    ):
        _close(base, expected_base[b] if b in reached else np.nan)
        _close(height, expected_top[b] - expected_base[b] if b in reached else np.nan)
    inv.assert_unchanged([buildings], copies)


def _close(got, expected):
    if np.isnan(expected):
        assert got is None or np.isnan(got), f"{got} where nothing is known"
    else:
        assert got == pytest.approx(expected, abs=1e-6)


@settings(max_examples=1000 if _LONG else 60, deadline=None)
@given(
    dtm=grids(),
    points=st.lists(st.tuples(st.integers(80, 150), st.integers(150, 215)), min_size=1, max_size=8),
)
def test_node_elevations_from_a_dtm(dtm, points, tmp_path_factory):
    pytest.importorskip("rasterstats")
    path = _write(tmp_path_factory.mktemp("dtm") / "dtm.tif", dtm)
    nodes = gpd.GeoDataFrame(
        {"nodeID": range(len(points))},
        geometry=[Point(x + 0.1, y + 0.1) for x, y in points],
        crs=cat.CRS,
    )
    copies = inv.snapshot(nodes)
    out = ci.height._assign_height_from_dtm(nodes, path, min_valid_elev=MIN_VALID)
    inv.assert_unchanged([nodes], copies)
    assert out.index.equals(nodes.index)
    assert out.geometry.geom_equals_exact(nodes.geometry, 0).all()
    cells = list(_cells(dtm))
    for point, z in zip(nodes.geometry, out["z"], strict=True):
        under = [value for _, _, cell, value in cells if cell.contains(point)]
        _close(z, under[0] if under else np.nan)


def test_rasters_give_the_same_values_whatever_the_input_crs(tmp_path):
    pytest.importorskip("rasterstats")
    rng = np.random.default_rng(3)
    dtm = {
        "values": rng.integers(0, 30, (40, 40)).astype(float),
        "west": 1000.0,
        "north": 2000.0,
        "cell": 2.0,
        "nodata": NODATA,
    }
    dsm = {**dtm, "values": dtm["values"] + rng.integers(3, 40, (40, 40))}
    dtm_path, dsm_path = _write(tmp_path / "dtm.tif", dtm), _write(tmp_path / "dsm.tif", dsm)
    buildings = gpd.GeoDataFrame(
        {"buildingID": [1, 2, 3]},
        geometry=[
            box(1010.1, 1930.1, 1030.4, 1950.4),
            box(1040.1, 1960.1, 1061.3, 1990.2),
            box(1003.3, 1925.3, 1008.2, 1932.6),
        ],
        crs=cat.CRS,
    )
    reference = ci.height._buildings_height_from_dem_dtm(buildings, dsm_path, dtm_path)
    lonlat = buildings.to_crs(4326)
    copies = inv.snapshot(lonlat)
    other = ci.height._buildings_height_from_dem_dtm(lonlat, dsm_path, dtm_path)
    inv.assert_unchanged([lonlat], copies)
    assert other.crs == lonlat.crs
    assert other.geometry.geom_equals_exact(lonlat.set_index("buildingID").geometry, 0).all()
    assert other["base"].to_numpy() == pytest.approx(reference["base"].to_numpy(), abs=0.5)
    based = ci.height._buildings_base_from_dtm(lonlat, dtm_path)
    assert based.crs == lonlat.crs
    nodes = gpd.GeoDataFrame(
        {"nodeID": [1, 2, 3]},
        geometry=[Point(1011.1, 1931.1), Point(1050.3, 1970.3), Point(900.0, 1950.0)],
        crs=cat.CRS,
    )
    reference_z = ci.height._assign_height_from_dtm(nodes, dtm_path)["z"].to_numpy()
    nodes_lonlat = nodes.to_crs(4326)
    copies = inv.snapshot(nodes_lonlat)
    other_nodes = ci.height._assign_height_from_dtm(nodes_lonlat, dtm_path)
    inv.assert_unchanged([nodes_lonlat], copies)
    assert other_nodes.geometry.geom_equals_exact(nodes_lonlat.geometry, 0).all()
    assert np.isnan(reference_z[2]) and np.isnan(other_nodes["z"].iloc[2])
    assert other_nodes["z"].to_numpy()[:2] == pytest.approx(reference_z[:2])
    assert based["base"].to_numpy() == pytest.approx(reference["base"].to_numpy(), abs=0.5)


# --- heights from a detailed layer ----------------------------------------------------------


@st.composite
def layers(draw):
    def boxes(n_min, n_max, size):
        n = draw(st.integers(n_min, n_max))
        out = []
        for _ in range(n):
            x, y = draw(st.integers(0, 30)), draw(st.integers(0, 30))
            w, h = draw(st.integers(1, size)), draw(st.integers(1, size))
            out.append(box(x, y, x + w, y + h))
        return out

    buildings = boxes(1, 6, 12)
    detailed = boxes(1, 8, 8)
    if draw(st.booleans()) and len(detailed) > 1:
        detailed[0] = (
            MultiPolygon([detailed[0], detailed[1]])
            if detailed[0].disjoint(detailed[1])
            else detailed[0]
        )
    heights = draw(
        st.lists(
            st.one_of(st.integers(3, 60).map(float), st.just(np.nan)),
            min_size=len(detailed),
            max_size=len(detailed),
        )
    )
    bases = draw(
        st.lists(st.integers(0, 20).map(float), min_size=len(detailed), max_size=len(detailed))
    )
    return buildings, detailed, heights, bases


def _detailed_oracle(buildings, detailed, heights, bases, min_overlap):
    parts = []
    for geometry, height, base in zip(detailed, heights, bases, strict=True):
        for part in getattr(geometry, "geoms", [geometry]):
            parts.append((part, height, base))
    taken = [set() for _ in buildings]
    for i, b in enumerate(buildings):
        for j, (d, _, _) in enumerate(parts):
            if b.contains(d) or d.contains(b):
                taken[i].add(j)
    # each detailed part to its best building, by the share of its own area
    for j, (d, _, _) in enumerate(parts):
        ratios = [d.intersection(b).area / d.area if d.intersects(b) else -1 for b in buildings]
        best = int(np.argmax(ratios))
        assume(ratios.count(ratios[best]) == 1 or ratios[best] < min_overlap)
        if ratios[best] >= min_overlap:
            taken[best].add(j)
    # each building to its best detailed part, by the share of its own area
    for i, b in enumerate(buildings):
        ratios = [b.intersection(d).area / b.area if b.intersects(d) else -1 for d, _, _ in parts]
        best = int(np.argmax(ratios))
        assume(ratios.count(ratios[best]) == 1 or ratios[best] < min_overlap)
        if ratios[best] >= min_overlap:
            taken[i].add(best)
    out = []
    for chosen in taken:
        hs = [parts[j][1] for j in chosen if not np.isnan(parts[j][1])]
        bs = [parts[j][2] for j in chosen]
        out.append((min(bs) if bs else np.nan, max(hs) if hs else np.nan))
    return out


@settings(max_examples=3000 if _LONG else 200)
@given(
    layer=layers(),
    min_overlap=st.sampled_from([0.2, 0.4, 0.8]),
    layout=st.sampled_from(BUILDING_LAYOUTS),
    with_bases=st.booleans(),
)
def test_heights_from_a_detailed_layer(layer, min_overlap, layout, with_bases):
    shapes, detailed_shapes, heights, bases = layer
    if not with_bases:
        bases = [np.nan] * len(detailed_shapes)
    buildings = _layout(
        gpd.GeoDataFrame(
            {"buildingID": [3 * k + 1 for k in range(len(shapes))], "height": 99.0, "kind": "b"},
            geometry=shapes,
            crs=cat.CRS,
        ),
        layout,
    )
    detailed = gpd.GeoDataFrame(
        {"buildingID": range(len(detailed_shapes)), "h": heights, "b": bases},
        geometry=detailed_shapes,
        crs=cat.CRS,
    )
    if not with_bases:
        detailed = detailed.drop(columns="b")
    copies = inv.snapshot(buildings, detailed)
    out = ci.assign_building_heights_from_other_gdf(
        buildings, detailed, cat.CRS, base_field="b", height_field="h", min_overlap=min_overlap
    )
    expected = _detailed_oracle(
        list(buildings.geometry), detailed_shapes, heights, bases, min_overlap
    )
    inv.assert_unchanged([buildings, detailed], copies)
    assert out.index.equals(buildings.index)
    assert out.geometry.geom_equals_exact(buildings.geometry, 0).all()
    assert (out["kind"] == "b").all()
    for (base, height), got_base, got_height in zip(
        expected, out["base"], out["height"], strict=True
    ):
        _close(got_base, base)
        _close(got_height, height)

    shuffled = detailed.sample(frac=1, random_state=2).reset_index(drop=True)
    again = ci.assign_building_heights_from_other_gdf(
        buildings, shuffled, cat.CRS, base_field="b", height_field="h", min_overlap=min_overlap
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame(again[["base", "height"]]), pd.DataFrame(out[["base", "height"]])
    )


def test_heights_from_a_detailed_layer_need_one_crs():
    buildings = gpd.GeoDataFrame({"buildingID": [1]}, geometry=[box(0, 0, 1, 1)], crs=cat.CRS)
    detailed = buildings.assign(height=5.0, base=0.0).to_crs(4326)
    with pytest.raises(ValueError, match="CRS"):
        ci.assign_building_heights_from_other_gdf(buildings, detailed, cat.CRS)
