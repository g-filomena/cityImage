"""Contracts of the static plots.

Every plotting function returns a figure and leaves its input frames as they were, for every kind
of layer a caller may pass: points, lines, polygons, their Multi* forms, a mix of them, one row,
no row; a numeric column with NaN, one value only, no value at all, a column of text with a
missing value; frames with a repeated index label or a non-default index; in every mode (plain,
categories, a classification scheme, user bins, a colour bar, a legend, sizes from a column).
The cases are not every combination of these options but every pair of them: each kind of layer
meets each set of values, each index and each mode at least once (``_pairs``).

The interactive map (``explore_city_image``) leaves its layers as they were and defines every
fill pattern in the page before a layer's style names it. Both maps draw the edges as the
structuring barriers alone would be drawn: parks are no edges of Lynch's. They draw them along the
same lines, the axes of the barriers: barriers nearer each other than ``_EDGE_JOIN`` as one line
between them, whatever their kinds, no line farther than ``_EDGE_JOIN / 2`` from a barrier, no
stub under ``_EDGE_STUB`` and nothing reaching less than ``_EDGE_REACH``, of any kind.
"""

from __future__ import annotations

import itertools
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString, MultiPoint, MultiPolygon, Point, box

import cityImage as ci
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("mapclassify")


def _geometries(kind, n):
    out = []
    for k in range(n):
        x = 10.0 * k
        out.append(
            {
                "points": Point(x, 0),
                "lines": LineString([(x, 0), (x + 5, 3)]),
                "polygons": box(x, 0, x + 6, 4),
                "multipoints": MultiPoint([(x, 0), (x + 2, 1)]),
                "multilines": MultiLineString([[(x, 0), (x + 2, 1)], [(x + 3, 0), (x + 4, 2)]]),
                "multipolygons": MultiPolygon([box(x, 0, x + 2, 2), box(x + 3, 0, x + 5, 2)]),
                "mixed": [Point(x, 0), LineString([(x, 0), (x + 5, 3)]), box(x, 0, x + 6, 4)][
                    k % 3
                ],
            }[kind]
        )
    return out


VALUES = {
    "numeric": lambda n: [float(k) * 1.5 - 2 for k in range(n)],
    "with_nan": lambda n: [np.nan if k % 3 == 1 else float(k) for k in range(n)],
    "constant": lambda n: [4.0] * n,
    "all_nan": lambda n: [np.nan] * n,
    "integers": lambda n: list(range(n)),
    "text": lambda n: [None if k % 4 == 3 else "abc"[k % 3] for k in range(n)],
}
KINDS = ["points", "lines", "polygons", "multipoints", "multilines", "multipolygons", "mixed"]
INDEXES = ["range", "sparse", "repeated"]


def _frame(kind, values, n=7, index="range"):
    gdf = gpd.GeoDataFrame(
        {"value": VALUES[values](n), "other": np.linspace(0.1, 1, n)},
        geometry=_geometries(kind, n),
        crs=cat.CRS,
    )
    if index == "sparse":
        gdf.index = 50 + 3 * np.arange(n)[::-1]
    elif index == "repeated" and n > 1:
        gdf.index = [0, 0, *range(1, n - 1)]
    return gdf


def _modes(values):
    numeric = values != "text"
    yield "plain", {}
    yield "categories", {"column": "value", "legend": True}
    if numeric:
        yield "quantiles", {"column": "value", "scheme": "quantiles", "classes": 3, "legend": True}
        yield "bins", {"column": "value", "bins": [0, 3, 6], "legend": True}
        yield "cbar", {"column": "value", "cbar": True}
        yield "sizes", {"column": "value", "cbar": True, "geometry_size_factor": 3}


def _pairs():
    """(kind, values, index, mode, kwargs) covering every pair of the four options: the index is
    the sum of the other three positions, modulo 3, so with any two options fixed it still takes
    every value as the third varies."""
    for (k, kind), (v, values) in itertools.product(enumerate(KINDS), enumerate(VALUES)):
        for m, (mode, kwargs) in enumerate(_modes(values)):
            yield kind, values, INDEXES[(k + v + m) % len(INDEXES)], mode, kwargs


CASES = [
    pytest.param(kind, values, index, mode, kwargs, id=f"{kind}-{values}-{index}-{mode}")
    for kind, values, index, mode, kwargs in _pairs()
]


def _grid_cases():
    """(kind, values, mode, kwargs) covering every pair of the three options: the mode turns with
    the kind and the values, and a kind that has not met a mode by then meets it on numbers."""
    met = set()
    for (k, kind), (v, values) in itertools.product(enumerate(KINDS), enumerate(VALUES)):
        modes = list(_modes(values))
        mode, kwargs = modes[(k + v) % len(modes)]
        met.add((kind, mode))
        yield pytest.param(kind, values, mode, kwargs, id=f"{kind}-{values}-{mode}")
    for kind in KINDS:
        for mode, kwargs in _modes("numeric"):
            if (kind, mode) not in met:
                yield pytest.param(kind, "numeric", mode, kwargs, id=f"{kind}-numeric-{mode}")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("kind, values, index, mode, kwargs", CASES)
def test_plot_gdf(kind, values, index, mode, kwargs):
    gdf = _frame(kind, values, index=index)
    base = _frame("polygons", "numeric", n=3)
    copies = inv.snapshot(gdf, base)
    fig = ci.plot_gdf(gdf, base_map_gdf=base, **kwargs)
    inv.assert_unchanged([gdf, base], copies)
    assert isinstance(fig, plt.Figure)


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("mode, kwargs", list(_modes("numeric")), ids=lambda v: str(v)[:12])
def test_plot_gdf_with_no_row_or_one(n, mode, kwargs):
    gdf = _frame("polygons", "numeric", n=n)
    copies = inv.snapshot(gdf)
    fig = ci.plot_gdf(gdf, **kwargs)
    inv.assert_unchanged([gdf], copies)
    assert isinstance(fig, plt.Figure)


@pytest.mark.parametrize("kind, values, mode, kwargs", list(_grid_cases()))
def test_plot_grids(kind, values, mode, kwargs):
    gdfs = [_frame(kind, values), _frame("polygons", values, n=4, index="sparse")]
    copies = inv.snapshot(*gdfs)
    fig = ci.plot_grid_gdfs_column(gdfs, ncols=2, titles=["a", "b"], **kwargs)
    assert isinstance(fig, plt.Figure)
    if "column" in kwargs:
        one = gdfs[0].assign(second=gdfs[0]["value"])
        copies_one = inv.snapshot(one)
        kwargs = {k: v for k, v in kwargs.items() if k != "column"}
        fig = ci.plot_grid_gdf_columns(one, columns=["value", "second"], ncols=2, **kwargs)
        assert isinstance(fig, plt.Figure)
        inv.assert_unchanged([one], copies_one)
    inv.assert_unchanged(gdfs, copies)


def _with_a_park(barriers, kinds):
    """``barriers`` of ``kinds`` and a park far from them, which the maps leave out."""
    barriers = barriers.assign(barrier_type=kinds)
    park = gpd.GeoDataFrame(
        {"barrier_type": ["park"]}, geometry=[box(300, 300, 400, 380)], crs=barriers.crs
    )
    return pd.concat([barriers, park], ignore_index=True)


def _drawn(fig):
    """The vertices of everything drawn on the figure's map."""
    return [p.vertices.tolist() for c in fig.axes[0].collections for p in c.get_paths()]


@pytest.mark.parametrize("lynch", ["ranked", "unranked", "absent"])
@pytest.mark.parametrize("gateways", [None, True])
def test_plot_city_image(lynch, gateways):
    from cityImage.pipeline import CityImage, CityImageConfig

    nodes, paths = cat.network("grid")
    landmarks = _frame("polygons", "numeric", n=5)
    districts = gpd.GeoDataFrame(
        {"district": [0, 1]}, geometry=[box(0, 0, 50, 100), box(50, 0, 100, 100)], crs=cat.CRS
    )
    barriers = _with_a_park(_frame("multilines", "numeric", n=3), ["water", "railway", None])
    for layer in (nodes, paths, landmarks):
        if lynch == "ranked":
            layer["lynch_class"] = [k % 5 for k in range(len(layer))]
        elif lynch == "unranked":
            layer["lynch_class"] = 0
    if gateways:
        nodes["gateway"] = [k % 2 for k in range(len(nodes))]
    layers = [paths, nodes, barriers, districts, landmarks]
    copies = inv.snapshot(*layers)
    image = CityImage(*layers, config=CityImageConfig(), metadata={})
    if gateways is None:
        fig = ci.plot_city_image(image)
    else:  # deprecated: image_of_the_city gives no gateways
        with pytest.warns(FutureWarning, match="gateways"):
            fig = ci.plot_city_image(image, gateways=gateways)
    inv.assert_unchanged(layers, copies)
    assert isinstance(fig, plt.Figure)
    if gateways is None:
        structuring = [
            ci.structuring_barriers(layer) if layer is barriers else layer for layer in layers
        ]
        as_structuring = ci.plot_city_image(
            CityImage(*structuring, config=CityImageConfig(), metadata={})
        )
        assert _drawn(fig) == _drawn(as_structuring)
    empty = CityImage(None, None, None, None, None, config=CityImageConfig(), metadata={})
    assert isinstance(ci.plot_city_image(empty), plt.Figure)


def _barrier_frame(*rows):
    """A barrier layer of ``(barrier_type, geometry)`` rows."""
    kinds, geometries = zip(*rows, strict=True)
    return gpd.GeoDataFrame({"barrier_type": list(kinds)}, geometry=list(geometries), crs=cat.CRS)


def _drawn_lines(edges):
    from cityImage.interactive import _edge_lines

    return MultiLineString(list(_edge_lines(edges)))


@pytest.mark.parametrize("gap", [20, 50, 70, 100])
@pytest.mark.parametrize("kinds", [("road", "road"), ("water", "road"), ("railway", "road")])
def test_the_maps_draw_barriers_nearer_than_the_join_as_one_line_between_them(kinds, gap):
    """Two barriers along each other nearer than ``_EDGE_JOIN`` are one edge, drawn along the
    line halfway between them (two carriageways of a road, a road along a river's bank or along
    a railway), whatever their kinds; farther apart, each is drawn along itself."""
    from cityImage.interactive import _EDGE_JOIN

    edges = _barrier_frame(
        (kinds[0], LineString([(0, 0), (1000, 0)])),
        (kinds[1], LineString([(0, gap), (1000, gap)])),
    )
    across = LineString([(500, -100), (500, gap + 100)]).intersection(_drawn_lines(edges))
    ys = sorted(point.y for point in getattr(across, "geoms", [across]))
    expected = [gap / 2] if gap < _EDGE_JOIN else [0, gap]
    assert len(ys) == len(expected) and np.allclose(ys, expected, atol=1.0), (ys, expected)


@pytest.mark.parametrize("share", [0.5, 2.0])
def test_the_maps_draw_no_stub_shorter_than_the_stub_length(share):
    """A branch with a free end shorter than ``_EDGE_STUB`` is not drawn; a longer one is, though
    alone it would reach less than ``_EDGE_REACH``: it joins a long road (a railway leaving it,
    a stub at a bridgehead or at the study area's edge)."""
    from cityImage.interactive import _EDGE_STUB

    length = share * _EDGE_STUB
    edges = _barrier_frame(
        ("road", LineString([(0, 0), (1000, 0)])),
        ("railway", LineString([(500, 0), (500, length)])),
    )
    lines = _drawn_lines(edges)
    assert lines.distance(Point(100, 0)) < 1.0 and lines.distance(Point(900, 0)) < 1.0
    assert (lines.distance(Point(500, 0.9 * length)) < 1.0) == (share >= 1)


@pytest.mark.parametrize("kind", ["road", "railway", "water"])
@pytest.mark.parametrize("share", [0.5, 0.9, 1.1, 2.0])
def test_the_maps_draw_a_barrier_alone_only_where_it_reaches_far_enough(kind, share):
    """A barrier alone is drawn along itself where it reaches ``_EDGE_REACH``, not where it
    reaches less, whatever its kind (a fragment between two tunnels, a short stretch of canal).
    The static map's dashed lines are the lines explore's band is drawn along."""
    from cityImage.interactive import _EDGE_REACH
    from cityImage.pipeline import CityImage, CityImageConfig

    alone = LineString([(0, 0), (share * _EDGE_REACH, 0)])
    edges = _barrier_frame((kind, alone), ("road", LineString([(0, 2000), (1000, 2000)])))
    lines = _drawn_lines(edges)
    assert (lines.distance(alone.interpolate(0.5, normalized=True)) < 1.0) == (share >= 1)
    image = CityImage(None, None, edges, None, None, config=CityImageConfig(), metadata={})
    dashed = [c for c in ci.plot_city_image(image).axes[0].collections if c.get_paths()]
    drawn = MultiLineString([p.vertices for c in dashed for p in c.get_paths()])
    assert drawn.symmetric_difference(lines).length < 1e-6


def test_the_maps_draw_no_line_farther_than_half_the_join_from_a_barrier():
    """The axes stay among the barriers they stand for: no vertex of a drawn line lies farther
    than ``_EDGE_JOIN / 2`` from a barrier, on a scene of a narrow river and a road across it,
    two carriageways with a railway along them, a ring and a lone curve."""
    from cityImage.interactive import _EDGE_JOIN

    edges = _barrier_frame(
        ("water", LineString([(0, 0), (2000, 0)])),
        ("water", LineString([(0, 40), (2000, 40)])),
        ("road", LineString([(1000, -500), (1000, 600)])),
        ("road", LineString([(0, 300), (2000, 300)])),
        ("road", LineString([(0, 320), (2000, 320)])),
        ("railway", LineString([(0, 370), (2000, 370)])),
        ("road", LineString([(2500, 0), (2900, 0), (2900, 400), (2500, 400), (2500, 0)])),
        (
            "railway",
            LineString([(np.cos(a) * 600, 1500 + np.sin(a) * 600) for a in np.linspace(0, 3, 40)]),
        ),
    )
    barriers = edges.geometry.union_all()
    lines = _drawn_lines(edges)
    vertices = MultiPoint([xy for line in lines.geoms for xy in line.coords])
    assert max(barriers.distance(point) for point in vertices.geoms) < _EDGE_JOIN / 2


# --- interactive map ------------------------------------------------------------------------


def _city_image(lynch, scores, geometry, index):
    from cityImage.pipeline import CityImage, CityImageConfig

    nodes, paths = cat.network("grid")
    landmarks = _frame("multipolygons" if geometry == "multi" else "polygons", "numeric", n=6)
    landmarks["buildingID"] = range(len(landmarks))
    districts = gpd.GeoDataFrame(
        {"district": [0, 1, 2]},
        geometry=[
            box(-20, -20, 50, 120),
            MultiPolygon([box(50, -20, 80, 50), box(85, -20, 120, 50)])
            if geometry == "multi"
            else box(50, -20, 120, 50),
            box(50, 50, 120, 120),
        ],
        crs=cat.CRS,
    )
    lines = _frame("multilines" if geometry == "multi" else "lines", "numeric", n=3)
    lines = lines.assign(geometry=lines.geometry.scale(100, 100, origin=(0, 0)))  # long enough
    barriers = _with_a_park(lines, ["water", "railway", None])
    nodes["district"] = [k % 3 for k in range(len(nodes))]
    for layer, score in ((nodes, "Bc"), (paths, "Ab"), (landmarks, "gScore")):
        n = len(layer)
        layer[score] = np.linspace(0, 1, n)
        layer[score + "_sc"] = layer[score]
        if scores == "nan":
            layer.loc[layer.index[::2], [score, score + "_sc"]] = np.nan
        if lynch == "ranked":
            layer["lynch_class"] = [k % 5 for k in range(n)]
        elif lynch == "unranked":
            layer["lynch_class"] = 0
        if index == "repeated" and n > 1:
            layer.index = [0, 0, *range(1, n - 1)]
    layers = [paths, nodes, barriers, districts, landmarks]
    return CityImage(*layers, config=CityImageConfig(), metadata={}), layers


@pytest.mark.parametrize("lynch", ["ranked", "unranked", "absent"])
@pytest.mark.parametrize("scores", ["known", "nan"])
@pytest.mark.parametrize("geometry", ["simple", "multi"])
@pytest.mark.parametrize("index", ["ids", "repeated"])
def test_explore_city_image(lynch, scores, geometry, index):
    pytest.importorskip("folium")
    from cityImage.interactive import _edge_band

    image, layers = _city_image(lynch, scores, geometry, index)
    copies = inv.snapshot(*layers)
    m = ci.explore_city_image(image)
    html = m.get_root().render()
    inv.assert_unchanged(layers, copies)
    assert "leaflet" in html.lower()
    band, structuring = (_edge_band(e) for e in (image.edges, ci.structuring_barriers(image.edges)))
    assert (band is None) == (structuring is None)
    assert band is None or band.union_all().equals(structuring.union_all())
    # a pattern is defined in the page before a layer's style names it (else a plain fill)
    for used in re.finditer(r'"fillPattern": (\w+)', html):
        assert 0 <= html.find(f"var {used.group(1)} =") < used.start(), used.group(1)


@pytest.mark.parametrize("present", ["paths", "nodes", "edges", "districts", "landmarks"])
def test_explore_city_image_with_one_element(present):
    pytest.importorskip("folium")
    from cityImage.pipeline import CityImage

    image, _ = _city_image("ranked", "known", "simple", "ids")
    only = {name: None for name in ("paths", "nodes", "edges", "districts", "landmarks")}
    only[present] = getattr(image, present)
    one = CityImage(**only, config=image.config, metadata={})
    assert "leaflet" in ci.explore_city_image(one).get_root().render().lower()
    nothing = CityImage(**{k: None for k in only}, config=image.config, metadata={})
    with pytest.raises(ValueError):
        ci.explore_city_image(nothing)
