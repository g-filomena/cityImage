"""Contracts of the static plots.

Every plotting function returns a figure and leaves its input frames as they were, for every kind
of layer a caller may pass: points, lines, polygons, their Multi* forms, a mix of them, one row,
no row; a numeric column with NaN, one value only, no value at all, a column of text with a
missing value; frames with a repeated index label or a non-default index; in every mode (plain,
categories, a continuous scale, a classification scheme, user bins, sizes from a column), the
options going to ``GeoDataFrame.plot``. The cases are not every combination of these options but
every pair of them: each kind of layer meets each set of values, each index and each mode at
least once (``_pairs``). The panels of a grid share one scale: a category or class has one colour
in every panel, a continuous scale one norm. A size given row by row stays with its row, though
the larger values are drawn over the smaller. Lines have round ends and joins, unless the caller
gives others.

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
from matplotlib.collections import LineCollection  # noqa: E402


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
    yield "categories", {"column": "value", "categorical": True, "legend": True}
    yield (  # in a grid, a category one panel lacks is empty there
        "sized_categories",
        {"column": "value", "categorical": True, "legend": True, "markersize": "other"},
    )
    if numeric:
        yield "continuous", {"column": "value", "legend": True}
        yield "quantiles", {"column": "value", "scheme": "quantiles", "k": 3, "legend": True}
        yield (
            "bins",
            {
                "column": "value",
                "scheme": "UserDefined",
                "classification_kwds": {"bins": [0, 3, 6]},
                "legend": True,
            },
        )
        yield "sizes", {"column": "value", "legend": True, "markersize": "other"}
        yield (  # every value above the bins: two empty classes, drawn with a size of points
            "empty_classes",
            {
                "column": "value",
                "scheme": "UserDefined",
                "classification_kwds": {"bins": [-100, -50]},
                "markersize": "other",
                "legend": True,
            },
        )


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


@pytest.mark.parametrize("capstyle", [None, "butt"], ids=["default", "given"])
@pytest.mark.parametrize("kind", ["lines", "multilines", "mixed"])
@pytest.mark.parametrize("mode, kwargs", list(_modes("numeric")), ids=lambda v: str(v)[:12])
def test_lines_are_drawn_with_round_ends_and_joins(kind, mode, kwargs, capstyle):
    given = {} if capstyle is None else {"capstyle": capstyle}
    ax = ci.plot_gdf(_frame(kind, "numeric"), **kwargs, **given).axes[0]
    expected = (capstyle or "round", "round")
    drawn = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert drawn
    assert all((c.get_capstyle(), c.get_joinstyle()) == expected for c in drawn)
    # an empty category or class of lines (its legend entry), drawn with Axes.plot
    assert all(
        (line.get_solid_capstyle(), line.get_solid_joinstyle()) == expected for line in ax.lines
    )


@pytest.mark.parametrize("share", [True, False], ids=["shared", "own"])
@pytest.mark.parametrize("kind, values, mode, kwargs", list(_grid_cases()))
def test_plot_grid(kind, values, mode, kwargs, share):
    gdfs = [_frame(kind, values), _frame("polygons", values, n=4, index="sparse")]
    copies = inv.snapshot(*gdfs)
    column = kwargs.get("column")
    kwargs = {k: v for k, v in kwargs.items() if k != "column"}
    fig = ci.plot_grid(gdfs, column, ncols=2, share=share, titles=["a", "b"], **kwargs)
    assert isinstance(fig, plt.Figure)
    if column is not None:
        one = gdfs[0].assign(second=gdfs[0]["value"])
        copies_one = inv.snapshot(one)
        fig = ci.plot_grid(one, ["value", "second"], ncols=2, share=share, **kwargs)
        assert isinstance(fig, plt.Figure)
        inv.assert_unchanged([one], copies_one)
    inv.assert_unchanged(gdfs, copies)


def _two_panels():
    """Two layers of polygons whose values overlap only in part."""
    first = _frame("polygons", "numeric")
    second = _frame("polygons", "numeric", n=4, index="sparse")
    return first, second.assign(value=second["value"] * 3)


def _colour_by_label(ax):
    """The fill of each labelled collection of ``ax``: one per category or class."""
    return {
        c.get_label(): tuple(np.round(c.get_facecolor()[0], 6))
        for c in ax.collections
        if not c.get_label().startswith("_") and len(c.get_facecolor())
    }


@pytest.mark.parametrize(
    "kwargs",
    [{"categorical": True}, {"scheme": "quantiles", "k": 3}],
    ids=["categories", "classes"],
)
def test_the_panels_of_a_grid_give_a_category_or_class_one_colour(kwargs):
    fig = ci.plot_grid(list(_two_panels()), "value", legend=True, **kwargs)
    first, second = (_colour_by_label(ax) for ax in fig.axes[:2])
    (legend,) = fig.legends
    assert set(first) == set(second) == {text.get_text() for text in legend.texts}
    assert first == second


def test_the_panels_of_a_grid_share_one_continuous_scale():
    layers = _two_panels()
    fig = ci.plot_grid(list(layers), "value", legend=True)
    values = pd.concat([layer["value"] for layer in layers])
    limits = {(c.norm.vmin, c.norm.vmax) for ax in fig.axes[:2] for c in ax.collections}
    assert limits == {(values.min(), values.max())}
    assert len(fig.axes) == 3  # the two panels and the one colour bar


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"categorical": True}, {"scheme": "quantiles", "k": 3}],
    ids=["continuous", "categories", "classes"],
)
def test_the_panels_of_a_grid_not_shared_are_each_coloured_as_a_map_of_its_own(kwargs):
    layers = _two_panels()
    fig = ci.plot_grid(list(layers), "value", share=False, legend=True, **kwargs)
    for ax, layer in zip(fig.axes[:2], layers, strict=True):
        alone = ci.plot_gdf(layer, "value", legend=True, **kwargs).axes[0]
        assert _fills(ax) == _fills(alone)
        if kwargs:  # a legend of its own
            assert _legend_texts(ax) == _legend_texts(alone)
    assert not fig.legends
    assert len(fig.axes) == (4 if not kwargs else 2)  # with a colour bar each, when continuous


def _fills(ax):
    """The fill of each polygon drawn on ``ax``, by its least x."""
    fills = {}
    for collection in ax.collections:
        collection.update_scalarmappable()
        starts = [path.vertices[:, 0].min() for path in collection.get_paths()]
        colours = np.broadcast_to(collection.get_facecolor(), (len(starts), 4))
        fills.update(zip(starts, map(tuple, np.round(colours, 6)), strict=True))
    return fills


def _legend_texts(ax):
    return [text.get_text() for text in ax.get_legend().texts]


PER_ROW_MODES = {
    "continuous": lambda gdf: {},
    "classes": lambda gdf: {"scheme": "quantiles", "k": 3},
    "categories": lambda gdf: {"categorical": True},
    # -2 ... 7: the classes up to -10 and -5 are empty, as is the category 99
    "empty_class": lambda gdf: {
        "scheme": "UserDefined",
        "classification_kwds": {"bins": [-10, -5, 10]},
    },
    "empty_category": lambda gdf: {"categorical": True, "categories": [*gdf["value"], 99.0]},
}


@pytest.mark.parametrize("kind", ["points", "lines", "polygons"])
@pytest.mark.parametrize("index", INDEXES)
@pytest.mark.parametrize("container", [np.asarray, list, pd.Series])
@pytest.mark.parametrize("mode", list(PER_ROW_MODES))
def test_a_style_given_per_row_stays_with_its_row(kind, index, container, mode):
    gdf = _frame(kind, "numeric", index=index)  # -2, -0.5, 1, ...: larger values are not last
    sizes = 3.0 * np.arange(1, len(gdf) + 1)
    alphas = np.linspace(0.3, 1.0, len(gdf))
    key = "markersize" if kind == "points" else "linewidth"
    style = {key: container(sizes), "alpha": container(alphas)}
    fig = ci.plot_gdf(gdf, "value", legend=True, **style, **PER_ROW_MODES[mode](gdf))
    assert _drawn_styles(fig.axes[0], kind) == _by_min_x(gdf, sizes, alphas)


@pytest.mark.parametrize("kind", ["points", "lines", "polygons"])
@pytest.mark.parametrize("container", [np.asarray, list, pd.Series])
def test_three_numbers_within_0_and_1_given_per_row_are_no_colour(kind, container):
    gdf = _frame(kind, "numeric", n=3)  # -2, -0.5, 1: drawn as -0.5, 1, -2
    sizes, alphas = np.array([0.2, 0.6, 1.0]), np.array([0.3, 0.65, 1.0])
    key = "markersize" if kind == "points" else "linewidth"
    fig = ci.plot_gdf(gdf, "value", **{key: container(sizes), "alpha": container(alphas)})
    assert _drawn_styles(fig.axes[0], kind) == _by_min_x(gdf, sizes, alphas)


def test_points_sized_by_a_column_draw_in_a_grid_with_a_category_a_panel_lacks():
    first = _frame("points", "numeric")
    second = _frame("points", "numeric", n=3).assign(value=99.0)  # a category of its own
    fig = ci.plot_grid([first, second], "value", categorical=True, legend=True, markersize="other")
    for ax, gdf in zip(fig.axes[:2], (first, second), strict=True):
        drawn = {x: size for x, (size, _) in _drawn_styles(ax, "points").items()}
        assert drawn == {x: size for x, (size, _) in _by_min_x(gdf, gdf["other"]).items()}


def _drawn_styles(ax, kind):
    """(size or width, alpha) of each point, line or polygon drawn on ``ax``, by its least x."""
    drawn = {}
    for collection in ax.collections:
        if kind == "points":
            starts = [x for x, _ in collection.get_offsets()]
            widths = collection.get_sizes()
        else:
            starts = [path.vertices[:, 0].min() for path in collection.get_paths()]
            widths = collection.get_linewidths()
        alphas = collection.get_alpha()
        alphas = np.broadcast_to(np.nan if alphas is None else alphas, len(starts))
        widths = np.broadcast_to(widths, len(starts))
        drawn.update(zip(starts, zip(widths, alphas, strict=True), strict=True))
    return drawn


def _by_min_x(gdf, sizes, alphas=None):
    """(size, alpha) of each row of ``gdf`` by the least x of its geometry."""
    min_x = gdf.geometry.bounds["minx"].to_numpy()
    alphas = np.full(len(gdf), np.nan) if alphas is None else alphas
    pairs = zip(np.asarray(sizes, dtype=float), np.asarray(alphas, dtype=float), strict=True)
    return dict(zip(min_x, pairs, strict=True))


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
def test_plot_city_image(lynch):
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
    layers = [paths, nodes, barriers, districts, landmarks]
    copies = inv.snapshot(*layers)
    image = CityImage(*layers, config=CityImageConfig(), metadata={})
    fig = ci.plot_city_image(image)
    inv.assert_unchanged(layers, copies)
    assert isinstance(fig, plt.Figure)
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
