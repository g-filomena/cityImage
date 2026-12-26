"""Offline smoke tests for ``cityImage.plotting.static``.

These render with the non-interactive Agg backend and assert on the returned
Matplotlib figures. They intentionally cover many parameter branches (categorical
vs scheme vs colorbar, points/lines/polygons, base maps, size scaling) rather
than pixel output.
"""

from __future__ import annotations

import geopandas as gpd
import matplotlib
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from cityImage.plotting.static import (  # noqa: E402
    plot_gdf,
    plot_grid,
)

pytest.importorskip("mapclassify")

CRS = "EPSG:32632"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _polygons():
    gdf = gpd.GeoDataFrame(
        {"buildingID": [1, 2, 3], "score": [0.1, 0.5, 0.9], "kind": ["a", "b", "a"]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
            Polygon([(0, 2), (1, 2), (1, 3), (0, 3)]),
        ],
        crs=CRS,
    )
    return gdf


def _points():
    return gpd.GeoDataFrame(
        {"nodeID": [1, 2, 3], "value": [1.0, 5.0, 9.0], "kind": ["x", "y", "x"]},
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)],
        crs=CRS,
    )


def _lines():
    return gpd.GeoDataFrame(
        {"edgeID": [1, 2], "flow": [3.0, 8.0]},
        geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 0)])],
        crs=CRS,
    )


def _data_axes(fig):
    """Axes that actually have geometry drawn on them (a non-empty collection)."""
    return [ax for ax in fig.axes if len(ax.collections) > 0]


def _colour_by_label(ax):
    """The fill of each labelled collection of ``ax``: one per category or class."""
    return {
        c.get_label(): tuple(c.get_facecolor()[0])
        for c in ax.collections
        if not c.get_label().startswith("_") and len(c.get_facecolor())
    }


def test_plot_gdf_plain_and_categorical_with_legend():
    plain = plot_gdf(_polygons())
    assert isinstance(plain, Figure)
    assert len(plain.axes[0].collections) == 1  # the three polygons were drawn

    fig = plot_gdf(_polygons(), column="kind", legend=True, black_background=False)
    ax = fig.axes[0]
    assert len(ax.collections) >= 1  # geometry drawn (one collection per class in geopandas >= 1.2)
    legend = ax.get_legend()
    assert legend is not None  # categorical legend rendered
    assert {t.get_text() for t in legend.get_texts()} == {"a", "b"}  # both categories labelled


def test_plot_gdf_numeric_with_colorbar_and_scheme():
    cbar_fig = plot_gdf(_polygons(), column="score", legend=True, legend_kwds={"ticks": [0.1, 0.9]})
    assert len(cbar_fig.axes[0].collections) == 1  # geometry drawn
    assert len(cbar_fig.axes) >= 2  # colorbar adds its own axes
    assert [t.get_text() for t in cbar_fig.axes[-1].get_yticklabels()] == ["0.1", "0.9"]

    scheme_fig = plot_gdf(_lines(), column="flow", scheme="quantiles", k=2, legend=True)
    # geopandas >= 1.2 may draw a layer in more than one collection
    assert len(scheme_fig.axes[0].collections) >= 1  # the two lines were drawn
    assert scheme_fig.axes[0].get_legend() is not None  # scheme classes legend


def test_plot_gdf_points_with_sizes_and_base_map():
    fig = plot_gdf(
        _points(),
        column="value",
        markersize="value",
        base_map_gdf=_polygons(),
        base_map_kwds={"color": "grey"},
    )
    ax = fig.axes[0]
    assert len(ax.collections) >= 2  # base map layer + points layer both drawn
    assert ax.collections[0].get_zorder() < ax.collections[-1].get_zorder()  # base map under


def test_plot_grid_across_multiple_gdfs():
    fig = plot_grid(
        [_polygons(), _polygons()],
        "kind",
        ncols=2,
        legend=True,
        titles=["one", "two"],
        title="grid",
    )
    assert len(_data_axes(fig)) == 2  # both subplots drew their GeoDataFrame


def test_plot_grid_shares_category_colours_across_panels():
    # The second map lacks category "a" and has a "c" the first one lacks: per-panel colouring
    # would give "b" different colours in the two maps.
    first = _polygons()
    second = _polygons()
    second["kind"] = ["b", "c", None]
    fig = plot_grid([first, second], "kind", ncols=2, legend=True)
    first_colors, second_colors = (_colour_by_label(ax) for ax in fig.axes[:2])
    np.testing.assert_allclose(first_colors["b"], second_colors["b"])  # "b" in both maps
    assert not np.allclose(first_colors["a"], first_colors["b"])  # "a" and "b" differ

    # One figure legend, with every category of every map and the colours used on the maps.
    (legend,) = fig.legends
    assert [text.get_text() for text in legend.texts] == ["a", "b", "c"]
    np.testing.assert_allclose(legend.legend_handles[1].get_facecolor(), first_colors["b"])


def test_plot_grid_pairs_frames_and_columns():
    with pytest.raises(ValueError, match="as many of each"):
        plot_grid([_polygons(), _polygons()], ["kind", "score", "buildingID"])
    with pytest.raises(ValueError, match="titles"):
        plot_grid([_polygons(), _polygons()], "kind", titles=["one"])
    with pytest.raises(ValueError, match="one kind"):
        plot_grid(_polygons(), ["score", "kind"])  # numbers and text share no scale


def test_plot_grid_across_multiple_columns():
    fig = plot_grid(_polygons(), ["score", "buildingID"], ncols=2, titles=["score", "id"])
    assert len(_data_axes(fig)) == 2  # one subplot per column, each drawn


def test_plot_grid_classified_points_share_one_legend():
    # A classified point layer gives PathCollection legend handles, which recent matplotlib
    # sizes with set_sizes: there is no _legmarker to read.
    points = _points().assign(other=[2.0, 4.0, 8.0])
    fig = plot_grid(
        points,
        ["value", "other"],
        ncols=2,
        scheme="User_Defined",
        classification_kwds={"bins": [2.0, 5.0, 9.0]},
        cmap="viridis",
        legend=True,
    )

    assert len(_data_axes(fig)) == 2
    assert len(fig.legends) == 1


def test_classified_and_categorical_points_draw_without_colormap_warnings(recwarn):
    # geopandas >= 1.2 draws each class with its own colour; a norm of None passed along would
    # hand the colour map to scatter too, and matplotlib warns once per class.
    points = _points().assign(other=[2.0, 4.0, 8.0])
    plot_grid(
        points,
        ["value", "other"],
        ncols=2,
        scheme="quantiles",
        k=2,
        cmap="magma",
        legend=True,
        markersize="value",
    )
    plot_gdf(_points(), column="kind", cmap="viridis", legend=True)
    messages = [str(w.message) for w in recwarn]
    assert not [m for m in messages if "No data for colormapping" in m]


def test_plot_grid_point_legend_and_line_legend():
    # Point and LineString categorical legends exercise the marker/Line2D handle branches.
    point_fig = plot_grid([_points(), _points()], "kind", ncols=2, legend=True)
    assert len(_data_axes(point_fig)) == 2

    line_fig = plot_grid([_lines(), _lines()], "edgeID", ncols=2, categorical=True, legend=True)
    assert len(_data_axes(line_fig)) == 2


def test_plot_grid_with_colorbar():
    fig = plot_grid([_polygons(), _polygons()], "score", ncols=2, legend=True)
    # The two subplot axes come first and both draw their GeoDataFrame; the colorbar adds a 3rd axes.
    assert all(len(ax.collections) > 0 for ax in fig.axes[:2])
    assert len(fig.axes) == 3


def test_plot_grid_of_one_panel():
    fig = plot_grid([_lines()], "flow")
    assert len(_data_axes(fig)) == 1


def test_multilines_are_drawn_as_lines_are():
    from shapely.geometry import MultiLineString

    def drawn(gdf):
        fig = plot_gdf(gdf, column="flow", scheme="quantiles", k=2, linewidth=3)
        collection = _data_axes(fig)[0].collections[0]
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3].reshape(-1, 3)
        return list(collection.get_linewidths()), len({tuple(p) for p in pixels})

    lines = _lines()
    multi = lines.copy()
    multi["geometry"] = [MultiLineString([line]) for line in lines.geometry]
    assert drawn(multi) == drawn(lines)


@pytest.mark.parametrize(
    "options",
    [
        {"scheme": "UserDefined", "classification_kwds": {"bins": [4.0, 8.0]}},
        {"scheme": "quantiles", "k": 2},
    ],
)
def test_a_grid_of_one_panel_has_its_legend(options):
    fig = plot_grid([_lines()], "flow", legend=True, **options)
    assert sum(ax.get_legend() is not None for ax in fig.axes) + len(fig.legends) == 1


@pytest.mark.parametrize(
    "vmax, labels",
    [
        (0.83, ["0.00", "0.20", "0.40", "0.60", "0.83"]),
        (0.042, ["0.000", "0.010", "0.020", "0.030", "0.042"]),
        (1.02, ["0.00", "0.25", "0.50", "0.75", "1.02"]),
        (125000.0, ["0", "25000", "50000", "75000", "100000", "125000"]),
    ],
)
def test_colorbar_labels_read_the_values_and_end_at_the_maximum(vmax, labels):
    gdf = _polygons()
    gdf["score"] = np.linspace(0, vmax, len(gdf))

    fig = plot_gdf(gdf, column="score", legend=True)

    colorbar_ax = fig.axes[-1]
    assert [label.get_text() for label in colorbar_ax.get_yticklabels()] == labels
    plt.close(fig)


def test_figures_use_an_installed_serif_font(caplog):
    from matplotlib import font_manager

    from cityImage.plotting.static import _serif

    family = _serif()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    assert family in installed or family == "serif"

    with caplog.at_level("WARNING", logger="matplotlib.font_manager"):
        fig = plot_gdf(_polygons(), column="score", legend=True, title="t")
        fig.canvas.draw()
    assert not [r for r in caplog.records if "not found" in r.getMessage()]
    plt.close(fig)


@pytest.mark.parametrize("vmax, last", [(0.8, "0.8"), (0.75, "0.75")])
@pytest.mark.parametrize("keyword", ["norm", "vmax"])
def test_colorbar_ends_at_a_maximum_set_below_an_outlier(vmax, last, keyword):
    from matplotlib.colors import Normalize

    gdf = _polygons()
    gdf["score"] = [0.1, 0.5, 3.5]  # 3.5 is an outlier, drawn in the colour of vmax
    limit = {"norm": Normalize(0, vmax)} if keyword == "norm" else {"vmin": 0, "vmax": vmax}

    fig = plot_gdf(gdf, column="score", legend=True, **limit)

    labels = [label.get_text() for label in fig.axes[-1].get_yticklabels()]
    assert labels[-1] == last
    assert all(float(label) < vmax for label in labels[:-1])
    plt.close(fig)
