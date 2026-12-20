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
from matplotlib.colors import to_rgb
from shapely.geometry import LineString, Point, Polygon

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from cityImage.plotting.static import (  # noqa: E402
    plot_gdf,
    plot_grid_gdf_columns,
    plot_grid_gdfs_column,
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
    cbar_fig = plot_gdf(
        _polygons(),
        column="score",
        cbar=True,
        cbar_min_max=True,
        cbar_max_symbol=True,
        axes_frame=True,
    )
    assert len(cbar_fig.axes[0].collections) == 1  # geometry drawn
    assert len(cbar_fig.axes) >= 2  # colorbar adds its own axes

    scheme_fig = plot_gdf(_lines(), column="flow", scheme="quantiles", classes=2, legend=True)
    # geopandas >= 1.2 may draw a layer in more than one collection
    assert len(scheme_fig.axes[0].collections) >= 1  # the two lines were drawn
    assert scheme_fig.axes[0].get_legend() is not None  # scheme classes legend


def test_plot_gdf_points_with_size_scaling_and_base_map():
    fig = plot_gdf(
        _points(),
        column="value",
        geometry_size_column="value",
        geometry_size_factor=3.0,
        base_map_gdf=_polygons(),
        base_map_color="grey",
    )
    ax = fig.axes[0]
    assert len(ax.collections) >= 2  # base map layer + points layer both drawn


def test_plot_grid_gdfs_column_across_multiple_gdfs():
    fig = plot_grid_gdfs_column(
        gdfs=[_polygons(), _polygons()],
        column="kind",
        ncols=2,
        nrows=1,
        legend=True,
        titles=["one", "two"],
        main_title="grid",
    )
    assert len(_data_axes(fig)) == 2  # both subplots drew their GeoDataFrame


def test_plot_grid_gdfs_column_shares_category_colours_across_panels():
    # The second map lacks category "a" and has a "c" the first one lacks: per-panel colouring
    # would give "b" different colours in the two maps.
    first = _polygons()
    second = _polygons()
    second["kind"] = ["b", "c", None]
    fig = plot_grid_gdfs_column(gdfs=[first, second], column="kind", ncols=2, nrows=1, legend=True)
    first_colors = fig.axes[0].collections[0].get_facecolor()
    second_colors = fig.axes[1].collections[0].get_facecolor()
    np.testing.assert_allclose(first_colors[1], second_colors[0])  # "b" in both maps
    assert not np.allclose(first_colors[0], first_colors[1])  # "a" and "b" differ
    np.testing.assert_allclose(second_colors[2][:3], to_rgb("#9e9e9e"))  # no category: grey

    # One figure legend, with every category of every map and the colours used on the maps.
    (legend,) = fig.legends
    assert [text.get_text() for text in legend.texts] == ["a", "b", "c"]
    np.testing.assert_allclose(legend.legend_handles[1].get_facecolor(), first_colors[1])


def test_plot_grid_gdfs_column_validates_layout():
    with pytest.raises(ValueError, match="appropriate combination"):
        plot_grid_gdfs_column(gdfs=[_polygons()], column="kind", ncols=3, nrows=3)


def test_plot_grid_gdf_columns_across_multiple_columns():
    fig = plot_grid_gdf_columns(
        _polygons(),
        columns=["score", "kind"],
        ncols=2,
        nrows=1,
        titles=["score", "kind"],
    )
    assert len(_data_axes(fig)) == 2  # one subplot per column, each drawn


def test_plot_grid_gdf_columns_classified_points_share_one_legend():
    # A classified point layer gives PathCollection legend handles, which recent matplotlib
    # sizes with set_sizes: there is no _legmarker to read.
    points = _points().assign(other=[2.0, 4.0, 8.0])
    fig = plot_grid_gdf_columns(
        points,
        columns=["value", "other"],
        ncols=2,
        nrows=1,
        scheme="User_Defined",
        bins=[2.0, 5.0, 9.0],
        cmap="viridis",
        legend=True,
    )

    assert len(_data_axes(fig)) == 2
    assert len(fig.legends) == 1


def test_classified_and_categorical_points_draw_without_colormap_warnings(recwarn):
    # geopandas >= 1.2 draws each class with its own colour; a norm of None passed along would
    # hand the colour map to scatter too, and matplotlib warns once per class.
    points = _points().assign(other=[2.0, 4.0, 8.0])
    plot_grid_gdf_columns(
        points,
        columns=["value", "other"],
        ncols=2,
        nrows=1,
        scheme="quantiles",
        classes=2,
        cmap="magma",
        legend=True,
        geometry_size_factor=3.0,
    )
    plot_gdf(_points(), column="kind", cmap="viridis", legend=True)
    messages = [str(w.message) for w in recwarn]
    assert not [m for m in messages if "No data for colormapping" in m]


def test_plot_grid_gdfs_column_point_legend_and_line_legend():
    # Point and LineString categorical legends exercise the marker/Line2D handle branches.
    point_fig = plot_grid_gdfs_column(
        gdfs=[_points(), _points()], column="kind", ncols=2, nrows=1, legend=True
    )
    assert len(_data_axes(point_fig)) == 2

    line_fig = plot_grid_gdfs_column(
        gdfs=[_lines(), _lines()], column="edgeID", ncols=2, nrows=1, legend=True
    )
    assert len(_data_axes(line_fig)) == 2


def test_plot_grid_gdfs_column_with_colorbar():
    fig = plot_grid_gdfs_column(
        gdfs=[_polygons(), _polygons()], column="score", ncols=2, nrows=1, cbar=True
    )
    # The two subplot axes come first and both draw their GeoDataFrame; the colorbar adds a 3rd axes.
    assert all(len(ax.collections) > 0 for ax in fig.axes[:2])
    assert len(fig.axes) == 3


def test_plot_grid_of_one_panel():
    fig = plot_grid_gdfs_column([_lines()], column="flow", nrows=1, ncols=1)
    assert len(_data_axes(fig)) == 1


def test_multilines_are_drawn_as_lines_are():
    from shapely.geometry import MultiLineString

    def drawn(gdf):
        fig = plot_gdf(gdf, column="flow", scheme="quantiles", classes=2, geometry_size=3)
        collection = _data_axes(fig)[0].collections[0]
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3].reshape(-1, 3)
        return list(collection.get_linewidths()), len({tuple(p) for p in pixels})

    lines = _lines()
    multi = lines.copy()
    multi["geometry"] = [MultiLineString([line]) for line in lines.geometry]
    assert drawn(multi) == drawn(lines)


@pytest.mark.parametrize("options", [{"bins": [4.0, 8.0]}, {"scheme": "quantiles", "classes": 2}])
def test_a_grid_of_one_panel_has_its_legend(options):
    fig = plot_grid_gdfs_column([_lines()], column="flow", nrows=1, ncols=1, legend=True, **options)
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

    fig = plot_gdf(gdf, column="score", cbar=True, cbar_ticks=5)

    colorbar_ax = fig.axes[-1]
    assert [label.get_text() for label in colorbar_ax.get_yticklabels()] == labels
    plt.close(fig)


def test_colorbar_marks_the_maximum_with_the_max_symbol():
    gdf = _polygons()
    fig = plot_gdf(gdf, column="score", cbar=True, cbar_max_symbol=True)

    last = fig.axes[-1].get_yticklabels()[-1].get_text()
    assert last == "> 0.9"  # scores 0.1, 0.5, 0.9: ticks 0.0 ... 0.9, one decimal
    plt.close(fig)


def test_figures_use_an_installed_serif_font(caplog):
    from matplotlib import font_manager

    from cityImage.plotting.static import _serif

    family = _serif()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    assert family in installed or family == "serif"

    with caplog.at_level("WARNING", logger="matplotlib.font_manager"):
        fig = plot_gdf(_polygons(), column="score", cbar=True, title="t")
        fig.canvas.draw()
    assert not [r for r in caplog.records if "not found" in r.getMessage()]
    plt.close(fig)


@pytest.mark.parametrize("vmax, last", [(0.8, "> 0.8"), (0.75, "> 0.75")])
def test_colorbar_ends_at_a_maximum_set_below_an_outlier(vmax, last):
    from matplotlib.colors import Normalize

    gdf = _polygons()
    gdf["score"] = [0.1, 0.5, 3.5]  # 3.5 is an outlier, drawn in the colour of vmax

    fig = plot_gdf(gdf, column="score", cbar=True, norm=Normalize(0, vmax), cbar_max_symbol=True)

    labels = [label.get_text() for label in fig.axes[-1].get_yticklabels()]
    assert labels[-1] == last
    assert all(float(label) < vmax for label in labels[:-1])
    plt.close(fig)
