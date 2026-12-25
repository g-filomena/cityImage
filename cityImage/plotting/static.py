from functools import lru_cache

import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from .._deprecation import module_getattr, warn_deprecated_argument
from ..data_utils import rescale
from ..interactive import _edge_lines
from .colors import kindlmann, rand_cmap

_SERIF_FAMILIES = ("Times New Roman", "Liberation Serif", "DejaVu Serif")


@lru_cache(maxsize=1)
def _serif() -> str:
    """The serif font of the figures: the first of ``_SERIF_FAMILIES`` that is installed, else
    matplotlib's ``serif``. Asked for by name, a font that is not installed makes matplotlib warn
    on every text it draws, even with others listed after it."""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((family for family in _SERIF_FAMILIES if family in installed), "serif")


class _Plot:
    """
    Class for creating a basic matplotlib plot with a title and customizable settings.

    Parameters
    ----------
    figsize: tuple
        Tuple of width and height for the figure.
    black_background: bool
        Whether to set the background color as black.
    title: str
        Title for the plot.

    Attributes
    ----------
    fig: matplotlib.figure.Figure
        Figure object for the plot.
    ax: matplotlib.axes object
        Axes object for the plot.
    title: str
        Title for the plot.
    text_color: str
        Color for text elements, white if black_background is True and black otherwise.
    font_size_primary: int
        Font size for the title.
    font_size_secondary: int
        Font size for secondary elements.
    """

    def __init__(self, figsize, black_background, fontsize, title=None):

        self.font_size_primary = fontsize
        self.font_size_secondary = fontsize * 0.90
        self.fig, self.ax = plt.subplots(1, figsize=figsize)
        self.title = title
        self.ax.axis("equal")
        self.black_background = black_background
        self.text_color = "white" if black_background else "black"

        rect = self.fig.patch
        rect.set_facecolor("black" if black_background else "white")
        self.fig.tight_layout(pad=3.0)
        if title is not None:
            self.fig.suptitle(
                title,
                color=self.text_color,
                fontsize=self.font_size_primary,
                fontfamily=_serif(),
            )


class _MultiPlot:
    """Create a grid of static GeoDataFrame plots.

    Parameters
    ----------
    ncols : int
        Number of subplot columns.
    nrows : int
        Number of subplot rows.
    figsize : tuple, optional
        Matplotlib figure size.
    **kwargs
        Additional plotting options.

    Attributes
    ----------
    fig : matplotlib.figure.Figure
        Figure created for the plot grid.
    axes : numpy.ndarray
        Matplotlib axes used by the plot grid.
    """

    def __init__(self, figsize, nrows, ncols, black_background, fontsize, title=None):
        """
        Initializes the _MultiPlot class.

        Parameters
        ----------
        figsize: tuple
            The size of the figure (width, height) in inches.
        nrows: int
            The number of rows in the grid layout.
        ncols: int
            The number of columns in the grid layout.
        black_background : bool
            Specifies whether the plot has a black background (True) or white background (False).
        fontsize: int
            The font size to be used in the plot.
        title: str or None
            The title of the figure. If None, no title is displayed.
        """
        self.ncols = ncols
        # Always a 2D array of axes, a 1 x 1 grid too.
        self.fig, self.grid = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, squeeze=False)
        self.black_background = black_background
        self.text_color = "white" if black_background else "black"
        rect = self.fig.patch
        rect.set_facecolor("black" if black_background else "white")
        self.font_size_primary = fontsize
        self.font_size_secondary = fontsize * 0.90
        self.fig.tight_layout()
        if title is not None:
            self.fig.suptitle(
                title,
                color=self.text_color,
                fontsize=self.font_size_primary,
                fontfamily=_serif(),
                ha="center",
                va="center",
            )


def plot_gdf(
    gdf,
    column=None,
    title=None,
    black_background=True,
    figsize=(15, 15),
    scheme=None,
    bins=None,
    classes=None,
    norm=None,
    cmap=None,
    color=None,
    alpha=None,
    geometry_size=1.0,
    geometry_size_column=None,
    geometry_size_factor=None,
    legend=False,
    fontsize=15,
    cbar=False,
    cbar_ticks=5,
    cbar_max_symbol=False,
    cbar_min_max=False,
    cbar_shrink=0.75,
    axes_frame=False,
    base_map_gdf=None,
    base_map_color=None,
    base_map_alpha=0.4,
    base_map_geometry_size=1.1,
    base_map_zorder=0,
):
    """
    It plots the geometries of a single GeoDataFrame, coloring on the bases of the values contained in column, using a given scheme.
    When only column is provided (no scheme), a categorical map is depicted.
    When no column is provided, a plain map is shown.

    The other parameters regulate colorbar, legend, base map.
    Use this function for plotting in relation to maximum one column, one GeoDataFrame.

    Parameters
    ----------
    gdf: GeoDataFrame
        GeoDataFrame to be plotted.
    column: str
        Column on which the plot is based.
    title: str
        Title of the plot.
    black_background: bool
        Specifies whether the plot has a black background (True) or white background (False).
    fig_size: float
        Size of the figure's side extent.
    scheme: str
        Classification method. Choose amongst the classifiers of mapclassify (https://pysal.org/mapclassify/).
    bins: list
        Bins defined by the user.
    classes: int
        Number of classes for categorizing the data when scheme is not "None".
    norm: array
        A class that specifies a desired data normalization into a [min, max] interval.
    cmap: str or matplotlib.colors.LinearSegmentedColormap
        Color map for the plot. See matplotlib colormaps for a list of possible values or pass a colormap.
    color: str
        Categorical color applied to all geometries when not using a column to color them.
    alpha: float
        Alpha value of the plotted layer.
    geometry_size: float
        Point size value when plotting a Point GeoDataFrame or Width value when plotting LineString GeoDataFrame.
    geometry_size_columns: List of str
        The column name in the GeoDataFrame to be used for scaling for manipulating the geometry size.
    geometry_size_factor: float
        Rescaling factor for the column provided, if any. The column is rescaled from 0 to 1, and the
        geometry_size_factor is used to rescale the marker size accordingly
        (e.g., rescaled variable's value [0-1] * factor) when plotting a Point GeoDataFrame.
    legend: bool
        When True, show the legend.
    fontsize: int
        Font size.
    cbar: bool
        If True, show the colorbar; otherwise, don't. When True, the legend is not shown.
    cbar_ticks: int
        Number of ticks along the colorbar.
    cbar_max_symbol: bool
        If True, show the ">" next to the highest tick's label in the colorbar (useful when normalizing).
    cbar_min_max: bool
        If True, only show the ">" and "<" as labels of the lowest and highest ticks' the colorbar.
    cbar_shrink:
        Fraction by which to multiply the size of the colorbar.
    axes_frame: bool
        If True, show the axes' frame.
    base_map_gdf: GeoDataFrame
        Additional layer to use as a base map.
    base_map_color: str
        Color applied to all geometries of the base map.
    base_map_alpha: float
        Base map's alpha value.
    base_map_geometry_size: float
        Base map's marker size when the base map is a Point GeoDataFrame.
    base_map_zorder: int
        Z-order of the layer. If 0, plots first, thus main GeoDataFrame on top; if 1, plots last, thus on top.

    Returns
    -------
    fig: matplotlib.figure.Figure object
        the resulting figure
    """

    plot = _Plot(figsize=figsize, black_background=black_background, title=title, fontsize=fontsize)
    _fig, ax = plot.fig, plot.ax

    ax.set_aspect("equal")
    _set_axes_frame(axes_frame, ax, black_background, plot.text_color)

    zorder = 0
    if cbar:
        legend = False
    if cbar & (norm is None):
        min_value = gdf[column].min()
        max_value = gdf[column].max()
        norm = plt.Normalize(vmin=min_value, vmax=max_value)

    if base_map_gdf is not None and not base_map_gdf.empty:
        _plot_base_map(
            gdf=base_map_gdf,
            ax=ax,
            color=base_map_color,
            geometry_size=base_map_geometry_size,
            alpha=base_map_alpha,
            zorder=base_map_zorder,
        )
        if base_map_zorder == 0:
            zorder = 1

    if geometry_size_column is None:
        geometry_size_column = column

    _plot_on_ax(
        ax,
        gdf,
        column=column,
        scheme=scheme,
        bins=bins,
        classes=classes,
        norm=norm,
        cmap=cmap,
        color=color,
        alpha=alpha,
        geometry_size=geometry_size,
        geometry_size_column=geometry_size_column,
        geometry_size_factor=geometry_size_factor,
        zorder=zorder,
        legend=legend,
    )

    if cbar:
        _generate_colorbar(
            plot=plot,
            cmap=cmap,
            norm=norm,
            cbar_ticks=cbar_ticks,
            cbar_max_symbol=cbar_max_symbol,
            cbar_min_max=cbar_min_max,
            cbar_shrink=cbar_shrink,
        )
    elif legend:
        _generate_legend_ax(ax, plot)

    return plot.fig


def plot_grid_gdfs_column(
    gdfs=None,
    column=None,
    ncols=1,
    nrows=1,
    main_title=None,
    titles=None,
    black_background=True,
    figsize=(15, 15),
    scheme=None,
    bins=None,
    classes=None,
    norm=None,
    cmap=None,
    color=None,
    alpha=None,
    geometry_size=None,
    geometry_size_columns=None,
    geometry_size_factor=None,
    legend=False,
    fontsize=15,
    cbar=False,
    cbar_ticks=5,
    cbar_max_symbol=False,
    cbar_min_max=False,
    cbar_shrink=0.75,
    axes_frame=False,
):
    """
    It plots the geometries of different GeoDataFrames, coloring on the bases of the values contained in the provided column, using a given scheme.
    When only column is provided (no scheme), a categorical map is depicted.
    When no column is provided, a plain map is shown.

    The other parameters regulate colorbar, legend, etc (no basemap here).
    Use this function for plotting in relation to maximum one column, for multiple GeoDataFrames.

    Parameters
    ----------
    gdfs: list of GeoDataFrame
        The list of GeoDataFrames to be plotted.
    column: str
        Column on which the plot is based.
    ncols: int
        The number of desired columns for organising the subplots.
    nrows: int
        The number of desired rows for organising the subplots.
    main_title: str
        The main plot title.
    titles: list of str
        The list of titles, one per axes (and column, when provided).
    black_background: boolean
        Black background or white.
    fig_size: float
        Size figure extent.
    scheme: str
        Classification method. Choose amongst the classifiers of mapclassify (https://pysal.org/mapclassify/).
    bins: list
        Bins defined by the user.
    classes: int
        Number of classes for categorizing the data when scheme is not "None".
    norm: array
        A class that specifies a desired data normalization into a [min, max] interval.
    cmap: str or matplotlib.colors.LinearSegmentedColormap
        Color map for the plot. See matplotlib colormaps for a list of possible values or pass a colormap.
    color: str
        Categorical color applied to all geometries when not using a column to color them.
    alpha: float
        Alpha value of the plotted layer.
    geometry_size: float
        Point size value when plotting a Point GeoDataFrame or Width value when plotting LineString GeoDataFrame.
    geometry_size_columns: List of str
        The column name(s) in the GeoDataFrames to be used for scaling the geometry size.
    geometry_size_factor: float
        Rescaling factor for the column provided, if any. The column is rescaled from 0 to 1, and the
        geometry_size_factor is used to rescale the marker size accordingly
        (e.g., rescaled variable's value [0-1] * factor) when plotting a Point GeoDataFrame.
    legend: bool
        When True, show the legend.
    fontsize: int
        Font size.
    cbar: bool
        If True, show the colorbar; otherwise, don't. When True, the legend is not shown.
    cbar_ticks: int
        Number of ticks along the colorbar.
    cbar_max_symbol: bool
        If True, show the ">" next to the highest tick's label in the colorbar (useful when normalizing).
    cbar_min_max: bool
        If True, only show the ">" and "<" as labels of the lowest and highest ticks' the colorbar.
    cbar_shrink:
        Fraction by which to multiply the size of the colorbar.
    axes_frame: bool
        If True, show the axes' frame.

    Returns
    -------
    fig: matplotlib.figure.Figure object
        the resulting figure
    """

    if geometry_size_columns is None:
        geometry_size_columns = []
    if titles is None:
        titles = []
    if gdfs is None:
        gdfs = []
    if (len(gdfs) + 1 != ncols * nrows) & (len(gdfs) != ncols * nrows):
        raise ValueError("Please provide an appropriate combination of nrows and ncols")

    multiPlot = _MultiPlot(
        figsize=figsize,
        nrows=nrows,
        ncols=ncols,
        black_background=black_background,
        fontsize=fontsize,
        title=main_title,
    )
    if (cbar) & (norm is None):
        min_value = min([gdf[column].min() for gdf in gdfs])
        max_value = max([gdf[column].max() for gdf in gdfs])
        norm = plt.Normalize(vmin=min_value, vmax=max_value)

    # A categorical map: one colour per category, shared by all the panels, so that the same
    # category has the same colour in every map and the single figure legend holds for all of them.
    unique_categories: list = []
    category_colors = None
    if column is not None and scheme is None and bins is None and norm is None:
        unique_categories = _shared_categories(gdfs, column)
        category_colors = _category_colors(unique_categories, cmap)

    for n, ax in enumerate(multiPlot.grid.flat):
        if n > len(gdfs) - 1:
            ax.set_visible(False)
            continue
        gdf = gdfs[n]

        parameters = {
            "ax": ax,
            "n": n,
            "multiPlot": multiPlot,
            "column": column,
            "gdf": gdf,
            "titles": titles,
            "scheme": scheme,
            "bins": bins,
            "classes": classes,
            "norm": norm,
            "cmap": cmap,
            "color": color,
            "alpha": alpha,
            "one_legend": True,
            "legend": legend,
            "axes_frame": axes_frame,
            "geometry_size": geometry_size,
            "geometry_size_columns": geometry_size_columns,
            "geometry_size_factor": geometry_size_factor,
            "unique_categories": unique_categories,
            "category_colors": category_colors,
            "legend_panel": min(1, len(gdfs) - 1),
        }
        _subplot(**parameters)

    if (cbar) & (not legend):
        _generate_colorbar(
            plot=multiPlot,
            cmap=cmap,
            norm=norm,
            cbar_ticks=cbar_ticks,
            cbar_max_symbol=cbar_max_symbol,
            cbar_min_max=cbar_min_max,
            cbar_shrink=cbar_shrink,
        )

    return multiPlot.fig


def plot_grid_gdf_columns(
    gdf,
    columns=None,
    ncols=1,
    nrows=1,
    main_title=None,
    titles=None,
    black_background=True,
    figsize=(15, 15),
    scheme=None,
    bins=None,
    classes=None,
    norm=None,
    cmap=None,
    color=None,
    alpha=None,
    geometry_size=None,
    geometry_size_columns=None,
    geometry_size_factor=None,
    legend=False,
    fontsize=15,
    cbar=False,
    cbar_ticks=5,
    cbar_max_symbol=False,
    cbar_min_max=False,
    cbar_shrink=0.75,
    axes_frame=False,
):
    """
    It plots the geometries of a GeoDataFrame, coloring on the bases of the values contained in two or more provided columns, using a given scheme.
    When no columns are provided, the function raises an error.

    The other parameters regulate colorbar, legend, etc (no basemap here).
    Use this function for plotting in relation to more than one column, for a single GeoDataFrame.

    Parameters
    ----------
    gdf: GeoDataFrame
        GeoDataFrame to be plotted.
    columns: list of str
        The list of column on which the plot is based.
    ncols: int
        The number of desired columns for organising the subplots.
    nrows: int
        The number of desired rows for organising the subplots.
    main_title: str
        The main plot title.
    titles: list of str
        Title of the plot.
    black_background: boolean
        Black background or white.
    fig_size: float
        Size figure extent.
    scheme: str
        Classification method. Choose amongst the classifiers of mapclassify (https://pysal.org/mapclassify/).
    bins: list
        Bins defined by the user.
    classes: int
        Number of classes for categorizing the data when scheme is not "None".
    norm: array
        A class that specifies a desired data normalization into a [min, max] interval.
    cmap: str or matplotlib.colors.LinearSegmentedColormap
        Color map for the plot. See matplotlib colormaps for a list of possible values or pass a colormap.
    color: str
        Categorical color applied to all geometries when not using a column to color them.
    alpha: float
        Alpha value of the plotted layer.
    geometry_size: float
        Point size value when plotting a Point GeoDataFrame or Width value when plotting LineString GeoDataFrame.
    geometry_size_columns: List of str
        The column name(s) in the GeoDataFrame to be used for scaling the geometry size.
    geometry_size_factor: float
        Rescaling factor for the column provided, if any. The column is rescaled from 0 to 1, and the
        geometry_size_factor is used to rescale the marker size accordingly
        (e.g., rescaled variable's value [0-1] * factor) when plotting a Point GeoDataFrame.
    legend: bool
        When True, show the legend.
    fontsize: int
        Font size.
    cbar: bool
        If True, show the colorbar; otherwise, don't. When True, the legend is not shown.
    cbar_ticks: int
        Number of ticks along the colorbar.
    cbar_max_symbol: bool
        If True, show the ">" next to the highest tick's label in the colorbar (useful when normalizing).
    cbar_min_max: bool
        If True, only show the ">" and "<" as labels of the lowest and highest ticks' the colorbar.
    cbar_shrink:
        Fraction by which to multiply the size of the colorbar.
    axes_frame: bool
        If True, show the axes' frame.

    Returns
    -------
    fig: matplotlib.figure.Figure object
        the resulting figure
    """
    if geometry_size_columns is None:
        geometry_size_columns = []
    if titles is None:
        titles = []
    if columns is None:
        columns = []
    if len(columns) == 0:
        raise ValueError(
            "Provide a list of columns to plot the geometries on. For a plain plot, use plot_gdf"
        )

    if (len(columns) + 1 != ncols * nrows) & (len(columns) != ncols * nrows):
        raise ValueError("Please provide an appropriate combination of nrows and ncols")

    multiPlot = _MultiPlot(
        figsize=figsize,
        nrows=nrows,
        ncols=ncols,
        black_background=black_background,
        fontsize=fontsize,
        title=main_title,
    )
    if (cbar) & (norm is None):
        min_value = min([gdf[column].min() for column in columns])
        max_value = max([gdf[column].max() for column in columns])
        norm = plt.Normalize(vmin=min_value, vmax=max_value)

    one_legend = scheme == "User_Defined"

    for n, ax in enumerate(multiPlot.grid.flat):
        if n > len(columns) - 1:
            ax.set_visible(False)
            continue
        column = columns[n]

        parameters = {
            "ax": ax,
            "n": n,
            "multiPlot": multiPlot,
            "column": column,
            "gdf": gdf,
            "titles": titles,
            "scheme": scheme,
            "bins": bins,
            "classes": classes,
            "norm": norm,
            "cmap": cmap,
            "color": color,
            "alpha": alpha,
            "one_legend": one_legend,
            "legend": legend,
            "axes_frame": axes_frame,
            "geometry_size": geometry_size,
            "geometry_size_columns": geometry_size_columns,
            "geometry_size_factor": geometry_size_factor,
            "legend_panel": min(1, len(columns) - 1),
        }
        _subplot(**parameters)

    if (cbar) & (not legend):
        _generate_colorbar(
            plot=multiPlot,
            cmap=cmap,
            norm=norm,
            cbar_ticks=cbar_ticks,
            cbar_max_symbol=cbar_max_symbol,
            cbar_min_max=cbar_min_max,
            cbar_shrink=cbar_shrink,
        )
    return multiPlot.fig


def _plot_on_ax(
    ax,
    gdf,
    column=None,
    scheme=None,
    bins=None,
    classes=7,
    norm=None,
    cmap=None,
    color="red",
    alpha=1.0,
    geometry_size=1.0,
    geometry_size_column=None,
    geometry_size_factor=None,
    legend=False,
    zorder=0,
    category_colors=None,
):
    """
    It plots a GeoDataFrame on the given axes, on the basis of a column, when provided.

    Parameters
    ----------
    ax: matplotlib.axes object
        The axes object on which to create the _subplot.
    gdf: GeoDataFrame
        GeoDataFrame to be plotted.
    column: str
        Column on which the plot is based.
    scheme: str
        Classification method. Choose amongst the classifiers of mapclassify (https://pysal.org/mapclassify/).
    bins: list
        Bins defined by the user.
    classes: int
        Number of classes for categorizing the data when scheme is not "None".
    norm: array
        A class that specifies a desired data normalization into a [min, max] interval.
    cmap: str or matplotlib.colors.LinearSegmentedColormap
        Color map for the plot. See matplotlib colormaps for a list of possible values or pass a colormap.
    color: str
        Categorical color applied to all geometries when not using a column to color them.
    alpha: float
        Alpha value of the plotted layer.
    geometry_size: float
        Point size value when plotting a Point GeoDataFrame or Width value when plotting LineString GeoDataFrame.
    geometry_size_columns: str
        The column name in the GeoDataFrame to be used for scaling the geometry size.
    geometry_size_factor: float
        Rescaling factor for the column provided, if any. The column is rescaled from 0 to 1, and the
        geometry_size_factor is used to rescale the marker size accordingly
        (e.g., rescaled variable's value [0-1] * factor) when plotting a Point GeoDataFrame.
    legend: bool
        When True, show the legend.
    zorder: int
        Zorder of this layer; e.g. if 0, plots first, thus main GeoDataFrame on top; if 1, plots last, thus on top.
    category_colors: dict, optional
        A colour per category of a categorical column, shared across several axes. When given,
        each geometry takes the colour of its category (grey when it has none) and no axes
        legend is drawn: the caller builds the legend from the same colours.
    """

    geometry_type = _geometry_type(gdf)
    if geometry_type is None:  # no geometry to draw
        return
    gdf = gdf.copy()
    if column is not None and gdf[column].notna().sum() == 0:
        # A column without any value has nothing to colour by, scale or classify: the geometries
        # are drawn in the colour of a missing category.
        column = None
        color, scheme, bins, norm, cmap, legend = _NO_CATEGORY_COLOR, None, None, None, None, False
        geometry_size_factor = None
    value_column = column  # kept for the size scaling below, even when colours are given

    categorical = not (norm is not None) | (scheme is not None)
    if categorical and column is not None and category_colors is not None:
        color = [category_colors.get(value, _NO_CATEGORY_COLOR) for value in gdf[column]]
        column, cmap, legend = None, None, False
    elif not categorical:
        color = None
        if cmap is None:
            cmap = kindlmann()
        if norm is not None:
            scheme = None
        if gdf[column].dtype != "O":
            # Smaller values first, so the larger are drawn on top; by position, as the index
            # may repeat a label.
            gdf = gdf.iloc[np.argsort(gdf[column].abs().to_numpy(), kind="stable")]
        else:
            gdf[column] = gdf[column].astype(float)

    elif (column is not None) & (cmap is None):
        cmap = rand_cmap(len(gdf[column].unique()), seed=0)
        if len(gdf[column].unique()) == 1:  # one category: one colour, nothing to tell apart
            legend = False
            cmap = None
            color = "red"
            column = None

    c_k = dict(k=classes) if bins is None else dict(bins=bins, k=len(bins))
    scheme = "User_Defined" if bins is not None else scheme

    parameters = {
        "ax": ax,
        "column": column,
        "classification_kwds": c_k,
        "scheme": scheme,
        "cmap": cmap,
        "categorical": categorical,
        "color": color,
        "alpha": alpha,
        "legend": legend,
        "zorder": zorder,
    }
    # geopandas checks whether "norm" was passed, not its value: a norm of None would hand the
    # colour map to scatter plots that have no values to map (a matplotlib warning per class).
    if norm is not None:
        parameters["norm"] = norm

    if geometry_type in ("Point", "MultiPoint"):
        if geometry_size_factor is not None:
            if "_sc" not in value_column:
                gdf[value_column + "_sc"] = rescale(gdf[value_column])
                geometry_factor_column = value_column + "_sc"
            else:
                geometry_factor_column = value_column
            # Define base marker size
            base_marker_size = 0.40

            # Apply exponential scaling to marker sizes
            geometry_size = np.where(
                gdf[geometry_factor_column] >= 0.20,
                base_marker_size * np.exp(gdf[geometry_factor_column] * geometry_size_factor),
                base_marker_size,
            )
        parameters["markersize"] = geometry_size
    elif geometry_type in ("LineString", "MultiLineString"):
        if geometry_size_factor is not None:
            geometry_size = [
                (abs(value) * geometry_size_factor)
                if (abs(value) * geometry_size_factor) > 1.1
                else 1.1
                for value in gdf[geometry_size_column]
            ]
        sub_parameters = {"linewidth": geometry_size, "capstyle": "round", "joinstyle": "round"}
        parameters.update(sub_parameters)
    else:
        parameters["edgecolor"] = "none"

    gdf.plot(**parameters)


def _subplot(
    ax,
    n,
    multiPlot,
    gdf,
    column,
    titles,
    scheme,
    bins,
    classes,
    norm,
    cmap,
    color,
    alpha,
    geometry_size,
    geometry_size_columns,
    geometry_size_factor,
    one_legend,
    legend,
    axes_frame,
    unique_categories=None,
    category_colors=None,
    legend_panel=1,
):
    """
    Create a _subplot with a map plot on the given axes.

    Parameters
    ----------
    ax: matplotlib.axes object
        The axes object on which to create the _subplot.
    n: int
        The index of the _subplot.
    multiPlot: _MultiPlot object
        The _MultiPlot object controlling the plot settings.
    gdf: GeoDataFrame
        The GeoDataFrame containing the data to plot.
    column: str
        The column name in the GeoDataFrame to be used for plotting.
    titles: str or sequence
        The title(s) of the _subplot(s).
    scheme: str
        The classification scheme to use for mapping the data.
    bins: int or sequence or pandas.IntervalIndex
        The number of bins to use for the classification or the bin intervals.
    classes: int or sequence
        The number of classes to use for the classification or the class intervals.
    geometry_size: float
        Marker size value when plotting a Point GeoDataFrame or line width value when plotting LineString GeoDataFrame.
    geometry_size_columns: List of str
        The column name(s) in the GeoDataFrame to be used for scaling the geometry size.
    geometry_size_factor: float
        The factor by which to scale the geometry size.
    norm: Normalize or str
        The normalization scheme to use for mapping values to colors.
    cmap: str or Colormap
        The colormap to use for mapping values to colors.
    color: str
        Categorical color applied to all geometries when not using a column to color them.
    alpha: float
        Alpha value of the plotted layer.
    legend: bool
        If True, show the legend; otherwise, don't.
    axes_frame: bool
        Flag indicating whether to draw axes frame or not.
    unique_categories: list, optional
        The categories of a categorical column across all the subplots, for the figure legend.
    category_colors: dict, optional
        The colour of each of those categories, shared by all the subplots.
    legend_panel: int, optional
        The panel that carries the legend shared by the figure.
    """

    if unique_categories is None:
        unique_categories = []
    ax.set_aspect("equal")
    _set_axes_frame(axes_frame, ax, multiPlot.black_background, multiPlot.text_color)

    if titles:
        ax.set_title(
            titles[n],
            loc="center",
            fontfamily=_serif(),
            fontsize=multiPlot.font_size_primary,
            color=multiPlot.text_color,
            pad=15,
        )

    geometry_size_column = column
    if geometry_size_columns:
        geometry_size_column = geometry_size_columns[n]

    legend_ax = False
    legend_fig = False

    # The one legend of the figure goes with the second panel, or the only one.
    legend_here = n == legend_panel
    user_defined = scheme == "User_Defined" or bins is not None
    if legend and user_defined:
        legend_ax = legend_here
        legend_fig = legend_here
    elif legend and scheme is not None:
        legend_ax = True
    elif legend and category_colors is not None:  # one figure legend, from the shared colours
        legend_fig = n == 0
    elif legend:  # categorical legend
        legend_ax = legend_here
        legend_fig = legend_here

    _plot_on_ax(
        ax,
        gdf,
        column=column,
        scheme=scheme,
        bins=bins,
        classes=classes,
        norm=norm,
        cmap=cmap,
        color=color,
        alpha=alpha,
        legend=legend_ax,
        geometry_size=geometry_size,
        geometry_size_column=geometry_size_column,
        geometry_size_factor=geometry_size_factor,
        category_colors=category_colors,
    )

    if legend_fig and one_legend:
        _generate_legend_fig(ax, multiPlot, gdf, unique_categories, cmap, category_colors)
    elif legend_ax:
        _generate_legend_ax(ax, multiPlot)

    multiPlot.fig.tight_layout()  # Adjust layout after adding elements


def _plot_base_map(gdf=None, ax=None, color=None, geometry_size=None, alpha=0.5, zorder=0):
    """
    It plots the geometries of a GeoDataFrame, coloring on the basis of the values contained in the provided columns, using a given scheme.
    If only column is provided, a categorical map is depicted.
    If no column is provided, a plain map is shown.

    Parameters
    ----------
    gdf: GeoDataFrame
        The GeoDataFrame containing the map data.
    ax: matplotlib.axes object
        The axes object on which to create the _subplot.
    color: str
        The color to use for mapping
    geometry_size: float
        Point size value when plotting a Point GeoDataFrame or Width value when plotting LineString GeoDataFrame.
    alpha: float
        Alpha value of the plotted layer.
    zorder: str
        The order of the map elements with respect to other elements in the axis, default value is 0.

    """
    geometry_type = _geometry_type(gdf)
    if geometry_type in ("LineString", "MultiLineString"):
        gdf.plot(ax=ax, color=color, linewidth=geometry_size, alpha=alpha, zorder=zorder)
    elif geometry_type in ("Point", "MultiPoint"):
        gdf.plot(ax=ax, color=color, markersize=geometry_size, alpha=alpha, zorder=zorder)
    elif geometry_type in ("Polygon", "MultiPolygon"):
        gdf.plot(ax=ax, color=color, alpha=alpha, zorder=zorder)


def _geometry_type(gdf):
    """The type of the first geometry of ``gdf`` that is not missing or empty, else None.

    It sets how a layer is drawn (marker size, line width or fill).
    """
    geometries = gdf.geometry
    present = geometries[geometries.notna() & ~geometries.is_empty]
    return None if present.empty else present.iloc[0].geom_type


_NO_CATEGORY_COLOR = to_rgba("#9e9e9e")


def _shared_categories(gdfs, column):
    """The categories of column across all the GeoDataFrames, missing values left out, sorted."""
    values = pd.concat([gdf[column] for gdf in gdfs], ignore_index=True).dropna().unique()
    return sorted(values, key=lambda value: (str(type(value)), value))


def _category_colors(categories, cmap=None):
    """
    It assigns one colour per category, so that a category keeps its colour across several maps.

    Parameters
    ----------
    categories: list
        The categories, in the order in which they take the colours of the colormap.
    cmap: str or matplotlib.colors.Colormap, optional
        The colormap the colours are sampled from, evenly; a random categorical colormap
        (see rand_cmap, seeded) when not given.

    Returns
    -------
    dict
        The colour (RGBA) of each category.
    """
    if len(categories) == 0:
        return {}
    if cmap is None:
        cmap = rand_cmap(len(categories), seed=0)
    colormap = plt.get_cmap(cmap)
    positions = np.linspace(0.0, 1.0, len(categories)) if len(categories) > 1 else [0.5]
    return {
        category: colormap(position)
        for category, position in zip(categories, positions, strict=True)
    }


def _generate_legend_fig(ax, plot, gdf, unique_categories=None, cmap=None, category_colors=None):
    """
    It generates the legend for an entire figure.

    Parameters
    ----------
    ax: matplotlib.axes object
        The axes object on which to create the _subplot.
    plot: _Plot, _MultiPlot object
        The plot object.
    gdf: GeoDataFrame
        GeoDataFrame containing the geometries.
    column: str
        Column on which the legend is based.
    unique_categories: list, optional
        List of unique categories for categorical data.
    cmap: str or Colormap, optional
        Colormap to use for categorical data.
    category_colors: dict, optional
        The colour of each category, as used on the maps; it takes precedence over cmap.

    """

    if unique_categories is None:
        unique_categories = []
    leg = ax.get_legend()

    if len(unique_categories) == 0:
        if leg is None:
            return
        handles = leg.legend_handles
        labels = [t.get_text() for t in leg.texts]
    else:
        handles = []
        labels = []
        geometry_type = _geometry_type(gdf)
        for i, cat in enumerate(unique_categories):
            if category_colors is not None:
                color = category_colors[cat]
            else:
                color = plt.get_cmap(cmap)(i / len(unique_categories))
            if geometry_type in ["Polygon", "MultiPolygon"]:
                patch = mpatches.Patch(color=color, label=str(cat))
            elif geometry_type in ["LineString", "MultiLineString"]:
                patch = Line2D([0], [0], color=color, lw=4, label=str(cat))
            elif geometry_type in ("Point", "MultiPoint"):
                patch = Line2D(
                    [0],
                    [0],
                    marker="o",
                    color=color,
                    markerfacecolor=color,
                    markersize=10,
                    label=str(cat),
                )
            handles.append(patch)
            labels.append(str(cat))

    fig_leg = plot.fig.legend(handles=handles, labels=labels, loc=5, borderaxespad=0)
    if leg is not None:
        leg.remove()
    plt.setp(
        fig_leg.texts,
        family=_serif(),
        fontsize=plot.font_size_secondary,
        color=plot.text_color,
        va="center",
    )

    fig_leg.get_frame().set_linewidth(0.0)  # remove legend border
    fig_leg.set_zorder(102)
    fig_leg.get_frame().set_facecolor("none")

    for handle in fig_leg.legend_handles:
        if isinstance(handle, mpatches.Patch):
            handle.set_linewidth(0)  # or other properties specific to patches
        elif not isinstance(handle, Line2D):
            _set_legend_marker_size(handle, 15)
        else:
            break


def _set_legend_marker_size(handle, size):
    """Size the marker of a legend ``handle``, in points.

    Older matplotlib kept the marker of a legend handle in ``_legmarker``; newer ones give a
    collection (the ``PathCollection`` of a classified point layer), sized in points squared, or a
    patch, with no marker to size.
    """
    marker = getattr(handle, "_legmarker", None)
    if marker is not None:
        marker.set_markersize(size)
    elif hasattr(handle, "set_sizes"):
        handle.set_sizes([size**2])


def _generate_legend_ax(ax, plot):
    """
    It generate the legend for an axes.

    Parameters
    ----------
    ax: matplotlib.axes object
        The axes object on which to create the _subplot.
    plot: _Plot, _MultiPlot object
        The plot object.
    """
    leg = ax.get_legend()
    if leg is None:  # nothing to tell apart: one category, or no value
        return
    plt.setp(
        leg.texts,
        family=_serif(),
        fontsize=plot.font_size_secondary,
        color=plot.text_color,
        va="center",
    )

    bbox_legend = leg.get_window_extent()
    bbox_axes = ax.get_window_extent()
    legend_height = bbox_legend.y1 - bbox_legend.y0
    axes_height = bbox_axes.y1 - bbox_axes.y0
    vertical_position = 0.5 + (legend_height / 2 / axes_height)

    leg.set_bbox_to_anchor((1.0, vertical_position))

    leg.get_frame().set_linewidth(0.0)  # remove legend border
    leg.set_zorder(102)

    for handle in leg.legend_handles:
        if isinstance(handle, Line2D):
            break
        _set_legend_marker_size(handle, 12)
    leg.get_frame().set_facecolor("none")


def _generate_colorbar(
    plot=None,
    cmap=None,
    norm=None,
    cbar_ticks=5,
    cbar_max_symbol=False,
    cbar_min_max=False,
    cbar_shrink=0.95,
):
    """
    It plots a colorbar, given some settings.

    Parameters
    ----------
    plot: _Plot, _MultiPlot object
        The plot object.
    cmap: str or matplotlib.colors.LinearSegmentedColormap
        Color map for the plot. See matplotlib colormaps for a list of possible values or pass a colormap.
    norm: array
        A class that specifies a desired data normalisation into a [min, max] interval.
    cbar_ticks: int
        Number of ticks along the colorbar.
    cbar_max_symbol: bool
        If True, show the ">" next to the highest tick's label in the colorbar (useful when normalizing).
    cbar_min_max: bool
        If True, only show the ">" and "<" as labels of the lowest and highest ticks' the colorbar.
    cbar_shrink:
        Fraction by which to multiply the size of the colorbar.
    """

    ax = plot.ax if isinstance(plot, _Plot) else plot.grid

    cb = plot.fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=cbar_shrink)
    tick_locator = ticker.MaxNLocator(nbins=cbar_ticks)
    cb.locator = tick_locator
    cb.update_ticks()
    cb.outline.set_visible(False)

    if cbar_min_max:
        ticks = [norm.vmin, norm.vmax]
    else:
        ticks = _colorbar_ticks(cb.get_ticks(), norm.vmin, norm.vmax)

    cb.set_ticks(ticks)
    labels = _tick_labels(ticks)
    if cbar_max_symbol:
        labels[-1] = "> " + labels[-1]
    cb.ax.set_yticklabels(labels)

    plt.setp(
        plt.getp(cb.ax, "yticklabels"),
        color=plot.text_color,
        fontfamily=_serif(),
        fontsize=plot.font_size_secondary,
    )


def _colorbar_ticks(ticks, vmin: float, vmax: float) -> list[float]:
    """The ticks of a colorbar: the locator's within the range, the last one at ``vmax``. A tick
    within 5% of the range from ``vmax`` gives way to it, so the two labels do not overlap."""
    gap = 0.05 * (vmax - vmin)
    inside = [float(t) for t in ticks if vmin <= t < vmax - gap]
    return inside + [float(vmax)]


def _tick_labels(ticks: list[float]) -> list[str]:
    """The labels of a colorbar's ticks, all with the same number of decimals: as many as the
    tick that needs the most to show three significant figures (none from 100 up), so small
    values do not all read 0.0 and large ones are written out in full."""

    def decimals(value: float) -> int:
        if value == 0 or not np.isfinite(value):
            return 0
        digits = max(0, 2 - int(np.floor(np.log10(abs(value)))))
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
        return len(text.split(".")[1]) if "." in text else 0

    places = max((decimals(t) for t in ticks), default=0)
    return [f"{t:.{places}f}" for t in ticks]


def _set_axes_frame(axes_frame=False, ax=None, black_background=False, text_color="black"):
    """
    It draws the axis frame.

    Parameters
    ----------
    axes_frame: bool
        Flag indicating whether to draw axes frame or not.
    ax: matplotlib.axes object
        The axes object on which to create the _subplot.
    black_background: boolean
        It indicates whether the background color is black.
    text_color: str
        The text color.
    """
    if not axes_frame:
        ax.set_axis_off()
        return

    ax.xaxis.set_ticklabels([])
    ax.yaxis.set_ticklabels([])
    ax.tick_params(axis="both", which="both", length=0)

    for spine in ax.spines:
        ax.spines[spine].set_color(text_color)
    if black_background:
        ax.set_facecolor("black")


# Width of a path, size of a node, by Lynch class (1-4): the strongest elements stand out, as in
# Lynch's maps, and the many weak ones stay light.
_PATH_WIDTH = {1: 3.4, 2: 2.2, 3: 1.2, 4: 0.7}
_NODE_SIZE = {1: 50, 2: 22, 3: 5, 4: 1.5}


def plot_city_image(
    city_image,
    figsize=(10, 10),
    title=None,
    black_background=False,
    legend=True,
    gateways=None,
):
    """Map the five elements of a ``CityImage`` (from ``image_of_the_city``) on one figure.

    Districts are filled polygons; the street network is a light base, and the streets, nodes and
    buildings ranked in Lynch's ranges (``lynch_class`` 1-4, 1 the strongest) are drawn on it:
    paths wider, nodes larger, landmarks darker for a stronger class. Edges are dashed lines along
    the axes ``explore_city_image`` draws them along: those of the structuring barriers
    (``barriers.structuring_barriers``, since parks are no edges of Lynch's), barriers nearer each
    other than 60 m as one line between them, without stubs under 100 m nor parts reaching less
    than 300 m.
    Returns the figure. ``gateways`` is deprecated (removed in 4.0): with ``gateways=True`` the nodes
    with ``gateway`` 1, where there is that column, are hollow points.
    """
    if gateways is not None:
        warn_deprecated_argument("plot_city_image", "gateways")
    background = "black" if black_background else "white"
    ink = "white" if black_background else "black"
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)
    handles = []

    if city_image.districts is not None and not city_image.districts.empty:
        districts = city_image.districts
        cmap = rand_cmap(nlabels=max(len(districts), 2), type_color="soft", seed=0)
        districts.plot(
            ax=ax,
            column="district",
            cmap=cmap,
            alpha=0.3,
            zorder=0,
            edgecolor=background,
            linewidth=1.0,
        )
        handles.append(mpatches.Patch(color="grey", alpha=0.3, label="Districts"))

    paths = city_image.paths
    if paths is not None and not paths.empty:
        paths.plot(ax=ax, color=ink, linewidth=0.25, alpha=0.25, zorder=1)
        if "lynch_class" in paths.columns:
            for lynch_class, width in _PATH_WIDTH.items():
                ranked = paths[paths["lynch_class"] == lynch_class]
                if not ranked.empty:
                    ranked.plot(ax=ax, color="#d95f02", linewidth=width, zorder=3)
            if (paths["lynch_class"] >= 1).any():
                handles.append(Line2D([], [], color="#d95f02", linewidth=2.2, label="Paths"))

    edges = city_image.edges
    lines = None
    if edges is not None and not edges.empty:
        lines = _edge_lines(edges)
    if lines is not None:
        gpd.GeoSeries(lines, crs=edges.crs).plot(
            ax=ax, color="#1b9e77", linewidth=2.0, linestyle="--", zorder=2
        )
        handles.append(
            Line2D([], [], color="#1b9e77", linewidth=2.0, linestyle="--", label="Edges")
        )

    landmarks = city_image.landmarks
    if landmarks is not None and not landmarks.empty:
        landmarks.plot(ax=ax, color=ink, alpha=0.08, zorder=1)
        if "lynch_class" in landmarks.columns:
            weak = landmarks[landmarks["lynch_class"].isin([3, 4])]
            strong = landmarks[landmarks["lynch_class"].isin([1, 2])]
            if not weak.empty:
                weak.plot(ax=ax, color="#7570b3", alpha=0.25, zorder=4)
            if not strong.empty:
                strong.plot(ax=ax, color="#4a3f9e", edgecolor="#4a3f9e", linewidth=0.6, zorder=4)
            if not (weak.empty and strong.empty):
                handles.append(mpatches.Patch(color="#4a3f9e", label="Landmarks"))

    nodes = city_image.nodes
    if nodes is not None and not nodes.empty:
        if "lynch_class" in nodes.columns:
            ranked = nodes[nodes["lynch_class"] >= 1]
            if not ranked.empty:
                ranked.plot(
                    ax=ax,
                    color="#e7298a",
                    markersize=ranked["lynch_class"].map(_NODE_SIZE),
                    zorder=5,
                )
                handles.append(
                    Line2D([], [], color="#e7298a", marker="o", linestyle="", label="Nodes")
                )
        if gateways and "gateway" in nodes.columns:
            gateway_nodes = nodes[nodes["gateway"] == 1]
            if not gateway_nodes.empty:
                gateway_nodes.plot(
                    ax=ax, facecolor="none", edgecolor=ink, markersize=12, linewidth=0.6, zorder=5
                )
                handles.append(
                    Line2D(
                        [],
                        [],
                        color=ink,
                        marker="o",
                        markerfacecolor="none",
                        linestyle="",
                        label="Gateways",
                    )
                )

    ax.set_axis_off()
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, color=ink, fontsize=15)
    if legend and handles:
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
            frameon=False,
            labelcolor=ink,
        )
    return fig


__getattr__ = module_getattr(__name__)
