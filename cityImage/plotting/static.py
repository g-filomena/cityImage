"""Static maps: one GeoDataFrame (``plot_gdf``), a grid of them (``plot_grid``) and the Image of
the City (``plot_city_image``).

``plot_gdf`` and ``plot_grid`` draw with ``GeoDataFrame.plot``, and every keyword of it passes
through: ``cmap``, ``color``, ``alpha``, ``categorical``, ``categories``, ``scheme``, ``k``,
``classification_kwds``, ``norm``, ``vmin``, ``vmax``, ``markersize``, ``linewidth``, ``legend``,
``legend_kwds``, ``missing_kwds``, ``zorder``... cityImage adds its style and a few defaults: the
background, a serif title and legend; a colour bar whose ticks end at the maximum, labelled with
one number of decimals; Kindlmann's colour map for numbers and a random one for categories, when
no ``cmap`` is given; the larger values drawn over the smaller; a column without any value drawn
grey, as a layer without colours. The panels of a grid share one scale and one legend.
"""

import math
from collections.abc import Iterable
from contextlib import contextmanager
from functools import lru_cache

import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize, is_color_like, to_rgba
from matplotlib.lines import Line2D

from ..interactive import _edge_lines
from .colors import kindlmann, rand_cmap

_SERIF_FAMILIES = ("Times New Roman", "Liberation Serif", "DejaVu Serif")
_NO_CATEGORY_COLOR = to_rgba("#9e9e9e")
_COLORBAR_BINS = 5  # at most this many intervals between the ticks of a colour bar
_COLORBAR_SHRINK = 0.75
# Keywords that may give one value per row: they follow the rows when these are reordered.
_PER_ROW = (
    "markersize",
    "linewidth",
    "linewidths",
    "lw",
    "color",
    "facecolor",
    "facecolors",
    "edgecolor",
    "edgecolors",
    "alpha",
)
# Keywords about colouring by a column: a column without any value has nothing to colour by.
_COLOURING = (
    "cmap",
    "norm",
    "vmin",
    "vmax",
    "categorical",
    "categories",
    "scheme",
    "k",
    "classification_kwds",
    "legend",
    "legend_kwds",
    "missing_kwds",
)


@lru_cache(maxsize=1)
def _serif() -> str:
    """The serif font of the figures: the first of ``_SERIF_FAMILIES`` that is installed, else
    matplotlib's ``serif``. Asked for by name, a font that is not installed makes matplotlib warn
    on every text it draws, even with others listed after it."""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((family for family in _SERIF_FAMILIES if family in installed), "serif")


class _Style:
    """The look of a figure: its background and the colour and sizes of its text."""

    def __init__(self, black_background, fontsize):
        self.background = "black" if black_background else "white"
        self.text_color = "white" if black_background else "black"
        self.font_size_primary = fontsize
        self.font_size_secondary = fontsize * 0.90


def plot_gdf(
    gdf,
    column=None,
    *,
    title=None,
    black_background=True,
    figsize=(15, 15),
    fontsize=15,
    base_map_gdf=None,
    base_map_kwds=None,
    **kwargs,
):
    """
    Map a GeoDataFrame with ``GeoDataFrame.plot``, coloured by one of its columns when given.

    Without ``column`` the geometries are drawn plain (``color``). A column of numbers is coloured
    along a continuous scale, unless ``scheme`` classifies it (a classifier of mapclassify, with
    ``k`` classes, or ``"UserDefined"`` with ``classification_kwds={"bins": [...]}``); a column
    of text, or any column with ``categorical=True``, by category. ``legend=True`` adds the legend
    of the categories or classes, or the colour bar of a continuous scale; ``legend_kwds`` goes
    to the legend, or to ``Figure.colorbar`` (``shrink``, ``ticks``, ``label``, ...).

    Parameters
    ----------
    gdf: GeoDataFrame
        The layer to draw.
    column: str, optional
        The column that colours the geometries.
    title: str, optional
        The title of the figure.
    black_background: bool
        A black background (True) or a white one (False).
    figsize: tuple
        The width and height of the figure, in inches.
    fontsize: float
        The size of the title; the legend's text is 90% of it.
    base_map_gdf: GeoDataFrame, optional
        A layer drawn under ``gdf``.
    base_map_kwds: dict, optional
        Keywords of ``GeoDataFrame.plot`` for the base map (``color``, ``alpha``, ``linewidth``,
        ``markersize``, ...). Its ``zorder`` is 0 and that of ``gdf`` 1, unless given: a base map
        with a ``zorder`` above 1 is drawn over ``gdf``.
    **kwargs
        Keywords of ``GeoDataFrame.plot``: ``cmap``, ``color``, ``alpha``, ``categorical``,
        ``scheme``, ``k``, ``classification_kwds``, ``norm``, ``vmin``, ``vmax``, ``markersize``,
        ``linewidth``, ``legend``, ``legend_kwds``, ``missing_kwds``, ...

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure.
    """
    style = _Style(black_background, fontsize)
    fig, axes = _figure(1, 1, figsize, style, title)
    if base_map_gdf is not None and _geometry_type(base_map_gdf) is not None:
        base_map_gdf.plot(ax=axes[0], **{"zorder": 0, **(base_map_kwds or {})})
        kwargs.setdefault("zorder", 1)
    _draw(fig, axes, [(gdf, column)], kwargs, style)
    return fig


def plot_grid(
    gdfs,
    columns=None,
    *,
    ncols=2,
    share=True,
    title=None,
    titles=None,
    black_background=True,
    figsize=(15, 15),
    fontsize=15,
    **kwargs,
):
    """
    Map GeoDataFrames, or columns of one, side by side with ``GeoDataFrame.plot``.

    ``gdfs`` is a GeoDataFrame or a list of them, ``columns`` a column or a list: several frames
    with one column, one frame with several columns, or as many of each, paired panel by panel.
    The panels are coloured as ``plot_gdf`` colours one map, on one scale (``share=True``): a
    category has the same colour in every panel, the classes of a ``scheme`` are those of the
    values of all the panels together, and a continuous scale runs from the smallest value of any
    panel to the largest; ``legend=True`` adds one legend, or one colour bar, for the whole
    figure. With ``share=False`` each panel is coloured as a map of its own, with its own legend
    or colour bar: for columns that measure different things.

    Parameters
    ----------
    gdfs: GeoDataFrame or list of GeoDataFrame
        The layers to draw, one per panel, or one for every panel.
    columns: str or list of str, optional
        The column that colours each panel, or one for every panel.
    ncols: int
        The number of panels in a row; the rows follow from it.
    share: bool
        One scale and one legend for every panel (True), or each panel its own (False).
    title: str, optional
        The title of the figure.
    titles: list of str, optional
        The title of each panel.
    black_background: bool
        A black background (True) or a white one (False).
    figsize: tuple
        The width and height of the figure, in inches.
    fontsize: float
        The size of the titles; the legend's text is 90% of it.
    **kwargs
        Keywords of ``GeoDataFrame.plot``, for every panel (see ``plot_gdf``).

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure.
    """
    layers = _panels(gdfs, columns)
    if ncols < 1:
        raise ValueError(f"ncols must be at least 1, not {ncols}")
    if titles is not None and len(titles) != len(layers):
        raise ValueError(f"{len(titles)} titles for {len(layers)} panels")
    style = _Style(black_background, fontsize)
    fig, axes = _figure(len(layers), min(ncols, len(layers)), figsize, style, title)
    for ax, text in zip(axes, titles or [], strict=False):
        ax.set_title(
            text,
            loc="center",
            fontfamily=_serif(),
            fontsize=style.font_size_primary,
            color=style.text_color,
            pad=15,
        )
    _draw(fig, axes, layers, kwargs, style, share=share)
    return fig


def _panels(gdfs, columns):
    """The (GeoDataFrame, column) of each panel of a grid."""
    frames = [gdfs] if isinstance(gdfs, gpd.GeoDataFrame) else list(gdfs)
    names = list(columns) if pd.api.types.is_list_like(columns) else [columns]
    if not frames or not names:
        raise ValueError("plot_grid needs a GeoDataFrame and a column, or lists of them")
    if len(frames) == 1:
        frames = frames * len(names)
    elif len(names) == 1:
        names = names * len(frames)
    elif len(frames) != len(names):
        raise ValueError(
            f"{len(frames)} GeoDataFrames and {len(names)} columns: give as many of each, "
            "or one of either"
        )
    return list(zip(frames, names, strict=True))


def _figure(n, ncols, figsize, style, title):
    """A figure of ``n`` panels, ``ncols`` to a row, and the axes of the panels (those of the
    cells beyond the n-th are hidden)."""
    nrows = math.ceil(n / ncols)
    fig, grid = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, squeeze=False)
    fig.patch.set_facecolor(style.background)
    axes = list(grid.flat)
    for ax in axes[n:]:
        ax.set_visible(False)
    for ax in axes[:n]:
        ax.set_axis_off()
    if n == 1:
        fig.tight_layout(pad=3.0)
    if title is not None:
        fig.suptitle(
            title, color=style.text_color, fontsize=style.font_size_primary, fontfamily=_serif()
        )
    return fig, axes[:n]


def _draw(fig, axes, layers, kwargs, style, share=True):
    """Draw each (GeoDataFrame, column) of ``layers`` on its axes, on one scale and with the one
    legend or colour bar of the figure, or (``share=False``) each on a scale and with a legend of
    its own."""
    kwargs = dict(kwargs)
    legend = kwargs.pop("legend", False)
    groups = [list(range(len(layers)))] if share else [[n] for n in range(len(layers))]
    keys = []
    for group in groups:
        members = [layers[n] for n in group]
        kind = _kind(members, kwargs)
        shared = _shared(members, kind, kwargs)
        legend_kwds = dict(shared.pop("legend_kwds", None) or {})
        # The panel whose legend becomes the group's: with the categories or classes of every
        # panel, any panel with values would do.
        holder = next((n for n in group if _has_values(*layers[n])), None)
        for n in group:
            kw = dict(shared)
            if legend and n == holder and kind in ("categories", "classes"):
                kw.update(legend=True, legend_kwds=legend_kwds)
            _draw_layer(axes[n], *layers[n], kind, kw)
        if legend and holder is not None:
            keys.append((group, kind, shared, legend_kwds, holder))
    if len(layers) > 1:
        fig.tight_layout()
    for group, kind, shared, legend_kwds, holder in keys:
        if kind == "continuous":
            _colorbar(
                fig, [axes[n] for n in group], shared["norm"], shared["cmap"], style, legend_kwds
            )
        elif len(group) == 1:
            placed = "loc" in legend_kwds or "bbox_to_anchor" in legend_kwds
            _style_axes_legend(axes[holder], style, place=not placed)
        else:
            _figure_legend(fig, axes[holder], style, legend_kwds)
    if not share and len(layers) > 1 and keys:  # room for the legend or bar of each panel
        fig.tight_layout()


def _has_values(gdf, column):
    """Whether ``gdf`` has a geometry to draw and a value in ``column``."""
    return (
        column is not None and _geometry_type(gdf) is not None and bool(gdf[column].notna().any())
    )


def _kind(layers, kwargs):
    """How ``GeoDataFrame.plot`` colours the columns of ``layers``: ``"categories"``,
    ``"classes"`` (a ``scheme``), ``"continuous"``, or None (no column, or no value)."""
    kinds = set()
    for gdf, column in layers:
        if not _has_values(gdf, column):
            continue
        dtype = gdf[column].dtype
        numeric = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
        if numeric and kwargs.get("scheme"):
            kinds.add("classes")
        elif not numeric or kwargs.get("categorical") or kwargs.get("categories") is not None:
            kinds.add("categories")
        else:
            kinds.add("continuous")
    if len(kinds) > 1:
        raise ValueError(
            "the panels share one scale: give columns of one kind, all numbers or all categories"
        )
    return kinds.pop() if kinds else None


def _values(layers):
    """The values of the columns of every layer that has some, together."""
    series = [gdf[column] for gdf, column in layers if _has_values(gdf, column)]
    if not series:
        return pd.Series(dtype=float)
    return pd.concat(series, ignore_index=True).dropna()


def _shared(layers, kind, kwargs):
    """The keywords of every panel: those given, with the colour of each category, the classes of
    the values of every panel together or the norm of the continuous scale, and the default colour
    maps."""
    kw = dict(kwargs)
    values = _values(layers)
    if kind == "categories":
        categories = kw.get("categories")
        categories = _categories(values) if categories is None else list(categories)
        kw["categories"] = categories
        colors = kw.get("cmap")
        if not isinstance(colors, dict):
            colors = _category_colors(categories, colors)
        # The colours in the categories' order, which GeoDataFrame.plot gives the categories one
        # by one; it takes a dict too, but hands it to matplotlib for points, which refuses it.
        kw["cmap"] = ListedColormap([colors[category] for category in categories])
    elif kind == "classes":
        kw.setdefault("cmap", kindlmann())
        if len(layers) > 1:
            kw.update(_shared_classes(values.astype(float), kw))
            kw.pop("k", None)
    elif kind == "continuous":
        kw.setdefault("cmap", kindlmann())
        vmin, vmax = kw.pop("vmin", None), kw.pop("vmax", None)
        numbers = values.astype(float)
        norm = kw.get("norm")
        if norm is None:
            norm = Normalize(
                vmin=numbers.min() if vmin is None else vmin,
                vmax=numbers.max() if vmax is None else vmax,
            )
        elif norm.vmin is None or norm.vmax is None:
            norm.autoscale_None(numbers.to_numpy())
        kw["norm"] = norm
    return kw


def _shared_classes(values, kw):
    """The classes of ``values``, those of every panel, as the user bins of each panel, with their
    labels for the one legend."""
    try:
        import mapclassify
    except ImportError as error:
        raise ImportError(
            "A classification scheme needs mapclassify: pip install 'cityImage[plot]'"
        ) from error
    if kw.get("vmin") is not None:
        values = values[values >= kw["vmin"]]
    if kw.get("vmax") is not None:
        values = values[values <= kw["vmax"]]
    classification = dict(kw.get("classification_kwds") or {})
    classification.setdefault("k", kw.get("k", 5))
    binning = mapclassify.classify(values.to_numpy(), kw["scheme"], **classification)
    legend_kwds = dict(kw.get("legend_kwds") or {})
    if "labels" not in legend_kwds and not legend_kwds.get("colorbar", False):
        labels = binning.get_legend_classes(fmt=legend_kwds.pop("fmt", "{:.2f}"))
        if not legend_kwds.pop("interval", False):
            labels = [label[1:-1] for label in labels]
        legend_kwds["labels"] = labels
    return {
        "scheme": "UserDefined",
        "classification_kwds": {"bins": [float(b) for b in binning.bins]},
        "legend_kwds": legend_kwds,
    }


def _draw_layer(ax, gdf, column, kind, kw):
    """Draw ``gdf`` on ``ax``, coloured by ``column`` as ``kind`` says, the larger values over the
    smaller; a column without any value is drawn grey, with no colours to tell apart."""
    if _geometry_type(gdf) is None:  # no geometry to draw
        return
    if column is not None and not gdf[column].notna().any():
        kw = {key: value for key, value in kw.items() if key not in _COLOURING}
        kw["color"] = _NO_CATEGORY_COLOR
        column = None
    elif kind in ("classes", "continuous"):
        values = gdf[column].to_numpy(dtype=float, na_value=np.nan)
        # by position, as the index may repeat a label
        order = np.argsort(np.abs(values), kind="stable")
        kw = _reordered(kw, order, len(gdf))
        gdf = gdf.iloc[order]
    elif kind == "categories" and isinstance(gdf[column].dtype, pd.CategoricalDtype):
        # GeoDataFrame.plot takes no categories for a column of categorical dtype
        gdf = gdf.copy()
        gdf[column] = gdf[column].astype(object)
    _plot(ax, gdf, column, kw)


def _plot(ax, gdf, column, kw):
    """``GeoDataFrame.plot`` on ``ax``: polygons without outline, lines with round ends and
    joins, unless the keywords say otherwise."""
    kw = dict(kw)
    if _geometry_type(gdf) in ("Polygon", "MultiPolygon"):
        kw.setdefault("edgecolor", "none")
    if gdf.geom_type.isin(["LineString", "MultiLineString", "LinearRing"]).any():
        kw.setdefault("capstyle", "round")
        kw.setdefault("joinstyle", "round")
    with _drawable_empty_groups():
        gdf.plot(ax=ax, column=column, **kw)


@contextmanager
def _drawable_empty_groups():
    """While it holds, GeoDataFrame.plot draws an empty category or class (its legend entry).

    geopandas (1.2) draws one with ``_plot_empty_collection`` and the style keywords as given,
    which matplotlib refuses for a size of points (``markersize``, which ``Axes.scatter`` does not
    take), for the ends and joins of lines (``capstyle``, ``joinstyle``: ``Axes.plot`` takes
    ``solid_capstyle``, ``solid_joinstyle``) and for a keyword given per row (empty there: no
    row). Meanwhile the empty ones take the keywords without those given per row, a size of
    points as ``s`` and the ends and joins of lines under the names of ``Axes.plot``; a geopandas
    without that helper is left as it is.
    """
    from geopandas import plotting as gpd_plotting

    original = getattr(gpd_plotting, "_plot_empty_collection", None)
    if original is None:
        yield
        return

    def empty_collection(ax, majority_geom_type, color, label, **kwds):
        kwds = {key: value for key, value in kwds.items() if not _given_per_row(key, value)}
        size = kwds.pop("markersize", None)
        if size is not None and majority_geom_type.endswith("Point"):
            kwds["s"] = size
        if not majority_geom_type.endswith(("Point", "Polygon")):  # lines, by Axes.plot
            for key in ("capstyle", "joinstyle"):
                if key in kwds:
                    kwds["solid_" + key] = kwds.pop(key)
        return original(ax, majority_geom_type, color, label, **kwds)

    gpd_plotting._plot_empty_collection = empty_collection
    try:
        yield
    finally:
        gpd_plotting._plot_empty_collection = original


def _reordered(kw, order, n):
    """``kw`` with the keywords that give one value per row (``_PER_ROW``) in the rows' new
    ``order``; a colour, a name or a single value stays as it is."""
    kw = dict(kw)
    for key in _PER_ROW:
        value = kw.get(key)
        if not _given_per_row(key, value) or len(value) != n:
            continue
        if isinstance(value, pd.Series):
            kw[key] = value.iloc[order]
        elif isinstance(value, np.ndarray):
            kw[key] = value[order]
        else:
            kw[key] = [value[i] for i in order]
    return kw


def _given_per_row(key, value):
    """Whether GeoDataFrame.plot reads ``value`` of the style keyword ``key`` as one value per
    row (as its ``_expand_kwargs`` does): a list-like, unless it is a colour of a colour keyword,
    a dash pattern of a line style, a marker or path effects. (Three or four numbers within 0
    and 1 are a colour only where a colour is meant.)"""
    if "color" in key and is_color_like(value):
        return False
    if (
        "linestyle" in key
        and isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[1], Iterable)
    ):
        return False
    return key not in ("marker", "path_effects") and pd.api.types.is_list_like(value)


def _geometry_type(gdf):
    """The type of the first geometry of ``gdf`` that is not missing or empty, else None.

    It sets how a layer is drawn (marker size, line width or fill).
    """
    geometries = gdf.geometry
    present = geometries[geometries.notna() & ~geometries.is_empty]
    return None if present.empty else present.iloc[0].geom_type


def _categories(values):
    """The categories of ``values``, missing values left out: those of a categorical dtype in
    their order, otherwise sorted."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        return list(values.cat.categories)
    return sorted(values.unique(), key=lambda value: (str(type(value)), value))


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


def _restyle_legend(legend, style, marker_size):
    """Give ``legend`` the figure's text, no frame, and markers of ``marker_size`` points."""
    plt.setp(
        legend.texts,
        family=_serif(),
        fontsize=style.font_size_secondary,
        color=style.text_color,
        va="center",
    )
    legend.get_title().set_color(style.text_color)
    frame = legend.get_frame()
    frame.set_linewidth(0.0)
    frame.set_facecolor("none")
    legend.set_zorder(102)
    for handle in legend.legend_handles:
        if isinstance(handle, mpatches.Patch):
            handle.set_linewidth(0)
        elif not isinstance(handle, Line2D):
            _set_legend_marker_size(handle, marker_size)


def _style_axes_legend(ax, style, place=True):
    """Restyle the legend of ``ax`` and, when ``place``, centre it on the right of the map."""
    legend = ax.get_legend()
    if legend is None:  # nothing to tell apart
        return
    _restyle_legend(legend, style, 12)
    if not place:
        return
    bbox_legend = legend.get_window_extent()
    bbox_axes = ax.get_window_extent()
    legend_height = bbox_legend.y1 - bbox_legend.y0
    axes_height = bbox_axes.y1 - bbox_axes.y0
    legend.set_bbox_to_anchor((1.0, 0.5 + (legend_height / 2 / axes_height)))


def _figure_legend(fig, ax, style, legend_kwds):
    """Move the legend of ``ax`` to the figure, centred on its right unless ``legend_kwds``
    places it."""
    legend = ax.get_legend()
    if legend is None:
        return
    handles = legend.legend_handles
    labels = [text.get_text() for text in legend.texts]
    legend.remove()
    kwds = {"loc": legend_kwds.get("loc", "center right"), "borderaxespad": 0}
    kwds.update(
        {
            key: legend_kwds[key]
            for key in ("bbox_to_anchor", "ncols", "title")
            if key in legend_kwds
        }
    )
    _restyle_legend(fig.legend(handles=handles, labels=labels, **kwds), style, 15)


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


def _colorbar(fig, axes, norm, cmap, style, legend_kwds):
    """The colour bar of ``norm`` and ``cmap`` beside ``axes``: ticks ending at the maximum,
    unless ``legend_kwds`` gives them, labelled with one number of decimals, in the figure's
    text; ``legend_kwds`` goes to ``Figure.colorbar``."""
    kwds = {"shrink": _COLORBAR_SHRINK, **legend_kwds}
    ticks = kwds.pop("ticks", None)
    colorbar = fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[0] if len(axes) == 1 else axes, **kwds
    )
    colorbar.outline.set_visible(False)
    if ticks is None:
        colorbar.locator = ticker.MaxNLocator(nbins=_COLORBAR_BINS)
        colorbar.update_ticks()
        ticks = _colorbar_ticks(colorbar.get_ticks(), norm.vmin, norm.vmax)
    colorbar.set_ticks(ticks)
    if "format" not in kwds:
        colorbar.set_ticklabels(_tick_labels([float(tick) for tick in ticks]))
    axis = colorbar.ax.yaxis if colorbar.orientation == "vertical" else colorbar.ax.xaxis
    plt.setp(
        axis.get_ticklabels(),
        color=style.text_color,
        fontfamily=_serif(),
        fontsize=style.font_size_secondary,
    )
    axis.label.set_color(style.text_color)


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
):
    """Map the five elements of a ``CityImage`` (from ``image_of_the_city``) on one figure.

    Districts are filled polygons; the street network is a light base, and the streets, nodes and
    buildings ranked in Lynch's ranges (``lynch_class`` 1-4, 1 the strongest) are drawn on it:
    paths wider, nodes larger, landmarks darker for a stronger class. Edges are dashed lines along
    the axes ``explore_city_image`` draws them along: those of the structuring barriers
    (``barriers.structuring_barriers``, since parks are no edges of Lynch's), barriers nearer each
    other than 60 m as one line between them, without stubs under 100 m nor parts reaching less
    than 300 m. Returns the figure.
    """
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
    if nodes is not None and not nodes.empty and "lynch_class" in nodes.columns:
        ranked = nodes[nodes["lynch_class"] >= 1]
        if not ranked.empty:
            ranked.plot(
                ax=ax,
                color="#e7298a",
                markersize=ranked["lynch_class"].map(_NODE_SIZE),
                zorder=5,
            )
            handles.append(Line2D([], [], color="#e7298a", marker="o", linestyle="", label="Nodes"))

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
