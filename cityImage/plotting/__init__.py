"""Optional plotting helpers for cityImage.

This subpackage contains the old matplotlib-based plotting capability, kept out
of the lightweight core. Importing ``cityImage`` alone does not import
matplotlib; plotting dependencies are imported only when this subpackage or a
plotting symbol is accessed.
"""

from __future__ import annotations

from .._deprecation import module_getattr

# The private names are those the deprecated old names of this package stand for (__getattr__).
from .colors import _lighten_color, _normalize, _random_colors_list, kindlmann, rand_cmap  # noqa: F401
from .static import (  # noqa: F401
    _MultiPlot,
    _Plot,
    plot_city_image,
    plot_gdf,
    plot_grid_gdf_columns,
    plot_grid_gdfs_column,
)

__all__ = [
    "kindlmann",
    "plot_city_image",
    "plot_gdf",
    "plot_grid_gdf_columns",
    "plot_grid_gdfs_column",
    "rand_cmap",
]

__getattr__ = module_getattr(__name__)
