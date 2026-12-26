"""Optional plotting helpers for cityImage.

This subpackage contains the old matplotlib-based plotting capability, kept out
of the lightweight core. Importing ``cityImage`` alone does not import
matplotlib; plotting dependencies are imported only when this subpackage or a
plotting symbol is accessed.
"""

from __future__ import annotations

from .colors import kindlmann, rand_cmap
from .static import (
    plot_city_image,
    plot_gdf,
    plot_grid,
)

__all__ = [
    "kindlmann",
    "plot_city_image",
    "plot_gdf",
    "plot_grid",
    "rand_cmap",
]
