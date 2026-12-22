"""Landmark scores of buildings: components, global and local scores, and their weights.

The functions take buildings already in the cityImage schema; they do not download, clean or
plot data. ``cityImage.landmarks``, which computes the components, is imported only when a
score is computed.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from ._deprecation import module_getattr, warn_deprecated_argument
from .schema import (
    LAND_USES,
    LAND_USES_OVERLAP,
    ensure_building_schema_defaults,
    validate_buildings_gdf,
    validate_edges_gdf,
)

# The weights of Filomena, Verstegen & Manley (2019), A computational approach to 'The Image of
# the City', Cities 89, 14-25, Table 1.
DEFAULT_GLOBAL_INDEX_WEIGHTS: dict[str, float] = {
    "fac": 0.30,
    "height": 0.20,
    "3dvis": 0.50,
    "area": 0.30,
    "2dvis": 0.30,
    "neigh": 0.20,
    "road": 0.20,
}

DEFAULT_GLOBAL_COMPONENT_WEIGHTS: dict[str, float] = {
    "vScore": 0.50,
    "sScore": 0.30,
    "cScore": 0.10,
    "pScore": 0.10,
}

DEFAULT_LOCAL_INDEX_WEIGHTS: dict[str, float] = DEFAULT_GLOBAL_INDEX_WEIGHTS.copy()
DEFAULT_LOCAL_COMPONENT_WEIGHTS: dict[str, float] = DEFAULT_GLOBAL_COMPONENT_WEIGHTS.copy()


# Lynch's ranges, the share of interviewees mentioning an element (12.5-25%, 25-50%, 50-75%, over
# 75%), applied to the rescaled scores as in Filomena, Verstegen & Manley (2019).
LYNCH_BINS = (0.125, 0.25, 0.5, 0.75)


def lynch_classes(scaled: Any, bins: tuple[float, ...] = LYNCH_BINS) -> np.ndarray:
    """The Lynch class of each rescaled (0-1) score: 1 for a score reaching the highest of
    ``bins``, counting up as the ranges go down, and 0 for a score below the lowest (or NaN)."""
    reached = np.digitize(pd.Series(scaled, dtype=float).fillna(-1.0).to_numpy(), bins)
    return np.where(reached > 0, len(bins) + 1 - reached, 0).astype(int)


@dataclass(frozen=True)
class LandmarkScoringConfig:
    """Configuration for high-level cityImage building scoring."""

    global_index_weights: Mapping[str, float] = field(
        default_factory=lambda: DEFAULT_GLOBAL_INDEX_WEIGHTS.copy()
    )
    global_component_weights: Mapping[str, float] = field(
        default_factory=lambda: DEFAULT_GLOBAL_COMPONENT_WEIGHTS.copy()
    )
    local_index_weights: Mapping[str, float] = field(
        default_factory=lambda: DEFAULT_LOCAL_INDEX_WEIGHTS.copy()
    )
    local_component_weights: Mapping[str, float] = field(
        default_factory=lambda: DEFAULT_LOCAL_COMPONENT_WEIGHTS.copy()
    )
    pragmatic_search_radius: float = 200.0
    # deprecated: see pragmatic_score's default_land_use
    pragmatic_default_land_use: str | None = None
    local_rescaling_radius: float = 1500.0
    visibility_method: str = "longest"

    def __post_init__(self) -> None:
        if self.pragmatic_default_land_use is not None:
            warn_deprecated_argument("LandmarkScoringConfig", "pragmatic_default_land_use")


def _landmark_module() -> Any:
    """Import the implementation module only when scoring is requested."""
    return import_module(".landmarks", __package__)


def validate_score_weights(
    weights: Mapping[str, float],
    *,
    name: str = "weights",
    expected_sum: float | None = 1.0,
    tolerance: float = 1e-6,
) -> dict[str, float]:
    """Return numeric weights after validating their values and optional sum."""
    if not weights:
        raise ValueError(f"{name} must not be empty")

    clean_weights: dict[str, float] = {}
    for key, value in weights.items():
        clean_value = float(value)
        if clean_value < 0:
            raise ValueError(f"{name}.{key} must be non-negative")
        clean_weights[str(key)] = clean_value

    if expected_sum is not None:
        actual_sum = sum(clean_weights.values())
        if abs(actual_sum - expected_sum) > tolerance:
            raise ValueError(f"{name} must sum to {expected_sum}; got {actual_sum:.12g}")

    return clean_weights


def _validate_buildings_for_scoring(
    buildings_gdf: gpd.GeoDataFrame,
    *,
    require_land_uses: bool = False,
) -> None:
    """Validate the building schema and raise a concise error if invalid."""
    report = validate_buildings_gdf(buildings_gdf, require_land_uses=require_land_uses)
    if not report.ok:
        missing = ", ".join(report.missing_columns)
        raise ValueError(f"buildings_gdf does not match cityImage schema: {missing}")


def _score_building_components(
    buildings_gdf: gpd.GeoDataFrame,
    *,
    edges_gdf: gpd.GeoDataFrame | None = None,
    obstructions_gdf: gpd.GeoDataFrame | None = None,
    sight_lines: gpd.GeoDataFrame | None = None,
    historic_elements_gdf: gpd.GeoDataFrame | None = None,
    cultural_score_column: str | None = None,
    cultural_from_osm: bool = False,
    compute_structural: bool = False,
    compute_visibility: bool = True,
    compute_cultural: bool = True,
    compute_pragmatic: bool = True,
    visibility_method: str = "longest",
    pragmatic_search_radius: float = 200.0,
    pragmatic_default_land_use: str | None = None,
    land_uses_column: str = LAND_USES,
    land_uses_overlap_column: str = LAND_USES_OVERLAP,
    structural_kwargs: Mapping[str, Any] | None = None,
    validate_schema: bool = True,
) -> gpd.GeoDataFrame:
    """Compute requested building-level cityImage component scores.

    This function intentionally assumes that data has already been loaded and
    standardised. Use ``standardize_buildings_gdf`` and related adapters before
    calling it when inputs come from external workflows.
    """
    buildings = ensure_building_schema_defaults(buildings_gdf)

    if validate_schema:
        _validate_buildings_for_scoring(buildings, require_land_uses=False)

    impl = _landmark_module()

    if compute_structural:
        if edges_gdf is None:
            raise ValueError("compute_structural=True requires edges_gdf")
        if validate_schema:
            report = validate_edges_gdf(edges_gdf)
            if not report.ok:
                missing = ", ".join(report.missing_columns)
                raise ValueError(f"edges_gdf does not match cityImage schema: {missing}")
        buildings = impl.structural_score(
            buildings,
            obstructions_gdf,
            edges_gdf,
            **dict(structural_kwargs or {}),
        )

    if compute_visibility:
        buildings = impl.visibility_score(
            buildings,
            sight_lines=sight_lines,
            method=visibility_method,
            edges_gdf=edges_gdf,
        )

    if compute_cultural:
        buildings = impl.cultural_score(
            buildings,
            historic_elements_gdf=historic_elements_gdf,
            score_column=cultural_score_column,
            from_OSM=cultural_from_osm,
        )

    if compute_pragmatic:
        if pragmatic_default_land_use is not None:
            warn_deprecated_argument("score_building_components", "pragmatic_default_land_use")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)  # warned above, once
                buildings = impl.pragmatic_score(
                    buildings,
                    search_radius=pragmatic_search_radius,
                    default_land_use=pragmatic_default_land_use,
                    land_uses_column=land_uses_column,
                    overlaps_column=land_uses_overlap_column,
                )
        else:
            buildings = impl.pragmatic_score(
                buildings,
                search_radius=pragmatic_search_radius,
                land_uses_column=land_uses_column,
                overlaps_column=land_uses_overlap_column,
            )

    return buildings


def score_buildings_global(
    buildings_gdf: gpd.GeoDataFrame,
    *,
    index_weights: Mapping[str, float] | None = None,
    component_weights: Mapping[str, float] | None = None,
) -> gpd.GeoDataFrame:
    """Global landmark scores, ``gScore`` and ``gScore_sc``, from the component columns
    (``structural_score``, ``visibility_score``, ``cultural_score``, ``pragmatic_score``).

    Indexes and components are rescaled over the whole city; ``gScore`` is the sum of the
    rescaled components, each by its weight, and ``gScore_sc`` its rescaled value. A building
    without a height has no visual score and gets nothing from that component.

    A score that is not known is NaN, never 0 (a 0 is a known value), and only here:

    - ``height``, ``fac``, their ``_sc``, ``vScore`` and ``vScore_sc``: exactly where the
      height is unknown;
    - ``3dvis`` and ``3dvis_sc``: where the height is unknown, or for every building when no
      sight line reaches any;
    - ``cult``, ``cult_sc``, ``cScore`` and ``cScore_sc``: where the cultural value is not known
      (see ``cultural_score``);
    - ``gScore`` and ``gScore_sc``: exactly where every component is unknown; the sum skips an
      unknown component, which adds nothing;
    - ``area``, ``road``, ``2dvis``, ``neigh``, ``prag``, their ``_sc``, ``sScore`` and
      ``pScore``: never.

    A component of which nothing is known is not written (no ``vScore`` without heights).

    Parameters
    ----------
    buildings_gdf : GeoDataFrame
        Buildings with their component columns; not changed.
    index_weights : mapping, optional
        Index name -> weight within its component; ``DEFAULT_GLOBAL_INDEX_WEIGHTS`` (Filomena,
        Verstegen & Manley 2019, Table 1) when not given.
    component_weights : mapping, optional
        Component (``vScore``, ``sScore``, ``cScore``, ``pScore``) -> weight, non-negative and
        summing to 1; ``DEFAULT_GLOBAL_COMPONENT_WEIGHTS`` when not given.

    Returns
    -------
    GeoDataFrame
        A copy of ``buildings_gdf`` with the rescaled indexes, the components and ``gScore``,
        ``gScore_sc``.
    """
    index_weights = dict(index_weights or DEFAULT_GLOBAL_INDEX_WEIGHTS)
    component_weights = validate_score_weights(
        component_weights or DEFAULT_GLOBAL_COMPONENT_WEIGHTS,
        name="component_weights",
    )
    return _landmark_module()._compute_global_scores(
        buildings_gdf,
        index_weights,
        component_weights,
    )


def score_buildings_local(
    buildings_gdf: gpd.GeoDataFrame,
    *,
    index_weights: Mapping[str, float] | None = None,
    component_weights: Mapping[str, float] | None = None,
    rescaling_radius: float = 1500.0,
) -> gpd.GeoDataFrame:
    """Local landmark scores, ``lScore`` and ``lScore_sc``: each building's indexes and
    components rescaled over the buildings within ``rescaling_radius`` of it, then weighted and
    summed as in :func:`score_buildings_global`; ``lScore_sc`` is the rescaled ``lScore``. Its
    weights may differ from the global ones. With a radius that takes in every building, the
    local score is the global one.

    Parameters
    ----------
    buildings_gdf : GeoDataFrame
        Buildings with their component columns; not changed.
    index_weights : mapping, optional
        Index name -> weight within its component; ``DEFAULT_LOCAL_INDEX_WEIGHTS`` when not given.
    component_weights : mapping, optional
        Component -> weight, non-negative and summing to 1; ``DEFAULT_LOCAL_COMPONENT_WEIGHTS``
        when not given.
    rescaling_radius : float, optional
        Radius, in CRS units, of a building's neighbourhood. Default 1500.

    Returns
    -------
    GeoDataFrame
        A copy of ``buildings_gdf`` with ``lScore`` and ``lScore_sc``.

    Examples
    --------
    >>> index_weights = {
    ...     "3dvis": 0.50,
    ...     "fac": 0.30,
    ...     "height": 0.20,
    ...     "area": 0.40,
    ...     "2dvis": 0.00,
    ...     "neigh": 0.30,
    ...     "road": 0.30,
    ... }
    >>> component_weights = {"vScore": 0.25, "sScore": 0.35, "cScore": 0.10, "pScore": 0.30}
    >>> # ci.score_buildings_local(buildings, index_weights=index_weights,
    >>> #                          component_weights=component_weights)
    """
    index_weights = dict(index_weights or DEFAULT_LOCAL_INDEX_WEIGHTS)
    component_weights = validate_score_weights(
        component_weights or DEFAULT_LOCAL_COMPONENT_WEIGHTS,
        name="component_weights",
    )
    return _landmark_module()._compute_local_scores(
        buildings_gdf,
        index_weights,
        component_weights,
        rescaling_radius=rescaling_radius,
    )


def _score_cityimage_buildings(
    buildings_gdf: gpd.GeoDataFrame,
    *,
    config: LandmarkScoringConfig | None = None,
    compute_global: bool = True,
    compute_local: bool = False,
    **component_kwargs: Any,
) -> gpd.GeoDataFrame:
    """Run the high-level building component/global/local scoring pipeline."""
    config = config or LandmarkScoringConfig()

    with warnings.catch_warnings():
        # the config warned when made
        warnings.filterwarnings(
            "ignore", message=".*pragmatic_default_land_use", category=FutureWarning
        )
        buildings = _score_building_components(
            buildings_gdf,
            visibility_method=config.visibility_method,
            pragmatic_search_radius=config.pragmatic_search_radius,
            pragmatic_default_land_use=config.pragmatic_default_land_use,
            **component_kwargs,
        )

    if compute_global:
        buildings = score_buildings_global(
            buildings,
            index_weights=config.global_index_weights,
            component_weights=config.global_component_weights,
        )

    if compute_local:
        buildings = score_buildings_local(
            buildings,
            index_weights=config.local_index_weights,
            component_weights=config.local_component_weights,
            rescaling_radius=config.local_rescaling_radius,
        )

    return buildings


__getattr__ = module_getattr(__name__)
