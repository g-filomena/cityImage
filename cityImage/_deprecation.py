"""Names deprecated in 3.2 and removed in 4.0: one table, read by the package's and the
submodules' ``__getattr__``.

- ``RENAMED``: a public name that has a new one (PEP 8). The old name works, at the top level and
  in its module, with a ``FutureWarning``.
- ``PRIVATE``: a public name of something internal, now private (``_name``). The old name works,
  at the top level and in its module, with a ``FutureWarning`` that says why it goes.
- ``REPLACED``: a function that another one replaces, with other arguments. It stays, in its
  module and at the top level, and warns when called (``warn_replaced``).
- ``MOVED``: a name that leaves the top level and stays public in its module
  (``cityImage.landuse.AMENITY_GROUPS``). Only the top-level name warns.
- ``RENAMED_PARAMETERS``: a keyword argument that has a new name. The functions marked with
  ``renamed_parameters`` (and ``StreetNetwork``'s cleaning options) take the old one, with a
  ``FutureWarning``.
- ``MOVED_OUT``: a function that leaves cityImage for another project. It stays, public, and
  warns when called (``warn_moved_out``).
- ``DEPRECATED_FUNCTIONS``: a function that goes, with no replacement giving the same answers.
  It stays, public, and warns when called (``warn_deprecated_function``).
- ``DEPRECATED_ARGUMENTS``: a keyword argument that goes, with no new name. Until 4.0 it still does
  what it did, with a ``FutureWarning`` (``warn_deprecated_argument``).

Every entry is checked by ``tests/contracts/test_deprecations.py``: the old name warns and gives
the very object of the new one.
"""

from __future__ import annotations

import functools
import os
import sys
import warnings
from collections.abc import Callable
from importlib import import_module
from typing import Any

REMOVED_IN = "4.0"

# old name -> (module, new name); the module is the one that defines the object
RENAMED: dict[str, tuple[str, str]] = {
    "identify_regions": ("regions", "identify_regions_dual"),
    "graph_fromGDF": ("graph", "graph_from_gdf"),
    "dual_graph_fromGDF": ("graph", "dual_graph_from_gdf"),
    "from_nx_to_gdf": ("graph", "gdfs_from_graph"),
    "nodes_degree": ("graph", "node_degrees"),
    "scaling_columnDF": ("data_utils", "rescale"),
    "fix_multiparts_LineString_gdf": ("geometry", "fix_multilinestrings"),
    "gdf_multipolygon_to_polygon": ("geometry", "multipolygons_to_polygons"),
    "split_line_at_MultiPoint": ("geometry", "split_line_at_points"),
    "classify_land_uses_intoDMAs": ("landuse.classify", "classify_land_uses_into_dmas"),
    "classify_land_uses_raws_into_OSMgroups": (
        "landuse.classify",
        "classify_raw_land_uses_into_osm_groups",
    ),
    "derive_land_uses_raw_fromOSM": ("landuse.derive", "raw_land_uses_from_osm"),
    "find_unclassified_tokens_OSM_groups": ("landuse.classify", "find_unclassified_osm_tokens"),
    "district_to_nodes_from_edges": ("regions", "districts_to_nodes_from_edges"),
    "district_to_nodes_from_polygons": ("regions", "districts_to_nodes_from_polygons"),
    "clean_same_vertexes_edges": ("network_topology", "clean_same_vertices_edges"),
}

# old keyword argument -> new one (see renamed_parameters)
RENAMED_PARAMETERS: dict[str, str] = {
    "same_vertexes_edges": "same_vertices_edges",
    "same_vertexes_tolerance": "same_vertices_tolerance",
}

# "function argument" -> advice: an argument that goes with no new name (see
# warn_deprecated_argument); it still works until 4.0
_UNKNOWN_LAND_USE = (
    "a building without a known land use has no pragmatic score (NaN); give the buildings their "
    "land uses instead"
)
_DISTRICT_AREA = (
    "the districts partition the drive network of the study area widened by district_margin; "
    "for another area, download its drive network (network_from_osm) and give it as "
    "district_nodes and district_edges"
)
_NO_PARKS = "parks are not Lynch's edges: park barriers are PedSimCity's (w_parks)"
DEPRECATED_ARGUMENTS: dict[str, str] = {
    "pragmatic_score default_land_use": _UNKNOWN_LAND_USE,
    "score_building_components pragmatic_default_land_use": _UNKNOWN_LAND_USE,
    "LandmarkScoringConfig pragmatic_default_land_use": _UNKNOWN_LAND_USE,
    "plot_city_image gateways": (
        "image_of_the_city gives its nodes no gateways (PedSimCity's pipeline/districts.py does)"
    ),
    "compute_3d_sight_lines edges_gdf": "it served consolidate only",
    "compute_3d_sight_lines city_name": "the temporary files are named by cityImage",
    "compute_3d_sight_lines sight_lines_chunk_size": "cityImage sizes the chunks",
    "compute_3d_sight_lines consolidate": (
        "consolidate the nodes beforehand (consolidate_nodes) if fewer observers are wanted"
    ),
    "compute_3d_sight_lines consolidate_tolerance": (
        "consolidate the nodes beforehand (consolidate_nodes) if fewer observers are wanted"
    ),
    "CityImageConfig district_place": _DISTRICT_AREA,
    "CityImageConfig district_download_method": _DISTRICT_AREA,
    "CityImageConfig district_distance": _DISTRICT_AREA,
    "CityImageConfig district_excluded_highways": (
        "the districts' network always leaves out the motorways "
        "(pipeline.DISTRICT_EXCLUDED_HIGHWAYS)"
    ),
    "barriers_from_osm parks_min_area": _NO_PARKS,
    "barriers_from_osm_features parks_gdf": _NO_PARKS,
    "barriers_from_osm_features parks_min_area": _NO_PARKS,
    "CityImageConfig parks_min_area": _NO_PARKS,
}

_INTERNAL = "it is internal to cityImage"
_UNUSED = "nothing in cityImage raises it"
_PLOTS = "it is internal to cityImage's plots: use plot_gdf, plot_grid_gdfs_column or plot_grid_gdf_columns"
_NOT_USED = "nothing in cityImage uses it"

# old name -> (module, private name, why it goes)
_RASTERS = "use assign_elevations_from_rasters, which does every raster step"
_ONE_CALL = (
    "compute the components (structural_score, visibility_score, cultural_score, "
    "pragmatic_score) and combine them (score_buildings_global, score_buildings_local), or use "
    "image_of_the_city"
)
PRIVATE: dict[str, tuple[str, str, str]] = {
    "assign_height_from_dtm": ("height", "_assign_height_from_dtm", _RASTERS),
    "buildings_base_from_dtm": ("height", "_buildings_base_from_dtm", _RASTERS),
    "buildings_height_from_dem_dtm": ("height", "_buildings_height_from_dem_dtm", _RASTERS),
    "score_building_components": ("scoring", "_score_building_components", _ONE_CALL),
    "score_cityimage_buildings": ("scoring", "_score_cityimage_buildings", _ONE_CALL),
    "Settings": ("angles", "_Settings", _INTERNAL),
    "get_coord_angle": ("angles", "_get_coord_angle", _INTERNAL),
    "assert_all_polygons": ("landmarks", "_assert_all_polygons", _INTERNAL),
    "downsample_coords": ("visibility3d", "_downsample_coords", _INTERNAL),
    "filter_distance": ("visibility3d", "_filter_distance", _INTERNAL),
    "merge_gpkg_chunks_to_gdf": ("visibility3d", "_merge_gpkg_chunks_to_gdf", _INTERNAL),
    "obstructions_2d": ("visibility3d", "_obstructions_2d", _INTERNAL),
    "columnError": ("centrality", "_ColumnError", _UNUSED),
    "nameError": ("centrality", "_NameError", _UNUSED),
    "Plot": ("plotting.static", "_Plot", _PLOTS),
    "MultiPlot": ("plotting.static", "_MultiPlot", _PLOTS),
    "lighten_color": ("plotting.colors", "_lighten_color", _NOT_USED),
    "normalize": ("plotting.colors", "_normalize", _NOT_USED),
    "random_colors_list": ("plotting.colors", "_random_colors_list", _NOT_USED),
}

_PEDSIMCITY = (
    "amending the districts of a network's nodes and finding their gateways are PedSimCity's "
    "(pipeline/districts.py)"
)
_PEDSIMCITY_ASSIGNS = (
    "assigning streets and nodes to barriers and districts is PedSimCity's; cityImage gives the "
    "barriers (barriers_from_osm, structuring_barriers) and the district polygons "
    "(district_polygons)"
)

# function -> why it goes: it left cityImage, warns when called (warn_moved_out) and works as
# before until 4.0
MOVED_OUT: dict[str, str] = {
    "amend_nodes_membership": _PEDSIMCITY,
    "find_gateways": _PEDSIMCITY,
    "along_water": _PEDSIMCITY_ASSIGNS,
    "along_within_parks": _PEDSIMCITY_ASSIGNS,
    "barriers_along": _PEDSIMCITY_ASSIGNS,
    "barriers_along_edges": _PEDSIMCITY_ASSIGNS,
    "assign_structuring_barriers": _PEDSIMCITY_ASSIGNS,
    "districts_to_edges_from_nodes": _PEDSIMCITY_ASSIGNS,
    "districts_to_nodes_from_edges": _PEDSIMCITY_ASSIGNS,
    "districts_to_nodes_from_polygons": _PEDSIMCITY_ASSIGNS,
    "park_barriers_from_osm_features": _NO_PARKS,
}

# function -> why it goes: it warns when called (warn_deprecated_function) and works as before
# until 4.0
_OWN_PARTITION = (
    "identify_regions_dual and identify_regions_primal give the partitioned streets or nodes; "
    "a partition computed elsewhere is a mapping to put on them with pandas"
)
DEPRECATED_FUNCTIONS: dict[str, str] = {
    "polygonise_partitions": (
        "image_of_the_city draws the districts from the streets' centroids; use "
        "cityImage.district_polygons"
    ),
    "regions_from_dual_partition": _OWN_PARTITION,
    "regions_from_primal_partition": _OWN_PARTITION,
}

# old function -> (its module, the public function that replaces it)
REPLACED: dict[str, tuple[str, str]] = {
    "compute_global_scores": ("landmarks", "score_buildings_global"),
    "compute_local_scores": ("landmarks", "score_buildings_local"),
    "multiGraph_fromGDF": ("graph", "graph_from_gdf"),
}

_MOVED_BY_MODULE: dict[str, tuple[str, ...]] = {
    "landuse": (
        "AMENITY_GROUPS",
        "BUILDING_GROUPS",
        "BUILDING_USE_PREFIX",
        "CRAFT_GROUPS",
        "EXCLUDE_AMENITIES",
        "FALSEY_OSM_TAG_VALUES",
        "INDUSTRIAL_GROUPS",
        "LEISURE_GROUPS",
        "NULL_STRINGS",
        "OFFICE_GROUPS",
        "OSM_DOMAINS",
        "OSM_DOMAIN_GROUPS",
        "OSM_DOMAIN_VALUE_TO_GROUP",
        "OSM_MACRO_GROUP_LABELS",
        "PLACE_OF_WORSHIP_GROUPS",
        "POW_RELIGIOUS_BUILDINGS",
        "RESOLUTION_RULES",
        "SHOP_GROUPS",
        "TOURISM_GROUPS",
        "UNCLASSIFIED",
        "apply_resolution_rules",
        "build_duplicate_tokens_map",
        "drop_redundant_group_label",
        "find_land_use_values_matching",
    ),
    "schema": (
        "AREA",
        "BASE",
        "BUILDING_ID",
        "EDGE_ID",
        "GEOMETRY",
        "HEIGHT",
        "LAND_USES",
        "LAND_USES_OVERLAP",
        "LAND_USES_RAW",
        "NODE_ID",
        "OPTIONAL_BUILDINGS_COLUMNS",
        "REQUIRED_BUILDINGS_COLUMNS",
        "REQUIRED_EDGES_COLUMNS",
        "REQUIRED_NODES_COLUMNS",
        "SchemaReport",
        "missing_columns",
        "require_columns",
        "require_geometry",
        "require_land_use_lists",
    ),
    "scoring": (
        "DEFAULT_GLOBAL_COMPONENT_WEIGHTS",
        "DEFAULT_GLOBAL_INDEX_WEIGHTS",
        "DEFAULT_LOCAL_COMPONENT_WEIGHTS",
        "DEFAULT_LOCAL_INDEX_WEIGHTS",
        "validate_score_weights",
    ),
    "barriers": (
        "barrier_osm_feature_tags",
        "railway_barriers_from_osm_features",
        "road_barriers_from_osm_features",
        "water_barriers_from_osm_features",
    ),
    "graph": ("dual_id_dict",),
    "network": ("reset_index_graph_gdfs",),
    "angles": ("AngleError", "angle_line_geometries"),
    "plotting": ("kindlmann",),
}

# name -> the module it stays public in
MOVED: dict[str, str] = {
    name: module for module, names in _MOVED_BY_MODULE.items() for name in names
}

# modules that re-export another module's names, and so answer for their old names too
_REEXPORTED_BY = {
    "landuse.classify": "landuse",
    "landuse.derive": "landuse",
    "plotting.colors": "plotting",
    "plotting.static": "plotting",
}


def _warn(old: str, advice: str, stacklevel: int) -> None:
    """Warn at the caller's line: ``stacklevel`` frames above this one."""
    warnings.warn(
        f"{old} is deprecated and will be removed in cityImage {REMOVED_IN}; {advice}",
        FutureWarning,
        stacklevel=stacklevel,
    )


def _first_frame_outside_cityimage() -> int:
    """The ``stacklevel``, for a ``warnings.warn`` in the function calling this one, of the first
    frame outside cityImage: the line that called cityImage, whatever the decorators between."""
    package = os.path.dirname(os.path.abspath(__file__))
    frame: Any = sys._getframe(1)  # the function about to warn: stacklevel 1
    level = 1
    # code that cityImage generates (a dataclass's __init__) has a file name such as "<string>"
    while frame is not None and (
        frame.f_code.co_filename.startswith("<")
        or os.path.abspath(frame.f_code.co_filename).startswith(package)
    ):
        frame = frame.f_back
        level += 1
    return level


def new_parameter_names(options: dict[str, Any], where: str) -> dict[str, Any]:
    """``options`` with the new name of each renamed keyword argument (``RENAMED_PARAMETERS``),
    warning for each old one; a TypeError when both names are given."""
    out = dict(options)
    for old, new in RENAMED_PARAMETERS.items():
        if old not in out:
            continue
        if new in out:
            raise TypeError(f"{where}() got both {old!r} and {new!r}; use {new!r} only")
        warnings.warn(
            f"the {old!r} argument of {where} is deprecated and will be removed in cityImage "
            f"{REMOVED_IN}; use {new!r}",
            FutureWarning,
            stacklevel=_first_frame_outside_cityimage(),
        )
        out[new] = out.pop(old)
    return out


def warn_deprecated_argument(where: str, name: str) -> None:
    """Warn, at the line that called cityImage, that ``name`` of ``where`` is deprecated
    (``DEPRECATED_ARGUMENTS``)."""
    warnings.warn(
        f"the {name!r} argument of {where} is deprecated and will be removed in cityImage "
        f"{REMOVED_IN}; {DEPRECATED_ARGUMENTS[f'{where} {name}']}",
        FutureWarning,
        stacklevel=_first_frame_outside_cityimage(),
    )


def renamed_parameters(func: Callable[..., Any]) -> Callable[..., Any]:
    """Let ``func`` take the old names of its renamed keyword arguments, with a warning."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return func(*args, **new_parameter_names(kwargs, func.__name__))

    return wrapper


def _entries() -> dict[str, tuple[str, str, str]]:
    """Every deprecated name: old -> (module, name now, advice for the warning)."""
    entries = {old: (module, new, f"use {{where}}.{new}") for old, (module, new) in RENAMED.items()}
    entries.update({old: (module, new, why) for old, (module, new, why) in PRIVATE.items()})
    return entries


def warn_moved_out(name: str) -> None:
    """The warning of a ``MOVED_OUT`` function, from within it, at the line that called
    cityImage."""
    warnings.warn(
        f"cityImage.{name} is deprecated and will be removed in cityImage {REMOVED_IN}; "
        f"{MOVED_OUT[name]}",
        FutureWarning,
        stacklevel=_first_frame_outside_cityimage(),
    )


def warn_deprecated_function(name: str) -> None:
    """The warning of a ``DEPRECATED_FUNCTIONS`` function, from within it, at the line that
    called cityImage."""
    warnings.warn(
        f"cityImage.{name} is deprecated and will be removed in cityImage {REMOVED_IN}; "
        f"{DEPRECATED_FUNCTIONS[name]}",
        FutureWarning,
        stacklevel=_first_frame_outside_cityimage(),
    )


def warn_replaced(old: str, new: str) -> None:
    """The warning of a ``REPLACED`` function, from within it, at its caller's line."""
    # caller -> the deprecated function -> warn_replaced -> _warn
    _warn(f"cityImage.{old}", f"use cityImage.{new}", stacklevel=4)


def top_level(name: str) -> Any:
    """The object a deprecated top-level name stands for, with its warning; AttributeError when
    ``name`` is not deprecated."""
    if name in REPLACED:  # it warns when called
        return getattr(import_module(f"cityImage.{REPLACED[name][0]}"), name)
    if name in MOVED:
        module = MOVED[name]
        # caller -> cityImage.__getattr__ -> top_level -> _warn
        _warn(
            f"cityImage.{name}",
            f"use cityImage.{module}.{name}, where it stays",
            stacklevel=4,
        )
        return getattr(import_module(f"cityImage.{module}"), name)
    entries = _entries()
    if name in entries:
        module, new, advice = entries[name]
        # caller -> cityImage.__getattr__ -> top_level -> _warn
        _warn(f"cityImage.{name}", advice.format(where="cityImage"), stacklevel=4)
        return getattr(import_module(f"cityImage.{module}"), new)
    raise AttributeError(f"module 'cityImage' has no attribute {name!r}")


def module_getattr(module_name: str) -> Callable[[str], Any]:
    """A module-level ``__getattr__`` for ``cityImage.<module>``: its deprecated names, each
    with its warning."""
    short = module_name.removeprefix("cityImage.")
    own = {
        old: (new, advice)
        for old, (module, new, advice) in _entries().items()
        if module == short or _REEXPORTED_BY.get(module) == short
    }

    def __getattr__(name: str) -> Any:
        if name in own:
            new, advice = own[name]
            _warn(f"{module_name}.{name}", advice.format(where=module_name), stacklevel=3)
            return getattr(sys.modules[module_name], new)
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    return __getattr__
