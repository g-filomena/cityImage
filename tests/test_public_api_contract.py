"""Public API contract after the hard refactor.

These tests lock the curated top-level package boundary.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import cityImage as ci

DELETED_MODULES = {
    "buildings_height",
    "buildings_landmarks",
    "buildings_load",
    "buildings_visibility",
    "colors",
    "graph_centrality",
    "graph_clean",
    "graph_consolidate",
    "graph_load",
    "graph_topology",
    "land_use_assign",
    "land_use_classify",
    "land_use_derive",
    "land_use_sparse",
    "land_use_tags",
    "land_use_utils",
    "plot",
    "utilities",
}


CORE_PUBLIC_SYMBOLS = [
    "graph_from_gdf",
    "dual_gdf",
    "dual_graph_from_gdf",
    "node_degrees",
    "center_line",
    "multipolygons_to_polygons",
    "rescale",
    "classify_sparse_land_uses",
    "attach_sparse_land_uses",
    "classify_land_use",
    "identify_regions_dual",
    "district_polygons",
    "barriers_from_osm_features",
    "network_from_file",
    "network_from_osm",
    "buildings_from_file",
    "buildings_from_osm",
    "barriers_from_osm",
    "features_from_osm",
    "validate_nodes_gdf",
    "standardize_edges_gdf",
]

HARD_REMOVED_PUBLIC_SYMBOLS = {
    "get_network_fromOSM",
    "get_network_fromFile",
    "get_buildings_fromOSM",
    "get_buildings_fromFile",
    "dict_to_df",
    "rescale_ranges",
    "resolve_lists_columns",
    "convert_numeric_columns",
    "gdf_from_geometries",
    "envelope_wgs",
    "convex_hull_wgs",
    "min_distance_geometry_gdf",
    "obtain_nodes_gdf",
    "join_nodes_edges_by_coordinates",
    "polygons_gdf_multiparts_to_singleparts",
}

# The names removed in 4.0, each with the module it was in: gone from both.
REMOVED_IN_4 = {
    "along_water": "barriers",
    "along_within_parks": "barriers",
    "amend_nodes_membership": "regions",
    "assert_all_polygons": "landmarks",
    "assign_height_from_dtm": "height",
    "assign_structuring_barriers": "barriers",
    "barriers_along": "barriers",
    "barriers_along_edges": "barriers",
    "buildings_base_from_dtm": "height",
    "buildings_height_from_dem_dtm": "height",
    "classify_land_uses_intoDMAs": "landuse.classify",
    "classify_land_uses_raws_into_OSMgroups": "landuse.classify",
    "clean_same_vertexes_edges": "network_topology",
    "columnError": "centrality",
    "compute_global_scores": "landmarks",
    "compute_local_scores": "landmarks",
    "derive_land_uses_raw_fromOSM": "landuse.derive",
    "district_to_nodes_from_edges": "regions",
    "district_to_nodes_from_polygons": "regions",
    "districts_to_edges_from_nodes": "regions",
    "districts_to_nodes_from_edges": "regions",
    "districts_to_nodes_from_polygons": "regions",
    "downsample_coords": "visibility3d",
    "dual_graph_fromGDF": "graph",
    "filter_distance": "visibility3d",
    "find_gateways": "regions",
    "find_unclassified_tokens_OSM_groups": "landuse.classify",
    "fix_multiparts_LineString_gdf": "geometry",
    "from_nx_to_gdf": "graph",
    "gdf_multipolygon_to_polygon": "geometry",
    "get_coord_angle": "angles",
    "graph_fromGDF": "graph",
    "identify_regions": "regions",
    "lighten_color": "plotting.colors",
    "merge_gpkg_chunks_to_gdf": "visibility3d",
    "multiGraph_fromGDF": "graph",
    "MultiPlot": "plotting.static",
    "nameError": "centrality",
    "nodes_degree": "graph",
    "normalize": "plotting.colors",
    "obstructions_2d": "visibility3d",
    "park_barriers_from_osm_features": "barriers",
    "Plot": "plotting.static",
    "plot_grid_gdf_columns": "plotting",
    "plot_grid_gdfs_column": "plotting",
    "polygonise_partitions": "regions",
    "random_colors_list": "plotting.colors",
    "regions_from_dual_partition": "regions",
    "regions_from_primal_partition": "regions",
    "scaling_columnDF": "data_utils",
    "score_building_components": "scoring",
    "score_cityimage_buildings": "scoring",
    "Settings": "angles",
    "split_line_at_MultiPoint": "geometry",
    "straightness_centrality": "centrality",
}

# The names that left the top level in 4.0, each public in its module.
MOVED_IN_4 = {
    "AMENITY_GROUPS": "landuse",
    "angle_line_geometries": "angles",
    "AngleError": "angles",
    "apply_resolution_rules": "landuse",
    "AREA": "schema",
    "barrier_osm_feature_tags": "barriers",
    "BASE": "schema",
    "build_duplicate_tokens_map": "landuse",
    "BUILDING_GROUPS": "landuse",
    "BUILDING_ID": "schema",
    "BUILDING_USE_PREFIX": "landuse",
    "CRAFT_GROUPS": "landuse",
    "DEFAULT_GLOBAL_COMPONENT_WEIGHTS": "scoring",
    "DEFAULT_GLOBAL_INDEX_WEIGHTS": "scoring",
    "DEFAULT_LOCAL_COMPONENT_WEIGHTS": "scoring",
    "DEFAULT_LOCAL_INDEX_WEIGHTS": "scoring",
    "drop_redundant_group_label": "landuse",
    "dual_id_dict": "graph",
    "EDGE_ID": "schema",
    "EXCLUDE_AMENITIES": "landuse",
    "FALSEY_OSM_TAG_VALUES": "landuse",
    "find_land_use_values_matching": "landuse",
    "GEOMETRY": "schema",
    "HEIGHT": "schema",
    "INDUSTRIAL_GROUPS": "landuse",
    "kindlmann": "plotting",
    "LAND_USES": "schema",
    "LAND_USES_OVERLAP": "schema",
    "LAND_USES_RAW": "schema",
    "LEISURE_GROUPS": "landuse",
    "missing_columns": "schema",
    "NODE_ID": "schema",
    "NULL_STRINGS": "landuse",
    "OFFICE_GROUPS": "landuse",
    "OPTIONAL_BUILDINGS_COLUMNS": "schema",
    "OSM_DOMAIN_GROUPS": "landuse",
    "OSM_DOMAIN_VALUE_TO_GROUP": "landuse",
    "OSM_DOMAINS": "landuse",
    "OSM_MACRO_GROUP_LABELS": "landuse",
    "PLACE_OF_WORSHIP_GROUPS": "landuse",
    "POW_RELIGIOUS_BUILDINGS": "landuse",
    "railway_barriers_from_osm_features": "barriers",
    "require_columns": "schema",
    "require_geometry": "schema",
    "require_land_use_lists": "schema",
    "REQUIRED_BUILDINGS_COLUMNS": "schema",
    "REQUIRED_EDGES_COLUMNS": "schema",
    "REQUIRED_NODES_COLUMNS": "schema",
    "reset_index_graph_gdfs": "network",
    "RESOLUTION_RULES": "landuse",
    "road_barriers_from_osm_features": "barriers",
    "SchemaReport": "schema",
    "SHOP_GROUPS": "landuse",
    "TOURISM_GROUPS": "landuse",
    "UNCLASSIFIED": "landuse",
    "validate_score_weights": "scoring",
    "water_barriers_from_osm_features": "barriers",
}


OPTIONAL_SYMBOLS_BY_EXTRA = {
    "matplotlib": ["plot_gdf", "rand_cmap", "plot_grid"],
    "igraph": ["calculate_centrality"],
    "rasterstats": ["assign_elevations_from_rasters"],
    "dask": ["compute_3d_sight_lines"],
}

PLOTTING_INTERNALS_NOT_TOP_LEVEL = {
    "plotOn_ax",
    "subplot",
    "plot_baseMap",
    "generate_legend_fig",
    "generate_legend_ax",
    "generate_colorbar",
    "set_axes_frame",
}


def test_lazy_public_map_does_not_reference_deleted_flat_modules():
    public_modules = set(ci._PUBLIC_SYMBOLS.values())  # noqa: SLF001

    assert DELETED_MODULES.isdisjoint(public_modules)


def test_deleted_flat_modules_are_not_part_of_the_lazy_public_contract():
    for module_name in DELETED_MODULES:
        assert module_name not in ci._PUBLIC_SYMBOLS.values()  # noqa: SLF001


def test_deleted_flat_modules_are_not_importable_once_their_files_are_removed():
    """When an old file is physically gone, its old import path must fail."""
    package_dir = Path(ci.__file__).resolve().parent

    for module_name in DELETED_MODULES:
        module_file = package_dir / f"{module_name}.py"
        if module_file.exists():
            continue

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"cityImage.{module_name}")


def test_hard_removed_symbols_are_not_top_level_api():
    for symbol in HARD_REMOVED_PUBLIC_SYMBOLS:
        assert symbol not in ci._PUBLIC_SYMBOLS  # noqa: SLF001

        with pytest.raises(AttributeError):
            getattr(ci, symbol)


def _module(name):
    """``cityImage.<name>``, or None when an optional dependency of it is missing (plotting)."""
    try:
        return importlib.import_module(f"cityImage.{name}")
    except ImportError:
        return None


def test_names_removed_in_4_are_gone():
    for name, module_name in REMOVED_IN_4.items():
        assert not hasattr(ci, name), name
        module = _module(module_name)
        assert module is None or not hasattr(module, name), f"{module_name}.{name}"


def test_names_moved_in_4_are_public_in_their_module_only():
    for name, module_name in MOVED_IN_4.items():
        assert not hasattr(ci, name), name
        module = _module(module_name)
        assert module is None or hasattr(module, name), f"{module_name}.{name}"


def test_core_public_symbols_resolve_from_top_level():
    for symbol in CORE_PUBLIC_SYMBOLS:
        assert hasattr(ci, symbol), symbol


@pytest.mark.parametrize("dependency,symbols", OPTIONAL_SYMBOLS_BY_EXTRA.items())
def test_optional_public_symbols_resolve_when_their_dependency_is_available(dependency, symbols):
    pytest.importorskip(dependency)

    for symbol in symbols:
        assert hasattr(ci, symbol), symbol


def test_plotting_internals_are_not_top_level_public_api():
    for symbol in PLOTTING_INTERNALS_NOT_TOP_LEVEL:
        assert symbol not in ci._PUBLIC_SYMBOLS  # noqa: SLF001
        assert not hasattr(ci, symbol)
