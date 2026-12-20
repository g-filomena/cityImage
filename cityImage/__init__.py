"""Top-level public API for cityImage.

The package uses lazy attribute loading: importing ``cityImage`` no longer
eagerly imports heavy dependencies such as rasterstats, igraph or
matplotlib. Public functions/classes are loaded from their
implementation modules only when first accessed, preserving the historical
``import cityImage as ci`` style for most workflows.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "3.2.0"

_PUBLIC_SYMBOLS: dict[str, str] = {
    "LandmarkScoringConfig": "scoring",
    "CityImage": "pipeline",
    "CityImageConfig": "pipeline",
    "MultiPlot": "plotting",
    "Plot": "plotting",
    "SchemaError": "schema",
    "StreetNetwork": "street_network",
    "along_water": "barriers",
    "along_within_parks": "barriers",
    "amend_nodes_membership": "regions",
    "append_edges_metrics": "centrality",
    "apply_manual_triplet_overrides": "landuse",
    "assign_building_heights_from_other_gdf": "height",
    "assign_elevations_from_rasters": "height",
    "assign_height_from_dtm": "height",
    "assign_structuring_barriers": "barriers",
    "attach_sparse_land_uses": "landuse",
    "barriers_along": "barriers",
    "barriers_along_edges": "barriers",
    "barriers_from_osm_features": "barriers",
    "buildings_base_from_dtm": "height",
    "buildings_height_from_dem_dtm": "height",
    "calculate_centrality": "centrality",
    "center_line": "geometry",
    "classify_land_use": "landuse",
    "classify_land_uses_into_dmas": "landuse",
    "classify_raw_land_uses_into_osm_groups": "landuse",
    "classify_sparse_land_uses": "landuse",
    "clean_duplicate_edges": "network_topology",
    "clean_duplicate_nodes": "network_topology",
    "clean_network": "network_topology",
    "clean_same_vertexes_edges": "network_topology",
    "compute_3d_sight_lines": "visibility3d",
    "edge_betweenness_centrality": "centrality",
    "consolidate_edges": "network_topology",
    "consolidate_nodes": "network_topology",
    "correct_edge_geometries": "network_topology",
    "cultural_score": "landmarks",
    "raw_land_uses_from_osm": "landuse",
    "districts_to_nodes_from_edges": "regions",
    "districts_to_nodes_from_polygons": "regions",
    "districts_to_edges_from_nodes": "regions",
    "dual_gdf": "graph",
    "dual_graph_from_gdf": "graph",
    "ensure_building_schema_defaults": "schema",
    "explore_city_image": "interactive",
    "find_gateways": "regions",
    "find_unclassified_osm_tokens": "landuse",
    "fix_dead_ends": "network_topology",
    "fix_fake_self_loops": "network_topology",
    "fix_multilinestrings": "geometry",
    "fix_network_topology": "network_topology",
    "gdfs_from_graph": "graph",
    "multipolygons_to_polygons": "geometry",
    "graph_from_gdf": "graph",
    "identify_regions": "regions",
    "image_of_the_city": "pipeline",
    "landmark_weight_sensitivity": "sensitivity",
    "identify_regions_primal": "regions",
    "isovist_measures": "visibility2d",
    "regions_from_dual_partition": "regions",
    "regions_from_primal_partition": "regions",
    "land_use_from_other_gdf": "landuse",
    "land_use_from_points": "landuse",
    "land_use_from_polygons": "landuse",
    "multigraph_from_gdf": "graph",
    "network_from_lines": "network",
    "network_from_file": "io",
    "buildings_from_file": "io",
    "features_from_osm": "osm",
    "network_from_osm": "osm",
    "buildings_from_osm": "osm",
    "barriers_from_osm": "osm",
    "node_degrees": "graph",
    "plot_city_image": "plotting",
    "plot_gdf": "plotting",
    "plot_grid_gdf_columns": "plotting",
    "plot_grid_gdfs_column": "plotting",
    "polygonise_partitions": "regions",
    "pragmatic_score": "landmarks",
    "rand_cmap": "plotting",
    "reach_centrality": "centrality",
    "remove_disconnected_islands": "network_topology",
    "rescale": "data_utils",
    "score_building_components": "scoring",
    "score_buildings_global": "scoring",
    "score_buildings_local": "scoring",
    "score_cityimage_buildings": "scoring",
    "select_buildings_by_study_area": "buildings",
    "simplify_graph": "network_topology",
    "split_line_at_points": "geometry",
    "straightness_centrality": "centrality",
    "standardize_buildings_gdf": "adapters",
    "standardize_cityimage_inputs": "adapters",
    "standardize_edges_gdf": "adapters",
    "standardize_nodes_gdf": "adapters",
    "structural_score": "landmarks",
    "validate_buildings_gdf": "schema",
    "validate_edges_gdf": "schema",
    "validate_nodes_gdf": "schema",
    "visibility_polygon2d": "visibility2d",
    "visibility_score": "landmarks",
    "weight_nodes": "centrality",
}

# submodules, imported when first reached as ``cityImage.<name>`` (e.g. ``ci.landuse``)
_SUBMODULES = frozenset(
    {
        "adapters",
        "angles",
        "barriers",
        "buildings",
        "centrality",
        "data_utils",
        "geometry",
        "graph",
        "height",
        "interactive",
        "io",
        "landmarks",
        "landuse",
        "network",
        "network_topology",
        "osm",
        "pipeline",
        "plotting",
        "regions",
        "schema",
        "scoring",
        "sensitivity",
        "street_network",
        "visibility2d",
        "visibility3d",
    }
)

__all__ = sorted(["__version__", *_PUBLIC_SYMBOLS])


def __getattr__(name: str) -> Any:
    """Load public symbols lazily from their implementation modules; a submodule on first
    access; a deprecated name (``_deprecation``) with its warning."""
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    module_name = _PUBLIC_SYMBOLS.get(name)
    if module_name is None:
        if name.startswith("_"):
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        return import_module("._deprecation", __name__).top_level(name)

    module = import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return a stable directory including lazily available public symbols."""
    return sorted(set(globals()) | set(_PUBLIC_SYMBOLS))
