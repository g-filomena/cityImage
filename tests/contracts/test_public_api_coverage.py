"""Every public symbol of cityImage is checked by the contracts, or says why not.

A symbol of ``cityImage._PUBLIC_SYMBOLS`` passes when it is:

- used by a contract (``ci.<name>``, imported from ``cityImage``, or named in a string, as the
  matrices of the centrality and barrier contracts do);
- a constant (data, not behaviour);
- in ``THROUGH``: a helper that a public function with contracts calls, so its contracts run it
  (measured with coverage on 17 December 2026; ``compute_3d_sight_lines`` needs dask, so its
  helpers run on gdsl1);
- in ``EXEMPT``, with the reason.

A new public function therefore needs a contract, or an entry here, before the suite passes.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import cityImage

CONTRACTS = pathlib.Path(__file__).parent
PACKAGE = pathlib.Path(cityImage.__file__).parent

# helper -> the public function, with contracts, that runs it
THROUGH = {
    "reach_centrality": "calculate_centrality",
    "straightness_centrality": "calculate_centrality",
    "consolidate_edges": "consolidate_nodes",
    "district_to_nodes_from_polygons": "image_of_the_city",
    "regions_from_dual_partition": "identify_regions",
    "regions_from_primal_partition": "identify_regions_primal",
    "reset_index_graph_gdfs": "network_from_osm",
    "features_from_osm": "buildings_from_osm",
    "ensure_building_schema_defaults": "standardize_buildings_gdf",
    "require_geometry": "validate_nodes_gdf",
    "require_land_use_lists": "validate_buildings_gdf",
    "SchemaReport": "validate_nodes_gdf",
    "apply_resolution_rules": "derive_land_uses_raw_fromOSM",
    "drop_redundant_group_label": "derive_land_uses_raw_fromOSM",
    "assert_all_polygons": "structural_score",
    "LandmarkScoringConfig": "image_of_the_city",
    "score_cityimage_buildings": "image_of_the_city",
    "score_building_components": "image_of_the_city",
    "score_buildings_global": "landmark_weight_sensitivity",
    "validate_score_weights": "score_buildings_local",
    "merge_gpkg_chunks_to_gdf": "compute_3d_sight_lines",
    "obstructions_2d": "compute_3d_sight_lines",
    "Plot": "plot_gdf",
    "MultiPlot": "plot_grid_gdfs_column",
}

EXEMPT = {
    "Settings": "kept only for code that read Settings.lineA/lineB; nothing in cityImage uses it",
    "columnError": "an exception class, no behaviour of its own",
    "nameError": "an exception class, no behaviour of its own",
}


def _names_used_by_contracts() -> set[str]:
    public = set(cityImage._PUBLIC_SYMBOLS)
    used: set[str] = set()
    for path in CONTRACTS.glob("test_*.py"):
        if path.name == pathlib.Path(__file__).name:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in public:
                used.add(node.attr)
            elif isinstance(node, ast.Constant) and node.value in public:
                used.add(node.value)
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("cityImage"):
                used.update(alias.name for alias in node.names)
    return used


def _is_constant(name: str) -> bool:
    obj = getattr(cityImage, name)
    return not (inspect.isfunction(obj) or inspect.isclass(obj) or callable(obj))


def _called_in_package(name: str) -> bool:
    """Whether the package refers to ``name`` anywhere but its own definition."""
    for path in PACKAGE.rglob("*.py"):
        if path.name == "__init__.py" and path.parent == PACKAGE:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name) and node.id == name:
                return True
            if isinstance(node, ast.Attribute) and node.attr == name:
                return True
    return False


def test_every_public_symbol_has_a_contract_or_a_reason():
    used = _names_used_by_contracts()
    unchecked = sorted(
        name
        for name in cityImage._PUBLIC_SYMBOLS
        if name not in used
        and not _is_constant(name)
        and name not in THROUGH
        and name not in EXEMPT
    )
    assert not unchecked, f"public symbols without a contract or a reason: {unchecked}"


def test_the_lists_name_public_symbols_only():
    public = set(cityImage._PUBLIC_SYMBOLS)
    assert set(THROUGH) <= public, sorted(set(THROUGH) - public)
    assert set(EXEMPT) <= public, sorted(set(EXEMPT) - public)
    assert not set(THROUGH) & set(EXEMPT)


def test_a_helper_runs_through_a_public_function_with_contracts():
    used = _names_used_by_contracts()
    for helper, via in THROUGH.items():
        assert via in used, f"{via} (for {helper}) has no contract"
        assert _called_in_package(helper), f"nothing in cityImage calls {helper}"


def test_a_helper_with_its_own_contract_leaves_the_list():
    used = _names_used_by_contracts()
    stale = sorted(name for name in THROUGH if name in used)
    assert not stale, f"these have contracts of their own now: {stale}"
