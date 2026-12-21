"""Contracts of the names deprecated in 3.2 (``cityImage._deprecation``).

For every entry of the table:

- the old name, at the top level and in its module, gives the very object of the new name, with
  a ``FutureWarning`` that names both and the version that removes it, raised at the caller's line;
- the new name is public and the old one is not listed as public;
- the new name is quiet;
- a private name says, in its warning, why it goes;
- a name that left the top level warns there only, and stays public and quiet in its module;
- a replaced function warns when called, at the caller's line, and scores as its replacement
  does with the same weights;
- a deprecated argument (no new name) warns once, at the caller's line, and still does what it
  did.

A submodule is reached from the package (``ci.landuse``) without importing it first.
"""

from __future__ import annotations

import warnings
from importlib import import_module

import pytest

import cityImage as ci
from cityImage import _deprecation

RENAMED = sorted(_deprecation.RENAMED.items())
PRIVATE = sorted(_deprecation.PRIVATE.items())
MOVED = sorted(_deprecation.MOVED.items())


def _deprecated_access(owner, name):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = getattr(owner, name)
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1, f"{name}: {[str(w.message) for w in caught]}"
    assert future[0].filename == __file__, f"{name}: warned at {future[0].filename}"
    return value, str(future[0].message)


def _quiet_access(owner, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return getattr(owner, name)


@pytest.mark.parametrize(("old", "target"), RENAMED, ids=[old for old, _ in RENAMED])
def test_a_renamed_name_gives_the_new_object_with_a_warning(old, target):
    module_name, new = target
    module = import_module(f"cityImage.{module_name}")
    obj = _quiet_access(module, new)

    value, message = _deprecated_access(ci, old)
    assert value is obj
    assert f"cityImage.{old}" in message and f"cityImage.{new}" in message
    assert _deprecation.REMOVED_IN in message

    value, message = _deprecated_access(module, old)
    assert value is obj
    assert new in message

    assert new in ci._PUBLIC_SYMBOLS and old not in ci._PUBLIC_SYMBOLS
    assert _quiet_access(ci, new) is obj


@pytest.mark.parametrize(("old", "target"), PRIVATE, ids=[old for old, _ in PRIVATE])
def test_a_private_name_gives_the_object_with_a_warning_saying_why(old, target):
    module_name, private, why = target
    assert private.startswith("_")
    module = import_module(f"cityImage.{module_name}")
    obj = getattr(module, private)
    for owner, where in ((ci, "cityImage"), (module, f"cityImage.{module_name}")):
        value, message = _deprecated_access(owner, old)
        assert value is obj
        assert f"{where}.{old}" in message and why in message
        assert _deprecation.REMOVED_IN in message
    assert old not in ci._PUBLIC_SYMBOLS


@pytest.mark.parametrize(("name", "module_name"), MOVED, ids=[name for name, _ in MOVED])
def test_a_moved_name_warns_at_the_top_level_only(name, module_name):
    module = import_module(f"cityImage.{module_name}")
    obj = _quiet_access(module, name)
    value, message = _deprecated_access(ci, name)
    assert value is obj
    assert f"cityImage.{name}" in message and f"cityImage.{module_name}.{name}" in message
    assert _deprecation.REMOVED_IN in message
    assert name not in ci._PUBLIC_SYMBOLS


def _scored_buildings():
    from tests.contracts.test_landmark_contracts import _scored

    return _scored()


def _replaced_calls():
    """For each ``REPLACED`` name: a call of the old function (given it) and the same call of its
    replacement."""
    from tests.contracts import catalogue as cat

    buildings = _scored_buildings()
    scoring = ci.scoring
    g_index, g_component = (
        scoring.DEFAULT_GLOBAL_INDEX_WEIGHTS,
        scoring.DEFAULT_GLOBAL_COMPONENT_WEIGHTS,
    )
    l_index, l_component = (
        scoring.DEFAULT_LOCAL_INDEX_WEIGHTS,
        scoring.DEFAULT_LOCAL_COMPONENT_WEIGHTS,
    )
    nodes, edges = cat.network_in("crescent", "id_index")  # parallel streets
    return {
        "compute_global_scores": (
            lambda old: old(buildings, g_index, g_component),
            lambda: ci.score_buildings_global(
                buildings, index_weights=g_index, component_weights=g_component
            ),
        ),
        "compute_local_scores": (
            lambda old: old(buildings, l_index, l_component, 120),
            lambda: ci.score_buildings_local(
                buildings,
                index_weights=l_index,
                component_weights=l_component,
                rescaling_radius=120,
            ),
        ),
        "multiGraph_fromGDF": (
            lambda old: old(nodes, edges),
            lambda: ci.graph_from_gdf(nodes, edges, multi=True),
        ),
    }


def test_every_replaced_name_has_a_call():
    assert set(_replaced_calls()) == set(_deprecation.REPLACED)


@pytest.mark.parametrize("old", sorted(_deprecation.REPLACED))
def test_a_replaced_function_warns_and_answers_as_its_replacement(old):
    import networkx as nx
    import pandas as pd

    module, new = _deprecation.REPLACED[old]
    deprecated = _quiet_access(ci, old)
    assert deprecated is getattr(import_module(f"cityImage.{module}"), old)
    assert old not in ci._PUBLIC_SYMBOLS and new in ci._PUBLIC_SYMBOLS
    call_old, call_new = _replaced_calls()[old]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call_old(deprecated)
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1 and future[0].filename == __file__
    assert f"cityImage.{new}" in str(future[0].message)
    expected = call_new()
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(out, expected)
    else:
        assert nx.utils.graphs_equal(out, expected)


def _renamed_parameter_calls():
    from tests.contracts import catalogue as cat

    def network():
        return cat.network_in("mapped_twice", "id_index")

    return {
        "clean_network": lambda **kw: ci.clean_network(*network(), **kw),
        "clean_same_vertices_edges": lambda **kw: ci.clean_same_vertices_edges(*network(), **kw),
        "StreetNetwork.is_clean": lambda **kw: ci.StreetNetwork(*network()).is_clean(**kw),
        "StreetNetwork.clean_problems": lambda **kw: ci.StreetNetwork(*network()).clean_problems(
            **kw
        ),
    }


def _same(a, b):
    import pandas as pd

    if isinstance(a, tuple):
        for x, y in zip(a, b, strict=True):
            pd.testing.assert_frame_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("call", list(_renamed_parameter_calls()))
@pytest.mark.parametrize(("old", "new"), sorted(_deprecation.RENAMED_PARAMETERS.items()))
def test_a_renamed_argument_warns_at_the_callers_line_and_answers_as_the_new_one(call, old, new):
    function = _renamed_parameter_calls()[call]
    if call == "clean_same_vertices_edges" and old == "same_vertexes_edges":
        pytest.skip("not an argument of this function")
    value = 3.0 if "tolerance" in old else True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = function(**{old: value})
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1 and future[0].filename == __file__, [str(w.message) for w in caught]
    assert repr(old) in str(future[0].message) and repr(new) in str(future[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _same(out, function(**{new: value}))
    with pytest.raises(TypeError, match=new):
        function(**{old: value, new: value})


def _deprecated_argument_calls():
    """For each ``DEPRECATED_ARGUMENTS`` entry, a call with the argument, and what it still does:
    the buildings without a land use read as ``default_land_use``."""
    import geopandas as gpd
    from shapely.geometry import box

    buildings = gpd.GeoDataFrame(
        {
            "buildingID": [0, 1, 2],
            "land_uses": [["commercial"], [], ["residential"]],
            "land_uses_overlap": [[1.0], [], [1.0]],
        },
        geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)],
        crs="EPSG:32632",
    )
    filled = buildings.assign(land_uses=[["commercial"], ["residential"], ["residential"]])
    filled = filled.assign(land_uses_overlap=[[1.0], [1.0], [1.0]])
    components = {"compute_visibility": False, "compute_cultural": False}
    from cityImage.pipeline import CityImage, CityImageConfig

    empty = CityImage(None, None, None, None, None, config=CityImageConfig(), metadata={})
    return {
        "plot_city_image gateways": (
            lambda: ci.plot_city_image(empty, gateways=True),
            lambda: ci.plot_city_image(empty),
        ),
        "pragmatic_score default_land_use": (
            lambda: ci.pragmatic_score(buildings, default_land_use="residential"),
            lambda: ci.pragmatic_score(filled),
        ),
        "score_building_components pragmatic_default_land_use": (
            lambda: ci.score_building_components(
                buildings, pragmatic_default_land_use="residential", **components
            ),
            lambda: ci.score_building_components(filled, **components),
        ),
        "LandmarkScoringConfig pragmatic_default_land_use": (
            lambda: ci.LandmarkScoringConfig(pragmatic_default_land_use="residential"),
            lambda: ci.LandmarkScoringConfig(pragmatic_default_land_use="residential"),
        ),
        "CityImageConfig district_network": (
            lambda: ci.CityImageConfig(district_network="same"),
            lambda: ci.CityImageConfig(district_network="same"),
        ),
        "CityImageConfig district_excluded_highways": (
            lambda: ci.CityImageConfig(district_excluded_highways=("motorway",)),
            lambda: ci.CityImageConfig(district_excluded_highways=("motorway",)),
        ),
    }


@pytest.mark.parametrize("entry", sorted(_deprecation.DEPRECATED_ARGUMENTS))
def test_a_deprecated_argument_warns_at_the_callers_line_and_still_works(entry):
    deprecated, same = _deprecated_argument_calls()[entry]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = deprecated()
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1 and future[0].filename == __file__, [str(w.message) for w in caught]
    where, name = entry.split()
    assert repr(name) in str(future[0].message) and where in str(future[0].message)
    if hasattr(out, "columns"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            expected = same()
        assert out["prag"].tolist() == expected["prag"].tolist()


def _moved_out_calls():
    """For each ``MOVED_OUT`` and ``DEPRECATED_FUNCTIONS`` function: a call of it and the same
    call of its private body."""
    import geopandas as gpd
    from shapely.geometry import box

    from tests.contracts import catalogue as cat

    nodes, edges = cat.network_in("grid", "id_index")
    middle = float(nodes.geometry.x.median())
    x0, y0, x1, y1 = nodes.total_bounds
    polygons = gpd.GeoDataFrame(
        {"district": [0, 1]},
        geometry=[box(x0 - 1, y0 - 1, middle, y1 + 1), box(middle, y0 - 1, x1 + 1, y1 + 1)],
        crs=nodes.crs,
    )
    regions = ci.regions
    assigned = ci.districts_to_nodes_from_polygons(nodes, polygons, "district")
    partitioned = ci.identify_regions(
        ci.dual_graph_from_gdf(*ci.dual_gdf(nodes, edges, nodes.crs)), edges
    )
    return {
        "polygonise_partitions": (
            lambda: ci.polygonise_partitions(partitioned, "p_topo", blocks=True),
            lambda: regions._polygonise_partitions(partitioned, "p_topo", blocks=True),
        ),
        "amend_nodes_membership": (
            lambda: ci.amend_nodes_membership(assigned, edges, "district", 2),
            lambda: regions._amend_nodes_membership(assigned, edges, "district", 2),
        ),
        "find_gateways": (
            lambda: ci.find_gateways(assigned, edges, "district"),
            lambda: regions._find_gateways(assigned, edges, "district"),
        ),
    }


def test_every_moved_out_or_deprecated_function_has_a_call():
    assert set(_moved_out_calls()) == set(_deprecation.MOVED_OUT) | set(
        _deprecation.DEPRECATED_FUNCTIONS
    )


@pytest.mark.parametrize(
    "name", sorted(_deprecation.MOVED_OUT) + sorted(_deprecation.DEPRECATED_FUNCTIONS)
)
def test_a_function_that_moved_out_or_goes_warns_and_answers_as_before(name):
    import pandas as pd

    call, private = _moved_out_calls()[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1 and future[0].filename == __file__, [str(w.message) for w in caught]
    assert f"cityImage.{name}" in str(future[0].message)
    if name in _deprecation.MOVED_OUT:
        assert "PedSimCity" in str(future[0].message)
    pd.testing.assert_frame_equal(out, private())


def test_a_deprecated_name_is_in_one_table_only():
    tables = (
        set(_deprecation.RENAMED),
        set(_deprecation.PRIVATE),
        set(_deprecation.MOVED),
        set(_deprecation.REPLACED),
        set(_deprecation.MOVED_OUT),
        set(_deprecation.DEPRECATED_FUNCTIONS),
    )
    assert sum(len(t) for t in tables) == len(set().union(*tables))


def test_every_submodule_is_reached_from_the_package():
    for name in ci._SUBMODULES:
        assert getattr(ci, name) is import_module(f"cityImage.{name}")


def test_an_unknown_name_is_still_an_attribute_error():
    with pytest.raises(AttributeError):
        ci.no_such_name  # noqa: B018
    with pytest.raises(AttributeError):
        import_module("cityImage.graph").no_such_name  # noqa: B018
