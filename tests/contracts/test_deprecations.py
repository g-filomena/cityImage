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
    parks, roads = _parks_and_a_road()
    return {
        "barriers_from_osm parks_min_area": (
            lambda: _kinds_and_lengths(_downloaded_barriers(parks_min_area=1000)),
            lambda: _kinds_and_lengths(_downloaded_barriers(separately=True)),
        ),
        "barriers_from_osm_features parks_gdf": (
            lambda: _kinds_and_lengths(ci.barriers_from_osm_features(parks_gdf=parks)),
            lambda: _kinds_and_lengths(ci.barriers._park_barriers_from_osm_features(parks)),
        ),
        "barriers_from_osm_features parks_min_area": (
            lambda: _kinds_and_lengths(
                ci.barriers_from_osm_features(roads_gdf=roads, parks_min_area=1000)
            ),
            lambda: _kinds_and_lengths(ci.barriers_from_osm_features(roads_gdf=roads)),
        ),
        "CityImageConfig parks_min_area": (
            lambda: ci.CityImageConfig(parks_min_area=1000),
            lambda: ci.CityImageConfig(parks_min_area=1000),
        ),
        "plot_city_image gateways": (
            lambda: ci.plot_city_image(empty, gateways=True),
            lambda: ci.plot_city_image(empty),
        ),
        "pragmatic_score default_land_use": (
            lambda: ci.pragmatic_score(buildings, default_land_use="residential"),
            lambda: ci.pragmatic_score(filled),
        ),
        "score_building_components pragmatic_default_land_use": (
            lambda: ci.scoring._score_building_components(
                buildings, pragmatic_default_land_use="residential", **components
            ),
            lambda: ci.scoring._score_building_components(filled, **components),
        ),
        "LandmarkScoringConfig pragmatic_default_land_use": (
            lambda: ci.LandmarkScoringConfig(pragmatic_default_land_use="residential"),
            lambda: ci.LandmarkScoringConfig(pragmatic_default_land_use="residential"),
        ),
        "CityImageConfig district_excluded_highways": (
            lambda: ci.CityImageConfig(district_excluded_highways=("motorway",)),
            lambda: ci.CityImageConfig(district_excluded_highways=("motorway",)),
        ),
        "CityImageConfig district_place": (
            lambda: ci.CityImageConfig(district_place="Boston"),
            lambda: ci.CityImageConfig(district_place="Boston"),
        ),
        "CityImageConfig district_download_method": (
            lambda: ci.CityImageConfig(district_download_method="polygon"),
            lambda: ci.CityImageConfig(district_download_method="polygon"),
        ),
        "CityImageConfig district_distance": (
            lambda: ci.CityImageConfig(district_distance=8000),
            lambda: ci.CityImageConfig(district_distance=8000),
        ),
        **{
            f"compute_3d_sight_lines {name}": (
                lambda name=name, value=value: _sight_lines(**{name: value}),
                _sight_lines,
            )
            for name, value in (
                ("edges_gdf", _sight_line_scene()[2]),
                ("city_name", "old"),
                ("sight_lines_chunk_size", 500000),
                ("consolidate", False),
                ("consolidate_tolerance", 0.0),
            )
        },
    }


def _parks_and_a_road():
    """Two parks, one under the default 100 000 m² that the park barriers keep, and a motorway."""
    import geopandas as gpd
    from shapely.geometry import LineString, box

    parks = gpd.GeoDataFrame(
        {"leisure": ["park", "park"]},
        geometry=[box(0, 0, 500, 500), box(1000, 0, 1100, 100)],
        crs="EPSG:32632",
    )
    roads = gpd.GeoDataFrame(
        {"highway": ["motorway"]}, geometry=[LineString([(0, -100), (2000, -100)])], crs=parks.crs
    )
    return parks, roads


def _kinds_and_lengths(barriers):
    """What a barrier layer holds: each barrier's type and length."""
    import pandas as pd

    return pd.DataFrame(
        {"barrier_type": barriers["barrier_type"].to_numpy(), "length": barriers.length.round(6)}
    ).reset_index(drop=True)


def _downloaded_barriers(separately=False, **kwargs):
    """``barriers_from_osm`` over a fake OSMnx answering the features of ``test_osm_mocked``
    (a park among them); with ``separately``, the same features given one kind at a time, the
    parks included, to ``barriers_from_osm_features``."""
    from unittest import mock

    import cityImage.osm as osm
    from tests import test_osm_mocked as mocked

    features = mocked._osm_barrier_features()
    if separately:
        by_kind = {
            **osm.barrier_osm_feature_tags(),
            "parks_gdf": {"leisure": sorted(ci.barriers.PARK_LEISURE_VALUES)},
        }
        return ci.barriers.barriers_from_osm_features(
            **{name: mocked._as_osmnx_returns(features, tags) for name, tags in by_kind.items()},
            crs=mocked.UTM,
            parks_min_area=1000,
            area=mocked.PLACE,
        )
    fake = mocked._fake_ox(lambda tags: mocked._as_osmnx_returns(features, tags))
    with mock.patch.object(osm, "ox", fake):
        return osm.barriers_from_osm("Place", crs=mocked.UTM, **kwargs)


def _sight_line_scene():
    """Two buildings and four observers with elevations, and the streets between them."""
    import geopandas as gpd
    from shapely.geometry import LineString, Point, box

    crs = "EPSG:32632"
    buildings = gpd.GeoDataFrame(
        {"buildingID": [1, 2], "height": [20.0, 30.0], "base": [0.0, 1.0]},
        geometry=[box(0, 0, 20, 20), box(400, 0, 420, 30)],
        crs=crs,
    )
    points = [Point(-300, 10), Point(200, -50), Point(700, 10), Point(200, 300)]
    nodes = gpd.GeoDataFrame(
        {"nodeID": range(4), "x": [p.x for p in points], "y": [p.y for p in points], "z": 0.5},
        geometry=points,
        crs=crs,
    )
    edges = gpd.GeoDataFrame(
        {"edgeID": [0], "u": [0], "v": [2]},
        geometry=[LineString([(-300, 10), (700, 10)])],
        crs=crs,
    )
    return nodes, buildings, edges


def _sight_lines(**kwargs):
    pytest.importorskip("dask")
    nodes, buildings, _ = _sight_line_scene()
    lines = ci.compute_3d_sight_lines(
        nodes, buildings, buildings, num_workers=1, min_observer_target_distance=100, **kwargs
    )
    return lines.sort_values(["buildingID", "nodeID"]).reset_index(drop=True)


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
        if "prag" in out.columns:
            assert out["prag"].tolist() == expected["prag"].tolist()
        else:
            _same_answer(out, expected)


def _moved_out_calls():
    """For each ``MOVED_OUT`` and ``DEPRECATED_FUNCTIONS`` function: a call of it and the same
    call of its private body."""
    import geopandas as gpd
    from shapely.geometry import LineString, box

    from tests.contracts import catalogue as cat

    nodes, edges = cat.network_in("grid", "id_index")
    middle = float(nodes.geometry.x.median())
    x0, y0, x1, y1 = nodes.total_bounds
    polygons = gpd.GeoDataFrame(
        {"district": [0, 1]},
        geometry=[box(x0 - 1, y0 - 1, middle, y1 + 1), box(middle, y0 - 1, x1 + 1, y1 + 1)],
        crs=nodes.crs,
    )
    regions, barriers_module = ci.regions, ci.barriers
    assigned = regions._districts_to_nodes_from_polygons(nodes, polygons, "district")
    dual = ci.dual_graph_from_gdf(*ci.dual_gdf(nodes, edges, nodes.crs))
    partitioned = ci.identify_regions_dual(dual, edges)
    edge_districts = partitioned.rename(columns={"p_topo": "district"})
    partition = {n: d % 3 for n, d in zip(dual.nodes, range(len(dual)), strict=True)}
    node_partition = {n: n % 3 for n in nodes["nodeID"]}
    barriers = gpd.GeoDataFrame(
        {"barrierID": [0, 1, 2], "barrier_type": ["water", "road", "park"]},
        geometry=[
            LineString([(middle + 1.0, y0 - 5), (middle + 1.0, y1 + 5)]),
            LineString([(x0 - 5, y0 + 1.0), (x1 + 5, y0 + 1.0)]),
            box(x0 + 1.0, y0 + 1.0, middle - 1.0, y1 - 1.0).exterior,
        ],
        crs=nodes.crs,
    )
    first = edges.index[0]
    parks, _ = _parks_and_a_road()
    return {
        "along_water": (
            lambda: ci.along_water(edges, barriers),
            lambda: barriers_module._along_water(edges, barriers),
        ),
        "along_within_parks": (
            lambda: ci.along_within_parks(edges, barriers),
            lambda: barriers_module._along_within_parks(edges, barriers),
        ),
        "barriers_along": (
            lambda: ci.barriers_along(first, edges, barriers),
            lambda: barriers_module._barriers_along_one(first, edges, barriers),
        ),
        "barriers_along_edges": (
            lambda: ci.barriers_along_edges(edges, barriers),
            lambda: barriers_module._barriers_along_edges(edges, barriers),
        ),
        "assign_structuring_barriers": (
            lambda: ci.assign_structuring_barriers(edges, barriers),
            lambda: barriers_module._assign_structuring_barriers(edges, barriers),
        ),
        "districts_to_nodes_from_polygons": (
            lambda: ci.districts_to_nodes_from_polygons(nodes, polygons, "district"),
            lambda: regions._districts_to_nodes_from_polygons(nodes, polygons, "district"),
        ),
        "districts_to_edges_from_nodes": (
            lambda: ci.districts_to_edges_from_nodes(assigned, edges, "district"),
            lambda: regions._districts_to_edges_from_nodes(assigned, edges, "district"),
        ),
        "districts_to_nodes_from_edges": (
            lambda: ci.districts_to_nodes_from_edges(nodes, edge_districts, "district"),
            lambda: regions._districts_to_nodes_from_edges(nodes, edge_districts, "district"),
        ),
        "regions_from_dual_partition": (
            lambda: ci.regions_from_dual_partition(partition, dual, edges),
            lambda: regions._regions_from_dual_partition(partition, dual, edges),
        ),
        "regions_from_primal_partition": (
            lambda: ci.regions_from_primal_partition(node_partition, nodes),
            lambda: regions._regions_from_primal_partition(node_partition, nodes),
        ),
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
        "park_barriers_from_osm_features": (
            lambda: ci.park_barriers_from_osm_features(parks),
            lambda: barriers_module._park_barriers_from_osm_features(parks),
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

    call, private = _moved_out_calls()[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1 and future[0].filename == __file__, [str(w.message) for w in caught]
    assert f"cityImage.{name}" in str(future[0].message)
    if name in _deprecation.MOVED_OUT:
        assert "PedSimCity" in str(future[0].message)
    _same_answer(out, private())


def _same_answer(out, expected):
    import pandas as pd

    if isinstance(out, pd.DataFrame):
        pd.testing.assert_frame_equal(out, expected)
    elif isinstance(out, pd.Series):
        pd.testing.assert_series_equal(out, expected)
    else:
        assert out == expected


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
