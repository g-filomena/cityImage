"""Every CRS cityImage works in measures in metres.

A function whose ``crs`` chooses the CRS to work in (``WORKING``) takes ``None``, for the local
UTM zone, or a projected CRS in metres; it refuses any other (degrees, feet, world Mercator) with
a ValueError before it reads or downloads anything. ``LABEL`` lists the functions whose ``crs``
only names, or checks, the CRS of frames they are given. Every public function with a ``crs``
parameter is in one of the two, so a new one has to be classified here. The CRS a ``WORKING``
function accepts is the one its frames come out in. ``validate_nodes_gdf``, ``validate_edges_gdf``
and ``validate_buildings_gdf`` warn, at the caller's line, for a frame in a CRS not in metres.
"""

from __future__ import annotations

import inspect
import pkgutil
from importlib import import_module

import geopandas as gpd
import osmnx as ox
import pytest
from pyproj import CRS
from shapely.geometry import LineString

import cityImage


def _public_functions():
    """Every public function of cityImage's public modules, by name."""
    functions = {}
    for info in pkgutil.walk_packages(cityImage.__path__, "cityImage."):
        if any(part.startswith("_") for part in info.name.split(".")[1:]):
            continue
        module = import_module(info.name)
        for name, obj in vars(module).items():
            if not name.startswith("_") and inspect.isfunction(obj) and obj.__module__ == info.name:
                functions[name] = obj
    return functions


PUBLIC = _public_functions()

WORKING = {
    "features_from_osm",
    "network_from_osm",
    "buildings_from_osm",
    "barriers_from_osm",
    "barriers_from_osm_features",
    "road_barriers_from_osm_features",
    "water_barriers_from_osm_features",
    "railway_barriers_from_osm_features",
    "network_from_file",
    "buildings_from_file",
    "network_from_lines",
    "image_of_the_city",
}
LABEL = {"dual_gdf", "gdfs_from_graph", "assign_building_heights_from_other_gdf"}

# degrees, feet, Web Mercator, Mercator
REFUSED = ["EPSG:4326", "EPSG:2249", "EPSG:3857", "EPSG:3395"]
# UTM, British National Grid, Swiss LV95 (oblique Mercator), LAEA Europe, a compound CRS
ACCEPTED = ["EPSG:32632", 32632, "EPSG:27700", "EPSG:2056", "EPSG:3035", "EPSG:7415"]


def _function(name):
    return PUBLIC[name]


def _takes_crs(obj) -> bool:
    return inspect.isfunction(obj) and "crs" in inspect.signature(obj).parameters


def test_every_crs_parameter_is_classified():
    with_crs = {name for name in PUBLIC if _takes_crs(_function(name))}
    assert with_crs == WORKING | LABEL


@pytest.mark.parametrize("crs", ACCEPTED, ids=str)
def test_a_crs_in_metres_is_the_crs_of_the_network(crs):
    # Two 100 m streets in Zurich, inside every accepted CRS's area or close to it.
    lines = gpd.GeoDataFrame(
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(100, 0), (100, 100)])],
        crs="EPSG:2056",
    ).translate(2683000, 1248000)
    nodes, edges = cityImage.network_from_lines(gpd.GeoDataFrame(geometry=lines), crs)
    assert nodes.crs == CRS.from_user_input(crs) and edges.crs == nodes.crs
    assert edges["length"].to_numpy() == pytest.approx([100, 100], rel=0.03)


@pytest.mark.parametrize("crs", REFUSED, ids=str)
@pytest.mark.parametrize("name", sorted(WORKING))
def test_a_crs_not_in_metres_is_refused_before_anything_is_read(name, crs, monkeypatch):
    def no_download(*args, **kwargs):
        raise AssertionError("downloaded before the CRS was checked")

    for method in ("features_from_place", "features_from_address", "features_from_point"):
        monkeypatch.setattr(ox, method, no_download)
    for method in ("graph_from_place", "graph_from_address", "graph_from_point"):
        monkeypatch.setattr(ox, method, no_download)
    function = _function(name)
    required = [
        parameter
        for parameter in inspect.signature(function).parameters.values()
        if parameter.default is parameter.empty
        and parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        and parameter.name != "crs"
    ]
    with pytest.raises(ValueError, match="projected CRS in metres"):
        function(*[None] * len(required), crs=crs)


def _frames(crs):
    from tests.contracts import catalogue as cat

    nodes, edges = cat.network_in("crescent", "id_index")
    buildings = gpd.GeoDataFrame({"buildingID": [1]}, geometry=[nodes.geometry.iloc[0].buffer(5)])
    return {
        "nodes_gdf": nodes.set_crs(crs, allow_override=True),
        "edges_gdf": edges.set_crs(crs, allow_override=True),
        "buildings_gdf": buildings.set_crs(crs),
    }


@pytest.mark.parametrize("crs", REFUSED + ACCEPTED[:1], ids=str)
@pytest.mark.parametrize("frame", ["nodes_gdf", "edges_gdf", "buildings_gdf"])
def test_validating_a_frame_warns_when_its_crs_is_not_in_metres(frame, crs):
    import warnings

    validate = getattr(cityImage, f"validate_{frame}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate(_frames(crs)[frame])
    mine = [w for w in caught if "does not measure in metres" in str(w.message)]
    assert len(mine) == (crs in REFUSED)
    assert all(w.filename == __file__ for w in mine)
