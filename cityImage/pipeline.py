"""One call from a place, or from your own layers, to the five elements of the Image of the City.

``image_of_the_city`` follows Filomena, Verstegen & Manley (2019), *A computational approach to
'The Image of the City'*, Cities 89, 14-25, with the steps of the example notebooks; each step is an
existing cityImage function, so the pipeline adds no method of its own:

- **nodes**: betweenness centrality of the street nodes (``Bc``), on the primal graph weighted by
  length (``network_from_osm``, ``clean_network``, ``calculate_centrality``);
- **paths**: angular betweenness of the streets (``Ab``): betweenness of the dual graph, whose
  links are weighted by the angle between two streets;
- **districts**: modularity partitions of the dual graph of the drive network of the city the
  study area belongs to (``district_place``), or of the study area and a margin, without its
  motorways, weighted by angle (``identify_regions``), drawn from the streets' centroids over
  the study area, which they tile (``district_polygons``), and on the street nodes, each with
  the district it lies in;
- **edges**: the barriers (``barriers_from_osm``), and the streets crossing them
  (``assign_structuring_barriers``);
- **landmarks**: the global landmark score of the buildings (``score_cityimage_buildings``).

Every layer keeps all its features with their scores. As in the paper, the scores of nodes, paths
and landmarks are rescaled to 0-1 over the study area and ranked in Lynch's ranges (``lynch_bins``:
0.125, 0.25, 0.5, 0.75): ``lynch_class`` is 1 for the strongest elements (over 0.75), then 2,
3 and 4 (0.125 to 0.25), and 0 below the lowest range, so that ``lynch_class.isin([1, 2])`` keeps
only the strongest elements. Districts and edges are not ranked.
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ._deprecation import warn_deprecated_argument
from .barriers import _park_areas, _structuring_barriers, assign_structuring_barriers
from .buildings import known_heights
from .centrality import calculate_centrality
from .data_utils import _is_missing_scalar, rescale
from .geometry import _metric_crs, _working_crs
from .graph import dual_gdf, dual_graph_from_gdf, graph_from_gdf
from .network_topology import clean_network
from .regions import (
    INVALID_DISTRICT,
    _as_multipolygon,
    district_polygons,
    districts_to_nodes_from_polygons,
    identify_regions,
)
from .schema import (
    EDGE_ID,
    NODE_ID,
    validate_buildings_gdf,
    validate_edges_gdf,
    validate_nodes_gdf,
)
from .scoring import LandmarkScoringConfig, score_cityimage_buildings

logger = logging.getLogger(__name__)

ELEMENTS = ("paths", "nodes", "edges", "districts", "landmarks")
# keys of the layer metadata CityImage.to_file stores
_METADATA_KEY = "cityImage_metadata"
_CONFIG_KEY = "cityImage_config"
# Lynch's ranges, the share of interviewees mentioning an element (12.5-25%, 25-50%, 50-75%, over
# 75%), applied to the rescaled scores as in Filomena, Verstegen & Manley (2019).
LYNCH_BINS = (0.125, 0.25, 0.5, 0.75)
# The OSM highway values the districts' network leaves out: motorways are Lynch's edges.
DISTRICT_EXCLUDED_HIGHWAYS: tuple[str, ...] = ("motorway", "motorway_link")


def _default_clean_kwargs() -> dict[str, Any]:
    return {
        "dead_ends": False,
        "remove_islands": True,
        "same_vertices_edges": True,
        "self_loops": True,
    }


def _default_structural_kwargs() -> dict[str, Any]:
    return {"advance_vis_expansion_distance": 300, "neighbours_radius": 150}


@dataclass(frozen=True)
class CityImageConfig:
    """Parameters of ``image_of_the_city``; the defaults follow the 2019 paper and the notebooks.

    Attributes
    ----------
    network_type
        OSMnx network type of the street network the paths and nodes are computed on.
    clean_kwargs
        Keyword arguments of ``clean_network``, for downloaded and given networks alike. Dead
        ends are kept: removing them cascades (a street left without exit is removed in turn),
        which on a small or clipped area removes most of the network. A dead end has low
        betweenness, so it is rarely a path or a node.
    lynch_bins
        Increasing thresholds in (0, 1] on the rescaled scores of nodes, paths and landmarks:
        ``lynch_class`` is 1 for a score reaching the highest, 2 for one reaching only the one
        below, and so on; 0 for a score below the lowest.
    straightness
        Also compute the straightness centrality of the nodes (``Sc``). It holds every
        shortest-path distance in memory: on a large city it is slow and memory-hungry.
    centrality_margin
        Metres added around the study area for the centralities of the nodes and the paths
        (``Bc``, ``Sc``, ``Ab``): computed on the street network of the study area alone, they
        are inflated in its centre and deflated at its edge, since no route crosses it from
        outside. With a margin, the network of the wider area is downloaded and cleaned too, the
        centralities are computed on it, and each node of the study area takes the value of the
        node at its point (within 0.5 m), each path the value of the wider network's street
        covering most of its length; NaN where there is none. The study area's network, and so
        every other element, is unchanged, and the scores are rescaled and ranked over the study
        area only. A distance grows by the margin; a place or a polygon is buffered by it. Needs
        a place to download from. 0 (the default): the study area alone.
    district_network
        Deprecated: the districts always partition the drive network, downloaded from the same
        place (as the paper partitions a wider network for districts); without a place to
        download from, the street network of the paths. Until 4.0, ``"same"`` still partitions
        the street network of the paths, with a ``FutureWarning``.
    district_weight
        Dual-graph weight of the partition: ``"rad"`` (angular change, as in the paper),
        ``"length"`` or ``None`` (topological).
    min_district_size
        Partitions with this many streets or fewer are left out: their area goes to the
        neighbouring districts.
    district_place, district_download_method, district_distance
        The area whose drive network the districts partition, as a query of
        ``network_from_osm``: the city or the metropolitan area the study area belongs to (e.g.
        ``"Greater London"`` for central London). The districts then form on the whole city,
        and are drawn over the study area (the hull of the nodes), which they tile: each point
        is in the district of the nearest street centroid (``district_polygons``). When the
        barriers (downloaded or given) hold a coastline, the sea is not part of the study area. The 2019 paper partitioned the network
        within 8 km of Boston City Hall for paths and nodes within 4 km. Without
        ``district_place``, the study area widened by ``district_margin``.
    district_margin
        Without ``district_place``: metres added around the study area, so that the partition
        does not stop at its edge (about the width of a district); the districts returned are
        still cut to the study area. A distance
        (``distance_from_point``, ``distance_from_address``) grows by it; a place or a polygon
        is buffered by it. ``0`` partitions the study area only.
    district_resolution
        Resolution of the modularity partition (NetworkX's Louvain): below 1 fewer and larger
        districts, above 1 more and smaller. Modularity cannot tell apart communities below a
        size that grows with the network, so a wider district area gives larger districts at
        the same resolution.
    district_excluded_highways
        Deprecated: the network the districts partition always leaves out the motorways
        (``DISTRICT_EXCLUDED_HIGHWAYS``: ``motorway``, ``motorway_link``), Lynch's edges, not
        streets of a district (the 2019 paper leaves them out too). Leaving them out can split
        the network (in Boston, East Boston is reached by the motorway tunnels only): each part
        is then partitioned on its own. ``trunk`` roads are kept, as in many countries they are
        ordinary main streets. Until 4.0, a tuple of ``highway`` values given here is left out
        instead, with a ``FutureWarning``.
    district_barriers
        If True, the streets crossing a structuring barrier (bridges, level crossings: the
        ``sep_barr`` of ``assign_structuring_barriers``) are left out of the network the
        districts partition, so that the streets of a district are not held together across a
        river, a railway or a major road through them (the polygons are not cut along the
        barriers: near one, a district's area may still reach across it). It needs the barriers: they are downloaded (or given) even
        when ``"edges"`` is not requested. When the districts partition a wider area than the
        study area (the drive network, with ``district_place`` or ``district_margin``), the barriers are downloaded over that area, so that they bound
        the districts everywhere; the ``edges`` element keeps only their stretch within the
        study area. Barriers given as ``barriers`` are used as they are, so they should cover
        the district area. Off by default, as in the 2019 paper.
    open_space_districts
        If True, every park of at least ``parks_min_area`` (the parks of the barriers, so
        downloaded or given as for ``district_barriers``) is a district of its own, with
        ``open_space`` True (Boston Common, say), cut out of the other districts; the nodes
        within a park take its district. A park's district is its part within the study area
        (the hull of the nodes), kept when at least ``parks_min_area`` or when nodes are in it.
        Off by default: the parks are then in the district of their nearest streets.
    random_state
        Seed of the modularity partition; ``None`` draws a different partition on each call.
    include_primary_barriers, include_secondary_barriers, parks_min_area
        Passed to ``barriers_from_osm``.
    buildings_min_area
        Buildings smaller than this (m²) are not downloaded (``buildings_from_osm``).
    landmark_scoring
        Weights and radii of the landmark scores; the defaults are those of the paper (Table 1).
    structural_kwargs
        Keyword arguments of ``structural_score``: neighbours within 150 m as in the paper.
        ``workers`` (e.g. 4) computes the 2D advance visibility in that many processes, several
        times faster on thousands of buildings. The processes start with "spawn": in a script,
        run the call under ``if __name__ == "__main__":`` (not needed in a notebook).
    """

    network_type: str = "walk"
    clean_kwargs: Mapping[str, Any] = field(default_factory=_default_clean_kwargs)
    lynch_bins: tuple[float, ...] = LYNCH_BINS
    straightness: bool = False
    centrality_margin: float = 0.0
    district_network: str | None = None  # deprecated
    district_weight: str | None = "rad"
    min_district_size: int = 10
    district_place: Any = None
    district_download_method: str = "OSMplace"
    district_distance: float | None = None
    district_margin: float = 1000.0
    district_resolution: float = 1.0
    district_excluded_highways: tuple[str, ...] | None = None  # deprecated
    district_barriers: bool = False
    open_space_districts: bool = False
    random_state: int | None = 0
    include_primary_barriers: bool = True
    include_secondary_barriers: bool = False
    parks_min_area: float = 100000
    buildings_min_area: float | None = 200
    landmark_scoring: LandmarkScoringConfig = field(default_factory=LandmarkScoringConfig)
    structural_kwargs: Mapping[str, Any] = field(default_factory=_default_structural_kwargs)

    def __post_init__(self) -> None:
        bins = list(self.lynch_bins)
        if not bins or bins != sorted(set(bins)) or not 0 < bins[0] <= bins[-1] <= 1:
            raise ValueError("lynch_bins must be increasing thresholds in (0, 1]")
        if self.district_network not in {None, "drive", "same"}:
            raise ValueError("district_network must be 'drive' or 'same'")
        if not self.district_margin >= 0:
            raise ValueError("district_margin must be 0 or more")
        if not self.centrality_margin >= 0:
            raise ValueError("centrality_margin must be 0 or more")
        if not self.district_resolution > 0:
            raise ValueError("district_resolution must be positive")
        for name in ("district_network", "district_excluded_highways"):
            if getattr(self, name) is not None:
                warn_deprecated_argument("CityImageConfig", name)

    @property
    def _districts_on_drive(self) -> bool:
        """Whether the districts partition the drive network (all but the deprecated
        ``district_network="same"``)."""
        return self.district_network != "same"


@dataclass
class CityImage:
    """The five elements of the Image of the City, with the configuration that produced them.

    ``paths`` are the streets and ``nodes`` the street nodes, all of them, with their centrality
    (``Ab``, ``Bc``), its rescaled value (``Ab_sc``, ``Bc_sc``) and ``lynch_class``; ``edges``
    are the barriers; ``districts`` the district polygons; ``landmarks`` the buildings with their
    scores (``gScore``, ``gScore_sc``) and ``lynch_class``. An element that was not requested, or
    could not be computed, is ``None``.

    ``_district_network`` is not an element: the streets the districts partition (the drive
    network, the paths network or the one given), each with its partition (``district``, missing
    for a street left out: crossing a barrier, or of a partition too small to keep). It is there
    to look at; it is neither written by :meth:`to_file` nor read back.
    """

    paths: gpd.GeoDataFrame | None
    nodes: gpd.GeoDataFrame | None
    edges: gpd.GeoDataFrame | None
    districts: gpd.GeoDataFrame | None
    landmarks: gpd.GeoDataFrame | None
    config: CityImageConfig | None
    metadata: dict[str, Any]
    _district_network: gpd.GeoDataFrame | None = field(default=None, repr=False, compare=False)

    def layers(self) -> dict[str, gpd.GeoDataFrame]:
        """The computed elements, by name."""
        return {
            name: layer
            for name in ELEMENTS
            if (layer := getattr(self, name)) is not None and not layer.empty
        }

    def to_file(self, path: str) -> None:
        """Write every computed element to a GeoPackage, one layer each (``paths``, ...).

        Every column is written. List-like values (e.g. a building's land uses) are written as
        JSON lists (``["retail", null]``), which :meth:`from_file` reads back as lists. A column whose name a GeoPackage would take for another (one
        differing only in case, as OSM's ``fixme`` and ``FIXME``, or ``fid``) is written with a
        suffix, ``_2``, ``_3`` ..., and a warning is logged.

        ``metadata`` is stored with every layer, as JSON, and read back by :meth:`from_file`;
        the configuration is stored as text, for the reader, and not read back.
        """
        stored = {
            _METADATA_KEY: json.dumps(self.metadata, default=str, ensure_ascii=False),
            _CONFIG_KEY: repr(self.config),
        }
        for name, layer in self.layers().items():
            _gpkg_ready(layer).to_file(
                path, layer=name, driver="GPKG", engine="pyogrio", layer_metadata=stored
            )

    @classmethod
    def from_file(cls, path: str) -> CityImage:
        """The image written by :meth:`to_file`: each element from its layer (``None`` where the
        file has none), with its lists back as lists and ``paths`` and ``nodes`` indexed by ID,
        and the ``metadata`` stored with it (empty when there is none). ``config`` is ``None``:
        a configuration cannot always be stored whole (``district_place`` may be a polygon), and
        the text of the one used is in the file's layer metadata, under ``cityImage_config``.
        """
        import pyogrio

        present = set(gpd.list_layers(path)["name"])
        layers: dict[str, gpd.GeoDataFrame | None] = {}
        metadata: dict[str, Any] = {}
        for name in ELEMENTS:
            if name not in present:
                layers[name] = None
                continue
            layer = _from_gpkg(gpd.read_file(path, layer=name))
            index = {"paths": EDGE_ID, "nodes": NODE_ID}.get(name)
            if index in layer.columns:
                layer = layer.set_index(index, drop=False)
                layer.index.name = None
            layers[name] = layer
            stored = pyogrio.read_info(path, layer=name).get("layer_metadata") or {}
            if not metadata and _METADATA_KEY in stored:
                metadata = json.loads(stored[_METADATA_KEY])
        return cls(**layers, config=None, metadata=metadata)

    def plot(self, **kwargs: Any) -> Any:
        """Map the five elements on one figure; needs the ``plot`` extra.

        Keyword arguments go to ``cityImage.plotting.plot_city_image``. Returns the figure.
        """
        from .plotting import plot_city_image

        return plot_city_image(self, **kwargs)

    def explore(self, **kwargs: Any) -> Any:
        """An interactive web map of the five elements, one layer each; needs the
        ``interactive`` extra.

        Keyword arguments go to ``cityImage.interactive.explore_city_image``. Returns the
        ``folium.Map``, shown inline in a notebook; ``.save("map.html")`` writes it to a file.
        """
        from .interactive import explore_city_image

        return explore_city_image(self, **kwargs)


def image_of_the_city(
    place: Any = None,
    *,
    crs: Any = None,
    download_method: str = "OSMplace",
    distance: float | None = None,
    nodes: gpd.GeoDataFrame | None = None,
    edges: gpd.GeoDataFrame | None = None,
    buildings: gpd.GeoDataFrame | None = None,
    barriers: gpd.GeoDataFrame | None = None,
    district_nodes: gpd.GeoDataFrame | None = None,
    district_edges: gpd.GeoDataFrame | None = None,
    elements: Iterable[str] = ELEMENTS,
    config: CityImageConfig | None = None,
) -> CityImage:
    """Compute the computational Image of the City of a place, or of your own layers.

    Parameters
    ----------
    place
        What to download from OpenStreetMap: a place name, an address, a ``(lat, lon)`` point or
        a polygon, as ``download_method`` says (see ``network_from_osm``). Layers given as
        GeoDataFrames are not downloaded.
    crs
        Projected CRS of the result, in metres (degrees, feet and world Mercator projections
        raise a ValueError). ``None`` takes the local UTM zone of the downloaded network, or the
        CRS of ``edges`` (their local UTM zone when it does not measure in metres).
    download_method, distance
        As in ``network_from_osm``.
    nodes, edges
        A street network in cityImage schema (e.g. from ``network_from_file``), instead of
        downloading one. It is cleaned with ``config.clean_kwargs``.
    buildings, barriers
        Buildings and barriers in cityImage schema, instead of downloading them.
    district_nodes, district_edges
        The street network the districts partition, in cityImage schema (e.g. the drive network
        of the city, from ``network_from_osm`` or a file), instead of downloading it as
        ``district_place`` or ``district_margin`` say. It is cleaned with
        ``config.clean_kwargs`` and the motorways (``DISTRICT_EXCLUDED_HIGHWAYS``) are left out,
        as for a downloaded one. Barriers for the districts are then downloaded over its convex
        hull, when not given. Giving the layers once lets several runs (other seeds,
        resolutions or options) skip downloading and cleaning them.
    elements
        The elements to compute, any of ``"paths"``, ``"nodes"``, ``"edges"``, ``"districts"``,
        ``"landmarks"``.
    config
        Parameters of each step; see ``CityImageConfig``.

    Returns
    -------
    CityImage
        The elements, with the configuration and the metadata (place, CRS, cityImage version,
        date) that make the result reproducible.

    Warns
    -----
    UserWarning
        When an element cannot be computed (no buildings, no barriers, no districts) or a part of
        it is left out (no building heights: no visual landmark component).
    """
    crs = _metric_crs(crs)  # before anything is downloaded
    config = config or CityImageConfig()
    requested = _requested_elements(elements)
    if (nodes is None) != (edges is None):
        raise ValueError("nodes and edges must be given together")
    if (district_nodes is None) != (district_edges is None):
        raise ValueError("district_nodes and district_edges must be given together")
    given_districts = district_nodes is not None and district_edges is not None
    if place is None and nodes is None:
        raise ValueError("give a place to download, or nodes and edges")
    wider_centrality = config.centrality_margin > 0 and bool({"nodes", "paths"} & set(requested))
    if wider_centrality and place is None:
        raise ValueError(
            "centrality_margin needs a place to download the wider network from; with nodes and "
            "edges of your own, give the wider network and keep the study area's part"
        )

    from . import __version__

    metadata: dict[str, Any] = {
        "place": place if isinstance(place, str) else (None if place is None else repr(place)),
        "download_method": download_method if place is not None else None,
        "distance": distance,
        "elements": list(requested),
        "cityImage_version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if nodes is None or edges is None:  # both, checked above
        from .osm import network_from_osm

        nodes, edges = network_from_osm(
            place,
            download_method=download_method,
            network_type=config.network_type,
            crs=crs,
            distance=distance,
        )
        metadata["network"] = f"OSM ({config.network_type})"
    else:
        _require_schema(validate_nodes_gdf(nodes), "nodes")
        _require_schema(validate_edges_gdf(edges), "edges")
        # Every step measures in metres: degrees would merge streets 5 degrees apart.
        crs = _working_crs(crs, edges)
        if crs is not None:
            nodes, edges = nodes.to_crs(crs), edges.to_crs(crs)
        metadata["network"] = "given"
    if edges.empty:
        raise ValueError("the street network is empty")
    nodes, edges = clean_network(nodes, edges, **dict(config.clean_kwargs))
    crs = edges.crs
    metadata["crs"] = crs.to_string() if crs is not None else None

    # Nodes: betweenness on the primal graph. Paths: angular betweenness on the dual graph, which
    # the districts also partition when they are drawn on the paths network. Each is computed
    # only when an element asks for it: they are the slowest steps.
    # With centrality_margin, the centralities are computed on the wider network and taken
    # over by the study area's nodes and paths (see CityImageConfig.centrality_margin).
    centrality_nodes, centrality_edges = nodes, edges
    if wider_centrality:
        centrality_nodes, centrality_edges = _wider_network(
            place, download_method, distance, crs, config
        )
        metadata["centrality_network"] = (
            f"OSM ({config.network_type}), study area + {config.centrality_margin:g} m"
        )
    nodes = nodes.copy()
    if "nodes" in requested:
        graph = graph_from_gdf(centrality_nodes, centrality_edges)
        bc = calculate_centrality(graph, "betweenness", weight="length")
        nodes["Bc"] = _node_values(nodes, centrality_nodes, bc, wider_centrality)
        if config.straightness:
            sc = calculate_centrality(graph, "straightness", weight="length")
            nodes["Sc"] = _node_values(nodes, centrality_nodes, sc, wider_centrality)
        nodes = _rank(nodes, "Bc", config.lynch_bins)
    districts_on_paths = (
        "districts" in requested
        and not given_districts
        and not (config._districts_on_drive and place is not None)
    )
    dual_graph = None
    if "paths" in requested or districts_on_paths:
        nodes_dual, edges_dual = dual_gdf(nodes, edges, crs)
        dual_graph = dual_graph_from_gdf(nodes_dual, edges_dual)
    edges = edges.copy()
    if "paths" in requested:
        centrality_dual = dual_graph
        if wider_centrality:
            wider_dual_nodes, wider_dual_edges = dual_gdf(centrality_nodes, centrality_edges, crs)
            centrality_dual = dual_graph_from_gdf(wider_dual_nodes, wider_dual_edges)
        ab = calculate_centrality(centrality_dual, "betweenness", weight="rad")
        edges["Ab"] = _edge_values(edges, centrality_edges, ab, wider_centrality)
        edges = _rank(edges, "Ab", config.lynch_bins)

    result_edges = None
    # The districts need the barriers to stop at them, or the parks among them to be districts.
    barriers_for_districts = "districts" in requested and (
        config.district_barriers or config.open_space_districts
    )
    if given_districts and "districts" in requested:
        assert district_nodes is not None and district_edges is not None  # given_districts
        district_nodes, district_edges = _given_district_network(
            district_nodes, district_edges, crs, config
        )
    if "edges" in requested or barriers_for_districts:
        if barriers is None and barriers_for_districts and given_districts:
            from .osm import barriers_from_osm

            assert district_edges is not None  # given_districts
            hull = gpd.GeoSeries([district_edges.geometry.union_all().convex_hull], crs=crs)
            barriers = barriers_from_osm(
                hull.to_crs("EPSG:4326").iloc[0],
                download_method="polygon",
                crs=crs,
                include_primary=config.include_primary_barriers,
                include_secondary=config.include_secondary_barriers,
                parks_min_area=config.parks_min_area,
            )
        if barriers is None and place is not None:
            from .osm import barriers_from_osm

            barriers_area = (place, download_method, distance)
            if barriers_for_districts and config._districts_on_drive:
                # The districts partition the district area: the barriers must bound them
                # there too. The edges keep only their stretch within the study area.
                barriers_area = _district_area(place, download_method, distance, config)
            barriers = barriers_from_osm(
                barriers_area[0],
                download_method=barriers_area[1],
                crs=crs,
                distance=barriers_area[2],
                include_primary=config.include_primary_barriers,
                include_secondary=config.include_secondary_barriers,
                parks_min_area=config.parks_min_area,
            )
        if barriers is None or barriers.empty:
            if "edges" in requested:
                _warn("edges", "no barriers were found or given")
            if barriers_for_districts and config.district_barriers:
                warnings.warn(
                    "districts: no barriers were found or given, so they are not used to bound "
                    "the districts",
                    UserWarning,
                    stacklevel=2,
                )
            barriers = None
        else:
            barriers = barriers.to_crs(crs)
            if "edges" in requested:
                result_edges = _barriers_within(barriers, edges)
                edges = assign_structuring_barriers(edges, result_edges)

    districts = district_network = None
    if "districts" in requested:
        if given_districts:
            assert district_nodes is not None and district_edges is not None  # given_districts
            district_edges, district_graph = _district_network(
                district_nodes, district_edges, crs, config
            )
            metadata["district_network"] = "given"
        elif config._districts_on_drive and (
            place is not None or config.district_place is not None
        ):
            district_edges, district_graph = _drive_dual_graph(
                place, download_method, distance, crs, config
            )
            metadata["district_network"] = (
                f"OSM (drive) of {config.district_place}"
                if config.district_place is not None
                else f"OSM (drive), study area + {config.district_margin:g} m"
            )
        else:
            district_edges, district_graph = _district_network(
                nodes, edges, crs, config, dual_graph=dual_graph
            )
            metadata["district_network"] = "paths network"
        district_barriers = barriers if config.district_barriers else None
        open_spaces = None
        if config.open_space_districts and barriers is not None:
            open_spaces = _open_spaces(barriers, config.parks_min_area)
        coastline = None
        if barriers is not None:
            coastline = barriers[barriers["barrier_type"] == "coastline"]
        nodes, districts, district_network = _districts(
            nodes,
            edges,
            district_edges,
            district_graph,
            config,
            barriers=district_barriers,
            open_spaces=open_spaces,
            coastline=coastline,
        )

    landmarks = None
    if "landmarks" in requested:
        if buildings is None and place is not None:
            from .osm import buildings_from_osm

            kwargs: dict[str, Any] = {"min_area": config.buildings_min_area}
            if distance is not None:
                kwargs["distance"] = distance
            buildings = buildings_from_osm(
                place, download_method=download_method, crs=crs, **kwargs
            )
        if buildings is None or buildings.empty:
            _warn("landmarks", "no buildings were found or given")
        else:
            _require_schema(validate_buildings_gdf(buildings), "buildings")
            landmarks = _landmarks(buildings.to_crs(crs), edges, config)

    return CityImage(
        paths=edges if "paths" in requested else None,
        nodes=nodes if "nodes" in requested else None,
        edges=result_edges,
        districts=districts,
        landmarks=landmarks,
        config=config,
        metadata=metadata,
        _district_network=district_network,
    )


def _requested_elements(elements: Iterable[str]) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(elements))
    unknown = set(requested) - set(ELEMENTS)
    if unknown:
        raise ValueError(f"unknown elements {sorted(unknown)}; choose from {list(ELEMENTS)}")
    return requested


def _require_schema(report: Any, name: str) -> None:
    if not report.ok:
        missing = ", ".join(report.missing_columns)
        raise ValueError(f"{name} does not match the cityImage schema; missing: {missing}")


def _warn(element: str, reason: str) -> None:
    warnings.warn(f"{element} not computed: {reason}", UserWarning, stacklevel=3)


def _rank(gdf: gpd.GeoDataFrame, score: str, bins: tuple[float, ...]) -> gpd.GeoDataFrame:
    """Rescale ``score`` to 0-1 (``<score>_sc``) and rank it in Lynch's ranges.

    ``lynch_class`` is 1 for a rescaled score reaching the highest of ``bins``, counting up as
    the ranges go down, and 0 for a score below the lowest (or NaN).
    """
    gdf = gdf.copy()
    gdf[f"{score}_sc"] = rescale(gdf[score])
    gdf["lynch_class"] = lynch_classes(gdf[f"{score}_sc"], bins)
    return gdf


def lynch_classes(scaled: Any, bins: tuple[float, ...] = LYNCH_BINS) -> np.ndarray:
    """The Lynch class of each rescaled (0-1) score: 1 for a score reaching the highest of
    ``bins``, counting up as the ranges go down, and 0 for a score below the lowest (or NaN)."""
    reached = np.digitize(pd.Series(scaled, dtype=float).fillna(-1.0).to_numpy(), bins)
    return np.where(reached > 0, len(bins) + 1 - reached, 0).astype(int)


def _barriers_within(barriers: gpd.GeoDataFrame, edges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The barriers clipped to the study area, with a ``barrierID``.

    A river or a railway runs on far beyond the study area; only its stretch within it is an
    edge of this image. The study area is the concave hull of the street network, 50 m wider,
    and a barrier crossing its outline is cut there.
    """
    area = shapely.concave_hull(edges.union_all(), ratio=0.3).buffer(50.0)
    within = gpd.clip(barriers, area)
    within = within[~within.geometry.is_empty].copy()
    if "barrierID" not in within.columns:
        within = within.reset_index(drop=True)
        within["barrierID"] = within.index.astype(int)
    return within


def _drive_dual_graph(
    place: Any, download_method: str, distance: float | None, crs: Any, config: CityImageConfig
) -> tuple[gpd.GeoDataFrame, Any]:
    from .osm import network_from_osm

    place, download_method, distance = _district_area(place, download_method, distance, config)
    nodes, edges = network_from_osm(
        place, download_method=download_method, network_type="drive", crs=crs, distance=distance
    )
    nodes, edges = clean_network(nodes, edges, **dict(config.clean_kwargs))
    return _district_network(nodes, edges, crs, config)


def _given_district_network(
    nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame, crs: Any, config: CityImageConfig
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The district network given to ``image_of_the_city``, checked, in ``crs`` and cleaned as a
    downloaded one."""
    _require_schema(validate_nodes_gdf(nodes), "district_nodes")
    _require_schema(validate_edges_gdf(edges), "district_edges")
    if crs is not None:
        nodes, edges = nodes.to_crs(crs), edges.to_crs(crs)
    return clean_network(nodes, edges, **dict(config.clean_kwargs))


def _district_area(
    place: Any, download_method: str, distance: float | None, config: CityImageConfig
) -> tuple[Any, str, float | None]:
    """The query of the area the districts partition: ``district_place``, or else the study
    area widened by ``district_margin``."""
    if config.district_place is not None:
        return config.district_place, config.district_download_method, config.district_distance
    return _widened_area(place, download_method, distance, config.district_margin)


def _wider_network(
    place: Any, download_method: str, distance: float | None, crs: Any, config: CityImageConfig
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The street network of the study area widened by ``centrality_margin``, downloaded and
    cleaned as the study area's, in its CRS."""
    from .osm import network_from_osm

    query, method, wider_distance = _widened_area(
        place, download_method, distance, config.centrality_margin
    )
    nodes, edges = network_from_osm(
        query,
        download_method=method,
        network_type=config.network_type,
        crs=crs,
        distance=wider_distance,
    )
    return clean_network(nodes, edges, **dict(config.clean_kwargs))


def _node_values(
    nodes: gpd.GeoDataFrame, source: gpd.GeoDataFrame, values: Any, matched: bool
) -> pd.Series:
    """The value of each of ``nodes``: by ``nodeID`` when ``source`` is ``nodes`` itself,
    otherwise the value of the ``source`` node at its point (within 0.5 m), NaN where none is."""
    values = pd.Series(values, dtype=float)
    if not matched:
        return nodes["nodeID"].map(values).astype(float)
    position, found = source.sindex.nearest(nodes.geometry, max_distance=0.5, return_all=False)
    out = np.full(len(nodes), np.nan)
    out[position] = source["nodeID"].iloc[found].map(values).to_numpy(dtype=float)
    return pd.Series(out, index=nodes.index)


def _edge_values(
    edges: gpd.GeoDataFrame, source: gpd.GeoDataFrame, values: Any, matched: bool
) -> pd.Series:
    """The value of each of ``edges``: by ``edgeID`` when ``source`` is ``edges`` itself,
    otherwise the value of the ``source`` street covering most of its length (within 0.5 m;
    on a tie, the lower ``edgeID``), NaN where none covers any."""
    values = pd.Series(values, dtype=float)
    if not matched:
        return edges["edgeID"].map(values).astype(float)
    corridors = edges.geometry.buffer(0.5, cap_style="flat")
    edge_pos, source_pos = source.sindex.query(corridors, predicate="intersects")
    if len(edge_pos) == 0:
        return pd.Series(np.nan, index=edges.index)
    shared = shapely.intersection(
        source.geometry.to_numpy()[source_pos], corridors.to_numpy()[edge_pos]
    )
    covers = pd.DataFrame(
        {
            "edge": edge_pos,
            "length": shapely.length(shared),
            "source_id": source["edgeID"].to_numpy()[source_pos],
        }
    )
    covers = covers[covers["length"] > 0].sort_values(
        ["edge", "length", "source_id"], ascending=[True, False, True]
    )
    best = covers.drop_duplicates("edge")
    out = np.full(len(edges), np.nan)
    out[best["edge"].to_numpy()] = best["source_id"].map(values).to_numpy(dtype=float)
    return pd.Series(out, index=edges.index)


def _widened_area(
    place: Any, download_method: str, distance: float | None, margin: float
) -> tuple[Any, str, float | None]:
    """The query of the area of ``place`` widened by ``margin`` metres: a distance grows by it,
    a place or a polygon is buffered by it."""
    if margin == 0:
        return place, download_method, distance
    if download_method in {"distance_from_point", "distance_from_address"} and distance:
        return place, download_method, distance + margin
    if download_method == "polygon":
        polygon = place
    else:
        import osmnx as ox

        polygon = ox.geocode_to_gdf(place).geometry.union_all()
    area = gpd.GeoSeries([polygon], crs="EPSG:4326")
    metric = area.estimate_utm_crs()
    wider = gpd.GeoSeries([area.to_crs(metric).iloc[0].buffer(margin)], crs=metric)
    return wider.to_crs("EPSG:4326").iloc[0], "polygon", None


def _highway_values(value: Any) -> set[str]:
    """The OSM ``highway`` values of an edge: one, or several on a merged edge."""
    if isinstance(value, list | tuple | set | np.ndarray):
        return {str(v) for v in value if not _is_missing_scalar(v)}
    if _is_missing_scalar(value):
        return set()
    return set(re.findall(r"[A-Za-z_]+", str(value)))


def _district_network(
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    crs: Any,
    config: CityImageConfig,
    dual_graph: Any = None,
) -> tuple[gpd.GeoDataFrame, Any]:
    """The streets the districts partition (without ``DISTRICT_EXCLUDED_HIGHWAYS``) and their
    dual graph; ``dual_graph``, the dual graph of all ``edges``, is reused when none is left out.

    A street is left out only after cleaning, so that cleaning does not drop as an island the
    part of the network the left-out streets alone connect.
    """
    excluded = set(
        DISTRICT_EXCLUDED_HIGHWAYS
        if config.district_excluded_highways is None
        else config.district_excluded_highways
    )
    if excluded and "highway" in edges.columns:
        left_out = edges["highway"].apply(lambda value: bool(_highway_values(value) & excluded))
    else:
        left_out = pd.Series(False, index=edges.index)
    if dual_graph is not None and not left_out.any():
        return edges, dual_graph
    edges = edges[~left_out]
    nodes_dual, edges_dual = dual_gdf(nodes, edges, crs)
    return edges, dual_graph_from_gdf(nodes_dual, edges_dual)


def _districts(
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    district_edges: gpd.GeoDataFrame,
    district_graph: Any,
    config: CityImageConfig,
    barriers: gpd.GeoDataFrame | None = None,
    open_spaces: gpd.GeoSeries | None = None,
    coastline: gpd.GeoDataFrame | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame | None, gpd.GeoDataFrame]:
    """Partition ``district_edges``, draw the partitions over the study area and give each node
    the district it lies in.

    The partitions with more than ``min_district_size`` streets are drawn from the streets'
    centroids (``district_polygons``) over the study area (the hull of the nodes): they cover it
    without overlapping, and the area of a partition left out goes to its neighbours. Each node
    takes the district of the polygon it lies in.

    With ``barriers``, the streets of ``district_edges`` crossing a structuring barrier are left
    out of the partition (``sep_barr``), so a district does not hold together across a river, a
    railway or a major road. Only the structuring barriers count, as for ``sep_barr``; they are
    not clipped to the study area, so that they also bound the districts in the wider network.

    With ``open_spaces`` (park polygons, from ``_open_spaces``), each park is a district of its
    own with ``open_space`` True, cut out of the others; one whose part in the study area is
    smaller than ``parks_min_area`` and holds no node is left out.

    With ``coastline`` (the ``"coastline"`` barriers), the sea is left out of the study area
    (``_without_the_sea``), so no district covers it.
    """
    weight = config.district_weight
    column = f"p_{weight or 'topo'}"
    barrier_field = None
    if barriers is not None:
        barriers = _structuring_barriers(barriers)
        if barriers.empty:
            barriers = None  # only parks or secondary roads: nothing bounds the districts
    if barriers is not None:
        if "barrierID" not in barriers.columns:
            barriers = barriers.assign(barrierID=np.arange(len(barriers)))
        district_edges = assign_structuring_barriers(district_edges, barriers)
        barrier_field = "sep_barr"
    partitioned = identify_regions(
        district_graph,
        district_edges,
        weight=weight,
        random_state=config.random_state,
        resolution=config.district_resolution,
        barrier_field=barrier_field,
    )
    sizes = partitioned[column].value_counts()
    kept = partitioned[
        partitioned[column].isin(sizes[sizes > config.min_district_size].index)
        & (partitioned[column] != INVALID_DISTRICT)
    ]
    if kept.empty:
        _warn("districts", f"no partition has more than {config.min_district_size} streets")
        return nodes, None, _partition_of(partitioned, column, kept)

    study_area = nodes.geometry.union_all().convex_hull
    if coastline is not None and not coastline.empty:
        study_area = _without_the_sea(study_area, coastline, nodes)
    polygons = district_polygons(kept, column, study_area)
    polygons[column] = polygons[column].astype(int)
    polygons["open_space"] = False
    if open_spaces is not None and not open_spaces.empty:
        parks = shapely.intersection(open_spaces.to_numpy(), study_area)
        parks = parks[~shapely.is_empty(parks)]
        if len(parks):
            first = int(polygons[column].max()) + 1
            polygons = polygons.assign(
                geometry=polygons.geometry.difference(shapely.union_all(parks))
            )
            polygons = polygons[~polygons.geometry.is_empty]
            parks_gdf = gpd.GeoDataFrame(
                {column: np.arange(first, first + len(parks)), "open_space": True},
                geometry=parks,
                crs=polygons.crs,
            )
            polygons = pd.concat([polygons, parks_gdf], ignore_index=True)
    nodes = districts_to_nodes_from_polygons(nodes, polygons, column)
    if polygons["open_space"].any():
        small = polygons["open_space"] & (polygons.geometry.area < config.parks_min_area)
        polygons = polygons[~small | polygons[column].isin(nodes[column])]
    nodes = nodes.rename(columns={column: "district"})
    polygons = polygons.rename(columns={column: "district"})
    polygons["geometry"] = [_as_multipolygon(polygon) for polygon in polygons.geometry]
    if not config.open_space_districts:
        polygons = polygons.drop(columns="open_space")
    return nodes, polygons.reset_index(drop=True), _partition_of(partitioned, column, kept)


def _partition_of(
    partitioned: gpd.GeoDataFrame, column: str, kept: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """The partitioned streets with their district (``district``), missing where none was kept."""
    district = partitioned[column].where(partitioned.index.isin(kept.index))
    return partitioned.drop(columns=column).assign(district=district.astype("Int64"))


def _without_the_sea(area: Any, coastline: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame) -> Any:
    """``area`` without the sea: split along the coastline, the pieces holding a node.

    The coastline is taken a metre beyond the area, so that where it leaves the area it crosses
    the boundary (a coastline cut exactly at the boundary may end a hair short of it, and close
    nothing). Only a stretch of coastline that meets the boundary, or itself, on both ends cuts
    the area: where OSM's coastline has a gap, the sea there stays. A node on the coastline
    itself holds neither of its sides. Without a piece holding a node, the area is kept whole.
    """
    coast = shapely.intersection(
        shapely.union_all(coastline.geometry.to_numpy()), shapely.buffer(area, 1.0)
    )
    if coast.is_empty:
        return area
    lines = shapely.get_parts(shapely.union_all([area.boundary, coast]))
    pieces = shapely.get_parts(shapely.polygonize(lines))
    pieces = pieces[shapely.within(shapely.point_on_surface(pieces), area)]
    if len(pieces) < 2:
        return area
    points = nodes.geometry.to_numpy()
    points = points[~shapely.dwithin(points, coast, 1e-6)]
    _, with_nodes = shapely.STRtree(pieces).query(points, predicate="intersects")
    if len(with_nodes) == 0:
        return area
    return shapely.union_all(pieces[np.unique(with_nodes)])


def _open_spaces(barriers: gpd.GeoDataFrame, min_area: float) -> gpd.GeoSeries:
    """The parks of ``barriers`` as polygons, those of at least ``min_area``.

    A park barrier is a ring of a park's outline; the polygons are rebuilt from all the rings at
    once, so that a ring within another (a pond in a park) is a hole of it (``_park_areas``).
    """
    areas = _park_areas(barriers).geometry
    return gpd.GeoSeries([park for park in areas if park.area >= min_area], crs=barriers.crs)


def _landmarks(
    buildings: gpd.GeoDataFrame, edges: gpd.GeoDataFrame, config: CityImageConfig
) -> gpd.GeoDataFrame:
    """Global landmark scores of ``buildings``, ranked in Lynch's ranges."""
    if "height" not in buildings.columns or known_heights(buildings["height"]).isna().all():
        warnings.warn(
            "landmarks: no building has a height, so the visual component is left out of the "
            "landmark score; give buildings with a 'height' column to include it",
            UserWarning,
            stacklevel=3,
        )
    cultural_from_osm = "historic" in buildings.columns
    scored = score_cityimage_buildings(
        buildings,
        config=config.landmark_scoring,
        compute_global=True,
        compute_local=False,
        edges_gdf=edges,
        obstructions_gdf=buildings,
        compute_structural=True,
        cultural_from_osm=cultural_from_osm,
        structural_kwargs=config.structural_kwargs,
    )
    return _rank(scored, "gScore", config.lynch_bins)


def _gpkg_ready(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """A copy of ``gdf`` that a GeoPackage stores whole: every column written and read back.

    - Column names become text, and a name a GeoPackage would take for another (names differ
      only in case there, as OSM's ``fixme`` and ``FIXME``; ``fid`` is its feature ID) gets a
      suffix, ``_2``, ``_3`` ...; each renaming is logged.
    - List-like values become JSON lists (a missing item ``null``), which :func:`_from_gpkg`
      reads back; dicts their text; durations and integers beyond 64 bits, which it has no type
      for, become text.
    """
    out = gdf.copy()
    geometry = out.geometry.name
    taken = {"fid", str(geometry).lower()}
    names = {}
    for column in out.columns:
        if column == geometry:
            continue
        name = str(column)
        if name.lower() in taken:
            stem, k = name, 2
            while f"{stem}_{k}".lower() in taken:
                k += 1
            name = f"{stem}_{k}"
            logger.warning(
                "to_file: column %r is written as %r (a GeoPackage takes the name for another)",
                column,
                name,
            )
        taken.add(name.lower())
        names[column] = name
    out = out.rename(columns=names)

    for column in out.columns:
        if column == geometry:
            continue
        values = out[column]
        if pd.api.types.is_timedelta64_dtype(values):
            out[column] = values.astype(str).where(values.notna(), None)
        elif pd.api.types.is_unsigned_integer_dtype(values) and len(values):
            if values.max() > np.iinfo("int64").max:
                out[column] = values.astype(str)
            else:
                out[column] = values.astype("int64")
        elif values.dtype == object:
            out[column] = values.apply(_gpkg_value)
    return out


_LIST_LIKE = (list, tuple, set, np.ndarray)


def _gpkg_value(value: Any) -> Any:
    """A value of an object column as a GeoPackage can store it. A list-like becomes a JSON list
    (``["retail", null]``): a missing item (None, NaN, ...) is ``null`` in its place, so that
    lists read back with their items where they were (``land_uses`` and ``land_uses_overlap`` go
    by position), numbers stay numbers and an item may hold a comma."""
    if isinstance(value, _LIST_LIKE):
        return json.dumps(_json_item(value), ensure_ascii=False)
    if isinstance(value, dict):
        return str(value)
    if isinstance(value, pd.Timedelta):
        return str(value)
    is_integer = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if is_integer and not np.iinfo("int64").min <= int(value) <= np.iinfo("int64").max:
        return str(value)
    return value


def _json_item(item: Any) -> Any:
    """An item of a list as JSON holds it: a missing value is None (``null``), a number or a
    bool its Python self, a list-like a list (a set in a fixed order), anything else its text."""
    if isinstance(item, _LIST_LIKE):
        items = sorted(item, key=str) if isinstance(item, set) else list(item)
        return [_json_item(x) for x in items]
    if _is_missing_scalar(item):
        return None
    if isinstance(item, (bool, np.bool_)):
        return bool(item)
    if isinstance(item, (int, np.integer)):
        return int(item)
    if isinstance(item, (float, np.floating)):
        return float(item)
    return item if isinstance(item, str) else str(item)


def _from_gpkg(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """A layer read from a GeoPackage written by :func:`_gpkg_ready`, with its lists back: a text
    column whose every value is a JSON list becomes a column of lists (``null`` items None, a
    missing cell None). Other columns are left as read."""
    geometry = gdf.geometry.name
    for column in gdf.columns:
        dtype = gdf[column].dtype
        if column == geometry or not (
            pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
        ):
            continue
        values = gdf[column].tolist()
        texts = [value for value in values if not _is_missing_scalar(value)]
        if not texts or not all(
            isinstance(text, str) and text.startswith("[") and text.endswith("]") for text in texts
        ):
            continue
        try:
            lists = [None if _is_missing_scalar(value) else json.loads(value) for value in values]
        except ValueError:
            continue
        if all(item is None or isinstance(item, list) for item in lists):
            gdf[column] = pd.Series(lists, index=gdf.index, dtype=object)
    return gdf
