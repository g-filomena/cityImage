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
from ._districts import DISTRICT_EXCLUDED_HIGHWAYS as DISTRICT_EXCLUDED_HIGHWAYS
from ._districts import _widened_area, district_network, district_source
from ._districts import districts as partition_districts
from .barriers import assign_structuring_barriers
from .buildings import known_heights
from .centrality import calculate_centrality
from .data_utils import rescale
from .geometry import _metric_crs, _working_crs
from .graph import dual_gdf, dual_graph_from_gdf, graph_from_gdf
from .io import _from_gpkg, _gpkg_ready
from .network_topology import clean_network
from .schema import (
    EDGE_ID,
    NODE_ID,
    _require_schema,
    validate_buildings_gdf,
    validate_edges_gdf,
    validate_nodes_gdf,
)
from .scoring import (
    LYNCH_BINS,
    LandmarkScoringConfig,
    lynch_classes,
    score_cityimage_buildings,
)

logger = logging.getLogger(__name__)

ELEMENTS = ("paths", "nodes", "edges", "districts", "landmarks")
# keys of the layer metadata CityImage.to_file stores
_METADATA_KEY = "cityImage_metadata"
_CONFIG_KEY = "cityImage_config"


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
        The weight of the links of the dual graph, read as how strongly two streets are tied:
        ``"rad"`` (as in the paper: the deflection between two streets, so that a turn ties them and a
        straight continuation hardly does; the districts hold together by local movement and
        are bounded by the long straight lines of through movement, see ``identify_regions``),
        ``"length"`` (long streets tie the most) or ``None`` (the topology alone, as in Law,
        2017).
    min_district_size
        Partitions with this many streets or fewer are left out: their area goes to the
        neighbouring districts.
    district_place, district_download_method, district_distance
        The area whose drive network the districts partition, as a query of
        ``network_from_osm``: the city or the metropolitan area the study area belongs to (e.g.
        ``"Greater London"`` for central London). The districts then form on the whole city,
        and are drawn over the study area (the hull of the nodes), which they tile: each point
        is in the district of the nearest street centroid (``district_polygons``). When the
        barriers (downloaded or given) hold water, the water is not part of the
        study area (the rivers, lakes and sea that no node lies in); when the barriers are
        downloaded, nor are the surfaces of rivers and canals (``natural=water`` with
        ``water=river``, ``riverbank`` or ``canal``), which are not barriers. The 2019 paper partitioned the network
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
    random_state
        Seed of the modularity partition; ``None`` draws a different partition on each call.
    include_primary_barriers, include_secondary_barriers, parks_min_area
        Passed to ``barriers_from_osm``. Secondary roads, when included, are structuring
        barriers like the major roads: they count for ``sep_barr`` and, with
        ``district_barriers``, bound the districts.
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

    ``district_streets`` is not an element: the streets the districts partition (the drive
    network, the paths network or the one given), each with its partition (``district``, missing
    for a street left out: crossing a barrier, or of a partition too small to keep). The
    polygons are a drawing; partitions are best compared on these streets. It is neither written
    by :meth:`to_file` nor read back.
    """

    paths: gpd.GeoDataFrame | None
    nodes: gpd.GeoDataFrame | None
    edges: gpd.GeoDataFrame | None
    districts: gpd.GeoDataFrame | None
    landmarks: gpd.GeoDataFrame | None
    config: CityImageConfig | None
    metadata: dict[str, Any]
    district_streets: gpd.GeoDataFrame | None = field(default=None, repr=False, compare=False)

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
    source = district_source(place, given_districts, config) if "districts" in requested else None
    dual_graph = None
    if "paths" in requested or source == "paths":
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

    # The network the districts partition comes first: the barriers bounding them are downloaded
    # over its area.
    study_query = (place, download_method, distance) if place is not None else None
    network = None
    if source is not None:
        network = district_network(
            source,
            study_query,
            crs,
            config,
            nodes=nodes,
            edges=edges,
            dual_graph=dual_graph,
            district_nodes=district_nodes,
            district_edges=district_edges,
        )
        metadata["district_network"] = network.source

    result_edges = None
    river_surfaces = None  # downloaded with the barriers; only cut from the districts' drawing
    barriers_for_districts = network is not None and config.district_barriers
    if "edges" in requested or barriers_for_districts:
        query = network.barriers_area if barriers_for_districts and network else study_query
        if barriers is None and query is not None:
            from .osm import _barriers_and_river_surfaces_from_osm

            # Over the district area, the barriers bound the districts there too; the edges
            # keep only their stretch within the study area.
            barriers, river_surfaces = _barriers_and_river_surfaces_from_osm(
                query[0],
                download_method=query[1],
                crs=crs,
                distance=query[2],
                include_primary=config.include_primary_barriers,
                include_secondary=config.include_secondary_barriers,
                parks_min_area=config.parks_min_area,
            )
        if barriers is None or barriers.empty:
            if "edges" in requested:
                _warn("edges", "no barriers were found or given")
            if barriers_for_districts:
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

    districts = district_streets = None
    if network is not None:
        water = None if barriers is None else barriers[barriers["barrier_type"] == "water"]
        nodes, districts, district_streets = partition_districts(
            nodes,
            edges,
            network.edges,
            network.graph,
            config,
            barriers=barriers if config.district_barriers else None,
            water=water,
            river_surfaces=river_surfaces,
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
        district_streets=district_streets,
    )


def _requested_elements(elements: Iterable[str]) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(elements))
    unknown = set(requested) - set(ELEMENTS)
    if unknown:
        raise ValueError(f"unknown elements {sorted(unknown)}; choose from {list(ELEMENTS)}")
    return requested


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
