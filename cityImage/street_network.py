"""A street network's nodes and edges, kept consistent with each other.

:class:`StreetNetwork` holds the two frames every network function works on and refuses, when it
is made, a pair that does not form a network: missing or repeated IDs, an edge whose ``u`` or
``v`` is not a node, an edge that does not start and end exactly on its nodes' points, frames in
different CRSs. Columns that only repeat the geometry are brought in step instead (the index is
the ID column, ``x``/``y`` are the node's point, ``length`` the edge's).

The network functions take either a ``StreetNetwork`` or the pair ``(nodes_gdf, edges_gdf)`` and
return what they were given: a ``StreetNetwork`` for a ``StreetNetwork``, the pair (or the frame
the function returns) for the pair. A pair is taken as it is, as before, since some of those
functions are what repairs a pair into a network.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import geopandas as gpd
import pandas as pd
import shapely

from .schema import (
    EDGE_ID,
    NODE_ID,
    SchemaError,
    validate_edges_gdf,
    validate_nodes_gdf,
)

__all__ = ["StreetNetwork"]

F = TypeVar("F", bound=Callable[..., Any])
Returns = Literal["network", "nodes", "edges", "other"]


@dataclass(frozen=True, eq=False, repr=False)
class StreetNetwork:
    """A street network: junctions (``nodes``) and street segments (``edges``) that agree.

    Made from two GeoDataFrames in cityImage's schema, it checks that they form a network and
    raises :class:`~cityImage.SchemaError` where they do not:

    - ``nodes`` are Points with a ``nodeID``, ``edges`` LineStrings with an ``edgeID``, ``u`` and
      ``v``, every ID an integer that is never missing nor repeated;
    - every ``u`` and ``v`` is a ``nodeID``;
    - every edge starts exactly on its ``u`` node's point and ends exactly on its ``v`` node's
      point (x and y);
    - both frames have a CRS, the same one.

    The frames it keeps are copies, indexed by their ID column, with ``x``/``y`` taken from the
    node's point and ``length`` from the edge's geometry; the caller's frames are not modified.
    Whether the network is also clean, as :func:`~cityImage.clean_network` would leave it, is
    :meth:`is_clean`'s question, with ``clean_network``'s options.

    Unpacking gives the two frames, ``nodes, edges = network``. The frames are not frozen:
    changing them in place can break what was checked, and :meth:`check` checks it again.
    """

    nodes: gpd.GeoDataFrame
    edges: gpd.GeoDataFrame

    def __post_init__(self) -> None:
        nodes, edges = _checked(self.nodes, self.edges)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "edges", edges)

    # --- making one -----------------------------------------------------------------------

    @classmethod
    def from_lines(cls, edges_gdf: gpd.GeoDataFrame, **kwargs: Any) -> StreetNetwork:
        """The network of a LineString GeoDataFrame; keyword arguments go to
        :func:`~cityImage.network_from_lines`."""
        from .network import network_from_lines

        return cls(*network_from_lines(edges_gdf, **kwargs))

    @classmethod
    def from_osm(cls, place: Any, **kwargs: Any) -> StreetNetwork:
        """The network downloaded from OpenStreetMap; arguments go to
        :func:`~cityImage.network_from_osm`."""
        from .osm import network_from_osm

        return cls(*network_from_osm(place, **kwargs))

    @classmethod
    def from_file(
        cls, path: str, *, nodes_layer: str = "nodes", edges_layer: str = "edges"
    ) -> StreetNetwork:
        """The network written by :meth:`to_file`, or any two layers in cityImage's schema. A
        column of lists that :meth:`to_file` wrote comes back as lists."""
        from .pipeline import _from_gpkg

        return cls(
            _from_gpkg(gpd.read_file(path, layer=nodes_layer)),
            _from_gpkg(gpd.read_file(path, layer=edges_layer)),
        )

    def to_file(self, path: str, *, nodes_layer: str = "nodes", edges_layer: str = "edges") -> None:
        """Write the nodes and the edges to a GeoPackage, one layer each, every column kept as
        :meth:`CityImage.to_file <cityImage.CityImage.to_file>` keeps them."""
        from .pipeline import _gpkg_ready

        _gpkg_ready(self.nodes).to_file(path, layer=nodes_layer, driver="GPKG")
        _gpkg_ready(self.edges).to_file(path, layer=edges_layer, driver="GPKG")

    # --- what it is -----------------------------------------------------------------------

    @property
    def crs(self) -> Any:
        """The CRS of both frames."""
        return self.nodes.crs

    def __iter__(self) -> Iterator[gpd.GeoDataFrame]:
        yield self.nodes
        yield self.edges

    def __repr__(self) -> str:
        crs = self.crs.to_string() if self.crs is not None else None
        return f"StreetNetwork({len(self.nodes)} nodes, {len(self.edges)} edges, crs={crs})"

    def copy(self) -> StreetNetwork:
        """A network with copies of the frames."""
        return StreetNetwork(self.nodes.copy(), self.edges.copy())

    def check(self) -> None:
        """Check again what was checked when the network was made (after the frames were changed
        in place); raises :class:`~cityImage.SchemaError`."""
        _checked(self.nodes, self.edges)

    def clean_problems(self, **options: Any) -> list[str]:
        """What :func:`~cityImage.clean_network`, called with these options, would change, one
        line per step (e.g. ``"simplify_graph removes 3 nodes, removes 3 edges"``); empty when it
        would leave the network as it is. As long to run as ``clean_network`` itself; for a yes or
        no, :meth:`is_clean` is quicker."""
        from ._deprecation import new_parameter_names
        from .network_topology import _clean_report

        options = new_parameter_names(options, "StreetNetwork.clean_problems")
        return _clean_report(self.nodes, self.edges, **options)

    def is_clean(self, **options: Any) -> bool:
        """Whether :func:`~cityImage.clean_network`, called with these options (its own defaults
        for those not given), would leave the network as it is.

        Being clean is therefore relative to the options, which are choices: a network with a
        loop street is clean with ``self_loops=False``, which keeps loop streets, and not with
        the default, which removes them. ``clean_network`` always returns a network that is clean
        with the options it was given.

        It stops at the first step that would change the network, so an unclean network is
        answered quickly; a clean one takes one pass of ``clean_network``'s steps.
        """
        from ._deprecation import new_parameter_names
        from .network_topology import _is_clean

        options = new_parameter_names(options, "StreetNetwork.is_clean")
        return _is_clean(self.nodes, self.edges, **options)


def _checked(nodes: Any, edges: Any) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Copies of the two frames, indexed by ID with x, y and length in step, once they are found
    to form a network; raises SchemaError where they do not."""
    for frame, name in ((nodes, "nodes"), (edges, "edges")):
        if not isinstance(frame, gpd.GeoDataFrame):
            raise SchemaError(
                f"StreetNetwork: {name} is a {type(frame).__name__}, not a GeoDataFrame"
            )
    for report in (validate_nodes_gdf(nodes), validate_edges_gdf(edges)):
        if not report.ok:
            missing = f": {', '.join(report.missing_columns)}" if report.missing_columns else ""
            raise SchemaError(f"StreetNetwork: {report.name}: {report.message}{missing}")
    for frame, columns in ((nodes, (NODE_ID,)), (edges, (EDGE_ID, "u", "v"))):
        for column in columns:
            if not pd.api.types.is_integer_dtype(frame[column]):
                raise SchemaError(
                    f"StreetNetwork: {column} is {frame[column].dtype}, not integer "
                    f"(convert it with .astype('int64') if its values are whole numbers)"
                )
    if nodes.crs is None or edges.crs is None:
        raise SchemaError("StreetNetwork: the nodes and the edges both need a CRS")
    if nodes.crs != edges.crs:
        raise SchemaError(f"StreetNetwork: nodes are in {nodes.crs}, edges in {edges.crs}")
    _require_types(nodes, "Point", "nodes")
    _require_types(edges, "LineString", "edges")

    nodes = nodes.set_index(NODE_ID, drop=False)
    edges = edges.set_index(EDGE_ID, drop=False)
    nodes.index.name = edges.index.name = None

    rows_u = nodes.index.get_indexer(edges["u"])
    rows_v = nodes.index.get_indexer(edges["v"])
    missing = edges.loc[(rows_u < 0) | (rows_v < 0), EDGE_ID]
    if len(missing):
        raise SchemaError(
            f"StreetNetwork: {len(missing)} edges refer to nodes that do not exist, "
            f"e.g. edgeID {missing.to_numpy()[:5].tolist()}"
        )

    node_xy = shapely.get_coordinates(nodes.geometry.to_numpy())
    lines = edges.geometry.to_numpy()
    for at, rows, end in ((0, rows_u, "start on its u"), (-1, rows_v, "end on its v")):
        xy = shapely.get_coordinates(shapely.get_point(lines, at))
        off = ~(xy == node_xy[rows]).all(axis=1)
        if off.any():
            ids = edges[EDGE_ID].to_numpy()[off][:5].tolist()
            raise SchemaError(
                f"StreetNetwork: {int(off.sum())} edges do not {end} node's point exactly, "
                f"e.g. edgeID {ids} (correct_edge_geometries or clean_network puts them there)"
            )

    nodes["x"], nodes["y"] = node_xy[:, 0], node_xy[:, 1]
    edges["length"] = edges.geometry.length
    return nodes, edges


def _require_types(frame: gpd.GeoDataFrame, geom_type: str, name: str) -> None:
    geometry = frame.geometry
    wrong = (geometry.geom_type != geom_type) | geometry.is_empty
    if wrong.any():
        kinds = sorted({str(kind) for kind in geometry[wrong].geom_type})
        raise SchemaError(
            f"StreetNetwork: {int(wrong.sum())} {name} are not non-empty {geom_type}s ({kinds})"
        )


def network_aware(returns: Returns, **network_kwargs: Any) -> Callable[[F], F]:
    """Let a function of ``(nodes_gdf, edges_gdf, ...)`` take a StreetNetwork in place of the
    pair, and then answer with a StreetNetwork.

    ``returns`` says what the function returns for the pair: both frames (``"network"``), the
    nodes or the edges alone (the network is then rebuilt with the other frame as given), or
    something else, passed through (``"other"``). ``network_kwargs`` are arguments the function
    needs when it is to answer with a network (``consolidate_nodes`` must consolidate the edges
    too); a caller who passes another value is refused.
    """

    def decorate(func: F) -> F:
        signature = inspect.signature(func)
        first, second = list(signature.parameters)[:2]

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            network = args[0] if args else kwargs.get(first)
            if not isinstance(network, StreetNetwork):
                return func(*args, **kwargs)
            try:
                bound = signature.bind_partial(*args, **kwargs)
            except TypeError as error:
                raise TypeError(f"{func.__name__}: {error}") from None
            if second in bound.arguments:
                raise TypeError(
                    f"{func.__name__}: a StreetNetwork stands for both {first} and {second}; "
                    f"pass the other arguments by name"
                )
            for name, value in network_kwargs.items():
                if bound.arguments.get(name, value) != value:
                    raise ValueError(
                        f"{func.__name__}: with a StreetNetwork, {name} must be {value!r}"
                    )
                bound.arguments[name] = value
            bound.arguments[first] = network.nodes
            bound.arguments[second] = network.edges
            result = func(*bound.args, **bound.kwargs)
            if returns == "network":
                return StreetNetwork(*result)
            if returns == "nodes":
                return StreetNetwork(result, network.edges)
            if returns == "edges":
                return StreetNetwork(network.nodes, result)
            return result

        wrapper.__doc__ = _with_network_note(func.__doc__, first, second, returns)
        return wrapper  # type: ignore[return-value]

    return decorate


def _with_network_note(doc: str | None, first: str, second: str, returns: Returns) -> str:
    answer = "a StreetNetwork" if returns != "other" else "the same as for the pair"
    note = (
        f"``{first}`` may also be a :class:`~cityImage.StreetNetwork`, with ``{second}`` left out "
        f"and the other arguments given by name; the answer is then {answer}."
    )
    if not doc:
        return note
    lines = inspect.cleandoc(doc).splitlines()
    end = next((i for i, line in enumerate(lines) if not line.strip()), len(lines))
    return "\n".join([*lines[:end], "", note, *lines[end:]])
