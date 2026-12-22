# cityImage module ownership map

This page is for contributors. It maps each module to the part of cityImage it owns
and to the libraries it delegates to.

Status meanings:

- `keep`: cityImage owns the semantics.
- `keep thin`: cityImage owns the boundary/output semantics but delegates algorithms, acquisition, or file IO.
- `keep small`: small helper module retained because multiple owned modules need it.

| Module | Owner | Status | Optional deps | Delegates to | Keep reason |
|---|---|---|---|---|---|
| `cityImage/__init__.py` | public API | keep | none | lazy import map | Top-level import contract and curated public surface. |
| `cityImage/_deprecation.py` | public API | keep until 4.0 | none | none | The one table of deprecated names and arguments, read by every `__getattr__`. |
| `cityImage/adapters.py` | schema/adapters | keep | none | pandas/geopandas conventions | Normalises user data into cityImage column/schema expectations. |
| `cityImage/schema.py` | schema/adapters | keep | none | pandas/geopandas conventions | Defines and validates the internal nodes/edges/buildings schema. |
| `cityImage/io.py` | file IO bridge API | keep thin | none | GeoPandas | Preserves file-based notebook/user pipelines while delegating file reading; writes and reads GeoPackages whole (lists as JSON) for `CityImage` and `StreetNetwork`. |
| `cityImage/osm.py` | OSM bridge API | keep thin | none (osmnx is core) | OSMnx | Preserves OSM notebook/user pipelines while delegating acquisition. |
| `cityImage/network.py` | network construction | keep thin | none | GeoPandas/Shapely | Converts line data into cityImage nodes/edges schema. |
| `cityImage/street_network.py` | network container | keep | none | GeoPandas | `StreetNetwork` (nodes and edges checked to form a network) and `@network_aware`. |
| `cityImage/network_topology.py` | network topology | keep | none | shapely/geopandas/networkx | Custom geometry/topology repair operations not safely delegated wholesale. |
| `cityImage/angles.py` | graph semantics | keep | none | math/shapely only | Preserves custom endpoint-oriented street-segment angle semantics. |
| `cityImage/graph.py` | graph core | keep | none | NetworkX | Prepared GDF to graph and dual graph semantics. |
| `cityImage/centrality.py` | centrality outputs | keep thin | none (igraph is core) | igraph | Preserves centrality output semantics used by scoring; delegates algorithms. |
| `cityImage/regions.py` | regions/districts | keep | none | NetworkX/Shapely | Keeps district semantics (partitions, their polygons) and mapping between primal/dual outputs. |
| `cityImage/barriers.py` | barriers | keep | none | Shapely/GeoPandas | Keeps custom barrier extraction/crossing semantics. |
| `cityImage/buildings.py` | buildings | keep | none | GeoPandas/Shapely | Building schema, the one reading of heights (`known_heights`), footprints. |
| `cityImage/landmarks.py` | landmarks | keep | none | Shapely/GeoPandas | Landmark components and their global and local scores. |
| `cityImage/scoring.py` | imageability scoring | keep | none | NumPy/Pandas | Combines Lynchian/imageability indicators into score outputs, and ranks them in Lynch's classes (`lynch_classes`). |
| `cityImage/height.py` | building height | keep thin | rasterio/rasterstats | rasterstats/rasterio | Thin raster/zonal-stat boundary plus cityImage building-height schema. |
| `cityImage/visibility2d.py` | 2D visibility | keep | none | Shapely/GeoPandas | Preserves 2D visibility semantics. |
| `cityImage/pipeline.py` | one-call pipeline | keep thin | none (plot extra for `CityImage.plot`) | the modules above | Chains the notebook workflow into `image_of_the_city`; adds no method of its own. |
| `cityImage/_districts.py` | one-call pipeline | keep | none | `regions`/`barriers` | The districts' steps of `image_of_the_city`: which network they partition, its partition, the drawing without the water. |
| `cityImage/sensitivity.py` | weight sensitivity | keep thin | none | Pandas/NumPy | Perturbs the landmark score weights and measures the stability of the ranking. |
| `cityImage/interactive.py` | interactive map | keep thin | folium (interactive extra) | GeoPandas `explore`/folium | One folium map of a `CityImage`, a layer per element. |
| `cityImage/visibility3d.py` | 3D visibility | keep | dask/psutil | Dask | Owns 3D sight-line workflow and output schema; delegates parallel chunking to Dask. |
| `cityImage/geometry.py` | geometry helpers | keep small | none | Shapely/GeoPandas | Small custom helpers used by topology/visibility/regions. |
| `cityImage/data_utils.py` | data helpers | keep small | none | Pandas/NumPy | Small scaling/conversion helpers used internally. |
| `cityImage/landuse/` | land-use package | keep | none | GeoPandas/Pandas | Derivation, classification, sparse representation, and assignment of land-use semantics. |
| `cityImage/plotting/` | plotting package | keep thin | matplotlib/mapclassify | Matplotlib/mapclassify | Optional static plotting entry points isolated from core import. |
