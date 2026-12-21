# Changelog

All notable changes to **cityImage** are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) from 2.0.0 onwards.

Entries marked **⚠ behaviour** change the output of an existing call with the same arguments.

## [Unreleased]

### Added

- `district_polygons(edges_gdf, column, area)`: the districts of a partition of the streets drawn
  as the union of the Voronoi cells of their streets' centroids (the dual graph's nodes), cut to
  `area`. They tile it: every point is in the district of the nearest centroid.
- `image_of_the_city(district_nodes=..., district_edges=...)`: the network the districts
  partition (e.g. a city's drive network), given instead of downloaded; it is cleaned and its
  motorways left out as for a downloaded one. Given once, it lets several runs (seeds,
  resolutions, options) skip downloading and cleaning it.
- `validate_nodes_gdf`, `validate_edges_gdf` and `validate_buildings_gdf` (so `StreetNetwork`
  and the `standardize_*` functions too) warn when a frame with rows is in a CRS that does not
  measure in metres (degrees, feet, a world Mercator): cityImage takes CRS units as metres.

### Changed

- **⚠ behaviour** `image_of_the_city`'s districts are drawn from the streets' centroids
  (`district_polygons`) over the study area, which they now cover whole and without overlap
  (the districts drawn from blocks covered 72–94% of it, and a district left without nodes left
  a hole); a partition too small to keep gives its area to its neighbours. Each node takes the
  district of the polygon it lies in; nodes are no longer amended and have no `gateway` column.
  The districts are MultiPolygons. On Freiburg, Sarajevo and Boston, 95–97.5% of the streets'
  length lies in its own district's polygon (79–92% before).
- **⚠ behaviour** The coastline is a barrier of its own, `barrier_type="coastline"` (it was
  `"water"`, with rivers, canals and lakes): it is still structuring (`sep_barr`) and water for
  `along_water`. When the barriers hold a coastline, `image_of_the_city`'s districts leave out
  the sea: the study area is cut along the coastline, keeping the pieces with nodes. Rivers,
  railways and roads do not cut the districts; they act on the partition only
  (`district_barriers`).
- **⚠ behaviour** `3dvis` divides each sight-line measure (the longest line, and for
  `method="combined"` also the mean length and the number of lines) by its largest value over
  the buildings reached, instead of rescaling it min-max. The least visible building a sight
  line reaches used to score 0, like a building none reaches; it now scores above 0, and only
  an unreached building scores 0.
- The landmark notebooks use the package's default weights.
- `dual_gdf` and `dual_graph_from_gdf` are faster, with the same output: on Boston's drive
  network (26 000 streets), 9.1 s -> 3.7 s together. The turns are computed from the streets'
  coordinates instead of a pair of new lines each, and the dual edges' lines in one call.
- `compute_3d_sight_lines` is faster, with the same sight lines: on the Boston docs data (one
  observer in 20, 2514 targets) 257 s -> 148 s. Whether a building blocks a line is read from
  where the line meets the footprint's edges (numpy, with GEOS's point test for the pieces
  inside) instead of building their intersection, and the line-box clip of the candidate search
  takes the larger and smaller of two columns directly.

### Deprecated

- `amend_nodes_membership` and `find_gateways`: amending the districts of a network's nodes
  and finding their gateways are PedSimCity's (`pipeline/districts.py`); the nodes keep the
  district they lie in (`districts_to_nodes_from_polygons`). Until 4.0 they work as before, with
  a `FutureWarning` when called.
- `plot_city_image(gateways=...)`: `image_of_the_city` gives its nodes no gateways.
- `polygonise_partitions`: the districts are drawn from the streets' centroids
  (`district_polygons`). Until 4.0 it works as before, with a `FutureWarning` when called.
- `Plot` and `MultiPlot` are internal to the plots (`plot_gdf`, `plot_grid_gdfs_column`,
  `plot_grid_gdf_columns`); `plotting.lighten_color`, `plotting.normalize` and
  `plotting.random_colors_list` are used by nothing in cityImage. Until 4.0 the old names work,
  with a `FutureWarning`.
- `CityImageConfig(district_network=...)`: the districts always partition the drive network
  (the paths network when there is no place to download from). Until 4.0, `"same"` still
  partitions the paths network, with a `FutureWarning`.
- `CityImageConfig(district_excluded_highways=...)`: the districts' network always leaves out
  the motorways (`pipeline.DISTRICT_EXCLUDED_HIGHWAYS`: `motorway`, `motorway_link`). Until 4.0,
  the highway values given are left out instead, with a `FutureWarning`.

## [3.2.0] — 2026-12-21

Tagged on GitHub only, not published on PyPI or conda-forge: these changes reach them with 3.3.0.

### Added

- `CityImageConfig(centrality_margin=...)`: metres added around the study area for the
  centralities of nodes and paths (`Bc`, `Sc`, `Ab`). Computed on the study area alone they are
  inflated in its centre and deflated at its edge (Boston, 1.5 km around the Common against the
  same area with a 1000 m margin: Spearman 0.87 for the nodes and 0.95 for the paths, the same
  Lynch class for 86% and 94%). With a margin the
  wider network is downloaded and cleaned too, the centralities are computed on it and taken over
  by the study area's nodes and paths, which are unchanged; scores are rescaled and ranked over
  the study area. 0 by default (the study area alone, as before).
- `edge_betweenness_centrality`: the betweenness of the edges of a NetworkX graph, computed with
  igraph, with the values and keys of `networkx.edge_betweenness_centrality` (so it goes straight
  to `append_edges_metrics`). On the docs' Boston network it takes 2 s instead of over a minute.
  Its values differ from NetworkX's only where shortest paths tie under rounding (see
  *Documentation*), and with weights of 0, which NetworkX mishandles (see *Fixed*).

- `barriers_along_edges`: the barriers along every street segment at once, as a Series; the rule
  is that of `barriers_along`, which does one segment.

- `CityImageConfig(open_space_districts=True)`: every park of at least `parks_min_area` is a
  district of its own, with `open_space` True in `districts`. A park has no blocks, so no
  district of streets covered it (Boston Common was a hole in the districts). The other
  districts are cut along the parks' outlines, and the nodes within a park take its district.
  The parks are those of the barriers, downloaded (over the district area) or given as for
  `district_barriers`. A park's district is, as every district, its part within the study area,
  kept when at least `parks_min_area` or when nodes are in it. Off by default.

- CI: a `minimum-deps` job installs every direct dependency at the lowest version
  `pyproject.toml` allows (`uv --resolution lowest-direct`, Python 3.10) and runs the tests.

- `StreetNetwork`: a street network's nodes and edges, checked when it is made. It refuses
  (`SchemaError`) a pair that is not a network: missing, repeated or non-integer IDs, a `u` or `v`
  that is not a node, an edge that does not start and end exactly on its nodes' points, geometries
  other than Points and LineStrings, frames without a CRS or in different ones. It keeps copies
  indexed by ID, with `x`/`y` and `length` taken from the geometry, so a GeoPackage reload needs no
  `set_index`. `is_clean(**options)` tells whether `clean_network`, with the same options and
  defaults, would leave the network as it is, and `clean_problems(**options)` which step would
  change what; `clean_network` always returns a network clean with the options it was given.
  `from_lines`, `from_osm`, `from_file` and `to_file` make and write one; unpacking gives the two
  frames (`nodes, edges = network`).

- The network functions take a `StreetNetwork` in place of `(nodes_gdf, edges_gdf)` and then
  answer with a `StreetNetwork`: the cleaning steps (`clean_network`, `simplify_graph`,
  `fix_network_topology`, `fix_fake_self_loops`, `clean_duplicate_nodes`, `clean_duplicate_edges`,
  `clean_same_vertices_edges`, `fix_dead_ends`, `remove_disconnected_islands`,
  `correct_edge_geometries`, `consolidate_nodes`, which then consolidates the edges too) and the
  district steps (`districts_to_nodes_from_edges`, `districts_to_edges_from_nodes`,
  `amend_nodes_membership`, `find_gateways`). `graph_from_gdf` and
  `dual_gdf` take one too and answer as for the pair. Calls with the pair are unchanged.

- `CityImage.from_file`: the image written by `CityImage.to_file`, each element from its layer
  (`None` where the file has none), lists back as lists, `paths` and `nodes` indexed by ID, and
  its `metadata`. Its `config` is `None`: a configuration cannot always be stored whole
  (`district_place` may be a polygon); the text of the one used is in the layer metadata
  (`cityImage_config`). `StreetNetwork.from_file` reads lists back too.
- `graph_from_gdf(..., multi=True)`: a `MultiGraph`, every street an edge, parallel streets
  included (what `multiGraph_fromGDF` gave).

### Changed

- **⚠ behaviour** `fac` (the facade area of the visual score) is the height times the side of the
  building's minimum rotated rectangle facing the street nearest it: `visibility_score` takes
  `edges_gdf`, and `score_building_components` and `image_of_the_city` pass it their streets.
  Without streets, the shorter side of that rectangle. It was the shorter side of the building's
  bounding box on the map's axes, so the same 10 x 40 m building measured 10, 20, 29 or 35 m as
  it turned by 0, 15, 30 or 45 degrees (in Boston the bounding box was over twice the rotated
  rectangle for one building in five).
- **⚠ behaviour** an unknown land use has no pragmatic score. `pragmatic_score` reads a missing
  or empty `land_uses` list, and an entry that is missing, empty or `"unknown"`, as no land use:
  such a building's `prag` (and `pScore`) is NaN, and it adds nothing to its neighbours' shares;
  a building whose neighbours have no known land use is NaN too, an isolated one still 1. An
  unknown land use was read as `"unclassified"`, so `prag` measured how much of the data had land
  uses. `buildings_from_osm` no longer gives `"residential"` to a building whose tags give no
  land use (`building=yes` alone, three buildings in four in Boston): its `land_uses` is empty
  (`default_land_use="residential"` for the old behaviour). The landmark scores skip the unknown
  `pScore`, as they skip every unknown component.
- **⚠ behaviour** `polygonise_partitions(blocks=True)`, and so the districts of
  `image_of_the_city`, are made of the blocks of the whole network: each block, at least
  `min_block_width` wide, goes to the partition owning the longest part of its outline, so that a
  block on the border of two districts belongs to one of them. A district drawn from the blocks
  its own streets close left out every border block (a third of the study area in Freiburg) and
  districts overlapped. Outside the blocks a district has a margin of `buffer`; where two
  margins meet, each point goes to the nearest district. Districts never overlap; on the
  gallery's cities they cover 72-94% of the study area (was 38-62%). Partitions, node
  membership and gateways are unchanged.
- `explore()` draws the edges as one hatched band around all the barriers: two carriageways of a
  road, or a coast with a road or a railway along it, join instead of overlapping (only the
  drawing; `edges` keeps every barrier).
- **⚠ behaviour** `image_of_the_city`: every district is its part within the study area (the
  hull of the nodes). The partition still runs on the wider district network (`district_place`,
  or the study area and `district_margin`); the polygons were returned whole, so a district
  reached by a few nodes of the study area could stretch the image for kilometres beyond it (in
  Boston, 2 km over the Charles).

- `along_water`, `along_within_parks`, `assign_structuring_barriers` and `barriers_along` test
  every street against the barriers at once, through the spatial index, instead of one street at
  a time against every barrier. The results are the same but for the fixes under *Fixed*
  (crossing barriers, bridges, park holes). `barriers_along` no longer uses its
  `edges_gdf_sindex` argument. On the Paris network of the *Barriers* notebook (154,068
  segments) the four take about 10 s instead of about 20 minutes.
- `compute_3d_sight_lines` looks for the buildings that may block a sight line with pieces of the
  line, at most 200 m long, instead of the whole line's bounding box, which for a long diagonal
  line holds thousands of buildings it never meets. The candidates, and so the sight lines, are
  the same; the 2D step is three to four times faster.
- `find_gateways` compares the districts at the two ends of every street at once, instead of
  filtering every street for each node. The gateways are the same.
- `amend_nodes_membership` finds the neighbours of the nodes to amend once per pass, instead of
  filtering every street for each node, and checks the districts' connectivity on one graph
  per pass instead of one graph per district; `weight_nodes` counts the services near every
  node at once, through the spatial index. The results are the same, and amending is several
  times faster (0.7 s on the docs' Boston network; the connectivity check alone took 4 s).

- `barriers_from_osm`, and so `image_of_the_city`, download every barrier feature (roads, water,
  coastline, railways, parks) in one Overpass query instead of six. The features are split by
  kind as the separate queries returned them, so the barriers are the same. A full
  `image_of_the_city` run sends five queries instead of ten.

- Minimum versions, the lowest that work with `numpy>=2.0` (found by the `minimum-deps` job):
  `rasterio>=1.4` (`height`, `all`; 1.3 is built against numpy 1 and fails to import, and OSMnx,
  which imports it when present, fails with it), `folium>=0.15` (`interactive`, `all`; 0.14 has
  no `pane` for `GeoJson`), `matplotlib>=3.8.4` (`plot`, `all`; earlier 3.8 releases require
  numpy 1) and `pyproj>=3.5` (what geopandas 1.1.1 already requires).

- **⚠ behaviour** Landmark scores: the weighted sums (`gScore`, `lScore`, and a component made of
  several indexes, as `sScore`) skip an unknown term instead of counting it as 0. The values are
  the same wherever something is known; a building of which no term is known now has NaN, not 0
  (only possible when the structural component is not computed, e.g. visual scores alone on a
  building without a height). No score code turns an unknown into 0 any longer.

- **⚠ behaviour** `cultural_score(score_column=...)`: a missing or non-numeric score is unknown,
  not 0. It is skipped (the number skipped is logged), and a building whose historic elements all
  have one gets NaN; a building with no historic element is still 0.

- `clean_network` repeats its steps until a whole pass changes nothing, with no separate test of
  when to stop that could disagree with a step (the networks are the same as before).

- **⚠ behaviour** cityImage works in metres only. Every `crs` that chooses the CRS to work in
  (`features_from_osm`, `network_from_osm`, `buildings_from_osm`, `barriers_from_osm`,
  `barriers_from_osm_features` and the four `*_barriers_from_osm_features`, `network_from_file`,
  `buildings_from_file`, `network_from_lines`, `image_of_the_city`) takes `None`, for the local
  UTM zone, or a CRS projected in metres; degrees, feet and world Mercator projections (Web
  Mercator, EPSG:3857, and Mercator, EPSG:3395, whose metres stretch away from the equator)
  raise a ValueError, before anything is downloaded or read. They gave lengths, areas and
  tolerances in those units without a word. With `crs=None`, barriers and `image_of_the_city`
  project input in such a CRS to its UTM zone (they did so for longitude/latitude only).
  Building areas are no longer computed on an empty frame, which made GeoPandas warn of a
  geographic CRS.
- **⚠ behaviour** `simplify_graph` (and so `clean_network`) keeps every `name`, `maxspeed`,
  `lit` and `surface` of the segments it merges, as one text separated by `"; "`
  (`"Via Roma; Via Po"`), as `network_from_osm` does for the ways OSMnx merges; it kept the
  value covering the most length. A value already joined counts as its parts, so a name is never
  repeated. The other columns keep the value covering the most length.
- **⚠ behaviour** `CityImage.to_file` and `StreetNetwork.to_file` write a list as JSON
  (`["retail", null]`, `[0.6, 0.4]`); it was comma-separated text, which could not tell `[]` from
  `[None]`, turned numbers into text and split an item holding a comma. Files written before
  read back as text. `CityImage.to_file` also stores `metadata` (as JSON) and the configuration
  (as text) in each layer's metadata.
- `StreetNetwork.is_clean` stops at the first step that would change the network: on the docs'
  Boston network, unclean, 0.8 s instead of 2.1 s; a clean network still takes one pass of the
  steps. `clean_problems` reports the removal of elevators (`highway="elevator"`), which
  `clean_network` always did; `is_clean` took a network whose only problem was an elevator for
  clean.

### Deprecated

Every deprecated name still works in 3.2, with a `FutureWarning` that says what to use, and is
removed in 4.0. The top level goes from 175 names to 103.

- Renamed after PEP 8 (old names at the top level and in their module):
  - `graph_fromGDF` → `graph_from_gdf`
  - `dual_graph_fromGDF` → `dual_graph_from_gdf`
  - `from_nx_to_gdf` → `gdfs_from_graph`
  - `nodes_degree` → `node_degrees`
  - `scaling_columnDF` → `rescale`
  - `fix_multiparts_LineString_gdf` → `fix_multilinestrings`
  - `gdf_multipolygon_to_polygon` → `multipolygons_to_polygons`
  - `split_line_at_MultiPoint` → `split_line_at_points`
  - `classify_land_uses_intoDMAs` → `classify_land_uses_into_dmas`
  - `classify_land_uses_raws_into_OSMgroups` → `classify_raw_land_uses_into_osm_groups`
  - `derive_land_uses_raw_fromOSM` → `raw_land_uses_from_osm`
  - `find_unclassified_tokens_OSM_groups` → `find_unclassified_osm_tokens`
  - `district_to_nodes_from_edges` → `districts_to_nodes_from_edges`
  - `district_to_nodes_from_polygons` → `districts_to_nodes_from_polygons`
  - `clean_same_vertexes_edges` → `clean_same_vertices_edges`, and its argument
    `same_vertexes_tolerance` → `same_vertices_tolerance`; in `clean_network`,
    `StreetNetwork.is_clean`/`clean_problems` and `CityImageConfig.clean_kwargs` also
    `same_vertexes_edges` → `same_vertices_edges` (the old argument names work, with a
    `FutureWarning`; both at once are a TypeError)
- Internal, now private: `Settings`, `get_coord_angle`, `assert_all_polygons`, `downsample_coords`, `filter_distance`, `merge_gpkg_chunks_to_gdf`, `obstructions_2d`, `columnError`, `nameError`. `columnError` and `nameError` were never raised.
- Out of the top level, public in their module (`ci.schema.NODE_ID`,
  `ci.landuse.AMENITY_GROUPS`); `cityImage.<module>` is reached without importing it:
  - `cityImage.landuse`: `AMENITY_GROUPS`, `BUILDING_GROUPS`, `BUILDING_USE_PREFIX`, `CRAFT_GROUPS`, `EXCLUDE_AMENITIES`, `FALSEY_OSM_TAG_VALUES`, `INDUSTRIAL_GROUPS`, `LEISURE_GROUPS`, `NULL_STRINGS`, `OFFICE_GROUPS`, `OSM_DOMAINS`, `OSM_DOMAIN_GROUPS`, `OSM_DOMAIN_VALUE_TO_GROUP`, `OSM_MACRO_GROUP_LABELS`, `PLACE_OF_WORSHIP_GROUPS`, `POW_RELIGIOUS_BUILDINGS`, `RESOLUTION_RULES`, `SHOP_GROUPS`, `TOURISM_GROUPS`, `UNCLASSIFIED`, `apply_resolution_rules`, `build_duplicate_tokens_map`, `drop_redundant_group_label`, `find_land_use_values_matching`
  - `cityImage.schema`: `AREA`, `BASE`, `BUILDING_ID`, `EDGE_ID`, `GEOMETRY`, `HEIGHT`, `LAND_USES`, `LAND_USES_OVERLAP`, `LAND_USES_RAW`, `NODE_ID`, `OPTIONAL_BUILDINGS_COLUMNS`, `REQUIRED_BUILDINGS_COLUMNS`, `REQUIRED_EDGES_COLUMNS`, `REQUIRED_NODES_COLUMNS`, `SchemaReport`, `missing_columns`, `require_columns`, `require_geometry`, `require_land_use_lists`
  - `cityImage.scoring`: `DEFAULT_GLOBAL_COMPONENT_WEIGHTS`, `DEFAULT_GLOBAL_INDEX_WEIGHTS`, `DEFAULT_LOCAL_COMPONENT_WEIGHTS`, `DEFAULT_LOCAL_INDEX_WEIGHTS`, `validate_score_weights`
  - `cityImage.barriers`: `barrier_osm_feature_tags`, `park_barriers_from_osm_features`, `railway_barriers_from_osm_features`, `road_barriers_from_osm_features`, `water_barriers_from_osm_features`
  - `cityImage.graph`: `dual_id_dict`
  - `cityImage.network`: `reset_index_graph_gdfs`
  - `cityImage.angles`: `AngleError`, `angle_line_geometries`
  - `cityImage.plotting`: `kindlmann`, `lighten_color`, `normalize`, `random_colors_list`
- `multiGraph_fromGDF`: use `graph_from_gdf(..., multi=True)`, which answers the same
  `MultiGraph`.
- `compute_global_scores` and `compute_local_scores`: use `score_buildings_global` and
  `score_buildings_local` (`index_weights=`, `component_weights=`, `rescaling_radius=`), which
  also validate the weights and take the 2019 weights when none are given. With the same
  weights they score the same.
- `pragmatic_score(default_land_use=...)`, `score_building_components(pragmatic_default_land_use=...)`
  and `LandmarkScoringConfig(pragmatic_default_land_use=...)`: a building without a known land use
  has no pragmatic score; until 4.0 the argument still labels such buildings, with a
  `FutureWarning`.

### Fixed

- **⚠ behaviour** `dual_gdf` measures the angle with a loop street (one whose two ends are the
  same junction) along its segment at the junction, as the mean of the turns at its two ends (a
  route through the loop goes in at one end and out at the other). From end to end a loop has no
  direction, so its angle with every street at its junction was 0 and every
  turn through it was free: a loop drew the angular shortest paths and took the highest angular
  betweenness. Loops are removed by default (`clean_network(self_loops=True)`); this affected
  networks cleaned with `self_loops=False` or given to `dual_gdf` as they are.
- **⚠ behaviour** `road_barriers_from_osm_features(include_secondary=True)`, and so
  `barriers_from_osm` and `CityImageConfig(include_secondary_barriers=True)`, give secondary
  roads the `barrier_type` `"secondary_road"`, and `assign_structuring_barriers` leaves them out
  of `sep_barr`, as its exclusion of that type meant. They were `"road"` barriers, and so
  structuring.
- **⚠ behaviour** With `CityImageConfig(district_barriers=True)` only the structuring barriers
  (those of `sep_barr`: water, railways, major roads) cut the district polygons and keep nodes
  out of a district. Parks and secondary roads did too, though they did not split the partition.
- **⚠ behaviour** With `CityImageConfig(district_barriers=True)`, when the districts partition a
  wider area than the study area (`district_network="drive"` with `district_place` or
  `district_margin`), `image_of_the_city` downloads the barriers over that area. It downloaded
  them around the study area only, so beyond it the districts went across rivers, railways and
  major roads: on Boston (districts within 8 km of City Hall, study area 1.5 km) 3,690 streets
  crossing a barrier were left in the partition, 71 of them over water, and 89 of 166 districts
  reached across one. With the barriers of the whole area none is left, and the districts are
  smaller and more (605 partitions, many of them under `min_district_size`). The `edges`
  element still keeps only the barriers' stretch within the study area. Cutting the district
  polygons along the barriers and keeping nodes on their side look only at the barriers near
  each district and node, so the wider barriers do not slow them down (on Boston about 4 s
  instead of over an hour); the results are the same, except that a node whose way to its
  district crosses a barrier now looks for a district it reaches among the ten nearest only.
- **⚠ behaviour** `buildings_height_from_dem_dtm`, `buildings_base_from_dtm` and
  `assign_elevations_from_rasters` leave the raster's nodata cells, and cells below
  `min_valid_elev`, out of a building's `base` and `height`. They used to count with their raw
  values (rasterstats dropped the mask), so a footprint touching a nodata cell of -9999 got a
  base far below the ground and a height far above it. A building over invalid cells only has a
  NaN `base` (and `height`).
- **⚠ behaviour** `structural_score` keeps the courtyards (holes) of 3D buildings when it drops
  their z; it kept only the outer ring, so the 2D visibility and the neighbours were computed on
  the filled outline.
- **⚠ behaviour** `calculate_centrality(measure="betweenness", normalized=True)` normalises as
  NetworkX does with igraph too; it ignored `normalized`, which only the NetworkX backend applied.
- `calculate_centrality(measure="betweenness")` on a graph with an edge weight of 0 (two
  collinear segments in the dual graph, weighted by angle) computes, instead of failing in
  igraph ("Edge weights must be positive"). A 0 counts as 1e-8 of the total weight: of two
  routes of the same total, the shortest paths are those with fewer edges of weight 0. NetworkX,
  which takes weights of 0 as they are, counts some shortest paths more than once through them
  (1.5 instead of 1 for the middle of three nodes, normalised).
- `calculate_centrality(weight=None)` counts every edge as 1, and the parallel edges of a
  `MultiGraph` as one way between their nodes, as NetworkX does; it failed.
- `compute_3d_sight_lines` takes `MultiPolygon` obstructions; it failed with `AttributeError`.
- **⚠ behaviour** `parse_height`, and so every height the package reads (`known_heights`), reads
  feet and inches (`"40'"`, `"40 ft"`, `"40'6\""`, `"12'5"`, `"40′6″"`, in any case, as OSM tags
  may carry them) and converts them to metres; `"40'"` was 40 m. A number without a unit is in
  metres, as in OSM.
- **⚠ behaviour** `buildings_from_file` reads `base_field` (or a `base` column) as heights are
  read, numbers in strings included (`"12,5 m"`), and a missing or unreadable base is 0, as
  `compute_3d_sight_lines` takes it (`known_bases`). It was copied as it was, NaN included.
- **⚠ behaviour** `classify_land_use` gives a list for a list-like cell, also of one value, and
  a class for a scalar one; a list of one value gave a class. A cell with nothing to classify
  (missing, empty, or blank text) gives a missing value (a list of missing values gave an empty
  list, blank text came back as it was).
- `plot_grid_gdfs_column` and `plot_grid_gdf_columns` draw a grid of one panel (`nrows=1,
  ncols=1`); they failed with `AttributeError`.
- A grid plot of one panel with `legend=True` and user-defined `bins` shows its legend; the
  legend shared by a figure went only on the second panel.
- `plot_gdf` and the grid plots draw `MultiLineString` layers as `LineString` ones, with their
  colours and widths (they came out in one colour, at the default width), and `MultiPoint`
  layers as `Point` ones.
- **⚠ behaviour** `random_colors_list` returns RGB colours unless `hsv=True`, as documented; it
  always returned HSV ones.
- The colorbar of `plot_gdf` and the grid plots labels its ticks with the decimals the most
  precise one needs for three significant figures, the same for all (`0.000 0.010 ... 0.042`,
  `0.00 0.25 ... 1.02`; none from 100 up), instead of one decimal, which showed every tick of a
  range under 0.05 as `0.0` and 0.25 as `0.2`. Its last tick is the maximum (with `>` when
  `cbar_max_symbol=True`, also for a maximum set below the data's through `norm`), and a tick
  within 5% of the range below it is left out, so the two labels no longer overlap.
- The figures use Times New Roman where it is installed, else Liberation Serif, DejaVu Serif or
  matplotlib's `serif`; asked for by name where it was missing (most Linux systems), it made
  matplotlib warn on every text drawn.
- `rand_cmap` takes `seed`: the same seed gives the same colours, without touching NumPy's
  global random state. The categorical maps of `plot_gdf` and the grid plots, and the districts
  of `plot_city_image`, are drawn with a fixed seed, so a figure has the same colours each time.
- Importing cityImage no longer sets pandas' display precision to 3 for the whole session.
- `explore_city_image` escapes the text shown in its tooltips (street names from OSM), which
  folium writes into the page as HTML: a name holding `<` or `&` showed garbled, or ran as
  markup.
- `clean_duplicate_nodes` merges a node only into one at the same point *and* the same `z`
  (before, a duplicate could be mapped to a node above it, on a bridge), and does not modify the
  edges it is given.
- Point maps drawn with a classification `scheme` or by category no longer emit matplotlib's
  "No data for colormapping provided via 'c'" warning once per class (geopandas >= 1.2).
- No calls deprecated by pandas 3 (`inplace=`, `.at` setting a new column) or GeoPandas
  (`unary_union`) are left in `network_topology`, `visibility3d`, `landmarks` and `centrality`.

#### Found by the contract tests

A suite of contract tests (`tests/contracts/`) now runs every public function over a catalogue of
difficult inputs (parallel and loop streets, islands, unnoded crossings, one-way streets, 3D
lines, float noise, empty frames, NaN, Multi* geometries, repeated or non-default indexes, rows in
another order) and, with Hypothesis, over random networks, buildings, rasters and OSM responses,
against oracles written independently. It found the following.

*Networks*

- **⚠ behaviour** `network_from_lines`, `clean_duplicate_nodes` and the rest of the cleaning
  share one notion of "the same point" (coordinates rounded to 1e-10): line ends a float's noise
  apart make one node, the ends are moved onto it, and lines left with no length are dropped.
  Before, such ends made separate nodes, and `clean_network` run twice could change the network
  again.
- `simplify_graph` recomputes the `length` of a merged edge (it kept the first piece's), and
  removes the merged nodes by `nodeID`: on a frame with a plain index it removed other nodes.
- `correct_edge_geometries` finds the nodes by `nodeID` (it used the index) and does not modify
  its input.
- Every cleaning step returns its frames indexed as they came in (by ID, or 0..n-1, never with
  gaps), the index name included.
- **⚠ behaviour** `remove_disconnected_islands` keeps, of components of the same size, the
  longest, then the one with the lowest point; it kept the one with the lowest IDs.
- **⚠ behaviour** Of copies of the same street (`clean_duplicate_edges`, `clean_same_vertices_edges`), the one
  kept is the one with the most attributes, then the first by its values; it was the first by ID
  or row order, so the result (e.g. its `oneway`) depended on the order of the rows.
- **⚠ behaviour** `simplify_graph`: when the pieces of a merged edge tie on an attribute (two
  names over the same length), the value first by its text is kept; it was the first piece's by
  ID, so the merged edge's `name` or `oneway`, and through them which copy of a street mapped
  twice `clean_network` kept, depended on the IDs.
- `consolidate_edges` keeps real loop streets (it dropped them); `consolidate_nodes` takes an
  empty network, and with `consolidate_edges_too=True` drops a consolidated node left without
  edges (it stayed as an orphan).
- `split_line_at_points` ignores points on, or a rounding error from, the line's ends, and
  points repeated or a rounding error from a vertex: it cut pieces of almost no length there.
- **⚠ behaviour** Angles between segments are computed with `atan2` instead of `acos`: exact for
  collinear segments (`acos` gave up to 1e-6 degrees, and so non-zero turns on straight streets).
- **⚠ behaviour** `network_from_osm` gives the edges the `length` of their projected geometry, in
  the CRS units, as every other function does; it kept OSMnx's (metres along the ground, measured
  before projecting), so `clean_network` changed the length of streets it did not touch (by less
  than 0.1% in a UTM CRS, much more in Web Mercator).
- **⚠ behaviour** `network_from_osm`: an edge OSMnx merged from ways of different road types
  takes the most important of them as its `highway` (motorway, trunk, primary, secondary,
  tertiary, unclassified, residential, living_street, the `_link`s, service, track, pedestrian,
  footway, bridleway, cycleway, corridor, path, steps; other types after these); it took the first
  of the list, which depends on the edge's direction, so the same street could be `path` or
  `steps`, `trunk` or `trunk_link`. Its `name` is all the names, in alphabetical order and
  separated by `"; "` as in OSM (`"Bertoldstraße; Stühlingerbrücke"`); it was the first of them.
  `maxspeed`, `lit` and `surface` are likewise all their values, as text (`"30; 50"`, numbers in
  order); they stayed lists, in the order of the edge's direction. `lanes` is the largest number
  of the list; it was the largest as text (`"2"` over `"10"`). `bridge` and `tunnel` are 0 for
  `no` (and `0`, False), as for the barriers; any value counted as one. Found comparing 3.1.0
  and 3.2.0 on Freiburg, Sarajevo and Boston.

*Centrality and districts*

- `calculate_centrality` with igraph keeps the isolated nodes at the end of the graph (it failed
  with `IndexError`/`KeyError`, also on the dual graph of a single street).
- **⚠ behaviour** Closeness is 0 for a node that reaches no other; it was NaN.
- **⚠ behaviour** Districts no longer depend on the order of the rows. `identify_regions` and
  `identify_regions_primal` run Louvain on the graph with its nodes in the order of their
  position, and number the districts by size, then by lowest point; a node takes the district
  most frequent among all its nearest streets or polygons (then the lowest), skipping streets
  without one; `amend_nodes_membership` breaks ties by geometry (larger part, then lowest point;
  between districts with as many neighbours, the nearest, then the lowest label). The partitions
  of a given network change.
- `CityImage.to_file` writes every column: names that a GeoPackage takes for the same (differing
  only in case, as OSM's `fixme` and `FIXME`, or `fid`) get a suffix `_2`, `_3` ..., with a
  warning, and durations and integers beyond int64 are written as text. It failed with
  `FieldError` on such names, and an integer `fid` column vanished silently.

*Barriers*

- **⚠ behaviour** `barriers_along`, `barriers_along_edges` and `along_water` leave out a barrier
  that crosses the street, as their docstrings said; they left out only those touching it. A
  barrier of several rows (one `barrierID`) is judged as one, and listed once.
- **⚠ behaviour** `along_water` keeps `a_rivers` on bridges: the water along the street, except
  the water it crosses. It emptied it.
- **⚠ behaviour** `park_barriers_from_osm_features` keeps the holes of a park wider than 20 m
  (each a ring of its own, of type `"park"`), and `along_within_parks` and the open-space
  districts take a park's area without them: a street in an enclave within a park is not "within"
  it. The holes were filled.

*Schema, buildings and land uses*

- **⚠ behaviour** `validate_nodes_gdf`, `validate_edges_gdf` and `validate_buildings_gdf` report a
  frame whose IDs repeat or are missing as not valid, and the `standardize_*` functions raise a
  `ValueError` saying why; such frames went through.
- `ensure_building_schema_defaults` reads `base` as `known_bases` does (0 where missing).
- **⚠ behaviour** `select_buildings_by_study_area(method="polygon")` without a polygon raises a
  `ValueError`; it returned every building. An empty frame gives an empty copy.
- **⚠ behaviour** `land_use_from_polygons` weighs a land-use polygon identical to a building
  with the others; a shortcut gave the building that polygon's labels only (and none at all when
  it had none), so the result depended on the order of the polygons.
- **⚠ behaviour** `attach_sparse_land_uses` reads list-like cells as lists (they were read as
  text, `"['Retail', 'offices']"`), and orders a building's land uses by weight, then by name; the
  order was that of the rows.
- `buildings_from_osm` returns an empty frame when there is no polygonal building (an empty
  answer, or points only); it failed, with or without `crs`. Without `crs` the empty frame is in
  lon/lat, as an empty network.

*Heights and visibility*

- `assign_building_heights_from_other_gdf` works when no detailed building overlaps a building;
  it failed with `ValueError`.
- `buildings_height_from_dem_dtm` and `assign_height_from_dtm` return the caller's geometry; they
  returned it repaired (`buffer(0)`) and, when the rasters were in another CRS, projected there
  and back.
- **⚠ behaviour** `assign_height_from_dtm` (and so `assign_elevations_from_rasters`) gives a node
  off the raster a NaN `z`; it got the nodata value, or 0 when the raster declares none.
- `compute_3d_sight_lines` with no visible line returns a frame with the columns and dtypes of
  one with lines; it had `geometry` only.
- **⚠ behaviour** `landmark_weight_sensitivity` counts every building tied with the `top_k`-th in
  the top `top_k`; which of them were counted depended on the order of the rows, so
  `top_k_overlap` could be 1 or 0 for the same buildings.

*Plots*

- `plot_gdf` and the grid plots draw frames with a repeated index label, a column with one value
  only or without any (drawn in the grey of a missing category), and frames with no row; they
  failed. `rand_cmap` takes one label (or none).

- A missing value read as text in a few helpers: in land-use tokens NaN, `pd.NA` and `NaT` became
  the labels `nan`, `na` and `nat` (only `None` was skipped); in `buildings_from_osm` a missing
  land-use entry got a share (NaN alone gave `[1.0]`) or shortened `land_uses_overlap` against
  `land_uses`; in `image_of_the_city` a `pd.NA` highway read as a type `NA`; in the district
  partition's node order a NaN `x`/`y` did not fall back to the geometry. `None`, NaN, `pd.NA` and
  `NaT` are now one missing value in all of them, tested by one helper (`_is_missing_scalar`, in
  `data_utils`; it had two copies).

- **⚠ behaviour** `CityImage.to_file` and `StreetNetwork.to_file`: a missing item of a list is
  written as an empty place (`"retail, "`), whether it was `None` or NaN; it was the text `None`
  or `nan`, which reads back as a value. The places are kept, so `land_uses` and
  `land_uses_overlap` stay aligned.

### Documentation

- *Downloading from OpenStreetMap*: what a run downloads, OSMnx's cache, how to use the public
  Overpass servers without being banned, and how to point cityImage at an Overpass instance of
  one's own.
- The notebooks compute the edge betweenness and the angular betweenness of the dual graph with
  igraph (`edge_betweenness_centrality`, `calculate_centrality`) instead of NetworkX: 20 minutes
  less on the Boston networks. The angular betweenness changes a little: igraph counts as equal
  two routes whose angles add up to the same total in a different order, NetworkX keeps one of
  them by the last bit of the sum. On Boston's dual graph, against exact (integer) arithmetic,
  igraph moves 0.13% of the total betweenness, NetworkX 0.73%.

## [3.1.0] — 2026-12-13

### Added

- `CityImageConfig(district_barriers=True)`: the districts stop at the structuring barriers
  (rivers, railways, major roads). The streets crossing a barrier are left out of the partition,
  the district polygons are cut along the barriers, and a node joins a district across a barrier
  only when every street it has crosses one. The barriers are downloaded (or taken from
  `barriers=`) even when `"edges"` is not requested. Off by default.
- `identify_regions`, `identify_regions_primal` and `amend_nodes_membership` take
  `barrier_field` (e.g. `"sep_barr"`): the streets where it is true do not join regions. Without
  it they behave as before.

## [3.0.0] — 2026-11-23

The first release on PyPI since 2.1.1. The changes are listed by kind, then by subject from
*Network cleaning* on.

### Added

- `image_of_the_city(place)` returns the five elements of the Image of the City in one call:
  paths, nodes, edges (barriers), districts and landmarks, as a `CityImage` with `plot()` and
  `to_file()`. It follows Filomena, Verstegen & Manley (2019): nodes from betweenness, paths
  from angular betweenness, districts from angle-weighted modularity on the drive network of the
  same place, landmarks from the global score. Nodes, paths and landmarks are ranked in Lynch's
  ranges (`lynch_class` 1 for the strongest, over 0.75, down to 4; 0 below). `CityImageConfig`
  holds the parameters.
- `plot_city_image(city_image)` maps the five elements on one figure. *(extra: plot)*
- `landmark_weight_sensitivity(buildings)`: perturbs the weights of the global landmark score
  (at random, or one at a time) and measures the stability of the ranking, of the top buildings
  and of the Lynch classes.
- Docs: a Quickstart at the top of the User Guide, a Gallery of cities (Freiburg, Sarajevo,
  Boston), and the one-call API in the API reference. Every User Guide notebook is saved with its
  outputs; `Landmarks_Local_Files` takes the terrain under observers and buildings from a DTM.
- `CityImage.explore()` (`explore_city_image`): an interactive web map of the five elements with
  the symbols of Lynch's legend, black on white: bars and dashes for paths, the comb for edges,
  circles for nodes, star and triangles for landmarks, freehand dotted or hatched districts. One
  layer per Lynch class, switched by its symbol. New `interactive` extra (folium), also in
  `all`.
- Python 3.13 in the CI test matrix and the package classifiers.
- `CITATION.cff`, so GitHub shows how to cite cityImage.
- `CONTRIBUTING.md`, issue forms and a pull request template.
- mypy runs in CI (`[tool.mypy]` in `pyproject.toml`).
- `isovist_measures`: area, compactness, and the occluding edges of one isovist from its
  ray lengths - neighbouring rays stopping at different obstructions, with a jump in length, and
  with the longer ray crossing the line of the shorter one's wall past its end, so a view along a
  wall at a grazing angle is not a corner.

### Changed

- **⚠ behaviour** The default landmark weights are those of Filomena, Verstegen & Manley (2019),
  Table 1: components visual 0.50, structural 0.30, cultural 0.10, pragmatic 0.10; structural
  indexes area 0.30, 2D advance visibility 0.30, neighbours 0.20, road distance 0.20 (they were
  0.25 / 0.35 / 0.10 / 0.30 and 0.40 / 0.00 / 0.30 / 0.30). `LandmarkScoringConfig` searches the
  pragmatic score within 200 m (was 1500 m), as the paper. Pass the old weights to keep the
  old scores.
- `structural_score` is about 6 times faster and `pragmatic_score` about 70 times faster on a
  few hundred buildings, with the same results: they read only the geometries instead of
  copying every attribute column per building, query the spatial index once, and clip the
  visibility rays without unioning the obstructions.
- The package metadata now states the license as GPL-3.0-or-later, as the README already did
  (it said GPL-3.0-only).
- Development status is now Production/Stable.
- The minimum pandas version is now 2.2.2, the first release that works with NumPy 2
  (already required). pandas 2.2.0–2.2.1 fail on import with NumPy 2.
- **⚠ behaviour** `network_from_osm(network_type="walk")` (also `"foot"`, `"pedestrian"`), and so
  the paths and nodes of `image_of_the_city`, downloads the street graph with OSMnx like the
  other network types, with `osm.WALK_FILTER`: OSMnx's walk filter without its
  `sidewalk*=separate` exclusions (a street whose sidewalk is drawn on its own stays) and without
  `motorroad=yes` roads, plus the cycleways with a `foot` tag open to pedestrians. Unclassified,
  `*_link`, service (not private) and trunk roads are now walkable without a `foot` or
  `sidewalk` tag. As for the other network types, each street comes as two edges, one per
  direction, until `clean_network` reduces them, and the edges carry the same metadata columns:
  there is no `ped` column.
- **⚠ behaviour** `compute_3d_sight_lines(distance_along=10)`: target points every 10 m of roof
  outline (was 200 m). At 200 m nine buildings in ten had a single target point, and a building
  seen from one side only could be missed: on Boston's centre 200 m left 326 of 1408 buildings
  unreached that 10–20 m reached. The run takes about 3.5 times as long; pass
  `distance_along=200` for the old sampling.

### Removed

- **⚠ behaviour** The `cityImage.pedestrian` module, with `pedestrian_network_from_osm`,
  `pedestrian_network_from_osm_features` and `filter_pedestrian_osm_features`. Use
  `network_from_osm(network_type="walk")`.

### Fixed

- `clean_network` and `fix_dead_ends` no longer fail when the cleaning leaves no street (a ring
  that merges into one loop street, removed with `self_loops=True`): they return empty layers.
- `simplify_graph` with `nodes_to_keep_regardless` merges a pseudo-node that an edge refers to
  but the nodes frame lacks, as the loop check of `clean_network` expects: the loop ended only
  once no such node was left, so it could run forever.
- `plot_grid_gdf_columns` and `plot_grid_gdfs_column` with one legend for a classified point layer
  no longer fail on recent matplotlib (`'PathCollection' object has no attribute '_legmarker'`);
  the legend markers are sized as before.
- `requirements.txt` left out `osmnx` and `igraph`, which are core: an install from it could not
  download a network, nor compute centrality. `environment.yml`
  now has `folium` (for `explore()`) and `pytest-timeout`.
- `environment.yml` installed the igraph C library (`igraph`) instead of its Python bindings
  (`python-igraph`), so centrality failed in a fresh conda environment.
- The legend of `plot_gdf` no longer reads `_legmarker`, which recent matplotlib versions do not
  have on patch handles (categorical polygon legends raised `AttributeError`).
- Type errors that mypy reports once the type hints of OSMnx and folium are installed: a
  distance-based download now requires its distance explicitly (`_required_distance`).
- `plot_grid_gdfs_column` coloured the categories of a categorical column panel by panel, so the
  same category took different colours in different maps and the single figure legend matched
  only one of them. The colours are now assigned once, over the categories of all the panels;
  geometries with no category are grey, and the legend is drawn even with a single panel.
- The `Landmarks_fromOSM` notebook runs on the current API (land uses from `buildings_from_osm`,
  local component weights summing to 1) and is saved with its outputs.
- `buildings_from_osm(default_land_use="")` no longer fails on a building without OSM land-use
  tags: it gets no land use and no overlap (`[]`, `[]`) instead of a schema error.

### Network cleaning — reworked

The same-vertex, dead-end and pseudo-node steps of `clean_network` were rewritten around one rule:
**parallel streets stay parallel, no node is ever added, and a street is only reduced when it is
mapped more than once.** See the [network topology guide](https://github.com/g-filomena/cityImage/blob/master/docs/network_topology.md)
for a visual walk-through of every case.

#### Added
- `same_vertexes_tolerance` (default `5.0`, CRS units) on `clean_network` and
  `clean_same_vertexes_edges`: the largest Hausdorff distance between two edges joining the same
  nodes for them to count as one street mapped twice.
- `nodes_to_keep_regardless` on `fix_dead_ends`: dead-end peeling stops at these nodes.
- `self_loops` on `clean_duplicate_edges` (default `False`). `clean_network` passes its own
  `self_loops` through.
- `preserve_direction` on `simplify_graph`, passed by `clean_network(preserve_direction=True)`: a
  pseudo-node is kept where merging would lose the direction of a one-way street (one segment
  one-way and the other not, or two one-ways that do not run on from one into the other), so
  `oneway` stays exact on the cleaned edges. Without it, as before, a merged edge takes the
  `oneway` covering most of its length. **⚠ behaviour** With it, `oneway` must read as in
  `dual_gdf` (True/1/"yes" or False/0/"no"/missing): OSM's `-1` or `reversible` raises a
  `ValueError` instead of being cleaned as it was.

#### Changed
- **⚠ behaviour** `clean_same_vertexes_edges` no longer drops the shorter of two edges between
  the same nodes. Edges are grouped as one street when their lengths are within 10 % **and** they
  lie within `same_vertexes_tolerance` of each other; matches chain transitively, and each group
  becomes its middle copy: with an odd number of copies the most central edge as mapped, with an
  even number the centre line of the two most central (a pair is still averaged, as before).
  Different streets between the same two junctions (a crescent and a straight road, the two sides
  of a block) are kept as parallel edges.
- **⚠ behaviour** `clean_network(self_loops=False)` keeps loop streets: a street that leaves a
  junction and returns to it survives as one self-loop edge. `clean_duplicate_edges` used to
  remove every self-loop whatever `self_loops` said. The default, `self_loops=True` (previously
  `False`), removes them, so a call without the argument gives the same result as before.
- **⚠ behaviour** `clean_duplicate_edges` called on its own keeps self-loops unless
  `self_loops=True`.
- **⚠ behaviour** `clean_network` fixes topology (`fix_topology=True`) *before* removing dead ends
  and islands. A street joined to the network only at an un-noded shared vertex was previously
  seen as a dead end or an island and deleted.
- **⚠ behaviour** `fix_dead_ends` removes a dead-end street back to the junction where it meets the
  rest of the network (repeating until none is left), stops at `nodes_to_keep_regardless`, and
  leaves a loop-free component as it is instead of peeling it to nothing.
- `simplify_graph` merges the two segments of a loop street correctly when they share both ends,
  and a merged edge takes, per attribute, the non-null value covering the most length. Column dtypes
  are kept.
- `center_line` averages lines at the same fractions of their length, so lines with different
  vertex counts are averaged whole instead of being truncated to the shorter coordinate list,
  and keeps `z` when every line has it.

#### Fixed
- **⚠ behaviour** Splitting an edge (`fix_fake_self_loops`, which `clean_network` always runs, and
  `fix_network_topology`) no longer rebuilds the nodes from the edge end points. Previously any
  split renumbered every `nodeID` and `edgeID` and dropped node columns other than the
  coordinates, so `nodes_to_keep_regardless` protected the wrong nodes. Existing IDs, columns and
  dtypes are now kept: a split edge keeps its `edgeID` on its first piece, the other pieces get new
  IDs, and a new junction gets the next `nodeID`. A new junction's `z` is interpolated along the
  split edge; its other columns are missing (integer and boolean node columns become nullable).
  Pieces are oriented by the edge's geometry, so an edge stored against its `u`/`v` labels is
  split correctly, and an edge end is matched to its node even when the node's point is off by
  float noise. A vertex repeated at the end of a line no longer yields a zero-length edge.
  When nothing is split, both functions return copies rather than the frames passed in.
- Edges are split at their own vertices, so 3D edges keep their `z`. `fix_network_topology`
  used to fail on 3D edges, and `fix_fake_self_loops` skipped them (it compared coordinates
  including `z`). `fix_fake_self_loops` also no longer needs `x` / `y` node columns.
- `network_from_lines` / `network_from_file` join 3D lines to their nodes (u/v were all NaN), and
  `clean_network` accepts 3D line geometries.
- With `self_loops=True`, a node whose last edge was a removed self-loop is dropped instead of
  being left in the output with no edges.
- Merging segments in `simplify_graph` no longer fails on `int32` (and other non-`int64`)
  attribute columns, and keeps each column's dtype.
- **⚠ behaviour** With pandas 2, a missing text value (a street without a `name`, say) came out of
  `clean_network`, and every function ending in `convert_numeric_columns`, as the string `"None"`
  or `"nan"`; it stays missing now, as it already did with pandas 3.
- User edge columns named `fixing` or `to_fix` are no longer ignored by attribute merging or dropped
  from the output.
- `remove_disconnected_islands` accepts an empty network.
- **⚠ behaviour** `consolidate_nodes(consolidate_edges_too=True)` / `consolidate_edges` recompute
  `length` from the new geometry (it kept the length before consolidation), and keep only the
  first of edges that now run along exactly the same coordinates, either way: a straight street
  and the sidewalk beside it, once their ends are merged. Both were kept, and their dual nodes
  then shared one point, which GeoMason-light merges into one node: on Melbourne, 925 segments
  vanished from the dual graph and 7,703 dual edges were attached to the wrong node.

### Graphs, dual graphs and centrality
- **⚠ behaviour** `graph_fromGDF` keeps the *shortest* of parallel edges (it previously kept
  whichever came last), so shortest-path measures are exact. `multiGraph_fromGDF` keeps all; use
  it for one-way routing, since a two-way street mapped as two opposing one-ways between the same
  nodes keeps only one direction in a `Graph`.
- `graph_fromGDF` and `multiGraph_fromGDF` keep each edge's `u` and `v` as attributes, so the
  direction of a one-way street (`u` → `v`) survives in the undirected graph.
  `multiGraph_fromGDF` keeps parallel streets that share a `key` (`network_from_lines` keys every
  edge 0) instead of keeping the last one read.
- **⚠ behaviour** `dual_gdf` writes one row per pair of adjacent segments, with a new `oneway`
  column: 0 when the move is allowed both ways, 1 when only `u` → `v` is (with `oneway=True`,
  respecting one-way streets; the row points in the allowed direction). `dual_graph_fromGDF`
  stays an undirected `networkx.Graph` whose edges keep the row's `u`, `v` and `oneway`, so a
  model can follow one-way moves. With `oneway=True`, a primal `oneway` of True, 1 or `"yes"` is
  one-way and False, 0, `"no"` or missing is two-way (any case); any other value, such as OSM's
  `-1` or `reversible`, raises a `ValueError` (it was silently misread).
- **⚠ behaviour** `dual_gdf` writes the deflection between two segments in both degrees (`deg`)
  and radians (`rad`); `angle` chose one of them and is now accepted without effect. A dual graph
  can then be weighted by either.
- **⚠ behaviour** `identify_regions` / `identify_regions_primal` raise a `ValueError` when no edge
  of the graph carries the `weight` asked for; python-louvain counted the missing weight as 1, so
  such a partition was topological under the weight's name. The districts notebooks, which ask
  for `weight="rad"` on `dual_gdf`'s output, partitioned topologically for that reason; with `rad`
  always written they are angular.
- `dual_gdf` no longer fails when no two segments meet (a single street), and finds each segment's
  neighbours through the junctions instead of scanning every segment, so its time grows with the
  network rather than with its square (about 9× faster on 2,000 edges).
- With a `Graph`, `append_edges_metrics` gives the parallel streets the graph leaves out (it
  keeps the shortest of each pair) 0, the exact value for shortest-path measures, instead of NaN;
  any other NaN stays. It also takes a `MultiGraph` (`multiGraph_fromGDF`), keyed `(u, v, key)`;
  weighted by length, betweenness is the same on either. `calculate_centrality` accepts a
  `MultiGraph` too.
- `weight_nodes` and `append_edges_metrics` match rows by `nodeID`/`edgeID` rather than by index
  label (a `KeyError`, or extra rows, when the index was not the IDs).

### Buildings and heights
- **⚠ behaviour** One reading of building heights (`known_heights`): a height is a number of
  metres above zero, read from numbers or strings such as `"12 m"` or `"12,5"`; a missing,
  unreadable, zero or negative value is unknown (NaN). The building schema
  (`standardize_buildings_gdf`, and so every building loader and `score_building_components`),
  the landmark scores and the 3D sight lines all read heights this way.
- **⚠ behaviour** `buildings_from_file` drops the buildings whose height is lower than
  `min_height`, as the loader did before the 2.x API refactor; a building without a height is
  kept with a NaN height. A file without a height field no longer gets `min_height` for every
  building: every height is NaN and the landmark scores leave the visual component out. Heights
  are the caller's to supply.
- **⚠ behaviour** `buildings_from_osm` keeps OSM `height` tags only with the new
  `keep_osm_heights=True`. By default every height is NaN and the visual component is left out
  for every building, as before the refactor.
- `gdf_multipolygon_to_polygon` keeps the ID column unless a MultiPolygon is split, so
  `buildings_from_file` keeps the file's building IDs.
- `assign_building_heights_from_other_gdf` gives a detailed building's height to its best match
  only, not to every building it overlaps.

### Landmark scores
- **⚠ behaviour** `visibility_score` gives a building without a height a NaN `fac` and `3dvis`
  (they were 0; a zero or negative height gave a zero or negative facade area), so it stays out
  of their rescaling. `3dvis` is NaN for every building when no building with a height is
  reached by a sight line (none passed, an empty result, or lines to other buildings); it was 0.
  When a building is reached, the others still get 0. It keeps the caller's index.
- **⚠ behaviour** The landmark scores (`score_buildings_global` / `score_buildings_local`,
  `compute_global_scores` / `compute_local_scores`) rescale over known values only: a NaN index
  stays NaN and never moves the other buildings' scale, and a NaN counts as 0 only in the
  weighted sums that follow the rescaling. A building without a height has no visual score
  (`vScore`, and its visual indexes, NaN), which adds nothing to `gScore`/`lScore`; it received a
  NaN score. Every building stays in the output and can be a landmark through its other
  components; drop such buildings beforehand to leave them out. A component (`vScore`,
  `sScore`, `cScore`, `pScore`) and its indexes' `_sc` columns are written only when computed;
  `cScore`/`pScore`/`sScore` were written as 0 without their indexes. The scores never add a
  `height` column. `lScore` is no longer rounded to 3 decimals, so no two buildings tie by
  rounding. Global and local scores share one implementation.
- **⚠ behaviour** `score_buildings_local` / `compute_local_scores` no longer write `sScore_l`
  and `vScore_l`, which were always 0; the local score is `lScore` (and `lScore_sc`).
- **⚠ behaviour** `scaling_columnDF` keeps NaN as NaN when the other values are all equal; it
  returned 0 (1 with `inverse=True`) for them.
- **⚠ behaviour** `cultural_score` gives `cult` NaN for every building when no building has
  anything: no historic layer, no historic element intersecting a building, no `historic` tag
  with `from_OSM=True`, or every `score_column` sum 0; it was 0. When a building has something,
  the others still get 0.
- **⚠ behaviour** `pragmatic_score` gives a building with no other building within
  `search_radius` a `prag` of 1 (as unexpected as can be); it was 0.
- `score_buildings_local` no longer writes into the caller's frame.
- `compute_local_scores` / `score_buildings_local` compute each building's neighbourhood with
  arrays rather than a frame copy per building: the same scores to the last bit (a test compares
  them with the per-building computation), about 50 times faster - 64 s instead of ~53 min on
  25,508 Turin buildings at an 800 m radius.

### 3D visibility
- `compute_3d_sight_lines` computes its chunks in `num_workers` processes, each single-threaded,
  and merges them in chunk order, so the result is the same whatever the number of workers (a test
  compares one with three). The chunks ran one after the other, with only the 2D split threaded,
  which the interpreter lock kept to a few cores: London's 1,710 chunks took 13 h on 70 workers.
  Workers start from a fork server, or spawn, and each receives the inputs once; they are never
  forked from the caller, whose threads could leave a child waiting on a lock. With
  `num_workers=1`, or a single chunk, it runs in the calling process as before.
- **⚠ behaviour** `observer_height` (default `1.6` m) on `compute_3d_sight_lines` and the
  sight-line helpers: sight lines start at eye level (node `z` + `observer_height`) rather than at
  node `z`.
- **⚠ behaviour** Observers stand at node `z` as given: a `z` below -50 is no longer read as DTM
  nodata and moved to 2 (nodata is the DTM reader's to handle, as `assign_height_from_dtm` does
  with `min_valid_elev`). Where some nodes have a `z`, the nodes without one are left out.
  Without elevations (no `z` column, or every value missing) observers stand at 0, the ground of
  a building without a `base`. A warning is logged when only the nodes or only the buildings have
  elevations.
- **⚠ behaviour** `network_from_lines` / `network_from_file` and `network_from_osm` give the nodes
  of a 2D network `z = 0` (ground level, as a building without a `base`) instead of 2, so eyes are
  at `observer_height` above the buildings' ground.
- **⚠ behaviour** `compute_3d_sight_lines` leaves out, as targets and obstructions, the buildings
  without a height (a zero or unreadable one included), and raises a `ValueError` when no
  building has one. A building's `base` is used as given, 0 when missing; it was raised to at
  least 1.0, which put the roofs 1 m high over ground-level observers and moved low-lying terrain.
  Targets are the buildings at least `min_target_height` tall (new argument, default 5 m); they
  were the ones taller than 5 m. The building preparation no longer writes its `base` defaults
  into the caller's frame.
- `compute_3d_sight_lines(max_observer_target_distance=...)` imported scipy, which is not a
  dependency, and failed where it was not installed. The radius query now uses shapely's `STRtree`.
- `compute_3d_sight_lines` writes its chunk files to a temporary subfolder of `tmp_dir` (new
  argument, default the working directory), removed afterwards, instead of leaving them in
  `./sight_lines_tmp`.
- `compute_3d_sight_lines(verbose=True)` logs its progress at INFO on the
  `cityImage.visibility3d` logger instead of printing it, one line each time the progress bar
  advances. `verbose=True` sets that logger to INFO and gives it a console handler when logging is
  not configured, so the progress shows either way. "No visible sight-lines" is logged too.

### 2D visibility
- **⚠ behaviour** 2D advance visibility (`visibility_polygon2d`, `2dvis`) covers the whole ring
  of rays: the slice between the 350° and 0° rays was left out.

### Barriers
- **⚠ behaviour** Roads and railways tagged `tunnel=no` are no longer dropped as tunnels.
- **⚠ behaviour** Park barriers are closed with `buffer(10).buffer(-10)`: the outline stays on the
  park's edge (it used to sit 10 m outside it), and parks less than 20 m apart merge.
- `barrier_osm_feature_tags` requests only the tag values the extractors keep (motorways rather
  than every `highway`, parks rather than every `leisure` feature) and takes `include_primary`,
  `include_secondary` and `keep_light_rail`.
- `barriers_from_osm` now forwards `include_primary` / `include_secondary` to the download query.
- `barriers_from_osm`, `barriers_from_osm_features` and the per-type builders project to the local
  UTM zone when `crs` is None and the input is in longitude/latitude; the barrier rules were
  applied in degrees. Input without a CRS stays in its own units.
- `along_within_parks` no longer writes into the caller's frame.

### Districts

- **⚠ behaviour** `identify_regions` and `identify_regions_primal` partition with NetworkX's
  Louvain method instead of python-louvain, which is no longer a dependency. python-louvain's
  resolution is not monotonic (on the dual graph of central Boston, 84 communities at 0.25, 28 at
  1 and 64 at 4); NetworkX's is (13, 30, 66). At resolution 1 the two partitions have the same
  modularity (0.908 and 0.909 on that graph) but are not identical.
- **⚠ behaviour** `identify_regions` and `identify_regions_primal` take `random_state` (default `0`)
  and pass it as the seed of the Louvain method, so the same input gives the same districts on
  every call. `random_state=None` restores the previous random partition.
- `identify_regions(resolution=...)`, `identify_regions_primal(resolution=...)` and
  `CityImageConfig.district_resolution`: the resolution of the modularity partition (1 by
  default): above 1 more and smaller districts, below 1 fewer and larger.
- `polygonise_partitions(blocks=True)` draws a district as the blocks its streets close, at least
  `min_block_width` (20 m) wide, buffered and closed (`closing`, 50 m), without the streets that
  close no block (bridges, dead ends) or the strips between two carriageways.
- `image_of_the_city` districts:
  - they partition the drive network of a wider area than the study area: `district_place` (with
    `district_download_method`, `district_distance`), such as the city or the metropolitan area
    of the study area (`"Greater London"` for central London), or else the study area widened by
    `district_margin` (1000 m), so that the districts along its edge are not cut by it
    (Filomena, Verstegen & Manley (2019) partitioned the network within 8 km of Boston City Hall
    for paths and nodes within 4 km);
  - the motorways, Lynch's edges, are left out of that network
    (`CityImageConfig.district_excluded_highways`, `("motorway", "motorway_link")` by default).
    This can split it (East Boston is reached by motorway tunnels only): each part is then
    partitioned on its own;
  - they are drawn as the blocks their streets close (`polygonise_partitions(blocks=True)`), not
    as their convex hull, which reached over rivers and over the neighbouring districts. In
    Boston, 1.5 km around the Common, on the drive network of that area alone, the water under
    the districts falls from 0.68 to 0.02 km², and the overlap between districts from 4.5 to
    0.07 km².
- **⚠ behaviour** `amend_nodes_membership` raises a `ValueError`, instead of looping forever, when
  the network is not connected (remove its islands first), is smaller than `min_size_district`,
  has no district of that size, has nodes that cannot be amended, or does not settle within one
  pass per node.
- `districts_to_edges_from_nodes` matches rows by `nodeID` rather than by index label (silently
  wrong districts when the index was not the IDs), and `district_to_nodes_from_edges` falls back
  to the nearest edge anywhere when none is within 100 m.

### Documentation
- New [network topology guide](https://github.com/g-filomena/cityImage/blob/master/docs/network_topology.md):
  every case `clean_network` handles, with diagrams, and how its steps depend on each other.
- This changelog, also in the documentation.
- The example notebooks describe the current cleaning options; the API reference no longer lists
  `obstructions_3d` and `polygon_2d_to_3d`, which stopped being public in 2.1.0.

### Project
- Releases are published to PyPI by `.github/workflows/publish.yml` through trusted publishing when
  a `v*` tag is pushed.
- Regression tests for every change above, including dead ends, parallel and duplicate edges, loop
  streets, pseudo-node simplification, edge splitting, one-way streets, barrier tag queries,
  `center_line`, the dual graph, heights and the landmark scores.
- `clean_network` is checked on the real York, Ontario network (a central subset, and the whole
  town as `slow` tests) against the rules of the guide: no vertex invented except on centre lines,
  no orphan node, no pseudo-node or street mapped twice left, IDs kept, and a second pass changing
  nothing.
- `pytest-timeout` in the `test` and `dev` extras, so a loop that never ends fails its test.
- `tests/test_geomason_contract.py` checks the network layers, after a GeoPackage round trip,
  against what GeoMason-light needs to build the primal and dual graphs: every segment end exactly
  on its own junction, no two junctions (or dual nodes) at one point, single LineStrings, lengths
  equal to the geometry, and a complete dual graph - on York, through five preparation paths.
- The live-OSM tests (`-m network`) use the first Overpass endpoint that answers (the public one,
  then two mirrors), with a 60 s request timeout. A test that cannot reach OSM runs again on
  another endpoint, while one answers, then is reported as skipped, naming the host, rather than
  failed.

## [2.1.1] — 2026-09-26

### Fixed
- `consolidate_nodes` only forms a cluster when every member lies within `tolerance` of every
  other (no more chaining along closely spaced nodes). Clusters are placed at the mean of their
  members, the result no longer depends on row order, and `consolidate_edges` keeps the
  dimensionality (2D/3D) of each edge's geometry.

### Changed
- PyVista and tqdm are no longer dependencies anywhere (environment, CI, docs); the
  `visibility3d` extra is `dask` + `psutil`.
- The 3D visibility progress logger writes one compact, in-place status line.
- Ruff pre-commit configuration added; README logo uses an absolute URL so it renders on PyPI.
- CI actions bumped (`actions/checkout` 7, `codecov/codecov-action` 7, `github/codeql-action` 4,
  `mamba-org/setup-micromamba` 3).

## [2.1.0] — 2026-07-22

### Changed
- 3D sight-line visibility is computed analytically instead of by PyVista mesh ray casting: a
  sight line is obstructed when its 2D projection crosses a building footprint and the line dips
  to or below the roof over that crossing. Candidates are pruned with a vectorised bounding-box
  and vertical test before the exact check.
- `compute_3d_sight_lines` takes `max_observer_target_distance` to limit candidate pairs.
- `obstructions_3d` and `polygon_2d_to_3d` (PyVista-based) are no longer public.
- `structural_score` takes `workers` for parallel 2D visibility; 2D visibility ray clipping is
  vectorised.

### Fixed
- `compute_3d_sight_lines` no longer crashes on large cities (observer chunks were coerced to
  arrays by `np.array_split`).
- 3D sight-line preparation is about 35× faster (lazy per-building extrusion, broadcast distance
  filter, vectorised segment construction).
- `matplotlib.cm.get_cmap` removal handled (`plt.get_cmap`).

### Project
- Offline test suite expanded (coverage ≈ 92 %), Codecov reporting in CI, test fixtures moved from
  Shapefile to GeoPackage.

## [2.0.1] — 2026-07-19

### Fixed
- `regions._graph_from_gdfs` still passed a third positional argument to `graph_fromGDF` after the
  column-parameter removal, which broke the districts stage
  (`amend_nodes_membership` → `_check_disconnected_districts`).

## [2.0.0] — 2026-07-18

A ground-up refactor of the package layout and public API.

### Breaking
- **Fixed schema.** The `nodeID_column` / `edgeID_column` parameters are removed from the network,
  topology, graph and height functions; inputs must use the `nodeID`, `edgeID`, `u`, `v` schema.
  Use the `validate_*` / `standardize_*` helpers to bring other data to it.
- **Module layout.** The old modules (`graph_clean`, `graph_consolidate`, `graph_topology`,
  `graph_load`, `graph_centrality`, `buildings_*`, `land_use_*`, `plot`, `utilities`, …) are
  replaced by `schema`, `adapters`, `io`, `osm`, `pedestrian`, `network`, `network_topology`,
  `graph`, `angles`, `centrality`, `barriers`, `regions`, `landuse/`, `buildings`, `height`,
  `landmarks`, `scoring`, `visibility2d`, `visibility3d` and `plotting/`.
- **Dependencies.** `igraph` and `python-louvain` are core dependencies; the `centrality` and
  `regions` extras are gone. `osmnx` is core. Optional extras are `plot`, `height`,
  `visibility3d` and `all`. Python ≥ 3.10.
- `land_use_field` renamed to `land_uses_raw_field`.

### Added
- Lazy public API: `import cityImage` loads no submodule or heavy dependency until a symbol is used;
  optional dependencies raise an `ImportError` naming the extra to install.
- Pedestrian network filtering from OSM (`pedestrian`), with a `ped` column (`"yes"` /
  `"noEvidence"`) and a `sidewalk_policy` to reconcile separately mapped sidewalks with road
  centrelines.
- `buildings_base_from_dtm` and `assign_elevations_from_rasters`.
- Sphinx documentation on ReadTheDocs (HTML, PDF, EPUB) with notebooks and an autosummary API
  reference; ruff linting/formatting; CI with unit, full-optional and network jobs.

### Changed
- `fix_network_topology` nodes the network only at shared, un-noded vertices, so bridges, tunnels
  and 2D-only crossings are left intact; pseudo-node simplification and network cleaning are
  faster.

### Fixed
- `.loc` lookups by ID in `barriers`, `regions`, `network_topology` and `visibility3d` failed on
  frames with non-contiguous IDs and a plain `RangeIndex` (e.g. GeoPackage reloads).

## Earlier releases

Versions before 2.0.0 were not tagged consistently and their commit history is terse; the list
below records what the repository shows.

| Version | Date | Notes |
| --- | --- | --- |
| 1.2.3 | 2026-05 | Packaging moved to `pyproject.toml`; `buildings_*` and `land_use_*` modules replace `landmarks.py`, `land_use.py` and `visibility.py`. |
| 1.2.2 | 2025-08 | `graph_clean`, `graph_consolidate`, `graph_topology`, `graph_load` and `graph_centrality` replace `clean.py`, `load.py` and `centrality.py`. |
| 1.21 | 2024-07 | `visibility.py` module added; documentation notebooks. |
| 1.10 | 2024-04 | Documentation and notebooks. |
| 1.0 | 2023-06 | `colors.py` added; `simplify_streets`, `simplify_junctions` and `transport_network` modules removed. |
| 0.14 | 2022-01 | Modules include `clean`, `simplify_streets`, `simplify_junctions`, `transport_network`, `barriers`, `regions`, `landmarks`, `land_use`. |
| 0.12 | 2020-06 | Travis CI, requirement fixes. |
| 0.1 – 0.11 | 2019-11 | Initial releases, following Filomena, Verstegen & Manley (2019), *A computational approach to The Image of the City*, Cities 89. |

[Unreleased]: https://github.com/g-filomena/cityImage/compare/v3.2.0...HEAD
[3.2.0]: https://github.com/g-filomena/cityImage/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/g-filomena/cityImage/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/g-filomena/cityImage/compare/v2.1.1...v3.0.0
[2.1.1]: https://github.com/g-filomena/cityImage/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/g-filomena/cityImage/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/g-filomena/cityImage/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/g-filomena/cityImage/releases/tag/v2.0.0
