# Changelog

All notable changes to **cityImage** are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) from 2.0.0 onwards.

Entries marked **⚠ behaviour** change the output of an existing call with the same arguments.

## [4.0.0] — unreleased

### Removed

Everything deprecated in 3.2 and 3.3 is gone: an old name raises Python's `AttributeError`, an
old argument a `TypeError`.

- The old names of renamed functions; use the new ones:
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
  - `identify_regions` → `identify_regions_dual`
  - `clean_same_vertexes_edges` → `clean_same_vertices_edges`, and the arguments
    `same_vertexes_tolerance` → `same_vertices_tolerance` and `same_vertexes_edges` →
    `same_vertices_edges` (in `clean_network`, `StreetNetwork.is_clean`/`clean_problems` and
    `CityImageConfig.clean_kwargs`)
- `multiGraph_fromGDF`: use `graph_from_gdf(..., multi=True)`. `compute_global_scores` and
  `compute_local_scores`: use `score_buildings_global` and `score_buildings_local`
  (`index_weights=`, `component_weights=`, `rescaling_radius=`).
- The top-level names of column names, tag groups, default weights and building blocks: they are
  public in their module only (`ci.schema.NODE_ID`, `ci.landuse.AMENITY_GROUPS`,
  `ci.scoring.DEFAULT_GLOBAL_INDEX_WEIGHTS`, `ci.barriers.road_barriers_from_osm_features`,
  `ci.graph.dual_id_dict`, `ci.network.reset_index_graph_gdfs`, `ci.angles.AngleError`,
  `ci.plotting.kindlmann`); the full list is under 3.2.0.
- Internal names: `Settings`, `get_coord_angle`, `assert_all_polygons`, `downsample_coords`,
  `filter_distance`, `merge_gpkg_chunks_to_gdf`, `obstructions_2d`, `columnError`, `nameError`,
  `Plot`, `MultiPlot`, `plotting.lighten_color`, `plotting.normalize`,
  `plotting.random_colors_list`; `assign_height_from_dtm`, `buildings_base_from_dtm` and
  `buildings_height_from_dem_dtm` (use `assign_elevations_from_rasters`);
  `score_building_components` and `score_cityimage_buildings` (compute the components and
  combine them with `score_buildings_global` or `score_buildings_local`, or use
  `image_of_the_city`).
- Assigning streets and nodes to barriers and districts: `along_water`, `along_within_parks`,
  `barriers_along`, `barriers_along_edges`, `assign_structuring_barriers`,
  `districts_to_edges_from_nodes`, `districts_to_nodes_from_edges`,
  `districts_to_nodes_from_polygons` (and their 3.1 names `district_to_nodes_from_edges`,
  `district_to_nodes_from_polygons`), `amend_nodes_membership`, `find_gateways` and
  `plot_city_image(gateways=...)`. cityImage gives the barriers (`barriers_from_osm`,
  `structuring_barriers`) and the district polygons (`district_polygons`).
- Park barriers: `park_barriers_from_osm_features`, `barriers_from_osm(parks_min_area=...)`,
  `barriers_from_osm_features(parks_gdf=..., parks_min_area=...)` and
  `CityImageConfig(parks_min_area=...)`. Parks are no edges of Lynch's.
- `polygonise_partitions`: use `district_polygons`. `regions_from_dual_partition` and
  `regions_from_primal_partition`: `identify_regions_dual` and `identify_regions_primal` give
  the partitioned streets or nodes.
- `CityImageConfig(district_place=..., district_download_method=..., district_distance=...)`:
  for another area than the study area and `district_margin`, download its drive network and
  give it as `district_nodes` and `district_edges`. `CityImageConfig(district_excluded_highways=...)`:
  the districts' network leaves out `pipeline.DISTRICT_EXCLUDED_HIGHWAYS`.
- `compute_3d_sight_lines(edges_gdf=..., city_name=..., sight_lines_chunk_size=...,
  consolidate=..., consolidate_tolerance=...)`: consolidate the nodes beforehand
  (`consolidate_nodes`) for fewer observers.
- `pragmatic_score(default_land_use=...)` and `LandmarkScoringConfig(pragmatic_default_land_use=...)`:
  a building without a known land use has no pragmatic score.

- `plot_grid_gdfs_column` and `plot_grid_gdf_columns`: use `plot_grid` (below).
- Straightness centrality: `straightness_centrality`, `calculate_centrality(measure="straightness")`
  (now a `ValueError`) and `CityImageConfig(straightness=...)`, with the nodes' `Sc`. Averaged
  over the whole network, it is nearly the same at every node, and no part of the Image of the
  City scores it.

### Changed

- `compute_3d_sight_lines` takes its options by keyword only, after the three frames: a call
  giving `edges_gdf` and `city_name` by position is a `TypeError`, not a misread
  `distance_along`.
- ⚠ behaviour: **`plot_gdf` and `plot_grid` draw with `GeoDataFrame.plot`**, and every keyword
  of it passes through. `plot_gdf(gdf, column=None, *, title, black_background, figsize,
  fontsize, base_map_gdf, base_map_kwds, **kwargs)` keeps 8 of its 28 parameters;
  `plot_grid(gdfs, columns=None, *, ncols=2, share=True, title, titles, black_background,
  figsize, fontsize, **kwargs)` takes a frame or a list of them and a column or a list (several frames
  with one column, one frame with several columns, or pairs), the rows following from `ncols`.
  The old options and what to give instead:
  - `classes` → `k`; `bins=[...]` → `scheme="UserDefined", classification_kwds={"bins": [...]}`;
  - `cbar=True` → `legend=True` (a column of numbers without `scheme` has a colour bar),
    `cbar_shrink` → `legend_kwds={"shrink": ...}`, `cbar_min_max` →
    `legend_kwds={"ticks": [min, max]}`; `cbar_ticks` and `cbar_max_symbol` are gone;
  - `geometry_size` → `markersize` (points) or `linewidth` (lines); `geometry_size_column` and
    `geometry_size_factor` → `markersize` as a column name or one value per row (e.g.
    `0.4 * np.exp(values * 5.5)` for the old exponential scaling);
  - `base_map_color`, `base_map_alpha`, `base_map_geometry_size`, `base_map_zorder` →
    `base_map_kwds={"color": ..., "alpha": ..., "linewidth"/"markersize": ..., "zorder": ...}`
    (the map is drawn at `zorder` 1, the base map at 0);
  - `main_title` → `title`; `nrows` and `axes_frame` are gone (`fig.axes[0].set_axis_on()`).

  A column of numbers without `scheme` is coloured on a continuous scale, as in geopandas; it was
  coloured by category, one random colour per value. Rows without a value are not drawn, unless
  `missing_kwds` says how. The panels of a grid share one scale: a category or class has one
  colour in every panel, the classes of a `scheme` are those of the values of all the panels
  together (each panel classified its own), and `legend=True` gives one legend or colour bar for
  the figure; with `share=False` each panel has a scale and a legend of its own, as
  `plot_grid_gdf_columns` had. cityImage keeps its style: the background, the serif title and legend, the colour
  bar ending at the maximum, Kindlmann's colour map for numbers and a random one for categories
  when no `cmap` is given, the larger values drawn over the smaller, a column without any value
  drawn grey.

## [3.3.0] — 2026-12-25

The first release on PyPI and conda-forge since 3.1.0: it brings the changes of 3.2.0 too.

### Added

- `district_polygons(edges_gdf, column, area)`: the districts of a partition of the streets, as
  the union of the Voronoi cells of their streets' centroids, cut to `area`, which they tile.
- `image_of_the_city(district_nodes=..., district_edges=...)`: the network the districts
  partition (e.g. a city's drive network), given instead of downloaded; it is cleaned and its
  motorways left out as a downloaded one, so several runs can share it.
- `structuring_barriers(barriers_gdf)`: the barriers that separate the parts of a city (all but
  the parks of a layer that holds them), the ones the districts use and so the ones to draw
  with them.
- `CityImage.district_streets`: the streets the districts partition, each with its partition
  (missing for a street left out). Not a layer: neither written nor read back.
- `barriers_from_osm_features(area=...)` and `water_barriers_from_osm_features(area=...)`: the
  area the features were downloaded over, which tells where the sea is (on the coastline's
  right, as OSM draws it). The barriers stop at its edge, which is no shore: OSM gives whole a
  way or a surface reaching beyond it (a motorway, a railway, a river's surface or axis), and
  these are cut to the area (the park barriers of the deprecated arguments are left whole).
  `barriers_from_osm` downloads over the polygon OSMnx builds from the query (the place's, the
  square around a point or an address) and passes it on. Without it the coastline is the shore
  where it meets land, and so it is where it stops within the area (an error in OSM, the edge
  of an extract) and tells neither side: no part of the area is taken for sea there.
- `validate_nodes_gdf`, `validate_edges_gdf` and `validate_buildings_gdf` (and so `StreetNetwork`
  and the `standardize_*` functions) warn when a frame with rows is in a CRS that does not
  measure in metres.

### Changed

- **⚠ behaviour** `image_of_the_city` draws the districts with `district_polygons` over the study
  area, which they tile; a partition too small to keep gives its area to its neighbours. The
  districts are MultiPolygons. They were drawn from the blocks, and left gaps.
- **⚠ behaviour** `image_of_the_city` assigns nothing to the streets and nodes: the nodes have no
  `district` (nor `gateway`) column and the paths no `sep_barr`. Assigning streets and nodes to
  barriers and districts is PedSimCity's; the district a node lies in is a spatial join with
  `img.districts`.
- **⚠ behaviour** A building with no valid terrain cell under its footprint, as where a DTM
  leaves out the buildings (the Dutch AHN's does), takes as `base` the terrain of a ring around
  it, 5 m or two cells wide (`assign_elevations_from_rasters`); its base and height were NaN.
- **⚠ behaviour** `image_of_the_city`'s districts leave out the water: the study area is split
  along the water barriers (rivers, lakes, the coastline), and the pieces where no node lies (not counting
  nodes on bridges) go, such as lakes, ponds and the sea. A river mapped by its axis alone has
  nodes on both banks and stays. When the barriers are downloaded, the water area their water
  barriers bound (rivers, canals, lakes, docks and the sea, see below) is left out too, even
  where the nodes of a pier or a floating dock lie in it. Railways and roads act on the partition only
  (`district_barriers`), not on the district polygons.
- **⚠ behaviour** Water barriers are edges between water and land, as in Lynch: the shore of
  one water area (`water_barriers_from_osm_features`, and so `barriers_from_osm_features`,
  `barriers_from_osm` and `image_of_the_city`). The area joins the surfaces of rivers and canals
  (`natural=water` with `water=river`, `riverbank` or `canal`), the lakes over `lakes_area`, the
  docks (`waterway=dock`, now downloaded with the waterways), the rivers and canals mapped as
  lines only (`waterway`, a lock among them), as water 10 m wide, and, with `area`, the sea.
  Islands under 1 ha are water, and so is a gap under 50 m between waters (a dam, a lock's
  gates, surfaces mapped apart at a bridge, a narrower pier). A river whose surface is mapped is
  a barrier along its banks: its axis (`waterway`), which was the barrier, adds nothing there;
  a river mapped by its axis alone is a barrier along both sides of water 10 m wide. The
  coastline drawn across a river's mouth is no barrier.
- **⚠ behaviour** `lakes_area` defaults to 50 000 m² (5 ha), was 1000 m²: ponds and lagoons are
  not edges (`water_barriers_from_osm_features`, `barriers_from_osm_features`).
- **⚠ behaviour** Parks are no barriers, as they are no edges of Lynch's: `barriers_from_osm`
  downloads none, `barrier_osm_feature_tags` asks for none, so `barriers_from_osm_features` and
  `image_of_the_city`'s `edges` hold none. Park barriers are PedSimCity's (`w_parks`); see
  Deprecated. `explore()` and `plot_city_image` draw the structuring barriers only
  (`structuring_barriers`), so the parks of a layer of one's own are not drawn.
- **⚠ behaviour** In the combined layer (`barriers_from_osm`, `barriers_from_osm_features`) a
  road or a railway is a barrier on land only: its stretch over the water area, on a bridge
  across a river, is not one (the edge there is the shore); a bridge over land, a viaduct, still
  is. `road_barriers_from_osm_features` and `railway_barriers_from_osm_features`, which see no
  water, keep it.
- `explore()` draws the edges along the axes of the structuring barriers, in a band 24 m wide:
  barriers nearer each other than 60 m are one edge, drawn along the line between them (two
  carriageways of a road, a railway's tracks, a road along a river's bank, the two shores of a
  narrow river), whatever their kinds; a stub under 100 m and a part reaching less than 300 m (a
  fragment between two tunnels, a short stretch of canal) are not drawn. The band was drawn
  around every barrier as mapped. Only the drawing changes: the layer keeps every barrier as it
  is. `plot_city_image` draws its dashed edges along the same lines. The districts are pale
  tints, deepening towards their core, a different one for neighbours, instead of dots and
  hatching, which mixed with the hatching of the edges; where two given district polygons
  overlap, the overlap is left out of both (it went to the district of the nearest node).
- **⚠ behaviour** `3dvis` divides each sight-line measure by its largest value over the buildings
  reached, instead of rescaling it min-max: only a building no sight line reaches scores 0.
- The landmark notebooks use the package's default weights.
- With `nodes` and `edges` given, no place and `CityImageConfig(district_place=...,
  district_barriers=True)`, the barriers that bound the districts are downloaded over the district
  area (none were downloaded, so they bounded nothing).
- Secondary roads, when included (`include_secondary=True`,
  `CityImageConfig(include_secondary_barriers=True)`), are structuring barriers, as in 3.1.0
  (not in 3.2.0); they keep `barrier_type="secondary_road"`.
- **⚠ behaviour** `park_barriers_from_osm_features` (deprecated, see below) gives each park
  a barrier of its own (one row: its outline, its holes wider than 20 m included); parks less
  than 20 m apart merged into one, and a street between them was within it (`w_parks`).
  `along_within_parks` takes each park's area from its own outline: a park within another is in
  it, not a hole of it.
- `dual_gdf`, `dual_graph_from_gdf` and `compute_3d_sight_lines` are faster, with the same
  results.

### Deprecated

Each works until 4.0, with a `FutureWarning`.

- `amend_nodes_membership`, `find_gateways` and `plot_city_image(gateways=...)`: amending the
  districts of a network's nodes and finding gateways are PedSimCity's.
- `along_water`, `along_within_parks`, `barriers_along`, `barriers_along_edges`,
  `assign_structuring_barriers`, `districts_to_edges_from_nodes`, `districts_to_nodes_from_edges`
  and `districts_to_nodes_from_polygons`: assigning streets and nodes to barriers and districts is
  PedSimCity's.
- `park_barriers_from_osm_features`, `barriers_from_osm(parks_min_area=...)`,
  `barriers_from_osm_features(parks_gdf=..., parks_min_area=...)` and
  `CityImageConfig(parks_min_area=...)`: parks are no edges of Lynch's; park barriers are
  PedSimCity's. A `parks_min_area` given to `barriers_from_osm` or `CityImageConfig` still
  downloads the parks with the barriers.
- `polygonise_partitions`: use `district_polygons`.
- `regions_from_dual_partition` and `regions_from_primal_partition`: `identify_regions_dual` and
  `identify_regions_primal` give the partitioned streets or nodes.
- `identify_regions` is renamed `identify_regions_dual`, beside `identify_regions_primal`.
- `assign_height_from_dtm`, `buildings_base_from_dtm` and `buildings_height_from_dem_dtm` are
  internal: `assign_elevations_from_rasters` does every raster step.
- `score_building_components` and `score_cityimage_buildings` are internal: compute the
  components and combine them with `score_buildings_global` or `score_buildings_local`, or use
  `image_of_the_city`.
- `CityImageConfig(district_place=..., district_download_method=..., district_distance=...)`:
  the districts partition the drive network of the study area and `district_margin`; for
  another area, download its drive network and give it as `district_nodes` and
  `district_edges`.
- `compute_3d_sight_lines(edges_gdf=..., city_name=..., sight_lines_chunk_size=...,
  consolidate=..., consolidate_tolerance=...)`: consolidate the nodes beforehand
  (`consolidate_nodes`) for fewer observers; the rest is cityImage's. `edges_gdf` and
  `city_name` are no longer required.
- `Plot` and `MultiPlot` (internal to `plot_gdf` and the grid plots), and
  `plotting.lighten_color`, `plotting.normalize`, `plotting.random_colors_list` (unused).
- `CityImageConfig(district_excluded_highways=...)`: the districts' network leaves out
  `pipeline.DISTRICT_EXCLUDED_HIGHWAYS` (`motorway`, `motorway_link`); the values given are
  still left out instead.

### Removed

- **⚠ behaviour** `isovist_measures` (3.0.0): the measures of one isovist (area, compactness,
  occluding edges) are no part of the Image of the City; `visibility_polygon2d` stays.
- `CityImageConfig(open_space_districts=...)` (3.2.0, on GitHub only): the parks have no part in
  the districts.
- **⚠ behaviour** `CityImageConfig(district_network=...)`: the districts always partition a drive
  network, downloaded (over the place and `district_margin`) or given (`district_nodes`,
  `district_edges`). With neither, they are not computed, with a warning; they partitioned the
  paths network, as `district_network="same"` did.

### Fixed

- `explore()` writes every fill pattern in the page before the layers that use it: the edges'
  band was drawn without its hatching.
- `features_from_osm` and `network_from_osm`, and so every download of `barriers_from_osm`,
  `buildings_from_osm` and `image_of_the_city`, raise a `RuntimeError` when the server answers
  without data (a busy Overpass sends a page that is not JSON); they returned an empty layer, so
  a city could be built without its barriers or buildings. An area with nothing to download
  still gives an empty layer.
- `assign_building_heights_from_other_gdf` takes a detailed layer without `base_field` (heights
  alone): the bases are then NaN. It raised `KeyError`.

## [3.2.0] — 2026-12-21

Tagged on GitHub only: on PyPI and conda-forge these changes come with 3.3.0.

### Added

- `CityImageConfig(centrality_margin=...)`: metres added around the study area for the
  centralities of nodes and paths (`Bc`, `Sc`, `Ab`), which on the study area alone are inflated
  in its centre and deflated at its edge. The wider network is downloaded and cleaned too; the
  study area's nodes and paths take its values and are otherwise unchanged; scores are rescaled
  and ranked over the study area. 0 by default.
- `edge_betweenness_centrality`: the edge betweenness of a NetworkX graph, computed with igraph,
  with the values and keys of `networkx.edge_betweenness_centrality` (ready for
  `append_edges_metrics`). Values differ from NetworkX's only where shortest paths tie under
  rounding, and with weights of 0 (see *Fixed*).
- `barriers_along_edges`: the barriers along every street segment at once, as a Series, by the
  rule of `barriers_along`.
- `CityImageConfig(open_space_districts=True)`: every park of at least `parks_min_area` is a
  district of its own (`open_space` True), cut out of the others; the nodes in a park take its
  district. The parks are those of the barriers. Off by default.
- `StreetNetwork`: a street network's nodes and edges, checked when made. It refuses
  (`SchemaError`) missing, repeated or non-integer IDs, a `u` or `v` that is not a node, an edge
  that does not start and end exactly on its nodes' points, geometries other than Points and
  LineStrings, and frames without a CRS or in different ones. It keeps copies indexed by ID, with
  `x`/`y` and `length` from the geometry. `is_clean(**options)` tells whether `clean_network`
  with those options would leave it as it is, `clean_problems(**options)` which step would change
  what. `from_lines`, `from_osm`, `from_file` and `to_file` make and write one; unpacking gives
  the two frames (`nodes, edges = network`).
- The cleaning steps (`clean_network` and each of its steps, `correct_edge_geometries`,
  `consolidate_nodes`), `districts_to_nodes_from_edges` and `districts_to_edges_from_nodes` take a
  `StreetNetwork` in place of `(nodes_gdf, edges_gdf)` and answer with one; `graph_from_gdf` and
  `dual_gdf` take one too.
- `CityImage.from_file`: reads what `CityImage.to_file` writes, each element from its layer
  (`None` where there is none), lists as lists, `paths` and `nodes` indexed by ID, and
  `metadata`. Its `config` is `None`; the configuration's text is in the layer metadata
  (`cityImage_config`). `StreetNetwork.from_file` reads lists back too.
- `graph_from_gdf(..., multi=True)`: a `MultiGraph` of every street, parallel ones included.
- CI tests the lowest versions of the dependencies that `pyproject.toml` allows
  (`minimum-deps`).

### Changed

- **⚠ behaviour** `fac` (the facade area of the visual score) is the height times the side of the
  building's minimum rotated rectangle facing its nearest street: `visibility_score` takes
  `edges_gdf`, and `score_building_components` and `image_of_the_city` pass it their streets.
  Without streets, the rectangle's shorter side. It was the shorter side of the bounding box,
  which changed as a building turned.
- **⚠ behaviour** An unknown land use has no pragmatic score. A missing or empty `land_uses`
  list, and an entry missing, empty or `"unknown"`, is no land use: the building's `prag` and
  `pScore` are NaN and it adds nothing to its neighbours' shares (an isolated building is still 1).
  It was read as `"unclassified"`. `buildings_from_osm` no longer labels a building without
  land-use tags `"residential"`.
- **⚠ behaviour** Landmark scores: the weighted sums (`gScore`, `lScore`, and components of several
  indexes, as `sScore`) skip an unknown term instead of counting it as 0, and are NaN where no
  term is known. No score code turns an unknown into 0.
- **⚠ behaviour** `cultural_score(score_column=...)`: a missing or non-numeric score is unknown
  and skipped (the number is logged); a building whose historic elements all lack one is NaN, a
  building with none is 0.
- **⚠ behaviour** `image_of_the_city`: every district is its part within the study area (the hull
  of the nodes); the partition still runs on the wider district network.
- **⚠ behaviour** cityImage works in metres. Every `crs` that chooses the CRS to work in
  (`features_from_osm`, `network_from_osm`, `buildings_from_osm`, `barriers_from_osm`,
  `barriers_from_osm_features` and the four `*_barriers_from_osm_features`, `network_from_file`,
  `buildings_from_file`, `network_from_lines`, `image_of_the_city`) takes `None`, for the local
  UTM zone, or a CRS projected in metres; degrees, feet and world Mercator projections
  (EPSG:3857, EPSG:3395) raise a ValueError before anything is downloaded or read. With
  `crs=None`, barriers and `image_of_the_city` project input in such a CRS to its UTM zone.
- **⚠ behaviour** `simplify_graph` (and so `clean_network`) keeps every `name`, `maxspeed`, `lit`
  and `surface` of the segments it merges, joined by `"; "` (`"Via Roma; Via Po"`), as
  `network_from_osm` does; it kept the value covering the most length, as the other columns do.
- **⚠ behaviour** `CityImage.to_file` and `StreetNetwork.to_file` write a list as JSON (it was
  comma-separated text); files written before read back as text. `CityImage.to_file` also stores
  `metadata` and the configuration in each layer's metadata.
- `barriers_from_osm`, and so `image_of_the_city`, download every barrier kind in one Overpass
  query, with the same barriers: a full `image_of_the_city` sends five queries.
- `along_water`, `along_within_parks`, `assign_structuring_barriers`, `barriers_along` and
  `compute_3d_sight_lines` are much faster, with the same results but for the fixes under
  *Fixed*. `barriers_along` no longer uses its `edges_gdf_sindex` argument.
- `explore()` draws the barriers as one hatched band, so barriers side by side join instead of
  overlapping.
- Minimum versions, the lowest that work with `numpy>=2.0`: `rasterio>=1.4`, `folium>=0.15`,
  `matplotlib>=3.8.4`, `pyproj>=3.5`.

### Deprecated

Every deprecated name works until 4.0, with a `FutureWarning` that says what to use.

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
  has no pragmatic score; the argument still labels such buildings.

### Fixed

*Networks*

- **⚠ behaviour** `dual_gdf` measures the angle with a loop street (both ends at one junction)
  along its segment at the junction, as the mean of the turns at its two ends; it was 0, so a
  loop drew the angular shortest paths. Loops are removed by default
  (`clean_network(self_loops=True)`).
- **⚠ behaviour** Angles between segments are computed with `atan2`: exact for collinear
  segments, where `acos` gave turns of up to 1e-6 degrees.
- **⚠ behaviour** `network_from_lines`, `clean_duplicate_nodes` and the rest of the cleaning share
  one notion of the same point (coordinates rounded to 1e-10): line ends a float's noise apart
  make one node, and lines left with no length are dropped.
- `clean_duplicate_nodes` merges a node only into one at the same point and the same `z` (not
  one above it, on a bridge), and does not modify the edges it is given.
- `simplify_graph` recomputes the `length` of a merged edge, and removes the merged nodes by
  `nodeID` (on a plain index it removed others).
- **⚠ behaviour** `simplify_graph`: when the pieces of a merged edge tie on an attribute, the
  value first by its text is kept, whatever the IDs.
- **⚠ behaviour** Of copies of the same street (`clean_duplicate_edges`,
  `clean_same_vertices_edges`), the one kept has the most attributes, then comes first by its
  values, whatever the order of the rows.
- **⚠ behaviour** `remove_disconnected_islands` keeps, of components of the same size, the
  longest, then the one with the lowest point, whatever the IDs.
- `correct_edge_geometries` finds the nodes by `nodeID` and does not modify its input.
- Every cleaning step returns its frames indexed as they came in, the index name included.
- `consolidate_edges` keeps real loop streets; `consolidate_nodes` takes an empty network, and
  with `consolidate_edges_too=True` drops a consolidated node left without edges.
- `split_line_at_points` ignores points on, or a rounding error from, the line's ends and
  vertices.
- **⚠ behaviour** `network_from_osm` gives the edges the `length` of their projected geometry, as
  every other function does (it kept OSMnx's length along the ground).
- **⚠ behaviour** `network_from_osm`, on an edge OSMnx merged from several ways: `highway` is the
  most important of their road types (`network._HIGHWAY_ORDER`), `name` all the names in
  alphabetical order joined by `"; "`, `maxspeed`, `lit` and `surface` all their values as text,
  `lanes` the largest number; `bridge` and `tunnel` are 0 for `no` (and `0`, False). They
  depended on the edge's direction, or stayed lists.

*Centrality and districts*

- **⚠ behaviour** `calculate_centrality(measure="betweenness", normalized=True)` normalises with
  igraph too, as NetworkX does.
- `calculate_centrality(measure="betweenness")` takes edge weights of 0 (two collinear segments
  of the dual graph, weighted by angle), counted as 1e-8 of the total weight.
- `calculate_centrality(weight=None)` counts every edge as 1, and parallel edges as one way
  between their nodes, as NetworkX does.
- `calculate_centrality` with igraph keeps the isolated nodes.
- **⚠ behaviour** Closeness is 0 for a node that reaches no other (it was NaN).
- **⚠ behaviour** Districts do not depend on the order of the rows: `identify_regions` and
  `identify_regions_primal` run Louvain on the nodes in order of position, and number the
  districts by size, then by lowest point. The partitions of a given network change.
- **⚠ behaviour** With `CityImageConfig(district_barriers=True)` and a district network wider
  than the study area, the barriers are downloaded over that area (they were downloaded around
  the study area only, so beyond it the partition crossed rivers, railways and major roads).
  `edges` keeps the barriers within the study area.

*Barriers*

- **⚠ behaviour** `road_barriers_from_osm_features(include_secondary=True)`, and so
  `barriers_from_osm` and `CityImageConfig(include_secondary_barriers=True)`, give secondary
  roads `barrier_type="secondary_road"`, which is not structuring (`sep_barr`); they were
  `"road"`.
- **⚠ behaviour** `barriers_along`, `barriers_along_edges` and `along_water` leave out a barrier
  that crosses the street, as documented (they left out only those touching it); a barrier of
  several rows (one `barrierID`) is judged and listed once.
- **⚠ behaviour** `along_water` keeps `a_rivers` on bridges: the water along the street, but
  the water it crosses.
- **⚠ behaviour** `park_barriers_from_osm_features` keeps the holes of a park wider than 20 m
  (rings of type `"park"`), and `along_within_parks` and the open-space districts take a park
  without them.

*Buildings, heights and land uses*

- **⚠ behaviour** `buildings_height_from_dem_dtm`, `buildings_base_from_dtm` and
  `assign_elevations_from_rasters` leave the raster's nodata cells, and cells below
  `min_valid_elev`, out of `base` and `height`; a building over invalid cells only has NaN.
- **⚠ behaviour** `assign_height_from_dtm` (and so `assign_elevations_from_rasters`) gives a node
  off the raster a NaN `z` (it got the nodata value, or 0).
- **⚠ behaviour** `parse_height`, and so every height read (`known_heights`), converts feet and
  inches (`"40'"`, `"40 ft"`, `"40'6\""`, `"40′6″"`) to metres; a number without a unit is in
  metres, as in OSM.
- **⚠ behaviour** `buildings_from_file` reads `base_field` (or a `base` column) as heights are
  read, and a missing or unreadable base is 0 (`known_bases`); `ensure_building_schema_defaults`
  reads `base` the same way.
- **⚠ behaviour** `structural_score` keeps the courtyards of 3D buildings when it drops their z.
- `assign_building_heights_from_other_gdf` works when no detailed building overlaps a building.
- `buildings_height_from_dem_dtm` and `assign_height_from_dtm` return the caller's geometry,
  neither repaired nor reprojected.
- `buildings_from_osm` returns an empty frame when there is no polygonal building.
- **⚠ behaviour** `select_buildings_by_study_area(method="polygon")` without a polygon raises a
  `ValueError` (it returned every building).
- **⚠ behaviour** `validate_nodes_gdf`, `validate_edges_gdf` and `validate_buildings_gdf` report
  repeated or missing IDs as not valid, and the `standardize_*` functions raise a `ValueError`.
- **⚠ behaviour** `classify_land_use` gives a list for a list-like cell, even of one value, and a
  class for a scalar; a cell with nothing to classify gives a missing value.
- **⚠ behaviour** `land_use_from_polygons` weighs a land-use polygon identical to a building
  with the others, whatever the order of the polygons.
- **⚠ behaviour** `attach_sparse_land_uses` reads list-like cells as lists, and orders a
  building's land uses by weight, then by name.
- `None`, NaN, `pd.NA` and `NaT` are one missing value everywhere (land-use tokens and shares,
  highway types, the districts' node order).

*Visibility and scores*

- `compute_3d_sight_lines` takes `MultiPolygon` obstructions, and with no visible line returns a
  frame with the columns and dtypes of one with lines.
- **⚠ behaviour** `landmark_weight_sensitivity` counts in the top `top_k` every building tied
  with the `top_k`-th, whatever the order of the rows.

*Files and plots*

- `CityImage.to_file` writes every column: names a GeoPackage takes for the same (differing only
  in case, or `fid`) get a suffix `_2`, `_3` ..., with a warning, and durations and integers
  beyond int64 are written as text.
- `plot_gdf` and the grid plots draw a grid of one panel, with its legend; `MultiLineString` and
  `MultiPoint` layers as `LineString` and `Point` ones; frames with a repeated index label, a
  column with one value or none, and frames with no row.
- **⚠ behaviour** `random_colors_list` returns RGB colours unless `hsv=True`, as documented.
- The colorbar labels its ticks with the decimals three significant figures need, the same for
  all; its last tick is the maximum (with `>` when `cbar_max_symbol=True`), and a tick too close
  to it is left out.
- The figures use Times New Roman where it is installed, else Liberation Serif, DejaVu Serif or
  matplotlib's `serif`, without a warning on every text.
- `rand_cmap` takes `seed`, without touching NumPy's global random state; the categorical maps
  and the districts of `plot_city_image` use a fixed seed, so a figure keeps its colours.
- Point maps drawn by class or category no longer warn once per class.
- `explore_city_image` escapes the text of its tooltips (street names from OSM).
- Importing cityImage no longer sets pandas' display precision.
- No calls deprecated by pandas 3 or GeoPandas are left.

### Documentation

- *Downloading from OpenStreetMap*: what a run downloads, OSMnx's cache, how to use the public
  Overpass servers without being banned, and how to point cityImage at an Overpass instance of
  one's own.
- The notebooks compute the edge betweenness and the angular betweenness of the dual graph with
  igraph (`edge_betweenness_centrality`, `calculate_centrality`). The angular betweenness changes
  a little, where routes tie under rounding.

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

[3.3.0]: https://github.com/g-filomena/cityImage/compare/3.2.0...v3.3.0
[3.2.0]: https://github.com/g-filomena/cityImage/compare/v3.1.0...3.2.0
[3.1.0]: https://github.com/g-filomena/cityImage/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/g-filomena/cityImage/compare/v2.1.1...v3.0.0
[2.1.1]: https://github.com/g-filomena/cityImage/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/g-filomena/cityImage/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/g-filomena/cityImage/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/g-filomena/cityImage/releases/tag/v2.0.0
