.. _api_ref:

cityImage API reference
=======================

This page documents the public API. cityImage leaves file reading and CRS
handling to GeoPandas, OpenStreetMap downloads to OSMnx, graph algorithms to
NetworkX and igraph, raster sampling to rasterio and
rasterstats, the parallel 3D sight lines to Dask and static plots to Matplotlib
and mapclassify. The functions listed here are cityImage's own: networks,
barriers, regions, land use, landmarks, visibility and scores. Internal helpers
are not listed.

.. currentmodule:: cityImage

The Image of the City in one call
---------------------------------

``image_of_the_city`` chains the steps below into the five elements of Lynch's
Image of the City. ``explore_city_image`` needs the ``interactive`` extra,
``plot_city_image`` the ``plot`` extra.

.. autosummary::
   :toctree: api/

   image_of_the_city
   CityImage
   CityImageConfig
   explore_city_image
   plot_city_image
   landmark_weight_sensitivity

Schema and adapters
-------------------

.. autosummary::
   :toctree: api/

   SchemaError
   ensure_building_schema_defaults
   validate_nodes_gdf
   validate_edges_gdf
   validate_buildings_gdf
   standardize_nodes_gdf
   standardize_edges_gdf
   standardize_buildings_gdf
   standardize_cityimage_inputs

IO and OSM bridge API
---------------------

These helpers preserve cityImage output schemas while delegating acquisition and
file IO to GeoPandas and OSMnx.

.. autosummary::
   :toctree: api/

   network_from_file
   buildings_from_file
   features_from_osm
   network_from_osm
   buildings_from_osm
   barriers_from_osm
   network_from_lines

Street networks
---------------

``StreetNetwork`` holds a network's nodes and edges and refuses, when it is
made, a pair that does not form a network. Every function that takes
``(nodes_gdf, edges_gdf)`` takes a ``StreetNetwork`` too, and then answers with
one.

.. autosummary::
   :toctree: api/

   StreetNetwork

Buildings
---------

.. autosummary::
   :toctree: api/

   select_buildings_by_study_area

Graph semantics
---------------

.. autosummary::
   :toctree: api/

   graph_from_gdf
   multigraph_from_gdf
   dual_gdf
   dual_graph_from_gdf
   gdfs_from_graph
   node_degrees

Network topology
----------------

.. autosummary::
   :toctree: api/

   clean_network
   simplify_graph
   clean_duplicate_nodes
   clean_duplicate_edges
   clean_same_vertexes_edges
   fix_dead_ends
   fix_fake_self_loops
   fix_network_topology
   remove_disconnected_islands
   correct_edge_geometries
   consolidate_nodes
   consolidate_edges

Centrality
----------

Centrality wrappers keep cityImage node/edge output semantics while delegating
centrality algorithms to graph libraries.

.. autosummary::
   :toctree: api/

   calculate_centrality
   edge_betweenness_centrality
   reach_centrality
   straightness_centrality
   weight_nodes
   append_edges_metrics

Barriers
--------

Barrier helpers convert roads, waterways, coastlines, railways, and parks into
the Lynchian ``edge`` semantics used by cityImage.

.. autosummary::
   :toctree: api/

   barriers_from_osm_features
   along_water
   along_within_parks
   barriers_along
   barriers_along_edges
   assign_structuring_barriers

Regions and districts
---------------------

.. autosummary::
   :toctree: api/

   identify_regions
   identify_regions_primal
   regions_from_dual_partition
   regions_from_primal_partition
   polygonise_partitions
   districts_to_nodes_from_edges
   districts_to_edges_from_nodes
   districts_to_nodes_from_polygons
   amend_nodes_membership
   find_gateways

Land use
--------

Land-use functions cover OSM-derived land-use semantics and sparse/non-OSM
attribute workflows.

.. autosummary::
   :toctree: api/

   classify_land_use
   classify_raw_land_uses_into_osm_groups
   classify_land_uses_into_dmas
   raw_land_uses_from_osm
   land_use_from_other_gdf
   land_use_from_points
   land_use_from_polygons
   classify_sparse_land_uses
   attach_sparse_land_uses
   find_unclassified_osm_tokens

Landmarks and imageability scoring
----------------------------------

These functions implement the cityImage landmark and imageability model:
structural, visual, cultural, and pragmatic salience, followed by global/local
score composition.

.. autosummary::
   :toctree: api/

   LandmarkScoringConfig
   structural_score
   visibility_score
   cultural_score
   pragmatic_score
   score_building_components
   score_buildings_global
   score_buildings_local
   score_cityimage_buildings

Building height and terrain elevation
-------------------------------------

Height helpers are optional. Raster workflows require the ``height`` extra.

The **DTM** (bare-earth terrain) gives node ``z`` and building ``base``; a
**surface** model (DSM, with the roofs on it, often distributed as *DEM*)
compared with the DTM gives the building heights. For a city without building
heights, ``assign_elevations_from_rasters`` does all of this in one call.

.. autosummary::
   :toctree: api/

   assign_elevations_from_rasters
   buildings_base_from_dtm
   buildings_height_from_dem_dtm
   assign_building_heights_from_other_gdf
   assign_height_from_dtm

Visibility
----------

2D visibility is part of the core geospatial workflow. 3D sight-line workflows
are optional and require the ``visibility3d`` extra, or ``all``.

.. autosummary::
   :toctree: api/

   visibility_polygon2d
   compute_3d_sight_lines

Geometry and small utilities
----------------------------

Only cityImage-specific geometry helpers are exposed. Generic envelope,
convex-hull, distance, file-loading, and arbitrary dataframe helpers were
removed from the public API; use GeoPandas/Shapely/Pandas directly for those.

.. autosummary::
   :toctree: api/

   center_line
   split_line_at_points
   fix_multilinestrings
   multipolygons_to_polygons
   rescale

Plotting
--------

Plotting is optional and imported lazily. Use these public plotting entry points
rather than internal axis, legend, or colorbar helpers.

.. autosummary::
   :toctree: api/

   Plot
   MultiPlot
   plot_gdf
   plot_grid_gdfs_column
   plot_grid_gdf_columns
   rand_cmap

Specialist names, in their modules
----------------------------------

These are public in their module and not at the top level: column names, tag groups, default
weights and building blocks for those who assemble their own steps
(``ci.schema.NODE_ID``, ``ci.landuse.AMENITY_GROUPS``). Until 4.0 they are also reached from
the top level, with a ``FutureWarning``.

Land-use groups and rules: ``cityImage.landuse``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.landuse

.. autosummary::
   :toctree: api/

   AMENITY_GROUPS
   BUILDING_GROUPS
   BUILDING_USE_PREFIX
   CRAFT_GROUPS
   EXCLUDE_AMENITIES
   FALSEY_OSM_TAG_VALUES
   INDUSTRIAL_GROUPS
   LEISURE_GROUPS
   NULL_STRINGS
   OFFICE_GROUPS
   OSM_DOMAINS
   OSM_DOMAIN_GROUPS
   OSM_DOMAIN_VALUE_TO_GROUP
   OSM_MACRO_GROUP_LABELS
   PLACE_OF_WORSHIP_GROUPS
   POW_RELIGIOUS_BUILDINGS
   RESOLUTION_RULES
   SHOP_GROUPS
   TOURISM_GROUPS
   UNCLASSIFIED
   apply_resolution_rules
   build_duplicate_tokens_map
   drop_redundant_group_label
   find_land_use_values_matching

Schema columns and checks: ``cityImage.schema``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.schema

.. autosummary::
   :toctree: api/

   AREA
   BASE
   BUILDING_ID
   EDGE_ID
   GEOMETRY
   HEIGHT
   LAND_USES
   LAND_USES_OVERLAP
   LAND_USES_RAW
   NODE_ID
   OPTIONAL_BUILDINGS_COLUMNS
   REQUIRED_BUILDINGS_COLUMNS
   REQUIRED_EDGES_COLUMNS
   REQUIRED_NODES_COLUMNS
   SchemaReport
   missing_columns
   require_columns
   require_geometry
   require_land_use_lists

Default weights: ``cityImage.scoring``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.scoring

.. autosummary::
   :toctree: api/

   DEFAULT_GLOBAL_COMPONENT_WEIGHTS
   DEFAULT_GLOBAL_INDEX_WEIGHTS
   DEFAULT_LOCAL_COMPONENT_WEIGHTS
   DEFAULT_LOCAL_INDEX_WEIGHTS
   validate_score_weights

Barriers by kind: ``cityImage.barriers``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.barriers

.. autosummary::
   :toctree: api/

   barrier_osm_feature_tags
   park_barriers_from_osm_features
   railway_barriers_from_osm_features
   road_barriers_from_osm_features
   water_barriers_from_osm_features

Graphs: ``cityImage.graph``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.graph

.. autosummary::
   :toctree: api/

   dual_id_dict

Networks: ``cityImage.network``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.network

.. autosummary::
   :toctree: api/

   reset_index_graph_gdfs

Angles: ``cityImage.angles``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.angles

.. autosummary::
   :toctree: api/

   AngleError
   angle_line_geometries

Colours: ``cityImage.plotting``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: cityImage.plotting

.. autosummary::
   :toctree: api/

   kindlmann
   lighten_color
   normalize
   random_colors_list

Deprecated names
----------------

Names renamed, made private or replaced in 3.3 work until 4.0 with a ``FutureWarning`` that
says what to use; the CHANGELOG lists them.
