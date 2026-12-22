"""Elevations of nodes and buildings, and building heights.

The raster functions import ``rasterio`` and ``rasterstats`` inside themselves, so
``import cityImage`` and ``import cityImage.height`` work without the ``height`` extra.

The rasters, as in common GIS usage:

- the DTM (Digital Terrain Model) is the bare terrain, without buildings or trees. It gives the
  nodes their ``z`` and the buildings their ``base``.
- the DSM (Digital Surface Model) is the surface with roofs and trees on it. A building's
  height is the DSM over its footprint minus its ``base``.
- DEM (Digital Elevation Model) is, strictly, the name for both; a DSM is often distributed
  as "DEM".

:func:`assign_elevations_from_rasters` does all the raster steps in one call: with a DTM alone
there are ``z`` and ``base`` but no heights; with a DSM too, heights as well. A DTM that leaves
out the buildings (no value under them) still gives each building a ``base``, from the ground
around it. :func:`assign_building_heights_from_other_gdf` takes heights (and ``base``, if it
has one) from a detailed building layer instead.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box

from ._deprecation import module_getattr
from .geometry import multipolygons_to_polygons


def _require_raster_deps():
    """Import the optional raster stack, with a helpful error if it is missing."""
    try:
        import rasterio
        from rasterstats import zonal_stats
    except ImportError as exc:
        raise ImportError(
            "This height operation requires the optional 'height' extra "
            '(rasterio, rasterstats). Install with: python -m pip install -e ".[height]"'
        ) from exc
    return rasterio, zonal_stats


def _valid_band(src, min_valid_elev):
    """Band 1 of an open raster as floats, NaN where it has nodata or values below
    ``min_valid_elev``.

    rasterstats copies an array into a plain one before masking, so the mask of a masked array
    is lost there and its cells would count with their raw values (a nodata of -9999 in a
    building's mean). NaN cells it does skip.
    """
    data = src.read(1, masked=True)
    data = data.astype(np.result_type(data.dtype, np.float32))
    return np.ma.masked_less(data, min_valid_elev).filled(np.nan)


def _terrain_under(footprints, dtm_data, transform, base_stat, all_touched):
    """The ``base_stat`` of the terrain under each footprint (a NumPy array, NaN where none).

    A footprint with no valid terrain cell under it, as where a DTM leaves out the buildings
    (AHN's does), takes the terrain of a ring around it, as wide as five metres or two cells,
    whichever is wider: the ground at the building's foot.
    """
    _, zonal_stats = _require_raster_deps()

    def stat(geometries, touched):
        records = zonal_stats(
            geometries,
            dtm_data,
            affine=transform,
            stats=[base_stat],
            all_touched=touched,
            geojson_out=False,
            nodata=np.nan,
        )
        values = pd.to_numeric(
            pd.Series([record[base_stat] for record in records]), errors="coerce"
        )
        return np.array(values, dtype=float)  # a writable copy

    base = stat(footprints, all_touched)
    missing = np.isnan(base)
    if missing.any():
        width = max(5.0, 2 * max(abs(transform.a), abs(transform.e)))
        around = footprints[missing]
        rings = around.buffer(width).difference(around)
        base[missing] = stat(rings, True)
    return base


def assign_building_heights_from_other_gdf(
    buildings_gdf,
    detailed_buildings_gdf,
    crs,
    base_field="base",
    height_field="height",
    min_overlap=0.4,
):
    """Assign base and height attributes from a detailed building layer.

    This is a vector-only helper: it does not require raster dependencies. It is
    kept because it preserves a useful cityImage data-preparation capability
    while avoiding OSM/raster ownership.
    """
    if (buildings_gdf.crs != crs) or (detailed_buildings_gdf.crs != crs):
        raise ValueError(
            "CRS mismatch: buildings_gdf "
            f"({buildings_gdf.crs}) and detailed_buildings_gdf "
            f"({detailed_buildings_gdf.crs}) must have the same CRS."
        )

    buildings_gdf = buildings_gdf.copy()
    detailed_buildings_gdf = multipolygons_to_polygons(detailed_buildings_gdf)

    # a layer of heights alone is a normal input: its bases are unknown
    detailed_buildings_gdf["base"] = (
        detailed_buildings_gdf[base_field]
        if base_field in detailed_buildings_gdf.columns
        else np.nan
    )
    detailed_buildings_gdf["height"] = detailed_buildings_gdf[height_field]

    buildings_gdf["base"] = 9999.0
    buildings_gdf["height"] = -9999.0

    # 1. Main buildings containing detailed buildings.
    containment = gpd.sjoin(buildings_gdf, detailed_buildings_gdf, predicate="contains", how="left")
    contained_bases = containment.groupby(containment.index)["base_right"].min()
    contained_height = containment.groupby(containment.index)["height_right"].max()

    buildings_gdf["base"] = buildings_gdf["base"].combine(contained_bases, min)
    buildings_gdf["height"] = buildings_gdf["height"].combine(contained_height, max)
    buildings_gdf.index = buildings_gdf.index.astype(int)

    # 2. Detailed buildings containing main buildings.
    reverse_containment = gpd.sjoin(
        detailed_buildings_gdf,
        buildings_gdf,
        predicate="contains",
        how="left",
    )
    container_bases = reverse_containment.groupby("index_right")["base_left"].min()
    container_height = reverse_containment.groupby("index_right")["height_left"].max()

    buildings_gdf["base"] = buildings_gdf["base"].combine(container_bases, min)
    buildings_gdf["height"] = buildings_gdf["height"].combine(container_height, max)
    buildings_gdf.index = buildings_gdf.index.astype(int)

    # 3. Detailed buildings partially overlapping main buildings.
    buildings_gdf["geo_check"] = buildings_gdf.geometry
    buildings_gdf["ix"] = buildings_gdf.index

    intersections = gpd.sjoin(
        detailed_buildings_gdf,
        buildings_gdf,
        predicate="intersects",
        how="left",
    )
    intersections = intersections[intersections["geo_check"].notna()]

    intersections["area_intersection"] = _shared_area(intersections)
    intersections["overlap_ratio"] = (
        intersections["area_intersection"] / intersections["geometry"].area
    )

    valid_matches = intersections[intersections["overlap_ratio"] >= min_overlap]
    best_matches = _best_match_per_source(valid_matches)
    best_matches = best_matches.set_index("ix")
    best_matches.index = best_matches.index.astype(int)

    intersection_bases = best_matches.groupby(best_matches.index)["base_left"].min()
    intersection_height = best_matches.groupby(best_matches.index)["height_left"].max()

    buildings_gdf["base"] = buildings_gdf["base"].combine(intersection_bases, min)
    buildings_gdf["height"] = buildings_gdf["height"].combine(intersection_height, max)
    buildings_gdf = buildings_gdf.drop(["geo_check", "ix"], axis=1)
    buildings_gdf.index = buildings_gdf.index.astype(int)

    # 4. Reverse intersections: main buildings borrow from overlapping detailed buildings.
    detailed_buildings_gdf["geo_check"] = detailed_buildings_gdf.geometry
    buildings_gdf["ix"] = buildings_gdf.index

    intersections = gpd.sjoin(
        buildings_gdf,
        detailed_buildings_gdf,
        predicate="intersects",
        how="left",
    )
    intersections = intersections[intersections.geo_check.notnull()]

    intersections["area_intersection"] = _shared_area(intersections)
    intersections["overlap_ratio"] = (
        intersections["area_intersection"] / intersections["geometry"].area
    )

    valid_matches = intersections[intersections["overlap_ratio"] >= min_overlap]
    best_matches = _best_match_per_source(valid_matches)

    intersection_bases = best_matches.groupby(best_matches.index)["base_right"].min()
    intersection_height = best_matches.groupby(best_matches.index)["height_right"].max()

    buildings_gdf["base"] = buildings_gdf["base"].combine(intersection_bases, min)
    buildings_gdf["height"] = buildings_gdf["height"].combine(intersection_height, max)
    buildings_gdf.index = buildings_gdf.index.astype(int)

    buildings_gdf["base"] = buildings_gdf["base"].replace(9999.0, np.nan)
    buildings_gdf["height"] = buildings_gdf["height"].replace(-9999.0, np.nan)
    buildings_gdf = buildings_gdf.drop(["geo_check", "ix"], axis=1, errors="ignore")

    return buildings_gdf


def _shared_area(pairs):
    """Area shared by each row's ``geometry`` and ``geo_check`` (a spatial join's two sides)."""
    return shapely.area(
        shapely.intersection(
            np.asarray(pairs.geometry.array, dtype=object),
            np.asarray(pairs["geo_check"], dtype=object),
        )
    )


def _best_match_per_source(matches):
    """Keep, per index label of ``matches`` (a spatial join), only its highest-overlap row.

    The join repeats a label once per match, and selecting ``idxmax`` labels with ``.loc`` would
    return every match of that label. Rows are picked by position, so a detailed building
    overlapping two buildings gives its height to its best match only.
    """
    if matches.empty:
        return matches
    order = pd.DataFrame(
        {"label": matches.index.to_numpy(), "ratio": matches["overlap_ratio"].to_numpy()}
    )
    best_positions = order.groupby("label", sort=False)["ratio"].idxmax().to_numpy()
    return matches.iloc[best_positions]


def _buildings_height_from_dem_dtm(
    buildings_gdf,
    dem_path,
    dtm_path,
    base_stat="mean",
    top_stat="max",
    all_touched=False,
    min_valid_elev=-50,
):
    """Compute per-building base elevation and height from DEM and DTM rasters.

    ``dem_path`` is a surface model (DSM, with the roofs on it), ``dtm_path`` the bare
    terrain (DTM). For each building, ``base`` is the ``base_stat`` of the terrain under
    the footprint and ``height`` the ``top_stat`` of the surface minus that base: a height
    above the ground, not an elevation.

    A cell with nodata or a value below ``min_valid_elev`` is left out. A footprint without
    valid terrain under it takes the terrain of a ring around it (5 m, or two cells, wide); one
    without valid surface cells (or too small to hold a cell centre, unless ``all_touched``)
    gets a NaN height. The rows
    returned are the caller's, geometry and CRS included, indexed by ``buildingID`` when there
    is one.

    .. warning::
       Buildings whose footprint does not intersect the raster are **left out of the
       returned frame**, and an error is raised when none does.
       :func:`assign_elevations_from_rasters` keeps them, with NaN values.

    Requires the optional ``height`` extra: ``rasterio`` and ``rasterstats``.
    """
    rasterio, zonal_stats = _require_raster_deps()

    with rasterio.open(dem_path) as dem_src, rasterio.open(dtm_path) as dtm_src:
        dem_crs = dem_src.crs
        dtm_crs = dtm_src.crs

        if dem_crs != dtm_crs:
            raise ValueError("DEM and DTM have different CRS; reproject one of them beforehand.")

        if buildings_gdf.crs is None:
            raise ValueError("buildings_gdf has no CRS set.")
        # The statistics are taken on a working copy in the rasters' CRS; the rows returned keep
        # the caller's geometry, untouched by the reprojection and the repair below.
        working = buildings_gdf
        if working.crs != dem_crs:
            working = working.to_crs(dem_crs)

        reached = working.intersects(box(*dem_src.bounds)).to_numpy()
        working = working[reached]

        if working.empty:
            raise ValueError("No buildings intersect the DEM/DTM extent.")

        dem_data = _valid_band(dem_src, min_valid_elev)
        dtm_data = _valid_band(dtm_src, min_valid_elev)

        dem_transform = dem_src.transform
        dtm_transform = dtm_src.transform

    footprints = working.geometry.buffer(0)

    dem_stats = zonal_stats(
        footprints,
        dem_data,
        affine=dem_transform,
        stats=[top_stat],
        all_touched=all_touched,
        geojson_out=False,
        nodata=np.nan,
    )
    dem_df = pd.DataFrame(dem_stats)
    dem_col = f"dem_{top_stat}"
    dem_df.columns = [dem_col]

    buildings_with_data = buildings_gdf[reached].copy()
    base = _terrain_under(footprints, dtm_data, dtm_transform, base_stat, all_touched)
    top = pd.to_numeric(dem_df[dem_col], errors="coerce").to_numpy(dtype=float)
    buildings_with_data["base"] = base
    buildings_with_data["height"] = top - base

    if "buildingID" in buildings_with_data.columns:
        buildings_with_data.index = buildings_with_data.buildingID
        buildings_with_data.index.name = None

    return buildings_with_data


def _assign_height_from_dtm(
    nodes_gdf: gpd.GeoDataFrame,
    dtm_path: str,
    z_col: str = "z",
    min_valid_elev: float = -50.0,
):
    """Sample a DTM raster to assign elevation to point nodes.

    The raster is the bare terrain (DTM): the value under each node goes to ``z_col``,
    where the observers of the 3D sight lines stand. A node off the raster, or on a cell with
    nodata or a value below ``min_valid_elev`` (sea, voids), gets NaN, for the caller to fill.

    Requires the optional ``height`` extra: ``rasterio``.
    """
    rasterio, _ = _require_raster_deps()

    nodes_gdf_with_data = nodes_gdf.copy()

    with rasterio.open(dtm_path) as src:
        dtm_crs = src.crs

        if dtm_crs is None:
            raise ValueError("DTM has no CRS set.")
        if not all(geom.geom_type == "Point" for geom in nodes_gdf.geometry):
            raise ValueError("All geometries in nodes_gdf must be Points.")
        # Sampled at the nodes' positions in the DTM's CRS; the nodes keep their own geometry.
        points = nodes_gdf.geometry
        if points.crs != dtm_crs:
            points = points.to_crs(dtm_crs)

        xs = points.x.to_numpy()
        ys = points.y.to_numpy()
        # A node off the raster has no elevation: rasterio would give it the nodata value, or 0
        # when the raster declares none.
        inverse = ~src.transform
        cols = np.floor(inverse.a * xs + inverse.b * ys + inverse.c)
        rows = np.floor(inverse.d * xs + inverse.e * ys + inverse.f)
        on_raster = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        elev = np.full(len(xs), np.nan)
        if on_raster.any():
            sampled = src.sample(list(zip(xs[on_raster], ys[on_raster], strict=True)))
            elev[on_raster] = [vals[0] for vals in sampled]

        if src.nodata is not None:
            elev[elev == src.nodata] = np.nan
        elev[elev < min_valid_elev] = np.nan

    nodes_gdf_with_data[z_col] = elev

    return nodes_gdf_with_data


def _buildings_base_from_dtm(
    buildings_gdf,
    dtm_path,
    base_stat="mean",
    all_touched=False,
    min_valid_elev=-50.0,
):
    """Assign per-building ground elevation (``base``) from a bare-earth DTM.

    The DTM-only counterpart of :func:`_buildings_height_from_dem_dtm`: it gives every
    footprint the ``base_stat`` of the terrain under it (or, where the DTM has no value under
    it, of a ring around it), without touching ``height``.
    Use it when a city has building heights from another source (detailed layer, OSM
    tags) but the terrain relief should still feed the 3D sight lines.

    Buildings outside the raster keep their row, with ``base`` left as NaN.

    Requires the optional ``height`` extra: ``rasterio`` and ``rasterstats``.
    """
    rasterio, _ = _require_raster_deps()

    buildings_gdf = buildings_gdf.copy()
    original_crs = buildings_gdf.crs
    if original_crs is None:
        raise ValueError("buildings_gdf has no CRS set.")

    with rasterio.open(dtm_path) as dtm_src:
        working = buildings_gdf
        if working.crs != dtm_src.crs:
            working = working.to_crs(dtm_src.crs)

        raster_geom = box(*dtm_src.bounds)
        inside = working[working.intersects(raster_geom)]
        if inside.empty:
            raise ValueError("No buildings intersect the DTM extent.")

        dtm_data = _valid_band(dtm_src, min_valid_elev)
        dtm_transform = dtm_src.transform

    base_values = pd.Series(
        _terrain_under(inside.geometry.buffer(0), dtm_data, dtm_transform, base_stat, all_touched),
        index=inside.index,
        dtype=float,
    )

    buildings_gdf["base"] = base_values.reindex(buildings_gdf.index)
    return buildings_gdf


def assign_elevations_from_rasters(
    nodes_gdf,
    buildings_gdf,
    dtm_path,
    surface_path=None,
    z_col="z",
    base_stat="mean",
    top_stat="max",
    all_touched=False,
    min_valid_elev=-50.0,
):
    """Assign node and building elevations from rasters, for cities without height data.

    From a bare-terrain DTM and, optionally, a surface model (DSM, with the roofs on it, often
    distributed as "DEM"), it assigns:

    - node ``z`` (``z_col``): the terrain at each point, where the observers of the 3D sight
      lines stand;
    - building ``base``: the terrain under each footprint;
    - building ``height`` (only with ``surface_path``): the top of the surface minus ``base``.

    A DTM alone gives ``z`` and ``base`` but no heights; these must come from a detailed layer
    or from OSM tags.

    Features outside the raster keep their rows, with NaN elevations. Either ``nodes_gdf`` or
    ``buildings_gdf`` may be ``None`` to skip that side.

    Returns
    -------
    tuple(GeoDataFrame or None, GeoDataFrame or None)
        ``(nodes_gdf, buildings_gdf)`` with elevations assigned.

    Requires the optional ``height`` extra: ``rasterio`` and ``rasterstats``.
    """
    nodes_out = nodes_gdf
    if nodes_gdf is not None:
        nodes_out = _assign_height_from_dtm(
            nodes_gdf, dtm_path, z_col=z_col, min_valid_elev=min_valid_elev
        )

    buildings_out = buildings_gdf
    if buildings_gdf is not None:
        if surface_path is not None:
            scored = _buildings_height_from_dem_dtm(
                buildings_gdf,
                surface_path,
                dtm_path,
                base_stat=base_stat,
                top_stat=top_stat,
                all_touched=all_touched,
                min_valid_elev=min_valid_elev,
            )
            # Merge back onto the full frame: _buildings_height_from_dem_dtm drops
            # footprints outside the raster extent and re-keys its output by
            # buildingID, so the merge must go through buildingID, not the index.
            if "buildingID" in buildings_gdf.columns and "buildingID" in scored.columns:
                buildings_out = buildings_gdf.copy()
                for column in ("base", "height"):
                    mapping = pd.Series(scored[column].values, index=scored["buildingID"].values)
                    buildings_out[column] = buildings_out["buildingID"].map(mapping)
            else:
                # No stable key to merge back on: return the (filtered) scored frame.
                buildings_out = scored
        else:
            buildings_out = _buildings_base_from_dtm(
                buildings_gdf,
                dtm_path,
                base_stat=base_stat,
                all_touched=all_touched,
                min_valid_elev=min_valid_elev,
            )

    return nodes_out, buildings_out


__getattr__ = module_getattr(__name__)
