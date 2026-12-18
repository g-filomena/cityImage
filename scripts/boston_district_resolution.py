"""Boston's districts at several Louvain resolutions, against the districts of Lynch's Boston.

usage: python scripts/boston_district_resolution.py <output dir> [variant ...]

The districts of ``image_of_the_city`` for the study area of the gallery (1.5 km around the
Common), on the drive network within 8 km of City Hall, at ``district_resolution`` 1, 1.5, 2 and
3, in four variants (``VARIANTS``; name some to run only those): as the gallery draws them (no
barriers); bounded by the structuring barriers with the large parks as open-space districts;
with the parks only; and with the barriers but not the primary roads, and the parks. For each run: the number of districts, those in the study area
and their median size, and how many of the 13 districts Lynch's interviewees named (The Image of
the City, 1960, ch. 2) fall in distinct districts. Writes a GeoPackage and a map per run, and the
table as CSV.

Set ``CITYIMAGE_OVERPASS_URL`` to use an Overpass instance of one's own.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import osmnx as ox  # noqa: E402
import pandas as pd  # noqa: E402
from shapely.geometry import Point  # noqa: E402

import cityImage as ci  # noqa: E402

CRS = "EPSG:32619"
STUDY = (42.357, -71.064)  # Boston Common
CITY_HALL = (42.3603, -71.0580)
RESOLUTIONS = (1.0, 1.5, 2.0, 3.0)
VARIANTS = {
    "plain": {},
    "barriers_parks": {"district_barriers": True, "open_space_districts": True},
    "parks": {"open_space_districts": True},
    "barriers_no_primary_parks": {
        "district_barriers": True,
        "include_primary_barriers": False,
        "open_space_districts": True,
    },
}
# Approximate centres of the districts Lynch's Boston interviewees named, inside the study area.
LYNCH = {
    "Beacon Hill": (42.3588, -71.0680),
    "Back Bay": (42.3503, -71.0810),
    "Common": (42.3551, -71.0656),
    "North End": (42.3647, -71.0542),
    "West End": (42.3644, -71.0661),
    "South End": (42.3417, -71.0731),
    "Chinatown": (42.3505, -71.0621),
    "Financial District": (42.3559, -71.0550),
    "Scollay Square": (42.3597, -71.0590),
    "Shopping District": (42.3555, -71.0605),
    "Leather District": (42.3510, -71.0575),
    "Bay Village": (42.3486, -71.0690),
    "Waterfront": (42.3600, -71.0505),
}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CITYIMAGE_OVERPASS_URL"):
        ox.settings.overpass_url = os.environ["CITYIMAGE_OVERPASS_URL"]
    ox.settings.requests_timeout = 300
    logging.basicConfig(level=logging.WARNING)

    points = gpd.GeoDataFrame(
        {"name": list(LYNCH)},
        geometry=[Point(lon, lat) for lat, lon in LYNCH.values()],
        crs=4326,
    ).to_crs(CRS)
    centre = gpd.GeoSeries([Point(STUDY[1], STUDY[0])], crs=4326).to_crs(CRS).iloc[0]
    study = centre.buffer(1500)

    rows = []
    chosen = sys.argv[2:] or list(VARIANTS)
    for variant, options in ((name, VARIANTS[name]) for name in chosen):
        for resolution in RESOLUTIONS:
            start = time.time()
            config = ci.CityImageConfig(
                district_place=CITY_HALL,
                district_download_method="distance_from_point",
                district_distance=8000,
                district_resolution=resolution,
                **options,
            )
            img = ci.image_of_the_city(
                STUDY,
                download_method="distance_from_point",
                distance=1500,
                crs=CRS,
                elements=("districts",),
                config=config,
            )
            districts = img.districts
            tag = f"{variant}_r{resolution:g}"
            districts.to_file(out / f"boston_districts_{tag}.gpkg", driver="GPKG")
            inside = districts[districts.intersects(study)]
            joined = gpd.sjoin(
                points, districts[["district", "geometry"]], predicate="within", how="left"
            )
            labels = joined[~joined.index.duplicated()].set_index("name")["district"]
            shared = {
                int(k): list(v)
                for k, v in labels.dropna().groupby(labels.dropna()).groups.items()
                if len(v) > 1
            }
            rows.append(
                {
                    "variant": variant,
                    "resolution": resolution,
                    "districts": len(districts),
                    "in_study_area": len(inside),
                    "open_spaces": int(districts.get("open_space", pd.Series(False)).sum()),
                    "median_km2_in_study": round(inside.area.median() / 1e6, 3),
                    "lynch_points_covered": int(labels.notna().sum()),
                    "lynch_distinct": int(labels.dropna().nunique()),
                    "minutes": round((time.time() - start) / 60, 1),
                }
            )
            print(rows[-1], flush=True)
            print("  sharing a district:", shared, flush=True)

            fig, ax = plt.subplots(figsize=(9, 9))
            clipped = gpd.clip(districts, study.buffer(800))
            clipped.plot(
                ax=ax, column="district", cmap="tab20", alpha=0.55, edgecolor="black", linewidth=0.6
            )
            gpd.GeoSeries([study.boundary], crs=CRS).plot(ax=ax, color="red", linewidth=1)
            points.plot(ax=ax, color="black", markersize=12)
            for _, p in points.iterrows():
                ax.annotate(
                    p["name"],
                    (p.geometry.x, p.geometry.y),
                    fontsize=8,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
            ax.set_title(
                f"Boston districts, {variant}, resolution {resolution:g}: "
                f"{len(inside)} in the study area"
            )
            ax.set_axis_off()
            fig.savefig(out / f"boston_districts_{tag}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(out / f"resolution_{'_'.join(chosen)}.csv", index=False)
    print(table.to_string(index=False))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
