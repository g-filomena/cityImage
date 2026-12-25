"""The maps of the documentation's gallery (docs/gallery.md).

usage: python scripts/build_gallery.py <output dir> [city ...]

For each city (all of ``CITIES`` unless some are named), one call to ``image_of_the_city`` with
the arguments shown in docs/gallery.md, then:

- ``<city>.gpkg``: the five elements, one layer each (``img.to_file``);
- ``<city>.html``: ``img.explore()`` without the layer and zoom controls, ready for a screenshot;
- ``<city>.txt``: the figures the gallery's text quotes (strongest paths, barrier lengths by type,
  districts, landmark classes) and, for Boston, the weight sensitivity of the Quickstart.

The PNGs in docs/_static/gallery are 1400 x 1000 screenshots of the HTML maps, taken with a
headless Chromium browser, e.g.::

    msedge --headless --hide-scrollbars --window-size=1400,1000 --virtual-time-budget=20000 \
        --screenshot=boston.png file:///.../boston.html

Set ``CITYIMAGE_OVERPASS_URL`` to use an Overpass instance of one's own.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import osmnx as ox

import cityImage as ci

# OpenStreetMap tags many of Boston's central streets as primary roads: as barriers they would
# crowd the edges, which Lynch's interviewees drew along the water, the railways and the
# expressways.
BOSTON_CONFIG = {"district_resolution": 3, "include_primary_barriers": False}
# As in the 2019 paper, Boston's districts partition the drive network within 8 km of City Hall.
BOSTON_DISTRICT_NETWORK = {
    "place": (42.3603, -71.0580),  # Boston City Hall
    "download_method": "distance_from_point",
    "distance": 8000,
}
CITIES = {
    "freiburg": {
        "place": "Münsterplatz, Freiburg im Breisgau, Germany",
        "download_method": "distance_from_address",
        "distance": 2000,
        "crs": "EPSG:32632",
    },
    "sarajevo": {
        "place": (43.858, 18.418),
        "download_method": "distance_from_point",
        "distance": 2500,
        "crs": "EPSG:32634",
    },
    "boston": {
        "place": (42.357, -71.064),  # Boston Common
        "download_method": "distance_from_point",
        "distance": 1500,
        "crs": "EPSG:32619",
        "config": BOSTON_CONFIG,
        "district_network": BOSTON_DISTRICT_NETWORK,
    },
}
HIDE_CONTROLS = (
    "<style>.leaflet-control-layers, .leaflet-control-zoom { display: none; }</style></body>"
)


def summary(name: str, img) -> list[str]:
    """The figures the gallery's text quotes."""
    paths, edges, landmarks = img.paths, img.edges, img.landmarks
    strongest = paths[paths.lynch_class.isin([1, 2])]
    lines = [
        f"path classes: {paths.lynch_class.value_counts().sort_index().to_dict()}",
        "class 1-2 paths by name: "
        f"{strongest.groupby('name').size().sort_values(ascending=False).head(10).to_dict()}",
        "paths by Ab_sc: "
        f"{paths.sort_values('Ab_sc', ascending=False)['name'].drop_duplicates().head(8).tolist()}",
        "barrier km by type: "
        f"{edges.assign(km=edges.length / 1000).groupby('barrier_type').km.sum().round(1).to_dict()}",
        f"districts: {0 if img.districts is None else len(img.districts)}",
        f"buildings: {len(landmarks)}, "
        f"landmark classes: {landmarks.lynch_class.value_counts().sort_index().to_dict()}",
    ]
    if name == "boston":
        columns = ["spearman", "top_k_overlap", "same_class", "strong_kept"]
        runs = ci.landmark_weight_sensitivity(landmarks, perturbation=0.2, n_samples=200)
        oat = ci.landmark_weight_sensitivity(landmarks, method="one_at_a_time")
        lines += [
            "weight sensitivity, 20% at random, 200 samples:",
            runs[columns].agg(["mean", "min"]).round(3).to_string(),
            "one weight at a time, 20% down and up (minimum):",
            oat.groupby("varied")[["spearman", "strong_kept"]]
            .min()
            .round(3)
            .sort_values("strong_kept")
            .to_string(),
        ]
    return lines


def main(out: Path, names: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CITYIMAGE_OVERPASS_URL"):
        ox.settings.overpass_url = os.environ["CITYIMAGE_OVERPASS_URL"]
    ox.settings.requests_timeout = 300
    logging.basicConfig(level=logging.WARNING)

    for name in names:
        arguments = dict(CITIES[name])
        config = ci.CityImageConfig(**arguments.pop("config", {}))
        start = time.time()
        district_network = arguments.pop("district_network", None)
        if district_network is not None:
            query = dict(district_network)
            drive = ci.network_from_osm(
                query.pop("place"), network_type="drive", crs=arguments["crs"], **query
            )
            arguments["district_nodes"], arguments["district_edges"] = drive
        img = ci.image_of_the_city(arguments.pop("place"), config=config, **arguments)
        minutes = (time.time() - start) / 60

        img.to_file(out / f"{name}.gpkg")
        html = img.explore().get_root().render().replace("</body>", HIDE_CONTROLS)
        (out / f"{name}.html").write_text(html, encoding="utf-8")
        lines = [f"{name}: {minutes:.1f} min", *summary(name, img)]
        (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2:] or list(CITIES))
