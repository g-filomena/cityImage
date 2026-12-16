"""Do districts reach across rivers, railways or major roads? A check on Boston.

usage: python scripts/check_district_bridges.py <output dir>

Builds the districts as ``image_of_the_city`` does with ``district_barriers=True`` (the drive
network within 8 km of City Hall, the paths within 1.5 km of the Common) twice: with the
barriers the pipeline downloads itself (over the district area since 3.2.0; around the study
area before), and with the barriers of the whole district area given to it. For each run it looks at three levels:

1. the partition of the 8 km network: a street crossing a structuring barrier (water, railway,
   major road; barriers of the whole 8 km) should have no district;
2. the sides: the 8 km network without every street crossing a barrier and every street OSM tags
   as a bridge or tunnel falls apart into sides; a district with streets on more than one side
   reaches across, and the streets that join them are counted by what they cross;
3. the nodes of the paths network: the same on the district each node ends up in.

Set ``CITYIMAGE_OVERPASS_URL`` to use an Overpass instance of one's own. Only counts and street
names are printed; the frames are written to ``<output dir>`` as GeoPackages.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

import cityImage as ci
from cityImage import pipeline
from cityImage.barriers import _crossing_barriers_all, _structuring_barriers
from cityImage.regions import INVALID_DISTRICT

CRS = "EPSG:32619"
STUDY = (42.357, -71.064)  # Boston Common
CITY_HALL = (42.3603, -71.0580)
STUDY_DISTANCE, DISTRICT_DISTANCE = 1500, 8000


def _tagged(value) -> bool:
    """Whether an OSM ``bridge``/``tunnel`` value (one, or a list on a merged street) is set."""
    values = value if isinstance(value, list | tuple | set | np.ndarray) else [value]
    return any(v not in (None, "no", 0, "0", False) and not pd.isna(v) for v in values)


def _sides(edges, cut) -> pd.Series:
    """The side of every node: the connected component of the network without ``cut`` streets."""
    graph = nx.Graph()
    graph.add_nodes_from(pd.unique(edges[["u", "v"]].to_numpy().ravel()))
    kept = edges[~cut]
    graph.add_edges_from(zip(kept["u"], kept["v"], strict=True))
    side = {}
    for number, component in enumerate(nx.connected_components(graph)):
        for node in component:
            side[node] = number
    return pd.Series(side)


def _name(value) -> str:
    if isinstance(value, list | tuple):
        value = ", ".join(str(v) for v in value if not pd.isna(v))
    return "(unnamed)" if value is None or value == "" or isinstance(value, float) else str(value)


def _crossing(edges, structuring) -> tuple[pd.Series, pd.Series]:
    ids = _crossing_barriers_all(edges.geometry, structuring)
    types = structuring.set_index("barrierID")["barrier_type"]
    crosses = pd.Series([len(i) > 0 for i in ids], index=edges.index)
    crossed = pd.Series([", ".join(sorted({types[b] for b in i})) for i in ids], index=edges.index)
    return crosses, crossed


def _osm(edges, tag) -> pd.Series:
    return edges.get(tag, pd.Series(None, index=edges.index)).map(_tagged)


def run(label, structuring8, barriers, out):
    print(f"\n######## {label}")
    captured = {}
    identify = pipeline.identify_regions

    def capture(graph, edges, **kwargs):
        captured["partitioned"] = identify(graph, edges, **kwargs)
        return captured["partitioned"]

    pipeline.identify_regions = capture
    config = ci.CityImageConfig(
        district_place=CITY_HALL,
        district_download_method="distance_from_point",
        district_distance=DISTRICT_DISTANCE,
        district_barriers=True,
    )
    try:
        img = ci.image_of_the_city(
            STUDY,
            download_method="distance_from_point",
            distance=STUDY_DISTANCE,
            crs=CRS,
            elements=("paths", "nodes", "districts"),
            config=config,
            barriers=barriers,
        )
    finally:
        pipeline.identify_regions = identify
    p = captured["partitioned"]
    column = [c for c in p.columns if c.startswith("p_")][0]
    crosses, crossed = _crossing(p, structuring8)
    p = p.assign(
        crosses_8km=crosses,
        crossed=crossed,
        osm_bridge=_osm(p, "bridge"),
        osm_tunnel=_osm(p, "tunnel"),
    )
    has_district = p[column].notna() & (p[column] != INVALID_DISTRICT)

    print("== 1. partition of the 8 km network")
    print(
        "streets:",
        len(p),
        " districts:",
        p.loc[has_district, column].nunique(),
        " left out of the partition (sep_barr):",
        int(p["sep_barr"].sum()),
    )
    missed = p["crosses_8km"] & has_district
    print(
        "streets crossing a barrier (8 km barriers):",
        int(p["crosses_8km"].sum()),
        " of which with a district:",
        int(missed.sum()),
    )
    print("  by barrier crossed:", p.loc[missed, "crossed"].value_counts().to_dict())
    loose = (p["osm_bridge"] | p["osm_tunnel"]) & ~p["crosses_8km"] & has_district
    print("OSM bridges/tunnels crossing no barrier, with a district:", int(loose.sum()))

    print("== 2. districts with streets on more than one side")
    cut = p["crosses_8km"] | p["osm_bridge"] | p["osm_tunnel"]
    side = _sides(p, cut)
    kept = p[has_district & ~cut].assign(side=lambda df: df["u"].map(side))
    per = kept.groupby([column, "side"]).size().rename("streets").reset_index()
    spread = per.groupby(column)["side"].nunique()
    across = spread[spread > 1].index
    joining = p[has_district & cut & p[column].isin(across)]
    print("districts:", len(spread), " reaching across:", len(across))
    print(
        "  streets joining the sides, by what they cross:",
        joining["crossed"].replace("", "nothing (OSM bridge/tunnel)").value_counts().to_dict(),
    )
    over_water = joining[joining["crossed"].str.contains("water")]
    if len(over_water):
        print("  over water:", over_water["name"].map(_name).value_counts().head(15).to_dict())
    small = [
        int(per[per[column] == d].sort_values("streets", ascending=False)["streets"].iloc[1:].sum())
        for d in across
    ]
    print(
        "  streets on the other sides, per district: median",
        int(np.median(small)) if small else 0,
        " max",
        max(small, default=0),
    )

    print("== 3. nodes of the paths network")
    nodes, edges = img.nodes, img.paths
    c_paths, _ = _crossing(edges, structuring8)
    cut_paths = c_paths | _osm(edges, "bridge") | _osm(edges, "tunnel")
    node_side = nodes["nodeID"].map(_sides(edges, cut_paths))
    table = (
        nodes.assign(side=node_side)
        .groupby(["district", "side"])
        .size()
        .rename("nodes")
        .reset_index()
    )
    big = table[table["nodes"] >= 5]  # a side of a handful of nodes is a ramp, not a bank
    spread_n = big.groupby("district")["side"].nunique()
    print(
        "nodes:",
        len(nodes),
        " districts:",
        nodes["district"].nunique(),
        " with 5+ nodes on more than one side:",
        int((spread_n > 1).sum()),
    )
    for district in spread_n[spread_n > 1].index:
        print(
            "  district",
            int(district),
            "nodes per side:",
            table[table["district"] == district]
            .sort_values("nodes", ascending=False)["nodes"]
            .tolist(),
        )

    tag = label.split()[0]
    keep = [
        "edgeID",
        "u",
        "v",
        "name",
        "highway",
        column,
        "sep_barr",
        "crosses_8km",
        "crossed",
        "osm_bridge",
        "osm_tunnel",
        "geometry",
    ]
    frame = p[[c for c in keep if c in p.columns]].copy()
    for c in ("name", "highway"):
        if c in frame.columns:
            frame[c] = frame[c].map(_name)
    frame.to_file(out / f"{tag}_district_network.gpkg", driver="GPKG")
    nodes.assign(side=node_side)[["nodeID", "district", "side", "geometry"]].to_file(
        out / f"{tag}_path_nodes.gpkg", driver="GPKG"
    )
    if img.districts is not None:
        img.districts.to_file(out / f"{tag}_districts.gpkg", driver="GPKG")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CITYIMAGE_OVERPASS_URL"):
        ox.settings.overpass_url = os.environ["CITYIMAGE_OVERPASS_URL"]
    ox.settings.requests_timeout = 300
    logging.basicConfig(level=logging.WARNING)

    barriers8 = ci.barriers_from_osm(
        CITY_HALL, download_method="distance_from_point", crs=CRS, distance=DISTRICT_DISTANCE
    )
    structuring8 = _structuring_barriers(barriers8)
    if "barrierID" not in structuring8.columns:
        structuring8 = structuring8.assign(barrierID=np.arange(len(structuring8)))
    structuring8[["barrierID", "barrier_type", "geometry"]].to_file(
        out / "barriers_8km.gpkg", driver="GPKG"
    )
    print("structuring barriers over 8 km:", structuring8["barrier_type"].value_counts().to_dict())

    run("pipeline-downloaded barriers", structuring8, None, out)
    run("given district-area barriers", structuring8, barriers8, out)
    print("\nALL DONE")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
