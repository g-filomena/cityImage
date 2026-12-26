"""Contracts of ``image_of_the_city`` on local layers and of ``CityImage.to_file``.

On the catalogue's city, with synthetic buildings (some with heights, some without) and a river:

- the caller's layers are left as they were;
- paths are a valid network; every ``*_sc`` score is in [0, 1] or NaN and ``lynch_class`` is the
  class its rescaled score falls in;
- every node lies in a district polygon and carries no district; the district
  polygons are valid and tile the study area (the hull of the nodes): they cover it and do not
  overlap; with a coastline among the barriers, they tile it without the sea; downloaded with
  the barriers, a river's surface is left out of them too (its banks are a water barrier), and
  so is the sea side of the coastline (its right, as OSM draws it), a pier's node there
  notwithstanding;
- every building comes back, with its ID, and its scores are NaN only where the schema's rules
  allow (``schema._SCORE_NAN_RULES``);
- the result does not depend on the order of the rows or on the IDs of nodes and streets;
- with ``centrality_margin``, the study area's paths and nodes are those of no margin, and each
  takes its centrality from the wider network's image (the node at its point, the street over it;
  NaN where there is none); when the wider network is the study area's, nothing changes;
- ``to_file`` writes every column of every layer and reads back as many rows.
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, Polygon, box

import cityImage as ci
from cityImage.pipeline import LYNCH_BINS, lynch_classes
from cityImage.schema import _score_problems
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

pytestmark = pytest.mark.timeout(600)
CONFIG = ci.CityImageConfig(min_district_size=5)


def _buildings():
    rng = np.random.default_rng(3)
    footprints, heights = [], []
    for k in range(120):
        x, y = rng.uniform(10, 880), rng.uniform(10, 880)
        size = rng.uniform(8, 35)
        footprints.append(box(x, y, x + size, y + size * rng.uniform(0.5, 1.5)))
        heights.append(np.nan if k % 3 == 0 else float(rng.uniform(4, 60)))
    uses = ["residential", "retail", "education", "religious", "office"]
    return gpd.GeoDataFrame(
        {
            "buildingID": np.arange(500, 620, dtype="int64"),
            "height": heights,
            "land_uses": [[uses[k % 5]] for k in range(120)],
            "land_uses_overlap": [[1.0]] * 120,
        },
        geometry=footprints,
        crs=cat.CRS,
    )


def _barriers():
    return gpd.GeoDataFrame(
        {"barrier_type": ["water"]},
        geometry=[LineString([(-200, -100), (1100, -100)])],
        crs=cat.CRS,
    )


def _image(layout="id_index", buildings_order=None):
    nodes, edges = cat.network_in("city", layout)
    buildings = _buildings()
    if buildings_order is not None:
        buildings = buildings.iloc[buildings_order]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ci.image_of_the_city(
            nodes=nodes,
            edges=edges,
            buildings=buildings,
            barriers=_barriers(),
            district_nodes=nodes,
            district_edges=edges,
            config=CONFIG,
        )


@pytest.fixture(scope="module")
def image():
    return _image()


def test_inputs_are_left_as_they_were():
    nodes, edges = cat.network_in("city", "range_index")
    buildings, barriers = _buildings(), _barriers()
    copies = inv.snapshot(nodes, edges, buildings, barriers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ci.image_of_the_city(
            nodes=nodes,
            edges=edges,
            buildings=buildings,
            barriers=barriers,
            district_nodes=nodes,
            district_edges=edges,
            config=CONFIG,
        )
    inv.assert_unchanged([nodes, edges, buildings, barriers], copies)


def test_all_five_elements(image):
    assert set(image.layers()) == {"paths", "nodes", "edges", "districts", "landmarks"}


def _check_ranked(layer, score):
    scaled = layer[f"{score}_sc"]
    known = scaled.dropna()
    assert ((known >= 0) & (known <= 1)).all(), f"{score}_sc outside [0, 1]"
    assert np.array_equal(layer["lynch_class"].to_numpy(), lynch_classes(scaled, LYNCH_BINS))
    assert set(layer["lynch_class"]) <= {0, 1, 2, 3, 4}


def test_paths_and_nodes(image):
    inv.assert_valid_network(image.nodes, image.paths, cat.CRS)
    _check_ranked(image.paths, "Ab")
    _check_ranked(image.nodes, "Bc")
    assert (image.paths["Ab"] >= 0).all() and (image.nodes["Bc"] >= 0).all()


def test_every_node_lies_in_a_district_and_carries_none(image):
    """The districts are polygons: the nodes are not assigned, and each lies in one of them,
    since they tile the study area."""
    nodes, districts = image.nodes, image.districts
    assert "district" not in nodes.columns and "gateway" not in nodes.columns
    assert "sep_barr" not in image.paths.columns
    touching = gpd.sjoin(nodes[["nodeID", "geometry"]], districts, predicate="intersects")
    assert set(touching["nodeID"]) == set(nodes["nodeID"])


def test_district_polygons(image):
    districts = image.districts
    assert districts.crs == cat.CRS
    assert districts.geometry.is_valid.all() and not districts.geometry.is_empty.any()
    assert districts["district"].is_unique
    # cut to the study area, the hull of the nodes
    study_area = image.nodes.geometry.union_all().convex_hull
    assert (districts.geometry.difference(study_area).area < 1e-6 * study_area.area).all()
    # they tile it: together they cover it, and their areas add up to it (no overlap)
    assert study_area.difference(districts.geometry.union_all()).area < 1e-6 * study_area.area
    assert abs(districts.geometry.area.sum() - study_area.area) < 1e-6 * study_area.area


def _bay(nodes):
    """A coastline biting into the study area between nodes, and the sea it cuts off: a
    triangle on the hull's boundary, at the point of it farthest from any node."""
    hull = nodes.geometry.union_all().convex_hull
    coords = np.array(hull.exterior.coords)
    candidates = [
        (a + (b - a) * f, a, b)
        for a, b in zip(coords[:-1], coords[1:], strict=True)
        for f in np.linspace(0.05, 0.95, 19)
    ]
    points = nodes.geometry
    middle, a, b = max(candidates, key=lambda c: points.distance(Point(c[0])).min())
    along = (b - a) / np.hypot(*(b - a))
    inward = np.array([-along[1], along[0]])
    if not hull.contains(Point(middle + inward)):
        inward = -inward
    depth = 0.5 * points.distance(Point(middle)).min()
    corners = [middle - along * depth - inward * depth, middle + inward * depth]
    corners.append(middle + along * depth - inward * depth)
    return LineString(corners), Polygon(corners).intersection(hull)


def test_the_districts_leave_out_the_water(image):
    # The sea beyond a coastline, or a river's bed within its outline: no node lies there.
    nodes, edges = cat.network_in("city", "id_index")
    coast, sea = _bay(image.nodes)  # on the study area of the image, the hull of its nodes
    barriers = pd.concat(
        [
            _barriers(),
            gpd.GeoDataFrame({"barrier_type": ["water"]}, geometry=[coast], crs=cat.CRS),
        ],
        ignore_index=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        img = ci.image_of_the_city(
            nodes=nodes,
            edges=edges,
            barriers=barriers,
            district_nodes=nodes,
            district_edges=edges,
            elements=("nodes", "districts"),
            config=CONFIG,
        )
    land = image.nodes.geometry.union_all().convex_hull.difference(sea)
    districts = img.districts.geometry
    assert sea.area > 0 and districts.union_all().intersection(sea).area < 1e-6 * sea.area
    assert land.difference(districts.union_all()).area < 1e-6 * land.area
    assert abs(districts.area.sum() - land.area) < 1e-6 * land.area
    assert _districts_by_points(img) == _districts_by_points(image)


def _with_download(monkeypatch, features_downloaded=()):
    """``image_of_the_city`` around the catalogue's city, whose network it is, with a barrier
    download holding only ``features_downloaded``, pairs of OSM tags and a geometry; the
    download area is the square OSMnx builds around the city's centre."""
    nodes, edges = cat.network_in("city", "id_index")
    hull = edges.geometry.union_all().convex_hull
    centre = gpd.GeoSeries([hull.centroid], crs=cat.CRS).to_crs(4326).iloc[0]
    reach = max(hull.centroid.distance(Point(xy)) for xy in hull.exterior.coords) + 1000

    def network(query, **kwargs):
        return nodes.copy(), edges.copy()

    def features(query, tags, **kwargs):
        return gpd.GeoDataFrame(
            pd.DataFrame([t for t, _ in features_downloaded], columns=["natural", "water"]),
            geometry=gpd.GeoSeries([g for _, g in features_downloaded], crs=cat.CRS),
            crs=cat.CRS,
        )

    monkeypatch.setattr(ci.osm, "network_from_osm", network)
    monkeypatch.setattr(ci.osm, "features_from_osm", features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ci.image_of_the_city(
            (centre.y, centre.x),
            download_method="distance_from_point",
            distance=reach,
            crs=cat.CRS,
            elements=("nodes", "edges", "districts"),
            config=CONFIG,
        )


def test_the_districts_leave_out_a_rivers_surface(monkeypatch):
    """A river's surface, downloaded with the barriers, is cut from the districts' drawing; its
    banks are the water barrier, and the nodes on land keep their districts."""
    plain = _with_download(monkeypatch)
    hull = plain.nodes.geometry.union_all().convex_hull
    xmin, ymin, xmax, ymax = hull.bounds
    middle, half = (ymin + ymax) / 2, (ymax - ymin) / 20
    river = box(xmin - 10, middle - half, xmax + 10, middle + half)
    img = _with_download(monkeypatch, [({"natural": "water", "water": "river"}, river)])
    water, land = hull.intersection(river), hull.difference(river)
    districts = img.districts.geometry.union_all()
    assert set(img.edges["barrier_type"]) == {"water"}
    assert img.edges.geometry.within(river.boundary.buffer(1e-6)).all()  # its banks
    assert water.area > 0 and districts.intersection(water).area < 1e-6 * water.area
    assert land.difference(districts).area < 1e-6 * land.area
    assert abs(img.districts.geometry.area.sum() - land.area) < 1e-6 * land.area
    on_land = ~img.nodes.geometry.intersects(river)
    assert on_land.any()
    by_point = {
        (p.x, p.y): d for p, d in zip(plain.nodes.geometry, _node_districts(plain), strict=True)
    }
    kept = [by_point[(p.x, p.y)] for p in img.nodes.geometry[on_land]]
    assert _same_grouping(kept, list(_node_districts(img)[on_land]))


def _pier(nodes):
    """A coastline cutting off a corner of the study area (the hull of ``nodes``) where a node
    lies, as at the end of a pier, drawn as OSM draws it, with the sea (the corner) on its right,
    and running on across the download area; and the corner."""
    hull = nodes.geometry.union_all().convex_hull
    coords = np.array(hull.exterior.coords)[:-1]
    for i in range(len(coords)):
        tip, a, b = coords[i], coords[i - 1], coords[(i + 1) % len(coords)]
        for f in (0.3, 0.2, 0.1, 0.05):
            p, q = tip + (a - tip) * f, tip + (b - tip) * f
            corner = Polygon([tip, p, q])
            if nodes.geometry.intersects(corner).sum() == 1:  # the tip's node alone
                along = (q - p) / np.hypot(*(q - p))
                coast = np.array([p - along * 1e5, q + along * 1e5])
                along = coast[1] - coast[0]
                if np.dot(tip - p, [along[1], -along[0]]) < 0:  # the corner on the left
                    coast = coast[::-1]
                return LineString(coast), corner
    raise AssertionError("no corner of the study area holds a node alone")


def test_the_districts_leave_out_the_sea_side_of_a_downloaded_coastline(monkeypatch):
    """A coastline downloaded with the barriers tells the sea by its side, as OSM draws it: a
    corner of the study area on its right is left out of the districts even though a node lies
    there (a pier); the rest is tiled."""
    plain = _with_download(monkeypatch)
    coast, sea = _pier(plain.nodes)
    img = _with_download(monkeypatch, [({"natural": "coastline"}, coast)])
    land = plain.nodes.geometry.union_all().convex_hull.difference(sea)
    districts = img.districts.geometry
    assert sea.area > 0 and districts.union_all().intersection(sea).area < 1e-6 * sea.area
    assert land.difference(districts.union_all()).area < 1e-6 * land.area
    assert abs(districts.area.sum() - land.area) < 1e-6 * land.area


def _node_districts(img):
    """The district each node lies in, read from the polygons (the nodes carry none): of the
    polygon it lies in or is nearest to, the lowest on a border."""
    point, row = img.districts.sindex.nearest(img.nodes.geometry, return_all=True)
    found = pd.Series(img.districts["district"].to_numpy()[row], index=point)
    return pd.Series(found.groupby(level=0).min().to_numpy(), index=img.nodes.index)


def _same_grouping(a, b):
    """Whether two labellings group the same items together, whatever the labels."""
    return len(set(a)) == len(set(b)) == len(set(zip(a, b, strict=True)))


def test_the_district_network_comes_with_its_partition(image):
    """Each street kept in the partition whose centroid is in the study area lies in its
    district's polygon there (the Voronoi cell of its centroid is part of it); the network is no
    layer of the image."""
    streets = image.district_streets
    assert streets is not None and "district_streets" not in image.layers()
    kept = streets[streets["district"].notna()]
    assert len(kept) and set(kept["district"]) == set(image.districts["district"])
    polygons = image.districts.set_index("district").geometry
    study_area = image.nodes.geometry.union_all().convex_hull
    centroids = kept.geometry.centroid
    inside = centroids.within(study_area)
    assert inside.any()
    for district, centroid in zip(kept["district"][inside], centroids[inside], strict=True):
        assert polygons[district].distance(centroid) < 1e-6


def test_every_building_comes_back(image):
    landmarks = image.landmarks
    assert sorted(landmarks["buildingID"]) == sorted(_buildings()["buildingID"])
    assert _score_problems(landmarks) == []
    _check_ranked(landmarks, "gScore")


def _districts_by_points(img):
    """The districts as sets of node points, whatever their numbers."""
    groups: dict = {}
    for p, d in zip(img.nodes.geometry, _node_districts(img), strict=True):
        groups.setdefault(d, set()).add((p.x, p.y))
    return {frozenset(g) for g in groups.values()}


def _summary(img):
    """The result by geometry and building ID, whatever the IDs of nodes and streets."""
    paths = {
        min(tuple(line.coords), tuple(line.coords)[::-1]): round(v, 9)
        for line, v in zip(img.paths.geometry, img.paths["Ab_sc"], strict=True)
    }
    nodes = {
        (p.x, p.y): round(v, 9) for p, v in zip(img.nodes.geometry, img.nodes["Bc_sc"], strict=True)
    }
    districts = _districts_by_points(img)
    landmarks = dict(
        zip(img.landmarks["buildingID"], img.landmarks["gScore_sc"].round(9), strict=True)
    )
    return paths, nodes, districts, landmarks


@pytest.mark.parametrize("layout", ["range_index", "sparse_ids", "shuffled"])
def test_the_result_does_not_depend_on_the_layout(image, layout):
    order = np.random.default_rng(1).permutation(120)
    other = _image(layout, buildings_order=order)
    for name, mine, theirs in zip(
        ("paths", "nodes", "districts", "landmarks"), _summary(image), _summary(other), strict=True
    ):
        assert mine == theirs, f"{name} differ with {layout}"


def test_a_given_district_network_does_not_depend_on_its_layout(image):
    """The district network given in another layout (shuffled rows, another index) gives the
    same districts, and is left as it was."""
    nodes, edges = cat.network_in("city", "id_index")
    district_nodes, district_edges = cat.network_in("city", "shuffled")
    copies = inv.snapshot(district_nodes, district_edges)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        given = ci.image_of_the_city(
            nodes=nodes,
            edges=edges,
            district_nodes=district_nodes,
            district_edges=district_edges,
            elements=("nodes", "districts"),
            config=CONFIG,
        )
    inv.assert_unchanged([district_nodes, district_edges], copies)
    assert given.metadata["district_network"] == "given"
    assert _districts_by_points(given) == _districts_by_points(image)
    for a, b in zip(given.districts.geometry, image.districts.geometry, strict=True):
        assert a.symmetric_difference(b).area < 1e-6 * b.area


def test_district_layers_come_together():
    nodes, edges = cat.network_in("city", "id_index")
    with pytest.raises(ValueError, match="together"):
        ci.image_of_the_city(nodes=nodes, edges=edges, district_nodes=nodes, config=CONFIG)


def test_to_file_writes_every_column(image, tmp_path):
    img = ci.CityImage(
        paths=image.paths.assign(fixme="a", FIXME="b", fid="x", lanes=[[1, 2]] * len(image.paths)),
        nodes=image.nodes.assign(waiting=pd.to_timedelta(1, unit="s")),
        edges=image.edges,
        districts=image.districts,
        landmarks=image.landmarks,
        config=image.config,
        metadata=image.metadata,
    )
    path = tmp_path / "image.gpkg"
    img.to_file(str(path))
    for name, layer in img.layers().items():
        back = gpd.read_file(path, layer=name)
        assert len(back) == len(layer), f"{name}: rows lost"
        assert len(back.columns) == len(layer.columns), (
            f"{name}: columns lost: {sorted(map(str, layer.columns))} -> {sorted(back.columns)}"
        )


def test_from_file_gives_back_what_to_file_wrote(image, tmp_path):
    uses = [["retail", None], [], ["a, b", float("nan")], ("office",), {"religious"}]
    landmarks = image.landmarks.copy()
    landmarks["land_uses"] = [uses[k % len(uses)] for k in range(len(landmarks))]
    landmarks["levels"] = [[np.int64(k), None, 2.5] for k in range(len(landmarks))]
    img = ci.CityImage(
        paths=image.paths,
        nodes=image.nodes,
        edges=image.edges,
        districts=image.districts,
        landmarks=landmarks,
        config=image.config,
        metadata=image.metadata,
    )
    path = str(tmp_path / "image.gpkg")
    img.to_file(path)
    back = ci.CityImage.from_file(path)
    for name, layer in img.layers().items():
        inv.assert_same_after_geopackage(layer, getattr(back, name), name=name)
    assert list(back.paths.index) == list(back.paths["edgeID"])
    assert list(back.nodes.index) == list(back.nodes["nodeID"])
    assert back.metadata == image.metadata
    assert back.config is None


def test_to_file_of_points_and_polygons(tmp_path):
    img = ci.CityImage(
        paths=None,
        nodes=gpd.GeoDataFrame({"nodeID": [1]}, geometry=[Point(0, 0)], crs=cat.CRS),
        edges=None,
        districts=None,
        landmarks=gpd.GeoDataFrame({"buildingID": [1]}, geometry=[box(0, 0, 1, 1)], crs=cat.CRS),
        config=CONFIG,
        metadata={},
    )
    path = tmp_path / "small.gpkg"
    img.to_file(str(path))
    assert len(gpd.read_file(path, layer="nodes")) == 1
    assert len(gpd.read_file(path, layer="landmarks")) == 1


# --- centrality_margin --------------------------------------------------------------------


def _study_part(nodes, edges, share=0.6):
    """The streets with both ends in the middle ``share`` of the network's extent, and their
    nodes: a study area within the wider network."""
    xmin, ymin, xmax, ymax = edges.total_bounds
    dx, dy = (xmax - xmin) * (1 - share) / 2, (ymax - ymin) * (1 - share) / 2
    inside = nodes[nodes.within(box(xmin + dx, ymin + dy, xmax - dx, ymax - dy))]["nodeID"]
    part = edges[edges["u"].isin(inside) & edges["v"].isin(inside)]
    kept = set(part["u"]) | set(part["v"])
    return nodes[nodes["nodeID"].isin(kept)].copy(), part.copy()


def _downloaded(monkeypatch, study, wider, margin):
    """``image_of_the_city`` on a place whose study-area download is ``study`` and whose download
    widened by ``margin`` is ``wider`` (no live OSM)."""

    def fake(query, *, download_method, network_type, crs, distance):
        nodes, edges = wider if distance > 500 else study
        return nodes.copy(), edges.copy()

    monkeypatch.setattr(ci.osm, "network_from_osm", fake)
    config = ci.CityImageConfig(min_district_size=5, centrality_margin=margin)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ci.image_of_the_city(
            (0.0, 0.0),
            download_method="distance_from_point",
            distance=500,
            crs=cat.CRS,
            elements=("nodes", "paths"),
            config=config,
        )


def _same_network(a, b):
    for frame in ("nodes", "paths"):
        x, y = getattr(a, frame), getattr(b, frame)
        key = "nodeID" if frame == "nodes" else "edgeID"
        assert list(x[key]) == list(y[key]), f"{frame} IDs differ"
        assert x.geometry.geom_equals_exact(y.geometry, 1e-9).all(), f"{frame} geometry differs"


def test_centrality_margin_with_the_same_network_changes_nothing(monkeypatch):
    city = cat.network("city")
    plain = _downloaded(monkeypatch, city, city, 0)
    margin = _downloaded(monkeypatch, city, city, 300)
    _same_network(plain, margin)
    for frame, columns in (("nodes", ["Bc", "Bc_sc", "lynch_class"]), ("paths", ["Ab", "Ab_sc"])):
        pd.testing.assert_frame_equal(
            getattr(plain, frame)[columns], getattr(margin, frame)[columns], check_exact=False
        )


def test_centrality_margin_takes_the_wider_networks_values(monkeypatch):
    city = cat.network("city")
    study = _study_part(*city)
    plain = _downloaded(monkeypatch, study, city, 0)
    margin = _downloaded(monkeypatch, study, city, 300)
    wide = _downloaded(monkeypatch, city, city, 0)  # the wider network's own image
    _same_network(plain, margin)

    at_point = {
        (round(p.x, 6), round(p.y, 6)): bc
        for p, bc in zip(wide.nodes.geometry, wide.nodes["Bc"], strict=True)
    }
    for point, bc in zip(margin.nodes.geometry, margin.nodes["Bc"], strict=True):
        expected = at_point.get((round(point.x, 6), round(point.y, 6)), np.nan)
        assert (np.isnan(bc) and np.isnan(expected)) or np.isclose(bc, expected), (point, bc)
    known = margin.paths["Ab"].dropna()
    assert known.isin(wide.paths["Ab"]).all(), "a path's Ab is none of the wider network's"
    for frame, score in (("nodes", "Bc"), ("paths", "Ab")):
        out = getattr(margin, frame)
        scaled = out[f"{score}_sc"].dropna()
        assert scaled.between(0, 1).all() and np.isclose(scaled.max(), 1.0)
        assert (out["lynch_class"] == lynch_classes(out[f"{score}_sc"], LYNCH_BINS)).all()


def test_centrality_margin_needs_a_place():
    nodes, edges = cat.network("city")
    config = ci.CityImageConfig(centrality_margin=100)
    with pytest.raises(ValueError, match="centrality_margin"):
        ci.image_of_the_city(nodes=nodes, edges=edges, elements=("nodes",), config=config)
