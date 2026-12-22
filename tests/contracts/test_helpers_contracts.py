"""Contracts of the public helpers that no larger function reaches.

- ``weight_nodes``: a node's count is the number of services within ``radius`` of it, written to
  the graph node of its ``nodeID`` and to the frame row of the node, whatever the index.
- ``dual_id_dict``: the values re-keyed by the attribute of each dual node.
- ``classify_land_use``: a value takes the class of the category listing it (in any case and
  spacing), others are kept; a list cell gives its classes once each, in order; a missing or empty
  cell is missing (None or NaN). The input is not modified.
- OSM land-use triplets ``"<token>:<group>:<domain>"``: ``find_unclassified_osm_tokens``
  finds the UNCLASSIFIED ones; ``apply_manual_triplet_overrides`` changes their group where the
  token has an override, and nothing else; ``find_land_use_values_matching`` finds the labels
  matching a pattern; ``build_duplicate_tokens_map`` the values listed in several groups.
- Colour helpers: ``normalize`` is the linear map between the two ranges; ``lighten_color`` keeps
  the hue, never darkens for an amount in [0, 1] and changes nothing at 1; ``rand_cmap`` has
  ``nlabels`` colours (one at least), the same for the same seed, without touching NumPy's global
  random state; ``random_colors_list`` gives ``nlabels`` colours within their bounds.
- Missing values: every helper that reads a data value takes ``None``, NaN, ``pd.NA`` and
  ``NaT`` alike, alone or in a list, as ``None`` (see ``MISSING_READERS``).
"""

from __future__ import annotations

import colorsys
import re
from collections import Counter

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from shapely.geometry import Point

import cityImage as ci
from cityImage.landuse.classify import UNCLASSIFIED
from cityImage.plotting.colors import _rgb_to_hls
from tests.contracts import catalogue as cat
from tests.contracts import invariants as inv

# --- weight_nodes ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    nodes=st.lists(
        st.tuples(st.integers(0, 30), st.integers(0, 30)), min_size=1, max_size=8, unique=True
    ),
    services=st.lists(st.tuples(st.integers(0, 30), st.integers(0, 30)), max_size=12),
    radius=st.sampled_from([5.5, 12.5, 40.5]),
    layout=st.sampled_from(["ids", "range", "shuffled"]),
)
def test_weight_nodes(nodes, services, radius, layout):
    # nodes and services on a 10 m grid, offset by 3 m: none at exactly ``radius`` from a node
    frame = gpd.GeoDataFrame(
        {"nodeID": [5 + 2 * k for k in range(len(nodes))]},
        geometry=[Point(10 * x, 10 * y) for x, y in nodes],
        crs=cat.CRS,
    )
    if layout == "ids":
        frame = frame.set_index("nodeID", drop=False).rename_axis(None)
    elif layout == "shuffled":
        frame = frame.sample(frac=1, random_state=2)
    service_frame = gpd.GeoDataFrame(
        geometry=[Point(10 * x + 3, 10 * y + 3) for x, y in services], crs=cat.CRS
    )
    graph = nx.Graph()
    graph.add_nodes_from(frame["nodeID"])
    ci.weight_nodes(frame, service_frame, graph, "jobs", radius=radius)
    for node_id, point, count in zip(frame["nodeID"], frame.geometry, frame["jobs"], strict=True):
        expected = sum(point.distance(s) <= radius for s in service_frame.geometry)
        assert count == expected
        assert graph.nodes[node_id]["jobs"] == expected


def test_dual_id_dict():
    graph = nx.Graph()
    graph.add_nodes_from([(0, {"edgeID": 17}), (1, {"edgeID": 4}), (2, {"edgeID": 9})])
    assert ci.graph.dual_id_dict({0: 0.5, 2: 1.0}, graph, "edgeID") == {17: 0.5, 9: 1.0}


# --- classify_land_use ----------------------------------------------------------------------

CATEGORIES = [["shop", "Retail ", "kiosk"], ["school", "university"], [3]]
STRINGS = ["commercial", "education", "three"]


def _expected_class(value):
    for raw_values, target in zip(CATEGORIES, STRINGS, strict=True):
        for raw in raw_values:
            if value == raw or str(value).strip().lower() == str(raw).strip().lower():
                return target
    return value


cells = st.one_of(
    st.sampled_from(["shop", "SHOP", " Retail", "school", "church", 3, "3", None, np.nan, ""]),
    st.lists(st.sampled_from(["shop", "kiosk", "university", "church", None]), max_size=4),
)


@given(column=st.lists(cells, min_size=1, max_size=8))
def test_classify_land_use(column):
    frame = gpd.GeoDataFrame(
        {"raw": pd.Series(column, dtype=object)},
        geometry=[Point(k, 0) for k in range(len(column))],
        crs=cat.CRS,
    )
    frame.index = 100 + np.arange(len(frame))[::-1]
    copies = inv.snapshot(frame)
    out = ci.classify_land_use(frame, "raw", "lu", CATEGORIES, STRINGS)
    inv.assert_unchanged([frame], copies)
    assert out.index.equals(frame.index)
    for cell, got in zip(column, out["lu"], strict=True):
        if isinstance(cell, list):
            classes = list(dict.fromkeys(_expected_class(v) for v in cell if v is not None))
            assert got == classes if classes else _missing(got)
        elif cell is None or (isinstance(cell, float) and np.isnan(cell)) or cell == "":
            assert _missing(got)
        else:
            assert got == _expected_class(cell)


def _missing(value):
    return value is None or (isinstance(value, float) and np.isnan(value))


def test_classify_land_use_needs_one_class_per_category():
    frame = pd.DataFrame({"raw": ["shop"]})
    with pytest.raises(ValueError):
        ci.classify_land_use(frame, "raw", "lu", CATEGORIES, STRINGS[:2])


# --- OSM land-use triplets ------------------------------------------------------------------

GROUPS = sorted({group for groups in ci.landuse.OSM_DOMAIN_GROUPS.values() for group in groups})
triplets = st.one_of(
    st.builds(
        lambda token, group, domain: f"{token}:{group}:{domain}",
        st.sampled_from(["bakery", "chapel", "foo", "bar"]),
        st.sampled_from([UNCLASSIFIED, GROUPS[0], GROUPS[-1]]),
        st.sampled_from(["shop", "amenity", "building"]),
    ),
    st.just("malformed"),
)
raw_cells = st.one_of(st.lists(triplets, max_size=4), triplets, st.none())


def _triplets_of(cell):
    if cell is None:
        return []
    return cell if isinstance(cell, list) else [cell]


@given(column=st.lists(raw_cells, min_size=1, max_size=6))
def test_unclassified_tokens_and_their_overrides(column):
    frame = pd.DataFrame({"land_uses_raw": pd.Series(column, dtype=object)})
    copies = inv.snapshot(frame)
    every = [t for cell in column for t in _triplets_of(cell)]
    unclassified = [t for t in every if t.count(":") == 2 and t.split(":")[1] == UNCLASSIFIED]

    counts = ci.find_unclassified_osm_tokens(frame, mode="triplet")
    assert dict(counts) == dict(Counter(unclassified))
    tokens = ci.find_unclassified_osm_tokens(frame, return_counts=False)
    assert tokens == sorted({t.split(":")[0] for t in unclassified})

    overrides = {"bakery": GROUPS[0], "chapel": GROUPS[-1]}
    out = ci.apply_manual_triplet_overrides(frame, overrides)
    inv.assert_unchanged([frame], copies)
    for cell, got in zip(column, out["land_uses_raw"], strict=True):
        expected = []
        for t in _triplets_of(cell):
            token, *rest = t.split(":")
            if t.count(":") == 2 and rest[0] == UNCLASSIFIED and token in overrides:
                t = f"{token}:{overrides[token]}:{rest[1]}"
            expected.append(t)
        assert got == expected


def test_overrides_must_name_a_known_group():
    frame = pd.DataFrame({"land_uses_raw": [[f"foo:{UNCLASSIFIED}:shop"]]})
    with pytest.raises(ValueError):
        ci.apply_manual_triplet_overrides(frame, {"foo": "not a group"})
    with pytest.raises(ValueError):
        ci.apply_manual_triplet_overrides(frame, {})


@given(
    column=st.lists(
        st.one_of(
            st.lists(
                st.sampled_from(["shop_food", "Shop_retail", "office", "workshop"]), max_size=3
            ),
            st.sampled_from(["shop_food", "office", None]),
        ),
        min_size=1,
        max_size=6,
    ),
    ignore_case=st.booleans(),
)
def test_find_land_use_values_matching(column, ignore_case):
    frame = pd.DataFrame({"land_uses": pd.Series(column, dtype=object)})
    labels = [
        v for cell in column for v in (cell if isinstance(cell, list) else [cell]) if v is not None
    ]
    rx = re.compile("^shop", re.IGNORECASE if ignore_case else 0)
    matched = [v for v in labels if rx.search(v)]
    counts = ci.landuse.find_land_use_values_matching(
        frame, pattern="^shop", ignore_case=ignore_case
    )
    assert dict(counts) == dict(Counter(matched))
    assert ci.landuse.find_land_use_values_matching(
        frame, pattern="^shop", ignore_case=ignore_case, return_counts=False
    ) == sorted(set(matched))


def test_build_duplicate_tokens_map():
    duplicates = ci.landuse.build_duplicate_tokens_map()
    places = {}
    for domain, groups in ci.landuse.OSM_DOMAIN_GROUPS.items():
        for group, values in groups.items():
            for value in values:
                if value:
                    places.setdefault(value, set()).add(f"{group}:{domain}")
    assert duplicates == {v: origins for v, origins in places.items() if len(origins) > 1}


# --- colours --------------------------------------------------------------------------------


@given(
    n=st.floats(-1e3, 1e3),
    a=st.floats(-100, 100),
    width1=st.floats(0.5, 100),
    b=st.floats(-100, 100),
    width2=st.floats(-100, 100),
)
def test_normalize(n, a, width1, b, width2):
    got = ci.plotting.colors._normalize(n, (a, a + width1), (b, b + width2))
    assert got == pytest.approx(b + width2 * (n - a) / width1, rel=1e-9, abs=1e-9)
    assert ci.plotting.colors._normalize(a, (a, a + width1), (b, b + width2)) == pytest.approx(b)


@given(
    rgb=st.tuples(st.floats(0, 1), st.floats(0, 1), st.floats(0, 1)),
    amount=st.floats(0, 1),
)
@example(rgb=(1.0, 1.0, 1e-09), amount=0.0)  # colorsys divides by zero on Python 3.10
def test_lighten_color(rgb, amount):
    lighter = ci.plotting.colors._lighten_color(rgb, amount)
    # cityImage's rgb_to_hls: colorsys's divides by zero on Python 3.10 for some light colours.
    hue, light, saturation = _rgb_to_hls(*rgb)
    new_hue, new_light, _ = _rgb_to_hls(*lighter)
    assert new_light >= light - 1e-9
    assert all(0 - 1e-9 <= c <= 1 + 1e-9 for c in lighter)
    assert ci.plotting.colors._lighten_color(rgb, 1.0) == pytest.approx(rgb, abs=1e-9)
    if saturation > 1e-6 and 1e-6 < new_light < 1 - 1e-6:
        turn = abs(new_hue - hue) % 1.0  # a hue is an angle: 0 and 1 are the same hue
        assert min(turn, 1.0 - turn) <= 1e-6


@pytest.mark.parametrize("nlabels", [0, 1, 2, 7])
@pytest.mark.parametrize("type_color", ["soft", "bright"])
def test_rand_cmap(nlabels, type_color):
    state = np.random.get_state()
    cmap = ci.rand_cmap(nlabels, type_color=type_color, seed=3)
    again = ci.rand_cmap(nlabels, type_color=type_color, seed=3)
    after = np.random.get_state()
    assert all(np.array_equal(x, y) for x, y in zip(state[1:2], after[1:2], strict=True))
    assert max(nlabels, 1) == cmap.N
    assert [cmap(i) for i in range(cmap.N)] == [again(i) for i in range(again.N)]


@pytest.mark.parametrize("hsv", [False, True])
@pytest.mark.parametrize("nlabels", [0, 1, 5])
def test_random_colors_list(nlabels, hsv):
    colors = ci.plotting.colors._random_colors_list(nlabels, vmin=0.3, vmax=0.6, hsv=hsv)
    assert len(colors) == nlabels
    for color in colors:
        assert len(color) == 3 and all(0 <= c <= 1 for c in color)
        value = color[2] if hsv else colorsys.rgb_to_hsv(*color)[2]
        assert 0.3 - 1e-9 <= value <= 0.6 + 1e-9


def test_kindlmann_runs_from_black_to_white():
    cmap = ci.plotting.kindlmann()
    assert cmap(0.0)[:3] == pytest.approx((0, 0, 0)) and cmap(1.0)[:3] == pytest.approx((1, 1, 1))


# --- None, NaN, pd.NA and NaT are one missing value -------------------------------------------

MISSING = {"None": None, "NaN": np.nan, "pd.NA": pd.NA, "NaT": pd.NaT, "float nan": float("nan")}


def _missing_readers():
    from cityImage._districts import _highway_values
    from cityImage.io import _gpkg_value
    from cityImage.landuse.utils import _clean_tokens, _normalize_token, _to_list
    from cityImage.osm import _unit_overlaps_for_land_uses

    return {
        "_clean_tokens": _clean_tokens,
        "_normalize_token": _normalize_token,
        "_to_list": _to_list,
        "_unit_overlaps_for_land_uses": _unit_overlaps_for_land_uses,
        "_highway_values": _highway_values,
        "_gpkg_value": _gpkg_value,
    }


MISSING_READERS = list(_missing_readers())
# Not checked on lists: _normalize_token takes a single value, _to_list hands a list back as given.
SCALAR_ONLY = {"_normalize_token", "_to_list"}
# Checked on lists only: a missing value alone goes to the GeoPackage as it is, and is NULL there.
LIST_ONLY = {"_gpkg_value"}


@pytest.mark.parametrize("missing", list(MISSING))
@pytest.mark.parametrize("reader", MISSING_READERS)
def test_every_missing_value_reads_as_none(reader, missing):
    read = _missing_readers()[reader]
    if reader not in LIST_ONLY:
        assert read(MISSING[missing]) == read(None)
    if reader not in SCALAR_ONLY:
        assert read(["retail", MISSING[missing]]) == read(["retail", None])
