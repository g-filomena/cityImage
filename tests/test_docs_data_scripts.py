"""Offline tests of the script that builds the documentation dataset."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest
from shapely.geometry import Point

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_docs_data.py"


@pytest.fixture
def build_docs_data():
    spec = importlib.util.spec_from_file_location("build_docs_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _serve(monkeypatch, module, answers):
    """Answer the layer's description, then each query with the next of ``answers``."""
    replies = iter([{"maxRecordCount": 2}, *answers])

    def urlopen(url, timeout=None):
        return io.BytesIO(json.dumps(next(replies)).encode())

    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)


AREA = Point(-71.06, 42.36).buffer(0.01)
LAYER = "https://example.org/arcgis/rest/services/x/MapServer/0"


def test_a_query_the_server_refuses_names_the_layer_and_its_error(monkeypatch, build_docs_data):
    _serve(monkeypatch, build_docs_data, [{"error": {"code": 400, "message": "Invalid query"}}])

    with pytest.raises(RuntimeError, match="refused the query of .*MapServer/0.*Invalid query"):
        build_docs_data._query_layer(LAYER, AREA)


def test_a_layer_with_no_features_in_the_area_names_the_layer_and_the_box(
    monkeypatch, build_docs_data
):
    _serve(monkeypatch, build_docs_data, [{"type": "FeatureCollection", "features": []}])

    with pytest.raises(RuntimeError, match=r"MapServer/0 returned no features .*\(-71\.07"):
        build_docs_data._query_layer(LAYER, AREA)


def test_the_features_are_read_page_by_page(monkeypatch, build_docs_data):
    def feature(i):
        return {
            "type": "Feature",
            "properties": {"OBJECTID": i},
            "geometry": {"type": "Point", "coordinates": [-71.06, 42.36]},
        }

    pages = [
        {"type": "FeatureCollection", "features": [feature(1), feature(2)]},
        {"type": "FeatureCollection", "features": [feature(3)]},
        {"type": "FeatureCollection", "features": []},
    ]
    _serve(monkeypatch, build_docs_data, pages)

    gdf, count = build_docs_data._query_layer(LAYER, AREA)

    assert count == 3
    assert gdf["OBJECTID"].tolist() == [1, 2, 3]
