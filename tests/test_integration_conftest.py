"""Offline tests for how the live-OSM tests tell an unreachable Overpass endpoint from a failure."""

from __future__ import annotations

import pytest

requests = pytest.importorskip("requests")
ox = pytest.importorskip("osmnx")

from tests.integration import conftest  # noqa: E402

ResponseStatusCodeError = ox._errors.ResponseStatusCodeError


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_a_busy_endpoint_is_unreachable(status):
    error = ResponseStatusCodeError(f"'overpass-api.de' responded: {status} Bad Gateway # busy")

    assert conftest._is_unreachable(error)
    assert conftest._describe(error) == f"ResponseStatusCodeError ({status})"


def test_a_connection_failure_is_unreachable():
    assert conftest._is_unreachable(requests.exceptions.ConnectTimeout())


@pytest.mark.parametrize(
    "error",
    [
        ResponseStatusCodeError("'overpass-api.de' responded: 400 Bad Request # bad query"),
        ValueError("a cityImage bug"),
    ],
)
def test_any_other_error_still_fails(error):
    assert not conftest._is_unreachable(error)


def test_the_wait_for_a_slot_is_never_shortened():
    wait = conftest._limited_pause(lambda *a, **k: 30)
    assert wait("https://overpass-api.de/api") == 30

    too_long = conftest._limited_pause(lambda *a, **k: conftest.MAX_PAUSE + 1)
    with pytest.raises(conftest.OverpassBusyError, match="asked to wait"):
        too_long("https://overpass-api.de/api")


def test_an_endpoint_still_running_a_query_is_not_sent_another():
    checks = []

    def always_running(*args, **kwargs):
        checks.append(1)
        return limited(*args, **kwargs)  # OSMnx checks again through the module

    limited = conftest._limited_pause(always_running)
    with pytest.raises(conftest.OverpassBusyError, match="still running a query"):
        limited("https://overpass-api.de/api")
    assert len(checks) == conftest.MAX_RETRIES + 1


def test_an_endpoint_of_ones_own_replaces_the_public_ones(monkeypatch):
    import importlib

    monkeypatch.setenv("CITYIMAGE_OVERPASS_URL", "http://localhost:12346/api/")
    own = importlib.reload(conftest)
    try:
        assert own.OVERPASS_ENDPOINTS == ("http://localhost:12346/api",)
    finally:
        monkeypatch.delenv("CITYIMAGE_OVERPASS_URL")
        importlib.reload(conftest)
    assert conftest.OVERPASS_ENDPOINTS == conftest.PUBLIC_OVERPASS_ENDPOINTS


def test_the_slot_check_stays_on_wherever_status_answers(monkeypatch):
    monkeypatch.setattr(ox.settings, "overpass_url", ox.settings.overpass_url)
    monkeypatch.setattr(ox.settings, "overpass_rate_limit", ox.settings.overpass_rate_limit)
    conftest._use("http://localhost:12346/api")
    assert ox.settings.overpass_rate_limit
    conftest._use("https://overpass.kumi.systems/api")
    assert not ox.settings.overpass_rate_limit
