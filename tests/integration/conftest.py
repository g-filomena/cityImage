"""Live-OSM test settings: a reachable Overpass endpoint, a shorter timeout, and an unreachable
service reported as a skip rather than a failure.

The public Overpass endpoint (overpass-api.de) often refuses connections from CI runners, or
answers that it is at capacity (502, 429...): the test would fail although cityImage never ran.
A test that cannot reach OSM runs again on another endpoint, while one answers, then is skipped with
the reason; any other error still fails.

OSMnx retries a request answered 429 or 504 without limit, and waits as long as the endpoint's
/status asks: a throttled endpoint would hold a test until the CI job times out. Here a request is
retried at most ``MAX_RETRIES`` times, and a wait longer than ``MAX_PAUSE`` seconds is not cut
short: the request is not sent and the test is skipped. A query is never sent before the endpoint
says a slot is free.

``CITYIMAGE_OVERPASS_URL`` (e.g. ``http://localhost:12346/api``) points the tests at that endpoint
alone, such as an Overpass instance of one's own, and never at the public ones.
"""

from __future__ import annotations

import os
import re
from functools import wraps
from urllib.parse import urlsplit

import pytest

requests = pytest.importorskip("requests")
ox = pytest.importorskip("osmnx")

PUBLIC_OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
)
OVERPASS_ENDPOINTS = (
    (os.environ["CITYIMAGE_OVERPASS_URL"].rstrip("/"),)
    if os.environ.get("CITYIMAGE_OVERPASS_URL")
    else PUBLIC_OVERPASS_ENDPOINTS
)
# Mirrors whose /status answers with an error page: OSMnx would then wait its default minute
# before every request, so their slot check is off (the tests send their queries one at a time).
NO_STATUS_ENDPOINTS = {"https://overpass.kumi.systems/api"}
PROBE_TIMEOUT = 20  # seconds to wait for an endpoint to answer the probe
REQUESTS_TIMEOUT = 60  # seconds for each OSM request (OSMnx's default is 180)
UNREACHABLE = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)
# An endpoint that answers with one of these statuses is busy or throttling, not broken.
BUSY_STATUSES = (429, 502, 503, 504)
ResponseStatusCodeError = getattr(getattr(ox, "_errors", None), "ResponseStatusCodeError", ())
MAX_RETRIES = 2  # retries of a request answered 429 or 504, after the first attempt
MAX_PAUSE = 60  # seconds to wait, at most, for a slot on the endpoint
_overpass = getattr(ox, "_overpass", None)


class OverpassBusyError(Exception):
    """An endpoint kept answering 429 or 504 to a request after ``MAX_RETRIES`` retries, or
    asked to wait longer than the tests do."""


# Why each endpoint was found unusable, in the order tried; reported when a test is skipped.
_failures: dict[str, str] = {}


def _host(endpoint: str) -> str:
    return urlsplit(endpoint).hostname or endpoint


def _probe(endpoint: str) -> str | None:
    """Why an Overpass endpoint does not answer a tiny query in time, or None if it does.

    The probe sends OSMnx's own headers: endpoints refuse a request without a meaningful
    User-Agent (overpass-api.de with 406, overpass.kumi.systems with 429), so a probe sent with
    the ``requests`` default would reject an endpoint OSMnx can use.
    """
    headers = {
        "User-Agent": ox.settings.http_user_agent,
        "referer": ox.settings.http_referer,
        "Accept-Language": ox.settings.http_accept_language,
    }
    try:
        response = requests.get(
            f"{endpoint}/interpreter",
            params={"data": "[out:json][timeout:5];node(1);out;"},
            headers=headers,
            timeout=PROBE_TIMEOUT,
        )
    except UNREACHABLE as error:
        return type(error).__name__
    return None if response.ok else f"HTTP {response.status_code}"


def _first_reachable(skip=()) -> str | None:
    """The first endpoint, in order and not in ``skip``, that answers."""
    for endpoint in OVERPASS_ENDPOINTS:
        if endpoint in skip:
            continue
        failure = _probe(endpoint)
        if failure is None:
            return endpoint
        _failures[endpoint] = f"{failure} on the probe"
    return None


def _use(endpoint: str) -> None:
    ox.settings.overpass_url = endpoint
    ox.settings.overpass_rate_limit = endpoint not in NO_STATUS_ENDPOINTS


def _limited_request(request):
    """OSMnx's Overpass request, with its retries of a 429 or 504 answer limited.

    OSMnx retries by calling ``_overpass_request`` again from inside it, through the module, so
    every retry passes through this wrapper: the depth of the calls counts the retries.
    """
    depth = 0

    @wraps(request)
    def wrapper(*args, **kwargs):
        nonlocal depth
        if depth > MAX_RETRIES:
            raise OverpassBusyError(
                f"{_host(ox.settings.overpass_url)} answered 429 or 504 "
                f"{MAX_RETRIES + 1} times in a row"
            )
        depth += 1
        try:
            return request(*args, **kwargs)
        finally:
            depth -= 1

    return wrapper


def _limited_pause(get_pause):
    """OSMnx's wait for an Overpass slot, or OverpassBusyError when the endpoint asks for more
    than ``MAX_PAUSE`` seconds or still runs a query after ``MAX_RETRIES`` checks.

    The wait the endpoint asks for is never shortened: a query sent before a slot is free is
    answered 429, and an endpoint bans a client that keeps doing it.
    """
    depth = 0

    @wraps(get_pause)
    def wrapper(*args, **kwargs):
        nonlocal depth
        host = _host(ox.settings.overpass_url)
        if depth > MAX_RETRIES:
            raise OverpassBusyError(f"{host} was still running a query after {depth} checks")
        depth += 1
        try:
            pause = get_pause(*args, **kwargs)
        finally:
            depth -= 1
        if pause > MAX_PAUSE:
            raise OverpassBusyError(f"{host} asked to wait {pause:.0f} s for a slot")
        return pause

    return wrapper


@pytest.fixture(scope="session", autouse=True)
def overpass_endpoint():
    """Point OSMnx at the first endpoint that answers, with a shorter request timeout and limited
    retries and waits."""
    ox.settings.requests_timeout = REQUESTS_TIMEOUT
    with pytest.MonkeyPatch.context() as patch:
        if hasattr(_overpass, "_overpass_request"):
            patch.setattr(
                _overpass, "_overpass_request", _limited_request(_overpass._overpass_request)
            )
        if hasattr(_overpass, "_get_overpass_pause"):
            patch.setattr(
                _overpass, "_get_overpass_pause", _limited_pause(_overpass._get_overpass_pause)
            )
        endpoint = _first_reachable()
        if endpoint is not None:
            _use(endpoint)
        # None: every test that needs OSM is skipped by pytest_runtest_call below
        yield endpoint


def _busy_status(error: Exception) -> int | None:
    """The status of an OSMnx error for an endpoint that answered it is busy, else None."""
    if not isinstance(error, ResponseStatusCodeError):
        return None
    match = re.search(r"responded: (\d{3})", str(error))
    status = int(match.group(1)) if match else None
    return status if status in BUSY_STATUSES else None


def _is_unreachable(error: Exception) -> bool:
    """Whether ``error`` says the endpoint could not serve the request, not that cityImage failed."""
    return isinstance(error, UNREACHABLE + (OverpassBusyError,)) or _busy_status(error) is not None


def _describe(error: Exception) -> str:
    """The error's type and the host it could not reach."""
    status = _busy_status(error)
    if status is not None:
        return f"{type(error).__name__} ({status})"
    url = getattr(getattr(error, "request", None), "url", None)
    host = urlsplit(url).hostname if url else None
    return f"{type(error).__name__} from {host}" if host else type(error).__name__


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Run a test that could not reach OSM again on another endpoint, while one answers; then
    report it as skipped, with the reason.

    An endpoint that stops answering mid-run (overpass-api.de throttles a client that has sent many
    queries, by refusing its connections) rarely answers again within the run, so each new attempt
    goes to an endpoint not yet tried. Later tests stay on the endpoint that worked.
    """
    try:
        return (yield)
    except Exception as error:
        if not _is_unreachable(error):
            raise
        _failures[ox.settings.overpass_url] = f"{_describe(error)} in the test"
    tried = {ox.settings.overpass_url}
    while (endpoint := _first_reachable(skip=tried)) is not None:
        tried.add(endpoint)
        _use(endpoint)
        try:
            item.runtest()
            return None
        except Exception as error:
            if not _is_unreachable(error):
                raise
            _failures[endpoint] = f"{_describe(error)} in the test"
    reasons = "; ".join(
        f"{_host(endpoint)}: {_failures.get(endpoint, 'not tried')}"
        for endpoint in OVERPASS_ENDPOINTS
    )
    pytest.skip(f"OSM unreachable on every endpoint ({reasons})")
