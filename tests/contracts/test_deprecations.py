"""Contracts of the names deprecated in 3.2 (``cityImage._deprecation``).

For every entry of the table:

- the old name, at the top level and in its module, gives the very object of the new name, with
  a ``FutureWarning`` that names both and the version that removes it, raised at the caller's line;
- the new name is public and the old one is not listed as public;
- the new name is quiet;
- a private name says, in its warning, why it goes;
- a name that left the top level warns there only, and stays public and quiet in its module;
- a replaced function warns when called, at the caller's line, and scores as its replacement
  does with the same weights.

A submodule is reached from the package (``ci.landuse``) without importing it first.
"""

from __future__ import annotations

import warnings
from importlib import import_module

import pytest

import cityImage as ci
from cityImage import _deprecation

RENAMED = sorted(_deprecation.RENAMED.items())
PRIVATE = sorted(_deprecation.PRIVATE.items())
MOVED = sorted(_deprecation.MOVED.items())


def _deprecated_access(owner, name):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = getattr(owner, name)
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1, f"{name}: {[str(w.message) for w in caught]}"
    assert future[0].filename == __file__, f"{name}: warned at {future[0].filename}"
    return value, str(future[0].message)


def _quiet_access(owner, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return getattr(owner, name)


@pytest.mark.parametrize(("old", "target"), RENAMED, ids=[old for old, _ in RENAMED])
def test_a_renamed_name_gives_the_new_object_with_a_warning(old, target):
    module_name, new = target
    module = import_module(f"cityImage.{module_name}")
    obj = _quiet_access(module, new)

    value, message = _deprecated_access(ci, old)
    assert value is obj
    assert f"cityImage.{old}" in message and f"cityImage.{new}" in message
    assert _deprecation.REMOVED_IN in message

    value, message = _deprecated_access(module, old)
    assert value is obj
    assert new in message

    assert new in ci._PUBLIC_SYMBOLS and old not in ci._PUBLIC_SYMBOLS
    assert _quiet_access(ci, new) is obj


@pytest.mark.parametrize(("old", "target"), PRIVATE, ids=[old for old, _ in PRIVATE])
def test_a_private_name_gives_the_object_with_a_warning_saying_why(old, target):
    module_name, private, why = target
    assert private.startswith("_")
    module = import_module(f"cityImage.{module_name}")
    obj = getattr(module, private)
    for owner, where in ((ci, "cityImage"), (module, f"cityImage.{module_name}")):
        value, message = _deprecated_access(owner, old)
        assert value is obj
        assert f"{where}.{old}" in message and why in message
        assert _deprecation.REMOVED_IN in message
    assert old not in ci._PUBLIC_SYMBOLS


@pytest.mark.parametrize(("name", "module_name"), MOVED, ids=[name for name, _ in MOVED])
def test_a_moved_name_warns_at_the_top_level_only(name, module_name):
    module = import_module(f"cityImage.{module_name}")
    obj = _quiet_access(module, name)
    value, message = _deprecated_access(ci, name)
    assert value is obj
    assert f"cityImage.{name}" in message and f"cityImage.{module_name}.{name}" in message
    assert _deprecation.REMOVED_IN in message
    assert name not in ci._PUBLIC_SYMBOLS


def _scored_buildings():
    from tests.contracts.test_landmark_contracts import _scored

    return _scored()


@pytest.mark.parametrize(
    ("old", "new", "kwargs"),
    [
        ("compute_global_scores", "score_buildings_global", {}),
        ("compute_local_scores", "score_buildings_local", {"rescaling_radius": 120}),
    ],
)
def test_a_replaced_scorer_warns_and_scores_as_its_replacement(old, new, kwargs):
    import pandas as pd

    module, replacement = _deprecation.REPLACED[old]
    assert replacement == new
    deprecated = _quiet_access(ci, old)
    assert deprecated is getattr(import_module(f"cityImage.{module}"), old)
    assert old not in ci._PUBLIC_SYMBOLS and new in ci._PUBLIC_SYMBOLS
    kind = "GLOBAL" if "global" in old else "LOCAL"
    index = getattr(ci.scoring, f"DEFAULT_{kind}_INDEX_WEIGHTS")
    component = getattr(ci.scoring, f"DEFAULT_{kind}_COMPONENT_WEIGHTS")
    buildings = _scored_buildings()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = deprecated(buildings, index, component, *kwargs.values())
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1 and future[0].filename == __file__
    assert f"cityImage.{new}" in str(future[0].message)
    expected = getattr(ci, new)(
        buildings, index_weights=index, component_weights=component, **kwargs
    )
    pd.testing.assert_frame_equal(out, expected)


def test_a_deprecated_name_is_in_one_table_only():
    tables = (
        set(_deprecation.RENAMED),
        set(_deprecation.PRIVATE),
        set(_deprecation.MOVED),
        set(_deprecation.REPLACED),
    )
    assert sum(len(t) for t in tables) == len(set().union(*tables))


def test_every_submodule_is_reached_from_the_package():
    for name in ci._SUBMODULES:
        assert getattr(ci, name) is import_module(f"cityImage.{name}")


def test_an_unknown_name_is_still_an_attribute_error():
    with pytest.raises(AttributeError):
        ci.no_such_name  # noqa: B018
    with pytest.raises(AttributeError):
        import_module("cityImage.graph").no_such_name  # noqa: B018
