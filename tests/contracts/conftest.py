"""Hypothesis profiles: ``default`` for every run, ``thorough`` (HYPOTHESIS_PROFILE=thorough) for a
long search, e.g. on gdsl1 before a release, ``noshrink`` to replay a seed without shrinking."""

from __future__ import annotations

import os

from hypothesis import HealthCheck, Phase, settings

settings.register_profile(
    "default",
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.register_profile(
    "thorough",
    max_examples=2000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
# To reproduce a failure quickly from its seed: no shrinking, the case as it was drawn.
settings.register_profile(
    "noshrink",
    max_examples=2000,
    deadline=None,
    phases=[Phase.explicit, Phase.reuse, Phase.generate],
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
