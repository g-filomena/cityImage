"""Offline tests for colour helpers in ``cityImage.plotting.colors``."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from cityImage.plotting.colors import kindlmann, rand_cmap


def test_rand_cmap_with_a_seed_is_reproducible_and_leaves_the_global_state():
    state = np.random.get_state()[1].copy()
    first, second = rand_cmap(5, seed=3), rand_cmap(5, seed=3)
    assert [first(i / 4) for i in range(5)] == [second(i / 4) for i in range(5)]
    assert (np.random.get_state()[1] == state).all()


def test_rand_cmap_bright_soft_and_invalid_type():
    np.random.seed(1)
    bright = rand_cmap(4, type_color="bright")
    assert isinstance(bright, LinearSegmentedColormap) and bright.N == 4  # one colour per label
    assert rand_cmap(7, type_color="soft").N == 7
    # An unknown type falls back to "bright" (still builds a valid N-colour map).
    assert rand_cmap(4, type_color="unknown").N == 4


def test_kindlmann_returns_colormap():
    cmap = kindlmann()
    assert isinstance(cmap, LinearSegmentedColormap)
    # Kindlmann runs dark->bright: the top of the map is markedly lighter than the bottom.
    assert sum(cmap(1.0)[:3]) > sum(cmap(0.0)[:3])
