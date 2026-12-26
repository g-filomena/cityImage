import colorsys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap


# Generate random colormap
def rand_cmap(nlabels, type_color="soft", seed=None):
    """
    It generates a categorical random color map, given the number of classes

    Parameters
    ----------
    nlabels: int
        The number of categories to be coloured.
    type_color: str {"soft", "bright"}
        It defines whether using bright or soft pastel colors, by limiting the RGB spectrum.
    seed: int, optional
        Seed of the colours: the same seed gives the same colours, and leaves NumPy's global
        random state alone. Without it the colours come from NumPy's global random state.

    Returns
    -------
    cmap: matplotlib.colors.LinearSegmentedColormap
        The color map.
    """
    if type_color not in ("bright", "soft"):
        type_color = "bright"
    rng = np.random if seed is None else np.random.default_rng(seed)

    # Generate color map for bright colors, based on hsv
    if type_color == "bright":
        randHSVcolors = [
            (
                rng.uniform(low=0.0, high=0.8),
                rng.uniform(low=0.2, high=0.8),
                rng.uniform(low=0.9, high=1.0),
            )
            for i in range(nlabels)
        ]

        # Convert HSV list to RGB
        randRGBcolors = []
        for HSVcolor in randHSVcolors:
            randRGBcolors.append(colorsys.hsv_to_rgb(HSVcolor[0], HSVcolor[1], HSVcolor[2]))

        random_colormap = _from_colors(randRGBcolors)

    # Generate soft pastel colors, by limiting the RGB spectrum
    if type_color == "soft":
        low = 0.6
        high = 0.95
        randRGBcolors = [
            (
                rng.uniform(low=low, high=high),
                rng.uniform(low=low, high=high),
                rng.uniform(low=low, high=high),
            )
            for i in range(nlabels)
        ]

        random_colormap = _from_colors(randRGBcolors)

    return random_colormap


def _from_colors(colors):
    """A colour map through ``colors``, one entry each; one colour (or none) makes a single-colour
    map, which matplotlib builds only from two stops."""
    stops = list(colors) or [(0.5, 0.5, 0.5)]
    if len(stops) == 1:
        stops = stops * 2
    return LinearSegmentedColormap.from_list("new_map", stops, N=max(len(colors), 1))


def kindlmann():
    """
    It returns a Kindlmann color map. See https://ieeexplore.ieee.org/document/1183788

    Returns
    -------
    cmap: matplotlib.colors.LinearSegmentedColormap
        The color map.
    """

    kindlmann_list = [
        (0.00, 0.00, 0.00, 1),
        (0.248, 0.0271, 0.569, 1),
        (0.0311, 0.258, 0.646, 1),
        (0.019, 0.415, 0.415, 1),
        (0.025, 0.538, 0.269, 1),
        (0.0315, 0.658, 0.103, 1),
        (0.331, 0.761, 0.036, 1),
        (0.768, 0.809, 0.039, 1),
        (0.989, 0.862, 0.772, 1),
        (1.0, 1.0, 1.0),
    ]
    cmap = LinearSegmentedColormap.from_list("kindlmann", kindlmann_list)
    return cmap
