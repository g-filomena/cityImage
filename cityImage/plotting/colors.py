import colorsys

import matplotlib.colors as mc
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .._deprecation import module_getattr


def _random_colors_list(nlabels, vmin=0.8, vmax=1.0, hsv=False):
    """
    Generates a list of random HSV colors given the number of classes,
    minimum and maximum values in the HSV spectrum.

    Parameters
    ----------
    nlabels: int
        The number of classes or labels for which colors are generated.
    vmin: float
        The minimum value in the HSV spectrum. Default is 0.8.
    vmax: float
        The maximum value in the HSV spectrum. Default is 1.0.
    hsv: bool
        Indicates whether to return colors in HSV format (True) or convert them to RGB format (False).
        Default is False.

    Returns
    -------
    colors : list
        A list of random HSV colors or RGB colors, depending on the value of `hsv`.
    """
    randHSVcolors = [
        (
            np.random.uniform(low=0.0, high=0.95),
            np.random.uniform(low=0.4, high=0.95),
            np.random.uniform(low=vmin, high=vmax),
        )
        for i in range(nlabels)
    ]

    if hsv:
        return randHSVcolors
    return [colorsys.hsv_to_rgb(*HSVcolor) for HSVcolor in randHSVcolors]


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


def _normalize(n, range1, range2):
    """
    Normalizes a value `n` from one range to another range.

    Parameters
    ----------
    n: float or int
        The value to be normalized.
    range1: tuple or list
        The original range of values [min, max] from which `n` is taken.
    range2: tuple or list
        The target range of values [min, max] to which `n` will be normalized.

    Returns
    -------
    float or int
        The normalized value of `n` in the target range.
    """
    delta1 = range1[1] - range1[0]
    delta2 = range2[1] - range2[0]
    return (delta2 * (n - range1[0]) / delta1) + range2[0]


def _rgb_to_hls(r, g, b):
    """``colorsys.rgb_to_hls`` as Python 3.11.5+ computes it: before (3.10), a light colour whose
    channels sum to just under 2 divides by zero (CPython gh-106498)."""
    maxc, minc = max(r, g, b), min(r, g, b)
    sumc, rangec = maxc + minc, maxc - minc
    lightness = sumc / 2.0
    if minc == maxc:
        return 0.0, lightness, 0.0
    saturation = rangec / sumc if lightness <= 0.5 else rangec / (2.0 - maxc - minc)
    rc, gc, bc = ((maxc - c) / rangec for c in (r, g, b))
    if r == maxc:
        hue = bc - gc
    elif g == maxc:
        hue = 2.0 + rc - bc
    else:
        hue = 4.0 + gc - rc
    return (hue / 6.0) % 1.0, lightness, saturation


def _lighten_color(color, amount=0.5):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.

    Parameters
    ----------
    color: str or tuple
        The color to be lightened. It can be a matplotlib color string, hex string, or RGB tuple.
    amount: float, optional
        The amount by which to lighten the color. Default value is 0.5.

    Returns
    -------
    tuple
        The lightened color in RGB format.
    """
    try:
        c = mc.cnames[color]
    except KeyError:
        c = color
    c = _rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])


__getattr__ = module_getattr(__name__)
