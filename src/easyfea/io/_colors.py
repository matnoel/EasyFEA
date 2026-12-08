# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Colours for exported values (matplotlib at call time)."""

import numpy as np

from ..utilities import paths
from ..utilities import mpi
from ..utilities._requires import create_requires_decorator

requires_matplotlib = create_requires_decorator("matplotlib")


@requires_matplotlib
def _get_colors_for_values(
    values: np.ndarray,
    v_min: float = None,
    v_max: float = None,
    cmap: str = "jet",
) -> np.ndarray:
    """
    Generates RGB colors for scalar values using a matplotlib colormap.

    Parameters
    ----------
    values : np.ndarray
        1D array of scalar values to be mapped to colors
    v_min : float, optional
        Minimum value for normalization. If None, uses the minimum of values.
    v_max : float, optional
        Maximum value for normalization. If None, uses the maximum of values.
    cmap: str, optional
        the color map used near the figure, by default "jet" \n
        ["jet", "seismic", "binary", "viridis"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.html

    Returns
    -------
    np.ndarray
        Array of RGB colors with shape (N, 3) and values in range [0, 1]

    Notes
    -----
    The function normalizes input values to [0, 1] and maps them through the specified
    colormap. The alpha channel is discarded, returning only RGB components.
    """

    import matplotlib.pyplot as plt

    assert isinstance(values, np.ndarray), "values must be a numpy array"
    assert values.ndim == 1, "values must be a 1D array"

    # Determine normalization bounds
    v_min = values.min() if v_min is None else v_min
    v_max = values.max() if v_max is None else v_max

    # Normalize values to [0, 1] range
    if v_max > v_min:
        normalized_values = (values - v_min) / (v_max - v_min)
    else:
        normalized_values = np.zeros_like(values)

    # Apply colormap and extract RGB components
    colormap = plt.get_cmap(cmap)
    colors = colormap(normalized_values)[:, :3]  # Discard alpha channel

    return colors


@mpi.rank0_only
@requires_matplotlib
def _save_colorbar(
    v_min: float,
    v_max: float,
    folder: str,
    filename="colorbar",
    cmap="jet",
    orientation="vertical",
    label="",
):
    """
    Generates and save colorbar.

    Parameters
    ----------
    v_min : float, optional
        Minimum value for normalization. If None, uses the minimum of values.
    v_max : float, optional
        Maximum value for normalization. If None, uses the maximum of values.
    folder : str, optional
        save folder, by default "".
    filename : str, optional
        filename, by default "colorbar"
    cmap: str, optional
        the color map used near the figure, by default "jet" \n
        ["jet", "seismic", "binary", "viridis"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.html
    orientation : str, optional
        orientation, by default "vertical"
    label : str, optional
        label, by default ""
    """

    import matplotlib.pyplot as plt
    from matplotlib import colors, colorbar

    fig = plt.figure(figsize=(1.5, 6) if orientation == "vertical" else (6, 1.5))
    ax = fig.add_axes(
        (
            0.05,
            0.05,
            0.15 if orientation == "vertical" else 0.9,
            0.9 if orientation == "vertical" else 0.15,
        )
    )

    norm = colors.Normalize(vmin=v_min, vmax=v_max)

    cb = colorbar.ColorbarBase(
        ax, cmap=plt.get_cmap(cmap), norm=norm, orientation=orientation
    )

    # set explicit ticks
    num_ticks = 5  # Number of tick marks
    tick_values = np.linspace(v_min, v_max, num_ticks)
    cb.set_ticks(tick_values.tolist())

    # set label
    if label != "":
        cb.set_label(label, fontsize=12)

    path = paths.join(folder, filename + ".png", mkdir=True)
    plt.savefig(
        path,
        dpi=150,
        # bbox_inches="tight",
        transparent=True,
        pad_inches=0.1,
    )
    plt.close()
