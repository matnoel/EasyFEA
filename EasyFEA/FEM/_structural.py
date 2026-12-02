# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Free functions shared by the structural formulations (beams, later shells): element frame and its rotation."""

from typing import TYPE_CHECKING

import numpy as np

from ..Utilities import _types

if TYPE_CHECKING:
    from ._group_elem import _GroupElem


def Get_frame_e(
    groupElem: "_GroupElem",
    yAxis: _types.Coords,
    elements: _types.IntArray | None = None,
) -> _types.FloatArray:
    """Frame (Ne, 3, 3) of a line group, or of its `elements`, columns (i, j, k): i along the element, j = `yAxis` made orthogonal to i."""
    i = groupElem._Get_sysCoord_e()[:, :, 0]
    if elements is not None:
        i = i[elements]
    y = np.broadcast_to(np.asarray(yAxis, dtype=float), i.shape)
    k = np.cross(i, y)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    j = np.cross(k, i)
    return np.stack([i, j, k], axis=2)


def Get_rotation_e(frame_e: _types.FloatArray, nBlocks: int) -> _types.FloatArray:
    """Global to local dofs (…, 3·nBlocks, 3·nBlocks): ``frameᵀ`` repeated `nBlocks` times on the diagonal."""
    frame_e = np.swapaxes(frame_e, -1, -2)
    rotation_e = np.zeros((*frame_e.shape[:-2], 3 * nBlocks, 3 * nBlocks))
    for b in range(nBlocks):
        rotation_e[..., 3 * b : 3 * b + 3, 3 * b : 3 * b + 3] = frame_e
    return rotation_e
