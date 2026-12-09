# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Free functions shared by the structural formulations (beams, later shells): element frame and its rotation."""

from typing import TYPE_CHECKING

import numpy as np

from ..utilities import _types

if TYPE_CHECKING:
    from ._group_elem import _GroupElem


def get_frame(
    group_elem: "_GroupElem",
    y_axis: _types.Coords,
    elements: _types.IntArray | None = None,
) -> _types.FloatArray:
    """Frame (ne, 3, 3) of a line group, or of its `elements`, columns (i, j, k): i along the element, j = `y_axis` made orthogonal to i."""
    i = group_elem._get_basis_transformation_matrix()[:, :, 0]
    if elements is not None:
        i = i[elements]
    y = np.broadcast_to(np.asarray(y_axis, dtype=float), i.shape)
    k = np.cross(i, y)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    j = np.cross(k, i)
    return np.stack([i, j, k], axis=2)


def get_rotation(frame_e: _types.FloatArray, n_blocks: int) -> _types.FloatArray:
    """Global to local dofs (…, 3·n_blocks, 3·n_blocks): ``frameᵀ`` repeated `n_blocks` times on the diagonal."""
    frame_e = np.swapaxes(frame_e, -1, -2)
    rotation_e = np.zeros((*frame_e.shape[:-2], 3 * n_blocks, 3 * n_blocks))
    for b in range(n_blocks):
        rotation_e[..., 3 * b : 3 * b + 3, 3 * b : 3 * b + 3] = frame_e
    return rotation_e
