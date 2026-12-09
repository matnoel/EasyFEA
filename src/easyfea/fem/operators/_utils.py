# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Helpers shared by the operator modules: the contraction they all integrate with, and the element restriction they all honour."""

import numpy as np

from ...utilities import _types


def compute_einsum(*args) -> np.ndarray:
    """``np.einsum`` with path optimization, returned as a plain array."""
    return np.asarray(np.einsum(*args, optimize=True))


def restrict(elements: _types.IntArray | None, *arrays: np.ndarray | float):
    """Restricts per-element arrays to `elements`, or returns them untouched when it is None.

    Every array argument of an operator carries **full-group** shape — row ``i`` is element ``i`` of this group — so an index array is only ever meaningful against the group being integrated. That is what makes ``elements`` safe when several groups share a dimension (PRISM18 + HEXA27): the indices are resolved against the one group being integrated, never hoisted across groups.
    """
    if elements is None:
        return arrays if len(arrays) > 1 else arrays[0]
    # a scalar coefficient is uniform across elements — `FeArray.broadcast_coef` leaves it a float — so it has no element axis to restrict
    restricted = tuple(
        array if isinstance(array, float) else array[elements] for array in arrays
    )
    return restricted if len(restricted) > 1 else restricted[0]


def scatter(
    values_e: np.ndarray, num_elements: int, elements: _types.IntArray | None
) -> np.ndarray:
    """Places `values_e` at `elements` inside a full-group array of zeros, so a restricted operator still scatters uniformly through the group's connectivity."""
    if elements is None:
        return values_e
    out = np.zeros((num_elements, *values_e.shape[1:]), dtype=values_e.dtype)
    out[elements] = values_e
    return out


def repeat(values_e: np.ndarray, num_dofs_per_node: int) -> np.ndarray:
    """The scalar `(ne, npe, npe)` block on each of `num_dofs_per_node` uncoupled components: `(ne, npe·num_dofs_per_node, npe·num_dofs_per_node)`, dofs node-major."""
    if num_dofs_per_node == 1:
        return values_e
    ne, npe = values_e.shape[:2]
    out = np.zeros(
        (ne, npe, num_dofs_per_node, npe, num_dofs_per_node), dtype=values_e.dtype
    )
    for c in range(num_dofs_per_node):
        out[:, :, c, :, c] = values_e
    return out.reshape(ne, npe * num_dofs_per_node, npe * num_dofs_per_node)
