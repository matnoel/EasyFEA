# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Kelvin–Mandel notation: ``[xx, yy, zz, √2 yz, √2 xz, √2 xy]``, the only internal one; Voigt at input only."""

import numpy as np

from ._fearray import FeArray
from ..utilities import _types

ORDER = ("xx", "yy", "zz", "yz", "xz", "xy")
"""Component names, in Kelvin–Mandel order."""

INDEX = {name: i for i, name in enumerate(ORDER)}
"""Component name → index in the (6,) Kelvin vector."""

IDX = {1: np.array([0]), 2: np.array([0, 1, 5]), 3: np.arange(6)}
"""Indices of the (6,) Kelvin vector kept in each dimension."""

VTK_ORDER = np.array([0, 1, 2, 5, 3, 4])
"""Reorders a (6,) Kelvin vector to VTK's ``[xx, yy, zz, xy, yz, xz]``."""

R2 = np.sqrt(2)
"""Kelvin–Mandel weight of a shear component."""

BASIS = np.array(
    [
        [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 1]],
        [[0, 0, 0], [0, 0, 1 / R2], [0, 1 / R2, 0]],
        [[0, 0, 1 / R2], [0, 0, 0], [1 / R2, 0, 0]],
        [[0, 1 / R2, 0], [1 / R2, 0, 0], [0, 0, 0]],
    ]
)
"""The six Kelvin basis tensors, (6, 3, 3), ordered as ``ORDER``."""


def get_weights(dim: int) -> _types.FloatArray:
    """Kelvin weights of the ``dim`` components, ``[1, 1, √2]`` or ``[1, 1, 1, √2, √2, √2]``."""
    return np.where(IDX[dim] < 3, 1.0, R2)


def get_components(vector: _types.FloatArray) -> dict[str, _types.FloatArray]:
    """Tensor components of a (…, 3) or (…, 6) Kelvin vector, by name, √2 removed."""
    dim = {3: 2, 6: 3}.get(vector.shape[-1])
    if dim is None:
        raise ValueError("A Kelvin vector is (…, 3) or (…, 6).")
    vector = np.asarray(vector) / get_weights(dim)
    return {ORDER[i]: vector[..., k] for k, i in enumerate(IDX[dim])}


def from_voigt(C: _types.FloatArray) -> _types.FloatArray:
    """Voigt stiffness (…, 3, 3) or (…, 6, 6) → Kelvin–Mandel."""
    w = get_weights(2 if C.shape[-1] == 3 else 3)
    return C * np.outer(w, w)


def reduce_vector(x: _types.AnyArray, dim: int) -> FeArray.FeArrayALike:
    """The ``dim`` components of a (…, 6) Kelvin vector."""
    return x[..., IDX[dim]]


def expand_vector(x: _types.AnyArray, dim: int) -> FeArray:
    """(…, 6) Kelvin vector of the ``dim`` components ``x``, zero elsewhere; inverse of ``reduce_vector``."""
    return x @ np.eye(6)[IDX[dim]]


def reduce_matrix(x: _types.AnyArray, dim: int) -> FeArray.FeArrayALike:
    """The ``dim`` components of a (…, 6, 6) Kelvin matrix."""
    idx = IDX[dim]
    return x[..., idx, :][..., idx]


def _get_basis(dim: int) -> _types.FloatArray:
    """(n, dim·dim) flattened Kelvin basis tensors of the ``dim`` components."""
    idx = IDX[dim]
    return BASIS[idx][:, :dim, :dim].reshape(idx.size, dim * dim)


def vector_to_matrix(vector: _types.FloatArray) -> FeArray.FeArrayALike:
    """Kelvin (…, 3) or (…, 6) vector → symmetric (…, 2, 2) or (…, 3, 3) matrix."""
    dim = {3: 2, 6: 3}[vector.shape[-1]]
    return (vector @ _get_basis(dim)).reshape(*vector.shape[:-1], dim, dim)


def matrix_to_vector(matrix: _types.FloatArray) -> FeArray.FeArrayALike:
    """(…, 2, 2) or (…, 3, 3) matrix → Kelvin (…, 3) or (…, 6) vector of its symmetric part."""
    dim = matrix.shape[-1]
    return matrix.reshape(*matrix.shape[:-2], dim * dim) @ _get_basis(dim).T


def tensor_to_kelvin(
    A: _types.FloatArray, order_a: int | None = None
) -> FeArray.FeArrayALike:
    """Order-2 (…, 3, 3) or order-4 (…, 3, 3, 3, 3) tensor → Kelvin–Mandel (…, 6) or (…, 6, 6); ``order_a`` inferred when None."""
    if order_a is None:
        order_a = len(A.shape[2:] if isinstance(A, FeArray) else A.shape)
    if A.shape[-order_a:] != (3,) * order_a:
        raise ValueError(f"A must be a (…, {', '.join('3' * order_a)}) tensor.")
    if order_a == 2:
        return matrix_to_vector(A)
    if order_a == 4:
        basis = _get_basis(3)
        return basis @ A.reshape(*A.shape[:-4], 9, 9) @ basis.T
    raise ValueError("A must be an order 2 or 4 tensor.")
