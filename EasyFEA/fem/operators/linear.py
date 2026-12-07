# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

from .._fearray import FeArray
from .._utils import MatrixType
from ._utils import einsum, restrict, scatter
from ...utilities import _types

if TYPE_CHECKING:
    from .._group_elem import _GroupElem


def v(
    group_elem: "_GroupElem",
    f: _types.Number | FeArray.FeArrayALike = 1.0,
    Ndpn: int = 1,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.mass,
) -> np.ndarray:
    """``∫_Ω f · v dΩ`` — returns ``(Ne, Nnpe·Ndpn)``.

    ``Ndpn=1`` for scalar fields (thermal, phase-field);
    ``Ndpn=dim`` for vector fields (elastic dynamics).

    ``f`` may be scalar, ``(Ne,)`` or ``(Ne, Nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).
    """
    vec_e_q = group_elem.get_source_part(matrix_type, Ndpn)
    Ne, Nq = vec_e_q.shape[:2]
    f = FeArray.broadcast(f, Ne, Nq, tensor_shape=())
    f, vec_e_q = restrict(elements, f, vec_e_q)
    # sourcePart is (Ne, Nq, Nnpe·Ndpn, Ndpn): summing the trailing axis collapses the
    # block-diagonal shape functions, applying the scalar f to each dof.
    if np.ndim(f) == 0:  # uniform f: no (Ne, Nq) array to contract with
        values_e = f * einsum("eqij->ei", vec_e_q)
    else:
        values_e = einsum("eq,eqij->ei", f, vec_e_q)
    return scatter(values_e, Ne, elements)


def internal_force(
    group_elem: "_GroupElem",
    sigma_e_q: FeArray.FeArrayALike,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.rigi,
) -> np.ndarray:
    """``∫_Ω σ : ε(v) dΩ`` — internal force of a known stress field.

    Returns ``(Ne, Nnpe·dim)``.

    ``sigma_e_q`` is Kelvin-Mandel with shape ``(Ne, Nq, nstrain)``. This is the residual side
    of a nonlinear problem: unlike :func:`bilinear.linearized_elasticity`, the stress is given
    rather than derived from ``C : ε(u)``.
    """
    wJ_e_q = group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = group_elem.get_strain_matrix(matrix_type)
    Ne, Nq, Nstrains = B_e_q.shape[:3]
    sigma_e_q = FeArray.broadcast(sigma_e_q, Ne, Nq, tensor_shape=(Nstrains,))
    wJ_e_q, B_e_q, sigma_e_q = restrict(elements, wJ_e_q, B_e_q, sigma_e_q)
    values_e = (B_e_q.T @ (wJ_e_q * sigma_e_q)).integrate()
    return scatter(values_e, Ne, elements)
