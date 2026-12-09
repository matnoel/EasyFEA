# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

from .._fearray import FeArray
from .._utils import MatrixType
from ._utils import compute_einsum, restrict, scatter
from ...utilities import _types

if TYPE_CHECKING:
    from .._group_elem import _GroupElem


def v(
    group_elem: "_GroupElem",
    f: _types.Number | FeArray.FeArrayALike = 1.0,
    num_dofs_per_node: int = 1,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.MASS,
) -> np.ndarray:
    """``∫_Ω f · v dΩ`` — returns ``(ne, npe·num_dofs_per_node)``.

    ``num_dofs_per_node=1`` for scalar fields (thermal, phase-field);
    ``num_dofs_per_node=dim`` for vector fields (elastic dynamics).

    ``f`` may be scalar, ``(ne,)`` or ``(ne, nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).
    """
    vec_e_q = group_elem.get_source_part(matrix_type, num_dofs_per_node)
    ne, nq = vec_e_q.shape[:2]
    f = FeArray.broadcast_coef(f, ne, nq)
    f, vec_e_q = restrict(elements, f, vec_e_q)
    # sourcePart is (ne, nq, npe·num_dofs_per_node, num_dofs_per_node): summing the trailing axis collapses the
    # block-diagonal shape functions, applying the scalar f to each dof.
    if np.ndim(f) == 0:  # uniform f: no (ne, nq) array to contract with
        values_e = f * compute_einsum("eqij->ei", vec_e_q)
    else:
        values_e = compute_einsum("eq,eqij->ei", f, vec_e_q)
    return scatter(values_e, ne, elements)


def internal_force(
    group_elem: "_GroupElem",
    sigma_e_q: FeArray.FeArrayALike,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.RIGI,
) -> np.ndarray:
    """``∫_Ω σ : ε(v) dΩ`` — internal force of a known stress field.

    Returns ``(ne, npe·dim)``.

    ``sigma_e_q`` is Kelvin-Mandel with shape ``(ne, nq, nstrain)``. This is the residual side
    of a nonlinear problem: unlike :func:`bilinear.linearized_elasticity`, the stress is given
    rather than derived from ``C : ε(u)``.
    """
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = group_elem.get_strain_matrix(matrix_type)
    ne, nq, num_strains = B_e_q.shape[:3]
    sigma_e_q = FeArray.broadcast(sigma_e_q, ne, nq, tensor_shape=(num_strains,))
    wj_e_q, B_e_q, sigma_e_q = restrict(elements, wj_e_q, B_e_q, sigma_e_q)
    values_e = (B_e_q.T @ (wj_e_q * sigma_e_q)).integrate()
    return scatter(values_e, ne, elements)
