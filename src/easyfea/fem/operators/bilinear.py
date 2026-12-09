# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

from .._fearray import FeArray, tensor_prod
from .._utils import MatrixType
from ...utilities import _types

from ._utils import compute_einsum, repeat, restrict, scatter

if TYPE_CHECKING:
    from .._group_elem import _GroupElem


def grad_u_grad_v(
    group_elem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    num_dofs_per_node: int = 1,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.RIGI,
) -> np.ndarray:
    """``∫_Ω coef · ∇u · ∇v dΩ`` — returns ``(ne, npe·num_dofs_per_node, npe·num_dofs_per_node)``.

    ``num_dofs_per_node=1`` for scalar fields (thermal, phase-field);
    ``num_dofs_per_node>1`` for vector fields: the scalar block on each component, no coupling.

    ``coef`` may be scalar, ``(ne,)`` or ``(ne, nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).

    ``elements`` restricts the integral to those elements of ``group_elem``; the result stays full-group, exact zero outside.
    """
    mat_e_q = group_elem.get_diffusion_part(matrix_type)
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)
    ne, nq = dN_e_q.shape[:2]
    coef = FeArray.broadcast_coef(coef, ne, nq)
    coef, mat_e_q, dN_e_q = restrict(elements, coef, mat_e_q, dN_e_q)
    values_e = compute_einsum("eqij,eqjk->eik", coef * mat_e_q, dN_e_q)
    return scatter(repeat(values_e, num_dofs_per_node), ne, elements)


def uv(
    group_elem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    num_dofs_per_node: int = 1,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.MASS,
) -> np.ndarray:
    """``∫_Ω coef · u · v dΩ`` — returns ``(ne, npe·num_dofs_per_node, npe·num_dofs_per_node)``.

    ``num_dofs_per_node=1`` for scalar fields (thermal, phase-field);
    ``num_dofs_per_node=dim`` for vector fields (elastic dynamics): the scalar block on each component.

    ``coef`` may be scalar, ``(ne,)`` or ``(ne, nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).

    ``elements`` restricts the integral to those elements of ``group_elem``; the result stays full-group, exact zero outside.
    """
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    N_q = group_elem.get_shape_functions(matrix_type)
    ne, nq = wj_e_q.shape[:2]
    coef = FeArray.broadcast_coef(coef, ne, nq)
    coef, wj_e_q = restrict(elements, coef, wj_e_q)
    # N is the same on every element: one (ne, nq) @ (nq, Nnpe²) product
    values_e = compute_einsum("eq,qki,qkj->eij", coef * wj_e_q, N_q, N_q)
    return scatter(repeat(values_e, num_dofs_per_node), ne, elements)


def linearized_elasticity(
    group_elem: "_GroupElem",
    C: FeArray.FeArrayALike,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.RIGI,
) -> np.ndarray:
    """``∫_Ω ε(u) : C : ε(v) dΩ`` — small-strain elastic stiffness.

    Returns ``(ne, npe·dim, npe·dim)``.

    ``C`` is the Hooke tensor in Kelvin–Mandel notation with trailing two
    dims ``(nstrain, nstrain)``; the leading dims may be empty (homogeneous),
    ``(ne,)`` (per-element), or ``(ne, nq)`` (per-element per-quadrature-point).
    """
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = group_elem.get_strain_matrix(matrix_type)
    ne, nq, num_strains = B_e_q.shape[:3]
    C = FeArray.broadcast(C, ne, nq, tensor_shape=(num_strains, num_strains))
    C, wj_e_q, B_e_q = restrict(elements, C, wj_e_q, B_e_q)
    values_e = compute_einsum("eqji,eqjk->eik", B_e_q, wj_e_q * (C @ B_e_q))
    return scatter(values_e, ne, elements)


def mass_along_normal(
    group_elem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.MASS,
) -> np.ndarray:
    r"""``∫_Γ coef · (u · n̂)(v · n̂) dΓ`` — mass projected onto the surface normal.

    Returns ``(ne, npe·3, npe·3)`` in ``(xi, yi, zi, ..., xn, yn, zn)`` order.

    The per-quadrature-point integrand is ``Nᵀ · (n̂ ⊗ n̂) · N`` where ``n̂`` is
    the reference-configuration unit normal supplied by
    :meth:`_GroupElem.get_normals` and ``N`` is the block-diagonal
    shape-function matrix from :meth:`_GroupElem.get_shape_functions_matrix`. Typically
    used to penalise / enforce the normal component on a surface (Robin-style
    ``k · u·n̂ · v·n̂`` boundary conditions).

    Restricted to a 2D surface group in a 3D mesh (``group_elem.dim == 2``,
    ``group_elem.inDim == 3``).

    ``coef`` may be scalar, ``(ne,)`` or ``(ne, nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).
    """
    assert group_elem.dim in [1, 2]

    dim = 3
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)  # (ne, nq)
    ne, nq = wj_e_q.shape
    N_q = group_elem.get_shape_functions_matrix(matrix_type, dim)  # (nq, dim, dim·npe)
    n_e_q = group_elem.get_normals(matrix_type)  # (ne, nq, dim) unit normal
    nn_e_q = tensor_prod(n_e_q, n_e_q)  # (ne, nq, dim, dim)

    coef = FeArray.broadcast_coef(coef, ne, nq)
    coef, wj_e_q, nn_e_q = restrict(elements, coef, wj_e_q, nn_e_q)
    values_e = compute_einsum("eq,qji,eqjk,qkl->eil", coef * wj_e_q, N_q, nn_e_q, N_q)
    return scatter(values_e, ne, elements)


def grad_u_a_grad_v(
    group_elem: "_GroupElem",
    A: FeArray.FeArrayALike,
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    matrix_type: MatrixType = MatrixType.RIGI,
) -> np.ndarray:
    """``∫_Ω coef · ∇u · A · ∇v dΩ`` — anisotropic diffusion. Returns ``(ne, npe, npe)``.

    ``A`` is the diffusion tensor with trailing two dims ``(dim, dim)``; the
    leading dims may be empty, ``(ne,)``, or ``(ne, nq)``. ``coef`` is a
    scalar weight: scalar, ``(ne,)`` or ``(ne, nq)``. Both
    broadcast via :meth:`FeArray.broadcast`. For the isotropic form
    ``∫ coef · ∇u · ∇v dΩ``, use :func:`grad_u_grad_v`.
    """
    diffuse_part_e_q = group_elem.get_diffusion_part(matrix_type)
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)
    ne, nq, dim = dN_e_q.shape[:3]
    A = FeArray.broadcast(A, ne, nq, tensor_shape=(dim, dim))
    coef = FeArray.broadcast_coef(coef, ne, nq)
    # return (coef * diffuse_part_e_q @ A @ dN_e_q).integrate()
    return compute_einsum("eqij,eqjk->eik", coef * diffuse_part_e_q, A @ dN_e_q)
