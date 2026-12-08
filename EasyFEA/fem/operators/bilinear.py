# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

from .._fearray import FeArray, tensor_prod
from .._utils import MatrixType
from ...utilities import _types

from ._utils import einsum, repeat, restrict, scatter

if TYPE_CHECKING:
    from .._group_elem import _GroupElem


def grad_u_grad_v(
    group_elem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    Ndpn: int = 1,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.RIGI,
) -> np.ndarray:
    """``∫_Ω coef · ∇u · ∇v dΩ`` — returns ``(Ne, Nnpe·Ndpn, Nnpe·Ndpn)``.

    ``Ndpn=1`` for scalar fields (thermal, phase-field);
    ``Ndpn>1`` for vector fields: the scalar block on each component, no coupling.

    ``coef`` may be scalar, ``(Ne,)`` or ``(Ne, Nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).

    ``elements`` restricts the integral to those elements of ``group_elem``; the result stays full-group, exact zero outside.
    """
    mat_e_q = group_elem.get_diffusion_part(matrix_type)
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)
    Ne, Nq = dN_e_q.shape[:2]
    coef = FeArray.broadcast(coef, Ne, Nq, tensor_shape=())
    coef, mat_e_q, dN_e_q = restrict(elements, coef, mat_e_q, dN_e_q)
    values_e = einsum("eqij,eqjk->eik", coef * mat_e_q, dN_e_q)
    return scatter(repeat(values_e, Ndpn), Ne, elements)


def uv(
    group_elem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    Ndpn: int = 1,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.MASS,
) -> np.ndarray:
    """``∫_Ω coef · u · v dΩ`` — returns ``(Ne, Nnpe·Ndpn, Nnpe·Ndpn)``.

    ``Ndpn=1`` for scalar fields (thermal, phase-field);
    ``Ndpn=dim`` for vector fields (elastic dynamics): the scalar block on each component.

    ``coef`` may be scalar, ``(Ne,)`` or ``(Ne, Nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).

    ``elements`` restricts the integral to those elements of ``group_elem``; the result stays full-group, exact zero outside.
    """
    wJ_e_q = group_elem.get_weighted_jacobian(matrix_type)
    N_q = group_elem.get_shape_functions_ref(matrix_type)
    Ne, Nq = wJ_e_q.shape[:2]
    coef = FeArray.broadcast(coef, Ne, Nq, tensor_shape=())
    coef, wJ_e_q = restrict(elements, coef, wJ_e_q)
    # N is the same on every element: one (Ne, Nq) @ (Nq, Nnpe²) product
    values_e = einsum("eq,qki,qkj->eij", coef * wJ_e_q, N_q, N_q)
    return scatter(repeat(values_e, Ndpn), Ne, elements)


def linearized_elasticity(
    group_elem: "_GroupElem",
    C: FeArray.FeArrayALike,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.RIGI,
) -> np.ndarray:
    """``∫_Ω ε(u) : C : ε(v) dΩ`` — small-strain elastic stiffness.

    Returns ``(Ne, Nnpe·dim, Nnpe·dim)``.

    ``C`` is the Hooke tensor in Kelvin–Mandel notation with trailing two
    dims ``(nstrain, nstrain)``; the leading dims may be empty (homogeneous),
    ``(Ne,)`` (per-element), or ``(Ne, Nq)`` (per-element per-gauss-point).
    """
    wJ_e_q = group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = group_elem.get_strain_matrix(matrix_type)
    Ne, Nq, Nstrains = B_e_q.shape[:3]
    C = FeArray.broadcast(C, Ne, Nq, tensor_shape=(Nstrains, Nstrains))
    C, wJ_e_q, B_e_q = restrict(elements, C, wJ_e_q, B_e_q)
    values_e = einsum("eqji,eqjk->eik", B_e_q, wJ_e_q * (C @ B_e_q))
    return scatter(values_e, Ne, elements)


def mass_along_normal(
    group_elem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    elements: _types.IntArray | None = None,
    matrix_type: MatrixType = MatrixType.MASS,
) -> np.ndarray:
    r"""``∫_Γ coef · (u · n̂)(v · n̂) dΓ`` — mass projected onto the surface normal.

    Returns ``(Ne, Nnpe·3, Nnpe·3)`` in ``(xi, yi, zi, ..., xn, yn, zn)`` order.

    The per-Gauss-point integrand is ``Nᵀ · (n̂ ⊗ n̂) · N`` where ``n̂`` is
    the reference-configuration unit normal supplied by
    :meth:`_GroupElem.get_normals` and ``N`` is the block-diagonal
    shape-function matrix from :meth:`_GroupElem.get_shape_functions_rep`. Typically
    used to penalise / enforce the normal component on a surface (Robin-style
    ``k · u·n̂ · v·n̂`` boundary conditions).

    Restricted to a 2D surface group in a 3D mesh (``group_elem.dim == 2``,
    ``group_elem.inDim == 3``).

    ``coef`` may be scalar, ``(Ne,)`` or ``(Ne, Nq)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).
    """
    assert group_elem.dim in [1, 2]

    dim = 3
    wJ_e_q = group_elem.get_weighted_jacobian(matrix_type)  # (Ne, Nq)
    Ne, Nq = wJ_e_q.shape
    N_q = group_elem.get_shape_functions_rep(matrix_type, dim)  # (Nq, dim, dim·Nnpe)
    n_e_q = group_elem.get_normals(matrix_type)  # (Ne, Nq, dim) unit normal
    nn_e_q = tensor_prod(n_e_q, n_e_q)  # (Ne, Nq, dim, dim)

    coef = FeArray.broadcast(coef, Ne, Nq, tensor_shape=())
    coef, wJ_e_q, nn_e_q = restrict(elements, coef, wJ_e_q, nn_e_q)
    values_e = einsum("eq,qji,eqjk,qkl->eil", coef * wJ_e_q, N_q, nn_e_q, N_q)
    return scatter(values_e, Ne, elements)


def grad_u_a_grad_v(
    group_elem: "_GroupElem",
    A: FeArray.FeArrayALike,
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    matrix_type: MatrixType = MatrixType.RIGI,
) -> np.ndarray:
    """``∫_Ω coef · ∇u · A · ∇v dΩ`` — anisotropic diffusion. Returns ``(Ne, Nnpe, Nnpe)``.

    ``A`` is the diffusion tensor with trailing two dims ``(dim, dim)``; the
    leading dims may be empty, ``(Ne,)``, or ``(Ne, Nq)``. ``coef`` is a
    scalar weight: scalar, ``(Ne,)`` or ``(Ne, Nq)``. Both
    broadcast via :meth:`FeArray.broadcast`. For the isotropic form
    ``∫ coef · ∇u · ∇v dΩ``, use :func:`grad_u_grad_v`.
    """
    diffuse_part_e_q = group_elem.get_diffusion_part(matrix_type)
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)
    Ne, Nq, dim = dN_e_q.shape[:3]
    A = FeArray.broadcast(A, Ne, Nq, tensor_shape=(dim, dim))
    coef = FeArray.broadcast(coef, Ne, Nq, tensor_shape=())
    # return (coef * diffuse_part_e_q @ A @ dN_e_q).integrate()
    return einsum("eqij,eqjk->eik", coef * diffuse_part_e_q, A @ dN_e_q)
