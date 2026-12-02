# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

from .._fearray import FeArray, TensorProd
from .._utils import MatrixType
from ...Utilities import _types

from ._utils import einsum, Repeat, Restrict, Scatter

if TYPE_CHECKING:
    from .._group_elem import _GroupElem


def GradUGradV(
    groupElem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    dof_n: int = 1,
    elements: _types.IntArray | None = None,
    matrixType: MatrixType = MatrixType.rigi,
) -> np.ndarray:
    """``∫_Ω coef · ∇u · ∇v dΩ`` — returns ``(Ne, nPe·dof_n, nPe·dof_n)``.

    ``dof_n=1`` for scalar fields (thermal, phase-field);
    ``dof_n>1`` for vector fields: the scalar block on each component, no coupling.

    ``coef`` may be scalar, ``(Ne,)`` or ``(Ne, nPg)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).

    ``elements`` restricts the integral to those elements of ``groupElem``; the result stays full-group, exact zero outside.
    """
    mat_e_pg = groupElem.Get_DiffusePart_e_pg(matrixType)
    dN_e_pg = groupElem.Get_dN_e_pg(matrixType)
    Ne, nPg = dN_e_pg.shape[:2]
    coef = FeArray.broadcast(coef, Ne, nPg, tensor_shape=())
    coef, mat_e_pg, dN_e_pg = Restrict(elements, coef, mat_e_pg, dN_e_pg)
    values_e = einsum("epij,epjk->eik", coef * mat_e_pg, dN_e_pg)
    return Scatter(Repeat(values_e, dof_n), Ne, elements)


def UV(
    groupElem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    dof_n: int = 1,
    elements: _types.IntArray | None = None,
    matrixType: MatrixType = MatrixType.mass,
) -> np.ndarray:
    """``∫_Ω coef · u · v dΩ`` — returns ``(Ne, nPe·dof_n, nPe·dof_n)``.

    ``dof_n=1`` for scalar fields (thermal, phase-field);
    ``dof_n=dim`` for vector fields (elastic dynamics): the scalar block on each component.

    ``coef`` may be scalar, ``(Ne,)`` or ``(Ne, nPg)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).

    ``elements`` restricts the integral to those elements of ``groupElem``; the result stays full-group, exact zero outside.
    """
    wJ_e_pg = groupElem.Get_weightedJacobian_e_pg(matrixType)
    N_pg = groupElem.Get_N_pg(matrixType)
    Ne, nPg = wJ_e_pg.shape[:2]
    coef = FeArray.broadcast(coef, Ne, nPg, tensor_shape=())
    coef, wJ_e_pg = Restrict(elements, coef, wJ_e_pg)
    # N is the same on every element: one (Ne, nPg) @ (nPg, nPe²) product
    values_e = einsum("ep,pki,pkj->eij", coef * wJ_e_pg, N_pg, N_pg)
    return Scatter(Repeat(values_e, dof_n), Ne, elements)


def LinearizedElasticity(
    groupElem: "_GroupElem",
    C: FeArray.FeArrayALike,
    elements: _types.IntArray | None = None,
    matrixType: MatrixType = MatrixType.rigi,
) -> np.ndarray:
    """``∫_Ω ε(u) : C : ε(v) dΩ`` — small-strain elastic stiffness.

    Returns ``(Ne, nPe·dim, nPe·dim)``.

    ``C`` is the Hooke tensor in Kelvin–Mandel notation with trailing two
    dims ``(nstrain, nstrain)``; the leading dims may be empty (homogeneous),
    ``(Ne,)`` (per-element), or ``(Ne, nPg)`` (per-element per-gauss-point).
    """
    wJ_e_pg = groupElem.Get_weightedJacobian_e_pg(matrixType)
    B_e_pg = groupElem.Get_B_e_pg(matrixType)
    Ne, nPg, nS = B_e_pg.shape[:3]
    C = FeArray.broadcast(C, Ne, nPg, tensor_shape=(nS, nS))
    C, wJ_e_pg, B_e_pg = Restrict(elements, C, wJ_e_pg, B_e_pg)
    values_e = einsum("epji,epjk->eik", B_e_pg, wJ_e_pg * (C @ B_e_pg))
    return Scatter(values_e, Ne, elements)


def MassAlongNormal(
    groupElem: "_GroupElem",
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    elements: _types.IntArray | None = None,
    matrixType: MatrixType = MatrixType.mass,
) -> np.ndarray:
    r"""``∫_Γ coef · (u · n̂)(v · n̂) dΓ`` — mass projected onto the surface normal.

    Returns ``(Ne, nPe·3, nPe·3)`` in ``(xi, yi, zi, ..., xn, yn, zn)`` order.

    The per-Gauss-point integrand is ``Nᵀ · (n̂ ⊗ n̂) · N`` where ``n̂`` is
    the reference-configuration unit normal supplied by
    :meth:`_GroupElem.Get_normals_e_pg` and ``N`` is the block-diagonal
    shape-function matrix from :meth:`_GroupElem.Get_N_pg_rep`. Typically
    used to penalise / enforce the normal component on a surface (Robin-style
    ``k · u·n̂ · v·n̂`` boundary conditions).

    Restricted to a 2D surface group in a 3D mesh (``groupElem.dim == 2``,
    ``groupElem.inDim == 3``).

    ``coef`` may be scalar, ``(Ne,)`` or ``(Ne, nPg)``;
    broadcast via :meth:`FeArray.broadcast` (stride view, no copy).
    """
    assert groupElem.dim in [1, 2]

    dim = 3
    wJ_e_pg = groupElem.Get_weightedJacobian_e_pg(matrixType)  # (Ne, nPg)
    Ne, nPg = wJ_e_pg.shape
    N_pg = groupElem.Get_N_pg_rep(matrixType, dim)  # (nPg, dim, dim·nPe)
    n_e_pg = groupElem.Get_normals_e_pg(matrixType)  # (Ne, nPg, dim) unit normal
    nn_e_pg = TensorProd(n_e_pg, n_e_pg)  # (Ne, nPg, dim, dim)

    coef = FeArray.broadcast(coef, Ne, nPg, tensor_shape=())
    coef, wJ_e_pg, nn_e_pg = Restrict(elements, coef, wJ_e_pg, nn_e_pg)
    values_e = einsum("ep,pji,epjk,pkl->eil", coef * wJ_e_pg, N_pg, nn_e_pg, N_pg)
    return Scatter(values_e, Ne, elements)


def GradU_A_GradV(
    groupElem: "_GroupElem",
    A: FeArray.FeArrayALike,
    coef: _types.Number | FeArray.FeArrayALike = 1.0,
    matrixType: MatrixType = MatrixType.rigi,
) -> np.ndarray:
    """``∫_Ω coef · ∇u · A · ∇v dΩ`` — anisotropic diffusion. Returns ``(Ne, nPe, nPe)``.

    ``A`` is the diffusion tensor with trailing two dims ``(dim, dim)``; the
    leading dims may be empty, ``(Ne,)``, or ``(Ne, nPg)``. ``coef`` is a
    scalar weight: scalar, ``(Ne,)`` or ``(Ne, nPg)``. Both
    broadcast via :meth:`FeArray.broadcast`. For the isotropic form
    ``∫ coef · ∇u · ∇v dΩ``, use :func:`GradUGradV`.
    """
    diffusePart_e_pg = groupElem.Get_DiffusePart_e_pg(matrixType)
    dN_e_pg = groupElem.Get_dN_e_pg(matrixType)
    Ne, nPg, dim = dN_e_pg.shape[:3]
    A = FeArray.broadcast(A, Ne, nPg, tensor_shape=(dim, dim))
    coef = FeArray.broadcast(coef, Ne, nPg, tensor_shape=())
    # return (coef * diffusePart_e_pg @ A @ dN_e_pg).integrate()
    return einsum("epij,epjk->eik", coef * diffusePart_e_pg, A @ dN_e_pg)
