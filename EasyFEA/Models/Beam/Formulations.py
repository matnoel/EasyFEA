# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Beam formulations: the ``BeamFormulation`` family and its two elements, ``EulerBernoulli`` and ``Timoshenko``, passed as values (``formulation=Formulations.Timoshenko``).

Every formulation works on a plain ``SEGn`` group, in the beam's local frame (i along the element, j the beam's ``yAxis``, k = i × j), with the node unknowns ``BeamFormulation.UNKNOWNS``::

    1D [u]    2D [u, v, rz]    3D [u, v, w, rx, ry, rz]

and the generalized strains ``BeamFormulation.STRAINS``, rows of the beam's ``Get_D()``::

    1D [ux']    2D [ux', rz', gy]    3D [ux', rx', ry', rz', gy, gz]

``g`` is the shear angle γ; ``ry'`` holds the curvature w'' = -dry/dx.
"""

import sys
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Callable, ClassVar, NamedTuple

import numpy as np
from numpy.polynomial import legendre

from ...fem import ElemType, FeArray, MatrixType
from ...fem._group_elem import GroupElemFactory
from ...fem._structural import get_rotation_e
from ...fem.operators._utils import restrict, scatter
from ...utilities import _types

if TYPE_CHECKING:
    from ...fem import _GroupElem

_Function = Callable[["_GroupElem", int, MatrixType], FeArray.FeArrayALike]
"""``(groupElem, dim, matrixType) -> (Ne, nPg, rows, dof_n·nPe)``, in the local frame"""


@dataclass(frozen=True)
class BeamFormulation:
    """A beam element: its N and B, module-level functions ``(groupElem, dim, matrixType)`` in the local frame, valid at any rule.

    N gives the unknowns at the rule's points, B every generalized strain, 0 on a strain the element lacks; a locking cure is an assumed strain inside B. The family hands both out on global dofs and integrates K and M at ``MatrixType.beam``. Formulations compare with ``==``.
    """

    N: _Function
    """local N (Ne, nPg, dof_n, dof_n·nPe), rows ``UNKNOWNS``"""
    B: _Function
    """local B (Ne, nPg, dof_n, dof_n·nPe), rows ``STRAINS``"""

    UNKNOWNS: ClassVar[dict[int, list[str]]] = {
        1: ["x"],
        2: ["x", "y", "rz"],
        3: ["x", "y", "z", "rx", "ry", "rz"],
    }
    """unknowns per node, per dimension"""
    STRAINS: ClassVar[dict[int, list[str]]] = {
        1: ["ux'"],
        2: ["ux'", "rz'", "gy"],
        3: ["ux'", "rx'", "ry'", "rz'", "gy", "gz"],
    }
    """generalized strains per dimension: rows of ``D``, of B and of the internal forces"""

    def __post_init__(self) -> None:
        for name in ("N", "B"):
            function = getattr(self, name)
            module = sys.modules.get(getattr(function, "__module__", ""))
            qualname = getattr(function, "__qualname__", "")
            if getattr(module, qualname, None) is not function:
                raise TypeError(
                    f"{name} must be a module-level function, so that a simulation pickles: {function!r} is not."
                )

    def Get_N_e_pg(
        self,
        groupElem: "_GroupElem",
        frame_e: _types.FloatArray,
        dim: int,
        matrixType: MatrixType = MatrixType.beam,
    ) -> FeArray.FeArrayALike:
        """N on global dofs, in global components (Ne, nPg, dof_n, dof_n·nPe): ``Rₙᵀ N R``, `frame_e` (Ne, 3, 3)."""
        N_e_pg = _On_global_dofs(self.N(groupElem, dim, matrixType), frame_e, dim)
        if dim == 1:
            return N_e_pg
        Rn_e = get_rotation_e(frame_e, len(self.UNKNOWNS[dim]) // 3)
        return FeArray.from_e(Rn_e, N_e_pg.shape[1]).T @ N_e_pg

    def Get_B_e_pg(
        self,
        groupElem: "_GroupElem",
        frame_e: _types.FloatArray,
        dim: int,
        matrixType: MatrixType = MatrixType.beam,
    ) -> FeArray.FeArrayALike:
        """B on global dofs (Ne, nPg, dof_n, dof_n·nPe): ``B R``, `frame_e` (Ne, 3, 3)."""
        return _On_global_dofs(self.B(groupElem, dim, matrixType), frame_e, dim)

    def Compute_K_e(
        self,
        groupElem: "_GroupElem",
        D_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        """``∫ Bᵀ D B`` on global dofs (Ne, n, n), 0 outside `elements`; `D_e` (dof_n, dof_n) or per element, `frame_e` (Ne, 3, 3)."""
        dim = _DIMS[np.shape(D_e)[-1]]
        B_e_pg = self.B(groupElem, dim, MatrixType.beam)
        return _Integrate(
            groupElem,
            B_e_pg,
            D_e,
            1.0,
            frame_e,
            dim,
            elements,
        )

    def Compute_M_e(
        self,
        groupElem: "_GroupElem",
        M_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        rho: _types.Number | FeArray.FeArrayALike = 1.0,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        """``∫ ρ Nᵀ M N`` on global dofs (Ne, n, n), 0 outside `elements`; `M_e` in the local frame."""
        dim = _DIMS[np.shape(M_e)[-1]]
        N_e_pg = self.N(groupElem, dim, MatrixType.beam)
        return _Integrate(
            groupElem,
            N_e_pg,
            M_e,
            rho,
            frame_e,
            dim,
            elements,
        )

    def Compute_InternalForces(
        self,
        groupElem: "_GroupElem",
        D_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        u_e_pg: FeArray.FeArrayALike,
        matrixType: MatrixType = MatrixType.beam,
    ) -> FeArray.FeArrayALike:
        """Internal forces ``D · B · u`` (Ne, nPg, dof_n), rows ``STRAINS``; `u_e_pg` (Ne, nPg, dof_n·nPe, 1) in global components.

        Where B's shear rows are identically zero (Euler-Bernoulli), ``Ty = -dMz/dx`` and ``Tz = -dMy/dx``: the moment at the rule's points is fitted with a Legendre polynomial of degree nPg-1, then differentiated; raises ``ValueError`` if nPg < 2.
        """
        dim = _DIMS[np.shape(D_e)[-1]]
        B_e_pg = self.Get_B_e_pg(groupElem, frame_e, dim, matrixType)
        Ne, nPg, nRows = B_e_pg.shape[:3]
        D_e_pg = FeArray.broadcast(D_e, Ne, nPg, tensor_shape=(nRows, nRows))
        forces_e_pg = D_e_pg @ (B_e_pg @ u_e_pg)
        if dim == 1:
            return forces_e_pg
        strains = self.STRAINS[dim]
        shear = [strains.index(name) for name in ("gy", "gz") if name in strains]
        if np.any(np.asarray(B_e_pg)[:, :, shear]):
            return forces_e_pg
        if nPg < 2:
            raise ValueError(
                f"The shear recovery T = -dM/dx needs at least 2 points, {matrixType} gives {nPg} on {groupElem.elem_type}: use MatrixType.beam."
            )
        # (shear row, moment it is recovered from)
        for T, M in (("gy", "rz'"), ("gz", "ry'")):
            if T in strains:
                dM_dx = _Differentiate(
                    groupElem, forces_e_pg[:, :, strains.index(M)], matrixType
                )
                forces_e_pg[:, :, strains.index(T)] = -dM_dx
        return forces_e_pg


_DIMS = {len(unknowns): dim for dim, unknowns in BeamFormulation.UNKNOWNS.items()}
"""beam dimension from the size of its ``D`` (= unknowns per node)"""


@cache
def __Get_derivative_pg(
    elemType: ElemType, matrixType: MatrixType
) -> _types.FloatArray:
    """Matrix (nPg, nPg) giving d/dξ at `matrixType`'s points of the Legendre polynomial of degree nPg-1 through its values there, read-only."""
    xi_pg = (
        GroupElemFactory._get_reference_element(elemType)
        .get_gauss(matrixType)
        .coord[:, 0]
    )
    nPg = xi_pg.size
    dP = legendre.legder(np.eye(nPg))
    dV = legendre.legvander(xi_pg, max(nPg - 2, 0)) @ dP[: max(nPg - 1, 1)]
    derivative_pg = dV @ np.linalg.inv(legendre.legvander(xi_pg, nPg - 1))
    derivative_pg.flags.writeable = False
    return derivative_pg


def _Differentiate(
    groupElem: "_GroupElem", values_e_pg: FeArray.FeArrayALike, matrixType: MatrixType
) -> FeArray.FeArrayALike:
    """d/dx of `values_e_pg` (Ne, nPg) given at `matrixType`'s points, through their Legendre fit."""
    D_pg = __Get_derivative_pg(groupElem.elem_type, matrixType)
    dvalues_e_pg = np.asarray(values_e_pg) @ D_pg.T
    invJ_e_pg = np.asarray(groupElem._get_inverse_jacobian(matrixType))[:, :, 0, 0]
    return FeArray.asfearray(invJ_e_pg * dvalues_e_pg)


def _On_global_dofs(
    local_e_pg: FeArray.FeArrayALike, frame_e: _types.FloatArray, dim: int
) -> FeArray.FeArrayALike:
    """`local_e_pg` (…, dof_n·nPe) on global dofs: ``· R``, R each element's frameᵀ on every node block; 1D beams have no rotation."""
    if dim == 1:
        return local_e_pg
    R_e = get_rotation_e(frame_e, local_e_pg.shape[-1] // 3)
    return local_e_pg @ FeArray.from_e(R_e, local_e_pg.shape[1])


def _Integrate(
    groupElem: "_GroupElem",
    local_e_pg: FeArray.FeArrayALike,
    X_e: _types.FloatArray,
    coef: _types.Number | FeArray.FeArrayALike,
    frame_e: _types.FloatArray,
    dim: int,
    elements: _types.IntArray | None,
) -> np.ndarray:
    """``∫ coef Aᵀ X A`` at ``MatrixType.beam`` (Ne, n, n), A `local_e_pg` on global dofs, 0 outside `elements`; `X_e` constant along each element."""
    wJ_e_pg = groupElem.get_weighted_jacobian(MatrixType.beam)
    Ne, nPg, nRows = local_e_pg.shape[:3]
    X_e_pg = FeArray.broadcast(X_e, Ne, nPg, tensor_shape=(nRows, nRows))
    coef_e_pg = FeArray.broadcast(coef, Ne, nPg, tensor_shape=())
    coef_e_pg, wJ_e_pg, local_e_pg, X_e_pg, frame_e = restrict(
        elements,
        coef_e_pg,
        wJ_e_pg,
        local_e_pg,
        X_e_pg,
        frame_e,
    )
    A_e_pg = _On_global_dofs(local_e_pg, frame_e, dim)
    values_e = (coef_e_pg * wJ_e_pg * (A_e_pg.T @ X_e_pg @ A_e_pg)).integrate()
    return scatter(values_e, Ne, elements)


def __Get_dofs(dim: int, nPe: int) -> _types.IntArray:
    """Element dofs (nPe, dof_n), node-major."""
    dof_n = len(BeamFormulation.UNKNOWNS[dim])
    return np.arange(dof_n * nPe).reshape(nPe, dof_n)


# --------------------------------------------
# Euler-Bernoulli
# --------------------------------------------


class __Deflection(NamedTuple):
    """A Hermite deflection: unknown `v`, its rotation unknown `theta` (θ = `sign`·v'), and the strain row of its curvature."""

    v: int
    theta: int
    sign: float
    row: int


__HERMITE = {
    1: [],
    2: [__Deflection(1, 2, 1.0, 1)],
    3: [__Deflection(1, 5, 1.0, 3), __Deflection(2, 4, -1.0, 2)],
}
"""deflections per dimension: v with rz, w with ry = -w'"""

__LAGRANGE = {
    1: [(0, 0)],
    2: [(0, 0)],
    3: [(0, 0), (3, 1)],
}
"""Lagrange-interpolated unknowns per dimension, as (unknown, strain row of its derivative): u with ux', rx with rx'"""


def __Get_Hermite_coefs(xi_n: _types.FloatArray) -> _types.FloatArray:
    """Legendre coefficients of the Hermite functions ``[φ₁ ψ₁ ⋯ φₙ ψₙ]`` on the nodes `xi_n`, one function per column.

    ```
    φᵢ(ξⱼ) = δᵢⱼ    2 φᵢ'(ξⱼ) = 0
    ψᵢ(ξⱼ) = 0      2 ψᵢ'(ξⱼ) = δᵢⱼ      (2 because dv/dx = 2/Lₑ dv/dξ)
    ```
    Each one combines the Legendre polynomials ``P = [P₀ ⋯ P₂ₙ₋₁]``. With the rows ``V[2j] = P(ξⱼ)`` and ``V[2j+1] = 2 P'(ξⱼ)``, the conditions read ``V C = I``: the columns of ``C = V⁻¹`` are the coefficients.
    """
    nFunctions = 2 * len(xi_n)
    dP = legendre.legder(np.eye(nFunctions))  # column k: the coefficients of Pₖ'

    V = np.empty((nFunctions, nFunctions))
    V[0::2] = legendre.legvander(xi_n, nFunctions - 1)
    V[1::2] = 2 * legendre.legvander(xi_n, nFunctions - 2) @ dP
    return np.linalg.inv(V)


@cache
def __Get_Hermite_pg(
    elemType: ElemType, matrixType: MatrixType, derivative: int
) -> _types.FloatArray:
    """Hermite functions ``[φ₁ ψ₁ ⋯ φₙ ψₙ]`` at the Gauss points, differentiated ``derivative`` times in ξ, read-only.

    They interpolate the deflection from its value ``vᵢ`` and slope ``θᵢ = dv/dx`` at each node:

    ```
    v(ξ) = Σᵢ φᵢ(ξ) vᵢ + ψᵢ(ξ) Lₑ θᵢ
    ```

    Shape: ``(nPg, 1, 2·nPe)``. ``Lₑ`` is applied to ψ by :func:`__Get_Hermite_e_pg`.
    """
    reference = GroupElemFactory._get_reference_element(elemType)
    coefs = __Get_Hermite_coefs(reference.get_local_coords()[:, 0])
    xi_pg = reference.get_gauss(matrixType).coord[:, 0]
    values = legendre.legval(xi_pg, legendre.legder(coefs, derivative)).T
    values_pg = values[:, np.newaxis]
    values_pg.flags.writeable = False
    return values_pg


def __Get_Hermite_e_pg(
    groupElem: "_GroupElem", derivative: int, matrixType: MatrixType = MatrixType.beam
) -> FeArray.FeArrayALike:
    """Hermite functions differentiated ``derivative`` times in x (Ne, nPg, 1, 2·nPe), ψ scaled by ``Lₑ`` so ``dψᵢ/dx`` is 1 at node i."""
    H_pg = __Get_Hermite_pg(groupElem.elem_type, matrixType, derivative)
    scale_e = np.ones((groupElem.num_elements, 1, 2 * groupElem.num_nodes_per_element))
    scale_e[:, 0, 1::2] = groupElem.length_e[:, np.newaxis]
    H_e_pg = FeArray.from_q(H_pg, groupElem.num_elements) * FeArray.from_e(
        scale_e, len(H_pg)
    )
    if derivative > 0:
        invJ_e_pg = groupElem._get_inverse_jacobian(matrixType)[:, :, 0, 0]
        H_e_pg = invJ_e_pg**derivative * H_e_pg
    return H_e_pg


def __Hermite_field(H_e_pg: FeArray.FeArrayALike, sign: float) -> FeArray.FeArrayALike:
    """`H_e_pg` (Ne, nPg, 1, 2·nPe) with its ψ columns times `sign`."""
    signs = np.ones(H_e_pg.shape[-1])
    signs[1::2] = sign
    return H_e_pg[:, :, 0] * signs


def __Get_EB_N_e_pg(
    groupElem: "_GroupElem", dim: int, matrixType: MatrixType
) -> FeArray.FeArrayALike:
    """Euler-Bernoulli N: u, rx Lagrange, v, w Hermite and the rotations their slopes."""
    dofs = __Get_dofs(dim, groupElem.num_nodes_per_element)
    N_pg = groupElem.get_shape_functions_ref(matrixType)[:, 0]
    N_e_pg = np.zeros((groupElem.num_elements, len(N_pg), dofs.shape[1], dofs.size))
    for unknown, _ in __LAGRANGE[dim]:
        N_e_pg[:, :, unknown, dofs[:, unknown]] = N_pg
    if dim > 1:
        H_e_pg = __Get_Hermite_e_pg(groupElem, 0, matrixType)
        dH_e_pg = __Get_Hermite_e_pg(groupElem, 1, matrixType)
        for v, theta, sign, _ in __HERMITE[dim]:
            cols = dofs[:, [v, theta]].ravel()
            N_e_pg[:, :, v, cols] = __Hermite_field(H_e_pg, sign)
            N_e_pg[:, :, theta, cols] = sign * __Hermite_field(dH_e_pg, sign)
    return FeArray.asfearray(N_e_pg)


def __Get_EB_B_e_pg(
    groupElem: "_GroupElem", dim: int, matrixType: MatrixType
) -> FeArray.FeArrayALike:
    """Euler-Bernoulli B: ux', rx' and the curvatures κz = v'', κy = w''; shear rows 0."""
    dofs = __Get_dofs(dim, groupElem.num_nodes_per_element)
    dN_e_pg = groupElem.get_shape_derivatives(matrixType, 1)[:, :, 0]
    Ne, nPg = dN_e_pg.shape[:2]
    B_e_pg = np.zeros((Ne, nPg, len(BeamFormulation.STRAINS[dim]), dofs.size))
    for unknown, row in __LAGRANGE[dim]:
        B_e_pg[:, :, row, dofs[:, unknown]] = dN_e_pg
    if dim > 1:
        H_e_pg = __Get_Hermite_e_pg(groupElem, 2, matrixType)
        for v, theta, sign, row in __HERMITE[dim]:
            cols = dofs[:, [v, theta]].ravel()
            B_e_pg[:, :, row, cols] = __Hermite_field(H_e_pg, sign)
    return FeArray.asfearray(B_e_pg)


EulerBernoulli = BeamFormulation(__Get_EB_N_e_pg, __Get_EB_B_e_pg)
"""Euler-Bernoulli beam: plane sections stay normal to the axis, so θ = v' and there is no shear strain.

Axial u and torsion rx Lagrange, transverse v, w Hermite (C¹), rotations their slopes. Strains ux', rx' and the curvatures; gy, gz are 0, and Ty, Tz are recovered from ``-dM/dx``. Valid for slender beams (L/h ≫ 1).
"""


# --------------------------------------------
# Timoshenko
# --------------------------------------------


@cache
def __Get_tying_pg(elemType: ElemType, matrixType: MatrixType) -> _types.FloatArray:
    """Lagrange functions of degree n-2 on the n-1 ``MatrixType.beam_shear`` points (the tying points), at `matrixType`'s points: (nPg, n-1), read-only."""
    reference = GroupElemFactory._get_reference_element(elemType)
    xi_t = reference.get_gauss(MatrixType.beam_shear).coord[:, 0]
    xi_pg = reference.get_gauss(matrixType).coord[:, 0]
    degree = xi_t.size - 1
    values_pg = legendre.legvander(xi_pg, degree) @ np.linalg.inv(
        legendre.legvander(xi_t, degree)
    )
    values_pg.flags.writeable = False
    return values_pg


def __Interpolate_tying(
    groupElem: "_GroupElem", tying_e_pg: FeArray.FeArrayALike, matrixType: MatrixType
) -> FeArray.FeArrayALike:
    """`tying_e_pg`, given at the tying points, interpolated at `matrixType`'s points."""
    L_pg = __Get_tying_pg(groupElem.elem_type, matrixType)
    Ne, nPg = groupElem.num_elements, len(L_pg)
    values_e_pg = FeArray.zeros(Ne, nPg, *tying_e_pg.shape[2:])
    for t in range(L_pg.shape[1]):
        values_e_pg += FeArray.from_q(L_pg[:, t], Ne) * FeArray.from_e(
            tying_e_pg[:, t], nPg
        )
    return values_e_pg


def __Get_Lagrange_B_e_pg(
    groupElem: "_GroupElem", dim: int, matrixType: MatrixType
) -> FeArray.FeArrayALike:
    """Every Timoshenko strain row at `matrixType`, straight from N: 1D [ux'], 2D [ux', rz', v'-rz], 3D [ux', rx', -ry', rz', v'-rz, w'+ry]."""
    dofs = __Get_dofs(dim, groupElem.num_nodes_per_element)
    N_pg = groupElem.get_shape_functions_ref(matrixType)[:, 0]
    dN_e_pg = groupElem.get_shape_derivatives(matrixType, 1)[:, :, 0]
    Ne, nPg = dN_e_pg.shape[:2]
    # one strain per unknown
    B_e_pg = np.zeros((Ne, nPg, dofs.shape[1], dofs.size))
    B_e_pg[:, :, 0, dofs[:, 0]] = dN_e_pg
    if dim == 2:
        _, v, rz = dofs.T
        B_e_pg[:, :, 1, rz] = dN_e_pg
        B_e_pg[:, :, 2, v] = dN_e_pg
        B_e_pg[:, :, 2, rz] -= N_pg
    elif dim == 3:
        _, v, w, rx, ry, rz = dofs.T
        B_e_pg[:, :, 1, rx] = dN_e_pg
        B_e_pg[:, :, 2, ry] = -dN_e_pg
        B_e_pg[:, :, 3, rz] = dN_e_pg
        B_e_pg[:, :, 4, v] = dN_e_pg
        B_e_pg[:, :, 4, rz] -= N_pg
        B_e_pg[:, :, 5, w] = dN_e_pg
        B_e_pg[:, :, 5, ry] += N_pg
    return FeArray.asfearray(B_e_pg)


def __Get_Timoshenko_N_e_pg(
    groupElem: "_GroupElem", dim: int, matrixType: MatrixType
) -> FeArray.FeArrayALike:
    """Timoshenko N: every unknown Lagrange."""
    dof_n = len(BeamFormulation.UNKNOWNS[dim])
    N_pg = groupElem.get_shape_functions_rep(matrixType, dof_n)
    return FeArray.from_q(N_pg, groupElem.num_elements)


def __Get_Timoshenko_B_e_pg(
    groupElem: "_GroupElem", dim: int, matrixType: MatrixType
) -> FeArray.FeArrayALike:
    """Timoshenko B: straight from N, but gy, gz assumed, sampled at the tying points."""
    B_e_pg = __Get_Lagrange_B_e_pg(groupElem, dim, matrixType)
    if dim > 1:
        shear = slice(BeamFormulation.STRAINS[dim].index("gy"), None)
        tying_e_pg = __Get_Lagrange_B_e_pg(groupElem, dim, MatrixType.beam_shear)
        B_e_pg[:, :, shear] = __Interpolate_tying(
            groupElem, tying_e_pg[:, :, shear], matrixType
        )
    return B_e_pg


Timoshenko = BeamFormulation(__Get_Timoshenko_N_e_pg, __Get_Timoshenko_B_e_pg)
"""Timoshenko beam: sections rotate independently of the slope, shear strain γ = v' - θ.

Every unknown Lagrange of degree n-1 on SEGn. γ is an assumed strain, the standard cure for shear locking: sampled at the n-1 ``MatrixType.beam_shear`` points and interpolated at degree n-2, so one rule gives the selective reduced K. SEG2 converges in O(h²); SEG3+ are exact under a tip load.
"""
