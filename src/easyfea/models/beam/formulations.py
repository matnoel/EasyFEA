# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Beam formulations: the ``BeamFormulation`` family and its two elements, ``EulerBernoulli`` and ``Timoshenko``, passed as values (``formulation=Formulations.Timoshenko``).

Every formulation works on a plain ``SEGn`` group, in the beam's local frame (i along the element, j the beam's ``y_axis``, k = i × j), with the node unknowns ``BeamFormulation.UNKNOWNS``::

    1D [u]    2D [u, v, rz]    3D [u, v, w, rx, ry, rz]

and the generalized strains ``BeamFormulation.STRAINS``, rows of the beam's ``get_stiffness_matrix()``::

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
from ...fem._structural import get_rotation
from ...fem.operators._utils import restrict, scatter
from ...utilities import _types

if TYPE_CHECKING:
    from ...fem import _GroupElem

_Function = Callable[["_GroupElem", int, MatrixType], FeArray.FeArrayALike]
"""``(group_elem, dim, matrix_type) -> (ne, nq, rows, dpn·npe)``, in the local frame"""


@dataclass(frozen=True)
class BeamFormulation:
    """A beam element: its N and B, module-level functions ``(group_elem, dim, matrix_type)`` in the local frame, valid at any rule.

    N gives the unknowns at the rule's points, B every generalized strain, 0 on a strain the element lacks; a locking cure is an assumed strain inside B. The family hands both out on global dofs and integrates K and M at ``MatrixType.BEAM``. Formulations compare with ``==``.
    """

    N: _Function
    """local N (ne, nq, dpn, dpn·npe), rows ``UNKNOWNS``"""
    B: _Function
    """local B (ne, nq, dpn, dpn·npe), rows ``STRAINS``"""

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

    def get_shape_functions(
        self,
        group_elem: "_GroupElem",
        frame_e: _types.FloatArray,
        dim: int,
        matrix_type: MatrixType = MatrixType.BEAM,
    ) -> FeArray.FeArrayALike:
        """N on global dofs, in global components (ne, nq, dpn, dpn·npe): ``Rₙᵀ N R``, `frame_e` (ne, 3, 3)."""
        N_e_q = _on_global_dofs(self.N(group_elem, dim, matrix_type), frame_e, dim)
        if dim == 1:
            return N_e_q
        Rn_e = get_rotation(frame_e, len(self.UNKNOWNS[dim]) // 3)
        return FeArray.repeat_over_quadrature_points(Rn_e, N_e_q.shape[1]).T @ N_e_q

    def get_strain_matrix(
        self,
        group_elem: "_GroupElem",
        frame_e: _types.FloatArray,
        dim: int,
        matrix_type: MatrixType = MatrixType.BEAM,
    ) -> FeArray.FeArrayALike:
        """B on global dofs (ne, nq, dpn, dpn·npe): ``B R``, `frame_e` (ne, 3, 3)."""
        return _on_global_dofs(self.B(group_elem, dim, matrix_type), frame_e, dim)

    def compute_element_stiffness(
        self,
        group_elem: "_GroupElem",
        D_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        """``∫ Bᵀ D B`` on global dofs (ne, n, n), 0 outside `elements`; `D_e` (dpn, dpn) or per element, `frame_e` (ne, 3, 3)."""
        dim = _DIMS[np.shape(D_e)[-1]]
        B_e_q = self.B(group_elem, dim, MatrixType.BEAM)
        return _integrate(
            group_elem,
            B_e_q,
            D_e,
            1.0,
            frame_e,
            dim,
            elements,
        )

    def compute_element_mass(
        self,
        group_elem: "_GroupElem",
        M_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        rho: _types.Number | FeArray.FeArrayALike = 1.0,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        """``∫ ρ Nᵀ M N`` on global dofs (ne, n, n), 0 outside `elements`; `M_e` in the local frame."""
        dim = _DIMS[np.shape(M_e)[-1]]
        N_e_q = self.N(group_elem, dim, MatrixType.BEAM)
        return _integrate(
            group_elem,
            N_e_q,
            M_e,
            rho,
            frame_e,
            dim,
            elements,
        )

    def compute_internal_forces(
        self,
        group_elem: "_GroupElem",
        D_e: _types.FloatArray,
        frame_e: _types.FloatArray,
        u_e_q: FeArray.FeArrayALike,
        matrix_type: MatrixType = MatrixType.BEAM,
    ) -> FeArray:
        """Internal forces ``D · B · u`` (ne, nq, dpn), rows ``STRAINS``; `u_e_q` (ne, nq, dpn·npe, 1) in global components.

        Where B's shear rows are identically zero (Euler-Bernoulli), ``Ty = -dMz/dx`` and ``Tz = -dMy/dx``: the moment at the rule's points is fitted with a Legendre polynomial of degree nq-1, then differentiated; raises ``ValueError`` if nq < 2.
        """
        dim = _DIMS[np.shape(D_e)[-1]]
        B_e_q = self.get_strain_matrix(group_elem, frame_e, dim, matrix_type)
        ne, nq, num_rows = B_e_q.shape[:3]
        D_e_q = FeArray.broadcast(D_e, ne, nq, tensor_shape=(num_rows, num_rows))
        forces_e_q = D_e_q @ (B_e_q @ u_e_q)
        if dim == 1:
            return forces_e_q
        strains = self.STRAINS[dim]
        shear = [strains.index(name) for name in ("gy", "gz") if name in strains]
        if np.any(np.asarray(B_e_q)[:, :, shear]):
            return forces_e_q
        if nq < 2:
            raise ValueError(
                f"The shear recovery T = -dM/dx needs at least 2 points, {matrix_type} gives {nq} on {group_elem.elem_type}: use MatrixType.BEAM."
            )
        # (shear row, moment it is recovered from)
        for T, M in (("gy", "rz'"), ("gz", "ry'")):
            if T in strains:
                dM_dx = _differentiate(
                    group_elem, forces_e_q[:, :, strains.index(M)], matrix_type
                )
                forces_e_q[:, :, strains.index(T)] = -dM_dx
        return forces_e_q


_DIMS = {len(unknowns): dim for dim, unknowns in BeamFormulation.UNKNOWNS.items()}
"""beam dimension from the size of its ``D`` (= unknowns per node)"""


@cache
def __get_derivative_ref(
    elem_type: ElemType, matrix_type: MatrixType
) -> _types.FloatArray:
    """Matrix (nq, nq) giving d/dξ at `matrix_type`'s points of the Legendre polynomial of degree nq-1 through its values there, read-only."""
    xi_q = (
        GroupElemFactory._get_reference_element(elem_type)
        .get_quadrature(matrix_type)
        .coord[:, 0]
    )
    nq = xi_q.size
    dP = legendre.legder(np.eye(nq))
    dV = legendre.legvander(xi_q, max(nq - 2, 0)) @ dP[: max(nq - 1, 1)]
    derivative_q = dV @ np.linalg.inv(legendre.legvander(xi_q, nq - 1))
    derivative_q.flags.writeable = False
    return derivative_q


def _differentiate(
    group_elem: "_GroupElem", values_e_q: FeArray.FeArrayALike, matrix_type: MatrixType
) -> FeArray:
    """d/dx of `values_e_q` (ne, nq) given at `matrix_type`'s points, through their Legendre fit."""
    D_q = __get_derivative_ref(group_elem.elem_type, matrix_type)
    dvalues_e_q = np.asarray(values_e_q) @ D_q.T
    invJ_e_q = np.asarray(group_elem._get_inverse_jacobian_matrix(matrix_type))[
        :, :, 0, 0
    ]
    return FeArray.asfearray(invJ_e_q * dvalues_e_q)


def _on_global_dofs(
    local_e_q: FeArray.FeArrayALike, frame_e: _types.FloatArray, dim: int
) -> FeArray.FeArrayALike:
    """`local_e_q` (…, dpn·npe) on global dofs: ``· R``, R each element's frameᵀ on every node block; 1D beams have no rotation."""
    if dim == 1:
        return local_e_q
    r_e = get_rotation(frame_e, local_e_q.shape[-1] // 3)
    return local_e_q @ FeArray.repeat_over_quadrature_points(r_e, local_e_q.shape[1])


def _integrate(
    group_elem: "_GroupElem",
    local_e_q: FeArray.FeArrayALike,
    X_e: _types.FloatArray,
    coef: _types.Number | FeArray.FeArrayALike,
    frame_e: _types.FloatArray,
    dim: int,
    elements: _types.IntArray | None,
) -> np.ndarray:
    """``∫ coef Aᵀ X A`` at ``MatrixType.BEAM`` (ne, n, n), A `local_e_q` on global dofs, 0 outside `elements`; `X_e` constant along each element."""
    wj_e_q = group_elem.get_weighted_jacobian(MatrixType.BEAM)
    ne, nq, num_rows = local_e_q.shape[:3]
    X_e_q = FeArray.broadcast(X_e, ne, nq, tensor_shape=(num_rows, num_rows))
    coef_e_q = FeArray.broadcast_coef(coef, ne, nq)
    coef_e_q, wj_e_q, local_e_q, X_e_q, frame_e = restrict(
        elements,
        coef_e_q,
        wj_e_q,
        local_e_q,
        X_e_q,
        frame_e,
    )
    A_e_q = _on_global_dofs(local_e_q, frame_e, dim)
    values_e = (coef_e_q * wj_e_q * (A_e_q.T @ X_e_q @ A_e_q)).integrate()
    return scatter(values_e, ne, elements)


def __get_dofs(dim: int, npe: int) -> _types.IntArray:
    """Element dofs (npe, dpn), node-major."""
    dpn = len(BeamFormulation.UNKNOWNS[dim])
    return np.arange(dpn * npe).reshape(npe, dpn)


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


def __get_hermite_coefs(xi_n: _types.FloatArray) -> _types.FloatArray:
    """Legendre coefficients of the Hermite functions ``[φ₁ ψ₁ ⋯ φₙ ψₙ]`` on the nodes `xi_n`, one function per column.

    ```
    φᵢ(ξⱼ) = δᵢⱼ    2 φᵢ'(ξⱼ) = 0
    ψᵢ(ξⱼ) = 0      2 ψᵢ'(ξⱼ) = δᵢⱼ      (2 because dv/dx = 2/Lₑ dv/dξ)
    ```
    Each one combines the Legendre polynomials ``P = [P₀ ⋯ P₂ₙ₋₁]``. With the rows ``V[2j] = P(ξⱼ)`` and ``V[2j+1] = 2 P'(ξⱼ)``, the conditions read ``V C = I``: the columns of ``C = V⁻¹`` are the coefficients.
    """
    num_functions = 2 * len(xi_n)
    dP = legendre.legder(np.eye(num_functions))  # column k: the coefficients of Pₖ'

    V = np.empty((num_functions, num_functions))
    V[0::2] = legendre.legvander(xi_n, num_functions - 1)
    V[1::2] = 2 * legendre.legvander(xi_n, num_functions - 2) @ dP
    return np.linalg.inv(V)


@cache
def __get_hermite_shape_functions_ref(
    elem_type: ElemType, matrix_type: MatrixType, derivative: int
) -> _types.FloatArray:
    """Hermite functions ``[φ₁ ψ₁ ⋯ φₙ ψₙ]`` at the quadrature points, differentiated ``derivative`` times in ξ, read-only.

    They interpolate the deflection from its value ``vᵢ`` and slope ``θᵢ = dv/dx`` at each node:

    ```
    v(ξ) = Σᵢ φᵢ(ξ) vᵢ + ψᵢ(ξ) Lₑ θᵢ
    ```

    Shape: ``(nq, 1, 2·npe)``. ``Lₑ`` is applied to ψ by :func:`__get_hermite_shape_functions`.
    """
    reference = GroupElemFactory._get_reference_element(elem_type)
    coefs = __get_hermite_coefs(reference.get_local_coords()[:, 0])
    xi_q = reference.get_quadrature(matrix_type).coord[:, 0]
    values = legendre.legval(xi_q, legendre.legder(coefs, derivative)).T
    values_q = values[:, np.newaxis]
    values_q.flags.writeable = False
    return values_q


def __get_hermite_shape_functions(
    group_elem: "_GroupElem", derivative: int, matrix_type: MatrixType = MatrixType.BEAM
) -> FeArray:
    """Hermite functions differentiated ``derivative`` times in x (ne, nq, 1, 2·npe), ψ scaled by ``Lₑ`` so ``dψᵢ/dx`` is 1 at node i."""
    H_q = __get_hermite_shape_functions_ref(
        group_elem.elem_type, matrix_type, derivative
    )
    scale_e = np.ones(
        (group_elem.num_elements, 1, 2 * group_elem.num_nodes_per_element)
    )
    scale_e[:, 0, 1::2] = group_elem.length_e[:, np.newaxis]
    H_e_q = FeArray.repeat_over_elements(
        H_q, group_elem.num_elements
    ) * FeArray.repeat_over_quadrature_points(scale_e, len(H_q))
    if derivative > 0:
        invJ_e_q = group_elem._get_inverse_jacobian_matrix(matrix_type)[:, :, 0, 0]
        H_e_q = invJ_e_q**derivative * H_e_q
    return H_e_q


def __hermite_field(H_e_q: FeArray.FeArrayALike, sign: float) -> FeArray.FeArrayALike:
    """`H_e_q` (ne, nq, 1, 2·npe) with its ψ columns times `sign`."""
    signs = np.ones(H_e_q.shape[-1])
    signs[1::2] = sign
    return H_e_q[:, :, 0] * signs


def __get_euler_bernoulli_shape_functions(
    group_elem: "_GroupElem", dim: int, matrix_type: MatrixType
) -> FeArray:
    """Euler-Bernoulli N: u, rx Lagrange, v, w Hermite and the rotations their slopes."""
    dofs = __get_dofs(dim, group_elem.num_nodes_per_element)
    N_q = group_elem.get_shape_functions_ref(matrix_type)[:, 0]
    N_e_q = np.zeros((group_elem.num_elements, len(N_q), dofs.shape[1], dofs.size))
    for unknown, _ in __LAGRANGE[dim]:
        N_e_q[:, :, unknown, dofs[:, unknown]] = N_q
    if dim > 1:
        H_e_q = __get_hermite_shape_functions(group_elem, 0, matrix_type)
        dH_e_q = __get_hermite_shape_functions(group_elem, 1, matrix_type)
        for v, theta, sign, _ in __HERMITE[dim]:
            cols = dofs[:, [v, theta]].ravel()
            N_e_q[:, :, v, cols] = __hermite_field(H_e_q, sign)
            N_e_q[:, :, theta, cols] = sign * __hermite_field(dH_e_q, sign)
    return FeArray.asfearray(N_e_q)


def __get_euler_bernoulli_strain_matrix(
    group_elem: "_GroupElem", dim: int, matrix_type: MatrixType
) -> FeArray:
    """Euler-Bernoulli B: ux', rx' and the curvatures κz = v'', κy = w''; shear rows 0."""
    dofs = __get_dofs(dim, group_elem.num_nodes_per_element)
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)[:, :, 0]
    ne, nq = dN_e_q.shape[:2]
    B_e_q = np.zeros((ne, nq, len(BeamFormulation.STRAINS[dim]), dofs.size))
    for unknown, row in __LAGRANGE[dim]:
        B_e_q[:, :, row, dofs[:, unknown]] = dN_e_q
    if dim > 1:
        H_e_q = __get_hermite_shape_functions(group_elem, 2, matrix_type)
        for v, theta, sign, row in __HERMITE[dim]:
            cols = dofs[:, [v, theta]].ravel()
            B_e_q[:, :, row, cols] = __hermite_field(H_e_q, sign)
    return FeArray.asfearray(B_e_q)


EulerBernoulli = BeamFormulation(
    __get_euler_bernoulli_shape_functions, __get_euler_bernoulli_strain_matrix
)
"""Euler-Bernoulli beam: plane sections stay normal to the axis, so θ = v' and there is no shear strain.

Axial u and torsion rx Lagrange, transverse v, w Hermite (C¹), rotations their slopes. Strains ux', rx' and the curvatures; gy, gz are 0, and Ty, Tz are recovered from ``-dM/dx``. Valid for slender beams (L/h ≫ 1).
"""


# --------------------------------------------
# Timoshenko
# --------------------------------------------


@cache
def __get_tying_ref(elem_type: ElemType, matrix_type: MatrixType) -> _types.FloatArray:
    """Lagrange functions of degree n-2 on the n-1 ``MatrixType.BEAM_SHEAR`` points (the tying points), at `matrix_type`'s points: (nq, n-1), read-only."""
    reference = GroupElemFactory._get_reference_element(elem_type)
    xi_t = reference.get_quadrature(MatrixType.BEAM_SHEAR).coord[:, 0]
    xi_q = reference.get_quadrature(matrix_type).coord[:, 0]
    degree = xi_t.size - 1
    values_q = legendre.legvander(xi_q, degree) @ np.linalg.inv(
        legendre.legvander(xi_t, degree)
    )
    values_q.flags.writeable = False
    return values_q


def __interpolate_tying(
    group_elem: "_GroupElem", tying_e_q: FeArray.FeArrayALike, matrix_type: MatrixType
) -> FeArray:
    """`tying_e_q`, given at the tying points, interpolated at `matrix_type`'s points."""
    L_q = __get_tying_ref(group_elem.elem_type, matrix_type)
    ne, nq = group_elem.num_elements, len(L_q)
    values_e_q = FeArray.zeros(ne, nq, *tying_e_q.shape[2:])
    for t in range(L_q.shape[1]):
        values_e_q += FeArray.repeat_over_elements(
            L_q[:, t], ne
        ) * FeArray.repeat_over_quadrature_points(tying_e_q[:, t], nq)
    return values_e_q


def __get_lagrange_strain_matrix(
    group_elem: "_GroupElem", dim: int, matrix_type: MatrixType
) -> FeArray:
    """Every Timoshenko strain row at `matrix_type`, straight from N: 1D [ux'], 2D [ux', rz', v'-rz], 3D [ux', rx', -ry', rz', v'-rz, w'+ry]."""
    dofs = __get_dofs(dim, group_elem.num_nodes_per_element)
    N_q = group_elem.get_shape_functions_ref(matrix_type)[:, 0]
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)[:, :, 0]
    ne, nq = dN_e_q.shape[:2]
    # one strain per unknown
    B_e_q = np.zeros((ne, nq, dofs.shape[1], dofs.size))
    B_e_q[:, :, 0, dofs[:, 0]] = dN_e_q
    if dim == 2:
        _, v, rz = dofs.T
        B_e_q[:, :, 1, rz] = dN_e_q
        B_e_q[:, :, 2, v] = dN_e_q
        B_e_q[:, :, 2, rz] -= N_q
    elif dim == 3:
        _, v, w, rx, ry, rz = dofs.T
        B_e_q[:, :, 1, rx] = dN_e_q
        B_e_q[:, :, 2, ry] = -dN_e_q
        B_e_q[:, :, 3, rz] = dN_e_q
        B_e_q[:, :, 4, v] = dN_e_q
        B_e_q[:, :, 4, rz] -= N_q
        B_e_q[:, :, 5, w] = dN_e_q
        B_e_q[:, :, 5, ry] += N_q
    return FeArray.asfearray(B_e_q)


def __get_timoshenko_shape_functions(
    group_elem: "_GroupElem", dim: int, matrix_type: MatrixType
) -> FeArray:
    """Timoshenko N: every unknown Lagrange."""
    dpn = len(BeamFormulation.UNKNOWNS[dim])
    N_q = group_elem.get_shape_functions_rep(matrix_type, dpn)
    return FeArray.repeat_over_elements(N_q, group_elem.num_elements)


def __get_timoshenko_strain_matrix(
    group_elem: "_GroupElem", dim: int, matrix_type: MatrixType
) -> FeArray:
    """Timoshenko B: straight from N, but gy, gz assumed, sampled at the tying points."""
    B_e_q = __get_lagrange_strain_matrix(group_elem, dim, matrix_type)
    if dim > 1:
        shear = slice(BeamFormulation.STRAINS[dim].index("gy"), None)
        tying_e_q = __get_lagrange_strain_matrix(group_elem, dim, MatrixType.BEAM_SHEAR)
        B_e_q[:, :, shear] = __interpolate_tying(
            group_elem, tying_e_q[:, :, shear], matrix_type
        )
    return B_e_q


Timoshenko = BeamFormulation(
    __get_timoshenko_shape_functions, __get_timoshenko_strain_matrix
)
"""Timoshenko beam: sections rotate independently of the slope, shear strain γ = v' - θ.

Every unknown Lagrange of degree n-1 on SEGn. γ is an assumed strain, the standard cure for shear locking: sampled at the n-1 ``MatrixType.BEAM_SHEAR`` points and interpolated at degree n-2, so one rule gives the selective reduced K. SEG2 converges in O(h²); SEG3+ are exact under a tip load.
"""
