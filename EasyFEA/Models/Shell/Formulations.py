# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""Flat-shell formulations: the ``ShellFormulation`` family, a membrane plus a plate, passed as values (``formulation=Formulations.MITC4``).

Every formulation works on a plain ``QUAD4`` group. Each element is flat in its own mid-surface frame :math:`(\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3)` and carries the node unknowns ``ShellFormulation.UNKNOWNS``::

    [u, v, w, θx, θy, θz]

split into a membrane ``[u, v, θz]`` and a plate ``[w, θx, θy]``. Rotations are the components of the rotation vector (right-hand rule): in the element frame :math:`\theta_x = \partial w / \partial y` and :math:`\theta_y = -\partial w / \partial x` for a Kirchhoff plate. The generalized strains ``ShellFormulation.STRAINS`` and resultants ``ShellFormulation.FORCES`` are::

    [exx, eyy, gxy, kxx, kyy, kxy, gxz, gyz]    [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]

with the curvatures :math:`\kappa = [\beta_{x,x}, \beta_{y,y}, \beta_{x,y} + \beta_{y,x}]` of the normal rotations :math:`(\beta_x, \beta_y) = (\theta_y, -\theta_x)` (:math:`u = z \beta_x`, :math:`v = z \beta_y`) and the transverse shear :math:`\gamma = \nabla w + \beta`. On a Kirchhoff plate :math:`\beta = -\nabla w`, so :math:`\kappa = -(w_{,xx}, w_{,yy}, 2 w_{,xy})`, and the moments are :math:`\mathbf{M} = \frac{t^3}{12} \mathbf{C} \kappa`.

A formulation is built from module-level functions of a point ``(r, s)`` of the reference square and of the in-plane node coordinates ``x_e, y_e`` (Ne, 4), so that a simulation pickles:

- membrane: ``B`` (Ne, 3, 12 + nModes), the membrane strains on ``[u_i, v_i, θz_i]`` and the element's internal modes, condensed statically, and ``Omega`` (Ne, 12 + nModes), the drilling residual :math:`\omega(\mathbf{u}) - \theta_z`, :math:`\omega = \frac{1}{2}(\partial_x v - \partial_y u)`, penalized by :math:`\gamma \, t \int_\Omega (\omega - \theta_z)^2`;
- plate: ``Bb`` (Ne, 3, 12), the curvatures on ``[w_i, θx_i, θy_i]``, and ``Bs`` (Ne, 2, 12), the transverse shear, or None for a Kirchhoff plate. A locking cure is an assumed strain inside ``Bs``.

The local matrices are moved to the global axes with the block-diagonal rotation :math:`\mathbf{P}_e = \mathrm{diag}(\mathbf{R}_e, \dots, \mathbf{R}_e)`, one :math:`3 \times 3` frame block per translation and per rotation triplet, as for the beams: :math:`\mathbf{K}_e = \mathbf{P}_e^T \mathbf{K}_e^{loc} \mathbf{P}_e`.

References
----------
- D. J. Allman, *A compatible triangular element including vertex rotations for plane elasticity analysis*, Comput. Struct. 19 (1984) 1-8.
- A. Ibrahimbegović, R. L. Taylor, E. L. Wilson, *A robust quadrilateral membrane finite element with drilling degrees of freedom*, IJNME 30 (1990) 445-457.
- J.-L. Batoz, M. Ben Tahar, *Evaluation of a new quadrilateral thin plate bending element*, IJNME 18 (1982) 1655-1677.
- E. N. Dvorkin, K.-J. Bathe, *A continuum mechanics based four-node shell element for general non-linear analysis*, Eng. Comput. 1 (1984) 77-88.
- K.-J. Bathe, E. N. Dvorkin, *A four-node plate bending element based on Mindlin/Reissner plate theory and a mixed interpolation*, IJNME 21 (1985) 367-383.
"""

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ClassVar

import numpy as np

from ...FEM import ElemType
from ...FEM._structural import Get_rotation_e
from ...FEM.Operators._utils import Restrict, Scatter
from ...Utilities import _types

if TYPE_CHECKING:
    from ...FEM import _GroupElem

_PointFunction = Callable[..., np.ndarray]
"""``(r, s, x_e, y_e) -> (Ne, rows, cols)``, in the element frame"""

# QUAD4 reference nodes, counterclockwise
_R = np.array([-1.0, 1.0, 1.0, -1.0])
_S = np.array([-1.0, -1.0, 1.0, 1.0])
_NEXT = np.array([1, 2, 3, 0])
_PREV = np.array([3, 0, 1, 2])

# element dofs of the membrane [u, v, θz] and of the plate [w, θx, θy], node-major on 24
_MEMBRANE = (6 * np.arange(4)[:, None] + np.array([0, 1, 5])).ravel()
_PLATE = (6 * np.arange(4)[:, None] + np.array([2, 3, 4])).ravel()


def _Gauss(n: int) -> list[tuple[float, float, float]]:
    """``n × n`` Gauss rule on the reference square, as ``(r, s, weight)``."""
    x, w = np.polynomial.legendre.leggauss(n)
    return [(x[i], x[j], w[i] * w[j]) for j in range(n) for i in range(n)]


# ----------------------------------------------
# geometry
# ----------------------------------------------


def Get_frame_e(coord_e: _types.FloatArray) -> _types.FloatArray:
    r"""Mid-surface frames (Ne, 3, 3) of QUAD4 elements of node coordinates `coord_e` (Ne, 4, 3), columns :math:`(\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3)` as for the beams.

    :math:`\mathbf{e}_3` is the normal :math:`(\mathbf{x}_3 - \mathbf{x}_1) \times (\mathbf{x}_4 - \mathbf{x}_2)` of the diagonals, so that the nodes turn counterclockwise around it, :math:`\mathbf{e}_1` the first edge projected on the mean plane and :math:`\mathbf{e}_2 = \mathbf{e}_3 \times \mathbf{e}_1`.
    """
    e3 = np.cross(coord_e[:, 2] - coord_e[:, 0], coord_e[:, 3] - coord_e[:, 1])
    e3 /= np.linalg.norm(e3, axis=1, keepdims=True)
    e1 = coord_e[:, 1] - coord_e[:, 0]
    e1 -= np.einsum("ei,ei->e", e1, e3)[:, None] * e3
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=2)


def Get_local_coords_e(
    coord_e: _types.FloatArray, frame_e: _types.FloatArray
) -> tuple[_types.FloatArray, _types.FloatArray]:
    """In-plane coordinates ``x_e, y_e`` (Ne, 4) of the nodes in their frame, projected on the mean plane, relative to the centroid."""
    local = np.einsum("eji,enj->eni", frame_e, coord_e - coord_e.mean(1, keepdims=True))
    return local[..., 0], local[..., 1]


def _Jacobian(r: float, s: float, x_e, y_e):
    """Bilinear derivatives ``dN/dr, dN/ds`` (4,), inverse jacobian (Ne, 2, 2) and determinant (Ne,) at ``(r, s)``."""
    dNr = 0.25 * _R * (1 + _S * s)
    dNs = 0.25 * _S * (1 + _R * r)
    J11, J12 = x_e @ dNr, y_e @ dNr
    J21, J22 = x_e @ dNs, y_e @ dNs
    detJ = J11 * J22 - J12 * J21
    invJ = np.stack([np.stack([J22, -J12], -1), np.stack([-J21, J11], -1)], -2)
    return dNr, dNs, invJ / detJ[:, None, None], detJ


def _Cartesian(invJ, dr, ds):
    """``(∂/∂x, ∂/∂y)`` (Ne, n) of functions whose natural derivatives are ``dr, ds`` ((n,) or (Ne, n))."""
    dx = invJ[:, 0, 0, None] * dr + invJ[:, 0, 1, None] * ds
    dy = invJ[:, 1, 0, None] * dr + invJ[:, 1, 1, None] * ds
    return dx, dy


def _Bilinear(r: float, s: float) -> _types.FloatArray:
    return 0.25 * (1 + _R * r) * (1 + _S * s)


# ----------------------------------------------
# family
# ----------------------------------------------


def _Check_module_level(owner: object, names: tuple[str, ...]) -> None:
    for name in names:
        function = getattr(owner, name)
        if function is None:
            continue
        module = sys.modules.get(getattr(function, "__module__", ""))
        qualname = getattr(function, "__qualname__", "")
        if getattr(module, qualname, None) is not function:
            raise TypeError(
                f"{name} must be a module-level function, so that a simulation pickles: {function!r} is not."
            )


@dataclass(frozen=True)
class MembraneFormulation:
    """An in-plane element on ``[u_i, v_i, θz_i]``: its strains ``B`` and drilling residual ``Omega``, module-level functions ``(r, s, x_e, y_e)``, with `nModes` internal modes condensed per element."""

    B: _PointFunction
    """membrane strains [exx, eyy, gxy] (Ne, 3, 12 + nModes)"""
    Omega: _PointFunction
    """drilling residual ω(u) - θz (Ne, 12 + nModes)"""
    nModes: int
    """internal modes, statically condensed"""
    nGauss: int
    """n × n Gauss points of the strain energy"""
    nGaussDrilling: int
    """n × n Gauss points of the drilling penalty"""

    def __post_init__(self) -> None:
        _Check_module_level(self, ("B", "Omega"))

    def Compute_K_full(self, x_e, y_e, C, gamma) -> np.ndarray:
        r""":math:`\int_\Omega \mathbf{B}^T \mathbf{C} \mathbf{B} + \gamma \, \mathbf{b} \mathbf{b}^T` (Ne, 12 + nModes, 12 + nModes), `C` (3, 3) the membrane stiffness (``t`` times plane-stress Hooke), `gamma` the penalty modulus times ``t``; internal modes not condensed."""
        K = 0.0
        for r, s, w in _Gauss(self.nGauss):
            _, _, _, detJ = _Jacobian(r, s, x_e, y_e)
            B = self.B(r, s, x_e, y_e)
            K = K + np.einsum("e,eji,jk,ekl->eil", w * detJ, B, C, B)
        for r, s, w in _Gauss(self.nGaussDrilling):
            _, _, _, detJ = _Jacobian(r, s, x_e, y_e)
            b = self.Omega(r, s, x_e, y_e)
            K = K + np.einsum("e,ei,ej->eij", gamma * w * detJ, b, b)
        return K

    def Compute_K_e(self, x_e, y_e, C, gamma) -> np.ndarray:
        """Condensed stiffness (Ne, 12, 12) on ``[u_i, v_i, θz_i]``."""
        K = self.Compute_K_full(x_e, y_e, C, gamma)
        if self.nModes == 0:
            return K
        Kuu, Kua, Kaa = K[:, :12, :12], K[:, :12, 12:], K[:, 12:, 12:]
        return Kuu - Kua @ np.linalg.solve(Kaa, np.swapaxes(Kua, 1, 2))

    def Compute_strains(self, r, s, x_e, y_e, C, gamma, u_e) -> np.ndarray:
        """Membrane strains (Ne, 3) at ``(r, s)`` of the dofs `u_e` (Ne, 12), with the internal modes recovered from the condensation."""
        B = self.B(r, s, x_e, y_e)
        if self.nModes == 0:
            return np.einsum("eij,ej->ei", B, u_e)
        K = self.Compute_K_full(x_e, y_e, C, gamma)
        modes = -np.linalg.solve(
            K[:, 12:, 12:], np.einsum("eij,ej->ei", K[:, 12:, :12], u_e)[..., None]
        )[..., 0]
        return np.einsum("eij,ej->ei", B, np.concatenate([u_e, modes], axis=1))


@dataclass(frozen=True)
class PlateFormulation:
    """A bending element on ``[w_i, θx_i, θy_i]``: its curvatures ``Bb`` and transverse shear ``Bs`` (None for Kirchhoff), module-level functions ``(r, s, x_e, y_e)``, integrated at `nGauss` × `nGauss` points."""

    Bb: _PointFunction
    """curvatures [kxx, kyy, kxy] (Ne, 3, 12)"""
    Bs: _PointFunction | None
    """transverse shear [gxz, gyz] (Ne, 2, 12), None for a Kirchhoff plate"""
    nGauss: int = 2
    """n × n Gauss points"""

    def __post_init__(self) -> None:
        _Check_module_level(self, ("Bb", "Bs"))

    def Compute_K_e(self, x_e, y_e, Db, Ds) -> np.ndarray:
        r""":math:`\int_\Omega \mathbf{B}_b^T \mathbf{D}_b \mathbf{B}_b + \mathbf{B}_s^T \mathbf{D}_s \mathbf{B}_s` (Ne, 12, 12)."""
        K = 0.0
        for r, s, w in _Gauss(self.nGauss):
            _, _, _, detJ = _Jacobian(r, s, x_e, y_e)
            Bb = self.Bb(r, s, x_e, y_e)
            K = K + np.einsum("e,eji,jk,ekl->eil", w * detJ, Bb, Db, Bb)
            if self.Bs is not None:
                Bs = self.Bs(r, s, x_e, y_e)
                K = K + np.einsum("e,eji,jk,ekl->eil", w * detJ, Bs, Ds, Bs)
        return K


@dataclass(frozen=True)
class ShellFormulation:
    """A flat-shell element: a membrane plus a plate, superimposed in the element frame. Formulations compare with ``==``."""

    membrane: MembraneFormulation
    plate: PlateFormulation

    UNKNOWNS: ClassVar[list[str]] = ["x", "y", "z", "rx", "ry", "rz"]
    """unknowns per node, global axes"""
    STRAINS: ClassVar[list[str]] = [
        "exx",
        "eyy",
        "gxy",
        "kxx",
        "kyy",
        "kxy",
        "gxz",
        "gyz",
    ]
    """generalized strains, element frame"""
    FORCES: ClassVar[list[str]] = ["Nxx", "Nyy", "Nxy", "Mxx", "Myy", "Mxy", "Qx", "Qy"]
    """resultants per unit length, element frame"""

    @property
    def isThick(self) -> bool:
        """whether the plate carries transverse shear (Mindlin-Reissner)"""
        return self.plate.Bs is not None

    @staticmethod
    def _Get_geometry(groupElem: "_GroupElem", elements: _types.IntArray | None):
        if groupElem.elemType != ElemType.QUAD4:
            raise NotImplementedError(
                f"Shell formulations are only available on QUAD4 groups, not {groupElem.elemType}."
            )
        coord_e = groupElem.coord[groupElem._nodesIdx[groupElem.connect]]
        coord_e = Restrict(elements, coord_e)
        frame_e = Get_frame_e(coord_e)
        x_e, y_e = Get_local_coords_e(coord_e, frame_e)
        return frame_e, x_e, y_e

    @staticmethod
    def _Get_P_e(frame_e: _types.FloatArray) -> _types.FloatArray:
        """Global to local dofs (Ne, 24, 24)."""
        return Get_rotation_e(frame_e, 8)

    @staticmethod
    def _Get_stiffnesses(E, v, thickness, shearFactor):
        C = E / (1 - v**2) * np.array([[1, v, 0], [v, 1, 0], [0, 0, (1 - v) / 2]])
        G = E / (2 * (1 + v))
        Ds = shearFactor * G * thickness * np.eye(2)
        return thickness * C, thickness**3 / 12 * C, Ds, G

    def Compute_K_local(
        self, x_e, y_e, E, v, thickness, drillingPenalty=1.0, shearFactor=5 / 6
    ) -> np.ndarray:
        """Stiffness (Ne, 24, 24) in the element frames, node-major ``[u, v, w, θx, θy, θz]``."""
        Cm, Db, Ds, G = self._Get_stiffnesses(E, v, thickness, shearFactor)
        Km = self.membrane.Compute_K_e(x_e, y_e, Cm, drillingPenalty * G * thickness)
        Kb = self.plate.Compute_K_e(x_e, y_e, Db, Ds)
        K = np.zeros((x_e.shape[0], 24, 24))
        K[:, _MEMBRANE[:, None], _MEMBRANE] = Km
        K[:, _PLATE[:, None], _PLATE] = Kb
        return K

    def Compute_K_e(
        self,
        groupElem: "_GroupElem",
        E: float,
        v: float,
        thickness: float,
        drillingPenalty: float = 1.0,
        shearFactor: float = 5 / 6,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        """Stiffness on global dofs (Ne, 24, 24), 0 outside `elements`; `drillingPenalty` is the ratio γ/G of the drilling penalty modulus to the shear modulus, `shearFactor` the transverse shear correction (thick plates only)."""
        frame_e, x_e, y_e = self._Get_geometry(groupElem, elements)
        K_loc = self.Compute_K_local(
            x_e, y_e, E, v, thickness, drillingPenalty, shearFactor
        )
        P_e = self._Get_P_e(frame_e)
        values_e = np.einsum("eji,ejk,ekl->eil", P_e, K_loc, P_e, optimize=True)
        return Scatter(values_e, groupElem.Ne, elements)

    def Compute_M_e(
        self,
        groupElem: "_GroupElem",
        thickness: float,
        rho: float = 1.0,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        r"""Consistent mass on global dofs (Ne, 24, 24): :math:`\rho t \int N^T N` on the translations and the rotary inertia :math:`\rho t^3/12 \int N^T N` on the in-plane rotations, bilinear N, 2 × 2 Gauss points."""
        frame_e, x_e, y_e = self._Get_geometry(groupElem, elements)
        NN = 0.0
        for r, s, w in _Gauss(2):
            detJ = _Jacobian(r, s, x_e, y_e)[3]
            N = _Bilinear(r, s)
            NN = NN + np.einsum("e,i,j->eij", w * detJ, N, N)
        inertia = rho * np.array([thickness] * 3 + [thickness**3 / 12] * 2 + [0.0])
        M_loc = np.einsum("eij,a,ab->eiajb", NN, inertia, np.eye(6)).reshape(-1, 24, 24)
        P_e = self._Get_P_e(frame_e)
        values_e = np.einsum("eji,ejk,ekl->eil", P_e, M_loc, P_e, optimize=True)
        return Scatter(values_e, groupElem.Ne, elements)

    def Compute_Epsilon(
        self,
        groupElem: "_GroupElem",
        u_e: _types.FloatArray,
        E: float,
        v: float,
        thickness: float,
        drillingPenalty: float = 1.0,
        nGauss: int = 2,
    ) -> np.ndarray:
        """Generalized strains (Ne, nGauss², 8) ``STRAINS`` in the element frames, at the n × n Gauss points, of the element dofs `u_e` (Ne, 24) in global components; the transverse shear is 0 on a Kirchhoff plate."""
        frame_e, x_e, y_e = self._Get_geometry(groupElem, None)
        P_e = self._Get_P_e(frame_e)
        u_loc = np.einsum("eij,ej->ei", P_e, u_e)
        Cm, _, _, G = self._Get_stiffnesses(E, v, thickness, 5 / 6)
        values = []
        for r, s, _ in _Gauss(nGauss):
            eps = np.zeros((x_e.shape[0], 8))
            eps[:, :3] = self.membrane.Compute_strains(
                r, s, x_e, y_e, Cm, drillingPenalty * G * thickness, u_loc[:, _MEMBRANE]
            )
            eps[:, 3:6] = np.einsum(
                "eij,ej->ei", self.plate.Bb(r, s, x_e, y_e), u_loc[:, _PLATE]
            )
            if self.plate.Bs is not None:
                eps[:, 6:] = np.einsum(
                    "eij,ej->ei", self.plate.Bs(r, s, x_e, y_e), u_loc[:, _PLATE]
                )
            values.append(eps)
        return np.stack(values, axis=1)

    def Compute_InternalForces(
        self,
        groupElem: "_GroupElem",
        u_e: _types.FloatArray,
        E: float,
        v: float,
        thickness: float,
        drillingPenalty: float = 1.0,
        shearFactor: float = 5 / 6,
        nGauss: int = 2,
    ) -> np.ndarray:
        """Resultants per unit length (Ne, nGauss², 8) ``FORCES`` in the element frames; ``Qx, Qy`` are 0 on a Kirchhoff plate (no shear strain)."""
        eps = self.Compute_Epsilon(
            groupElem, u_e, E, v, thickness, drillingPenalty, nGauss
        )
        Cm, Db, Ds, _ = self._Get_stiffnesses(E, v, thickness, shearFactor)
        D = np.zeros((8, 8))
        D[:3, :3], D[3:6, 3:6], D[6:, 6:] = Cm, Db, Ds
        return eps @ D.T


# --------------------------------------------
# membrane: Ibrahimbegović, Taylor & Wilson (1990)
# --------------------------------------------


def _Allman_dN(r: float, s: float):
    """Natural derivatives of the mid-side serendipity functions NS₅…NS₈ (edges 1-2, 2-3, 3-4, 4-1), ITW (22)-(23) with the ½ folded in."""
    dNSr = 0.5 * np.array([-2 * r * (1 - s), 1 - s**2, -2 * r * (1 + s), -(1 - s**2)])
    dNSs = 0.5 * np.array([-(1 - r**2), -2 * s * (1 + r), 1 - r**2, -2 * s * (1 - r)])
    return dNSr, dNSs


def _ITW_fields(r: float, s: float, x_e, y_e):
    """Cartesian gradients at ``(r, s)``: bilinear (dNx, dNy), Allman drilling terms (gu_x, gu_y, gv_x, gv_y) and bubble (dBx, dBy)."""
    cx = (y_e[:, _NEXT] - y_e) / 8  # (l/8) n_x of edge i → i+1, outward normal
    cy = -(x_e[:, _NEXT] - x_e) / 8  # (l/8) n_y
    dNr, dNs, invJ, _ = _Jacobian(r, s, x_e, y_e)
    dNx, dNy = _Cartesian(invJ, dNr, dNs)
    dNSx, dNSy = _Cartesian(invJ, *_Allman_dN(r, s))
    # Allman field, ITW (19): u += Σ NS_k (l_k/8)(θ_end - θ_start) n_k; node i ends edge i-1 and starts edge i
    gu_x = dNSx[:, _PREV] * cx[:, _PREV] - dNSx * cx
    gu_y = dNSy[:, _PREV] * cx[:, _PREV] - dNSy * cx
    gv_x = dNSx[:, _PREV] * cy[:, _PREV] - dNSx * cy
    gv_y = dNSy[:, _PREV] * cy[:, _PREV] - dNSy * cy
    # bubble (1 - r²)(1 - s²), ITW (24)
    dBx, dBy = _Cartesian(
        invJ, np.array([-2 * r * (1 - s**2)]), np.array([-2 * s * (1 - r**2)])
    )
    return dNx, dNy, gu_x, gu_y, gv_x, gv_y, dBx[:, 0], dBy[:, 0]


def _ITW_B(r: float, s: float, x_e, y_e) -> np.ndarray:
    """ITW membrane strains (Ne, 3, 14) on ``[u_i, v_i, θz_i]`` + 2 bubble dofs, ITW (19)-(24)."""
    dNx, dNy, gu_x, gu_y, gv_x, gv_y, dBx, dBy = _ITW_fields(r, s, x_e, y_e)
    B = np.zeros((x_e.shape[0], 3, 14))
    B[:, 0, 0:12:3] = dNx
    B[:, 1, 1:12:3] = dNy
    B[:, 2, 0:12:3] = dNy
    B[:, 2, 1:12:3] = dNx
    B[:, 0, 2:12:3] = gu_x
    B[:, 1, 2:12:3] = gv_y
    B[:, 2, 2:12:3] = gu_y + gv_x
    B[:, 0, 12] = dBx
    B[:, 2, 12] = dBy
    B[:, 1, 13] = dBy
    B[:, 2, 13] = dBx
    return B


def _ITW_Omega(r: float, s: float, x_e, y_e) -> np.ndarray:
    """ITW drilling residual ``½(∂v/∂x - ∂u/∂y) - Σ N_i θz_i`` (Ne, 14), ITW (31)-(32)."""
    dNx, dNy, gu_x, gu_y, gv_x, gv_y, dBx, dBy = _ITW_fields(r, s, x_e, y_e)
    b = np.zeros((x_e.shape[0], 14))
    b[:, 0:12:3] = -0.5 * dNy
    b[:, 1:12:3] = 0.5 * dNx
    b[:, 2:12:3] = 0.5 * (gv_x - gu_y) - _Bilinear(r, s)
    b[:, 12] = -0.5 * dBy
    b[:, 13] = 0.5 * dBx
    return b


ITW = MembraneFormulation(_ITW_B, _ITW_Omega, nModes=2, nGauss=3, nGaussDrilling=1)
"""Membrane with drilling rotations of Ibrahimbegović, Taylor & Wilson (1990).

Bilinear in-plane displacements enriched by Allman-type quadratic edge terms driven by the normal rotations θz, plus a bubble mode in each direction condensed statically; 3 × 3 Gauss points, and the skew-symmetric penalty γ t ∫(ω - θz)² sampled at the centre, with γ = G by default (the paper shows the results insensitive to γ over several orders of magnitude). The normal rotation is a genuine dof, so folded plates and shell/beam junctions need no artificial spring.
"""


# --------------------------------------------
# plate: DKQ, Batoz & Ben Tahar (1982)
# --------------------------------------------


def _Serendipity8_d(r: float, s: float):
    """Natural derivatives (8,) of the 8-node serendipity functions: 4 corners then mid-sides 5…8 (edges 1-2, 2-3, 3-4, 4-1)."""
    dNr = np.zeros(8)
    dNs = np.zeros(8)
    dNr[:4] = 0.25 * _R * (1 + _S * s) * (2 * _R * r + _S * s)
    dNs[:4] = 0.25 * _S * (1 + _R * r) * (_R * r + 2 * _S * s)
    dNr[4:] = [-r * (1 - s), 0.5 * (1 - s**2), -r * (1 + s), -0.5 * (1 - s**2)]
    dNs[4:] = [-0.5 * (1 - r**2), -s * (1 + r), 0.5 * (1 - r**2), -s * (1 - r)]
    return dNr, dNs


def _DKQ_H(dN, a, b, c, d, e):
    """``H_x, H_y`` (Ne, 12): a derivative of the rotations ``β_x, β_y`` on ``[w_i, θx_i, θy_i]``, `dN` the matching derivative (8,) of the serendipity functions, Batoz & Ben Tahar (22)-(23) in the rotation-vector convention."""
    Ne = a.shape[0]
    Hx = np.zeros((Ne, 12))
    Hy = np.zeros((Ne, 12))
    for i in range(4):
        k = 4 + i  # edge starting at node i
        m = 4 + _PREV[i]  # edge ending at node i
        Nk, Nm = dN[k], dN[m]
        p = _PREV[i]
        Hx[:, 3 * i] = 1.5 * (a[:, i] * Nk - a[:, p] * Nm)
        Hx[:, 3 * i + 1] = b[:, i] * Nk + b[:, p] * Nm
        Hx[:, 3 * i + 2] = dN[i] - c[:, i] * Nk - c[:, p] * Nm
        Hy[:, 3 * i] = 1.5 * (d[:, i] * Nk - d[:, p] * Nm)
        Hy[:, 3 * i + 1] = -dN[i] + e[:, i] * Nk + e[:, p] * Nm
        Hy[:, 3 * i + 2] = -b[:, i] * Nk - b[:, p] * Nm
    return Hx, Hy


def _DKQ_edges(x_e, y_e):
    """Edge coefficients ``a, b, c, d, e`` (Ne, 4) of edges i → i+1, Batoz & Ben Tahar (20)."""
    xij = x_e - x_e[:, _NEXT]
    yij = y_e - y_e[:, _NEXT]
    l2 = xij**2 + yij**2
    a = -xij / l2
    b = 0.75 * xij * yij / l2
    c = (0.25 * xij**2 - 0.5 * yij**2) / l2
    d = -yij / l2
    e = (0.25 * yij**2 - 0.5 * xij**2) / l2
    return a, b, c, d, e


def _DKQ_Bb(r: float, s: float, x_e, y_e) -> np.ndarray:
    """DKQ curvatures (Ne, 3, 12) on ``[w_i, θx_i, θy_i]``: ``[β_x,x, β_y,y, β_x,y + β_y,x]``."""
    coefs = _DKQ_edges(x_e, y_e)
    invJ = _Jacobian(r, s, x_e, y_e)[2]
    dNr, dNs = _Serendipity8_d(r, s)
    Hx_r, Hy_r = _DKQ_H(dNr, *coefs)
    Hx_s, Hy_s = _DKQ_H(dNs, *coefs)
    Hx_x, Hx_y = _Cartesian(invJ, Hx_r, Hx_s)
    Hy_x, Hy_y = _Cartesian(invJ, Hy_r, Hy_s)
    return np.stack([Hx_x, Hy_y, Hx_y + Hy_x], axis=1)


DKQ_PLATE = PlateFormulation(_DKQ_Bb, None)
"""Discrete-Kirchhoff quadrilateral of Batoz & Ben Tahar (1982): quadratic rotations on the 8-node serendipity functions, the Kirchhoff constraint enforced at the corners and along the edges, then the mid-side rotations eliminated. No transverse shear, hence no shear locking: a thin-plate (Kirchhoff-Love) element. 2 × 2 Gauss points (exact)."""


# --------------------------------------------
# plate: MITC4, Dvorkin & Bathe (1984), Bathe & Dvorkin (1985)
# --------------------------------------------


def _MITC4_Bb(r: float, s: float, x_e, y_e) -> np.ndarray:
    """MITC4 curvatures (Ne, 3, 12) of the bilinear rotations ``(β_x, β_y) = (θy, -θx)``."""
    dNr, dNs, invJ, _ = _Jacobian(r, s, x_e, y_e)
    dNx, dNy = _Cartesian(invJ, dNr, dNs)
    Bb = np.zeros((x_e.shape[0], 3, 12))
    Bb[:, 0, 2::3] = dNx  # β_x,x
    Bb[:, 1, 1::3] = -dNy  # β_y,y
    Bb[:, 2, 2::3] = dNy  # β_x,y
    Bb[:, 2, 1::3] = -dNx  # β_y,x
    return Bb


def _MITC4_covariant(rt: float, st: float, x_e, y_e) -> np.ndarray:
    """Covariant transverse shear ``[γ_r, γ_s]`` (Ne, 2, 12) of the bilinear w and β at the tying point ``(rt, st)``: ``γ_r = w_,r + x_,r · β``, ``γ_s = w_,s + x_,s · β``."""
    N = _Bilinear(rt, st)
    dr = 0.25 * _R * (1 + _S * st)
    ds = 0.25 * _S * (1 + _R * rt)
    g = np.zeros((x_e.shape[0], 2, 12))
    for row, d in enumerate((dr, ds)):
        x_d, y_d = x_e @ d, y_e @ d
        g[:, row, 0::3] = d
        g[:, row, 2::3] = x_d[:, None] * N  # x_,d β_x, β_x = θy
        g[:, row, 1::3] = -y_d[:, None] * N  # y_,d β_y, β_y = -θx
    return g


def _MITC4_Bs(r: float, s: float, x_e, y_e) -> np.ndarray:
    r"""MITC4 assumed transverse shear (Ne, 2, 12), Dvorkin & Bathe (1984): the covariant :math:`\gamma_r` is sampled at the mid-points A ``(0, -1)`` and C ``(0, 1)`` of the edges where it is tangential and interpolated linearly in ``s``, :math:`\gamma_s` at B ``(-1, 0)`` and D ``(1, 0)`` and interpolated in ``r``; then :math:`\boldsymbol{\gamma} = \mathbf{J}^{-1} [\gamma_r, \gamma_s]`."""
    A = _MITC4_covariant(0.0, -1.0, x_e, y_e)
    C = _MITC4_covariant(0.0, 1.0, x_e, y_e)
    B = _MITC4_covariant(-1.0, 0.0, x_e, y_e)
    D = _MITC4_covariant(1.0, 0.0, x_e, y_e)
    g_r = 0.5 * (1 - s) * A[:, 0] + 0.5 * (1 + s) * C[:, 0]
    g_s = 0.5 * (1 - r) * B[:, 1] + 0.5 * (1 + r) * D[:, 1]
    invJ = _Jacobian(r, s, x_e, y_e)[2]
    # covariant = J · Cartesian, so Cartesian = J⁻¹ · covariant
    return np.einsum("eij,ejk->eik", invJ, np.stack([g_r, g_s], axis=1))


MITC4_PLATE = PlateFormulation(_MITC4_Bb, _MITC4_Bs)
"""Mindlin-Reissner MITC4 plate of Dvorkin & Bathe (1984): bilinear deflection and rotations, transverse shear strains assumed from the edge mid-points (mixed interpolation of tensorial components). Carries the shear deformation of thick plates and does not lock as the thickness vanishes; 2 × 2 Gauss points."""


# --------------------------------------------
# shells
# --------------------------------------------

DKQ = ShellFormulation(ITW, DKQ_PLATE)
"""Thin flat shell: ITW membrane with drilling + DKQ plate (Kirchhoff-Love, no transverse shear)."""

MITC4 = ShellFormulation(ITW, MITC4_PLATE)
"""Thick or thin flat shell: ITW membrane with drilling + MITC4 plate (Mindlin-Reissner, assumed transverse shear, locking-free)."""
