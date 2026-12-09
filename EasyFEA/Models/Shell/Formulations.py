# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""Flat-shell formulations: the ``ShellFormulation`` family, a membrane plus a plate, passed as values (``formulation=Formulations.MITC4``).

A formulation works on the first-order group of its ``topology`` (``QUAD4`` for ``"QUAD"``, ``TRI3`` for ``"TRI"``); the node count, the quadrature (a ``MatrixType``) and the shape functions come from that group and its reference element, as for the beams. Each element is flat in its own mid-surface frame :math:`(\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3)` and carries the node unknowns ``ShellFormulation.UNKNOWNS``::

    [u, v, w, θx, θy, θz]

split into a membrane ``[u, v, θz]`` and a plate ``[w, θx, θy]``. Rotations are the components of the rotation vector (right-hand rule): in the element frame :math:`\theta_x = \partial w / \partial y` and :math:`\theta_y = -\partial w / \partial x` for a Kirchhoff plate. The generalized strains ``ShellFormulation.STRAINS`` and resultants ``ShellFormulation.FORCES`` are::

    [exx, eyy, gxy, kxx, kyy, kxy, gxz, gyz]    [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]

with the curvatures :math:`\kappa = [\beta_{x,x}, \beta_{y,y}, \beta_{x,y} + \beta_{y,x}]` of the normal rotations :math:`(\beta_x, \beta_y) = (\theta_y, -\theta_x)` (:math:`u = z \beta_x`, :math:`v = z \beta_y`) and the transverse shear :math:`\gamma = \nabla w + \beta`. On a Kirchhoff plate :math:`\beta = -\nabla w`, so :math:`\kappa = -(w_{,xx}, w_{,yy}, 2 w_{,xy})`, and the moments are :math:`\mathbf{M} = \frac{t^3}{12} \mathbf{C} \kappa`.

A formulation is built from module-level functions ``(groupElem, xi_pg, x_e, y_e)`` of reference points ``xi_pg`` (nPg, 2) and of the in-plane node coordinates ``x_e, y_e`` (Ne, nPe), returning (Ne, nPg, rows, cols), so that a simulation pickles:

- membrane: ``B`` (…, 3, 3·nPe + nModes), the membrane strains on ``[u_i, v_i, θz_i]`` and the element's internal modes, condensed statically, and ``Omega`` (…, 3·nPe + nModes), the drilling residual :math:`\omega(\mathbf{u}) - \theta_z`, :math:`\omega = \frac{1}{2}(\partial_x v - \partial_y u)`, penalized by :math:`\gamma \, t \int_\Omega (\omega - \theta_z)^2`;
- plate: ``Bb`` (…, 3, 3·nPe), the curvatures on ``[w_i, θx_i, θy_i]``, and ``Bs`` (…, 2, 3·nPe), the transverse shear, or None for a Kirchhoff plate. A locking cure is an assumed strain inside ``Bs``.

The local matrices are moved to the global axes with the block-diagonal rotation :math:`\mathbf{P}_e = \mathrm{diag}(\mathbf{R}_e, \dots, \mathbf{R}_e)`, one :math:`3 \times 3` frame block per translation and per rotation triplet, as for the beams: :math:`\mathbf{K}_e = \mathbf{P}_e^T \mathbf{K}_e^{loc} \mathbf{P}_e`.

References
----------
- D. J. Allman, *A compatible triangular element including vertex rotations for plane elasticity analysis*, Comput. Struct. 19 (1984) 1-8.
- A. Ibrahimbegović, R. L. Taylor, E. L. Wilson, *A robust quadrilateral membrane finite element with drilling degrees of freedom*, IJNME 30 (1990) 445-457.
- J.-L. Batoz, M. Ben Tahar, *Evaluation of a new quadrilateral thin plate bending element*, IJNME 18 (1982) 1655-1677.
- E. N. Dvorkin, K.-J. Bathe, *A continuum mechanics based four-node shell element for general non-linear analysis*, Eng. Comput. 1 (1984) 77-88.
- K.-J. Bathe, E. N. Dvorkin, *A four-node plate bending element based on Mindlin/Reissner plate theory and a mixed interpolation*, IJNME 21 (1985) 367-383.
- T. J. R. Hughes, F. Brezzi, *On drilling degrees of freedom*, CMAME 72 (1989) 105-121.
- J.-L. Batoz, K.-J. Bathe, L.-W. Ho, *A study of three-node triangular plate bending elements*, IJNME 15 (1980) 1771-1812.
- P.-S. Lee, K.-J. Bathe, *Development of MITC isotropic triangular shell finite elements*, Comput. Struct. 82 (2004) 945-962.
- Y. Lee, P.-S. Lee, K.-J. Bathe, *The MITC3+ shell element and its performance*, Comput. Struct. 138 (2014) 12-23.
- Y. Lee, H.-M. Jeon, P.-S. Lee, K.-J. Bathe, *The modal behavior of the MITC3+ triangular shell element*, Comput. Struct. 153 (2015) 148-164.
"""

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ClassVar

import numpy as np

from ...FEM import ElemType, MatrixType
from ...FEM._group_elem import GroupElemFactory
from ...FEM._structural import Get_rotation_e
from ...FEM.Operators._utils import Restrict, Scatter
from ...Utilities import _types

if TYPE_CHECKING:
    from ...FEM import _GroupElem

_PointFunction = Callable[..., np.ndarray]
"""``(groupElem, xi_pg, x_e, y_e) -> (Ne, nPg, rows, cols)``, in the element frame"""

_QUADRATIC = {"QUAD": ElemType.QUAD8, "TRI": ElemType.TRI6}
"""quadratic element of each topology: corners, then the mid-sides of the edges i → i+1"""


# ----------------------------------------------
# reference element and quadrature, from the group
# ----------------------------------------------


def _Eval(elemType: ElemType, xi_pg: _types.FloatArray, derivative: bool = False):
    """Shape functions (nPg, n) or their natural derivatives (nPg, 2, n) of the reference `elemType` at `xi_pg` (nPg, 2)."""
    reference = GroupElemFactory._Get_reference_element(elemType)
    if derivative:
        return reference._Eval_Functions(reference._dN(), xi_pg)
    return reference._Eval_Functions(reference._N(), xi_pg)[:, 0]


def _Get_rule(
    groupElem: "_GroupElem", matrixType: MatrixType | None
) -> tuple[_types.FloatArray, _types.FloatArray]:
    """Reference points (nPg, 2) and weights (nPg,) of `matrixType` on the group; None is the one-point rule at the reference centroid."""
    if matrixType is None:
        xi = np.asarray(groupElem.Get_Local_Coords(), dtype=float).mean(
            0, keepdims=True
        )
        return xi, np.array([groupElem.Get_weight_pg(MatrixType.mass).sum()])
    gauss = groupElem.Get_gauss(matrixType)
    return gauss.coord[:, :2], gauss.weights


def _Edges(nPe: int) -> tuple[_types.IntArray, _types.IntArray]:
    """Next and previous corner of each corner, counterclockwise: edge i goes from corner i to corner ``next[i]``."""
    nodes = np.arange(nPe)
    return np.roll(nodes, -1), np.roll(nodes, 1)


# ----------------------------------------------
# geometry
# ----------------------------------------------


def Get_frame_e(coord_e: _types.FloatArray) -> _types.FloatArray:
    r"""Mid-surface frames (Ne, 3, 3) of flat elements of node coordinates `coord_e` (Ne, nPe, 3), corners counterclockwise, columns :math:`(\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3)` as for the beams.

    :math:`\mathbf{e}_3` is the normal :math:`\sum_i \mathbf{x}_i \times \mathbf{x}_{i+1}` of the polygon (Newell), so that the nodes turn counterclockwise around it: :math:`(\mathbf{x}_3 - \mathbf{x}_1) \times (\mathbf{x}_4 - \mathbf{x}_2)` on a quadrilateral, :math:`(\mathbf{x}_2 - \mathbf{x}_1) \times (\mathbf{x}_3 - \mathbf{x}_1)` on a triangle. :math:`\mathbf{e}_1` is the first edge projected on the mean plane and :math:`\mathbf{e}_2 = \mathbf{e}_3 \times \mathbf{e}_1`.
    """
    centred = coord_e - coord_e.mean(1, keepdims=True)
    e3 = np.cross(centred, np.roll(centred, -1, axis=1)).sum(1)
    e3 /= np.linalg.norm(e3, axis=1, keepdims=True)
    e1 = coord_e[:, 1] - coord_e[:, 0]
    e1 -= np.einsum("ei,ei->e", e1, e3)[:, None] * e3
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=2)


def Get_local_coords_e(
    coord_e: _types.FloatArray, frame_e: _types.FloatArray
) -> tuple[_types.FloatArray, _types.FloatArray]:
    """In-plane coordinates ``x_e, y_e`` (Ne, nPe) of the nodes in their frame, projected on the mean plane, relative to the centroid."""
    local = np.einsum("eji,enj->eni", frame_e, coord_e - coord_e.mean(1, keepdims=True))
    return local[..., 0], local[..., 1]


def _Jacobian(groupElem: "_GroupElem", xi_pg, x_e, y_e):
    """Natural derivatives of the group's shape functions (nPg, 2, nPe), inverse jacobian (Ne, nPg, 2, 2) and determinant (Ne, nPg) at `xi_pg`, in the element frame."""
    dN_pg = _Eval(groupElem.elemType, xi_pg, derivative=True)
    J = np.einsum("pkn,end->epkd", dN_pg, np.stack([x_e, y_e], axis=-1))
    detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    invJ = np.stack(
        [
            np.stack([J[..., 1, 1], -J[..., 0, 1]], -1),
            np.stack([-J[..., 1, 0], J[..., 0, 0]], -1),
        ],
        -2,
    )
    return dN_pg, invJ / detJ[..., None, None], detJ


def _Cartesian(invJ, d):
    """``(∂/∂x, ∂/∂y)`` (Ne, nPg, n) each, of functions of natural derivatives `d` ((nPg, 2, n) or (Ne, nPg, 2, n)); `invJ` (Ne, nPg, 2, 2)."""
    dxy = invJ @ d
    return dxy[..., 0, :], dxy[..., 1, :]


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


def _Integrate_BtDB(groupElem, matrixType, function, x_e, y_e, D) -> np.ndarray:
    r""":math:`\int_\Omega \mathbf{B}^T \mathbf{D} \mathbf{B}` (Ne, n, n) of ``B = function(groupElem, xi_pg, x_e, y_e)``, with `matrixType`'s rule."""
    xi_pg, w_pg = _Get_rule(groupElem, matrixType)
    wJ = w_pg * _Jacobian(groupElem, xi_pg, x_e, y_e)[2]
    B = function(groupElem, xi_pg, x_e, y_e)
    return np.einsum("ep,epji,jk,epkl->eil", wJ, B, D, B, optimize=True)


@dataclass(frozen=True)
class MembraneFormulation:
    """An in-plane element on ``[u_i, v_i, θz_i]`` of the `topology` group: its strains ``B`` and drilling residual ``Omega``, module-level functions ``(groupElem, xi_pg, x_e, y_e)``, with `nModes` internal modes condensed per element."""

    B: _PointFunction
    """membrane strains [exx, eyy, gxy] (Ne, nPg, 3, 3·nPe + nModes)"""
    Omega: _PointFunction
    """drilling residual ω(u) - θz (Ne, nPg, 1, 3·nPe + nModes)"""
    nModes: int
    """internal modes, statically condensed"""
    topology: str
    """element topology, ``"QUAD"`` or ``"TRI"``"""
    matrixType: MatrixType
    """rule of the strain energy"""
    drillingMatrixType: MatrixType | None
    """rule of the drilling penalty; None for one point at the centroid"""

    def __post_init__(self) -> None:
        _Check_module_level(self, ("B", "Omega"))

    def Compute_K_full(self, groupElem, x_e, y_e, C, gamma) -> np.ndarray:
        r""":math:`\int_\Omega \mathbf{B}^T \mathbf{C} \mathbf{B} + \gamma \, \mathbf{b} \mathbf{b}^T` (Ne, 3·nPe + nModes, 3·nPe + nModes), `C` (3, 3) the membrane stiffness (``t`` times plane-stress Hooke), `gamma` the penalty modulus times ``t``; internal modes not condensed."""
        K = _Integrate_BtDB(groupElem, self.matrixType, self.B, x_e, y_e, C)
        return K + _Integrate_BtDB(
            groupElem,
            self.drillingMatrixType,
            self.Omega,
            x_e,
            y_e,
            np.array([[gamma]]),
        )

    def Compute_K_e(self, groupElem, x_e, y_e, C, gamma) -> np.ndarray:
        """Condensed stiffness (Ne, 3·nPe, 3·nPe) on ``[u_i, v_i, θz_i]``."""
        K = self.Compute_K_full(groupElem, x_e, y_e, C, gamma)
        if self.nModes == 0:
            return K
        n = 3 * x_e.shape[1]
        Kuu, Kua, Kaa = K[:, :n, :n], K[:, :n, n:], K[:, n:, n:]
        return Kuu - Kua @ np.linalg.solve(Kaa, np.swapaxes(Kua, 1, 2))

    def Compute_strains(self, groupElem, xi_pg, x_e, y_e, C, gamma, u_e) -> np.ndarray:
        """Membrane strains (Ne, nPg, 3) at `xi_pg` of the dofs `u_e` (Ne, 3·nPe), with the internal modes recovered from the condensation."""
        B = self.B(groupElem, xi_pg, x_e, y_e)
        if self.nModes > 0:
            K = self.Compute_K_full(groupElem, x_e, y_e, C, gamma)
            n = 3 * x_e.shape[1]
            modes = -np.linalg.solve(
                K[:, n:, n:], np.einsum("eij,ej->ei", K[:, n:, :n], u_e)[..., None]
            )[..., 0]
            u_e = np.concatenate([u_e, modes], axis=1)
        return np.einsum("epij,ej->epi", B, u_e)


@dataclass(frozen=True)
class PlateFormulation:
    """A bending element on ``[w_i, θx_i, θy_i]`` of the `topology` group: its curvatures ``Bb`` and transverse shear ``Bs`` (None for Kirchhoff), module-level functions ``(groupElem, xi_pg, x_e, y_e)``, integrated with `matrixType`'s rule."""

    Bb: _PointFunction
    """curvatures [kxx, kyy, kxy] (Ne, nPg, 3, 3·nPe)"""
    Bs: _PointFunction | None
    """transverse shear [gxz, gyz] (Ne, nPg, 2, 3·nPe), None for a Kirchhoff plate"""
    topology: str
    """element topology, ``"QUAD"`` or ``"TRI"``"""
    matrixType: MatrixType
    """rule of the bending and shear energies"""

    def __post_init__(self) -> None:
        _Check_module_level(self, ("Bb", "Bs"))

    def Compute_K_e(self, groupElem, x_e, y_e, Db, Ds) -> np.ndarray:
        r""":math:`\int_\Omega \mathbf{B}_b^T \mathbf{D}_b \mathbf{B}_b + \mathbf{B}_s^T \mathbf{D}_s \mathbf{B}_s` (Ne, 3·nPe, 3·nPe)."""
        K = _Integrate_BtDB(groupElem, self.matrixType, self.Bb, x_e, y_e, Db)
        if self.Bs is not None:
            K = K + _Integrate_BtDB(groupElem, self.matrixType, self.Bs, x_e, y_e, Ds)
        return K


@dataclass(frozen=True)
class ShellFormulation:
    """A flat-shell element: a membrane plus a plate of the same topology, superimposed in the element frame. Formulations compare with ``==``."""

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

    def __post_init__(self) -> None:
        if self.membrane.topology != self.plate.topology:
            raise ValueError(
                f"The membrane works on {self.membrane.topology}, the plate on {self.plate.topology}."
            )

    @property
    def topology(self) -> str:
        """element topology the formulation works on"""
        return self.plate.topology

    @property
    def isThick(self) -> bool:
        """whether the plate carries transverse shear (Mindlin-Reissner)"""
        return self.plate.Bs is not None

    def _Get_geometry(self, groupElem: "_GroupElem", elements: _types.IntArray | None):
        elemType = groupElem.elemType
        if elemType.topology != self.topology or groupElem.order != 1:
            raise NotImplementedError(
                f"This shell formulation works on first-order {self.topology} groups, not {elemType}."
            )
        coord_e = groupElem.coord[groupElem._nodesIdx[groupElem.connect]]
        coord_e = Restrict(elements, coord_e)
        frame_e = Get_frame_e(coord_e)
        x_e, y_e = Get_local_coords_e(coord_e, frame_e)
        return frame_e, x_e, y_e

    @staticmethod
    def _Get_P_e(frame_e: _types.FloatArray, nPe: int) -> _types.FloatArray:
        """Global to local dofs (Ne, 6·nPe, 6·nPe)."""
        return Get_rotation_e(frame_e, 2 * nPe)

    @staticmethod
    def _Get_dofs(nPe: int) -> tuple[_types.IntArray, _types.IntArray]:
        """Element dofs (3·nPe,) of the membrane ``[u, v, θz]`` and of the plate ``[w, θx, θy]``, node-major on 6·nPe."""
        nodes = 6 * np.arange(nPe)[:, None]
        return (nodes + [0, 1, 5]).ravel(), (nodes + [2, 3, 4]).ravel()

    @staticmethod
    def _Get_stiffnesses(E, v, thickness, shearFactor):
        C = E / (1 - v**2) * np.array([[1, v, 0], [v, 1, 0], [0, 0, (1 - v) / 2]])
        G = E / (2 * (1 + v))
        Ds = shearFactor * G * thickness * np.eye(2)
        return thickness * C, thickness**3 / 12 * C, Ds, G

    def Compute_K_local(
        self,
        groupElem: "_GroupElem",
        x_e,
        y_e,
        E,
        v,
        thickness,
        drillingPenalty=1.0,
        shearFactor=5 / 6,
    ) -> np.ndarray:
        """Stiffness (Ne, 6·nPe, 6·nPe) in the element frames, node-major ``[u, v, w, θx, θy, θz]``."""
        Cm, Db, Ds, G = self._Get_stiffnesses(E, v, thickness, shearFactor)
        Km = self.membrane.Compute_K_e(
            groupElem, x_e, y_e, Cm, drillingPenalty * G * thickness
        )
        Kb = self.plate.Compute_K_e(groupElem, x_e, y_e, Db, Ds)
        nPe = x_e.shape[1]
        m, p = self._Get_dofs(nPe)
        K = np.zeros((x_e.shape[0], 6 * nPe, 6 * nPe))
        K[:, m[:, None], m] = Km
        K[:, p[:, None], p] = Kb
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
        """Stiffness on global dofs (Ne, 6·nPe, 6·nPe), 0 outside `elements`; `drillingPenalty` is the ratio γ/G of the drilling penalty modulus to the shear modulus, `shearFactor` the transverse shear correction (thick plates only)."""
        frame_e, x_e, y_e = self._Get_geometry(groupElem, elements)
        K_loc = self.Compute_K_local(
            groupElem, x_e, y_e, E, v, thickness, drillingPenalty, shearFactor
        )
        P_e = self._Get_P_e(frame_e, groupElem.nPe)
        values_e = np.einsum("eji,ejk,ekl->eil", P_e, K_loc, P_e, optimize=True)
        return Scatter(values_e, groupElem.Ne, elements)

    def Compute_M_e(
        self,
        groupElem: "_GroupElem",
        thickness: float,
        rho: float = 1.0,
        elements: _types.IntArray | None = None,
    ) -> np.ndarray:
        r"""Consistent mass on global dofs (Ne, 6·nPe, 6·nPe): :math:`\rho t \int N^T N` on the translations and the rotary inertia :math:`\rho t^3/12 \int N^T N` on the in-plane rotations, the group's N at ``MatrixType.mass``."""
        frame_e, x_e, y_e = self._Get_geometry(groupElem, elements)
        nPe = groupElem.nPe
        xi_pg, w_pg = _Get_rule(groupElem, MatrixType.mass)
        wJ = w_pg * _Jacobian(groupElem, xi_pg, x_e, y_e)[2]
        N_pg = groupElem.Get_N_pg(MatrixType.mass)[:, 0]
        NN = np.einsum("ep,pi,pj->eij", wJ, N_pg, N_pg)
        inertia = rho * np.array([thickness] * 3 + [thickness**3 / 12] * 2 + [0.0])
        M_loc = np.einsum("eij,a,ab->eiajb", NN, inertia, np.eye(6)).reshape(
            -1, 6 * nPe, 6 * nPe
        )
        P_e = self._Get_P_e(frame_e, nPe)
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
        matrixType: MatrixType = MatrixType.mass,
    ) -> np.ndarray:
        """Generalized strains (Ne, nPg, 8) ``STRAINS`` in the element frames, at the points of `matrixType`'s rule, of the element dofs `u_e` (Ne, 6·nPe) in global components; the transverse shear is 0 on a Kirchhoff plate."""
        frame_e, x_e, y_e = self._Get_geometry(groupElem, None)
        u_loc = np.einsum("eij,ej->ei", self._Get_P_e(frame_e, groupElem.nPe), u_e)
        m, p = self._Get_dofs(groupElem.nPe)
        Cm, _, _, G = self._Get_stiffnesses(E, v, thickness, 5 / 6)
        xi_pg = _Get_rule(groupElem, matrixType)[0]
        eps = np.zeros((x_e.shape[0], xi_pg.shape[0], 8))
        eps[..., :3] = self.membrane.Compute_strains(
            groupElem,
            xi_pg,
            x_e,
            y_e,
            Cm,
            drillingPenalty * G * thickness,
            u_loc[:, m],
        )
        eps[..., 3:6] = np.einsum(
            "epij,ej->epi", self.plate.Bb(groupElem, xi_pg, x_e, y_e), u_loc[:, p]
        )
        if self.plate.Bs is not None:
            eps[..., 6:] = np.einsum(
                "epij,ej->epi", self.plate.Bs(groupElem, xi_pg, x_e, y_e), u_loc[:, p]
            )
        return eps

    def Compute_InternalForces(
        self,
        groupElem: "_GroupElem",
        u_e: _types.FloatArray,
        E: float,
        v: float,
        thickness: float,
        drillingPenalty: float = 1.0,
        shearFactor: float = 5 / 6,
        matrixType: MatrixType = MatrixType.mass,
    ) -> np.ndarray:
        """Resultants per unit length (Ne, nPg, 8) ``FORCES`` in the element frames; ``Qx, Qy`` are 0 on a Kirchhoff plate (no shear strain)."""
        eps = self.Compute_Epsilon(
            groupElem, u_e, E, v, thickness, drillingPenalty, matrixType
        )
        Cm, Db, Ds, _ = self._Get_stiffnesses(E, v, thickness, shearFactor)
        D = np.zeros((8, 8))
        D[:3, :3], D[3:6, 3:6], D[6:, 6:] = Cm, Db, Ds
        return eps @ D.T


# --------------------------------------------
# shared fields
# --------------------------------------------


def _Rotation_fields(groupElem, xi_pg, x_e, y_e):
    """Cartesian gradients (Ne, nPg, nPe) of the group's shape functions, ``dNx, dNy``."""
    dN_pg, invJ, _ = _Jacobian(groupElem, xi_pg, x_e, y_e)
    return _Cartesian(invJ, dN_pg)


def _Allman_fields(groupElem, xi_pg, x_e, y_e):
    r"""Cartesian gradients (Ne, nPg, nPe) at `xi_pg` of the group's shape functions (dNx, dNy) and of the Allman drilling terms on θz (gu_x, gu_y, gv_x, gv_y).

    The in-plane displacement gets, along each edge i → j of length :math:`l` and outward normal :math:`\mathbf{n}`, the quadratic term :math:`M_{ij} \frac{l}{8} (\theta_j - \theta_i) \mathbf{n}`, :math:`M_{ij}` the mid-side function of the topology's quadratic element: ``QUAD8`` (Ibrahimbegović, Taylor & Wilson, 1990, eq. 19) or ``TRI6`` (Allman, 1984).
    """
    nPe = x_e.shape[1]
    next_, prev = _Edges(nPe)
    cx = (y_e[:, next_] - y_e) / 8  # (l/8) n_x of edge i → i+1, outward normal
    cy = -(x_e[:, next_] - x_e) / 8  # (l/8) n_y
    dN_pg, invJ, _ = _Jacobian(groupElem, xi_pg, x_e, y_e)
    dNx, dNy = _Cartesian(invJ, dN_pg)
    quadratic = _Eval(_QUADRATIC[groupElem.elemType.topology], xi_pg, derivative=True)
    dMx, dMy = _Cartesian(invJ, quadratic[..., nPe:])
    # node i ends edge i-1 (θ_end) and starts edge i (θ_start)
    cx, cy = cx[:, None], cy[:, None]
    gu_x = dMx[..., prev] * cx[..., prev] - dMx * cx
    gu_y = dMy[..., prev] * cx[..., prev] - dMy * cx
    gv_x = dMx[..., prev] * cy[..., prev] - dMx * cy
    gv_y = dMy[..., prev] * cy[..., prev] - dMy * cy
    return dNx, dNy, gu_x, gu_y, gv_x, gv_y


def _Allman_B(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    """Allman-type membrane strains (Ne, nPg, 3, 3·nPe) on ``[u_i, v_i, θz_i]``."""
    dNx, dNy, gu_x, gu_y, gv_x, gv_y = _Allman_fields(groupElem, xi_pg, x_e, y_e)
    B = np.zeros(dNx.shape[:2] + (3, 3 * x_e.shape[1]))
    B[..., 0, 0::3] = dNx
    B[..., 1, 1::3] = dNy
    B[..., 2, 0::3] = dNy
    B[..., 2, 1::3] = dNx
    B[..., 0, 2::3] = gu_x
    B[..., 1, 2::3] = gv_y
    B[..., 2, 2::3] = gu_y + gv_x
    return B


def _Allman_Omega(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    """Allman-type drilling residual ``½(∂v/∂x - ∂u/∂y) - Σ N_i θz_i`` (Ne, nPg, 1, 3·nPe)."""
    dNx, dNy, gu_x, gu_y, gv_x, gv_y = _Allman_fields(groupElem, xi_pg, x_e, y_e)
    b = np.zeros(dNx.shape[:2] + (1, 3 * x_e.shape[1]))
    b[..., 0, 0::3] = -0.5 * dNy
    b[..., 0, 1::3] = 0.5 * dNx
    b[..., 0, 2::3] = 0.5 * (gv_x - gu_y) - _Eval(groupElem.elemType, xi_pg)
    return b


def _Linear_rotations_Bb(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    """Curvatures (Ne, nPg, 3, 3·nPe) of rotations ``(β_x, β_y) = (θy, -θx)`` interpolated with the group's shape functions."""
    dNx, dNy = _Rotation_fields(groupElem, xi_pg, x_e, y_e)
    Bb = np.zeros(dNx.shape[:2] + (3, 3 * x_e.shape[1]))
    Bb[..., 0, 2::3] = dNx  # β_x,x
    Bb[..., 1, 1::3] = -dNy  # β_y,y
    Bb[..., 2, 2::3] = dNy  # β_x,y
    Bb[..., 2, 1::3] = -dNx  # β_y,x
    return Bb


def _Covariant_shear(groupElem, xi_t, x_e, y_e) -> np.ndarray:
    """Covariant transverse shear ``[γ_r, γ_s]`` (Ne, nT, 2, 3·nPe) of w and β interpolated with the group's shape functions, at the tying points `xi_t` (nT, 2): ``γ_r = w_,r + x_,r · β``, ``γ_s = w_,s + x_,s · β``."""
    N_t = _Eval(groupElem.elemType, xi_t)  # (nT, nPe)
    dN_t = _Eval(groupElem.elemType, xi_t, derivative=True)  # (nT, 2, nPe)
    x_d = np.einsum("tkn,en->etk", dN_t, x_e)
    y_d = np.einsum("tkn,en->etk", dN_t, y_e)
    g = np.zeros((x_e.shape[0], xi_t.shape[0], 2, 3 * x_e.shape[1]))
    g[..., 0::3] = dN_t
    g[..., 2::3] = x_d[..., None] * N_t[:, None]  # x_,k β_x, β_x = θy
    g[..., 1::3] = -y_d[..., None] * N_t[:, None]  # y_,k β_y, β_y = -θx
    return g


def _Covariant_to_cartesian(groupElem, xi_pg, x_e, y_e, g_r, g_s) -> np.ndarray:
    """Cartesian shear (Ne, nPg, 2, n) of the covariant components ``g_r, g_s`` (Ne, nPg, n): covariant = J · Cartesian, so Cartesian = J⁻¹ · covariant."""
    invJ = _Jacobian(groupElem, xi_pg, x_e, y_e)[1]
    return invJ @ np.stack([g_r, g_s], axis=-2)


# --------------------------------------------
# membrane: Ibrahimbegović, Taylor & Wilson (1990)
# --------------------------------------------


def _ITW_bubble(groupElem, xi_pg, x_e, y_e):
    """Cartesian gradients (Ne, nPg) of the bubble (1 - r²)(1 - s²), the centre function of ``QUAD9``, ITW (24)."""
    invJ = _Jacobian(groupElem, xi_pg, x_e, y_e)[1]
    dB = _Eval(ElemType.QUAD9, xi_pg, derivative=True)[..., 8:]
    dBx, dBy = _Cartesian(invJ, dB)
    return dBx[..., 0], dBy[..., 0]


def _ITW_B(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    """ITW membrane strains (Ne, nPg, 3, 14) on ``[u_i, v_i, θz_i]`` + 2 bubble dofs, ITW (19)-(24)."""
    dBx, dBy = _ITW_bubble(groupElem, xi_pg, x_e, y_e)
    B = np.concatenate(
        [_Allman_B(groupElem, xi_pg, x_e, y_e), np.zeros(dBx.shape + (3, 2))], axis=-1
    )
    B[..., 0, 12] = dBx
    B[..., 2, 12] = dBy
    B[..., 1, 13] = dBy
    B[..., 2, 13] = dBx
    return B


def _ITW_Omega(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    """ITW drilling residual ``½(∂v/∂x - ∂u/∂y) - Σ N_i θz_i`` (Ne, nPg, 1, 14), ITW (31)-(32)."""
    dBx, dBy = _ITW_bubble(groupElem, xi_pg, x_e, y_e)
    b = np.concatenate(
        [_Allman_Omega(groupElem, xi_pg, x_e, y_e), np.zeros(dBx.shape + (1, 2))],
        axis=-1,
    )
    b[..., 0, 12] = -0.5 * dBy
    b[..., 0, 13] = 0.5 * dBx
    return b


ITW = MembraneFormulation(
    _ITW_B,
    _ITW_Omega,
    nModes=2,
    topology="QUAD",
    matrixType=MatrixType.Order(5),
    drillingMatrixType=None,
)
"""Membrane with drilling rotations of Ibrahimbegović, Taylor & Wilson (1990).

Bilinear in-plane displacements enriched by Allman-type quadratic edge terms driven by the normal rotations θz, plus a bubble mode in each direction condensed statically; 3 × 3 Gauss points, and the skew-symmetric penalty γ t ∫(ω - θz)² sampled at the centre, with γ = G by default (the paper shows the results insensitive to γ over several orders of magnitude). The normal rotation is a genuine dof, so folded plates and shell/beam junctions need no artificial spring.
"""


# --------------------------------------------
# membrane: Allman (1984) triangle
# --------------------------------------------

ALLMAN = MembraneFormulation(
    _Allman_B,
    _Allman_Omega,
    nModes=0,
    topology="TRI",
    matrixType=MatrixType.mass,
    drillingMatrixType=None,
)
r"""Triangular membrane with drilling rotations of Allman (1984).

Linear in-plane displacements enriched along each edge by the quadratic term :math:`4 L_i L_j \frac{l}{8} (\theta_j - \theta_i) \mathbf{n}` driven by the normal rotations, the field the ITW quadrilateral extends; linear strains, 3 points (exact). Allman's element leaves the mode of equal normal rotations free (no strain); the skew-symmetric penalty γ t ∫(ω - θz)² sampled at the centroid, as in ITW (Hughes & Brezzi, 1989), ties θz to the in-plane rotation and removes it.
"""


# --------------------------------------------
# plate: discrete Kirchhoff, Batoz & Ben Tahar (1982)
# --------------------------------------------


def _DK_edges(x_e, y_e):
    """Edge coefficients ``a, b, c, d, e`` (Ne, nPe) of the edges i → i+1, Batoz & Ben Tahar (20)."""
    next_ = _Edges(x_e.shape[1])[0]
    xij = x_e - x_e[:, next_]
    yij = y_e - y_e[:, next_]
    l2 = xij**2 + yij**2
    a = -xij / l2
    b = 0.75 * xij * yij / l2
    c = (0.25 * xij**2 - 0.5 * yij**2) / l2
    d = -yij / l2
    e = (0.25 * yij**2 - 0.5 * xij**2) / l2
    return a, b, c, d, e


def _DK_H(dN, a, b, c, d, e):
    """``H_x, H_y`` (Ne, nPg, 3·nPe): a derivative of the rotations ``β_x, β_y`` on ``[w_i, θx_i, θy_i]``, `dN` (nPg, 2·nPe) the matching derivative of the quadratic functions (corners, then the mid-sides of the edges i → i+1), Batoz & Ben Tahar (22)-(23) in the rotation-vector convention."""
    nPe = a.shape[1]
    prev = _Edges(nPe)[1]
    Nk = dN[None, :, nPe:]  # edge starting at node i
    Nm = dN[None, :, nPe + prev]  # edge ending at node i
    Nc = dN[None, :, :nPe]
    a, b, c, d, e = (x[:, None] for x in (a, b, c, d, e))
    shape = (a.shape[0], dN.shape[0], 3 * nPe)
    Hx, Hy = np.zeros(shape), np.zeros(shape)
    Hx[..., 0::3] = 1.5 * (a * Nk - a[..., prev] * Nm)
    Hx[..., 1::3] = b * Nk + b[..., prev] * Nm
    Hx[..., 2::3] = Nc - c * Nk - c[..., prev] * Nm
    Hy[..., 0::3] = 1.5 * (d * Nk - d[..., prev] * Nm)
    Hy[..., 1::3] = -Nc + e * Nk + e[..., prev] * Nm
    Hy[..., 2::3] = -b * Nk - b[..., prev] * Nm
    return Hx, Hy


def _DK_Bb(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    """Discrete-Kirchhoff curvatures (Ne, nPg, 3, 3·nPe) on ``[w_i, θx_i, θy_i]``: ``[β_x,x, β_y,y, β_x,y + β_y,x]``, the rotations quadratic on the topology's quadratic element (``QUAD8``: DKQ, ``TRI6``: DKT)."""
    coefs = _DK_edges(x_e, y_e)
    invJ = _Jacobian(groupElem, xi_pg, x_e, y_e)[1]
    dN = _Eval(_QUADRATIC[groupElem.elemType.topology], xi_pg, derivative=True)
    Hx_r, Hy_r = _DK_H(dN[:, 0], *coefs)
    Hx_s, Hy_s = _DK_H(dN[:, 1], *coefs)
    Hx_x, Hx_y = _Cartesian(invJ, np.stack([Hx_r, Hx_s], axis=-2))
    Hy_x, Hy_y = _Cartesian(invJ, np.stack([Hy_r, Hy_s], axis=-2))
    return np.stack([Hx_x, Hy_y, Hx_y + Hy_x], axis=-2)


DKQ_PLATE = PlateFormulation(_DK_Bb, None, topology="QUAD", matrixType=MatrixType.rigi)
"""Discrete-Kirchhoff quadrilateral of Batoz & Ben Tahar (1982): quadratic rotations on the 8-node serendipity functions, the Kirchhoff constraint enforced at the corners and along the edges, then the mid-side rotations eliminated. No transverse shear, hence no shear locking: a thin-plate (Kirchhoff-Love) element. 2 × 2 Gauss points (exact)."""


DKT_PLATE = PlateFormulation(_DK_Bb, None, topology="TRI", matrixType=MatrixType.mass)
"""Discrete-Kirchhoff triangle of Batoz, Bathe & Ho (1980): the same construction on the 6-node quadratic triangle, the Kirchhoff constraint enforced at the corners and at the mid-sides, the normal rotation linear along the edges, then the mid-side rotations eliminated. Thin plates, no transverse shear; linear curvatures, 3 points (exact)."""


# --------------------------------------------
# plate: MITC4, Dvorkin & Bathe (1984), Bathe & Dvorkin (1985)
# --------------------------------------------

_MITC4_TYING = np.array([[0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]])
"""tying points A, C (γ_r) and B, D (γ_s): the edge mid-points"""


def _MITC4_Bs(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    r"""MITC4 assumed transverse shear (Ne, nPg, 2, 12), Dvorkin & Bathe (1984): the covariant :math:`\gamma_r` is sampled at the mid-points A ``(0, -1)`` and C ``(0, 1)`` of the edges where it is tangential and interpolated linearly in ``s``, :math:`\gamma_s` at B ``(-1, 0)`` and D ``(1, 0)`` and interpolated in ``r``; then :math:`\boldsymbol{\gamma} = \mathbf{J}^{-1} [\gamma_r, \gamma_s]`."""
    A, C, B, D = np.moveaxis(_Covariant_shear(groupElem, _MITC4_TYING, x_e, y_e), 1, 0)
    r, s = xi_pg[:, 0, None], xi_pg[:, 1, None]
    g_r = 0.5 * (1 - s) * A[:, None, 0] + 0.5 * (1 + s) * C[:, None, 0]
    g_s = 0.5 * (1 - r) * B[:, None, 1] + 0.5 * (1 + r) * D[:, None, 1]
    return _Covariant_to_cartesian(groupElem, xi_pg, x_e, y_e, g_r, g_s)


MITC4_PLATE = PlateFormulation(
    _Linear_rotations_Bb, _MITC4_Bs, topology="QUAD", matrixType=MatrixType.rigi
)
"""Mindlin-Reissner MITC4 plate of Dvorkin & Bathe (1984): bilinear deflection and rotations, transverse shear strains assumed from the edge mid-points (mixed interpolation of tensorial components). Carries the shear deformation of thick plates and does not lock as the thickness vanishes; 2 × 2 Gauss points."""


# --------------------------------------------
# plate: MITC3, Lee & Bathe (2004)
# --------------------------------------------

_MITC3_TYING = np.array([[0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])
"""tying points (1), (2), (3): the mid-sides of the edges 1-2, 3-1 and 2-3"""


def _MITC3_Bs(groupElem, xi_pg, x_e, y_e) -> np.ndarray:
    r"""MITC3 assumed transverse shear (Ne, nPg, 2, 9), Lee & Bathe (2004): :math:`\tilde{\gamma}_r = \gamma_r^{(1)} + c \, s`, :math:`\tilde{\gamma}_s = \gamma_s^{(2)} - c \, r` with :math:`c = \gamma_r^{(3)} - \gamma_r^{(1)} - \gamma_s^{(3)} + \gamma_s^{(2)}`, the covariant shear tied at the mid-sides (1) ``(½, 0)``, (2) ``(0, ½)`` and (3) ``(½, ½)``. The tangential shear is then constant along each edge and equal to its mid-side value; :math:`oldsymbol{\gamma} = \mathbf{J}^{-1} [\tilde{\gamma}_r, \tilde{\gamma}_s]`."""
    g1, g2, g3 = np.moveaxis(_Covariant_shear(groupElem, _MITC3_TYING, x_e, y_e), 1, 0)
    c = g3[:, None, 0] - g1[:, None, 0] - g3[:, None, 1] + g2[:, None, 1]
    r, s = xi_pg[:, 0, None], xi_pg[:, 1, None]
    g_r = g1[:, None, 0] + c * s
    g_s = g2[:, None, 1] - c * r
    return _Covariant_to_cartesian(groupElem, xi_pg, x_e, y_e, g_r, g_s)


MITC3_PLATE = PlateFormulation(
    _Linear_rotations_Bb, _MITC3_Bs, topology="TRI", matrixType=MatrixType.mass
)
"""Mindlin-Reissner MITC3 plate of Lee & Bathe (2004): linear deflection and rotations, transverse shear assumed from the three mid-sides (mixed interpolation of tensorial components), spatially isotropic; 3 points.

For thick plates. With linear rotations the thin limit cannot meet one Kirchhoff constraint per edge and the element is too stiff, the more so on structured meshes: on an organised 8 × 8 simply supported square (128 triangles, diagonals one way) it gives 0.95 of the Mindlin deflection at t/a = 1/10 but 0.22 at t/a = 1/1000 (0.90 with 32 × 32). This is the element's own behaviour: its eigenvalues equal those published by Lee, Jeon, Lee & Bathe (2015), tables 2 and 5, among them a linear bending mode of a two-triangle square as stiff as its shear modes. Use ``DKT`` for thin plates; Lee, Lee & Bathe (2014) cure the stiffness with the bubble-enriched MITC3+.
"""


# --------------------------------------------
# shells
# --------------------------------------------

DKQ = ShellFormulation(ITW, DKQ_PLATE)
"""Thin flat shell: ITW membrane with drilling + DKQ plate (Kirchhoff-Love, no transverse shear)."""

MITC4 = ShellFormulation(ITW, MITC4_PLATE)
"""Thick or thin flat shell: ITW membrane with drilling + MITC4 plate (Mindlin-Reissner, assumed transverse shear, locking-free)."""

DKT = ShellFormulation(ALLMAN, DKT_PLATE)
"""Thin flat triangular shell: Allman membrane with drilling + DKT plate (Kirchhoff-Love, no transverse shear)."""

MITC3 = ShellFormulation(ALLMAN, MITC3_PLATE)
"""Thick flat triangular shell: Allman membrane with drilling + MITC3 plate (Mindlin-Reissner, assumed transverse shear; too stiff in the thin limit, see ``MITC3_PLATE``)."""
