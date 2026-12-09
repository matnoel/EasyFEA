# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Elastic laws."""

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING

# utilities
import numpy as np

# others
from ...geoms import as_coords
from .._utils import _IModel, _format_parameter, create_heterogeneous_array
from ...fem import _kelvin_mandel
from .. import _pmat
from ...utilities import _params, _types
from ...fem._fearray import tensor_prod, FeArray

if TYPE_CHECKING:
    from ...fem import Kinematics

# ----------------------------------------------
# Elasticity
# ----------------------------------------------


class _Elastic(_IModel, ABC):
    """Linearized elastic material: a law gives its material-frame Kelvin–Mandel C, the base rotates it, applies the 2D hypothesis, inverts and caches."""

    def __init__(
        self,
        dim: int,
        thickness: float,
        plane_stress: bool,
    ):
        self.dim = dim
        self.plane_stress = plane_stress
        self.thickness = thickness

    dim: int = _params.ParameterInValues([2, 3])

    thickness: float = _params.PositiveScalarParameter()

    plane_stress: bool = _params.BoolParameter()
    """the model uses plane stress simplification"""

    @property
    def simplification(self) -> str:
        """simplification used for the model"""
        if self.dim == 2:
            return "Plane Stress" if self.plane_stress else "Plane Strain"
        else:
            return "3D"

    @abstractmethod
    def _get_material_c(self) -> _types.FloatArray:
        """Kelvin–Mandel C in the material frame, (…, 6, 6); Anisotropic may give a 2D-only (…, 3, 3)."""

    # Model
    @staticmethod
    def list_available_laws():
        laws = [Isotropic, TransverselyIsotropic, Orthotropic, Anisotropic]
        return laws

    @cached_property
    def __c_s(self) -> tuple:
        """(C3, S3, C, S), C3 None for a 2D-only C, S3 None under plane strain."""
        material_c = np.asarray(self._get_material_c(), dtype=float)
        C3: _types.FloatArray | None = None
        S3: _types.FloatArray | None = None
        if material_c.shape[-2:] == (3, 3):
            if self.dim == 3 or self.plane_stress:
                raise ValueError(
                    "A (3, 3) C is 2D only, with no plane stress: give a (6, 6) C."
                )
            C = material_c
            S = np.linalg.inv(C)
        else:
            P = _pmat.get_pmat(*self._get_axes())
            C3 = _pmat.apply_pmat(P, material_c)
            if self.dim == 3:
                C = C3
                S = S3 = np.linalg.inv(C)
            elif self.plane_stress:
                S3 = np.linalg.inv(C3)
                S = _kelvin_mandel.reduce_matrix(S3, 2)
                C = np.linalg.inv(S)
            else:
                C = _kelvin_mandel.reduce_matrix(C3, 2)
                S = np.linalg.inv(C)
        return C3, S3, C, S

    @property
    def C(self) -> _types.FloatArray:
        """Stiffness in Kelvin–Mandel notation, model dimension, global frame: ``σ = C : ε``."""
        _, _, C, _ = self.__c_s
        return C.copy()

    @property
    def S(self) -> _types.FloatArray:
        """Compliance in Kelvin–Mandel notation, model dimension, global frame: ``ε = S : σ``."""
        _, _, _, S = self.__c_s
        return S.copy()

    def _get_stiffness_3d(self) -> _types.FloatArray:
        """3D stiffness in Kelvin–Mandel notation, global frame, whatever ``dim``."""
        C3, _, _, _ = self.__c_s
        if C3 is None:
            raise ValueError("A (3, 3) C is 2D only: it has no 3D stiffness.")
        return C3.copy()

    @property
    def is_heterogeneous(self) -> bool:
        return self.C.ndim > 2

    def compute_sigma(self, kinematics: "Kinematics") -> FeArray:
        """Stress ``σ = C : ε`` in Kelvin-Mandel form, shape (ne, nq, 3 or 6)."""
        epsilon_e_q = kinematics.compute_epsilon()
        ne, nq, num_strains = epsilon_e_q.shape
        C_e_q = FeArray.broadcast(
            self.C, ne, nq, tensor_shape=(num_strains, num_strains)
        )
        return C_e_q @ epsilon_e_q

    @property
    def has_sigma3d(self) -> bool:
        """σzz is defined: false only for a 2D-only C, which is plane strain."""
        return self.__c_s[0] is not None

    @property
    def has_epsilon3d(self) -> bool:
        """εzz is defined: always."""
        return True

    def compute_sigma_3d(self, kinematics: "Kinematics") -> FeArray:
        """Stress (ne, nq, 6) in Kelvin-Mandel form; plane strain ``C3 : ε6``; ``ValueError`` unless ``has_sigma3d``."""
        if self.dim == 3 or self.plane_stress:
            return _kelvin_mandel.expand_vector(
                self.compute_sigma(kinematics), self.dim
            )
        epsilon_e_q = kinematics.compute_epsilon_3d()
        ne, nq, _ = epsilon_e_q.shape
        C_e_q = FeArray.broadcast(self._get_stiffness_3d(), ne, nq, tensor_shape=(6, 6))
        return C_e_q @ epsilon_e_q

    def compute_epsilon_3d(self, kinematics: "Kinematics") -> FeArray:
        """Strain (ne, nq, 6) in Kelvin-Mandel form; plane stress ``S3 : σ6``, so εzz (and γyz, γxz if monoclinic) ≠ 0."""
        if self.dim == 3 or not self.plane_stress:
            return kinematics.compute_epsilon_3d()
        sigma_e_q = self.compute_sigma_3d(kinematics)
        ne, nq, _ = sigma_e_q.shape
        _, S3, _, _ = self.__c_s
        S_e_q = FeArray.broadcast(S3, ne, nq, tensor_shape=(6, 6))
        return S_e_q @ sigma_e_q

    def compute_psi(self, kinematics: "Kinematics") -> FeArray:
        """Elastic energy density ``ψ = 1/2 σ : ε``, shape (ne, nq)."""
        epsilon_e_q = kinematics.compute_epsilon()
        sigma_e_q = self.compute_sigma(kinematics)
        return 0.5 * sigma_e_q @ epsilon_e_q

    @abstractmethod
    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Walpole's decomposition in Kelvin Mandel notation such that:\n
        C = sum(ci * Ei).\n
        returns ci, Ei"""
        return np.array([]), np.array([])

    @cached_property
    def __sqrt_c_s(self) -> tuple:
        # C is symmetric positive definite: eigh gives the principal square root, over every leading axis at once
        lam, Q = np.linalg.eigh(self.C)
        assert lam.min() > 0, "C must be positive definite"
        sqrt_lam = np.sqrt(lam)[..., np.newaxis, :]
        Qt = np.swapaxes(Q, -2, -1)
        return (Q * sqrt_lam) @ Qt, (Q / sqrt_lam) @ Qt

    def get_sqrt_stiffness_compliance(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the matrix square root of C and S, for a C of any shape (..., d, d)."""
        sqrtC, sqrtS = self.__sqrt_c_s
        return sqrtC.copy(), sqrtS.copy()

    def _get_axes(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        """The 2 first axes of the material frame, (…, 3) each."""
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0])

    def _get_unit_axes(self) -> list[FeArray.FeArrayALike]:
        """The 3 unit frame axes: (3,) each, or (ne, nq, 3) FeArrays, (ne, 3) held at one point."""
        axis_1, axis_2 = _pmat.normalise_axes(*self._get_axes())
        axes = [axis_1, axis_2, np.cross(axis_1, axis_2)]
        if axes[0].ndim == 1:
            return axes
        return [FeArray.asfearray(a if a.ndim == 3 else a[:, np.newaxis]) for a in axes]

    def _compute_walpole(
        self, ci: list, Ei: list
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """(k, …) moduli and (k, …, 6, 6) tensors at the frame's points; asserts ``Σ cᵢ Eᵢ`` is the 3D C when the moduli are uniform."""
        lead = np.shape(self._get_axes()[0])[:-1]
        ci_ = np.stack(np.broadcast_arrays(*ci))
        Ei_ = np.stack([np.asarray(E).reshape(*lead, 6, 6) for E in Ei])
        if ci_.ndim == 1:
            C = self._get_stiffness_3d()
            diff_C = C - np.tensordot(ci_, Ei_, axes=1)
            test_C = np.linalg.norm(diff_C, axis=(-2, -1)) / np.linalg.norm(
                C, axis=(-2, -1)
            )
            assert np.max(test_C) < 1e-12
        return ci_, Ei_


# ----------------------------------------------
# Isotropic
# ----------------------------------------------


class Isotropic(_Elastic):
    """Isotropic Linearized Elastic material."""

    E: float = _params.PositiveParameter()
    """Young's modulus"""

    v: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio (-1<v<0.5)"""

    def __init__(self, dim: int, E=210000.0, v=0.3, plane_stress=True, thickness=1.0):
        """Creates an Isotropic Linearized Elastic material.

        Parameters
        ----------
        dim : int
            dimension (e.g 2 or 3)
        E : float|np.ndarray, optional
            Young's modulus
        v : float|np.ndarray, optional
            Poisson's ratio ]-1;0.5]
        plane_stress : bool, optional
            uses plane stress assumption, by default True
        thickness : float, optional
            thickness, by default 1.0
        """
        _Elastic.__init__(self, dim, thickness, plane_stress)

        self.E = E
        self.v = v

    def get_lambda(self, dim: int | None = None):
        """First Lamé coefficient in ``dim`` (the model's by default), reduced under plane stress."""
        E = self.E
        v = self.v

        lmbda = E * v / ((1 + v) * (1 - 2 * v))

        if (self.dim if dim is None else dim) == 2 and self.plane_stress:
            lmbda = E * v / (1 - v**2)

        return lmbda

    def get_mu(self):
        """Shear coefficient"""

        E = self.E
        v = self.v

        mu = E / (2 * (1 + v))

        return mu

    def get_bulk(self):
        """Bulk modulus"""

        mu = self.get_mu()
        lmbda = self.get_lambda()

        bulk = lmbda + 2 * mu / self.dim

        return bulk

    def _get_material_c(self) -> _types.FloatArray:
        lmbda = self.get_lambda(3)
        mu = self.get_mu()
        return create_heterogeneous_array(
            [
                [lmbda + 2 * mu, lmbda, lmbda, 0, 0, 0],
                [lmbda, lmbda + 2 * mu, lmbda, 0, 0, 0],
                [lmbda, lmbda, lmbda + 2 * mu, 0, 0, 0],
                [0, 0, 0, 2 * mu, 0, 0],
                [0, 0, 0, 0, 2 * mu, 0],
                [0, 0, 0, 0, 0, 2 * mu],
            ]
        )

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        c2 = self.get_mu()
        c1 = self.get_lambda(3) + 2 / 3 * c2

        Ivect = np.array([1, 1, 1, 0, 0, 0])
        Isym = np.eye(6)

        E1 = 1 / 3 * tensor_prod(Ivect, Ivect)
        E2 = Isym - E1

        return self._compute_walpole([c1, c2], [3 * E1, 2 * E2])


# ----------------------------------------------
# Transversely isotropic
# ----------------------------------------------


class TransverselyIsotropic(_Elastic):
    """Transversely Isotropic Linearized Elastic material."""

    El: float = _params.PositiveParameter()
    """Longitudinal Young's modulus."""

    Et: float = _params.PositiveParameter()
    """Transverse Young's modulus."""

    Gl: float = _params.PositiveParameter()
    """Longitudinal shear modulus."""

    vl: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Longitudinal Poisson's ratio (-1<vl<0.5)."""

    vt: float = _params.IntervalooParameter(inf=-1, sup=1)
    """Transverse Poisson ratio (-1<vt<1)"""

    def __init__(
        self,
        dim: int,
        El: float,
        Et: float,
        Gl: float,
        vl: float,
        vt: float,
        axis_l: _types.Coords = (1, 0, 0),
        axis_t: _types.Coords = (0, 1, 0),
        plane_stress: bool = True,
        thickness: float = 1.0,
    ):
        """Creates an Transversely Isotropic Linearized Elastic material.\n
        More details Torquato 2002 13.3.2 (iii) http://link.springer.com/10.1007/978-1-4757-6355-3

        Parameters
        ----------
        dim : int
            Dimension of 2D or 3D simulation
        El : float
            Longitudinal Young's modulus
        Et : float
            Transverse Young's modulus (T, R) plane
        Gl : float
            Longitudinal shear modulus
        vl : float
            Longitudinal Poisson ratio
        vt : float
            Transverse Poisson ratio (T, R) plane
        axis_l : _types.Coords, optional
            Longitudinal axis, by default np.array([1,0,0])
        axis_t : _types.Coords, optional
            Transverse axis, by default np.array([0,1,0])
        plane_stress : bool, optional
            uses plane stress assumption, by default True
        thickness : float, optional
            thickness, by default 1.0
        """
        _Elastic.__init__(
            self,
            dim,
            thickness,
            plane_stress,
        )
        self.axis_l = as_coords(axis_l)
        self.axis_t = as_coords(axis_t)

        self.El = El
        self.Et = Et
        self.Gl = Gl
        self.vl = vl
        self.vt = vt

    @property
    def Gt(self) -> float | _types.FloatArray:
        """Transverse shear modulus."""

        Et = self.Et
        vt = self.vt

        Gt = Et / (2 * (1 + vt))

        return Gt

    @property
    def kt(self) -> float | _types.FloatArray:
        # Torquato 2002 13.3.2 (iii)
        El = self.El
        Et = self.Et
        vtt = self.vt
        vtl = self.vl
        kt = El * Et / ((2 * (1 - vtt) * El) - (4 * vtl**2 * Et))

        return kt

    axis_l: _types.FloatArray = _params.VectorParameter()
    """Longitudinal axis, (…, 3)."""

    axis_t: _types.FloatArray = _params.VectorParameter()
    """Transverse axis, (…, 3)."""

    def _get_axes(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        return self.axis_l, self.axis_t

    def _get_material_c(self) -> _types.FloatArray:
        # axes (l, t, r) = (1, 2, 3)
        El = self.El
        vl = self.vl
        Gl = self.Gl
        Gt = self.Gt
        kt = self.kt
        return create_heterogeneous_array(
            [
                [El + 4 * vl**2 * kt, 2 * kt * vl, 2 * kt * vl, 0, 0, 0],
                [2 * kt * vl, kt + Gt, kt - Gt, 0, 0, 0],
                [2 * kt * vl, kt - Gt, kt + Gt, 0, 0, 0],
                [0, 0, 0, 2 * Gt, 0, 0],
                [0, 0, 0, 0, 2 * Gl, 0],
                [0, 0, 0, 0, 0, 2 * Gl],
            ]
        )

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        El = self.El
        Gl = self.Gl
        vl = self.vl
        kt = self.kt
        Gt = self.Gt

        c1 = El + 4 * vl**2 * kt
        c2 = 2 * kt
        c3 = 2 * _kelvin_mandel.R2 * kt * vl
        c4 = 2 * Gt
        c5 = 2 * Gl

        n = self._get_unit_axes()[0]
        p = tensor_prod(n, n)
        q = np.eye(3) - p

        E1 = _kelvin_mandel.tensor_to_kelvin(tensor_prod(p, p))
        E2 = _kelvin_mandel.tensor_to_kelvin(1 / 2 * tensor_prod(q, q))
        E3 = _kelvin_mandel.tensor_to_kelvin(
            1 / _kelvin_mandel.R2 * (tensor_prod(p, q) + tensor_prod(q, p))
        )
        E4 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prod(q, q, True) - 1 / 2 * tensor_prod(q, q)
        )
        E5 = np.eye(6) - E1 - E2 - E4

        return self._compute_walpole([c1, c2, c3, c4, c5], [E1, E2, E3, E4, E5])


# ----------------------------------------------
# Orthotropic
# ----------------------------------------------


class Orthotropic(_Elastic):
    """Orthotropic Linearized Elastic material."""

    E1: float = _params.PositiveParameter()
    """Young's modulus along axis_1."""

    E2: float = _params.PositiveParameter()
    """Young's modulus along axis_2."""

    E3: float = _params.PositiveParameter()
    """Young's modulus along axis_3."""

    G23: float = _params.PositiveParameter()
    """Shear modulus in the 2-3 plane."""

    G13: float = _params.PositiveParameter()
    """Shear modulus in the 1-3 plane."""

    G12: float = _params.PositiveParameter()
    """Shear modulus in the 1-2 plane."""

    v23: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_2."""

    v13: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_1."""

    v12: float = _params.IntervalooParameter(inf=-1, sup=0.5)
    """Poisson's ratio for transverse strain along the axis_2 when stressed along the axis_1."""

    def __init__(
        self,
        dim: int,
        E1: float,
        E2: float,
        E3: float,
        G23: float,
        G13: float,
        G12: float,
        v23: float,
        v13: float,
        v12: float,
        axis_1: _types.Coords = (1, 0, 0),
        axis_2: _types.Coords = (0, 1, 0),
        plane_stress: bool = True,
        thickness: float = 1.0,
    ):
        """Creates Orthotropic Linearized Elastic material.\n
        More details https://www.lusas.com/user_area/faqs/orthotropic.html#:~:text=The%20inverse%20of%20the%20compliance,of%20both%20matrices%20are%20positive

        Parameters
        ----------
        dim : int
            Dimension of 2D or 3D simulation
        E1 : float
            Young's modulus along axis_1.
        E2 : float
            Young's modulus along axis_2.
        E3 : float
            Young's modulus along axis_3.
        G23 : float
            Shear modulus in the 2-3 plane.
        G13 : float
            Shear modulus in the 1-3 plane.
        G12 : float
            Shear modulus in the 1-2 plane.
        v23 : float
            Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_2.
        v13 : float
            Poisson's ratio for transverse strain along the axis_3 when stressed along the axis_1.
        v12 : float
            Poisson's ratio for transverse strain along the axis_2 when stressed along the axis_1.
        axis_1 : _types.Coords, optional
            Axis 1, by default np.array([1,0,0])
        axis_2 : _types.Coords, optional
            Axis 2, by default np.array([0,1,0])
        plane_stress : bool, optional
            uses plane stress assumption, by default True
        thickness : float, optional
            thickness, by default 1.0
        """
        _Elastic.__init__(
            self,
            dim,
            thickness,
            plane_stress,
        )
        self.axis_1 = as_coords(axis_1)
        self.axis_2 = as_coords(axis_2)

        self.E1 = E1
        self.E2 = E2
        self.E3 = E3
        self.G23 = G23
        self.G13 = G13
        self.G12 = G12
        self.v23 = v23
        self.v13 = v13
        self.v12 = v12

    axis_1: _types.FloatArray = _params.VectorParameter()
    """Axis 1, (…, 3)."""

    axis_2: _types.FloatArray = _params.VectorParameter()
    """Axis 2, (…, 3)."""

    def _get_axes(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        return self.axis_1, self.axis_2

    def _get_material_c(self) -> _types.FloatArray:
        E1, E2, E3, v23, v13, v12 = (
            self.E1,
            self.E2,
            self.E3,
            self.v23,
            self.v13,
            self.v12,
        )

        bounds = {
            "|v23| < sqrt(E2 / E3)": np.abs(v23) < np.sqrt(E2 / E3),
            "|v13| < sqrt(E1 / E3)": np.abs(v13) < np.sqrt(E1 / E3),
            "|v12| < sqrt(E1 / E2)": np.abs(v12) < np.sqrt(E1 / E2),
        }
        for bound, holds in bounds.items():
            if not np.all(holds):
                raise ValueError(f"Orthotropic moduli must satisfy {bound}.")

        d = (
            -E1 * E2
            + E1 * E3 * v23**2
            + E2**2 * v12**2
            + 2 * E2 * E3 * v12 * v13 * v23
            + E2 * E3 * v13**2
        )
        c11 = E1**2 * (-E2 + E3 * v23**2) / d
        c22 = E2**2 * (-E1 + E3 * v13**2) / d
        c33 = E2 * E3 * (-E1 + E2 * v12**2) / d
        c23 = -E2 * E3 * (E1 * v23 + E2 * v12 * v13) / d
        c13 = -E1 * E2 * E3 * (v12 * v23 + v13) / d
        c12 = -E1 * E2 * (E2 * v12 + E3 * v13 * v23) / d

        # axes (1, 2, 3)
        return create_heterogeneous_array(
            [
                [c11, c12, c13, 0, 0, 0],
                [c12, c22, c23, 0, 0, 0],
                [c13, c23, c33, 0, 0, 0],
                [0, 0, 0, 2 * self.G23, 0, 0],
                [0, 0, 0, 0, 2 * self.G13, 0],
                [0, 0, 0, 0, 0, 2 * self.G12],
            ]
        )

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        # see section 3.6: https://doi.org/10.1007/s10659-012-9396-z

        a, b, c = self._get_unit_axes()

        def tensor_prods(v1, v2, v3, v4):
            return tensor_prod(tensor_prod(v1, v2), tensor_prod(v3, v4))

        def vec_sym_tensor_prod(v1, v2):
            # (ai bj + bi aj)(ak bl + bk al) / 2
            p = tensor_prod(v1, v2) + tensor_prod(v2, v1)
            return tensor_prod(p, p) / 2

        E11 = _kelvin_mandel.tensor_to_kelvin(tensor_prods(a, a, a, a))
        E22 = _kelvin_mandel.tensor_to_kelvin(tensor_prods(b, b, b, b))
        E33 = _kelvin_mandel.tensor_to_kelvin(tensor_prods(c, c, c, c))

        E44 = _kelvin_mandel.tensor_to_kelvin(vec_sym_tensor_prod(b, c))  # 23
        E55 = _kelvin_mandel.tensor_to_kelvin(vec_sym_tensor_prod(a, c))  # 13
        E66 = _kelvin_mandel.tensor_to_kelvin(vec_sym_tensor_prod(a, b))  # 12

        E23 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prods(b, b, c, c) + tensor_prods(c, c, b, b)
        )
        E13 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prods(a, a, c, c) + tensor_prods(c, c, a, a)
        )
        E12 = _kelvin_mandel.tensor_to_kelvin(
            tensor_prods(a, a, b, b) + tensor_prods(b, b, a, a)
        )

        C = self._get_material_c()
        ij = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (1, 2), (0, 2), (0, 1)]
        ci = [C[..., i, j] for i, j in ij]
        Ei = [E11, E22, E33, E44, E55, E66, E23, E13, E12]
        return self._compute_walpole(ci, Ei)


# ----------------------------------------------
# Anisotropic
# ----------------------------------------------


class Anisotropic(_Elastic):
    """Anisotropic Linearized Elastic material, its C given in the global frame."""

    def __str__(self) -> str:
        text = super().__str__()
        text += f"\nC = {_format_parameter(self.C)}"
        return text

    def __init__(
        self,
        dim: int,
        C: _types.FloatArray,
        use_voigt_notation: bool,
        thickness=1.0,
    ):
        """Creates an Anisotropic Linearized Elastic material.

        Parameters
        ----------
        dim : int
            dimension
        C : _types.FloatArray
            stiffness in the global frame, (…, 6, 6), or (…, 3, 3) in 2D only; rotate it first with ``get_pmat``/``apply_pmat``
        use_voigt_notation : bool
            C is in Voigt notation, else Kelvin–Mandel
        thickness: float, optional
            material thickness, by default 1.0
        """
        # plane strain; a (6, 6) C may switch to plane stress afterwards
        _Elastic.__init__(self, dim, thickness, False)
        self.set_c(C, use_voigt_notation)

    def set_c(self, C: _types.FloatArray, use_voigt_notation=True):
        """Sets the stiffness C in the global frame, in Voigt or Kelvin–Mandel notation."""
        C = np.asarray(C, dtype=float)
        if C.shape[-2:] not in ((3, 3), (6, 6)) or C.ndim > 4:
            raise ValueError(
                "C must be a (3, 3) or (6, 6), (ne, …) or (ne, nq, …) matrix."
            )
        if np.abs(C - np.swapaxes(C, -2, -1)).max() > 1e-12 * np.abs(C).max():
            raise ValueError("C must be symmetric.")
        self.__C = _kelvin_mandel.from_voigt(C) if use_voigt_notation else C.copy()
        self.request_update()

    def _get_material_c(self) -> _types.FloatArray:
        return self.__C

    def compute_walpole_decomposition(
        self,
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        raise NotImplementedError(
            "A general anisotropic C has no Walpole decomposition."
        )
