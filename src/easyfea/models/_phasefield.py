# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from enum import Enum
from functools import lru_cache, partialmethod
from typing import TYPE_CHECKING

# utilities
import numpy as np

from ..utilities import Tic

# fem
if TYPE_CHECKING:
    from ..fem import Kinematics
from ..fem import det, FeArray, norm, tensor_prod, trace
from ..fem._kelvin_mandel import (
    IDX,
    INDEX,
    expand_vector,
    vector_to_matrix,
    matrix_to_vector,
)
from ..utilities import _params, _types

# others
from ._utils import (
    _IModel,
)

# ----------------------------------------------
# Elasticity
# ----------------------------------------------
from .elastic._laws import Isotropic, _Elastic

# ----------------------------------------------
# Phase field
# ----------------------------------------------


class PhaseField(_IModel):
    """PhaseField class."""

    class ReguType(str, Enum):
        """Regularization Models."""

        AT1 = "AT1"
        AT2 = "AT2"

        def __str__(self) -> str:
            return self.name

    @staticmethod
    def get_regularizations() -> list[ReguType]:
        """Returns regularizations available"""
        return list(PhaseField.ReguType)

    class SplitType(str, Enum):
        """Split Models."""

        # Isotropic
        BOURDIN = "BOURDIN"  # [Bourdin 2000] DOI : 10.1016/S0022-5096(99)00028-9
        AMOR = "AMOR"  # [Amor 2009] DOI : 10.1016/j.jmps.2009.04.011
        MIEHE = "MIEHE"  # [Miehe 2010] DOI : 10.1016/j.cma.2010.04.011

        # Anisotropic
        HE = "HE"  # [He Shao 2019] DOI : 10.1115/1.4042217
        STRESS = "STRESS"  # Miehe in stress
        ZHANG = "ZHANG"  # [Zhang 2020] DOI : 10.1016/j.cma.2019.112643

        # spectral decomposition in strain
        ANISOT_STRAIN = "ANISOT_STRAIN"
        ANISOT_STRAIN_PM = "ANISOT_STRAIN_PM"
        ANISOT_STRAIN_MP = "ANISOT_STRAIN_MP"
        ANISOT_STRAIN_NO_CROSS = "ANISOT_STRAIN_NO_CROSS"

        # spectral decomposition in stress
        ANISOT_STRESS = "ANISOT_STRESS"
        ANISOT_STRESS_PM = "ANISOT_STRESS_PM"
        ANISOT_STRESS_MP = "ANISOT_STRESS_MP"
        ANISOT_STRESS_NO_CROSS = "ANISOT_STRESS_NO_CROSS"

        def __str__(self) -> str:
            return self.value

    @staticmethod
    def get_splits() -> list[SplitType]:
        """Returns splits available"""
        return list(PhaseField.SplitType)

    __SPLITS_ISOT = [SplitType.AMOR, SplitType.MIEHE, SplitType.STRESS]

    class SolverType(str, Enum):
        """Solver used to manage crack irreversibility."""

        HISTORY = "HISTORY"
        HISTORY_DAMAGE = "HISTORY_DAMAGE"
        BOUND_CONSTRAIN = "BOUND_CONSTRAIN"

        def __str__(self) -> str:
            return self.value

    @staticmethod
    def get_solvers() -> list[SolverType]:
        """Returns available solvers used to manage crack irreversibility"""
        return list(PhaseField.SolverType)

    def __check_split(self, value):
        splits = self.get_splits()
        assert value in splits, f"Must be included in {splits}"
        if not isinstance(self.material, Isotropic):
            # check that if the material is not a isotropic material you cant pick a isotoprpic split
            error = f"The split {value} are only implemented for ElasIsot material"
            assert value not in PhaseField.__SPLITS_ISOT, error

    split: SplitType = _params.InstanceParameter([partialmethod(__check_split)])
    """split used to decompose the elastic energy density"""

    regularization: ReguType = _params.ParameterInValues(list(ReguType))
    """crack regularization model"""

    Gc: float = _params.PositiveParameter()
    """critical energy release rate"""

    l0: float = _params.PositiveScalarParameter()
    """half crack width"""

    solver: SolverType = _params.ParameterInValues(list(SolverType))
    """solver used to manage crack irreversibility"""

    def __check_a(self, array: np.ndarray):
        dim = self.dim
        shape = (dim, dim)
        error = f"Must be an array of dimension {shape}"
        assert isinstance(array, np.ndarray)
        assert array.shape[-2:] == shape, error

    A = _params.InstanceParameter([partialmethod(__check_a)])
    """matrix characterizing the weak anisotropy in the crack surface density function"""

    def __init__(
        self,
        material: _Elastic,
        split: SplitType,
        regularization: ReguType,
        Gc: float | _types.FloatArray,
        l0: float,
        solver=SolverType.HISTORY,
        A: _types.FloatArray | None = None,
    ):
        """Creates a phase-field model.

        Parameters
        ----------
        material : _Elas
            Elastic material (ElasIsot, ElasIsotTrans, ElasAnisot)
        split : SplitType
            split used to decompose the elastic energy density (see PhaseField_Model.get_splits())
        regularization : RegularizationType
            AT1 or AT2 crack regularization model
        Gc : float | np.ndarray
            critical energy release rate in J.m^-2
        l0 : float | np.ndarray
            half crack width
        solver : SolverType, optional
            solver used to manage crack irreversibility, by default HISTORY (see SolverType)
        A : _types.FloatArray, optional
            matrix characterizing the weak anisotropy in the crack surface density function.
        """

        assert isinstance(material, _Elastic), (
            "Must be a displacement model (ElasIsot, ElasIsotTrans, ElasAnisot)"
        )
        # Material object cannot be changed by another _Elas object
        self.__material = material

        self.split = split

        self.regularization = regularization

        self.Gc = Gc

        self.l0 = l0

        self.solver = solver

        if A is None:
            A = np.eye(self.dim)
        self.A = A  # type: ignore

    @property
    def dim(self) -> int:
        return self.__material.dim

    @property
    def thickness(self) -> float:
        return self.__material.thickness

    def __str__(self) -> str:
        return f"{self.__material}\n\n{super().__str__()}"

    @staticmethod
    @lru_cache(maxsize=2)
    def __build_ixi(dim: int) -> np.ndarray:
        """Build the Kelvin-Mandel identity tensor IxI for the given dimension.

        Result is cached — dim is either 2 or 3, so at most 2 entries are stored.
        Do NOT modify the returned array in-place.
        """
        if dim == 2:
            Id = np.array([1.0, 1.0, 0.0]).reshape((3, 1))
        else:
            Id = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).reshape((6, 1))
        return Id @ Id.T

    @property
    def is_heterogeneous(self) -> bool:
        return isinstance(self.Gc, np.ndarray)

    @property
    def k(self) -> float | _types.FloatArray:
        """get diffusion therm"""

        Gc = self.Gc
        l0 = self.l0

        # J/m
        if self.regularization == self.ReguType.AT1:
            k = 3 / 4 * Gc * l0
        elif self.regularization == self.ReguType.AT2:
            k = Gc * l0
        else:
            raise TypeError("regu error")

        return k

    def get_reaction(self, psip_e_q: _types.FloatArray) -> FeArray.FeArrayALike:
        """Returns reaction therm"""

        Gc = FeArray.broadcast_coef(self.Gc, *psip_e_q.shape[:2])
        l0 = self.l0

        # J/m3
        if self.regularization == self.ReguType.AT1:
            r = 2 * psip_e_q
        elif self.regularization == self.ReguType.AT2:
            r = 2 * psip_e_q + (Gc / l0)
        else:
            raise TypeError("regu error")

        return r

    def get_source(self, psip_e_q: _types.FloatArray) -> FeArray.FeArrayALike:
        """Returns source therm"""

        Gc = FeArray.broadcast_coef(self.Gc, *psip_e_q.shape[:2])
        l0 = self.l0

        # J/m3
        if self.regularization == self.ReguType.AT1:
            f = 2 * psip_e_q - ((3 * Gc) / (8 * l0))
            abs_f = np.abs(f)
            f = (f + abs_f) / 2
        elif self.regularization == self.ReguType.AT2:
            f = 2 * psip_e_q
        else:
            raise TypeError("regu error")

        return f

    def get_degradation(
        self,
        kinematics: "Kinematics",
        d_n: _types.FloatArray,
        k_res=1e-12,
    ) -> FeArray.FeArrayALike:
        """Returns degradation function"""

        group_elem = kinematics.group_elem
        matrix_type = kinematics.matrix_type

        d_e_q = group_elem.interpolate_at_quadrature_points(d_n, matrix_type)

        if self.regularization in self.get_regularizations():
            g_e_q: _types.FloatArray = (1 - d_e_q) ** 2 + k_res
        else:
            raise Exception("Not implemented.")

        assert group_elem.num_elements == g_e_q.shape[0]
        assert (
            group_elem.get_quadrature(matrix_type).num_quadrature_points
            == g_e_q.shape[1]
        )

        return g_e_q

    @property
    def material(self) -> _Elastic:
        """elastic material"""
        return self.__material

    @property
    def c_w(self):
        """scaling parameter for accurate dissipation of crack energy"""
        if self.regularization == self.ReguType.AT1:
            c_w = 8 / 3
        elif self.regularization == self.ReguType.AT2:
            c_w = 2
        else:
            raise TypeError("regu error")
        return c_w

    def compute_psi(self, kinematics: "Kinematics") -> tuple[FeArray, FeArray]:
        """Undegraded elastic energy densities ``(ψ⁺, ψ⁻)`` with ``ψ± = 1/2 σ± : ε``, shape (ne, nq)."""

        epsilon_e_q = kinematics.compute_epsilon()

        sigmap_e_q, sigmam_e_q = self._split_sigma(kinematics)

        tic = Tic()

        psip_e_q = 0.5 * epsilon_e_q @ sigmap_e_q
        psim_e_q = 0.5 * epsilon_e_q @ sigmam_e_q

        tic.tac("Matrix", "psip_e_q and psim_e_q", False)

        return psip_e_q, psim_e_q

    def compute_sigma(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Damaged stress ``σ = g(d)·σ⁺ + σ⁻`` for the nodal damage `d`, shape (ne, nq, 3 or 6)."""
        sigmap_e_q, sigmam_e_q = self._split_sigma(kinematics)
        g_e_q = self.get_degradation(kinematics, d)
        return g_e_q * sigmap_e_q + sigmam_e_q

    def compute_c(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Damaged stiffness ``c = g(d)·cP + cM`` for the nodal damage `d`, shape (ne, nq, 3 or 6, 3 or 6)."""
        cP_e_q, cM_e_q = self._split_c(kinematics)
        g_e_q = self.get_degradation(kinematics, d)
        return g_e_q * cP_e_q + cM_e_q

    @property
    def __z_is_symmetry_axis(self) -> bool:
        """z is normal to a symmetry plane of C3: in-plane ε and εzz never shear the thickness."""
        C3 = self.__material._get_stiffness_3d()
        shears = [INDEX["yz"], INDEX["xz"]]
        coupling = C3[..., shears, :][..., [*IDX[2], INDEX["zz"]]]
        return bool(np.all(np.abs(coupling) <= 1e-12 * np.abs(C3).max()))

    @property
    def has_sigma3d(self) -> bool:
        """σzz is defined: plane strain only for Bourdin, Miehe, Zhang (z a symmetry axis) and Stress (ν ≥ 0)."""
        material = self.__material
        if self.dim == 3 or material.plane_stress:
            return True
        if not material.has_sigma3d:
            return False
        if self.split == self.SplitType.ZHANG:
            return self.__z_is_symmetry_axis
        if self.split == self.SplitType.STRESS and isinstance(material, Isotropic):
            return bool(np.all(np.asarray(material.v) >= 0))
        return self.split in [self.SplitType.BOURDIN, self.SplitType.MIEHE]

    @property
    def has_epsilon3d(self) -> bool:
        """εzz is defined: plane stress only for Bourdin and Zhang (z a symmetry axis)."""
        if self.dim == 3 or not self.__material.plane_stress:
            return True
        if self.split == self.SplitType.ZHANG:
            return self.__z_is_symmetry_axis
        return self.split == self.SplitType.BOURDIN

    def compute_sigma_3d(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray:
        """Damaged stress (ne, nq, 6) in Kelvin-Mandel form, in-plane ``compute_sigma``; ``ValueError`` unless ``has_sigma3d``."""
        if not self.has_sigma3d:
            raise ValueError(f"The {self.split} split has no σzz under plane strain.")
        material = self.__material
        if self.dim == 3 or material.plane_stress:
            return expand_vector(self.compute_sigma(kinematics, d), self.dim)

        g_e_q = self.get_degradation(kinematics, d)
        if self.split == self.SplitType.BOURDIN:
            return g_e_q * material.compute_sigma_3d(kinematics)

        sigma_e_q = self.compute_sigma(kinematics, d)
        ne, nq, num_strains = sigma_e_q.shape

        def degrade(x):
            return g_e_q * np.maximum(x, 0) + np.minimum(x, 0)

        if self.split == self.SplitType.ZHANG:
            sigma_zz = degrade(material.compute_sigma_3d(kinematics)[..., INDEX["zz"]])
        else:
            assert isinstance(material, Isotropic)
            lamb = FeArray.broadcast_coef(material.get_lambda(), ne, nq)
            if self.split == self.SplitType.MIEHE:
                epsilon_e_q = kinematics.compute_epsilon()
                sigma_zz = lamb * degrade(epsilon_e_q[..., 0] + epsilon_e_q[..., 1])
            else:  # Stress: g·ε⁺ + ε⁻, whose zz is 0 for ν ≥ 0
                S_e_q = FeArray.broadcast(
                    material.S, ne, nq, tensor_shape=(num_strains, num_strains)
                )
                epsilon_e_q = S_e_q @ sigma_e_q
                sigma_zz = lamb * (epsilon_e_q[..., 0] + epsilon_e_q[..., 1])

        sigma6_e_q = expand_vector(sigma_e_q, self.dim)
        sigma6_e_q[..., INDEX["zz"]] = sigma_zz
        return sigma6_e_q

    def compute_epsilon_3d(self, kinematics: "Kinematics") -> FeArray:
        """Strain (ne, nq, 6) in Kelvin-Mandel form; plane stress εzz elastic, independent of damage; ``ValueError`` unless ``has_epsilon3d``."""
        if not self.has_epsilon3d:
            raise ValueError(f"The {self.split} split has no εzz under plane stress.")
        if self.dim == 2 and self.__material.plane_stress:
            return self.__material.compute_epsilon_3d(kinematics)
        return kinematics.compute_epsilon_3d()

    def _split_sigma(
        self, kinematics: "Kinematics"
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Undegraded stresses ``(σ⁺, σ⁻) = (cP : ε, cM : ε)``, shape (ne, nq, 3 or 6)."""

        epsilon_e_q = kinematics.compute_epsilon()

        cP_e_q, cM_e_q = self._split_c(kinematics)

        tic = Tic()

        sigmap_e_q = cP_e_q @ epsilon_e_q
        sigmam_e_q = cM_e_q @ epsilon_e_q

        tic.tac("Matrix", "SigmaP_e_q and SigmaM_e_q", False)

        return sigmap_e_q, sigmam_e_q

    def _split_c(
        self, kinematics: "Kinematics", verif=False
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Undegraded split stiffnesses ``(cP, cM)``, shape (ne, nq, 3 or 6, 3 or 6)."""

        S = self.SplitType

        def strain():
            return self.__split_strain(kinematics, verif=verif)

        def stress():
            return self.__split_stress(kinematics, verif=verif)

        splits = {
            S.BOURDIN: lambda: self.__split_bourdin(kinematics),
            S.AMOR: lambda: self.__split_amor(kinematics),
            S.HE: lambda: self.__split_he(kinematics, verif=verif),
            S.MIEHE: strain,
            S.ANISOT_STRAIN: strain,
            S.ANISOT_STRAIN_PM: strain,
            S.ANISOT_STRAIN_MP: strain,
            S.ANISOT_STRAIN_NO_CROSS: strain,
            S.STRESS: stress,
            S.ZHANG: stress,
            S.ANISOT_STRESS: stress,
            S.ANISOT_STRESS_PM: stress,
            S.ANISOT_STRESS_MP: stress,
            S.ANISOT_STRESS_NO_CROSS: stress,
        }
        return splits[self.split]()

    def __split_bourdin(self, kinematics: "Kinematics"):
        """[Bourdin 2000] DOI : 10.1016/S0022-5096(99)00028-9"""

        tic = Tic()

        num_strains = 3 if self.__material.dim == 2 else 6
        C_e_q = FeArray.broadcast(
            self.__material.C,
            *kinematics._get_dims()[:2],
            tensor_shape=(num_strains, num_strains),
        )

        cP_e_q = C_e_q
        cM_e_q = np.zeros_like(cP_e_q)

        tic.tac("Split", "cP_e_q and cM_e_q", False)

        return cP_e_q, cM_e_q

    def __split_amor(self, kinematics: "Kinematics"):
        """[Amor 2009] DOI : 10.1016/j.jmps.2009.04.011"""

        material = self.__material
        assert isinstance(material, Isotropic), (
            "Implemented only for ElasIsot material."
        )

        epsilon_e_q = kinematics.compute_epsilon()

        tic = Tic()

        rp_e_q, rm_e_q = self.__compute_rp_rm(epsilon_e_q)

        dim = material.dim

        IxI = self.__build_ixi(dim)

        mu = material.get_mu()
        bulk = material.get_bulk()

        if material.is_heterogeneous:
            ne, nq = epsilon_e_q.shape[:2]
            mu = FeArray.broadcast_coef(mu, ne, nq)
            bulk = FeArray.broadcast_coef(bulk, ne, nq)

        cP_e_q = bulk * (rp_e_q * IxI) + 2 * mu * (np.eye(IxI.shape[0]) - 1 / dim * IxI)
        cM_e_q = bulk * (rm_e_q * IxI)

        tic.tac("Split", "cP_e_q and cM_e_q", False)

        return cP_e_q, cM_e_q

    def __compute_rp_rm(self, vector_e_q: FeArray.FeArrayALike):
        """Returns Rp_e_q, Rm_e_q"""

        dim = self.__material.dim

        trace = vector_e_q[:, :, 0] + vector_e_q[:, :, 1]

        if dim == 3:
            trace += vector_e_q[:, :, 2]

        if not isinstance(trace, FeArray):
            trace = FeArray.asfearray(trace)

        Rp_e_q = (1 + np.sign(trace)) / 2
        Rm_e_q = (1 + np.sign(-trace)) / 2

        return Rp_e_q, Rm_e_q

    def __split_strain(
        self, kinematics: "Kinematics", verif=False
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Computes the stifness matrices for strain based splits."""

        material = self.__material
        dim = material.dim

        epsilon_e_q = kinematics.compute_epsilon()
        projP_e_q, projM_e_q = self.__compute_spectral_decomposition(epsilon_e_q, verif)

        tic = Tic()

        if self.split == self.SplitType.MIEHE:
            # [Miehe 2010] DOI : 10.1016/j.cma.2010.04.011

            assert isinstance(material, Isotropic), (
                "Implemented only for ElasIsot material"
            )

            # Compute rp and rm
            rp_e_q, rm_e_q = self.__compute_rp_rm(epsilon_e_q)

            IxI = self.__build_ixi(dim)

            # Compute stifness matrices
            mu = material.get_mu()
            lamb = material.get_lambda()

            if material.is_heterogeneous:
                ne, nq = epsilon_e_q.shape[:2]
                mu = FeArray.broadcast_coef(mu, ne, nq)
                lamb = FeArray.broadcast_coef(lamb, ne, nq)

            cP_e_q = lamb * (rp_e_q * IxI) + 2 * mu * projP_e_q
            cM_e_q = lamb * (rm_e_q * IxI) + 2 * mu * projM_e_q

        else:
            ne, nq, num_strains = epsilon_e_q.shape
            C_e_q = FeArray.broadcast(
                material.C, ne, nq, tensor_shape=(num_strains, num_strains)
            )

            projPTC = projP_e_q.T @ C_e_q
            projMTc = projM_e_q.T @ C_e_q

            Cpp = projPTC @ projP_e_q
            Cpm = projPTC @ projM_e_q
            Cmm = projMTc @ projM_e_q
            Cmp = projMTc @ projP_e_q

            if self.split == self.SplitType.ANISOT_STRAIN:
                cP_e_q = Cpp + Cpm + Cmp
                cM_e_q = Cmm

            elif self.split == self.SplitType.ANISOT_STRAIN_PM:
                cP_e_q = Cpp + Cpm
                cM_e_q = Cmm + Cmp

            elif self.split == self.SplitType.ANISOT_STRAIN_MP:
                cP_e_q = Cpp + Cmp
                cM_e_q = Cmm + Cpm

            elif self.split == self.SplitType.ANISOT_STRAIN_NO_CROSS:
                cP_e_q = Cpp
                cM_e_q = Cmm + Cpm + Cmp

        tic.tac("Split", "cP_e_q and cM_e_q", False)

        return cP_e_q, cM_e_q  # type: ignore

    def __split_stress(self, kinematics: "Kinematics", verif=False):
        """Computes the stifness matrices for stress based splits."""

        # Recover stresses
        material = self.__material

        epsilon_e_q = kinematics.compute_epsilon()
        ne, nq, num_strains = epsilon_e_q.shape

        C_e_q = FeArray.broadcast(
            material.C, ne, nq, tensor_shape=(num_strains, num_strains)
        )

        sigma_e_q = C_e_q @ epsilon_e_q

        # Compute projectors such that SigmaP = Pp : Sigma and SigmaM = Pm : Sigma
        projP_e_q, projM_e_q = self.__compute_spectral_decomposition(sigma_e_q, verif)

        tic = Tic()

        if self.split == self.SplitType.STRESS:
            assert isinstance(material, Isotropic)

            E = material.E
            v = material.v
            mu = material.get_mu()

            if material.is_heterogeneous:
                E = FeArray.broadcast_coef(E, ne, nq)
                v = FeArray.broadcast_coef(v, ne, nq)
                mu = FeArray.broadcast_coef(mu, ne, nq)

            dim = self.dim

            # Compute rp and rm
            rp_e_q, rm_e_q = self.__compute_rp_rm(sigma_e_q)

            IxI = self.__build_ixi(dim)

            if dim == 2:
                if material.plane_stress:
                    sP_e_q = ((1 + v) / E * projP_e_q) - (v / E * rp_e_q * IxI)
                    sM_e_q = ((1 + v) / E * projM_e_q) - (v / E * rm_e_q * IxI)
                else:
                    sP_e_q = ((1 + v) / E * projP_e_q) - (
                        v * (1 + v) / E * rp_e_q * IxI
                    )
                    sM_e_q = ((1 + v) / E * projM_e_q) - (
                        v * (1 + v) / E * rm_e_q * IxI
                    )

            elif dim == 3:
                sP_e_q = (1 / (2 * mu) * projP_e_q) - (v / E * rp_e_q * IxI)
                sM_e_q = (1 / (2 * mu) * projM_e_q) - (v / E * rm_e_q * IxI)
            else:
                raise TypeError("dim error")

            cP_e_q = C_e_q.T @ sP_e_q @ C_e_q
            cM_e_q = C_e_q.T @ sM_e_q @ C_e_q

        else:
            Cp_e_q = projP_e_q @ C_e_q
            Cm_e_q = projM_e_q @ C_e_q

            if self.split == self.SplitType.ZHANG:
                # [Zhang 2020] DOI : 10.1016/j.cma.2019.112643
                cP_e_q = Cp_e_q
                cM_e_q = Cm_e_q

            else:
                # Compute Cp and Cm
                S = material.S

                S_e_q = FeArray.broadcast(
                    S, ne, nq, tensor_shape=(num_strains, num_strains)
                )

                ps = Cp_e_q.T @ S_e_q
                ms = Cm_e_q.T @ S_e_q

                Cpp = ps @ Cp_e_q
                Cpm = ps @ Cm_e_q
                Cmm = ms @ Cm_e_q
                Cmp = ms @ Cp_e_q

                if self.split == self.SplitType.ANISOT_STRESS:
                    cP_e_q = Cpp + Cpm + Cmp
                    cM_e_q = Cmm

                elif self.split == self.SplitType.ANISOT_STRESS_PM:
                    cP_e_q = Cpp + Cpm
                    cM_e_q = Cmm + Cmp

                elif self.split == self.SplitType.ANISOT_STRESS_MP:
                    cP_e_q = Cpp + Cmp
                    cM_e_q = Cmm + Cpm

                elif self.split == self.SplitType.ANISOT_STRESS_NO_CROSS:
                    cP_e_q = Cpp
                    cM_e_q = Cmm + Cpm + Cmp

                else:
                    raise Exception("Unknown split.")

        tic.tac("Split", "cP_e_q and cM_e_q", False)

        return cP_e_q, cM_e_q  # type: ignore

    def __split_he(self, kinematics: "Kinematics", verif=False):
        """[He Shao 2019] DOI : 10.1115/1.4042217"""

        material = self.__material

        epsilon_e_q = kinematics.compute_epsilon()

        tic = Tic()
        sqrtC, inv_sqrtC = material.get_sqrt_stiffness_compliance()
        # inv(sqrtC) = sqrtS
        tic.tac("Split", "sqrt C and S", False)

        ne, nq, num_strains = epsilon_e_q.shape
        C = FeArray.broadcast(
            material.C, ne, nq, tensor_shape=(num_strains, num_strains)
        )
        sqrtC = FeArray.broadcast(
            sqrtC, ne, nq, tensor_shape=(num_strains, num_strains)
        )
        inv_sqrtC = FeArray.broadcast(
            inv_sqrtC, ne, nq, tensor_shape=(num_strains, num_strains)
        )

        if verif:
            # check that C^1/2 * C^1/2 = C
            diff_C = sqrtC @ sqrtC - C
            test_C = norm(diff_C, axis=(-2, -1)) / norm(C, axis=(-2, -1))
            assert np.max(test_C) < 1e-12

        # compute new "strain" field
        epsilont_e_q = sqrtC @ epsilon_e_q

        # Compute projectors
        projPt_e_q, projMt_e_q = self.__compute_spectral_decomposition(
            epsilont_e_q, verif
        )

        tic = Tic()

        projP_e_q = inv_sqrtC @ projPt_e_q @ sqrtC
        projM_e_q = inv_sqrtC @ projMt_e_q @ sqrtC

        tic.tac("Split", "proj Tild to proj", False)

        cP_e_q = C @ projP_e_q
        cM_e_q = C @ projM_e_q

        tic.tac("Split", "cP_e_q and cM_e_q", False)

        if verif:
            vector_e_q = epsilon_e_q.copy()

            vectorP = projP_e_q @ vector_e_q
            vectorM = projM_e_q @ vector_e_q

            # Check orthogonality E+:C:E-
            mat = C.copy()
            ortho_vP_vM = np.abs(vectorP @ mat @ vectorM)
            ortho_vM_vP = np.abs(vectorM @ mat @ vectorP)
            ortho_v_v = np.abs(vector_e_q @ mat @ vector_e_q)
            if np.min(ortho_v_v) > 0:
                verif_ortho_eps_pm = np.max(ortho_vP_vM / ortho_v_v)
                assert verif_ortho_eps_pm < 1e-12
                verif_ortho_eps_mp = np.max(ortho_vM_vP / ortho_v_v)
                assert verif_ortho_eps_mp < 1e-12
            # Et+:Et- = 0 already checked in spectral decomposition

            # Check that vector_e_q = vectorP_e_q + vectorM_e_q
            diff_vect = vector_e_q - (vectorP + vectorM)
            error = f"max(diff_vect) = {np.max(diff_vect):.3f}"
            assert np.all(np.isclose(vector_e_q, vectorP + vectorM, 1e-12)), error

        return cP_e_q, cM_e_q

    def _compute_eigen_values_vectors_projectors(
        self, vector_e_q: FeArray.FeArrayALike, verif=False
    ) -> tuple[
        FeArray.FeArrayALike, list[FeArray.FeArrayALike], list[FeArray.FeArrayALike]
    ]:
        """Computes the eigen values and eigen projectors of a second-order tensor (as a vector)."""

        material = self.__material
        dim = material.dim

        ne, nq = vector_e_q.shape[:2]

        tic = Tic()

        # Initialize the second-order tensor [e,q,dim,dim]
        matrix_e_q = vector_to_matrix(vector_e_q)

        tic.tac("Split", "vector_e_q -> matrix_e_q", False)

        I_e_q = np.zeros_like(matrix_e_q)
        for d in range(dim):
            I_e_q[..., d, d] = 1

        def normalize_matrix(M):
            return M / norm(M, axis=(-2, -1))

        if dim == 2:
            # invariants of the strain tensor [e,q]
            det_e_q = det(matrix_e_q)

            tr_e_q = trace(matrix_e_q)

            # Eigenvalue calculations [e,q]
            delta = tr_e_q**2 - (4 * det_e_q)

            eigs_e_q = FeArray.zeros(ne, nq, 2)
            eigs_e_q[:, :, 0] = (tr_e_q - np.sqrt(delta)) / 2
            eigs_e_q[:, :, 1] = (tr_e_q + np.sqrt(delta)) / 2

            tic.tac("Split", "Eigenvalues", False)

            # m1 = (matrice_e_q - v2*I)/(v1-v2)
            v1_m_v2 = eigs_e_q[:, :, 0] - eigs_e_q[:, :, 1]

            # element identification and quadrature points where vp1 != vp2
            elems, pdgs = np.where(eigs_e_q[:, :, 0] != eigs_e_q[:, :, 1])

            # m1 and m2 [e,q,dim,dim]
            M1 = FeArray.zeros(ne, nq, 2, 2)
            M1[:, :, 0, 0] = 1
            if elems.size > 0:
                v1_m_v2[v1_m_v2 == 0] = 1  # to avoid dividing by 0
                m1_tot = (matrix_e_q - eigs_e_q[:, :, 1] * I_e_q) / v1_m_v2
                M1[elems, pdgs] = m1_tot[elems, pdgs]
            M2 = I_e_q - M1

            tic.tac("Split", "Eigenprojectors", False)

        elif dim == 3:
            # [Q.-C. He Closed-form coordinate-free]

            # Invariants
            I1_e_q = trace(matrix_e_q)
            I2_e_q = 1 / 2 * (I1_e_q**2 - trace(matrix_e_q @ matrix_e_q))
            I3_e_q = det(matrix_e_q)

            tic.tac("Split", "Invariants", False)

            g_e_q = I1_e_q**2 - 3 * I2_e_q
            sqrt_g_e_q = np.sqrt(g_e_q)

            g_neq_0 = g_e_q != 0

            arg = 1 / 2 * (2 * I1_e_q**3 - 9 * I1_e_q * I2_e_q + 27 * I3_e_q)
            np.divide(
                arg,
                g_e_q ** (3 / 2),
                out=arg,
                where=g_neq_0,
            )

            # Lode's angle such that 0 <= theta <= pi/3
            # a double eigenvalue puts arg at ±1 up to round-off
            theta = 1 / 3 * np.arccos(np.clip(arg, -1, 1))

            # -------------------------------------
            # Init eigenvalues an eigenprojectors for case 4
            # 𝜖1 = 𝜖2 = 𝜖3 ⇐⇒ 𝑔 = 0.
            # -------------------------------------
            val1_e_q = I1_e_q / 3
            val2_e_q = I1_e_q / 3
            val3_e_q = I1_e_q / 3

            # Init proj matrices
            M1 = FeArray.zeros(*matrix_e_q.shape)
            M1[..., 0, 0] = 1
            # M2 = FeArray.zeros(*matrix_e_q.shape)
            # M2[..., 1, 1] = 1
            M3 = FeArray.zeros(*matrix_e_q.shape)
            M3[..., 2, 2] = 1

            tic.tac("Split", "proj case 4", False)

            I_rg = 1 / 3 * ((I1_e_q - sqrt_g_e_q) * I_e_q)

            # -------------------------------------
            # 2. Two maximum eigenvalues
            # 𝜖1 < 𝜖2 = 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 = 𝜋∕3.
            # arg = -1
            # -------------------------------------

            test2 = g_neq_0 & (theta == np.pi / 3)

            case2 = np.unique(np.where(test2)[0])

            if len(case2) > 0:
                val1_e_q[case2] += -2 / 3 * sqrt_g_e_q[case2]
                val2_e_q[case2] += 1 / 3 * sqrt_g_e_q[case2]
                val3_e_q[case2] += 1 / 3 * sqrt_g_e_q[case2]

                M1[case2] = (g_e_q ** (-1 / 2) * (I_rg - matrix_e_q))[case2]
                # M2[case2] = 1 / 2 * (I_e_q - M1)[case2]
                M3[case2] = 1 / 2 * (I_e_q - M1)[case2]

                tic.tac("Split", "proj case 2", False)

            # -------------------------------------
            # 3. Two minimum eigenvalues
            # 𝜖1 = 𝜖2 < 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 = 0.
            # arg = 1
            # -------------------------------------

            test3 = g_neq_0 & (theta == 0)

            case3 = np.unique(np.where(test3)[0])

            if len(case3) > 0:
                val1_e_q[case3] += -1 / 3 * sqrt_g_e_q[case3]
                val2_e_q[case3] += -1 / 3 * sqrt_g_e_q[case3]
                val3_e_q[case3] += 2 / 3 * sqrt_g_e_q[case3]

                M3[case3] = (g_e_q ** (-1 / 2) * (matrix_e_q - I_rg))[case3]
                M1[case3] = 1 / 2 * (I_e_q - M3)[case3]
                # M2[case3] = 1 / 2 * (I_e_q - M3)[case3]

                tic.tac("Split", "proj case 3", False)

            # -------------------------------------
            # 1. Three distinct eigenvalues
            # 𝜖1 < 𝜖2 < 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 ≠ 0, 𝜃 ≠ 𝜋∕3.
            # -------------------------------------

            test1 = g_neq_0 & (theta != 0) & (theta != np.pi / 3)

            case1 = np.setdiff1d(
                np.unique(np.where(test1)[0]), np.union1d(case2, case3)
            )

            if len(case1) > 0:
                val1_e_q[case1] += (
                    2 / 3 * (sqrt_g_e_q * np.cos(2 * np.pi / 3 + theta))[case1]
                )
                val2_e_q[case1] += (
                    2 / 3 * (sqrt_g_e_q * np.cos(2 * np.pi / 3 - theta))[case1]
                )
                val3_e_q[case1] += 2 / 3 * (sqrt_g_e_q * np.cos(theta))[case1]

                # Compute projectors only on the case1 subset — avoids full-(ne,nq) matmuls
                v1_c1 = val1_e_q[case1]
                v2_c1 = val2_e_q[case1]
                v3_c1 = val3_e_q[case1]
                mat_c1 = matrix_e_q[case1]

                M1[case1] = (
                    (mat_c1 - v2_c1 * np.eye(3))
                    @ (mat_c1 - v3_c1 * np.eye(3))
                    / ((v1_c1 - v2_c1) * (v1_c1 - v3_c1))
                )
                M3[case1] = (
                    (mat_c1 - v1_c1 * np.eye(3))
                    @ (mat_c1 - v2_c1 * np.eye(3))
                    / ((v3_c1 - v1_c1) * (v3_c1 - v2_c1))
                )

                tic.tac("Split", "proj case 1", False)

            # -------------------------------------
            # merge values in eigs_e_q
            # -------------------------------------
            eigs_e_q = FeArray.zeros(ne, nq, 3)
            eigs_e_q[:, :, 0] = val1_e_q
            eigs_e_q[:, :, 1] = val2_e_q
            eigs_e_q[:, :, 2] = val3_e_q

            M1 = normalize_matrix(M1)
            # M2 = normalize_matrix(M2)
            M3 = normalize_matrix(M3)

            M2 = I_e_q - (M1 + M3)

        # transform eigenbases in the form of a vector [e,q,3] or [e,q,6].
        if dim == 2:
            # [x, y, xy]
            m1 = matrix_to_vector(M1)
            m2 = matrix_to_vector(M2)

            list_m: list[FeArray.FeArrayALike] = [m1, m2]
            list_M: list[FeArray.FeArrayALike] = [M1, M2]

        elif dim == 3:
            # [x, y, z, yz, xz, xy]
            m1 = matrix_to_vector(M1)
            m2 = matrix_to_vector(M2)
            m3 = matrix_to_vector(M3)

            list_m = [m1, m2, m3]
            list_M = [M1, M2, M3]

        tic.tac("Split", "Eigenvectors", False)

        if verif:
            valnum, vectnum = np.linalg.eigh(matrix_e_q)
            valnum, vectnum = FeArray.asfearray(valnum), FeArray.asfearray(vectnum)

            def func_mi(mi):
                return tensor_prod(mi, mi, ndim=1)

            M1_num = func_mi(vectnum[:, :, :, 0])
            M1_num = normalize_matrix(M1_num)
            M2_num = func_mi(vectnum[:, :, :, 1])
            M2_num = normalize_matrix(M2_num)

            matrix = eigs_e_q[:, :, 0] * M1 + eigs_e_q[:, :, 1] * M2
            matrix_eig = valnum[:, :, 0] * M1_num + valnum[:, :, 1] * M2_num

            if dim == 3:
                M3_num = func_mi(vectnum[:, :, :, 2])
                M3_num = normalize_matrix(M3_num)
                matrix += eigs_e_q[:, :, 2] * M3
                matrix_eig += valnum[:, :, 2] * M3_num

            # check if the eigen values are correct
            if valnum.max() > 0:
                diff_val = eigs_e_q - valnum
                test_val = norm(diff_val, axis=-1) / norm(valnum, axis=-1)
                assert np.max(test_val) < 1e-12, (
                    f"Error in eigenvalues ({np.max(test_val):.3e})."
                )

            def checks_is_close(values1, values2):
                error = (
                    f"max(|values1 - values2|) = {np.max(np.max(values1 - values2))}"
                )
                assert np.all(np.isclose(values1, values2, 1e-12)), error

            # Check that: matrix = E1*M1 + E2*M2 + E3*M3
            if matrix_e_q.max() > 0:
                # matrix
                diff_matrix = matrix - matrix_e_q
                test_diff = norm(diff_matrix, axis=(-2, -1)) / norm(
                    matrix_e_q, axis=(-2, -1)
                )
                error = f"matrix != matrix_e_q -> {np.max(test_diff):.3e}"
                assert np.max(test_diff) < 1e-12, error
                # matrix_eig
                diff_matrix_eig = matrix_eig - matrix_e_q
                test_diff_eig = norm(diff_matrix_eig, axis=(-2, -1)) / norm(
                    matrix_e_q, axis=(-2, -1)
                )
                error = f"matrix_eig != matrix_e_q -> {np.max(test_diff_eig):.3e}"
                assert np.max(test_diff_eig) < 1e-12, error

            if np.max(matrix) > 0:
                test_eig = norm(matrix_eig - matrix, axis=(-2, -1)) / norm(
                    matrix, axis=(-2, -1)
                )
                error = f"matrix_eig != matrix -> {np.max(test_eig):.3e}"
                assert np.max(test_eig) < 1e-12, error

            # Mi = Mi_num
            checks_is_close(M1, M1_num)
            checks_is_close(M2, M2_num)
            if dim == 3:
                checks_is_close(M3, M3_num)

            # I = sum(Mi)
            if dim == 2:
                assert np.all(np.isclose(I_e_q, M1 + M2, 1e-12))
            elif dim == 3:
                assert np.all(np.isclose(I_e_q, M1 + M2 + M3, 1e-12))

        return eigs_e_q, list_m, list_M

    def __compute_spectral_decomposition(
        self, vector_e_q: FeArray.FeArrayALike, verif=False
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Computes spectral projectors projP and projM such that:\n

        In 2D:
        ------

        vector_e_q = [1 1 sqrt(2)] \n

        vectorP = projP • vector -> [1, 1, sqrt(2)]\n
        vectorM = projM • vector -> [1, 1, sqrt(2)]\n

        In 3D:
        ------

        vector_e_q = [1 1 1 sqrt(2) sqrt(2) sqrt(2)] \n

        vectorP = projP • vector -> [1 1 1 sqrt(2) sqrt(2) sqrt(2)]\n
        vectorM = projM • vector -> [1 1 1 sqrt(2) sqrt(2) sqrt(2)]\n

        returns projP, projM
        """

        dim = self.__material.dim

        # compute eigenvalues, eigenvectors and eigenprojectors
        val_e_q, list_m, list_M = self._compute_eigen_values_vectors_projectors(
            vector_e_q, verif
        )

        tic = Tic()

        # compute positive and negative parts of the eigenvalues [e,q,2].
        valp = (val_e_q + np.abs(val_e_q)) / 2
        # valm = (val_e_q - np.abs(val_e_q)) / 2

        # compute of di [e,q,2].
        dvalp = np.heaviside(val_e_q, 0.5)
        # dvalm = np.heaviside(-val_e_q, 0.5)

        if dim == 2:
            # eigenvectors
            m1, m2 = list_m[0], list_m[1]

            # elements and pdgs where eigenvalues 1 and 2 are different
            v1_m_v2 = val_e_q[..., 0] - val_e_q[..., 1]  # val1 - val2
            v1_m_v2[v1_m_v2 == 0] = 1

            # compute beta_p and BetaM [e,q]
            beta_p = (valp[..., 0] - valp[..., 1]) / v1_m_v2
            # BetaM = (valm[..., 0] - valm[..., 1]) / v1_m_v2

            # compute gammap and gammam
            gammap = dvalp - beta_p
            # gammam = dvalm - BetaM

            tic.tac("Split", "Betas and gammas", False)

            m1xm1 = tensor_prod(m1, m1, ndim=1)
            m2xm2 = tensor_prod(m2, m2, ndim=1)

            tic.tac("Split", "mi ⊗ mi", False)

            # Projector P such that EpsP = projP • Eps
            projP = (
                (beta_p * np.eye(3))
                + (gammap[..., 0] * m1xm1)
                + (gammap[..., 1] * m2xm2)
            )

            # Projector M such that EpsM = projM • Eps
            # projM = (
            #     (BetaM * np.eye(3))
            #     + (gammam[..., 0] * m1xm1)
            #     + (gammam[..., 1] * m2xm2)
            # )
            projM = np.eye(3) - projP

            tic.tac("Split", "projP and projM", False)

        elif dim == 3:
            m1, m2, m3 = list_m
            M1, M2, M3 = list_M

            coef = np.sqrt(2)

            # [Remark M]
            # projP + projM = I (partition of unity) — derive projM exactly from projP
            # rather than assembling it independently from eigenvectors. The independent
            # formula accumulated ~1e-11 rounding errors in 3D from 4th-power products
            # of eigenvector components.

            thetap = dvalp / 2
            # thetam = dvalm / 2 # [Remark M]

            v1_m_v2 = val_e_q[..., 0] - val_e_q[..., 1]
            v1_m_v2[v1_m_v2 == 0] = 1
            v1_m_v3 = val_e_q[..., 0] - val_e_q[..., 2]
            v1_m_v3[v1_m_v3 == 0] = 1
            v2_m_v3 = val_e_q[..., 1] - val_e_q[..., 2]
            v2_m_v3[v2_m_v3 == 0] = 1

            thetap[..., 0] = (valp[..., 0] - valp[..., 1]) / (2 * v1_m_v2)
            thetap[..., 1] = (valp[..., 0] - valp[..., 2]) / (2 * v1_m_v3)
            thetap[..., 2] = (valp[..., 1] - valp[..., 2]) / (2 * v2_m_v3)

            # [Remark M]
            # thetam[..., 0] = (valm[..., 0] - valm[..., 1]) / (2 * v1_m_v2)
            # thetam[..., 1] = (valm[..., 0] - valm[..., 2]) / (2 * v1_m_v3)
            # thetam[..., 2] = (valm[..., 1] - valm[..., 2]) / (2 * v2_m_v3)

            tic.tac("Split", "thetap and thetam", False)

            # Diagonal terms Σ_k dvalp_k · mk⊗mk — all 3 in one vectorized pass.
            m_all = np.stack([m1, m2, m3])
            # (3, ne, nq, 6)
            mxm = m_all[..., :, np.newaxis] * m_all[..., np.newaxis, :]
            # (3, ne, nq, 6, 6)
            dvalp_w = np.moveaxis(dvalp, -1, 0)[..., None, None]
            # (3, ne, nq, 1, 1)
            diag_sum = (mxm * dvalp_w).sum(axis=0)
            # (ne, nq, 6, 6)

            tic.tac("Split", "Σ_a d_a^+ ma ⊗ ma", False)

            # index maps (_rI = _cK, _rJ = _cL by convention)
            _rI = np.array([0, 1, 2, 1, 0, 0])
            _rJ = np.array([0, 1, 2, 2, 2, 1])
            _km_scale = np.ones((6, 6))
            _km_scale[3:, :3] = coef
            _km_scale[:3, 3:] = coef
            _km_scale[3:, 3:] = 2.0

            # Cross terms Σ_{i<j} thetap_ij · G_ij — 3 pairs batched.
            # Pairs: (M1,M2), (M1,M3), (M2,M3).
            # M symmetry: A_jk = A_il^T, B_jk = B_il^T → 6 gathers instead of 8.
            Ma = np.stack([M1, M1, M2])  # (3, ne, nq, 3, 3)
            Mb = np.stack([M2, M3, M3])  # (3, ne, nq, 3, 3)

            A_ik = Ma[..., _rI[:, None], _rI[None, :]]
            A_il = Ma[..., _rI[:, None], _rJ[None, :]]
            A_jl = Ma[..., _rJ[:, None], _rJ[None, :]]
            B_ik = Mb[..., _rI[:, None], _rI[None, :]]
            B_il = Mb[..., _rI[:, None], _rJ[None, :]]
            B_jl = Mb[..., _rJ[:, None], _rJ[None, :]]
            # all shaped (3, ne, nq, 6, 6)

            G_all = (
                A_ik * B_jl
                + A_il * B_il.swapaxes(-2, -1)
                + B_ik * A_jl
                + B_il * A_il.swapaxes(-2, -1)
            ) * _km_scale
            # (3, ne, nq, 6, 6)

            thetap_w = np.moveaxis(thetap, -1, 0)[..., None, None]
            # (3, ne, nq, 1, 1)
            G_sum = (G_all * thetap_w).sum(axis=0)
            # (ne, nq, 6, 6)

            tic.tac("Split", "Σ_a Σ_b!=a θ_ab G_ab", False)

            projP = FeArray.asfearray(diag_sum + G_sum)

            # [Remark M] projP + projM = I (partition of unity) — derive projM exactly
            # to avoid independent rounding errors in the 4th-power eigenvector products.
            # projM = (
            #     (dvalm[:, :, 0] * m1xm1)
            #     + (dvalm[:, :, 1] * m2xm2)
            #     + (dvalm[:, :, 2] * m3xm3)
            #     + (thetam[:, :, 0] * G12)
            #     + (thetam[:, :, 1] * G13)
            #     + (thetam[:, :, 2] * G23)
            # )
            projM = np.eye(6) - projP

            tic.tac("Split", "projP and projM", False)

        if verif:
            vectorP = projP @ vector_e_q
            vectorM = projM @ vector_e_q

            # check orthogonality
            ortho_vP_vM = np.abs(vectorP @ vectorM)
            ortho_vM_vP = np.abs(vectorM @ vectorP)
            ortho_v_v = np.abs(vector_e_q @ vector_e_q)
            if np.min(ortho_v_v) > 0:
                verif_PM = np.max(ortho_vP_vM / ortho_v_v)
                assert verif_PM < 1e-12, f"{verif_PM:.3e}"
                verif_MP = np.max(ortho_vM_vP / ortho_v_v)
                assert verif_MP < 1e-12, f"{verif_MP:.3e}"

            # check that: vector_e_q = vectorP_e_q + vectorM_e_q
            diff_vect = vector_e_q - (vectorP + vectorM)
            if np.max(norm(vector_e_q, axis=-1)) > 0:
                test_vect = norm(diff_vect, axis=-1) / norm(vector_e_q, axis=-1)
                error = f"vector_e_q != vectorP_e_q + vectorM_e_q -> {np.max(test_vect):.3e}"
                assert np.max(test_vect) < 1e-12, error

        return projP, projM
