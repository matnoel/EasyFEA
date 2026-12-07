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
from .Elastic._laws import Isotropic, _Elastic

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
    def Get_regularizations() -> list[ReguType]:
        """Returns regularizations available"""
        return list(PhaseField.ReguType)

    class SplitType(str, Enum):
        """Split Models."""

        # Isotropic
        Bourdin = "Bourdin"  # [Bourdin 2000] DOI : 10.1016/S0022-5096(99)00028-9
        Amor = "Amor"  # [Amor 2009] DOI : 10.1016/j.jmps.2009.04.011
        Miehe = "Miehe"  # [Miehe 2010] DOI : 10.1016/j.cma.2010.04.011

        # Anisotropic
        He = "He"  # [He Shao 2019] DOI : 10.1115/1.4042217
        Stress = "Stress"  # Miehe in stress
        Zhang = "Zhang"  # [Zhang 2020] DOI : 10.1016/j.cma.2019.112643

        # spectral decomposition in strain
        AnisotStrain = "AnisotStrain"
        AnisotStrain_PM = "AnisotStrain_PM"
        AnisotStrain_MP = "AnisotStrain_MP"
        AnisotStrain_NoCross = "AnisotStrain_NoCross"

        # spectral decomposition in stress
        AnisotStress = "AnisotStress"
        AnisotStress_PM = "AnisotStress_PM"
        AnisotStress_MP = "AnisotStress_MP"
        AnisotStress_NoCross = "AnisotStress_NoCross"

        def __str__(self) -> str:
            return self.name

    @staticmethod
    def Get_splits() -> list[SplitType]:
        """Returns splits available"""
        return list(PhaseField.SplitType)

    __SPLITS_ISOT = [SplitType.Amor, SplitType.Miehe, SplitType.Stress]

    class SolverType(str, Enum):
        """Solver used to manage crack irreversibility."""

        History = "History"
        HistoryDamage = "HistoryDamage"
        BoundConstrain = "BoundConstrain"

        def __str__(self) -> str:
            return self.name

    @staticmethod
    def Get_solvers() -> list[SolverType]:
        """Returns available solvers used to manage crack irreversibility"""
        return list(PhaseField.SolverType)

    def __check_split(self, value):
        splits = self.Get_splits()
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

    def __check_A(self, array: np.ndarray):
        dim = self.dim
        shape = (dim, dim)
        error = f"Must be an array of dimension {shape}"
        assert isinstance(array, np.ndarray)
        assert array.shape[-2:] == shape, error

    A = _params.InstanceParameter([partialmethod(__check_A)])
    """matrix characterizing the weak anisotropy in the crack surface density function"""

    def __init__(
        self,
        material: _Elastic,
        split: SplitType,
        regularization: ReguType,
        Gc: float | _types.FloatArray,
        l0: float,
        solver=SolverType.History,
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
            solver used to manage crack irreversibility, by default History (see SolverType)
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
    def __Build_IxI(dim: int) -> np.ndarray:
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
    def isHeterogeneous(self) -> bool:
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

    def Get_r_e_pg(self, PsiP_e_pg: _types.FloatArray) -> FeArray.FeArrayALike:
        """Returns reaction therm"""

        Gc = FeArray.broadcast(self.Gc, *PsiP_e_pg.shape[:2], tensor_shape=())
        l0 = self.l0

        # J/m3
        if self.regularization == self.ReguType.AT1:
            r = 2 * PsiP_e_pg
        elif self.regularization == self.ReguType.AT2:
            r = 2 * PsiP_e_pg + (Gc / l0)
        else:
            raise TypeError("regu error")

        return r

    def Get_f_e_pg(self, PsiP_e_pg: _types.FloatArray) -> FeArray.FeArrayALike:
        """Returns source therm"""

        Gc = FeArray.broadcast(self.Gc, *PsiP_e_pg.shape[:2], tensor_shape=())
        l0 = self.l0

        # J/m3
        if self.regularization == self.ReguType.AT1:
            f = 2 * PsiP_e_pg - ((3 * Gc) / (8 * l0))
            absF = np.abs(f)
            f = (f + absF) / 2
        elif self.regularization == self.ReguType.AT2:
            f = 2 * PsiP_e_pg
        else:
            raise TypeError("regu error")

        return f

    def Get_g_e_pg(
        self,
        kinematics: "Kinematics",
        d_n: _types.FloatArray,
        k_res=1e-12,
    ) -> FeArray.FeArrayALike:
        """Returns degradation function"""

        groupElem = kinematics.group_elem
        matrixType = kinematics.matrix_type

        d_e_pg = groupElem.interpolate_e_q(d_n, matrixType)

        if self.regularization in self.Get_regularizations():
            g_e_pg: _types.FloatArray = (1 - d_e_pg) ** 2 + k_res
        else:
            raise Exception("Not implemented.")

        assert groupElem.num_elements == g_e_pg.shape[0]
        assert groupElem.get_gauss(matrixType).num_quadrature_points == g_e_pg.shape[1]

        return g_e_pg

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

    def Compute_psi(self, kinematics: "Kinematics") -> tuple[FeArray, FeArray]:
        """Undegraded elastic energy densities ``(ψ⁺, ψ⁻)`` with ``ψ± = 1/2 σ± : ε``, shape (Ne, nPg)."""

        Epsilon_e_pg = kinematics.compute_epsilon()

        SigmaP_e_pg, SigmaM_e_pg = self._Split_Sigma(kinematics)

        tic = Tic()

        psiP_e_pg = 0.5 * Epsilon_e_pg @ SigmaP_e_pg
        psiM_e_pg = 0.5 * Epsilon_e_pg @ SigmaM_e_pg

        tic.tac("Matrix", "psiP_e_pg and psiM_e_pg", False)

        return psiP_e_pg, psiM_e_pg

    def Compute_Sigma(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Damaged stress ``σ = g(d)·σ⁺ + σ⁻`` for the nodal damage `d`, shape (Ne, nPg, 3 or 6)."""
        SigmaP_e_pg, SigmaM_e_pg = self._Split_Sigma(kinematics)
        g_e_pg = self.Get_g_e_pg(kinematics, d)
        return g_e_pg * SigmaP_e_pg + SigmaM_e_pg

    def Compute_C(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Damaged stiffness ``c = g(d)·cP + cM`` for the nodal damage `d`, shape (Ne, nPg, 3 or 6, 3 or 6)."""
        cP_e_pg, cM_e_pg = self._Split_C(kinematics)
        g_e_pg = self.Get_g_e_pg(kinematics, d)
        return g_e_pg * cP_e_pg + cM_e_pg

    @property
    def __zIsSymmetryAxis(self) -> bool:
        """z is normal to a symmetry plane of C3: in-plane ε and εzz never shear the thickness."""
        C3 = self.__material._Get_C_3D()
        shears = [INDEX["yz"], INDEX["xz"]]
        coupling = C3[..., shears, :][..., [*IDX[2], INDEX["zz"]]]
        return bool(np.all(np.abs(coupling) <= 1e-12 * np.abs(C3).max()))

    @property
    def hasSigma3D(self) -> bool:
        """σzz is defined: plane strain only for Bourdin, Miehe, Zhang (z a symmetry axis) and Stress (ν ≥ 0)."""
        material = self.__material
        if self.dim == 3 or material.planeStress:
            return True
        if not material.hasSigma3D:
            return False
        if self.split == self.SplitType.Zhang:
            return self.__zIsSymmetryAxis
        if self.split == self.SplitType.Stress and isinstance(material, Isotropic):
            return bool(np.all(np.asarray(material.v) >= 0))
        return self.split in [self.SplitType.Bourdin, self.SplitType.Miehe]

    @property
    def hasEpsilon3D(self) -> bool:
        """εzz is defined: plane stress only for Bourdin and Zhang (z a symmetry axis)."""
        if self.dim == 3 or not self.__material.planeStress:
            return True
        if self.split == self.SplitType.Zhang:
            return self.__zIsSymmetryAxis
        return self.split == self.SplitType.Bourdin

    def Compute_Sigma_3D(
        self, kinematics: "Kinematics", d: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Damaged stress (Ne, nPg, 6) in Kelvin-Mandel form, in-plane ``Compute_Sigma``; ``ValueError`` unless ``hasSigma3D``."""
        if not self.hasSigma3D:
            raise ValueError(f"The {self.split} split has no σzz under plane strain.")
        material = self.__material
        if self.dim == 3 or material.planeStress:
            return expand_vector(self.Compute_Sigma(kinematics, d), self.dim)

        g_e_pg = self.Get_g_e_pg(kinematics, d)
        if self.split == self.SplitType.Bourdin:
            return g_e_pg * material.Compute_Sigma_3D(kinematics)

        Sigma_e_pg = self.Compute_Sigma(kinematics, d)
        Ne, nPg, nS = Sigma_e_pg.shape

        def Degrade(x):
            return g_e_pg * np.maximum(x, 0) + np.minimum(x, 0)

        if self.split == self.SplitType.Zhang:
            Sigma_zz = Degrade(material.Compute_Sigma_3D(kinematics)[..., INDEX["zz"]])
        else:
            assert isinstance(material, Isotropic)
            lamb = FeArray.broadcast(material.get_lambda(), Ne, nPg, tensor_shape=())
            if self.split == self.SplitType.Miehe:
                Epsilon_e_pg = kinematics.compute_epsilon()
                Sigma_zz = lamb * Degrade(Epsilon_e_pg[..., 0] + Epsilon_e_pg[..., 1])
            else:  # Stress: g·ε⁺ + ε⁻, whose zz is 0 for ν ≥ 0
                S_e_pg = FeArray.broadcast(material.S, Ne, nPg, tensor_shape=(nS, nS))
                Epsilon_e_pg = S_e_pg @ Sigma_e_pg
                Sigma_zz = lamb * (Epsilon_e_pg[..., 0] + Epsilon_e_pg[..., 1])

        Sigma6_e_pg = expand_vector(Sigma_e_pg, self.dim)
        Sigma6_e_pg[..., INDEX["zz"]] = Sigma_zz
        return Sigma6_e_pg

    def Compute_Epsilon_3D(self, kinematics: "Kinematics") -> FeArray.FeArrayALike:
        """Strain (Ne, nPg, 6) in Kelvin-Mandel form; plane stress εzz elastic, independent of damage; ``ValueError`` unless ``hasEpsilon3D``."""
        if not self.hasEpsilon3D:
            raise ValueError(f"The {self.split} split has no εzz under plane stress.")
        if self.dim == 2 and self.__material.planeStress:
            return self.__material.Compute_Epsilon_3D(kinematics)
        return kinematics.compute_epsilon_3d()

    def _Split_Sigma(
        self, kinematics: "Kinematics"
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Undegraded stresses ``(σ⁺, σ⁻) = (cP : ε, cM : ε)``, shape (Ne, nPg, 3 or 6)."""

        Epsilon_e_pg = kinematics.compute_epsilon()

        cP_e_pg, cM_e_pg = self._Split_C(kinematics)

        tic = Tic()

        SigmaP_e_pg = cP_e_pg @ Epsilon_e_pg
        SigmaM_e_pg = cM_e_pg @ Epsilon_e_pg

        tic.tac("Matrix", "SigmaP_e_pg and SigmaM_e_pg", False)

        return SigmaP_e_pg, SigmaM_e_pg

    def _Split_C(
        self, kinematics: "Kinematics", verif=False
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Undegraded split stiffnesses ``(cP, cM)``, shape (Ne, nPg, 3 or 6, 3 or 6)."""

        S = self.SplitType

        def Strain():
            return self.__Split_Strain(kinematics, verif=verif)

        def Stress():
            return self.__Split_Stress(kinematics, verif=verif)

        splits = {
            S.Bourdin: lambda: self.__Split_Bourdin(kinematics),
            S.Amor: lambda: self.__Split_Amor(kinematics),
            S.He: lambda: self.__Split_He(kinematics, verif=verif),
            S.Miehe: Strain,
            S.AnisotStrain: Strain,
            S.AnisotStrain_PM: Strain,
            S.AnisotStrain_MP: Strain,
            S.AnisotStrain_NoCross: Strain,
            S.Stress: Stress,
            S.Zhang: Stress,
            S.AnisotStress: Stress,
            S.AnisotStress_PM: Stress,
            S.AnisotStress_MP: Stress,
            S.AnisotStress_NoCross: Stress,
        }
        return splits[self.split]()

    def __Split_Bourdin(self, kinematics: "Kinematics"):
        """[Bourdin 2000] DOI : 10.1016/S0022-5096(99)00028-9"""

        tic = Tic()

        nS = 3 if self.__material.dim == 2 else 6
        C_e_pg = FeArray.broadcast(
            self.__material.C, *kinematics._get_dims()[:2], tensor_shape=(nS, nS)
        )

        cP_e_pg = C_e_pg
        cM_e_pg = np.zeros_like(cP_e_pg)

        tic.tac("Split", "cP_e_pg and cM_e_pg", False)

        return cP_e_pg, cM_e_pg

    def __Split_Amor(self, kinematics: "Kinematics"):
        """[Amor 2009] DOI : 10.1016/j.jmps.2009.04.011"""

        material = self.__material
        assert isinstance(material, Isotropic), (
            "Implemented only for ElasIsot material."
        )

        Epsilon_e_pg = kinematics.compute_epsilon()

        tic = Tic()

        Rp_e_pg, Rm_e_pg = self.__Rp_Rm(Epsilon_e_pg)

        dim = material.dim

        IxI = self.__Build_IxI(dim)

        mu = material.get_mu()
        bulk = material.get_bulk()

        if material.isHeterogeneous:
            Ne, nPg = Epsilon_e_pg.shape[:2]
            mu = FeArray.broadcast(mu, Ne, nPg, tensor_shape=())
            bulk = FeArray.broadcast(bulk, Ne, nPg, tensor_shape=())

        cP_e_pg = bulk * (Rp_e_pg * IxI) + 2 * mu * (
            np.eye(IxI.shape[0]) - 1 / dim * IxI
        )
        cM_e_pg = bulk * (Rm_e_pg * IxI)

        tic.tac("Split", "cP_e_pg and cM_e_pg", False)

        return cP_e_pg, cM_e_pg

    def __Rp_Rm(self, vector_e_pg: FeArray.FeArrayALike):
        """Returns Rp_e_pg, Rm_e_pg"""

        dim = self.__material.dim

        trace = vector_e_pg[:, :, 0] + vector_e_pg[:, :, 1]

        if dim == 3:
            trace += vector_e_pg[:, :, 2]

        if not isinstance(trace, FeArray):
            trace = FeArray.asfearray(trace)

        Rp_e_pg = (1 + np.sign(trace)) / 2
        Rm_e_pg = (1 + np.sign(-trace)) / 2

        return Rp_e_pg, Rm_e_pg

    def __Split_Strain(
        self, kinematics: "Kinematics", verif=False
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Computes the stifness matrices for strain based splits."""

        material = self.__material
        dim = material.dim

        Epsilon_e_pg = kinematics.compute_epsilon()
        projP_e_pg, projM_e_pg = self.__Spectral_Decomposition(Epsilon_e_pg, verif)

        tic = Tic()

        if self.split == self.SplitType.Miehe:
            # [Miehe 2010] DOI : 10.1016/j.cma.2010.04.011

            assert isinstance(material, Isotropic), (
                "Implemented only for ElasIsot material"
            )

            # Compute Rp and Rm
            Rp_e_pg, Rm_e_pg = self.__Rp_Rm(Epsilon_e_pg)

            IxI = self.__Build_IxI(dim)

            # Compute stifness matrices
            mu = material.get_mu()
            lamb = material.get_lambda()

            if material.isHeterogeneous:
                Ne, nPg = Epsilon_e_pg.shape[:2]
                mu = FeArray.broadcast(mu, Ne, nPg, tensor_shape=())
                lamb = FeArray.broadcast(lamb, Ne, nPg, tensor_shape=())

            cP_e_pg = lamb * (Rp_e_pg * IxI) + 2 * mu * projP_e_pg
            cM_e_pg = lamb * (Rm_e_pg * IxI) + 2 * mu * projM_e_pg

        else:
            Ne, nPg, nS = Epsilon_e_pg.shape
            C_e_pg = FeArray.broadcast(material.C, Ne, nPg, tensor_shape=(nS, nS))

            projPTC = projP_e_pg.T @ C_e_pg
            projMTc = projM_e_pg.T @ C_e_pg

            Cpp = projPTC @ projP_e_pg
            Cpm = projPTC @ projM_e_pg
            Cmm = projMTc @ projM_e_pg
            Cmp = projMTc @ projP_e_pg

            if self.split == self.SplitType.AnisotStrain:
                cP_e_pg = Cpp + Cpm + Cmp
                cM_e_pg = Cmm

            elif self.split == self.SplitType.AnisotStrain_PM:
                cP_e_pg = Cpp + Cpm
                cM_e_pg = Cmm + Cmp

            elif self.split == self.SplitType.AnisotStrain_MP:
                cP_e_pg = Cpp + Cmp
                cM_e_pg = Cmm + Cpm

            elif self.split == self.SplitType.AnisotStrain_NoCross:
                cP_e_pg = Cpp
                cM_e_pg = Cmm + Cpm + Cmp

        tic.tac("Split", "cP_e_pg and cM_e_pg", False)

        return cP_e_pg, cM_e_pg  # type: ignore

    def __Split_Stress(self, kinematics: "Kinematics", verif=False):
        """Computes the stifness matrices for stress based splits."""

        # Recover stresses
        material = self.__material

        Epsilon_e_pg = kinematics.compute_epsilon()
        Ne, nPg, nS = Epsilon_e_pg.shape

        C_e_pg = FeArray.broadcast(material.C, Ne, nPg, tensor_shape=(nS, nS))

        Sigma_e_pg = C_e_pg @ Epsilon_e_pg

        # Compute projectors such that SigmaP = Pp : Sigma and SigmaM = Pm : Sigma
        projP_e_pg, projM_e_pg = self.__Spectral_Decomposition(Sigma_e_pg, verif)

        tic = Tic()

        if self.split == self.SplitType.Stress:
            assert isinstance(material, Isotropic)

            E = material.E
            v = material.v
            mu = material.get_mu()

            if material.isHeterogeneous:
                E = FeArray.broadcast(E, Ne, nPg, tensor_shape=())
                v = FeArray.broadcast(v, Ne, nPg, tensor_shape=())
                mu = FeArray.broadcast(mu, Ne, nPg, tensor_shape=())

            dim = self.dim

            # Compute Rp and Rm
            Rp_e_pg, Rm_e_pg = self.__Rp_Rm(Sigma_e_pg)

            IxI = self.__Build_IxI(dim)

            if dim == 2:
                if material.planeStress:
                    sP_e_pg = ((1 + v) / E * projP_e_pg) - (v / E * Rp_e_pg * IxI)
                    sM_e_pg = ((1 + v) / E * projM_e_pg) - (v / E * Rm_e_pg * IxI)
                else:
                    sP_e_pg = ((1 + v) / E * projP_e_pg) - (
                        v * (1 + v) / E * Rp_e_pg * IxI
                    )
                    sM_e_pg = ((1 + v) / E * projM_e_pg) - (
                        v * (1 + v) / E * Rm_e_pg * IxI
                    )

            elif dim == 3:
                sP_e_pg = (1 / (2 * mu) * projP_e_pg) - (v / E * Rp_e_pg * IxI)
                sM_e_pg = (1 / (2 * mu) * projM_e_pg) - (v / E * Rm_e_pg * IxI)
            else:
                raise TypeError("dim error")

            cP_e_pg = C_e_pg.T @ sP_e_pg @ C_e_pg
            cM_e_pg = C_e_pg.T @ sM_e_pg @ C_e_pg

        else:
            Cp_e_pg = projP_e_pg @ C_e_pg
            Cm_e_pg = projM_e_pg @ C_e_pg

            if self.split == self.SplitType.Zhang:
                # [Zhang 2020] DOI : 10.1016/j.cma.2019.112643
                cP_e_pg = Cp_e_pg
                cM_e_pg = Cm_e_pg

            else:
                # Compute Cp and Cm
                S = material.S

                S_e_pg = FeArray.broadcast(S, Ne, nPg, tensor_shape=(nS, nS))

                ps = Cp_e_pg.T @ S_e_pg
                ms = Cm_e_pg.T @ S_e_pg

                Cpp = ps @ Cp_e_pg
                Cpm = ps @ Cm_e_pg
                Cmm = ms @ Cm_e_pg
                Cmp = ms @ Cp_e_pg

                if self.split == self.SplitType.AnisotStress:
                    cP_e_pg = Cpp + Cpm + Cmp
                    cM_e_pg = Cmm

                elif self.split == self.SplitType.AnisotStress_PM:
                    cP_e_pg = Cpp + Cpm
                    cM_e_pg = Cmm + Cmp

                elif self.split == self.SplitType.AnisotStress_MP:
                    cP_e_pg = Cpp + Cmp
                    cM_e_pg = Cmm + Cpm

                elif self.split == self.SplitType.AnisotStress_NoCross:
                    cP_e_pg = Cpp
                    cM_e_pg = Cmm + Cpm + Cmp

                else:
                    raise Exception("Unknown split.")

        tic.tac("Split", "cP_e_pg and cM_e_pg", False)

        return cP_e_pg, cM_e_pg  # type: ignore

    def __Split_He(self, kinematics: "Kinematics", verif=False):
        """[He Shao 2019] DOI : 10.1115/1.4042217"""

        material = self.__material

        Epsilon_e_pg = kinematics.compute_epsilon()

        tic = Tic()
        sqrtC, inv_sqrtC = material.Get_sqrt_C_S()
        # inv(sqrtC) = sqrtS
        tic.tac("Split", "sqrt C and S", False)

        Ne, nPg, nS = Epsilon_e_pg.shape
        C = FeArray.broadcast(material.C, Ne, nPg, tensor_shape=(nS, nS))
        sqrtC = FeArray.broadcast(sqrtC, Ne, nPg, tensor_shape=(nS, nS))
        inv_sqrtC = FeArray.broadcast(inv_sqrtC, Ne, nPg, tensor_shape=(nS, nS))

        if verif:
            # check that C^1/2 * C^1/2 = C
            diff_C = sqrtC @ sqrtC - C
            test_C = norm(diff_C, axis=(-2, -1)) / norm(C, axis=(-2, -1))
            assert np.max(test_C) < 1e-12

        # compute new "strain" field
        Epsilont_e_pg = sqrtC @ Epsilon_e_pg

        # Compute projectors
        projPt_e_pg, projMt_e_pg = self.__Spectral_Decomposition(Epsilont_e_pg, verif)

        tic = Tic()

        projP_e_pg = inv_sqrtC @ projPt_e_pg @ sqrtC
        projM_e_pg = inv_sqrtC @ projMt_e_pg @ sqrtC

        tic.tac("Split", "proj Tild to proj", False)

        cP_e_pg = C @ projP_e_pg
        cM_e_pg = C @ projM_e_pg

        tic.tac("Split", "cP_e_pg and cM_e_pg", False)

        if verif:
            vector_e_pg = Epsilon_e_pg.copy()

            vectorP = projP_e_pg @ vector_e_pg
            vectorM = projM_e_pg @ vector_e_pg

            # Check orthogonality E+:C:E-
            mat = C.copy()
            ortho_vP_vM = np.abs(vectorP @ mat @ vectorM)
            ortho_vM_vP = np.abs(vectorM @ mat @ vectorP)
            ortho_v_v = np.abs(vector_e_pg @ mat @ vector_e_pg)
            if np.min(ortho_v_v) > 0:
                vertifOrthoEpsPM = np.max(ortho_vP_vM / ortho_v_v)
                assert vertifOrthoEpsPM < 1e-12
                vertifOrthoEpsMP = np.max(ortho_vM_vP / ortho_v_v)
                assert vertifOrthoEpsMP < 1e-12
            # Et+:Et- = 0 already checked in spectral decomposition

            # Check that vector_e_pg = vectorP_e_pg + vectorM_e_pg
            diff_vect = vector_e_pg - (vectorP + vectorM)
            error = f"max(diff_vect) = {np.max(diff_vect):.3f}"
            assert np.all(np.isclose(vector_e_pg, vectorP + vectorM, 1e-12)), error

        return cP_e_pg, cM_e_pg

    def _Eigen_values_vectors_projectors(
        self, vector_e_pg: FeArray.FeArrayALike, verif=False
    ) -> tuple[
        FeArray.FeArrayALike, list[FeArray.FeArrayALike], list[FeArray.FeArrayALike]
    ]:
        """Computes the eigen values and eigen projectors of a second-order tensor (as a vector)."""

        material = self.__material
        dim = material.dim

        Ne, nPg = vector_e_pg.shape[:2]

        tic = Tic()

        # Initialize the second-order tensor [e,pg,dim,dim]
        matrix_e_pg = vector_to_matrix(vector_e_pg)

        tic.tac("Split", "vector_e_pg -> matrix_e_pg", False)

        I_e_pg = np.zeros_like(matrix_e_pg)
        for d in range(dim):
            I_e_pg[..., d, d] = 1

        def normalize_matrix(M):
            return M / norm(M, axis=(-2, -1))

        if dim == 2:
            # invariants of the strain tensor [e,pg]
            det_e_pg = det(matrix_e_pg)

            tr_e_pg = trace(matrix_e_pg)

            # Eigenvalue calculations [e,pg]
            delta = tr_e_pg**2 - (4 * det_e_pg)

            eigs_e_pg = FeArray.zeros(Ne, nPg, 2)
            eigs_e_pg[:, :, 0] = (tr_e_pg - np.sqrt(delta)) / 2
            eigs_e_pg[:, :, 1] = (tr_e_pg + np.sqrt(delta)) / 2

            tic.tac("Split", "Eigenvalues", False)

            # m1 = (matrice_e_pg - v2*I)/(v1-v2)
            v1_m_v2 = eigs_e_pg[:, :, 0] - eigs_e_pg[:, :, 1]

            # element identification and gauss points where vp1 != vp2
            elems, pdgs = np.where(eigs_e_pg[:, :, 0] != eigs_e_pg[:, :, 1])

            # m1 and m2 [e,pg,dim,dim]
            M1 = FeArray.zeros(Ne, nPg, 2, 2)
            M1[:, :, 0, 0] = 1
            if elems.size > 0:
                v1_m_v2[v1_m_v2 == 0] = 1  # to avoid dividing by 0
                m1_tot = (matrix_e_pg - eigs_e_pg[:, :, 1] * I_e_pg) / v1_m_v2
                M1[elems, pdgs] = m1_tot[elems, pdgs]
            M2 = I_e_pg - M1

            tic.tac("Split", "Eigenprojectors", False)

        elif dim == 3:
            # [Q.-C. He Closed-form coordinate-free]

            # Invariants
            I1_e_pg = trace(matrix_e_pg)
            I2_e_pg = 1 / 2 * (I1_e_pg**2 - trace(matrix_e_pg @ matrix_e_pg))
            I3_e_pg = det(matrix_e_pg)

            tic.tac("Split", "Invariants", False)

            g_e_pg = I1_e_pg**2 - 3 * I2_e_pg
            sqrt_g_e_pg = np.sqrt(g_e_pg)

            g_neq_0 = g_e_pg != 0

            arg = 1 / 2 * (2 * I1_e_pg**3 - 9 * I1_e_pg * I2_e_pg + 27 * I3_e_pg)
            np.divide(
                arg,
                g_e_pg ** (3 / 2),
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
            val1_e_pg = I1_e_pg / 3
            val2_e_pg = I1_e_pg / 3
            val3_e_pg = I1_e_pg / 3

            # Init proj matrices
            M1 = FeArray.zeros(*matrix_e_pg.shape)
            M1[..., 0, 0] = 1
            # M2 = FeArray.zeros(*matrix_e_pg.shape)
            # M2[..., 1, 1] = 1
            M3 = FeArray.zeros(*matrix_e_pg.shape)
            M3[..., 2, 2] = 1

            tic.tac("Split", "proj case 4", False)

            I_rg = 1 / 3 * ((I1_e_pg - sqrt_g_e_pg) * I_e_pg)

            # -------------------------------------
            # 2. Two maximum eigenvalues
            # 𝜖1 < 𝜖2 = 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 = 𝜋∕3.
            # arg = -1
            # -------------------------------------

            test2 = g_neq_0 & (theta == np.pi / 3)

            case2 = np.unique(np.where(test2)[0])

            if len(case2) > 0:
                val1_e_pg[case2] += -2 / 3 * sqrt_g_e_pg[case2]
                val2_e_pg[case2] += 1 / 3 * sqrt_g_e_pg[case2]
                val3_e_pg[case2] += 1 / 3 * sqrt_g_e_pg[case2]

                M1[case2] = (g_e_pg ** (-1 / 2) * (I_rg - matrix_e_pg))[case2]
                # M2[case2] = 1 / 2 * (I_e_pg - M1)[case2]
                M3[case2] = 1 / 2 * (I_e_pg - M1)[case2]

                tic.tac("Split", "proj case 2", False)

            # -------------------------------------
            # 3. Two minimum eigenvalues
            # 𝜖1 = 𝜖2 < 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 = 0.
            # arg = 1
            # -------------------------------------

            test3 = g_neq_0 & (theta == 0)

            case3 = np.unique(np.where(test3)[0])

            if len(case3) > 0:
                val1_e_pg[case3] += -1 / 3 * sqrt_g_e_pg[case3]
                val2_e_pg[case3] += -1 / 3 * sqrt_g_e_pg[case3]
                val3_e_pg[case3] += 2 / 3 * sqrt_g_e_pg[case3]

                M3[case3] = (g_e_pg ** (-1 / 2) * (matrix_e_pg - I_rg))[case3]
                M1[case3] = 1 / 2 * (I_e_pg - M3)[case3]
                # M2[case3] = 1 / 2 * (I_e_pg - M3)[case3]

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
                val1_e_pg[case1] += (
                    2 / 3 * (sqrt_g_e_pg * np.cos(2 * np.pi / 3 + theta))[case1]
                )
                val2_e_pg[case1] += (
                    2 / 3 * (sqrt_g_e_pg * np.cos(2 * np.pi / 3 - theta))[case1]
                )
                val3_e_pg[case1] += 2 / 3 * (sqrt_g_e_pg * np.cos(theta))[case1]

                # Compute projectors only on the case1 subset — avoids full-(Ne,nPg) matmuls
                v1_c1 = val1_e_pg[case1]
                v2_c1 = val2_e_pg[case1]
                v3_c1 = val3_e_pg[case1]
                mat_c1 = matrix_e_pg[case1]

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
            # merge values in eigs_e_pg
            # -------------------------------------
            eigs_e_pg = FeArray.zeros(Ne, nPg, 3)
            eigs_e_pg[:, :, 0] = val1_e_pg
            eigs_e_pg[:, :, 1] = val2_e_pg
            eigs_e_pg[:, :, 2] = val3_e_pg

            M1 = normalize_matrix(M1)
            # M2 = normalize_matrix(M2)
            M3 = normalize_matrix(M3)

            M2 = I_e_pg - (M1 + M3)

        # transform eigenbases in the form of a vector [e,pg,3] or [e,pg,6].
        if dim == 2:
            # [x, y, xy]
            m1 = matrix_to_vector(M1)
            m2 = matrix_to_vector(M2)

            list_m = [m1, m2]
            list_M = [M1, M2]

        elif dim == 3:
            # [x, y, z, yz, xz, xy]
            m1 = matrix_to_vector(M1)
            m2 = matrix_to_vector(M2)
            m3 = matrix_to_vector(M3)

            list_m = [m1, m2, m3]
            list_M = [M1, M2, M3]

        tic.tac("Split", "Eigenvectors", False)

        if verif:
            valnum, vectnum = np.linalg.eigh(matrix_e_pg)
            valnum, vectnum = FeArray.asfearray(valnum), FeArray.asfearray(vectnum)

            def func_Mi(mi):
                return tensor_prod(mi, mi, ndim=1)

            M1_num = func_Mi(vectnum[:, :, :, 0])
            M1_num = normalize_matrix(M1_num)
            M2_num = func_Mi(vectnum[:, :, :, 1])
            M2_num = normalize_matrix(M2_num)

            matrix = eigs_e_pg[:, :, 0] * M1 + eigs_e_pg[:, :, 1] * M2
            matrix_eig = valnum[:, :, 0] * M1_num + valnum[:, :, 1] * M2_num

            if dim == 3:
                M3_num = func_Mi(vectnum[:, :, :, 2])
                M3_num = normalize_matrix(M3_num)
                matrix += eigs_e_pg[:, :, 2] * M3
                matrix_eig += valnum[:, :, 2] * M3_num

            # check if the eigen values are correct
            if valnum.max() > 0:
                diff_val = eigs_e_pg - valnum
                test_val = norm(diff_val, axis=-1) / norm(valnum, axis=-1)
                assert np.max(test_val) < 1e-12, (
                    f"Error in eigenvalues ({np.max(test_val):.3e})."
                )

            def Checks_is_close(values1, values2):
                error = (
                    f"max(|values1 - values2|) = {np.max(np.max(values1 - values2))}"
                )
                assert np.all(np.isclose(values1, values2, 1e-12)), error

            # Check that: matrix = E1*M1 + E2*M2 + E3*M3
            if matrix_e_pg.max() > 0:
                # matrix
                diff_matrix = matrix - matrix_e_pg
                test_diff = norm(diff_matrix, axis=(-2, -1)) / norm(
                    matrix_e_pg, axis=(-2, -1)
                )
                error = f"matrix != matrix_e_pg -> {np.max(test_diff):.3e}"
                assert np.max(test_diff) < 1e-12, error
                # matrix_eig
                diff_matrix_eig = matrix_eig - matrix_e_pg
                test_diff_eig = norm(diff_matrix_eig, axis=(-2, -1)) / norm(
                    matrix_e_pg, axis=(-2, -1)
                )
                error = f"matrix_eig != matrix_e_pg -> {np.max(test_diff_eig):.3e}"
                assert np.max(test_diff_eig) < 1e-12, error

            if np.max(matrix) > 0:
                test_eig = norm(matrix_eig - matrix, axis=(-2, -1)) / norm(
                    matrix, axis=(-2, -1)
                )
                error = f"matrix_eig != matrix -> {np.max(test_eig):.3e}"
                assert np.max(test_eig) < 1e-12, error

            # Mi = Mi_num
            Checks_is_close(M1, M1_num)
            Checks_is_close(M2, M2_num)
            if dim == 3:
                Checks_is_close(M3, M3_num)

            # I = sum(Mi)
            if dim == 2:
                assert np.all(np.isclose(I_e_pg, M1 + M2, 1e-12))
            elif dim == 3:
                assert np.all(np.isclose(I_e_pg, M1 + M2 + M3, 1e-12))

        return eigs_e_pg, list_m, list_M

    def __Spectral_Decomposition(
        self, vector_e_pg: FeArray.FeArrayALike, verif=False
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Computes spectral projectors projP and projM such that:\n

        In 2D:
        ------

        vector_e_pg = [1 1 sqrt(2)] \n

        vectorP = projP • vector -> [1, 1, sqrt(2)]\n
        vectorM = projM • vector -> [1, 1, sqrt(2)]\n

        In 3D:
        ------

        vector_e_pg = [1 1 1 sqrt(2) sqrt(2) sqrt(2)] \n

        vectorP = projP • vector -> [1 1 1 sqrt(2) sqrt(2) sqrt(2)]\n
        vectorM = projM • vector -> [1 1 1 sqrt(2) sqrt(2) sqrt(2)]\n

        returns projP, projM
        """

        dim = self.__material.dim

        # compute eigenvalues, eigenvectors and eigenprojectors
        val_e_pg, list_m, list_M = self._Eigen_values_vectors_projectors(
            vector_e_pg, verif
        )

        tic = Tic()

        # compute positive and negative parts of the eigenvalues [e,pg,2].
        valp = (val_e_pg + np.abs(val_e_pg)) / 2
        # valm = (val_e_pg - np.abs(val_e_pg)) / 2

        # compute of di [e,pg,2].
        dvalp = np.heaviside(val_e_pg, 0.5)
        # dvalm = np.heaviside(-val_e_pg, 0.5)

        if dim == 2:
            # eigenvectors
            m1, m2 = list_m[0], list_m[1]

            # elements and pdgs where eigenvalues 1 and 2 are different
            v1_m_v2 = val_e_pg[..., 0] - val_e_pg[..., 1]  # val1 - val2
            v1_m_v2[v1_m_v2 == 0] = 1

            # compute BetaP and BetaM [e,pg]
            BetaP = (valp[..., 0] - valp[..., 1]) / v1_m_v2
            # BetaM = (valm[..., 0] - valm[..., 1]) / v1_m_v2

            # compute gammap and gammam
            gammap = dvalp - BetaP
            # gammam = dvalm - BetaM

            tic.tac("Split", "Betas and gammas", False)

            m1xm1 = tensor_prod(m1, m1, ndim=1)
            m2xm2 = tensor_prod(m2, m2, ndim=1)

            tic.tac("Split", "mi ⊗ mi", False)

            # Projector P such that EpsP = projP • Eps
            projP = (
                (BetaP * np.eye(3))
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

            v1_m_v2 = val_e_pg[..., 0] - val_e_pg[..., 1]
            v1_m_v2[v1_m_v2 == 0] = 1
            v1_m_v3 = val_e_pg[..., 0] - val_e_pg[..., 2]
            v1_m_v3[v1_m_v3 == 0] = 1
            v2_m_v3 = val_e_pg[..., 1] - val_e_pg[..., 2]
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
            # (3, Ne, nPg, 6)
            mxm = m_all[..., :, np.newaxis] * m_all[..., np.newaxis, :]
            # (3, Ne, nPg, 6, 6)
            dvalp_w = np.moveaxis(dvalp, -1, 0)[..., None, None]
            # (3, Ne, nPg, 1, 1)
            diag_sum = (mxm * dvalp_w).sum(axis=0)
            # (Ne, nPg, 6, 6)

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
            Ma = np.stack([M1, M1, M2])  # (3, Ne, nPg, 3, 3)
            Mb = np.stack([M2, M3, M3])  # (3, Ne, nPg, 3, 3)

            A_ik = Ma[..., _rI[:, None], _rI[None, :]]
            A_il = Ma[..., _rI[:, None], _rJ[None, :]]
            A_jl = Ma[..., _rJ[:, None], _rJ[None, :]]
            B_ik = Mb[..., _rI[:, None], _rI[None, :]]
            B_il = Mb[..., _rI[:, None], _rJ[None, :]]
            B_jl = Mb[..., _rJ[:, None], _rJ[None, :]]
            # all shaped (3, Ne, nPg, 6, 6)

            G_all = (
                A_ik * B_jl
                + A_il * B_il.swapaxes(-2, -1)
                + B_ik * A_jl
                + B_il * A_il.swapaxes(-2, -1)
            ) * _km_scale
            # (3, Ne, nPg, 6, 6)

            thetap_w = np.moveaxis(thetap, -1, 0)[..., None, None]
            # (3, Ne, nPg, 1, 1)
            G_sum = (G_all * thetap_w).sum(axis=0)
            # (Ne, nPg, 6, 6)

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
            vectorP = projP @ vector_e_pg
            vectorM = projM @ vector_e_pg

            # check orthogonality
            ortho_vP_vM = np.abs(vectorP @ vectorM)
            ortho_vM_vP = np.abs(vectorM @ vectorP)
            ortho_v_v = np.abs(vector_e_pg @ vector_e_pg)
            if np.min(ortho_v_v) > 0:
                verif_PM = np.max(ortho_vP_vM / ortho_v_v)
                assert verif_PM < 1e-12, f"{verif_PM:.3e}"
                verif_MP = np.max(ortho_vM_vP / ortho_v_v)
                assert verif_MP < 1e-12, f"{verif_MP:.3e}"

            # check that: vector_e_pg = vectorP_e_pg + vectorM_e_pg
            diff_vect = vector_e_pg - (vectorP + vectorM)
            if np.max(norm(vector_e_pg, axis=-1)) > 0:
                test_vect = norm(diff_vect, axis=-1) / norm(vector_e_pg, axis=-1)
                error = f"vector_e_pg != vectorP_e_pg + vectorM_e_pg -> {np.max(test_vect):.3e}"
                assert np.max(test_vect) < 1e-12, error

        return projP, projM
