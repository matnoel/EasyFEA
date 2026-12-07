# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information

import numpy as np
from typing import TYPE_CHECKING

# utilities
from ..utilities import _types

# fem
if TYPE_CHECKING:
    from ..fem import Mesh
from ..fem import MatrixType, FeArray, Kinematics, operators

# models
from ._utils import (
    Result_strain_or_stress_field_e,
    Stress_names,
    Strain_names,
    _Field_per_groupElem,
)

if TYPE_CHECKING:
    from ..models.hyperelastic._laws import _HyperElastic

# simu
from ..fem import _GroupElem
from ..solvers import Newton
from ._simu import _Simu, UnknownValues
from .TimeSchemes import Hyperbolic
from .Problem._terms import Term
from .Problem._problem_type import ProblemType


class HyperElastic(_Simu):
    r"""Finite-strain (large-deformation) hyperelastic simulation, total-Lagrangian framework.

    Solves the nonlinear static or dynamic equilibrium of a hyperelastic body with a Newton-Raphson scheme, with optional Kelvin-Voigt viscosity and a fiber active stress (e.g. for cardiac mechanics). Material behavior is supplied by a hyperelastic model (Saint-Venant-Kirchhoff, Neo-Hookean, Mooney-Rivlin, Holzapfel-Ogden, …).

    Weak form:

    .. math::
        R(\ub; \vb) = \int_{\Omega_0} \boldsymbol{\Sigma}(\ub) : \Drm_\ub \eb(\ub) \cdot \vb \, \dO +
        \int_{\Omega_0} \rho \, \ddot{\ub} \cdot \vb \, \dO  - \int_{\partial\Omega_0^t} \tb\cdot\vb \, \dS - \int_{\Omega_0} \fb\cdot\vb \, \dO \quad \forall \, \vb \in V

    where :math:`\boldsymbol{\Sigma} := J \, \Fb^{-1} \cdot \Sig \cdot \Fb^{-T}`, is the second Piola Kirchhoff stress tensor (PK2), :math:`\eb := \frac{1}{2} \left( \Cb - \boldsymbol{1} \right) = \frac{1}{2} \left( \Fb^T \cdot \Fb - \boldsymbol{1} \right)` is the Green-Lagrange strain tensor and :math:`\Fb := \boldsymbol{1} +  \grad \ub` the deformation gradient.

    The total PK2 stress combines the elastic response with two optional contributions:

    .. math::
        \boldsymbol{\Sigma}(\ub, \dot{\ub}) = \dpartial{W}{\eb}(\ub) + \tau \, \hat{\Tb} \otimes \hat{\Tb} + \eta \, \dot{\eb}(\ub, \dot{\ub})

    Only the first term derives from the stored energy; the other two are non-conservative and are therefore assembled by their own operators rather than folded into ``material.compute_dw_de``, which stays exactly :math:`\partial W / \partial \eb`.

    - **Active stress** :math:`\tau \, \hat{\Tb} \otimes \hat{\Tb}`: a contractile stress of magnitude :math:`\tau` (``material.active_stress``) acting along the unit fiber direction :math:`\hat{\Tb}`, registered once with ``material.set_active_stress_vec``. It is strain-independent and typically used for cardiac mechanics, where only :math:`\tau` is updated between time steps. Delivered by :func:`operators.nonlinear.active_stress_tensor` (internal force + geometric tangent, no material tangent).
    - **Kelvin-Voigt viscosity** :math:`\eta \, \dot{\eb}`: a rate-dependent stress proportional to the Green-Lagrange strain rate :math:`\dot{\eb}` (:math:`\eta` = ``material.eta``), active only in dynamic simulations where a velocity field is available. It is delivered through a damping matrix (and a configuration tangent), mirroring Rayleigh damping in :class:`Elastic`.

    This non linear problem is solve using the newton rapshon algorithm:

    .. math::
        A(\ub; \vb, \wb) \, \Delta \ub = - R(\ub; \vb) \quad \forall \, (\vb, \wb) \in \Vc \times \Wc,

    where the tangent :math:`A(\ub; \vb, \wb)` is defined :math:`\forall \, (\vb, \wb) \in \Vc \times \Wc` as:

    .. math::
        A(\ub; \vb, \wb) &=
        \dpartial{R(\ub; \vb)}{\ub} \cdot \wb \\ &=
        \int_{\Omega_0} \Drm_\ub \eb(\ub) \cdot \wb : \dNpartial{2}{W}{\eb}(\ub) : \Drm_\ub \eb(\vb) \, \dO +
        \int_{\Omega_0} \dpartial{W}{\eb}(\ub) : \Drm_\ub^2 \eb(\vb, \wb) \, \dO

    The implemented hyperelastic laws are available :ref:`here <models-hyperelastic>` and were constructed by the :ref:`ComputeHyperelasticLaws` script.
    """

    U = ProblemType("displacement")
    """the displacement problem"""

    problemTypes = (U,)
    dofFields = {U: ("displacement", "speed", "accel")}

    def __init__(
        self,
        mesh: "Mesh",
        model: "_HyperElastic",
        folder: str = "",
        abs_tol: float = 1e-6,
        rel_tol: float = 1e-10,
        inc_tol: float = 1e-11,
        max_iter: int = 20,
        verbosity: bool = False,
    ):
        """Creates a hyperelastic simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        model : _HyperElas
            The hyperelatic model used.
        folder : str, optional
            save folder, by default "".
        abs_tol : float, optional
            absolute tolerance, by default 1e-6
        rel_tol : float, optional
            relative tolerance, by default 1e-10
        inc_tol : float, optional
            incremental tolerance, by default 1e-11
        max_iter : int, optional
            maximum iteration, by default 20
        verbosity : bool, optional
            If True, iterative solvers can be used. Defaults to True.

        WARNING
        -------
        2D simulations are conducted under the **plane strain** assumption.
        """

        super().__init__(mesh, model, folder, verbosity)

        self.Solver_Set_Nonlinear_Strategy(
            Newton(abs_tol=abs_tol, rel_tol=rel_tol, inc_tol=inc_tol, max_iter=max_iter)
        )

        self.matrixType = MatrixType.rigi

    # --------------------------------------------------------------------------
    # General
    # --------------------------------------------------------------------------

    def Get_unknowns(self, problemType=None) -> list[str]:
        dict_unknowns = {2: ["x", "y"], 3: ["x", "y", "z"]}
        return dict_unknowns[self.dim]

    @property
    def matrixType(self) -> MatrixType:
        """Integration rule the tangent and internal force are built at, ``MatrixType.rigi`` by default. Raise it when a field the material reads — fibers, sheets, an active stress — is sampled at a finer rule, so both are evaluated at the same points."""
        return self.__matrixType

    @matrixType.setter
    def matrixType(self, value: MatrixType) -> None:
        self.__matrixType = value
        self.need_update()

    @property
    def material(self) -> "_HyperElastic":
        """hyperelastic material"""
        return self.model  # type: ignore [return-value]

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        [uxi, uyi, uzi, ...]"""
        return self._Get_u_n(self.problemType)

    @property
    def speed(self) -> _types.FloatArray:
        """Velocity vector field.\n
        2D [vxi, vyi, ...]\n
        3D [vxi, vyi, vzi, ...]"""
        return self._Get_v_n(self.problemType)

    @property
    def accel(self) -> _types.FloatArray:
        """Acceleration vector field.\n
        2D [axi, ayi, ...]\n
        3D [axi, ayi, azi, ...]"""
        return self._Get_a_n(self.problemType)

    # --------------------------------------------------------------------------
    # Solve
    # --------------------------------------------------------------------------

    def Get_terms(self, x: UnknownValues, problemType=None) -> list[Term]:
        r"""Terms of ``A(u)·Δu = -R(u)`` with ``A = coefK·K + coefC·C + coefM·M``.

        The elastic, active fiber and Kelvin–Voigt stresses come as one ``"KRC"`` term, on one kinematics; the mass matrix is a plain ``"M"`` whose residual :math:`-\Mrm_e \, \arm_t` :func:`~EasyFEA.Simulations.Problem._terms.Integrate_terms` supplies. The ``R`` slot: these operators return the **internal** force, which reaches the right-hand side negated.
        """
        if problemType is None:
            problemType = self.problemType

        u, v_t, _ = self.Get_u_v_a(problemType, x)

        terms = [Term("KRC", self.__Stress, u=u, v_t=v_t)]

        if isinstance(self.timeScheme, Hyperbolic._Hyperbolic):
            terms.append(
                Term(
                    "M",
                    operators.bilinear.uv,
                    coef=self.rho,
                    Ndpn=self.dim,
                    constant=True,
                )
            )

        return terms

    def __Stress(
        self,
        groupElem: _GroupElem,
        u: _types.FloatArray,
        v_t: _types.FloatArray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Tangent, internal force and damping of the elastic, active and viscous stresses at the time scheme's evaluation displacement `u`, guarded against an inverted element."""
        material = self.material
        kinematics = Kinematics(groupElem, u, self.matrixType)
        assert kinematics.compute_j().min() > 0, "det(F) < 0 - reduce load steps"

        K_e, R_e = operators.nonlinear.second_piola_kirchhoff_stress_tensor(
            material, kinematics
        )
        C_e = None

        if np.any(material.active_stress != 0.0):
            K_a, R_a = operators.nonlinear.active_stress_tensor(material, kinematics)
            K_e += K_a
            R_e += R_a

        if material.eta != 0 and v_t is not None:
            K_v, R_v, C_e = operators.nonlinear.kelvin_voigt_damping(
                material, kinematics, v_t
            )
            K_e += K_v
            R_e += R_v

        return K_e, R_e, C_e

    # --------------------------------------------------------------------------
    # Results
    # --------------------------------------------------------------------------

    def Results_Available(self) -> list[str]:
        return [
            *super().Results_Available(),
            *Stress_names(self.material, "Piola-Kirchhoff"),
            *Strain_names(self.material, "Green-Lagrange"),
            "W",
            "W_e",
            "J",
        ]

    def _Result(
        self, result: str, nodeValues: bool = True
    ) -> _types.FloatArray | float:
        if result in Stress_names(self.material, "Piola-Kirchhoff"):
            field = self._Calc_SecondPiolaKirchhoff()
            values_e = Result_strain_or_stress_field_e(field, result)
        elif result in Strain_names(self.material, "Green-Lagrange"):
            field = self._Calc_GreenLagrange()
            values_e = Result_strain_or_stress_field_e(field, result)
        elif result == "W":
            return self._Calc_W()
        elif result == "W_e":
            values_e = self._Calc_W(False)
        elif result == "J":
            values_e = self._Calc_J()
        else:
            return super()._Result(result, nodeValues)
        return self.Results_Reshape_values_e(values_e, nodeValues)

    def _Calc_W(self, returnScalar=True, matrixType=MatrixType.rigi):
        r"""Computes the hyperelastic strain energy.

        .. math:: W = \int_{\Omega_0} W(\eb(\ub)) \, \dO

        Parameters
        ----------
        returnScalar : bool, optional
            If True returns the total energy as a float, otherwise the per-element energy (Ne,), by default True.
        matrixType : MatrixType, optional
            integration scheme, by default MatrixType.rigi.
        """
        thickness = self.material.thickness if self.dim == 2 else 1

        # strain energy density W integrated group by group (each main-dimension
        # group may have its own element type / number of Gauss points)
        list_W = []
        space = self._Get_FunctionSpace()
        u = space.get_node_values(self.displacement, self.dim)
        for groupElem in space.get_list_group_elem(self.dim):
            kinematics = Kinematics(groupElem, u, matrixType)
            wJ_e_pg = groupElem.get_weighted_jacobian(matrixType)
            W_e_pg = wJ_e_pg * self.material.compute_w(kinematics)
            list_W.append(thickness * W_e_pg.integrate())

        if not returnScalar:
            return np.concatenate(list_W)
        return float(self.mesh._sum_on_owned_elements_e(list_W))

    def _Calc_J(self, matrixType: MatrixType | None = None) -> _types.FloatArray:
        """Mean of det(F) on each element (Ne,), at ``self.matrixType`` by default."""
        if matrixType is None:
            matrixType = self.matrixType
        space = self._Get_FunctionSpace()
        u = space.get_node_values(self.displacement, self.dim)
        return np.concatenate(
            [
                Kinematics(groupElem, u, matrixType).compute_j().mean(1)
                for groupElem in space.get_list_group_elem()
            ]
        )

    def _Calc_GreenLagrange(
        self, matrixType: MatrixType | None = None
    ) -> FeArray.FeArrayALike | dict:
        """Green-Lagrange strain (Ne, pg, 6) in Kelvin-Mandel form, at ``self.matrixType`` by default: an ``FeArray`` on one group, ``{groupElem: FeArray}`` on several."""
        if matrixType is None:
            matrixType = self.matrixType
        space = self._Get_FunctionSpace()
        u = space.get_node_values(self.displacement, self.dim)
        return _Field_per_groupElem(
            lambda groupElem: self.material.compute_epsilon_3d(
                Kinematics(groupElem, u, matrixType)
            ),
            space.get_list_group_elem(),
        )

    def _Calc_SecondPiolaKirchhoff(
        self, matrixType=None
    ) -> FeArray.FeArrayALike | dict:
        """Total second Piola-Kirchhoff stress ``∂W/∂e`` + active stress (Ne, pg, 6), at ``self.matrixType`` by default: an ``FeArray`` on one group, ``{groupElem: FeArray}`` on several."""
        if matrixType is None:
            matrixType = self.matrixType

        space = self._Get_FunctionSpace()
        u = space.get_node_values(self.displacement, self.dim)
        return _Field_per_groupElem(
            lambda groupElem: self.material.compute_sigma_3d(
                Kinematics(groupElem, u, matrixType)
            ),
            space.get_list_group_elem(),
        )

    def Results_displacement_matrix(self) -> _types.FloatArray:
        Nn = self.mesh.num_nodes
        coord = self._Get_FunctionSpace().get_mesh_values(self.displacement, self.dim)
        dim = coord.shape[1]

        displacement_matrix = np.zeros((Nn, 3))
        displacement_matrix[:, :dim] = coord

        return displacement_matrix

    def Results_nodeFields_elementFields(self, details=False):
        nodesField = ["displacement"]
        if details:
            elementsField = ["Green-Lagrange", "Piola-Kirchhoff"]
        else:
            elementsField = ["Piola-Kirchhoff"]
        if isinstance(self.timeScheme, Hyperbolic._Hyperbolic):
            nodesField.extend(["speed", "accel"])
        return nodesField, elementsField
