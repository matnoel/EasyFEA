# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING
import numpy as np

# utilities
from ..utilities import Tic, _types

# fem
if TYPE_CHECKING:
    from ..fem import Mesh
from ..fem import MatrixType, FeArray, Kinematics, operators, _GroupElem
from ..fem._kelvin_mandel import expand_vector

# models
from ._utils import (
    result_strain_or_stress_field_e,
    stress_names,
    strain_names,
    _field_per_group_elem,
)
from ..models.elastic._laws import _Elastic

# simu
from ._simu import _Simu, UnknownValues
from .problem._terms import Term
from .problem._problem_type import ProblemType
from .time_schemes import hyperbolic


class Elastic(_Simu):
    r"""Linear (small-strain) elasticity simulation.

    Solves the static, quasi-static or dynamic equilibrium of a linear-elastic body under body forces, surface tractions and Dirichlet conditions, in 1D/2D/3D. Transient and dynamic analyses use the available time schemes (Newmark, HHT, midpoint, …) and support Rayleigh damping. Material behavior is supplied by an elastic model (isotropic, anisotropic, …).

    Strong form:

    .. math::
        \diver{\Sig(\ub)} + \fb &= \rho \, \ddot{\ub} && \quad \text{in } \Omega, \\
        % 
        \Sig(\ub) \cdot \nb &= \tb && \quad \text{on } \partial\Omega_t, \\
        %
        \Sig(\ub) &= \Cbb : \Eps(\ub) && \quad \text{in } \Omega, \\
        % 
        \ub &= \ub_D && \quad \text{on } \partial\Omega_u,

    Weak form:

    .. math::
        \int_\Omega \Sig(\ub) : \Eps(\vb) \, \dO + \int_\Omega \rho \, \ddot{\ub} \cdot \vb \, \dO =
        \int _{\partial\Omega_t} \tb\cdot\vb \, \dS + \int _{\Omega} \fb\cdot\vb \, \dO \quad \forall \, \vb \in V
    
    The implemented elastic laws are available :ref:`here <models-elastic>`.
    """

    U = ProblemType("displacement")
    """the displacement problem"""

    problem_types = (U,)
    dict_dof_fields = {U: ("displacement", "speed", "accel")}

    def __init__(
        self, mesh: "Mesh", model: _Elastic, folder: str = "", verbosity=False
    ):
        """Creates a elastic simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        model : _Elas
            The elastic model (or material) used.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """

        assert isinstance(model, _Elastic), "model must be a elastic model"
        super().__init__(mesh, model, folder, verbosity)

        # init
        self.set_rayleigh_damping_coefs()

    def results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = ["displacement"]
        elements_field = ["Svm", "stress", "strain"] if details else ["Svm", "stress"]
        available = self.results_available()
        elements_field = [f for f in elements_field if f in available]
        if isinstance(self.time_scheme, hyperbolic._Hyperbolic):
            nodes_field.extend(["speed", "accel"])
        return nodes_field, elements_field

    def get_unknowns(self, problem_type=None) -> list[str]:
        dict_unknowns = {2: ["x", "y"], 3: ["x", "y", "z"]}
        return dict_unknowns[self.dim]

    @property
    def material(self) -> _Elastic:
        """elastic material"""
        return self.model  # type: ignore

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        2D [uxi, uyi, ...]\n
        3D [uxi, uyi, uzi, ...]"""
        return self._get_u(self.problem_type)

    @property
    def speed(self) -> _types.FloatArray:
        """Velocity vector field.\n
        2D [vxi, vyi, ...]\n
        3D [vxi, vyi, vzi, ...]"""
        return self._get_v(self.problem_type)

    @property
    def accel(self) -> _types.FloatArray:
        """Acceleration vector field.\n
        2D [axi, ayi, ...]\n
        3D [axi, ayi, azi, ...]"""
        return self._get_a(self.problem_type)

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:

        stiffness = Term(
            "K",
            operators.bilinear.linearized_elasticity,
            C=self.material.C,
            constant=True,
        )
        mass = Term(
            "M",
            operators.bilinear.uv,
            coef=self.rho,
            num_dofs_per_node=self.dim,
            constant=True,
        )
        terms = [stiffness, mass]

        # Rayleigh damping C = coef_k·K + coef_m·M: the same integrations, scaled into C — so an undamped simulation (the default) never builds it at all.
        if self.__coef_k != 0.0:
            terms.append(stiffness.scaled(self.__coef_k, "C"))
        if self.__coef_m != 0.0:
            terms.append(mass.scaled(self.__coef_m, "C"))

        return terms

    def set_rayleigh_damping_coefs(self, coef_m=0.0, coef_k=0.0):
        r"""Sets damping coefficients \( C = coef_k * K + coef_m * M \)."""
        self.__coef_m = coef_m
        self.__coef_k = coef_k
        self.need_update()

    def results_available(self) -> list[str]:
        return [
            *super().results_available(),
            *stress_names(self.material),
            *strain_names(self.material),
            "strain_energy",
            "strain_energy_e",
        ]

    def _result(self, result: str, at_nodes: bool = True) -> _types.FloatArray | float:
        if result in stress_names(self.material):
            values_e = result_strain_or_stress_field_e(self._compute_sigma(), result)
        elif result in strain_names(self.material):
            values_e = result_strain_or_stress_field_e(self._compute_epsilon(), result)
        elif result == "strain_energy":
            return float(
                self.mesh._sum_on_owned_elements_e(self._compute_element_psi_elas())
            )
        elif result == "strain_energy_e":
            values_e = np.concatenate(self._compute_element_psi_elas())
        else:
            return super()._result(result, at_nodes)
        return self._results_from_elements(values_e, at_nodes)

    def _compute_element_psi_elas(self) -> list[_types.FloatArray]:
        r"""Strain energy of each element, one array per group: :math:`\int_e \psi \, \dO` with :math:`\psi = \frac{1}{2} \Sig : \Eps`."""

        tic = Tic()

        thickness = self.material.thickness if self.dim == 2 else 1
        matrix_type = MatrixType.RIGI

        space = self._get_function_space()
        u = space.get_node_values(self.displacement, self.dim)
        list_strain_energy_e = [
            (
                thickness
                * group_elem.get_weighted_jacobian(matrix_type)
                * self.material.compute_psi(Kinematics(group_elem, u, matrix_type))
            ).sum(1)
            for group_elem in space.get_list_group_elem(self.dim)
        ]

        tic.tac("PostProcessing", "Calc Psi Elas", False)

        return list_strain_energy_e

    def _compute_epsilon(
        self, matrix_type: MatrixType = MatrixType.RIGI
    ) -> FeArray.FeArrayALike | dict:
        """Strain (ne, nq, 6): an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        space = self._get_function_space()
        u = space.get_node_values(self.displacement, self.dim)
        return _field_per_group_elem(
            lambda group_elem: self.material.compute_epsilon_3d(
                Kinematics(group_elem, u, matrix_type)
            ),
            space.get_list_group_elem(),
        )

    def _compute_sigma(
        self, matrix_type: MatrixType = MatrixType.RIGI
    ) -> FeArray.FeArrayALike | dict:
        """Stress (ne, nq, 6), σzz 0 where undefined: an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        space = self._get_function_space()
        u = space.get_node_values(self.displacement, self.dim)

        def sigma_e_q(group_elem: _GroupElem) -> FeArray.FeArrayALike:
            kinematics = Kinematics(group_elem, u, matrix_type)
            if self.material.has_sigma3d:
                return self.material.compute_sigma_3d(kinematics)
            return expand_vector(self.material.compute_sigma(kinematics), self.dim)

        return _field_per_group_elem(sigma_e_q, space.get_list_group_elem())

    def results_dict_energy(self) -> dict[str, float]:
        dict_energy = {r"$\Psi_{elas}$": float(self._result("strain_energy"))}
        return dict_energy

    def results_get_iteration_summary(self) -> str:
        summary = ""

        if not self._results_check_available("strain_energy"):
            return None  # type: ignore [return-value]

        # this rank's elements alone: the summary is printed by rank 0 only
        wdef = self.result("strain_energy_e", at_nodes=False).sum()  # type: ignore [union-attr]
        summary += f"\nW def = {wdef:.2f}"

        if self.material.has_sigma3d:
            svm = self.result("Svm", at_nodes=False)
            summary += f"\n\nSvm max = {svm.max():.2f}"  # type: ignore [union-attr]

        evm = self.result("Evm", at_nodes=False)
        summary += f"\n\nEvm max = {evm.max() * 100:3.2f} %"  # type: ignore [union-attr]

        dx = self.result("ux", at_nodes=True)
        summary += f"\n\nUx max = {dx.max():.2e}"  # type: ignore [union-attr]
        summary += f"\nUx min = {dx.min():.2e}"  # type: ignore [union-attr]

        dy = self.result("uy", at_nodes=True)
        summary += f"\n\nUy max = {dy.max():.2e}"  # type: ignore [union-attr]
        summary += f"\nUy min = {dy.min():.2e}"  # type: ignore [union-attr]

        if self.dim == 3:
            dz = self.result("uz", at_nodes=True)
            summary += f"\n\nUz max = {dz.max():.2e}"  # type: ignore [union-attr]
            summary += f"\nUz min = {dz.min():.2e}"  # type: ignore [union-attr]

        return summary

    def results_displacement_matrix(self) -> _types.FloatArray:
        nn = self.mesh.num_nodes
        space = self._get_function_space()
        coord = space.get_mesh_values(self.displacement, self.dim)
        dim = coord.shape[1]

        displacement_matrix = np.zeros((nn, 3))
        displacement_matrix[:, :dim] = coord

        return displacement_matrix
