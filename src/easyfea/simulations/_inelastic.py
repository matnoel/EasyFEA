# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

from ..utilities import Tic, _types

if TYPE_CHECKING:
    from ..fem import Mesh
from ..fem import MatrixType, FeArray, Kinematics, operators, _GroupElem

from ._utils import (
    get_result_strain_or_stress_field,
    get_stress_names,
    get_strain_names,
)
from ..models.inelastic._behavior import _Behavior

from ..solvers import Newton
from ._simu import _Simu, UnknownValues
from .problem._terms import Term
from .problem._problem_type import ProblemType


class Inelastic(_Simu):
    r"""Quasi-static mechanics :math:`\diver{\Sig} + \fb = 0` by Newton-Raphson, the stress coming from a :class:`~easyfea.models.inelastic._Behavior`.

    A converged :meth:`Solve` is a step: it commits the internal variables, which the next step integrates from and :meth:`Result` reads; :meth:`save_iter` only records them.
    """

    U = ProblemType("displacement")
    """the displacement problem"""

    problem_types = (U,)
    dict_dof_fields = {U: ("displacement",)}

    def __init__(
        self,
        mesh: "Mesh",
        model: _Behavior,
        folder: str = "",
        verbosity: bool = False,
        abs_tol: float = 1e-6,
        rel_tol: float = 1e-10,
        inc_tol: float = 1e-11,
        max_iter: int = 20,
    ):
        assert isinstance(model, _Behavior), "model must be a _Behavior"
        super().__init__(mesh, model, folder, verbosity)

        self.set_solver_nonlinear_strategy(
            Newton(
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                inc_tol=inc_tol,
                max_iter=max_iter,
            )
        )

        self.__dt = 0.0

    @property
    def dt(self) -> float:
        """Time increment passed to the behavior."""
        return self.__dt

    @dt.setter
    def dt(self, value: float) -> None:
        assert value >= 0.0, "dt must be >= 0"
        self.__dt = value

    @property
    def _external_names(self) -> tuple[str, ...]:
        return self.material.external_names

    @property
    def material(self) -> _Behavior:
        return self.model  # type: ignore[return-value]

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field, [uxi, uyi, (uzi), ...]."""
        return self._get_u(self.problem_type)

    def get_unknowns(self, problem_type=None) -> list[str]:
        return {2: ["x", "y"], 3: ["x", "y", "z"]}[self.dim]

    def get_results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        elements_field = ["Svm", "stress", "strain"] if details else ["Svm", "stress"]
        available = self.get_results_available()
        elements_field = [f for f in elements_field if f in available]
        return ["displacement", *self.material.external_names], elements_field

    # --------------------------------------------------------------------------
    # Integration
    # --------------------------------------------------------------------------

    def __get_internals(self, group_elem: _GroupElem) -> dict[str, FeArray]:
        """The internal variables committed at the last converged solve, virgin before any."""
        internals = self._state.dict_internals
        if not internals:
            nq = group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
            return self.material.create_virgin_internals_at_quadrature_points(
                group_elem.num_elements, nq
            )
        internal = internals.get(group_elem.elem_type)
        # they could be projected onto the new mesh instead
        assert internal is not None, (
            "the internal variables cannot follow a mesh change"
        )
        return internal

    def __get_solved_externals(self) -> dict[str, _types.FloatArray]:
        return self._state.get_solved_externals(self._external_names)

    def __interpolate_externals(
        self, group_elem: _GroupElem, external: dict[str, _types.FloatArray]
    ) -> dict[str, FeArray.FeArrayALike]:
        """The nodal ``external``, interpolated at the quadrature points."""
        # they could be interpolated onto the new mesh instead
        assert all(v.size == group_elem.num_nodes for v in external.values()), (
            "the external variables cannot follow a mesh change - set them again"
        )
        return {
            name: group_elem.interpolate_at_quadrature_points(v, MatrixType.RIGI)
            for name, v in external.items()
        }

    def __integrate(
        self, u: _types.FloatArray, group_elem: _GroupElem
    ) -> tuple[FeArray, FeArray, dict[str, FeArray]]:
        return self.material.integrate(
            Kinematics(group_elem, u),
            self.__get_internals(group_elem),
            self.__dt,
            **self.__interpolate_externals(group_elem, self._state.dict_next_externals),
        )

    def _compute_epsilon(self) -> dict[_GroupElem, FeArray]:
        """Total strain (ne, nq, 6) per group, under the committed internal state."""
        u = self._get_node_values(values=self.displacement)
        return {
            group_elem: self.material.compute_epsilon_3d(
                Kinematics(group_elem, u), self.__get_internals(group_elem)
            )
            for group_elem in self._get_list_group_elem()
        }

    def _compute_sigma(
        self, matrix_type: MatrixType = MatrixType.RIGI
    ) -> dict[_GroupElem, FeArray]:
        """Stress (ne, nq, 6) per group, under the committed internal state."""
        assert matrix_type == MatrixType.RIGI, (
            "the internal state lives at the rigi points"
        )
        u = self._get_node_values(values=self.displacement)
        return {
            group_elem: self.material.compute_sigma_3d(
                Kinematics(group_elem, u, matrix_type),
                self.__get_internals(group_elem),
                **self.__interpolate_externals(
                    group_elem, self.__get_solved_externals()
                ),
            )
            for group_elem in self._get_list_group_elem()
        }

    def _compute_trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        u = self._get_node_values(values=self.displacement)
        return {
            group_elem: self.__integrate(u, group_elem)[2]
            for group_elem in self._get_list_group_elem()
        }

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        """One term: the tangent ``∫BᵀC_alg B`` and the internal force ``∫Bᵀσ``."""
        u_t, _, _ = self._get_trial_fields_at_t(self.U, x)
        return [Term("KR", self.__assemble, u=u_t)]

    def __assemble(
        self,
        group_elem: _GroupElem,
        u: _types.FloatArray,
        matrix_type: MatrixType = MatrixType.RIGI,
    ) -> tuple[np.ndarray, np.ndarray]:
        sigma_e_q, C_e_q, _ = self.__integrate(u, group_elem)

        tic = Tic()
        K_e = operators.bilinear.linearized_elasticity(
            group_elem, C_e_q, matrix_type=matrix_type
        )
        R_e = operators.linear.internal_force(
            group_elem, sigma_e_q, matrix_type=matrix_type
        )
        tic.tac("Matrix", f"Construct K_e and R_e ({group_elem.elem_type})", False)
        return K_e, R_e

    # --------------------------------------------------------------------------
    # Results
    # --------------------------------------------------------------------------

    def __get_scalar_states(self) -> list[str]:
        virgin = self.material.create_virgin_internals_at_quadrature_points(1, 1)
        return [name for name, v in virgin.items() if v.shape == (1, 1)]

    def get_results_available(self) -> list[str]:
        results = [
            *super().get_results_available(),
            *get_stress_names(self.material),
            *get_strain_names(self.material),
        ]
        # scalar internal variables are plottable
        results.extend(self.__get_scalar_states())
        results.extend(self.material.external_names)
        return results

    def _get_result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float:
        if result in self.material.external_names:
            values = self.__get_solved_externals()[result]
            return self._get_results_from_nodes(values, at_nodes)

        elif result in self.__get_scalar_states():
            values_e = np.concatenate(
                [
                    np.mean(self.__get_internals(group_elem)[result], axis=1)
                    for group_elem in self._get_list_group_elem()
                ]
            )
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in get_stress_names(self.material):
            values_e = get_result_strain_or_stress_field(self._compute_sigma(), result)
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in get_strain_names(self.material):
            values_e = get_result_strain_or_stress_field(
                self._compute_epsilon(), result
            )
            return self._get_results_from_elements(values_e, at_nodes)

        else:
            return super()._get_result(result, at_nodes)

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        nn = self.mesh.num_nodes
        matrix = np.zeros((nn, 3))
        space = self._get_function_space()
        matrix[:, : self.dim] = space.get_mesh_values(self.displacement, self.dim)
        return matrix
