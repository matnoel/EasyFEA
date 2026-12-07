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
    result_strain_or_stress_field_e,
    stress_names,
    strain_names,
    _field_per_group_elem,
)
from ..models.inelastic._behavior import _Behavior

from ..solvers import Newton
from ._simu import _Simu, UnknownValues
from .problem._terms import Term
from .problem._problem_type import ProblemType


class InElastic(_Simu):
    r"""Quasi-static mechanics :math:`\diver{\Sig} + \fb = 0` by Newton-Raphson, the stress coming from a :class:`~EasyFEA.models.inelastic._Behavior`.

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

        self.solver_set_nonlinear_strategy(
            Newton(abs_tol=abs_tol, rel_tol=rel_tol, inc_tol=inc_tol, max_iter=max_iter)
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

    def results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        elements_field = ["Svm", "Stress", "Strain"] if details else ["Svm", "Stress"]
        available = self.results_available()
        elements_field = [f for f in elements_field if f in available]
        return ["displacement", *self.material.external_names], elements_field

    # --------------------------------------------------------------------------
    # Integration
    # --------------------------------------------------------------------------

    def __groups(self) -> list[_GroupElem]:
        """The groups of the displacement's space, which the integration hands `__Assemble` and the internal variables live on."""
        return self._get_function_space().get_list_group_elem(self.dim)

    def __node_values(self, u: _types.FloatArray) -> _types.FloatArray:
        return self._get_function_space().get_node_values(u, self.dim)

    def __internal_e_q(self, group_elem: _GroupElem) -> dict[str, FeArray]:
        """The internal variables committed at the last converged solve, virgin before any."""
        internals = self._state.dict_internals
        if not internals:
            Nq = group_elem.get_gauss(MatrixType.rigi).num_quadrature_points
            return self.material.virgin_internals_e_q(group_elem.num_elements, Nq)
        internal = internals.get(group_elem.elem_type)
        # they could be projected onto the new mesh instead
        assert internal is not None, (
            "the internal variables cannot follow a mesh change"
        )
        return internal

    def __solved_externals(self) -> dict[str, _types.FloatArray]:
        return self._state.solved_externals(self._external_names)

    def __external_e_q(
        self, group_elem: _GroupElem, external: dict[str, _types.FloatArray]
    ) -> dict[str, FeArray.FeArrayALike]:
        """The nodal ``external``, interpolated at the Gauss points."""
        # they could be interpolated onto the new mesh instead
        assert all(v.size == group_elem.num_nodes for v in external.values()), (
            "the external variables cannot follow a mesh change - set them again"
        )
        return {
            name: group_elem.interpolate_e_q(v, MatrixType.rigi)
            for name, v in external.items()
        }

    def __integrate(
        self, u: _types.FloatArray, group_elem: _GroupElem
    ) -> tuple[FeArray, FeArray, dict[str, FeArray]]:
        return self.material.integrate(
            Kinematics(group_elem, u),
            self.__internal_e_q(group_elem),
            self.__dt,
            **self.__external_e_q(group_elem, self._state.dict_next_externals),
        )

    def _compute_epsilon(
        self, matrix_type: MatrixType = MatrixType.rigi
    ) -> FeArray.FeArrayALike | dict:
        """Total strain (Ne, Nq, 6) under the committed internal state: an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        return _field_per_group_elem(
            lambda group_elem: self.material.compute_epsilon_3d(
                Kinematics(
                    group_elem, self.__node_values(self.displacement), matrix_type
                ),
                self.__internal_e_q(group_elem),
            ),
            self.__groups(),
        )

    def _compute_sigma(
        self, matrix_type: MatrixType = MatrixType.rigi
    ) -> FeArray.FeArrayALike | dict:
        """Stress (Ne, Nq, 6) under the committed internal state: an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        assert matrix_type == MatrixType.rigi, (
            "the internal state lives at the rigi points"
        )
        return _field_per_group_elem(
            lambda group_elem: self.material.compute_sigma_3d(
                Kinematics(
                    group_elem, self.__node_values(self.displacement), matrix_type
                ),
                self.__internal_e_q(group_elem),
                **self.__external_e_q(group_elem, self.__solved_externals()),
            ),
            self.__groups(),
        )

    def _trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        u = self.__node_values(self.displacement)
        return {g: self.__integrate(u, g)[2] for g in self.__groups()}

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        """One term: the tangent ``∫BᵀC_alg B`` and the internal force ``∫Bᵀσ``."""
        u_t, _, _ = self._get_trial_fields_at_t(self.U, x)
        return [Term("KR", self.__assemble, u=u_t)]

    def __assemble(
        self,
        group_elem: _GroupElem,
        u: _types.FloatArray,
        matrix_type: MatrixType = MatrixType.rigi,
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

    def __scalar_states(self) -> list[str]:
        virgin = self.material.virgin_internals_e_q(1, 1)
        return [name for name, v in virgin.items() if v.shape == (1, 1)]

    def results_available(self) -> list[str]:
        results = [
            *super().results_available(),
            *stress_names(self.material),
            *strain_names(self.material),
        ]
        # scalar internal variables are plottable
        results.extend(self.__scalar_states())
        results.extend(self.material.external_names)
        return results

    def _result(self, result: str, at_nodes: bool = True) -> _types.FloatArray | float:
        if result in self.material.external_names:
            values = self.__solved_externals()[result]
            return self._results_from_nodes(values, at_nodes)

        elif result in self.__scalar_states():
            values_e = np.concatenate(
                [
                    np.mean(self.__internal_e_q(g)[result], axis=1)
                    for g in self.__groups()
                ]
            )
            return self._results_from_elements(values_e, at_nodes)

        elif result in stress_names(self.material):
            values_e = result_strain_or_stress_field_e(self._compute_sigma(), result)
            return self._results_from_elements(values_e, at_nodes)

        elif result in strain_names(self.material):
            values_e = result_strain_or_stress_field_e(self._compute_epsilon(), result)
            return self._results_from_elements(values_e, at_nodes)

        else:
            return super()._result(result, at_nodes)

    def results_displacement_matrix(self) -> _types.FloatArray:
        Nn = self.mesh.num_nodes
        matrix = np.zeros((Nn, 3))
        space = self._get_function_space()
        matrix[:, : self.dim] = space.get_mesh_values(self.displacement, self.dim)
        return matrix
