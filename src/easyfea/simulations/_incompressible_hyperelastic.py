# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information


import numpy as np

from ..fem import (
    ElemType,
    FeArray,
    Kinematics,
    Mesh,
    MatrixType,
    operators,
    _GroupElem,
)
from ..models.hyperelastic._laws import _HyperElastic
from ..utilities import _types
from ..solvers import Newton
from .problem._problem_type import ProblemType
from ._simu import _Simu, UnknownValues
from .problem._terms import Term
from ._utils import (
    result_strain_or_stress_field_e,
    stress_names,
    strain_names,
    _field_per_group_elem,
)


class IncompressibleHyperElastic(_Simu):
    r"""Perfectly incompressible hyperelastic simulation: displacement and pressure solved by one Newton over ``[u | p]``, on the Taylor–Hood pair derived from u's space (TRI6/TRI3, QUAD9/QUAD4, TETRA10/TETRA4, HEXA27/HEXA8, PRISM18/PRISM6), static, with a direct solver.

    .. math::
        \Sb = \dpartial{W}{\eb} - p \, J \, \Cb^{-1}, \qquad \int_{\Omega_0} q \, (1 - J) \, \dO = 0 \quad \forall \, q

    :math:`p` is a Lagrange multiplier, positive in compression; it is the hydrostatic pressure only with a decoupled law. It is computed, never prescribed: when the whole boundary has prescribed normal displacement its constant mode is pinned and it has zero mean.

    A law with a non-zero bulk term is refused: set its ``K`` to 0. So is a viscosity or an active stress: this simulation is static and elastic. A law without a bulk term that is not decoupled (``SaintVenantKirchhoff``, ``HolzapfelOgden`` with ``K = 0``) is accepted, and :math:`p` is then not the hydrostatic pressure. ``AutoDiff`` is not checked: write its ``W`` without a bulk term.

    The simulation works on a copy of the given mesh that carries p's space, ``simu.mesh``: node ids are the same, moves of the given mesh do not reach it. For P2 u on a linear mesh, ``mesh._with_function_space(IncompressibleHyperElastic.U, order=2)`` first.
    """

    U = ProblemType("displacement")
    """the displacement problem"""

    P = ProblemType("pressure")
    """the pressure problem, on the vertices of every main-dimension element"""

    problem_types = (U, P)
    dict_dof_fields = {U: ("displacement",), P: ("pressure",)}

    def __init__(
        self,
        mesh: Mesh,
        model: _HyperElastic,
        folder: str = "",
        abs_tol: float = 1e-6,
        rel_tol: float = 1e-10,
        inc_tol: float = 1e-11,
        max_iter: int = 20,
        verbosity: bool = False,
    ):
        """Creates an incompressible simulation; ``matrix_type`` defaults to ``MatrixType.MASS``, ``RIGI`` integrating the coupling too low on curved tetrahedra to keep the constant p a mode."""
        if not isinstance(model, _HyperElastic):
            raise TypeError("model must be a hyperelastic law.")
        for name in model._volumetric_parameters:
            if np.any(getattr(model, name) != 0):
                raise ValueError(
                    f"{type(model).__name__} has a bulk term, which locks against the pressure: set {name} to 0."
                )
        if model.eta != 0 or np.any(model.active_stress != 0):
            raise ValueError(
                "This simulation is static and elastic: set eta and active_stress to 0."
            )
        super().__init__(mesh, model, folder, verbosity)
        self.solver_set_nonlinear_strategy(
            Newton(abs_tol=abs_tol, rel_tol=rel_tol, inc_tol=inc_tol, max_iter=max_iter)
        )
        self.matrix_type = MatrixType.MASS

    @property
    def mesh(self) -> Mesh:
        """simulation's mesh, carrying p's space."""
        return _Simu.mesh.fget(self)  # type: ignore [attr-defined]

    @mesh.setter
    def mesh(self, mesh: Mesh) -> None:
        _Simu.mesh.fset(self, self.__with_pressure_space(mesh))  # type: ignore [attr-defined]

    def __with_pressure_space(self, mesh: Mesh) -> Mesh:
        """New mesh with p on the vertices of `mesh`'s main-dimension elements; raises when u has no stable pressure space or p already has another one."""
        dim = mesh.dim
        if dim == 1:
            raise ValueError("u/p needs a 2D or 3D mesh: J = 1 makes a 1D mesh rigid.")
        space_u = mesh._get_function_space(self.U)
        space_p = mesh._get_function_space(self.P)
        for group_elem, u_group, p_group in zip(
            mesh.get_list_group_elem(dim),
            space_u.get_list_group_elem(dim),
            space_p.get_list_group_elem(dim),
        ):
            elem_type = u_group.elem_type
            if elem_type not in (
                ElemType.TRI6,
                ElemType.QUAD9,
                ElemType.TETRA10,
                ElemType.HEXA27,
                ElemType.PRISM18,
            ):
                raise ValueError(
                    f"no stable pressure space for u on {elem_type}; use "
                    "mesh._with_function_space(simulations.IncompressibleHyperElastic.U, order=2)."
                )
            if p_group is not group_elem and p_group.order != 1:
                raise ValueError(
                    f"The mesh carries another pressure space, {p_group.elem_type}: "
                    f"u on {elem_type} takes p on its vertices."
                )
        return mesh._with_function_space(self.P, 1)

    # --------------------------------------------------------------------------
    # General
    # --------------------------------------------------------------------------

    def _get_monolithic_problems(self) -> list[tuple[ProblemType, ...]]:
        return [(self.U, self.P)]

    def get_unknowns(self, problem_type: ProblemType | None = None) -> list[str]:
        if problem_type == self.P:
            return ["p"]
        return ["x", "y", "z"][: self.dim]

    @property
    def matrix_type(self) -> MatrixType:
        """Integration rule the tangent and internal force are built at."""
        return self.__matrix_type

    @matrix_type.setter
    def matrix_type(self, value: MatrixType) -> None:
        self.__matrix_type = value
        self.need_update()

    @property
    def material(self) -> _HyperElastic:
        """hyperelastic material"""
        return self.model  # type: ignore [return-value]

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement DOFs, [uxi, uyi, uzi, ...]."""
        return self._get_u(self.U)

    @property
    def pressure(self) -> _types.FloatArray:
        """Pressure DOFs, one per vertex."""
        return self._get_u(self.P)

    def add_dirichlet(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problem_type: ProblemType | None = None,
        description: str = "",
    ) -> None:
        if problem_type == self.P or "p" in unknowns:
            raise ValueError("p is computed: apply a load or a displacement.")
        super().add_dirichlet(
            nodes,
            values,
            unknowns,
            problem_type,
            description,
        )

    # --------------------------------------------------------------------------
    # Solve
    # --------------------------------------------------------------------------

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        u, p = self.U, self.P
        # the constraint's term carries p's equation too
        if problem_type == p:
            return []
        u_t, _, _ = self._get_trial_fields_at_t(u, x)
        p_t, _, _ = self._get_trial_fields_at_t(p, x)
        return [
            Term("KR", self.__stress, u=u_t),
            Term(
                "KRKKR",
                self.__mixed_incompressibility,
                u=u_t,
                p=p_t,
                problem_types=(
                    (u, u),
                    u,
                    (u, p),
                    (p, u),
                    p,
                ),
            ),
        ]

    def __kinematics(
        self, group_elem: _GroupElem, u: _types.FloatArray, matrix_type: MatrixType
    ) -> Kinematics:
        """Kinematics of u's group `group_elem` at node values `u`, at the explicit rule p is sampled at too."""
        rule = self._get_function_space(self.U).get_rule(group_elem, matrix_type)
        return Kinematics(group_elem, u, rule)  # type: ignore [arg-type]

    def __stress(
        self, group_elem: _GroupElem, u: _types.FloatArray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``∂W/∂e``: tangent and internal force on u's group, guarded against an inverted element."""
        kinematics = Kinematics(group_elem, u, self.matrix_type)
        assert kinematics.compute_j().min() > 0, "det(F) < 0 - reduce load steps"
        return operators.nonlinear.second_piola_kirchhoff_stress_tensor(
            self.material, kinematics
        )

    def __mixed_incompressibility(
        self,
        group_elem: _GroupElem,
        p_group: _GroupElem,
        u: _types.FloatArray,
        p: _types.FloatArray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``∫ p (1 − J) dΩ`` at `u`, `p`: both equations' tangents and residuals."""
        return operators.nonlinear.mixed_incompressibility(
            self.__kinematics(group_elem, u, self.matrix_type), p_group, p
        )

    # --------------------------------------------------------------------------
    # Results
    # --------------------------------------------------------------------------

    def results_available(self) -> list[str]:
        return [
            *super().results_available(),
            *stress_names(self.material, "piola_kirchhoff"),
            *strain_names(self.material, "green_lagrange"),
            "strain_energy",
            "strain_energy_e",
            "J",
        ]

    def _result(self, result: str, at_nodes: bool = True) -> _types.FloatArray | float:
        if result in stress_names(self.material, "piola_kirchhoff"):
            field = self._compute_second_piola_kirchhoff()
            values_e = result_strain_or_stress_field_e(field, result)
        elif result in strain_names(self.material, "green_lagrange"):
            field = self._compute_green_lagrange()
            values_e = result_strain_or_stress_field_e(field, result)
        elif result == "strain_energy":
            return self._compute_w()
        elif result == "strain_energy_e":
            values_e = np.asarray(self._compute_w(False))
        elif result == "J":
            values_e = self._compute_j()
        else:
            return super()._result(result, at_nodes)
        return self._results_from_elements(values_e, at_nodes)

    def __solved_kinematics(
        self, group_elem: _GroupElem, matrix_type: MatrixType | None = None
    ) -> Kinematics:
        """:meth:`__Kinematics` at the solved displacement, at ``self.matrix_type`` by default."""
        u = self._get_function_space(self.U).get_node_values(
            self.displacement, self.dim
        )
        return self.__kinematics(group_elem, u, matrix_type or self.matrix_type)

    def _compute_w(
        self, return_scalar: bool = True, matrix_type: MatrixType = MatrixType.RIGI
    ) -> float | np.ndarray:
        r"""Hyperelastic strain energy :math:`\int_{\Omega_0} W \, \dO`, a float, or per element (ne,)."""
        list_W = []
        space_u = self._get_function_space(self.U)
        for group_elem in space_u.get_list_group_elem():
            kinematics = self.__solved_kinematics(group_elem, matrix_type)
            wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
            W_e_q: FeArray = wj_e_q * self.material.compute_w(kinematics)
            list_W.append(self.thickness * W_e_q.integrate())
        if not return_scalar:
            return np.concatenate(list_W)
        return float(self.mesh._sum_on_owned_elements_e(list_W))

    def _compute_j(self, matrix_type: MatrixType | None = None) -> _types.FloatArray:
        """Mean of det(F) on each element (ne,), at ``self.matrix_type`` by default."""
        space_u = self._get_function_space(self.U)
        return np.concatenate(
            [
                self.__solved_kinematics(group_elem, matrix_type).compute_j().mean(1)
                for group_elem in space_u.get_list_group_elem()
            ]
        )

    def _compute_green_lagrange(
        self, matrix_type: MatrixType | None = None
    ) -> FeArray.FeArrayALike | dict:
        """Green-Lagrange strain (ne, nq, 6) in Kelvin-Mandel form, at ``self.matrix_type`` by default: an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        space_u = self._get_function_space(self.U)
        return _field_per_group_elem(
            lambda group_elem: self.material.compute_epsilon_3d(
                self.__solved_kinematics(group_elem, matrix_type)
            ),
            space_u.get_list_group_elem(),
        )

    def _compute_second_piola_kirchhoff(
        self, matrix_type: MatrixType | None = None
    ) -> FeArray.FeArrayALike | dict:
        """Total second Piola-Kirchhoff stress ``∂W/∂e − p J C⁻¹`` (ne, nq, 6), at ``self.matrix_type`` by default: an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        space_u = self._get_function_space(self.U)
        space_p = self._get_function_space(self.P)
        list_group_elem = space_u.get_list_group_elem()
        p_groups = dict(zip(list_group_elem, space_p.get_list_group_elem()))

        def S_e_q(group_elem: _GroupElem) -> FeArray.FeArrayALike:
            kinematics = self.__solved_kinematics(group_elem, matrix_type)
            p_e_q = p_groups[group_elem].interpolate_e_q(
                space_p.get_node_values(self.pressure, 1), kinematics.matrix_type
            )
            return self.material.compute_sigma_3d(kinematics, p_e_q)

        return _field_per_group_elem(S_e_q, list_group_elem)

    def results_displacement_matrix(self) -> _types.FloatArray:
        space_u = self._get_function_space(self.U)
        values = space_u.get_mesh_values(self.displacement, self.dim)
        matrix = np.zeros((self.mesh.num_nodes, 3))
        matrix[:, : self.dim] = values
        return matrix

    def results_node_fields_element_fields(
        self, details: bool = False
    ) -> tuple[list[str], list[str]]:
        elements_field = ["green_lagrange"] if details else []
        return ["displacement", "pressure"], [*elements_field, "piola_kirchhoff"]
