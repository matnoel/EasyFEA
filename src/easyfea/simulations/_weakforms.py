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
from ..fem import Field, _GroupElem, _Form

# models
from .. import models

# simu
from ..solvers import Newton
from ._simu import _Simu, UnknownValues
from .problem._terms import Term
from .problem._problem_type import ProblemType


class WeakForms(_Simu):
    r"""Generic weak-form simulation.

    Assembles and solves a user-defined variational problem given directly as weak-form terms (bilinear and linear operators over the mesh), rather than a fixed physics. Supports static, transient and dynamic time schemes for linear or nonlinear (Newton-Raphson) problems — useful for custom PDEs and rapid prototyping.
    """

    U = ProblemType("weakForm")
    """the field's problem"""

    problem_types = (U,)
    dict_dof_fields = {U: ("u", "v", "a")}

    def __init__(
        self,
        mesh: "Mesh",
        model: models.WeakForms,
        folder: str = "",
        is_nonlinear=False,
        tol_conv=1e-5,
        max_iter=20,
        verbosity=False,
    ):
        """Creates a thermal simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        model : WeakForms
            The model used.
        folder : str, optional
            save folder, by default "".
        is_nonlinear : bool, optional
            If True, the simulation is non linear. Defaults to False.
        tol_conv : float, optional
            threshold used to check convergence, by default 1e-5
        max_iter : int, optional
            Maximum iterations for convergence, by default 20
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """

        assert isinstance(model, models.WeakForms), "model must be a weakf form manager"
        super().__init__(mesh, model, folder, verbosity)

        if is_nonlinear:
            self.set_solver_nonlinear_strategy(
                Newton(abs_tol=tol_conv, max_iter=max_iter)
            )

    def _check_dim_mesh_material(self) -> None:
        pass

    def get_unknowns(self, problem_type=None) -> list[str]:

        dpn = self.weak_forms.field.num_dofs_per_node

        if dpn == 1:
            return ["u"]
        elif 1 < dpn <= 3:
            dofs = ["x", "y", "z"]
            return [dofs[d] for d in range(dpn)]
        else:
            raise ValueError("Unknown dpn configuration.")

    def get_results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = [
            name
            for role, name in zip("uva", self.dict_dof_fields[self.U])
            if role in self.time_scheme.roles
        ]
        elements_field: list[str] = []
        return nodes_field, elements_field

    @property
    def weak_forms(self) -> models.WeakForms:
        """Weak form manager."""
        return self.model  # type: ignore [return-value]

    @property
    def u(self) -> _types.FloatArray:
        """node field u."""
        return self._get_u(self.problem_type)

    @property
    def v(self) -> _types.FloatArray:
        """node field v = dudt"""
        return self._get_v(self.problem_type)

    @property
    def a(self) -> _types.FloatArray:
        """node field a = d2udt2"""
        return self._get_a(self.problem_type)

    @property
    def thickness(self) -> float:
        """The weak form's own thickness, keyed on the **ambient** dimension: a form written on a surface embedded in 3D integrates over that surface already, so nothing is left to scale."""
        return 1.0 if self.mesh.in_dim == 3 else self.weak_forms.thickness

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        """One term per form the user supplied; :func:`~easyfea.simulations.problem._terms.integrate_terms` applies :py:attr:`thickness` to each.

        The K/C/M forms declare no ``R``, so they are linear: b takes ``-K·u_t`` / ``-C·v_t`` / ``-M·a_t`` from them. ``compute_f`` is a load, hence the ``F`` slot.
        """
        weak_forms = self.weak_forms

        group_elem = weak_forms.field.group_elem
        list_mesh_group_elem = [
            mesh_group
            for mesh_group, space_group in self.__get_partners().items()
            if group_elem is mesh_group or group_elem is space_group
        ]
        if not list_mesh_group_elem:
            raise ValueError(
                "The field is not on a group of the simulation's mesh: create it from this mesh, after _with_function_space."
            )

        forms = {
            "K": weak_forms.compute_k,
            "C": weak_forms.compute_c,
            "M": weak_forms.compute_m,
            "F": weak_forms.compute_f,
        }

        return [
            Term(slot, self.__integrate, group_elem=list_mesh_group_elem[0], form=form)
            for slot, form in forms.items()
            if form is not None
        ]

    def __get_partners(self) -> dict[_GroupElem, _GroupElem]:
        """The group the field's space puts on each main-dimension group of the mesh."""
        dim = self.mesh.dim
        space = self._get_function_space()
        return dict(
            zip(self.mesh.get_list_group_elem(dim), space.get_list_group_elem(dim))
        )

    def __integrate(self, group_elem: _GroupElem, form: _Form) -> np.ndarray | None:
        """Integrates one weak form over a group of the field's space, None on a group other than the field's (PRISM18 + HEXA27 would repeat the same values).

        ``weak_forms.field`` stands for its group's elements in the space: on a mesh group of a non-isoparametric space, the form runs on a field of the partner.
        """
        field = self.weak_forms.field
        if group_elem is not field.group_elem:
            if self.__get_partners().get(field.group_elem) is not group_elem:
                return None
            field = Field(group_elem, field.num_dofs_per_node, field.matrix_type)

        tic = Tic()
        values_e = form.integrate_over_elements(field)
        tic.tac("Matrix", "Integrate the weak form.", self._verbosity)
        return values_e

    def get_results_displacement_matrix(self) -> _types.FloatArray:

        dpn = self.weak_forms.field.num_dofs_per_node
        nn = self.mesh.num_nodes
        displacement_matrix = np.zeros((nn, 3))

        if dpn == 1:
            pass
        elif 1 < dpn <= 3:
            coord = self._get_function_space().get_mesh_values(self.u, dpn)
            dim = coord.shape[1]
            displacement_matrix[:, :dim] = coord
        else:
            raise ValueError("Unknown dpn configuration.")

        return displacement_matrix
