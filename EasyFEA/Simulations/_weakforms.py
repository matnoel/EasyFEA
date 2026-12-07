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
from .Problem._terms import Term
from .Problem._problem_type import ProblemType


class WeakForms(_Simu):
    r"""Generic weak-form simulation.

    Assembles and solves a user-defined variational problem given directly as weak-form terms (bilinear and linear operators over the mesh), rather than a fixed physics. Supports static, transient and dynamic time schemes for linear or nonlinear (Newton-Raphson) problems — useful for custom PDEs and rapid prototyping.
    """

    U = ProblemType("weakForm")
    """the field's problem"""

    problemTypes = (U,)
    dofFields = {U: ("u", "v", "a")}

    def __init__(
        self,
        mesh: "Mesh",
        model: models.WeakForms,
        folder: str = "",
        isNonLinear=False,
        tolConv=1e-5,
        maxIter=20,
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
        isNonLinear : bool, optional
            If True, the simulation is non linear. Defaults to False.
        tolConv : float, optional
            threshold used to check convergence, by default 1e-5
        maxIter : int, optional
            Maximum iterations for convergence, by default 20
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """

        assert isinstance(model, models.WeakForms), "model must be a weakf form manager"
        super().__init__(mesh, model, folder, verbosity)

        if isNonLinear:
            self.Solver_Set_Nonlinear_Strategy(
                Newton(abs_tol=tolConv, max_iter=maxIter)
            )

    def _Check_dim_mesh_material(self) -> None:
        pass

    def Get_unknowns(self, problemType=None) -> list[str]:

        dof_n = self.weakForms.field.num_dofs_per_node

        if dof_n == 1:
            return ["u"]
        elif 1 < dof_n <= 3:
            dofs = ["x", "y", "z"]
            return [dofs[d] for d in range(dof_n)]
        else:
            raise ValueError("Unknown dof_n configuration.")

    def Results_nodeFields_elementFields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodesField = [
            name
            for role, name in zip("uva", self.dofFields[self.U])
            if role in self.timeScheme.roles
        ]
        elementsField: list[str] = []
        return nodesField, elementsField

    @property
    def weakForms(self) -> models.WeakForms:
        """Weak form manager."""
        return self.model  # type: ignore [return-value]

    @property
    def u(self) -> _types.FloatArray:
        """node field u."""
        return self._Get_u_n(self.problemType)

    @property
    def v(self) -> _types.FloatArray:
        """node field v = dudt"""
        return self._Get_v_n(self.problemType)

    @property
    def a(self) -> _types.FloatArray:
        """node field a = d2udt2"""
        return self._Get_a_n(self.problemType)

    @property
    def thickness(self) -> float:
        """The weak form's own thickness, keyed on the **ambient** dimension: a form written on a surface embedded in 3D integrates over that surface already, so nothing is left to scale."""
        return 1.0 if self.mesh.in_dim == 3 else self.weakForms.thickness

    def Get_terms(self, x: UnknownValues, problemType=None) -> list[Term]:
        """One term per form the user supplied; :func:`~EasyFEA.Simulations.Problem._terms.Integrate_terms` applies :py:attr:`thickness` to each.

        The K/C/M forms declare no ``R``, so they are linear: b takes ``-K·u_t`` / ``-C·v_t`` / ``-M·a_t`` from them. ``compute_f`` is a load, hence the ``F`` slot.
        """
        weakForms = self.weakForms

        groupElem = weakForms.field.group_elem
        meshGroups = [
            meshGroup
            for meshGroup, spaceGroup in self.__Get_partners().items()
            if groupElem is meshGroup or groupElem is spaceGroup
        ]
        if not meshGroups:
            raise ValueError(
                "The field is not on a group of the simulation's mesh: create it from this mesh, after _with_function_space."
            )

        forms = {
            "K": weakForms.compute_k,
            "C": weakForms.compute_c,
            "M": weakForms.compute_m,
            "F": weakForms.compute_f,
        }

        return [
            Term(slot, self.__Integrate, groupElem=meshGroups[0], form=form)
            for slot, form in forms.items()
            if form is not None
        ]

    def __Get_partners(self) -> dict[_GroupElem, _GroupElem]:
        """The group the field's space puts on each main-dimension group of the mesh."""
        dim = self.mesh.dim
        space = self._Get_FunctionSpace()
        return dict(
            zip(self.mesh.get_list_group_elem(dim), space.get_list_group_elem(dim))
        )

    def __Integrate(self, groupElem: _GroupElem, form: _Form) -> np.ndarray | None:
        """Integrates one weak form over a group of the field's space, None on a group other than the field's (PRISM18 + HEXA27 would repeat the same values).

        ``weakForms.field`` stands for its group's elements in the space: on a mesh group of a non-isoparametric space, the form runs on a field of the partner.
        """
        field = self.weakForms.field
        if groupElem is not field.group_elem:
            if self.__Get_partners().get(field.group_elem) is not groupElem:
                return None
            field = Field(groupElem, field.num_dofs_per_node, field.matrix_type)

        tic = Tic()
        values_e = form.integrate_e(field)
        tic.tac("Matrix", "Integrate the weak form.", self._verbosity)
        return values_e

    def Results_displacement_matrix(self) -> _types.FloatArray:

        dof_n = self.weakForms.field.num_dofs_per_node
        Nn = self.mesh.num_nodes
        displacement_matrix = np.zeros((Nn, 3))

        if dof_n == 1:
            pass
        elif 1 < dof_n <= 3:
            coord = self._Get_FunctionSpace().get_mesh_values(self.u, dof_n)
            dim = coord.shape[1]
            displacement_matrix[:, :dim] = coord
        else:
            raise ValueError("Unknown dof_n configuration.")

        return displacement_matrix
