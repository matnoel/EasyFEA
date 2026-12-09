# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

# utilities
from ..utilities import _types

# fem
if TYPE_CHECKING:
    from ..fem import Mesh
from ..fem import operators

# models
from .. import models

# simu
from ._simu import _Simu, UnknownValues
from .problem._terms import Term
from .problem._problem_type import ProblemType


class Thermal(_Simu):
    r"""Heat-transfer (thermal) simulation.

    Solves the steady-state or transient temperature field driven by conduction, a volumetric source and Neumann/Dirichlet conditions, in 1D/2D/3D. Transient analyses use the parabolic time scheme. Material behavior (conductivity ``k`` and heat capacity ``ρc``) is supplied by a thermal model.

    Strong form:

    .. math::
        \diver q + \rho \, c \, \dot{t} &= r && \quad \text{in } \Omega, \\
        % 
        q &= -k \, \nabla t && \quad \text{in } \Omega, \\
        % 
        q \cdot \nb &= -q_n && \quad \text{on } \partial\Omega_q, \\
        % 
        t &= t_D && \quad \text{on } \partial\Omega_t,

    Weak form:

    .. math::
        \int_\Omega k \, \nabla t \cdot \nabla \delta t \, \dO +
        \int_\Omega \rho \, c \, \dot{t} \, \delta t \, \dO =
        \int_{\partial\Omega_q} q_n \, \delta t \, \dS +
        \int_{\partial\Omega_t} r \, \delta t \, \dO \quad \forall \, \delta t \in V

    """

    T = ProblemType("thermal")
    """the temperature problem"""

    problem_types = (T,)
    dict_dof_fields = {T: ("thermal", "thermal_rate")}

    def __init__(
        self, mesh: "Mesh", model: models.Thermal, folder: str = "", verbosity=False
    ):
        """Creates a thermal simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        model : IModel
            The model used.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """

        assert isinstance(model, models.Thermal), "model must be a thermal model"
        super().__init__(mesh, model, folder, verbosity)

    def get_unknowns(self, problem_type=None) -> list[str]:
        return ["t"]

    def _check_dim_mesh_material(self) -> None:
        pass

    def get_results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = [
            name
            for role, name in zip("uv", self.dict_dof_fields[self.T])
            if role in self.time_scheme.roles
        ]
        elements_field: list[str] = []
        return nodes_field, elements_field

    @property
    def thermal_model(self) -> models.Thermal:
        """Thermal simulation model."""
        return self.model  # type: ignore [return-value]

    @property
    def thermal(self) -> _types.FloatArray:
        """Scalar temperature field.\n
        [ti, ....]"""
        return self._get_u(self.problem_type)

    @property
    def thermal_rate(self) -> _types.FloatArray:
        """Time derivative of the scalar temperature field.\n
        [d(ti)/dt, ....]"""
        return self._get_v(self.problem_type)

    @property
    def thickness(self) -> float:
        """The model thickness on a 2D mesh, 1 otherwise."""
        return self.thermal_model.thickness if self.mesh.dim == 2 else 1.0

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        thermal_model = self.thermal_model

        return [
            # conductivity
            Term(
                "K",
                operators.bilinear.grad_u_grad_v,
                coef=thermal_model.k,
                constant=True,
            ),
            # reaction
            Term(
                "C",
                operators.bilinear.uv,
                coef=self.rho * thermal_model.c,
                num_dofs_per_node=1,
                constant=True,
            ),
        ]
