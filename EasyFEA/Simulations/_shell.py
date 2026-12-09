# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

# utilities
from ..Utilities import Terminal, _types
from ..Utilities._mpi import MPI_SIZE

# fem
if TYPE_CHECKING:
    from ..FEM import Mesh
from ..FEM import MatrixType

# models
from ..Models.Shell import Isotropic, Formulations

# simu
from ._simu import _Simu, UnknownValues
from .Problem._terms import Term
from .Problem._problem_type import ProblemType

_STRAINS = Formulations.ShellFormulation.STRAINS
_FORCES = Formulations.ShellFormulation.FORCES


class Shell(_Simu):
    r"""Linear flat-shell simulation: plates and shells embedded in 3D.

    Solves the static or dynamic response of a mid-surface mesh of ``QUAD4`` or ``TRI3`` elements, each carrying 6 dofs per node ``[u_x, u_y, u_z, \theta_x, \theta_y, \theta_z]`` in the global axes. Every element is flat in its own mid-surface frame, where it superimposes a membrane and a plate; the shell's ``formulation`` picks them:

    - ``Formulations.DKQ`` (default): ITW membrane with drilling rotations (Ibrahimbegović, Taylor & Wilson, 1990) + discrete-Kirchhoff plate DKQ (Batoz & Ben Tahar, 1982), thin shells, no transverse shear;
    - ``Formulations.MITC4``: the same membrane + Mindlin-Reissner plate MITC4 (Dvorkin & Bathe, 1984), transverse shear assumed from the edge mid-points, thick and thin shells without shear locking.
    - ``Formulations.DKT``, on triangles: the triangular membrane with drilling rotations of Allman (1984) + discrete-Kirchhoff triangle DKT (Batoz, Bathe & Ho, 1980), thin shells;
    - ``Formulations.MITC3``, on triangles: the same membrane + Mindlin-Reissner plate MITC3 (Lee & Bathe, 2004), transverse shear assumed from the mid-sides, thick shells.

    The normal rotation is a genuine dof of the membrane, stiff on its own: folded plates and shell/beam junctions need no artificial spring. The local matrices are rotated to the global axes block-diagonally, one :math:`3 \times 3` frame block per translation and per rotation triplet, as for the beams.

    Weak form, on the mid-surface :math:`\omega` of thickness :math:`t`:

    .. math::
        \int_\omega \left( t \, \Eps_m(\ub) : \Cbb : \Eps_m(\vb) + \frac{t^3}{12} \, \boldsymbol{\kappa}(\ub) : \Cbb : \boldsymbol{\kappa}(\vb) + k \, G \, t \, \boldsymbol{\gamma}(\ub) \cdot \boldsymbol{\gamma}(\vb) \right) d\omega + \int_\omega \rho \, t \, \ddot{\ub} \cdot \vb \, d\omega = \int_\omega \fb \cdot \vb \, d\omega \quad \forall \, \vb \in V

    with :math:`\Eps_m` the membrane strains, :math:`\boldsymbol{\kappa}` the curvatures, :math:`\boldsymbol{\gamma}` the transverse shear (MITC4 only), :math:`k` the shear correction factor and :math:`\Cbb` the plane-stress Hooke tensor.
    """

    U = ProblemType("displacement")
    """the displacement and rotation problem"""

    problemTypes = (U,)
    dofFields = {U: ("displacement", "speed", "accel")}

    def __init__(
        self,
        mesh: "Mesh",
        shell: Isotropic,
        folder: str = "",
        verbosity=False,
    ):
        """Creates a shell simulation.

        Parameters
        ----------
        mesh : Mesh
            mid-surface mesh of the formulation's elements (``QUAD4`` or ``TRI3``), flat or curved, in 2D or 3D.
        shell : Models.Shell.Isotropic
            shell material, thickness and formulation.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """

        if MPI_SIZE > 1:
            raise NotImplementedError(
                "Shell simulations are serial-only: run with EASYFEA_MPI=off."
            )
        if not isinstance(shell, Isotropic):
            raise TypeError("shell must be a Models.Shell.Isotropic.")

        super().__init__(mesh, shell, folder, verbosity)

    def _Check_dim_mesh_material(self) -> None:
        mesh = self.mesh
        if mesh.dim != 2:
            raise ValueError("A shell simulation needs a 2D (mid-surface) mesh.")
        topology = self.shell.formulation.topology
        for groupElem in mesh.Get_list_groupElem(2):
            if groupElem.elemType.topology != topology or groupElem.order != 1:
                raise NotImplementedError(
                    f"The shell's formulation works on first-order {topology} meshes, not {groupElem.elemType}."
                )

    def Get_unknowns(self, problemType=None) -> list[str]:
        return list(Formulations.ShellFormulation.UNKNOWNS)

    @property
    def shell(self) -> Isotropic:
        """shell material, thickness and formulation"""
        return self.model  # type: ignore [return-value]

    @property
    def inDim(self) -> int:
        return 3

    @property
    def thickness(self) -> float:
        """Always 1: the shell operators carry the thickness themselves (membrane in ``t``, bending in ``t³``), so the base rule scaling every 2D contribution by ``model.thickness`` does not apply."""
        return 1.0

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement and rotation vector field [uxi, uyi, uzi, rxi, ryi, rzi, ...]."""
        return self._Get_u_n(self.problemType)

    def Get_terms(self, x: UnknownValues, problemType=None) -> list[Term]:
        """The formulation's stiffness and consistent mass, on the mesh's 2D element groups."""
        shell = self.shell
        if np.ndim(self.rho) != 0:
            raise NotImplementedError("Shell elements take a scalar density rho.")
        formulation = shell.formulation
        return [
            Term(
                "K",
                formulation.Compute_K_e,
                dim=2,
                shearFactor=float(shell.shearFactor),
                **shell.Get_parameters(),
            ),
            Term(
                "M",
                formulation.Compute_M_e,
                dim=2,
                thickness=float(shell.thickness),
                rho=float(self.rho),
            ),
        ]

    # ----------------------------------------------
    # loads
    # ----------------------------------------------

    def add_surfLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problemType=None,
        description="",
    ) -> None:
        """Adds a load per unit area of the mid-surface, along the global axes ``x``, ``y``, ``z`` (or a distributed moment along ``rx``, ``ry``, ``rz``).

        Parameters
        ----------
        nodes : _types.IntArray
            nodes; the load acts on the elements whose nodes all belong to them.
        values : list
            floats, functions of the integration points ``f(x, y, z)`` or arrays of node values.
        unknowns : list[str]
            unknowns where values will be applied (e.g ['z'])
        problemType : ProblemType, optional
            problem type, the simulation's by default
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Uniform pressure of 1 kPa downwards on the whole shell:

        >>> simu.add_surfLoad(mesh.nodes, [-1e3], ["z"])
        """
        if len(nodes) == 0 or len(values) == 0 or len(values) != len(unknowns):
            return

        if problemType is None:
            problemType = self.problemType
        self._Check_dofs(problemType, unknowns)

        matrixType = MatrixType.mass
        list_values: list = [np.array([])]
        list_dofs: list = [np.array([], dtype=int)]
        list_nodes: list = [np.array([], dtype=int)]

        for groupElem in self.mesh.Get_list_groupElem(2):
            elements = groupElem.Get_Elements_Nodes(nodes, exclusively=True)
            if elements.size == 0:
                continue
            connect = groupElem.connect[elements]
            coord_e_pg = groupElem.Get_GaussCoordinates_e_pg(matrixType, elements)
            wJ_e_pg = np.asarray(groupElem.Get_weightedJacobian_e_pg(matrixType))[
                elements
            ]
            N_pg = groupElem.Get_N_pg(matrixType)[:, 0, :]

            # (Ne·nPe, unknowns), raveled unknown-minor as the base simulation does
            dofsValues_u = np.zeros((connect.size, len(unknowns)))
            dofs_u = np.zeros_like(dofsValues_u, dtype=int)
            for u, (value, unknown) in enumerate(zip(values, unknowns)):
                if callable(value):
                    eval_e_pg = value(*np.moveaxis(np.asarray(coord_e_pg), -1, 0))
                    eval_e_pg = np.broadcast_to(eval_e_pg, wJ_e_pg.shape)
                    values_e = np.einsum("ep,ep,pn->en", wJ_e_pg, eval_e_pg, N_pg)
                elif np.ndim(value) == 0:
                    values_e = float(value) * np.einsum("ep,pn->en", wJ_e_pg, N_pg)
                else:
                    eval_n = np.zeros(self.mesh.Nn)
                    eval_n[np.asarray(nodes)] = value
                    values_e = np.einsum(
                        "ep,pm,em,pn->en", wJ_e_pg, N_pg, eval_n[connect], N_pg
                    )
                dofsValues_u[:, u] = values_e.ravel()
                dofs_u[:, u] = self.Bc_dofs_nodes(
                    connect.ravel(), [unknown], problemType
                )
            list_values.append(dofsValues_u.ravel())
            list_dofs.append(dofs_u.ravel())
            list_nodes.append(connect.ravel())

        self._Bc_Add_Neumann(
            problemType,
            np.concatenate(list_nodes),
            np.concatenate(list_values),
            np.concatenate(list_dofs),
            unknowns,
            description,
        )

    def add_volumeLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
        problemType=None,
        description="",
    ):
        Terminal.MyPrintError(
            "Volumetric loads cannot be applied in shell problems: use add_surfLoad with the load per unit area (e.g. rho·g·t)."
        )

    # ----------------------------------------------
    # results
    # ----------------------------------------------

    def Results_nodeFields_elementFields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        return ["displacement_matrix"], []

    def Results_Available(self) -> list[str]:
        options = super().Results_Available()
        options.extend(["rotation_matrix", "fx", "fy", "fz", "cx", "cy", "cz"])
        options.extend(_STRAINS)
        options.extend(_FORCES)
        options.extend(["Strain", "InternalForces"])
        return options

    def _Calc_Epsilon(self) -> _types.FloatArray:
        """Generalized strains (Ne, nPg, 8) ``STRAINS`` at the ``MatrixType.mass`` points, element frames."""
        groupElem = self.mesh.groupElem
        u_e = self.displacement[groupElem.Get_assembly_e(6)]
        shell = self.shell
        return shell.formulation.Compute_Epsilon(
            groupElem, u_e, **shell.Get_parameters()
        )

    def _Calc_InternalForces(self) -> _types.FloatArray:
        """Resultants per unit length (Ne, nPg, 8) ``FORCES`` at the ``MatrixType.mass`` points, element frames."""
        groupElem = self.mesh.groupElem
        u_e = self.displacement[groupElem.Get_assembly_e(6)]
        shell = self.shell
        return shell.formulation.Compute_InternalForces(
            groupElem,
            u_e,
            shearFactor=float(shell.shearFactor),
            **shell.Get_parameters(),
        )

    def _Result(
        self, result: str, nodeValues: bool = True
    ) -> _types.FloatArray | float:
        norms = ("displacement_norm", "speed_norm", "accel_norm")
        reactions = ["fx", "fy", "fz", "cx", "cy", "cz"]
        if result in norms:
            get = (self._Get_u_n, self._Get_v_n, self._Get_a_n)[norms.index(result)]
            values_n = self._Get_FunctionSpace().Get_meshValues(get(self.U), 6)
            # the translations' norm, rotations left out
            values = np.linalg.norm(values_n[:, :3], axis=1)
        elif result == "rotation_matrix":
            values = self._Get_FunctionSpace().Get_meshValues(self.displacement, 6)[
                :, 3:
            ]
        elif result in reactions:
            space = self._Get_FunctionSpace()
            force = self.Calc_Reaction(np.arange(space.Nn * 6))
            values = space.Get_meshValues(force, 6)[:, reactions.index(result)]
        elif result in _FORCES or result == "InternalForces":
            values_e = self._Calc_InternalForces().mean(1)
            if result != "InternalForces":
                values_e = values_e[:, _FORCES.index(result)]
            return self.Results_Reshape_values_e(values_e, nodeValues)
        elif result in _STRAINS or result == "Strain":
            values_e = self._Calc_Epsilon().mean(1)
            if result != "Strain":
                values_e = values_e[:, _STRAINS.index(result)]
            return self.Results_Reshape_values_e(values_e, nodeValues)
        else:
            return super()._Result(result, nodeValues)
        return self.Results_Reshape_values_n(values, nodeValues)

    def Results_displacement_matrix(self) -> _types.FloatArray:
        values_n = self._Get_FunctionSpace().Get_meshValues(self.displacement, 6)
        return values_n[:, :3].copy()

    def Results_Get_Iteration_Summary(self) -> str:
        u = self.Results_displacement_matrix()
        summary = ""
        for i, name in enumerate("xyz"):
            summary += f"\n\nU{name} max = {u[:, i].max():.2e}"
            summary += f"\nU{name} min = {u[:, i].min():.2e}"
        return summary
