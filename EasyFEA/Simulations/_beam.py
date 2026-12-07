# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

# utilities
from ..utilities import terminal, Tic, _types
from ..utilities import mpi

# fem
if TYPE_CHECKING:
    from ..fem import Mesh
from ..fem import MatrixType, ElemType, LagrangeCondition, FeArray, Kinematics

# models
from ..models.beam._beam import _BeamStructure, _Beam
from ..models.beam import formulations

# simu
from ._simu import _Simu, SolverType, UnknownValues
from ._state import ROLES
from .Problem._terms import Term
from .Problem._problem_type import ProblemType

# rows of a beam's get_stiffness_matrix(), keyed by dim: strains, then internal forces
_STRAINS = formulations.BeamFormulation.STRAINS
_FORCES = {
    1: ["N"],
    2: ["N", "Mz", "Ty"],
    3: ["N", "Mx", "My", "Mz", "Ty", "Tz"],
}
_STRESSES = {
    1: ["Sxx"],
    3: ["Sxx", "Syy", "Sxy"],
    6: ["Sxx", "Syy", "Szz", "Syz", "Sxz", "Sxy"],
}


class Beam(_Simu):
    """Structural beam/frame simulation (Euler-Bernoulli or Timoshenko).

    Solves the static or dynamic response of 1D members (axial, bending, shear and torsion) assembled into a structure embedded in 1D/2D/3D, from a list of beams, on a plain ``SEGn`` mesh. Each beam's ``formulation`` picks its element: ``Formulations.EulerBernoulli`` (default) or ``Formulations.Timoshenko`` for transverse-shear flexibility; a structure mixes them freely.

    Timoshenko uses Lagrange interpolation with an assumed shear strain, sampled at n-1 points per ``SEGn`` (the selective reduced-integration K), so accuracy follows the element order: ``SEG2`` converges in O(h²) and needs a fine mesh, while ``SEG3`` and above are exact under a tip load. Prefer ``SEG3`` or higher with Timoshenko — the Euler-Bernoulli ``SEG2`` is already exact for a cubic transverse displacement.
    """

    # TODO: add math

    U = ProblemType("displacement")
    """the displacement and rotation problem"""

    problemTypes = (U,)
    dofFields = {U: ("displacement", "speed", "accel")}

    def __init__(
        self,
        mesh: "Mesh",
        list_beam: _Beam | list[_Beam],
        folder: str = "",
        verbosity=False,
    ):
        """Creates a beam simulation.

        Parameters
        ----------
        mesh : Mesh
            the mesh used.
        list_beam : _Beam | list[_Beam]
            the beams of the structure, or its only beam.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """

        if mpi.SIZE > 1:
            raise NotImplementedError(
                "Beam simulations are serial-only: run with EASYFEA_MPI=off."
            )

        if isinstance(list_beam, _Beam):
            list_beam = [list_beam]
        assert list_beam and all(isinstance(beam, _Beam) for beam in list_beam), (
            "list_beam must be a beam or a list of beams"
        )
        structure = _BeamStructure(list_beam)

        partners = mesh._get_function_space(self.U).get_list_group_elem()
        if any(p is not g for g, p in zip(mesh.get_list_group_elem(), partners)):
            raise ValueError(
                "A beam formulation interpolates on the mesh's elements: use an isoparametric space."
            )
        assert len(mesh.get_list_group_elem(dim=1)) == 1

        # SEG2 + Timoshenko is valid (Abaqus B31 / ANSYS BEAM188) but only O(h²) accurate
        if (
            any(beam.formulation == formulations.Timoshenko for beam in list_beam)
            and mesh.get_list_group_elem(dim=1)[0].elem_type is ElemType.SEG2
        ):
            terminal.print_color(
                "Beam: SEG2 + Timoshenko has only O(h²) convergence "
                "(linear transverse displacement). "
                "Use SEG3 or higher for accurate results at coarse meshes.",
                color="yellow",
                end="\n",
            )

        super().__init__(mesh, structure, folder, verbosity)

        self.solver = SolverType.scipy

        # turn beams into observable objects
        [beam._add_observer(self) for beam in list_beam]  # type: ignore [func-returns-value]

    def Results_nodeFields_elementFields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodesField = ["displacement_matrix"]
        elementsField: list[str] = []
        return nodesField, elementsField

    def Get_unknowns(self, problemType=None) -> list[str]:
        return self._structure.get_unknowns()

    @property
    def list_beam(self) -> list[_Beam]:
        """Beams of the structure."""
        return self._structure.list_beam

    @property
    def _structure(self) -> _BeamStructure:
        """The beams as one model."""
        return self.model  # type: ignore [return-value]

    @property
    def inDim(self) -> int:
        dim = self._structure.dim
        if dim in [1, 2]:
            return 2
        else:
            return 3

    def _Check_dim_mesh_material(self) -> None:
        # In the case of a beam problem, we don't need to check this condition.
        pass

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        1D [uxi, ...]\n
        2D [uxi, uyi, rzi, ...]\n
        3D [uxi, uyi, uzi, rxi, ryi, rzi, ...]"""
        return self._Get_u_n(self.problemType)

    def add_lineLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problemType=None,
        description="",
    ) -> None:
        if len(nodes) == 0 or len(values) == 0 or len(values) != len(unknowns):
            return

        if problemType is None:
            problemType = self.problemType

        if self._structure.dim == 1:
            super().add_lineLoad(nodes, values, unknowns, problemType, description)
            return

        self._Check_dofs(problemType, unknowns)

        # the formulation's N in global components: Euler-Bernoulli loads couple force and moment dofs
        beamStructure = self._structure
        groupElem = self.mesh.group_elem
        all_unknowns = self.Get_unknowns(problemType)
        dof_n = beamStructure.num_dofs_per_node
        matrixType = MatrixType.beam

        elements = groupElem.get_elements_nodes(nodes, exclusively=True)
        if elements.shape[0] == 0:
            return
        connect = groupElem.connect[elements]
        Ne = elements.shape[0]
        nPe = groupElem.num_nodes_per_element
        Nn = self.mesh.num_nodes

        coord_e_pg = groupElem.get_quadrature_coordinates(matrixType, elements)
        wJ_e_pg = groupElem.get_weighted_jacobian(matrixType)[elements]
        N_e_pg = self.__Get_N_e_pg()[elements]
        N_lag_pg = groupElem.get_shape_functions_ref(matrixType)[:, 0, :]
        space = self._Get_FunctionSpace(problemType)

        dofsValues_u = np.zeros((Ne * dof_n * nPe, len(unknowns)))
        dofs_u = np.zeros_like(dofsValues_u, dtype=int)

        for u, unknown in enumerate(unknowns):
            row = all_unknowns.index(unknown)
            if isinstance(values[u], (int, float)) or callable(values[u]):
                eval_e_pg = (
                    values[u](*np.moveaxis(coord_e_pg, -1, 0))
                    if callable(values[u])
                    else np.full(wJ_e_pg.shape, values[u])
                )
            else:
                eval_n = np.zeros(Nn, dtype=float)
                eval_n[nodes] = values[u]
                eval_e_pg = eval_n[connect] @ N_lag_pg.T

            # ∫ Nᵀ q, q along this unknown
            q_e_pg = FeArray.asfearray(eval_e_pg)
            values_e_pg = q_e_pg * wJ_e_pg * N_e_pg[:, :, row]
            values_e = values_e_pg.integrate()  # type: ignore [attr-defined]
            dofsValues_u[:, u] = values_e.ravel()
            dofs_u[:, u] = space.get_assembly(groupElem, dof_n)[elements].ravel()

        self._Bc_Add_Neumann(
            problemType,
            connect.ravel(),
            dofsValues_u.ravel(),
            dofs_u.ravel(),
            unknowns,
            description,
        )

    def __Get_N_e_pg(self) -> FeArray.FeArrayALike:
        """Each element's formulation N on global dofs, in global components: (Ne, nPg, dof_n, dof_n·nPe)."""
        structure = self._structure
        groupElem = self.mesh.group_elem
        frame_e = structure.get_frame(groupElem)
        dof_n = structure.num_dofs_per_node
        nPg = groupElem.get_gauss(MatrixType.beam).num_quadrature_points
        N_e_pg = FeArray.zeros(
            groupElem.num_elements, nPg, dof_n, dof_n * groupElem.num_nodes_per_element
        )
        for formulation, elems in structure.get_formulations(groupElem).items():
            values_e_pg = formulation.get_shape_functions(
                groupElem, frame_e, structure.dim
            )
            N_e_pg[elems] = values_e_pg[elems]
        return N_e_pg

    def add_surfLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
        problemType=None,
        description="",
    ):
        terminal.print_error("Surface loads cannot be applied in beam problems.")

    def add_volumeLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
        problemType=None,
        description="",
    ):
        terminal.print_error("Volumetric loads cannot be applied in beam problems.")

    def add_connection_fixed(self, nodes: _types.IntArray, description="Fixed"):
        """Adds a fixed connection.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        description : str, optional
            description, by default "Fixed"
        """

        self.add_connection(nodes, self.Get_unknowns(), f"Connection {description}")

    def add_connection_hinged(
        self, nodes: _types.IntArray, unknowns=None, description="Hinged"
    ):
        """Adds a hinged connection.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        unknowns : list, optional
            3D only: the rotations left free, by default none, which shares every rotation
        description : str, optional
            description, by default "Hinged"
        """

        if unknowns is None:
            unknowns = [""]
        beamModel = self._structure

        if beamModel.dim == 1:
            return
        elif beamModel.dim == 2:
            unknowns = ["x", "y"]
        elif beamModel.dim == 3:
            free = set(unknowns)
            unknowns = ["x", "y", "z"] + [
                r for r in ["rx", "ry", "rz"] if r not in free
            ]

        description = f"Connection {description}"

        self.add_connection(nodes, unknowns, description)

    def add_connection(
        self, nodes: _types.IntArray, unknowns: list[str], description: str
    ):
        """Connects beams together in the specified unknowns.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        unknowns : list[str]
            unknowns
        description : str
            description
        """

        if self.mesh.is_partitioned:
            raise NotImplementedError(
                "A beam connection is a Lagrange condition, not solved over the ranks: connect the beams with EASYFEA_MPI=off."
            )

        nodes = np.asarray(nodes)

        problemType = self.problemType
        self._Check_dofs(problemType, unknowns)

        tic = Tic()

        if nodes.size > 1:
            # For each direction, we'll apply the conditions
            for d, dir in enumerate(unknowns):
                dofs = self.Bc_dofs_nodes(nodes, [dir], problemType)

                new_LagrangeBc = LagrangeCondition(
                    problemType,
                    nodes,
                    dofs,
                    [dir],
                    np.asarray([0], dtype=float),
                    np.asarray([1, -1], dtype=float),
                    description,
                )
                self._Bc_Add_Lagrange(new_LagrangeBc)
        else:
            self.add_dirichlet(nodes, [0] * len(unknowns), unknowns)

        tic.tac("Boundary Conditions", "Connection", self._verbosity)

        self._Bc_Add_Display(nodes, unknowns, description, problemType)

    @property
    def thickness(self) -> float:
        """Always 1: a beam section carries an area, not an out-of-plane thickness, and ``_BeamStructure.thickness`` is deliberately ``None``. ``self.dim`` here is the structure's kinematic dimension (1D tension, 2D + bending, 3D), not a plane dimension, so the base ``model.thickness if dim == 2`` rule does not apply."""
        return 1.0

    def Get_terms(self, x: UnknownValues, problemType=None) -> list[Term]:
        """One stiffness and one mass per formulation, on its beams' elements, each element with its beam's D and M."""
        structure = self._structure
        groupElem = self.mesh.group_elem
        frame_e = structure.get_frame(groupElem)
        D_e = structure.get_element_stiffness_matrices(groupElem)
        M_e = structure.get_element_mass_matrices(groupElem)
        terms = []
        for formulation, elements in structure.get_formulations(groupElem).items():
            terms.append(
                Term(
                    "K",
                    formulation.compute_element_stiffness,
                    dim=1,
                    D_e=D_e,
                    frame_e=frame_e,
                    elements=elements,
                )
            )
            terms.append(
                Term(
                    "M",
                    formulation.compute_element_mass,
                    dim=1,
                    M_e=M_e,
                    frame_e=frame_e,
                    rho=self.rho,
                    elements=elements,
                )
            )
        return terms

    def __Mass_e_pg(self) -> FeArray.FeArrayALike:
        """rho · area · wJ at the mass rule's points of every element."""
        mesh = self.mesh
        wJ_e_pg = mesh.group_elem.get_weighted_jacobian(MatrixType.mass)
        rho_e_pg = FeArray.broadcast(self.rho, *wJ_e_pg.shape, tensor_shape=())
        area_e_pg = FeArray.zeros(*wJ_e_pg.shape[:2])
        for beam in self._structure.list_beam:
            area_e_pg[mesh.elements_tags(beam.name)] = beam.area
        return rho_e_pg * area_e_pg * wJ_e_pg

    def __sum_owned(self, values_e: np.ndarray) -> np.ndarray:
        """Sum of `values_e` over the elements, each counted once over the ranks; collective."""
        groupElem = self.mesh.group_elem
        return mpi.sum_owned(
            values_e, groupElem._element_owners, groupElem.rank, self.mesh.comm
        )

    @property
    def mass(self) -> float:
        return float(self.__sum_owned(np.asarray(self.__Mass_e_pg()).sum(axis=1)))

    @property
    def center(self) -> _types.FloatArray:
        """Center of mass / barycenter / inertia center"""
        mesh = self.mesh
        coord_e_pg = mesh.group_elem.get_quadrature_coordinates(MatrixType.mass)
        moments_e = np.asarray(self.__Mass_e_pg() * coord_e_pg).sum(axis=1)
        center = self.__sum_owned(moments_e) / self.mass

        if not isinstance(self.rho, np.ndarray) and not mesh.is_partitioned:
            diff = np.linalg.norm(center - mesh.center) / np.linalg.norm(center)
            assert diff < 1e-12

        return center

    def Results_Available(self) -> list[str]:
        options = super().Results_Available()
        dof_n = self.Get_dof_n(self.problemType)

        if dof_n == 1:
            # one dof per node: no norm nor component from the base
            options.extend(["displacement_norm", "ux"])
            options.extend(["fx"])
            options.extend(_STRAINS[1])
            options.extend(["N"])
            options.extend(["Sxx"])

        elif dof_n == 3:
            options.extend(["fx", "fy", "cz"])
            options.extend(_STRAINS[2])
            options.extend(["N", "Ty", "Mz"])
            options.extend(["Sxx", "Sxy"])

        elif dof_n == 6:
            options.extend(["fx", "fy", "fz", "cx", "cy", "cz"])
            options.extend(_STRAINS[3])
            options.extend(["N", "Ty", "Tz", "Mx", "My", "Mz"])
            options.extend(["Sxx", "Syy", "Szz", "Syz", "Sxz", "Sxy"])

        options.extend(["Strain", "Stress"])

        return options

    def _Result(
        self, result: str, nodeValues: bool = True
    ) -> _types.FloatArray | float:
        dof_n = self._structure.num_dofs_per_node
        space = self._Get_FunctionSpace()
        dofs = space.num_nodes * dof_n
        norms = {
            f"{name}_norm": role for name, role in zip(self.dofFields[self.U], ROLES)
        }

        if result in norms:
            # the translations' norm, rotations left out
            values_n = space.get_mesh_values(
                self._state.Get_dofsValues(norms[result], self.U), dof_n
            )
            values = np.linalg.norm(values_n[:, : {1: 1, 3: 2, 6: 3}[dof_n]], axis=1)

        elif result == "ux" and dof_n == 1:
            values = space.get_mesh_values(self.displacement, dof_n)[:, 0]

        elif result in ["fx", "fy", "fz", "cx", "cy", "cz"]:
            force = self.Calc_Reaction(np.arange(dofs))
            force_n = space.get_mesh_values(force, dof_n)
            index = self._indexResult(result)
            values = force_n[:, index]

        elif result in ["N", "Mx", "My", "Mz", "Ty", "Tz"]:
            forces_e = np.asarray(self._Calc_InternalForces()).mean(1)
            values_e = forces_e[:, _FORCES[self._structure.dim].index(result)]
            return self.Results_Reshape_values_e(values_e, nodeValues)

        elif result in ["Sxx", "Syy", "Szz", "Syz", "Sxz", "Sxy"]:
            Sigma_e = np.asarray(self._Calc_Sigma()).mean(1)
            values_e = Sigma_e[:, _STRESSES[dof_n].index(result)]
            return self.Results_Reshape_values_e(values_e, nodeValues)

        elif result == "Stress":
            values_e = np.asarray(self._Calc_Sigma()).mean(1)
            return self.Results_Reshape_values_e(values_e, nodeValues)

        elif result in _STRAINS[3]:
            Epsilon_e = np.asarray(self._Calc_Epsilon()).mean(1)
            values_e = Epsilon_e[:, _STRAINS[self._structure.dim].index(result)]
            return self.Results_Reshape_values_e(values_e, nodeValues)

        elif result == "Strain":
            values_e = np.asarray(self._Calc_Epsilon()).mean(1)
            return self.Results_Reshape_values_e(values_e, nodeValues)

        else:
            return super()._Result(result, nodeValues)

        return self.Results_Reshape_values_n(values, nodeValues)

    def _Calc_InternalForces(
        self, matrixType: MatrixType = MatrixType.beam
    ) -> FeArray.FeArrayALike:
        """Internal forces (Ne, pg, n) on the single beam group."""
        kinematics = Kinematics(self.mesh.group_elem, self.displacement, matrixType)
        return self._structure.compute_internal_forces(kinematics)

    def _Calc_Epsilon(
        self, matrixType: MatrixType = MatrixType.beam
    ) -> FeArray.FeArrayALike:
        """Generalized strains (Ne, pg, n) on the single beam group."""
        kinematics = Kinematics(self.mesh.group_elem, self.displacement, matrixType)
        return self._structure.compute_epsilon(kinematics)

    def _Calc_Sigma(
        self, matrixType: MatrixType = MatrixType.beam
    ) -> FeArray.FeArrayALike:
        """Stresses (Ne, pg, 1, 3 or 6 components) on the single beam group."""
        kinematics = Kinematics(self.mesh.group_elem, self.displacement, matrixType)
        return self._structure.compute_sigma(kinematics)

    def _indexResult(self, result: str) -> int:
        # "Beam1D" : ["ux" "fx"]
        # "Beam2D : ["ux","uy","rz""fx", "fy", "cz"]
        # "Beam3D" : ["ux", "uy", "uz", "rx", "ry", "rz" "fx","fy","fz","cx","cy"]

        dim = self.dim

        if "ux" in result or "fx" in result:
            return 0
        elif ("uy" in result or "fy" in result) and dim >= 2:
            return 1
        elif ("uz" in result or "fz" in result) and dim == 3:
            return 2
        elif ("rx" in result or "cx" in result) and dim == 3:
            return 3
        elif ("ry" in result or "cy" in result) and dim == 3:
            return 4
        elif ("rz" in result or "cz" in result) and dim >= 2:
            if dim == 2:
                return 2
            elif dim == 3:
                return 5
            else:
                raise ValueError("result error")
        else:
            raise ValueError("result error")

    def Results_displacement_matrix(self) -> _types.FloatArray:
        Nn = self.mesh.num_nodes
        dof_n = self.Get_dof_n(self.problemType)
        space = self._Get_FunctionSpace()
        displacementRedim = space.get_mesh_values(self.displacement, dof_n)

        coordo = np.zeros((Nn, 3))

        if dof_n == 1:
            coordo[:, 0] = displacementRedim[:, 0]
        elif dof_n == 3:
            coordo[:, :2] = displacementRedim[:, :2]
        elif dof_n == 6:
            coordo[:, :3] = displacementRedim[:, :3]

        return coordo

    def Results_Get_Iteration_Summary(self) -> str:
        summary = ""

        # TODO to improve

        # Displacement display
        dx = self.Result("ux", nodeValues=True)
        summary += f"\n\nUx max = {dx.max():.2e}"  # type: ignore [union-attr]
        summary += f"\nUx min = {dx.min():.2e}"  # type: ignore [union-attr]

        if self._structure.dim > 1:
            dy = self.Result("uy", nodeValues=True)
            summary += f"\n\nUy max = {dy.max():.2e}"  # type: ignore [union-attr]
            summary += f"\nUy min = {dy.min():.2e}"  # type: ignore [union-attr]

        if self.dim == 3:
            dz = self.Result("uz", nodeValues=True)
            summary += f"\n\nUz max = {dz.max():.2e}"  # type: ignore [union-attr]
            summary += f"\nUz min = {dz.min():.2e}"  # type: ignore [union-attr]

        return summary
