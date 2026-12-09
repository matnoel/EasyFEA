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
from .problem._terms import Term
from .problem._problem_type import ProblemType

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

    problem_types = (U,)
    dict_dof_fields = {U: ("displacement", "speed", "accel")}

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
        if any(
            partner is not group_elem
            for group_elem, partner in zip(mesh.get_list_group_elem(), partners)
        ):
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

        self.solver = SolverType.SCIPY

        # turn beams into observable objects
        [beam._add_observer(self) for beam in list_beam]  # type: ignore [func-returns-value]

    def get_results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = ["displacement_matrix"]
        elements_field: list[str] = []
        return nodes_field, elements_field

    def get_unknowns(self, problem_type=None) -> list[str]:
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
    def in_dim(self) -> int:
        dim = self._structure.dim
        if dim in [1, 2]:
            return 2
        else:
            return 3

    def _check_dim_mesh_material(self) -> None:
        # In the case of a beam problem, we don't need to check this condition.
        pass

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        1D [uxi, ...]\n
        2D [uxi, uyi, rzi, ...]\n
        3D [uxi, uyi, uzi, rxi, ryi, rzi, ...]"""
        return self._get_u(self.problem_type)

    def add_line_load(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problem_type=None,
        description="",
    ) -> None:
        if len(nodes) == 0 or len(values) == 0 or len(values) != len(unknowns):
            return

        if problem_type is None:
            problem_type = self.problem_type

        if self._structure.dim == 1:
            super().add_line_load(nodes, values, unknowns, problem_type, description)
            return

        self._check_dofs(problem_type, unknowns)

        # the formulation's N in global components: Euler-Bernoulli loads couple force and moment dofs
        beam_structure = self._structure
        group_elem = self.mesh.group_elem
        all_unknowns = self.get_unknowns(problem_type)
        dpn = beam_structure.num_dofs_per_node
        matrix_type = MatrixType.BEAM

        elements = group_elem.get_elements_nodes(nodes, exclusively=True)
        if elements.shape[0] == 0:
            return
        connect = group_elem.connect[elements]
        ne = elements.shape[0]
        npe = group_elem.num_nodes_per_element
        nn = self.mesh.num_nodes

        coord_e_q = group_elem.get_quadrature_coordinates(matrix_type, elements)
        wj_e_q = group_elem.get_weighted_jacobian(matrix_type)[elements]
        N_e_q = self.__get_shape_functions()[elements]
        N_lag_q = group_elem.get_shape_functions(matrix_type)[:, 0, :]
        space = self._get_function_space(problem_type)

        dofs_values_u = np.zeros((ne * dpn * npe, len(unknowns)))
        dofs_u = np.zeros_like(dofs_values_u, dtype=int)

        for u, unknown in enumerate(unknowns):
            row = all_unknowns.index(unknown)
            if isinstance(values[u], (int, float)) or callable(values[u]):
                eval_e_q = (
                    values[u](*np.moveaxis(coord_e_q, -1, 0))
                    if callable(values[u])
                    else np.full(wj_e_q.shape, values[u])
                )
            else:
                eval_n = np.zeros(nn, dtype=float)
                eval_n[nodes] = values[u]
                eval_e_q = eval_n[connect] @ N_lag_q.T

            # ∫ Nᵀ q, q along this unknown
            load_e_q = FeArray.asfearray(eval_e_q)
            values_e_q = load_e_q * wj_e_q * N_e_q[:, :, row]
            values_e = values_e_q.integrate()  # type: ignore [attr-defined]
            dofs_values_u[:, u] = values_e.ravel()
            dofs_u[:, u] = space.get_assembly(group_elem, dpn)[elements].ravel()

        self._add_bc_neumann(
            problem_type,
            connect.ravel(),
            dofs_values_u.ravel(),
            dofs_u.ravel(),
            unknowns,
            description,
        )

    def __get_shape_functions(self) -> FeArray:
        """Each element's formulation N on global dofs, in global components: (ne, nq, dpn, dpn·npe)."""
        structure = self._structure
        group_elem = self.mesh.group_elem
        frame_e = structure.get_frame(group_elem)
        dpn = structure.num_dofs_per_node
        nq = group_elem.get_quadrature(MatrixType.BEAM).num_quadrature_points
        N_e_q = FeArray.zeros(
            group_elem.num_elements, nq, dpn, dpn * group_elem.num_nodes_per_element
        )
        for formulation, elems in structure.get_formulations(group_elem).items():
            values_e_q = formulation.get_shape_functions(
                group_elem, frame_e, structure.dim
            )
            N_e_q[elems] = values_e_q[elems]
        return N_e_q

    def add_surface_load(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
        problem_type=None,
        description="",
    ):
        terminal.print_error("Surface loads cannot be applied in beam problems.")

    def add_volume_load(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
        problem_type=None,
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

        self.add_connection(nodes, self.get_unknowns(), f"Connection {description}")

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
        beam_model = self._structure

        if beam_model.dim == 1:
            return
        elif beam_model.dim == 2:
            unknowns = ["x", "y"]
        elif beam_model.dim == 3:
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

        problem_type = self.problem_type
        self._check_dofs(problem_type, unknowns)

        tic = Tic()

        if nodes.size > 1:
            # For each direction, we'll apply the conditions
            for d, dir in enumerate(unknowns):
                dofs = self.get_nodes_dofs(nodes, [dir], problem_type)

                new_lagrange_bc = LagrangeCondition(
                    problem_type,
                    nodes,
                    dofs,
                    [dir],
                    np.asarray([0], dtype=float),
                    np.asarray([1, -1], dtype=float),
                    description,
                )
                self._add_bc_lagrange(new_lagrange_bc)
        else:
            self.add_dirichlet(nodes, [0] * len(unknowns), unknowns)

        tic.tac("Boundary Conditions", "Connection", self._verbosity)

        self._add_bc_display(nodes, unknowns, description, problem_type)

    @property
    def thickness(self) -> float:
        """Always 1: a beam section carries an area, not an out-of-plane thickness, and ``_BeamStructure.thickness`` is deliberately ``None``. ``self.dim`` here is the structure's kinematic dimension (1D tension, 2D + bending, 3D), not a plane dimension, so the base ``model.thickness if dim == 2`` rule does not apply."""
        return 1.0

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        """One stiffness and one mass per formulation, on its beams' elements, each element with its beam's D and M."""
        structure = self._structure
        group_elem = self.mesh.group_elem
        frame_e = structure.get_frame(group_elem)
        D_e = structure.get_element_stiffness_matrices(group_elem)
        M_e = structure.get_element_mass_matrices(group_elem)
        terms = []
        for formulation, elements in structure.get_formulations(group_elem).items():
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

    def __compute_mass(self) -> FeArray:
        """rho · area · wJ at the mass rule's points of every element."""
        mesh = self.mesh
        wj_e_q = mesh.group_elem.get_weighted_jacobian(MatrixType.MASS)
        rho_e_q = FeArray.broadcast_coef(self.rho, *wj_e_q.shape)
        area_e_q = FeArray.zeros(*wj_e_q.shape[:2])
        for beam in self._structure.list_beam:
            area_e_q[mesh.get_elements_tags(beam.name)] = beam.area
        return rho_e_q * area_e_q * wj_e_q

    def __sum_owned(self, values_e: np.ndarray) -> np.ndarray:
        """Sum of `values_e` over the elements, each counted once over the ranks; collective."""
        group_elem = self.mesh.group_elem
        return mpi.sum_owned(
            values_e, group_elem._element_owners, group_elem.rank, self.mesh.comm
        )

    @property
    def mass(self) -> float:
        return float(self.__sum_owned(np.asarray(self.__compute_mass()).sum(axis=1)))

    @property
    def center(self) -> _types.FloatArray:
        """Center of mass / barycenter / inertia center"""
        mesh = self.mesh
        coord_e_q = mesh.group_elem.get_quadrature_coordinates(MatrixType.MASS)
        moments_e = np.asarray(self.__compute_mass() * coord_e_q).sum(axis=1)
        center = self.__sum_owned(moments_e) / self.mass

        if not isinstance(self.rho, np.ndarray) and not mesh.is_partitioned:
            diff = np.linalg.norm(center - mesh.center) / np.linalg.norm(center)
            assert diff < 1e-12

        return center

    def get_results_available(self) -> list[str]:
        options = super().get_results_available()
        dpn = self.get_num_dofs_per_node(self.problem_type)

        if dpn == 1:
            # one dof per node: no norm nor component from the base
            options.extend(["displacement_norm", "ux"])
            options.extend(["fx"])
            options.extend(_STRAINS[1])
            options.extend(["N"])
            options.extend(["Sxx"])

        elif dpn == 3:
            options.extend(["fx", "fy", "cz"])
            options.extend(_STRAINS[2])
            options.extend(["N", "Ty", "Mz"])
            options.extend(["Sxx", "Sxy"])

        elif dpn == 6:
            options.extend(["fx", "fy", "fz", "cx", "cy", "cz"])
            options.extend(_STRAINS[3])
            options.extend(["N", "Ty", "Tz", "Mx", "My", "Mz"])
            options.extend(["Sxx", "Syy", "Szz", "Syz", "Sxz", "Sxy"])

        options.extend(["strain", "stress"])

        return options

    def _get_result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float:
        dpn = self._structure.num_dofs_per_node
        space = self._get_function_space()
        dofs = space.num_nodes * dpn
        dict_norms = {
            f"{name}_norm": role
            for name, role in zip(self.dict_dof_fields[self.U], ROLES)
        }

        if result in dict_norms:
            # the translations' norm, rotations left out
            values_n = space.get_mesh_values(
                self._state.get_dofs_values(dict_norms[result], self.U), dpn
            )
            values = np.linalg.norm(values_n[:, : {1: 1, 3: 2, 6: 3}[dpn]], axis=1)

        elif result == "ux" and dpn == 1:
            values = space.get_mesh_values(self.displacement, dpn)[:, 0]

        elif result in ["fx", "fy", "fz", "cx", "cy", "cz"]:
            force = self.compute_reaction(np.arange(dofs))
            force_n = space.get_mesh_values(force, dpn)
            index = self._get_index_result(result)
            values = force_n[:, index]

        elif result in ["N", "Mx", "My", "Mz", "Ty", "Tz"]:
            forces_e = np.asarray(self._compute_internal_forces()).mean(1)
            values_e = forces_e[:, _FORCES[self._structure.dim].index(result)]
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in ["Sxx", "Syy", "Szz", "Syz", "Sxz", "Sxy"]:
            sigma_e = np.asarray(self._compute_sigma()).mean(1)
            values_e = sigma_e[:, _STRESSES[dpn].index(result)]
            return self._get_results_from_elements(values_e, at_nodes)

        elif result == "stress":
            values_e = np.asarray(self._compute_sigma()).mean(1)
            return self._get_results_from_elements(values_e, at_nodes)

        elif result in _STRAINS[3]:
            epsilon_e = np.asarray(self._compute_epsilon()).mean(1)
            values_e = epsilon_e[:, _STRAINS[self._structure.dim].index(result)]
            return self._get_results_from_elements(values_e, at_nodes)

        elif result == "strain":
            values_e = np.asarray(self._compute_epsilon()).mean(1)
            return self._get_results_from_elements(values_e, at_nodes)

        else:
            return super()._get_result(result, at_nodes)

        return self._get_results_from_nodes(values, at_nodes)

    def _compute_internal_forces(
        self, matrix_type: MatrixType = MatrixType.BEAM
    ) -> FeArray:
        """Internal forces (ne, nq, n) on the single beam group."""
        kinematics = Kinematics(self.mesh.group_elem, self.displacement, matrix_type)
        return self._structure.compute_internal_forces(kinematics)

    def _compute_epsilon(self, matrix_type: MatrixType = MatrixType.BEAM) -> FeArray:
        """Generalized strains (ne, nq, n) on the single beam group."""
        kinematics = Kinematics(self.mesh.group_elem, self.displacement, matrix_type)
        return self._structure.compute_epsilon(kinematics)

    def _compute_sigma(self, matrix_type: MatrixType = MatrixType.BEAM) -> FeArray:
        """Stresses (ne, nq, 1, 3 or 6 components) on the single beam group."""
        kinematics = Kinematics(self.mesh.group_elem, self.displacement, matrix_type)
        return self._structure.compute_sigma(kinematics)

    def _get_index_result(self, result: str) -> int:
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

    def get_results_displacement_matrix(self) -> _types.FloatArray:
        nn = self.mesh.num_nodes
        dpn = self.get_num_dofs_per_node(self.problem_type)
        space = self._get_function_space()
        displacement_redim = space.get_mesh_values(self.displacement, dpn)

        coordo = np.zeros((nn, 3))

        if dpn == 1:
            coordo[:, 0] = displacement_redim[:, 0]
        elif dpn == 3:
            coordo[:, :2] = displacement_redim[:, :2]
        elif dpn == 6:
            coordo[:, :3] = displacement_redim[:, :3]

        return coordo

    def get_results_iteration_summary(self) -> str:
        summary = ""

        # TODO to improve

        # Displacement display
        dx = self.get_result("ux", at_nodes=True)
        summary += f"\n\nUx max = {dx.max():.2e}"  # type: ignore [union-attr]
        summary += f"\nUx min = {dx.min():.2e}"  # type: ignore [union-attr]

        if self._structure.dim > 1:
            dy = self.get_result("uy", at_nodes=True)
            summary += f"\n\nUy max = {dy.max():.2e}"  # type: ignore [union-attr]
            summary += f"\nUy min = {dy.min():.2e}"  # type: ignore [union-attr]

        if self.dim == 3:
            dz = self.get_result("uz", at_nodes=True)
            summary += f"\n\nUz max = {dz.max():.2e}"  # type: ignore [union-attr]
            summary += f"\nUz min = {dz.min():.2e}"  # type: ignore [union-attr]

        return summary
