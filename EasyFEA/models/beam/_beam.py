# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from abc import abstractmethod
from typing import TYPE_CHECKING

# utilities
import numpy as np

# geom
from ...geoms import Line, as_coords, normalize

# fem
from ...fem import FeArray
from ...fem._structural import get_frame
from . import formulations, _section

if TYPE_CHECKING:
    from ...fem import Mesh, _GroupElem, Kinematics

# materials
from .._utils import _IModel, _format_parameter
from ...utilities import _params, _types, Tic

# ----------------------------------------------
# Beam
# ----------------------------------------------


class _Beam(_IModel):
    """Beam class model."""

    # number of created beams
    __num_beams = -1

    ky = _params.PositiveScalarParameter()
    """Shear correction factor along y (pairs with Iz), reset by each ``section``.
    Cowper at ν = 0 unless set."""

    kz = _params.PositiveScalarParameter()
    """Shear correction factor along z (pairs with Iy), reset by each ``section``.
    Cowper at ν = 0 unless set."""

    @property
    def dim(self):
        return self.__dim

    @property
    def thickness(self) -> float:
        return 1.0

    @property
    def area(self) -> float:
        """cross-section area."""
        return self.__area

    @property
    def Iy(self) -> float:
        """squared moment of the cross-section around y-axis.\n
        int_S z^2 dS"""
        return self.__Iy

    @property
    def Iz(self) -> float:
        """squared moment of the cross-section around z-axis.\n
        int_S y^2 dS"""
        return self.__Iz

    @property
    def J(self) -> float:
        """polar area moment of inertia (Iy + Iz)."""
        return self.__J

    @property
    def volume(self) -> float:
        """area times the line's length."""
        return self.area * self.line.length

    def __init__(
        self,
        dim: int,
        line: Line,
        section: "Mesh",
        y_axis: _types.Coords = (0, 1, 0),
        formulation: formulations.BeamFormulation = formulations.EulerBernoulli,
    ):
        """Creates a beam.

        Parameters
        ----------
        dim : int
            ceam dimension (1D, 2D or 3D)
        line : Line
            line characterizing the neutral fiber.
        section : Mesh
            beam cross-section.\n
            Must be a 2D mesh belonging to the 2D space.\n
            The cross-section will automatically be centered on its center of gravity.
        y_axis: _types.Coords, optional
            vertical cross-beam axis, by default (0,1,0)
        formulation : BeamFormulation, optional
            beam element, by default Formulations.EulerBernoulli
        """

        _Beam.__num_beams += 1
        self.__name = f"beam{_Beam.__num_beams}"

        self.__dim: int = dim
        self.__line: Line = line

        self.section = section

        self.y_axis = y_axis  # type: ignore [assignment]

        self.formulation = formulation

    @property
    def line(self) -> Line:
        """average fiber line of the beam."""
        return self.__line

    @property
    def section(self) -> "Mesh":
        """beam cross-section in (x,y) plane"""
        return self.__section

    @section.setter
    def section(self, section: "Mesh") -> None:
        assert section.in_dim == 2, (
            "The cross-beam section must be contained in the (x,y) plane."
        )
        if section.is_partitioned:
            raise NotImplementedError(
                "Beams are serial-only: this section is partitioned over the ranks, run with EASYFEA_MPI=off."
            )
        # make sure that the section is centered in (0,0)
        section.translate(*-section.center)
        Iyz = _section.get_product_moment_yz(section)
        assert np.abs(Iyz) <= 1e-9, "The section must have at least 1 symetry axis."
        self.need_update()
        self.__section: Mesh = section
        self.__area = _section.get_area(section)
        self.__Iy = _section.get_second_moment_y(section)
        self.__Iz = _section.get_second_moment_z(section)
        self.__J = _section.get_torsion_constant(section)
        self.ky, self.kz = _section.get_shear_correction_factors(section)

    @property
    def x_axis(self) -> _types.FloatArray:
        """perpendicular cross-beam axis (fiber)"""
        return self.__line.unit_vector

    @property
    def y_axis(self) -> _types.FloatArray:
        """vertical cross-beam axis"""
        return self.__y_axis.copy()

    @y_axis.setter
    def y_axis(self, value: _types.Coords):
        # set y axis
        x_axis = self.x_axis
        y_axis = normalize(as_coords(value))

        # check that the yaxis is not colinear to the fiber axis
        cross_prod = np.cross(x_axis, y_axis)
        if np.linalg.norm(cross_prod) <= 1e-12:
            # create a new y-axis
            y_axis = normalize(np.cross([0, 0, 1], x_axis))
            print(
                f"The beam's vertical axis has been selected incorrectly (collinear with the beam x-axis).\nAxis {np.array_str(y_axis, precision=3)} has been assigned for {self.name}."
            )
        else:
            # get the horizontal direction of the beam
            z_axis = normalize(np.cross(x_axis, y_axis))
            # make sure that x,y,z are orthogonal
            y_axis = normalize(np.cross(z_axis, x_axis))

        self.need_update()

        self.__y_axis = y_axis

    @property
    def formulation(self) -> formulations.BeamFormulation:
        """beam element (a ``BeamFormulation``); editable"""
        return self.__formulation

    @formulation.setter
    def formulation(self, value: formulations.BeamFormulation) -> None:
        if not isinstance(value, formulations.BeamFormulation):
            raise TypeError("formulation must be a BeamFormulation.")
        self.need_update()
        self.__formulation = value

    @property
    def name(self) -> str:
        """beam name/tag"""
        return self.__name

    @property
    def num_dofs_per_node(self) -> int:
        """Degrees of freedom per node
        1D -> [u1, . . . , un]\n
        2D -> [u1, v1, rz1, . . ., un, vn, rzn]\n
        3D -> [u1, v1, w1, rx1, ry1, rz1, . . ., u2, v2, w2, rx2, ry2, rz2]"""
        if self.__dim == 1:
            return 1  # u
        elif self.__dim == 2:
            return 3  # u v rz
        elif self.__dim == 3:
            return 6  # u v w rx ry rz
        return self.__dim

    @abstractmethod
    def get_stiffness_matrix(self) -> _types.FloatArray:
        """Stiffness (dof_n, dof_n) on every generalized strain: 1D [ux'], 2D [ux', rz', gy], 3D [ux', rx', ry', rz', gy, gz]."""
        return None  # type: ignore [return-value]

    @abstractmethod
    def get_mass_matrix(self) -> _types.FloatArray:
        """Returns a matrix characterizing the beam's mass behavior."""
        return None  # type: ignore [return-value]

    def __str__(self) -> str:
        text = f"{self.name} {super().__str__()}"
        for name in ("area", "Iz", "Iy", "J"):
            text += f"\n{name} = {_format_parameter(getattr(self, name))}"
        return text


class Isotropic(_Beam):
    """Isotropic elastic beam."""

    def __init__(
        self,
        dim: int,
        line: Line,
        section: "Mesh",
        E: float,
        v: float,
        y_axis: _types.Coords = (0, 1, 0),
        formulation: formulations.BeamFormulation = formulations.EulerBernoulli,
    ):
        """Creates an isotropic elastic beam.

        Parameters
        ----------
        dim : int
            Beam dimension (1D, 2D or 3D)
        line : Line
            Line characterizing the neutral fiber.
        section : Mesh
            Beam cross-section
        E : float
            Young's module
        v : float
            Poisson's ratio
        y_axis: _types.Coords, optional
            vertical cross-beam axis, by default (0,1,0)
        formulation : BeamFormulation, optional
            beam element, by default Formulations.EulerBernoulli
        """

        _Beam.__init__(
            self,
            dim,
            line,
            section,
            y_axis,
            formulation,
        )

        self.E = E
        self.v = v

    E: float = _params.PositiveScalarParameter()
    """Young's modulus"""

    v: float = _params.IntervalooScalarParameter(inf=-1, sup=0.5)
    """Poisson's ratio"""

    @property
    def mu(self) -> float:
        """shear modulus (G)"""
        return self.E / (2 * (1 + self.v))

    def get_stiffness_matrix(self) -> _types.FloatArray:
        dim = self.dim
        A = self.area
        E = self.E
        mu = self.mu
        if dim == 1:
            return np.diag([E * A])
        elif dim == 2:
            return np.diag([E * A, E * self.Iz, self.ky * mu * A])
        return np.diag(
            [
                E * A,
                mu * self.J,
                E * self.Iy,
                E * self.Iz,
                self.ky * mu * A,
                self.kz * mu * A,
            ]
        )

    def get_mass_matrix(self) -> _types.FloatArray:
        dim = self.dim
        A = self.area

        if dim == 1:
            # u = [u1, . . . , un]
            M = np.diag([A])
        elif dim == 2:
            # u = [u1, v1, rz1, . . . , un, vn, rzn]
            M = np.diag([A, A, 0])
        elif dim == 3:
            # u = [u1, v1, w1, rx1, ry1 rz1, . . . , un, vn, wn, rxn, ryn rzn]
            M = np.diag([A, A, A, 0, 0, 0])

        return M


class _BeamStructure(_IModel):
    """The beams of a `simulations.Beam`, which builds it: the one model a simulation takes."""

    @property
    def dim(self) -> int:
        """model dimensions  \n
        1D -> tension compression \n
        2D -> tension compression + bending + flexion \n
        3D -> all
        """
        return self.__dim

    @property
    def thickness(self) -> float:
        """The beam structure can have several beams and therefore different sections.\n
        You need to look at the section of the beam you are interested in."""
        return None  # type: ignore [return-value]

    def __str__(self) -> str:
        return "\n\n".join(str(beam) for beam in self.__list_beam)

    @property
    def areas(self) -> list[float]:
        """beams areas"""
        return [beam.area for beam in self.__list_beam]

    def __init__(self, list_beam: list[_Beam]) -> None:
        """Creates a beam structure.

        Parameters
        ----------
        list_beam : list[_Beam]
            Beam list
        """

        dims = [beam.dim for beam in list_beam]
        assert len(set(dims)) == 1, "The structure must use identical beams dimensions."

        self.__dim: int = dims[0]

        self.__list_beam: list[_Beam] = list_beam

        self.__dof_n = list_beam[0].num_dofs_per_node

    @property
    def list_beam(self) -> list[_Beam]:
        return self.__list_beam

    @property
    def num_beams(self) -> int:
        """Number of beams in the structure"""
        return len(self.__list_beam)

    @property
    def num_dofs_per_node(self) -> int:
        """Degrees of freedom per node.\n
        1D -> [u1, . . . , un]\n
        2D -> [u1, v1, rz1, . . ., un, vn, rzn]\n
        3D -> [u1, v1, w1, rx1, ry1, rz1, . . ., u2, v2, w2, rx2, ry2, rz2]
        """
        return self.__dof_n

    def get_unknowns(self) -> list[str]:
        """Unknowns per node."""
        return formulations.BeamFormulation.UNKNOWNS[self.__dim]

    def get_formulations(
        self, group_elem: "_GroupElem"
    ) -> dict[formulations.BeamFormulation, _types.IntArray]:
        """Elements of each formulation in the structure."""
        elements: dict[formulations.BeamFormulation, list] = {}
        for beam in self.__list_beam:
            elems = group_elem.get_elements_tag(beam.name)
            elements.setdefault(beam.formulation, []).append(elems)
        return {f: np.concatenate(elems) for f, elems in elements.items()}

    def get_element_stiffness_matrices(
        self, group_elem: "_GroupElem"
    ) -> _types.FloatArray:
        """Each element's beam ``get_stiffness_matrix()``: (Ne, dof_n, dof_n)."""
        D_e = np.zeros((group_elem.num_elements, self.__dof_n, self.__dof_n))
        for beam in self.__list_beam:
            D_e[group_elem.get_elements_tag(beam.name)] = beam.get_stiffness_matrix()
        return D_e

    def get_element_mass_matrices(self, group_elem: "_GroupElem") -> _types.FloatArray:
        """Each element's beam ``get_mass_matrix()``: (Ne, dof_n, dof_n)."""
        M_e = np.zeros((group_elem.num_elements, self.__dof_n, self.__dof_n))
        for beam in self.__list_beam:
            M_e[group_elem.get_elements_tag(beam.name)] = beam.get_mass_matrix()
        return M_e

    def get_frame(self, group_elem: "_GroupElem") -> _types.FloatArray:
        """Each element's frame from its beam's ``y_axis``: (Ne, 3, 3), 0 off the beams."""
        y_axis_e = self.get_axis(group_elem)[1]
        elements = np.flatnonzero(y_axis_e.any(axis=1))
        frame_e = np.zeros((group_elem.num_elements, 3, 3))
        frame_e[elements] = get_frame(group_elem, y_axis_e[elements], elements)
        return frame_e

    def compute_epsilon(self, kinematics: "Kinematics") -> FeArray.FeArrayALike:
        """Generalized strains ``B · u_e`` at the kinematics' points, the rows of ``D``: 1D [ux'], 2D [ux', rz', gy], 3D [ux', rx', ry', rz', gy, gz]; 0 on a strain an element's formulation lacks."""
        group_elem = kinematics.group_elem
        frame_e = self.get_frame(group_elem)
        u_e_q = kinematics.displacement_e_q
        Epsilon_e_q = FeArray.zeros(*u_e_q.shape[:2], self.__dof_n)
        for formulation, elems in self.get_formulations(group_elem).items():
            B_e_q = formulation.get_strain_matrix(
                group_elem, frame_e, self.dim, kinematics.matrix_type
            )
            Epsilon_e_q[elems] = (B_e_q @ u_e_q)[elems]
        return Epsilon_e_q

    def compute_internal_forces(self, kinematics: "Kinematics") -> FeArray.FeArrayALike:
        """Internal forces from each element's formulation: 1D [N], 2D [N, Mz, Ty], 3D [N, Mx, My, Mz, Ty, Tz]."""
        group_elem = kinematics.group_elem
        D_e = self.get_element_stiffness_matrices(group_elem)
        frame_e = self.get_frame(group_elem)
        u_e_q = kinematics.displacement_e_q
        forces_e_q = FeArray.zeros(*u_e_q.shape[:2], self.__dof_n)
        for formulation, elems in self.get_formulations(group_elem).items():
            forces_e_q[elems] = formulation.compute_internal_forces(
                group_elem, D_e, frame_e, u_e_q, kinematics.matrix_type
            )[elems]
        return forces_e_q

    def compute_sigma(self, kinematics: "Kinematics") -> FeArray.FeArrayALike:
        """Stresses from the internal forces: 1D [Sxx], 2D [Sxx, Syy, Sxy], 3D [Sxx, Syy, Szz, Syz, Sxz, Sxy]."""
        # Example in matlab with FEMObject: https://github.com/fpled/FEMObject/blob/master
        # /BASIC/MODEL/MATERIALS/@ELAS_BEAM/sigma.m

        group_elem = kinematics.group_elem
        Ne = group_elem.num_elements
        Nq = group_elem.get_gauss(kinematics.matrix_type).num_quadrature_points

        dim = self.dim

        internal_forces_e_q = self.compute_internal_forces(kinematics)

        tic = Tic()

        S_e_q = FeArray.zeros(Ne, Nq)
        Iy_e_q = np.zeros_like(S_e_q)
        Iz_e_q = np.zeros_like(S_e_q)
        J_e_q = np.zeros_like(S_e_q)
        for beam in self.list_beam:
            elems = group_elem.get_elements_tag(beam.name)
            S_e_q[elems] = beam.area
            Iy_e_q[elems] = beam.Iy
            Iz_e_q[elems] = beam.Iz
            J_e_q[elems] = beam.J

        y_e_q = np.sqrt(S_e_q)
        z_e_q = np.sqrt(S_e_q)

        N_e_q = internal_forces_e_q[:, :, 0]

        if dim == 1:
            # [Sxx]
            Sigma_e_q = np.zeros((Ne, Nq, 1))
            Sigma_e_q[:, :, 0] = N_e_q / S_e_q  # Sxx = N/S
        elif dim == 2:
            # [Sxx, Syy, Sxy]
            # [Sxx, 0, 0] for euler bernouilli
            Sigma_e_q = np.zeros((Ne, Nq, 3))

            Mz_e_q = internal_forces_e_q[:, :, 1]
            Sigma_e_q[:, :, 0] = N_e_q / S_e_q - (
                Mz_e_q * y_e_q / Iz_e_q
            )  # Sxx = N/S - Mz*y/Iz
            Sigma_e_q[:, :, 1] = 0

            Sigma_e_q[:, :, 2] = 0
        elif dim == 3:
            # [Sxx, Syy, Szz, Syz, Sxz, Sxy]
            Sigma_e_q = np.zeros((Ne, Nq, 6))

            Mx_e_q = internal_forces_e_q[:, :, 1]
            My_e_q = internal_forces_e_q[:, :, 2]
            Mz_e_q = internal_forces_e_q[:, :, 3]

            Sigma_e_q[:, :, 0] = (
                N_e_q / S_e_q + My_e_q / Iy_e_q * z_e_q - Mz_e_q / Iz_e_q * y_e_q
            )  # Sxx = N/S + My/Iy*z - Mz/Iz*y
            Sigma_e_q[:, :, 1] = 0
            Sigma_e_q[:, :, 2] = 0
            Sigma_e_q[:, :, 3] = 0
            # Ty = Tz = 0 with euler bernoulli beam
            Sigma_e_q[:, :, 4] = Mx_e_q / J_e_q * y_e_q  # Sxz = Tz/S + Mx/Ix*y
            Sigma_e_q[:, :, 5] = -Mx_e_q / J_e_q * z_e_q  # Sxy = Ty/S - Mx/Ix*z

        tic.tac("Matrix", "Sigma_e_q", False)

        return FeArray.asfearray(Sigma_e_q)

    def get_axis(
        self, group_elem: "_GroupElem"
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the fiber and cross bar vertical axis on every elements.\n
        return x_axis_e, y_axis_e"""

        if group_elem.dim != 1:
            return None  # type: ignore [return-value]

        Ne = group_elem.num_elements

        x_axis_e = np.zeros((Ne, 3), dtype=float)
        y_axis_e = np.zeros((Ne, 3), dtype=float)

        for beam in self.__list_beam:
            elems = group_elem.get_elements_tag(beam.name)
            x_axis_e[elems] = beam.x_axis
            y_axis_e[elems] = beam.y_axis

        return x_axis_e, y_axis_e
