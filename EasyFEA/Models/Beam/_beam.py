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
from ...fem._structural import get_frame_e
from . import Formulations, _section

if TYPE_CHECKING:
    from ...fem import Mesh, _GroupElem, Kinematics

# materials
from .._utils import _IModel, _Format_parameter
from ...utilities import _params, _types, Tic

# ----------------------------------------------
# Beam
# ----------------------------------------------


class _Beam(_IModel):
    """Beam class model."""

    # number of created beams
    __nBeam = -1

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
        yAxis: _types.Coords = (0, 1, 0),
        formulation: Formulations.BeamFormulation = Formulations.EulerBernoulli,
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
        yAxis: _types.Coords, optional
            vertical cross-beam axis, by default (0,1,0)
        formulation : BeamFormulation, optional
            beam element, by default Formulations.EulerBernoulli
        """

        _Beam.__nBeam += 1
        self.__name = f"beam{_Beam.__nBeam}"

        self.__dim: int = dim
        self.__line: Line = line

        self.section = section

        self.yAxis = yAxis  # type: ignore [assignment]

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
        Iyz = _section.Get_Iyz(section)
        assert np.abs(Iyz) <= 1e-9, "The section must have at least 1 symetry axis."
        self.need_update()
        self.__section: Mesh = section
        self.__area = _section.Get_area(section)
        self.__Iy = _section.Get_Iy(section)
        self.__Iz = _section.Get_Iz(section)
        self.__J = _section.Get_J(section)
        self.ky, self.kz = _section.Get_shear_correction_factors(section)

    @property
    def xAxis(self) -> _types.FloatArray:
        """perpendicular cross-beam axis (fiber)"""
        return self.__line.unit_vector

    @property
    def yAxis(self) -> _types.FloatArray:
        """vertical cross-beam axis"""
        return self.__yAxis.copy()

    @yAxis.setter
    def yAxis(self, value: _types.Coords):
        # set y axis
        xAxis = self.xAxis
        yAxis = normalize(as_coords(value))

        # check that the yaxis is not colinear to the fiber axis
        crossProd = np.cross(xAxis, yAxis)
        if np.linalg.norm(crossProd) <= 1e-12:
            # create a new y-axis
            yAxis = normalize(np.cross([0, 0, 1], xAxis))
            print(
                f"The beam's vertical axis has been selected incorrectly (collinear with the beam x-axis).\nAxis {np.array_str(yAxis, precision=3)} has been assigned for {self.name}."
            )
        else:
            # get the horizontal direction of the beam
            zAxis = normalize(np.cross(xAxis, yAxis))
            # make sure that x,y,z are orthogonal
            yAxis = normalize(np.cross(zAxis, xAxis))

        self.need_update()

        self.__yAxis = yAxis

    @property
    def formulation(self) -> Formulations.BeamFormulation:
        """beam element (a ``BeamFormulation``); editable"""
        return self.__formulation

    @formulation.setter
    def formulation(self, value: Formulations.BeamFormulation) -> None:
        if not isinstance(value, Formulations.BeamFormulation):
            raise TypeError("formulation must be a BeamFormulation.")
        self.need_update()
        self.__formulation = value

    @property
    def name(self) -> str:
        """beam name/tag"""
        return self.__name

    @property
    def dof_n(self) -> int:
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
    def Get_D(self) -> _types.FloatArray:
        """Stiffness (dof_n, dof_n) on every generalized strain: 1D [ux'], 2D [ux', rz', gy], 3D [ux', rx', ry', rz', gy, gz]."""
        return None  # type: ignore [return-value]

    @abstractmethod
    def Get_M(self) -> _types.FloatArray:
        """Returns a matrix characterizing the beam's mass behavior."""
        return None  # type: ignore [return-value]

    def __str__(self) -> str:
        text = f"{self.name} {super().__str__()}"
        for name in ("area", "Iz", "Iy", "J"):
            text += f"\n{name} = {_Format_parameter(getattr(self, name))}"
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
        yAxis: _types.Coords = (0, 1, 0),
        formulation: Formulations.BeamFormulation = Formulations.EulerBernoulli,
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
        yAxis: _types.Coords, optional
            vertical cross-beam axis, by default (0,1,0)
        formulation : BeamFormulation, optional
            beam element, by default Formulations.EulerBernoulli
        """

        _Beam.__init__(
            self,
            dim,
            line,
            section,
            yAxis,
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

    def Get_D(self) -> _types.FloatArray:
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

    def Get_M(self) -> _types.FloatArray:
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
    """The beams of a `Simulations.Beam`, which builds it: the one model a simulation takes."""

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

        self.__dof_n = list_beam[0].dof_n

    @property
    def list_beam(self) -> list[_Beam]:
        return self.__list_beam

    @property
    def nBeam(self) -> int:
        """Number of beams in the structure"""
        return len(self.__list_beam)

    @property
    def dof_n(self) -> int:
        """Degrees of freedom per node.\n
        1D -> [u1, . . . , un]\n
        2D -> [u1, v1, rz1, . . ., un, vn, rzn]\n
        3D -> [u1, v1, w1, rx1, ry1, rz1, . . ., u2, v2, w2, rx2, ry2, rz2]
        """
        return self.__dof_n

    def Get_unknowns(self) -> list[str]:
        """Unknowns per node."""
        return Formulations.BeamFormulation.UNKNOWNS[self.__dim]

    def Get_formulations_e(
        self, groupElem: "_GroupElem"
    ) -> dict[Formulations.BeamFormulation, _types.IntArray]:
        """Elements of each formulation in the structure."""
        elements: dict[Formulations.BeamFormulation, list] = {}
        for beam in self.__list_beam:
            elems = groupElem.get_elements_tag(beam.name)
            elements.setdefault(beam.formulation, []).append(elems)
        return {f: np.concatenate(elems) for f, elems in elements.items()}

    def Get_D_e(self, groupElem: "_GroupElem") -> _types.FloatArray:
        """Each element's beam ``Get_D()``: (Ne, dof_n, dof_n)."""
        D_e = np.zeros((groupElem.num_elements, self.__dof_n, self.__dof_n))
        for beam in self.__list_beam:
            D_e[groupElem.get_elements_tag(beam.name)] = beam.Get_D()
        return D_e

    def Get_M_e(self, groupElem: "_GroupElem") -> _types.FloatArray:
        """Each element's beam ``Get_M()``: (Ne, dof_n, dof_n)."""
        M_e = np.zeros((groupElem.num_elements, self.__dof_n, self.__dof_n))
        for beam in self.__list_beam:
            M_e[groupElem.get_elements_tag(beam.name)] = beam.Get_M()
        return M_e

    def Get_frame_e(self, groupElem: "_GroupElem") -> _types.FloatArray:
        """Each element's frame from its beam's ``yAxis``: (Ne, 3, 3), 0 off the beams."""
        yAxis_e = self.Get_axis_e(groupElem)[1]
        elements = np.flatnonzero(yAxis_e.any(axis=1))
        frame_e = np.zeros((groupElem.num_elements, 3, 3))
        frame_e[elements] = get_frame_e(groupElem, yAxis_e[elements], elements)
        return frame_e

    def Compute_Epsilon(self, kinematics: "Kinematics") -> FeArray.FeArrayALike:
        """Generalized strains ``B · u_e`` at the kinematics' points, the rows of ``D``: 1D [ux'], 2D [ux', rz', gy], 3D [ux', rx', ry', rz', gy, gz]; 0 on a strain an element's formulation lacks."""
        groupElem = kinematics.group_elem
        frame_e = self.Get_frame_e(groupElem)
        u_e_pg = kinematics.displacement_e_q
        Epsilon_e_pg = FeArray.zeros(*u_e_pg.shape[:2], self.__dof_n)
        for formulation, elems in self.Get_formulations_e(groupElem).items():
            B_e_pg = formulation.Get_B_e_pg(
                groupElem, frame_e, self.dim, kinematics.matrix_type
            )
            Epsilon_e_pg[elems] = (B_e_pg @ u_e_pg)[elems]
        return Epsilon_e_pg

    def Compute_InternalForces(self, kinematics: "Kinematics") -> FeArray.FeArrayALike:
        """Internal forces from each element's formulation: 1D [N], 2D [N, Mz, Ty], 3D [N, Mx, My, Mz, Ty, Tz]."""
        groupElem = kinematics.group_elem
        D_e = self.Get_D_e(groupElem)
        frame_e = self.Get_frame_e(groupElem)
        u_e_pg = kinematics.displacement_e_q
        forces_e_pg = FeArray.zeros(*u_e_pg.shape[:2], self.__dof_n)
        for formulation, elems in self.Get_formulations_e(groupElem).items():
            forces_e_pg[elems] = formulation.Compute_InternalForces(
                groupElem, D_e, frame_e, u_e_pg, kinematics.matrix_type
            )[elems]
        return forces_e_pg

    def Compute_Sigma(self, kinematics: "Kinematics") -> FeArray.FeArrayALike:
        """Stresses from the internal forces: 1D [Sxx], 2D [Sxx, Syy, Sxy], 3D [Sxx, Syy, Szz, Syz, Sxz, Sxy]."""
        # Example in matlab with FEMObject: https://github.com/fpled/FEMObject/blob/master
        # /BASIC/MODEL/MATERIALS/@ELAS_BEAM/sigma.m

        groupElem = kinematics.group_elem
        Ne = groupElem.num_elements
        nPg = groupElem.get_gauss(kinematics.matrix_type).num_quadrature_points

        dim = self.dim

        InternalForces_e_pg = self.Compute_InternalForces(kinematics)

        tic = Tic()

        S_e_pg = FeArray.zeros(Ne, nPg)
        Iy_e_pg = np.zeros_like(S_e_pg)
        Iz_e_pg = np.zeros_like(S_e_pg)
        J_e_pg = np.zeros_like(S_e_pg)
        for beam in self.list_beam:
            elems = groupElem.get_elements_tag(beam.name)
            S_e_pg[elems] = beam.area
            Iy_e_pg[elems] = beam.Iy
            Iz_e_pg[elems] = beam.Iz
            J_e_pg[elems] = beam.J

        y_e_pg = np.sqrt(S_e_pg)
        z_e_pg = np.sqrt(S_e_pg)

        N_e_pg = InternalForces_e_pg[:, :, 0]

        if dim == 1:
            # [Sxx]
            Sigma_e_pg = np.zeros((Ne, nPg, 1))
            Sigma_e_pg[:, :, 0] = N_e_pg / S_e_pg  # Sxx = N/S
        elif dim == 2:
            # [Sxx, Syy, Sxy]
            # [Sxx, 0, 0] for euler bernouilli
            Sigma_e_pg = np.zeros((Ne, nPg, 3))

            Mz_e_pg = InternalForces_e_pg[:, :, 1]
            Sigma_e_pg[:, :, 0] = N_e_pg / S_e_pg - (
                Mz_e_pg * y_e_pg / Iz_e_pg
            )  # Sxx = N/S - Mz*y/Iz
            Sigma_e_pg[:, :, 1] = 0

            Sigma_e_pg[:, :, 2] = 0
        elif dim == 3:
            # [Sxx, Syy, Szz, Syz, Sxz, Sxy]
            Sigma_e_pg = np.zeros((Ne, nPg, 6))

            Mx_e_pg = InternalForces_e_pg[:, :, 1]
            My_e_pg = InternalForces_e_pg[:, :, 2]
            Mz_e_pg = InternalForces_e_pg[:, :, 3]

            Sigma_e_pg[:, :, 0] = (
                N_e_pg / S_e_pg
                + My_e_pg / Iy_e_pg * z_e_pg
                - Mz_e_pg / Iz_e_pg * y_e_pg
            )  # Sxx = N/S + My/Iy*z - Mz/Iz*y
            Sigma_e_pg[:, :, 1] = 0
            Sigma_e_pg[:, :, 2] = 0
            Sigma_e_pg[:, :, 3] = 0
            # Ty = Tz = 0 with euler bernoulli beam
            Sigma_e_pg[:, :, 4] = Mx_e_pg / J_e_pg * y_e_pg  # Sxz = Tz/S + Mx/Ix*y
            Sigma_e_pg[:, :, 5] = -Mx_e_pg / J_e_pg * z_e_pg  # Sxy = Ty/S - Mx/Ix*z

        tic.tac("Matrix", "Sigma_e_pg", False)

        return FeArray.asfearray(Sigma_e_pg)

    def Get_axis_e(
        self, groupElem: "_GroupElem"
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the fiber and cross bar vertical axis on every elements.\n
        return xAxis_e, yAxis_e"""

        if groupElem.dim != 1:
            return None  # type: ignore [return-value]

        Ne = groupElem.num_elements

        xAxis_e = np.zeros((Ne, 3), dtype=float)
        yAxis_e = np.zeros((Ne, 3), dtype=float)

        for beam in self.__list_beam:
            elems = groupElem.get_elements_tag(beam.name)
            xAxis_e[elems] = beam.xAxis
            yAxis_e[elems] = beam.yAxis

        return xAxis_e, yAxis_e
