# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.fem import ElemType, Kinematics, MatrixType, Mesh, Mesher
from easyfea.geoms import Circle, Domain, Line
from easyfea.models.beam import Isotropic
from easyfea.models.beam._beam import _BeamStructure
from easyfea.models.beam.formulations import EulerBernoulli, Timoshenko

from tests._numerics import rel_error

TOL = 1e-12
B, H, L = 0.1, 0.2, 2.0
E, v = 210.0, 0.3


def _rectangle(x0: float = 0.0):
    """B along x, H along y, offset by `x0` to check the centering."""
    rectangle = Domain((x0, 0), (x0 + B, H), B / 4)
    return rectangle.create_mesh_2d([], ElemType.QUAD4, is_organised=True)


def _beam(dim: int = 3, line: Line | None = None, section=None, **kwargs) -> Isotropic:
    if line is None:
        line = Line((0, 0), (L, 0), L / 4)
    if section is None:
        section = _rectangle()
    return Isotropic(
        dim,
        line,
        section,
        E,
        v,
        **kwargs,
    )


def _partitioned_section():
    """One rank's piece of a rectangle, shared by the ranks."""
    mesher = Mesher()
    mesher._create_surfaces(Domain((0, 0), (B, H), B / 4))
    mesher._generate_mesh(2, ElemType.TRI3)
    piece = mesher._get_meshes(2)[0]
    piece.is_partitioned = True
    return piece


def _structure(dim: int, formulation=EulerBernoulli, list_beam=None):
    """(structure, group_elem, x): beams along x, meshed with SEG3."""
    list_beam = [_beam(dim)] if list_beam is None else list_beam
    for beam in list_beam:
        beam.formulation = formulation
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG3)
    structure = _BeamStructure(list_beam)
    return structure, mesh.group_elem, mesh.coord[:, 0]


def _axial(structure, x, a: float) -> np.ndarray:
    """Nodal dofs of u = a x, nothing else."""
    values = np.zeros((x.size, structure.num_dofs_per_node))
    values[:, 0] = a * x
    return values.ravel()


# ----------------------------------------------
# _Beam
# ----------------------------------------------


def test_beam_prints_its_name_and_section_properties():
    beam = _beam()
    text = str(beam)

    assert text.startswith(beam.name)
    assert all(f"\n{name} = " in text for name in ("area", "Iz", "Iy", "J"))


def test_beam_area_is_b_h():
    assert np.isclose(_beam().area, B * H)


def test_beam_iy_is_h_b3_over_12():
    assert np.isclose(_beam().Iy, H * B**3 / 12)


def test_beam_iz_is_b_h3_over_12():
    assert np.isclose(_beam().Iz, B * H**3 / 12)


def test_beam_j_is_iy_plus_iz():
    beam = _beam()

    assert np.isclose(beam.J, beam.Iy + beam.Iz)


def test_beam_volume_is_b_h_l():
    inclined = Line((0, 0), (0.6 * L, 0.8 * L), L / 4)

    assert np.isclose(_beam(line=inclined).volume, B * H * L)


def test_beam_line_is_the_neutral_fiber():
    line = Line((0, 0), (L, 0), L / 4)

    assert _beam(line=line).line is line


def test_beam_section_is_centered_on_its_centroid():
    beam = _beam(section=_rectangle(x0=5.0))

    assert np.allclose(beam.section.center, 0.0)
    assert np.isclose(beam.Iy, H * B**3 / 12)


def test_beam_section_must_lie_in_the_xy_plane():
    rectangle = Domain((0, 0), (B, H), B / 2)
    section = rectangle.create_mesh_extrusion([], [0, 0, B], [1], ElemType.HEXA8)
    with pytest.raises(AssertionError, match="plane"):
        _beam(section=section)


def test_beam_refuses_a_partitioned_section():
    section = _partitioned_section()

    with pytest.raises(NotImplementedError, match="serial-only"):
        _beam(section=section)


def test_beam_x_axis_is_the_line_direction():
    diagonal = Line((0, 0), (1, 1), 0.5)
    beam = _beam(line=diagonal)

    assert np.allclose(beam.x_axis, np.array([1, 1, 0]) / np.sqrt(2))


def test_beam_y_axis_is_made_unit_and_orthogonal_to_the_fiber():
    assert np.allclose(_beam(y_axis=(0, 1, 0)).y_axis, (0, 1, 0))
    assert np.allclose(_beam(y_axis=(1, 1, 0)).y_axis, (0, 1, 0))
    assert np.allclose(_beam(y_axis=(0, 0, 3)).y_axis, (0, 0, 1))


def test_beam_y_axis_along_the_fiber_falls_back_to_z_cross_x():
    assert np.allclose(_beam(y_axis=(1, 0, 0)).y_axis, (0, 1, 0))


def test_beam_formulation_must_be_a_beam_formulation(subtests):
    beam = _beam()
    for value in ("Timoshenko", type(Timoshenko), None):
        with subtests.test(value=value):
            with pytest.raises(TypeError, match="BeamFormulation"):
                beam.formulation = value


def test_beam_name_is_unique():
    first, second = _beam(), _beam()

    assert first.name.startswith("beam") and first.name != second.name


DOF_N = {1: 1, 2: 3, 3: 6}
"""Beam dofs per node, per dimension."""


def test_beam_dof_n_per_dimension():
    assert {dim: _beam(dim).num_dofs_per_node for dim in DOF_N} == DOF_N


def _d(dim: int) -> list[float]:
    A, Iy, Iz = B * H, H * B**3 / 12, B * H**3 / 12
    mu = E / (2 * (1 + v))
    return {
        1: [E * A],
        2: [E * A, E * Iz, mu * 5 / 6 * A],
        3: [
            E * A,
            mu * (Iy + Iz),
            E * Iy,
            E * Iz,
            5 / 6 * mu * A,
            5 / 6 * mu * A,
        ],
    }[dim]


BEAMS = [
    (1, EulerBernoulli),
    (2, EulerBernoulli),
    (2, Timoshenko),
    (3, EulerBernoulli),
    (3, Timoshenko),
]
"""(dim, formulation) of every beam kinematics."""


def test_beam_get_stiffness_matrix_is_the_section_stiffness(subtests):
    for dim in (1, 2, 3):
        with subtests.test(dim=dim):
            beam = _beam(dim)
            beam.ky = beam.kz = 5 / 6
            assert rel_error(beam.get_stiffness_matrix(), np.diag(_d(dim))) < TOL


def test_beam_get_mass_matrix_is_the_section_area_on_translations(subtests):
    for dim, diagonal in [(1, [1]), (2, [1, 1, 0]), (3, [1, 1, 1, 0, 0, 0])]:
        with subtests.test(dim=dim):
            assert (
                rel_error(_beam(dim).get_mass_matrix(), B * H * np.diag(diagonal)) < TOL
            )


def test_beam_structure_get_frame_has_the_beam_axes_as_columns():
    diagonal = Line((0, 0), (1, 1), 0.5)
    beam = _beam(line=diagonal, y_axis=(0, 0, 1))
    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG2)
    for P in _BeamStructure(list_beam).get_frame(mesh.group_elem):
        assert rel_error(P.T @ P, np.eye(3)) < TOL
        assert np.allclose(P[:, 0], beam.x_axis) and np.allclose(P[:, 1], beam.y_axis)
        assert np.allclose(P[:, 2], np.cross(beam.x_axis, beam.y_axis))


def _circle():
    circle = Circle((0, 0), 0.2, 0.02, is_filled=True)
    return circle.create_mesh_2d([], ElemType.TRI6)


def test_beam_ky_kz_of_a_rectangle_are_5_6(subtests):
    rectangle = Domain((0, 0), (B, H), B / 10)
    section = rectangle.create_mesh_2d([], ElemType.QUAD8, is_organised=True)
    beam = _beam(section=section)
    for name in ("ky", "kz"):
        with subtests.test(factor=name):
            assert abs(getattr(beam, name) - 5 / 6) < 1e-2


def test_beam_ky_kz_of_a_circle_are_6_7(subtests):
    beam = _beam(section=_circle())
    for name in ("ky", "kz"):
        with subtests.test(factor=name):
            assert abs(getattr(beam, name) - 6 / 7) < 1e-2


def test_beam_a_new_section_recomputes_ky_kz(subtests):
    beam = _beam()
    beam.ky = beam.kz = 0.49

    beam.section = _circle()

    for name in ("ky", "kz"):
        with subtests.test(factor=name):
            assert abs(getattr(beam, name) - 6 / 7) < 1e-2


def test_beam_ky_kz_of_a_section_of_two_element_types_are_5_6(subtests):
    left = Domain((0, 0), (B / 2, H), B / 10)
    right = Domain((B / 2, 0), (B, H), B / 10)
    halves = [
        left.create_mesh_2d([], ElemType.TRI6, is_organised=True),
        right.create_mesh_2d([], ElemType.QUAD8, is_organised=True),
    ]
    beam = _beam(section=Mesh.merge(halves))
    for name in ("ky", "kz"):
        with subtests.test(factor=name):
            assert abs(getattr(beam, name) - 5 / 6) < 1e-2


# ----------------------------------------------
# Isotropic
# ----------------------------------------------


def test_isotropic_mu_is_e_over_2_1_plus_v():
    assert np.isclose(_beam().mu, E / (2 * (1 + v)))


def test_isotropic_rejects_unphysical_moduli(subtests):
    line = Line((0, 0), (L, 0), L / 4)
    section = _rectangle()
    for E_, v_ in [(-1.0, 0.3), (1.0, 0.5), (1.0, -1.0)]:
        with subtests.test(E=E_, v=v_):
            with pytest.raises(AssertionError):
                Isotropic(
                    3,
                    line,
                    section,
                    E_,
                    v_,
                )


def test_isotropic_rejects_heterogeneous_moduli(subtests):
    line = Line((0, 0), (L, 0), L / 4)
    section = _rectangle()
    for name, E_, v_ in [("E", np.full(3, E), v), ("v", E, np.full(3, v))]:
        with subtests.test(field=name):
            with pytest.raises(AssertionError, match="scalar"):
                Isotropic(
                    2,
                    line,
                    section,
                    E_,
                    v_,
                )


# ----------------------------------------------
# _BeamStructure
# ----------------------------------------------


def _two_beams(dim: int) -> list[Isotropic]:
    """Two beams in a row along x, the second twice as wide."""
    wide_rectangle = Domain((0, 0), (2 * B, H), B / 4)
    wide = wide_rectangle.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    first_line = Line((0, 0), (L, 0), L / 4)
    second_line = Line((L, 0), (2 * L, 0), L / 4)
    return [_beam(dim, line=first_line), _beam(dim, line=second_line, section=wide)]


def test_beam_structure_list_beam_is_the_given_one():
    list_beam = _two_beams(2)

    assert _BeamStructure(list_beam).list_beam == list_beam


def test_beam_structure_num_beams_counts_them():
    assert _BeamStructure(_two_beams(2)).num_beams == 2


def test_beam_structure_areas_per_beam():
    assert np.allclose(_BeamStructure(_two_beams(2)).areas, [B * H, 2 * B * H])


def test_beam_structure_dof_n_is_the_beams_one():
    dof_n = {dim: _BeamStructure([_beam(dim)]).num_dofs_per_node for dim in DOF_N}
    assert dof_n == DOF_N


def test_beam_structure_rejects_mixed_dimensions():
    with pytest.raises(AssertionError, match="identical beams dimensions"):
        _BeamStructure([_beam(2), _beam(3)])


def test_beam_structure_get_element_stiffness_matrices_gives_each_element_its_beam_d(
    subtests,
):
    list_beam = _two_beams(2)
    structure, group_elem, _ = _structure(2, list_beam=list_beam)
    D_e = structure.get_element_stiffness_matrices(group_elem)
    for index, beam in enumerate(list_beam):
        with subtests.test(beam=index):
            elems = group_elem.get_elements_tag(beam.name)
            D = np.broadcast_to(beam.get_stiffness_matrix(), D_e[elems].shape)
            assert rel_error(D_e[elems], D) < TOL


AXIAL = 1e-3


def _stretched(dim: int, formulation):
    structure, group_elem, x = _structure(dim, formulation)
    kinematics = Kinematics(group_elem, _axial(structure, x, AXIAL), MatrixType.BEAM)
    return structure, kinematics


def test_beam_structure_compute_epsilon_of_a_stretch_is_axial(subtests):
    for dim, formulation in BEAMS:
        with subtests.test(dim=dim, formulation=formulation):
            structure, kinematics = _stretched(dim, formulation)
            eps = structure.compute_epsilon(kinematics)
            expected = np.zeros(eps.shape[-1])
            expected[0] = AXIAL

            assert rel_error(eps, np.broadcast_to(expected, eps.shape), AXIAL) < 1e-10


def test_beam_structure_compute_internal_forces_of_a_stretch_is_e_a_eps(subtests):
    for dim, formulation in BEAMS:
        with subtests.test(dim=dim, formulation=formulation):
            structure, kinematics = _stretched(dim, formulation)
            forces = structure.compute_internal_forces(kinematics)
            expected = np.zeros(forces.shape[-1])
            expected[0] = E * B * H * AXIAL

            expected = np.broadcast_to(expected, forces.shape)
            assert rel_error(forces, expected, E * B * H * AXIAL) < 1e-10


def test_beam_structure_compute_sigma_of_a_stretch_is_e_eps(subtests):
    for dim, num_strains in [(1, 1), (2, 3), (3, 6)]:
        with subtests.test(dim=dim):
            structure, kinematics = _stretched(dim, EulerBernoulli)
            sigma = structure.compute_sigma(kinematics)
            expected = np.zeros(num_strains)
            expected[0] = E * AXIAL

            expected = np.broadcast_to(expected, sigma.shape)
            assert rel_error(sigma, expected, E * AXIAL) < 1e-10


def test_beam_structure_get_axis_gives_each_element_its_beam_axes(subtests):
    horizontal = Line((0, 0), (L, 0), L / 4)
    vertical = Line((L, 0), (L, L), L / 4)
    list_beam = [_beam(3, line=horizontal), _beam(3, line=vertical, y_axis=(-1, 0, 0))]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG2)
    x_axis_e, y_axis_e = _BeamStructure(list_beam).get_axis(mesh.group_elem)
    for index, beam in enumerate(list_beam):
        with subtests.test(beam=index):
            elems = mesh.group_elem.get_elements_tag(beam.name)
            assert np.allclose(x_axis_e[elems], beam.x_axis)
            assert np.allclose(y_axis_e[elems], beam.y_axis)


def test_beam_structure_get_axis_is_none_off_a_line_mesh():
    assert _BeamStructure([_beam(3)]).get_axis(_rectangle().group_elem) is None
