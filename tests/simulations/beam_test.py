# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable, NamedTuple

import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher, models, simulations
from easyfea.fem import FeArray, MatrixType
from easyfea.geoms import Domain, Line, Point
from easyfea.models.beam.formulations import EulerBernoulli, Timoshenko

from tests._numerics import rel_error
from . import _reference

# Floor is round-off in high-degree shape functions: SEG2 ~1e-13 ... SEG5 ~3e-9.
TOL = 1e-7

E, v = 210000.0, 0.3
B = H = 13.0
F, Q = -800.0, -10.0  # point and distributed loads in y, downward
EI = E * _reference.rect_iz(B, H)
KAPPA = 5 / 6


def _kGA(E: float, A: float, kappa: float = KAPPA) -> float:
    return kappa * E / (2 * (1 + v)) * A


KGA = _kGA(E, B * H)


def _section(b: float = B, h: float = H, elem_type: ElemType = ElemType.TRI3) -> Mesh:
    domain = Domain((-b / 2, -h / 2), (b / 2, h / 2))
    return domain.create_mesh_2d([], elem_type)


def _beam(
    elem_type: ElemType,
    beam_dim: int,
    length: float,
    load_point: float | None = None,
    formulation=EulerBernoulli,
) -> simulations.Beam:
    """A straight beam along x in `length / 10` elements, with a node at `load_point`."""
    line = Line((0, 0), (length, 0), length / 10)
    beam = models.beam.Isotropic(
        beam_dim,
        line,
        _section(),
        E,
        v,
        formulation=formulation,
    )
    beam.ky = beam.kz = KAPPA
    additional_points = [] if load_point is None else [Point(x=load_point)]
    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(
        list_beam, additional_points=additional_points, elem_type=elem_type
    )
    return simulations.Beam(mesh, list_beam)


def _clamp(simu: simulations.Beam, x: float) -> None:
    nodes_clamped = simu.mesh.get_nodes_point((x, 0))
    simu.add_dirichlet(
        nodes_clamped, [0] * simu.get_num_dofs_per_node(), simu.get_unknowns()
    )


def _cantilever(simu: simulations.Beam, length: float) -> None:
    _clamp(simu, 0.0)


def _fixed_fixed(simu: simulations.Beam, length: float) -> None:
    _clamp(simu, 0.0)
    _clamp(simu, length)


def _simply_supported(simu: simulations.Beam, length: float) -> None:
    """Pinned at x=0, roller at x=`length`; in 3D, torsion held at the pin."""
    nodes_pinned = simu.mesh.get_nodes_point((0, 0))
    nodes_roller = simu.mesh.get_nodes_point((length, 0))
    if "z" not in simu.get_unknowns():
        simu.add_dirichlet(nodes_pinned, [0, 0], ["x", "y"])
        simu.add_dirichlet(nodes_roller, [0], ["y"])
    else:
        simu.add_dirichlet(nodes_pinned, [0, 0, 0, 0], ["x", "y", "z", "rx"])
        simu.add_dirichlet(nodes_roller, [0, 0], ["y", "z"])


class Case(NamedTuple):
    """A loaded beam: its closed form, supports, and the point load position (None: distributed)."""

    fields: _reference.BeamFields
    supports: Callable[[simulations.Beam, float], None]
    load_point: float | None


def _cases(length: float) -> dict[str, Case]:
    a, b = length / 2, 0.8 * length
    return {
        "cantilever tip": Case(
            _reference.cantilever_tip(length, F, EI), _cantilever, length
        ),
        "cantilever distributed": Case(
            _reference.cantilever_distributed(length, Q, EI), _cantilever, None
        ),
        "simply supported symmetric": Case(
            _reference.simply_supported(length, a, F, EI), _simply_supported, a
        ),
        "simply supported eccentric": Case(
            _reference.simply_supported(length, b, F, EI), _simply_supported, b
        ),
        "simply supported distributed": Case(
            _reference.simply_supported_distributed(length, Q, EI),
            _simply_supported,
            None,
        ),
        "fixed-fixed symmetric": Case(
            _reference.fixed_fixed(length, a, F, EI), _fixed_fixed, a
        ),
        "fixed-fixed eccentric": Case(
            _reference.fixed_fixed(length, b, F, EI), _fixed_fixed, b
        ),
    }


def _solve(
    case: Case,
    elem_type: ElemType,
    beam_dim: int,
    length: float,
    formulation=EulerBernoulli,
) -> simulations.Beam:
    simu = _beam(
        elem_type,
        beam_dim,
        length,
        case.load_point,
        formulation,
    )
    case.supports(simu, length)
    if case.load_point is None:
        simu.add_line_load(simu.mesh.nodes, [Q], ["y"])
    else:
        nodes_loaded = simu.mesh.get_nodes_point((case.load_point, 0))
        simu.add_neumann(nodes_loaded, [F], ["y"])
    simu.solve()
    return simu


def _x_nodes_and_centers(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    x_n = mesh.coord[:, 0]
    return x_n, x_n[mesh.connect].mean(1)


L_EB = 120.0
EB_CASES = _cases(L_EB)


def test_beam_euler_bernoulli_matches_its_closed_form(subtests):
    """Nodal uy and rz are exact; so are the element shear forces and, under a point load, the piecewise-linear moment."""
    for name, case in EB_CASES.items():
        for elem_type in ElemType.get_list_elem_type(1):
            for beam_dim in (2, 3):
                with subtests.test(
                    case=name, elem_type=str(elem_type), beam_dim=beam_dim
                ):
                    simu = _solve(case, elem_type, beam_dim, L_EB)
                    x_n, x_e = _x_nodes_and_centers(simu.mesh)
                    exact = case.fields

                    assert rel_error(simu.get_result("uy"), exact.uy(x_n)) < TOL
                    assert rel_error(simu.get_result("urz"), exact.rz(x_n)) < TOL
                    Ty = simu.get_result("Ty", at_nodes=False)
                    assert rel_error(Ty, exact.Ty(x_e)) < TOL
                    if case.load_point is not None:
                        Mz = simu.get_result("Mz", at_nodes=False)
                        assert rel_error(Mz, exact.Mz(x_e)) < TOL


# Stocky (L/h ≈ 1.5): shear is ~33 % of the deflection. Exact once the degree reaches uy's.
L_TIMOSHENKO = 20.0
TIMOSHENKO_CASES = {
    name: _cases(L_TIMOSHENKO)[name]
    for name in (
        "cantilever tip",
        "cantilever distributed",
        "simply supported distributed",
    )
}
TOLS_TIP = {"SEG2": 2e-3, "SEG3": 1e-11, "SEG4": 1e-11, "SEG5": 1e-11}
TOLS_DISTRIBUTED = {"SEG2": 2e-2, "SEG3": 1e-5, "SEG4": 1e-6, "SEG5": 1e-11}


def test_beam_timoshenko_adds_the_shear_deflection(subtests):
    for name, case in TIMOSHENKO_CASES.items():
        exact = _reference.timoshenko(case.fields, KGA)
        tols = TOLS_TIP if case.load_point is not None else TOLS_DISTRIBUTED
        for elem_type in ElemType.get_list_elem_type(1):
            tol = tols[str(elem_type)]
            for beam_dim in (2, 3):
                with subtests.test(
                    case=name, elem_type=str(elem_type), beam_dim=beam_dim
                ):
                    simu = _solve(
                        case,
                        elem_type,
                        beam_dim,
                        L_TIMOSHENKO,
                        formulation=Timoshenko,
                    )
                    x_n, x_e = _x_nodes_and_centers(simu.mesh)

                    assert rel_error(simu.get_result("uy"), exact.uy(x_n)) < tol
                    assert rel_error(simu.get_result("urz"), exact.rz(x_n)) < tol
                    Ty = simu.get_result("Ty", at_nodes=False)
                    assert rel_error(Ty, exact.Ty(x_e)) < tol
                    if case.load_point is not None:
                        Mz = simu.get_result("Mz", at_nodes=False)
                        assert rel_error(Mz, exact.Mz(x_e)) < TOL


def test_beam_timoshenko_shear_strain_is_the_shear_force_over_kga(subtests):
    """Under a line load, so that γ varies along the elements."""
    for elem_type in ElemType.get_list_elem_type(1):
        for beam_dim in (2, 3):
            with subtests.test(elem_type=str(elem_type), beam_dim=beam_dim):
                simu = _beam(elem_type, beam_dim, L_TIMOSHENKO, formulation=Timoshenko)
                _cantilever(simu, L_TIMOSHENKO)
                nodes_loaded = simu.mesh.nodes
                simu.add_line_load(nodes_loaded, [Q], ["y"])
                simu.solve()

                strain_e = simu.get_result("strain", at_nodes=False)
                gy = {2: 2, 3: 4}[beam_dim]
                expected = simu.get_result("Ty", at_nodes=False) / KGA
                assert rel_error(strain_e[:, gy], expected) < TOL


def test_beam_gy_gz_are_the_shear_forces_over_kga(subtests):
    """Timoshenko under a line load in y and z; Euler-Bernoulli has no shear strain."""
    for formulation in (Timoshenko, EulerBernoulli):
        with subtests.test(formulation=formulation):
            simu = _beam(ElemType.SEG3, 3, L_TIMOSHENKO, formulation=formulation)
            _cantilever(simu, L_TIMOSHENKO)
            nodes_loaded = simu.mesh.nodes
            simu.add_line_load(nodes_loaded, [Q, 2 * Q], ["y", "z"])
            simu.solve()

            for strain, force in (("gy", "Ty"), ("gz", "Tz")):
                gamma = simu.get_result(strain, at_nodes=False)
                if formulation == Timoshenko:
                    expected = simu.get_result(force, at_nodes=False) / KGA
                    assert rel_error(gamma, expected) < TOL
                else:
                    assert np.abs(gamma).max() == 0


STRAINS = {2: ["ux'", "rz'", "gy"], 3: ["ux'", "rx'", "ry'", "rz'", "gy", "gz"]}


def test_beam_strain_has_every_generalized_strain_whatever_the_formulations(
    subtests,
):
    mixes = [
        (EulerBernoulli, EulerBernoulli),
        (Timoshenko, Timoshenko),
        (EulerBernoulli, Timoshenko),
    ]
    for beam_dim, strains in STRAINS.items():
        for mix in mixes:
            with subtests.test(beam_dim=beam_dim, mix=mix):
                simu, nodes_joint = _two_beams(beam_dim, mix)
                simu.add_connection_fixed(nodes_joint)
                _load_the_joint(simu, nodes_joint)

                strain_e = simu.get_result("strain", at_nodes=False)

                assert strain_e.shape == (simu.mesh.num_elements, len(strains))
                for s, strain in enumerate(strains):
                    values = simu.get_result(strain, at_nodes=False)
                    assert np.array_equal(strain_e[:, s], values)


def test_beam_slender_timoshenko_cantilever_on_a_tri6_section():
    """As `examples/Beam/Beam2.py`: shear correction computed from the TRI6 section, SEG3 exact for the cubic deflection."""
    line = Line((0, 0), (L_EB, 0), L_EB / 10)
    section = _section(elem_type=ElemType.TRI6)
    beam = models.beam.Isotropic(
        2,
        line,
        section,
        E,
        v,
        formulation=Timoshenko,
    )
    kGA = _kGA(E, B * H, beam.ky)
    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG3)
    simu = simulations.Beam(mesh, list_beam)
    _clamp(simu, 0.0)
    nodes_tip = mesh.get_nodes_point((L_EB, 0))
    simu.add_neumann(nodes_tip, [F], ["y"])
    simu.solve()

    x_n, x_e = _x_nodes_and_centers(mesh)
    exact = _reference.timoshenko(_reference.cantilever_tip(L_EB, F, EI), kGA)
    assert rel_error(simu.get_result("uy"), exact.uy(x_n)) < 1e-9
    assert rel_error(simu.get_result("urz"), exact.rz(x_n)) < 1e-9
    assert rel_error(simu.get_result("Mz", at_nodes=False), exact.Mz(x_e)) < TOL
    assert rel_error(simu.get_result("Ty", at_nodes=False), exact.Ty(x_e)) < TOL


def test_beam_axial_bar_under_tip_force_and_own_weight(subtests):
    length, b, h = 10.0, 0.1, 0.1
    E_steel, rho, g = 200e9, 7800.0, 10.0
    P = 5000.0
    q = rho * g * b * h
    line = Line((0, 0), (length, 0), length / 10)
    exact = _reference.axial_bar(length, P, q, E_steel * b * h)
    for elem_type in ElemType.get_list_elem_type(1):
        for beam_dim in (1, 2, 3):
            with subtests.test(elem_type=str(elem_type), beam_dim=beam_dim):
                beam = models.beam.Isotropic(
                    beam_dim,
                    line,
                    _section(b, h),
                    E_steel,
                    v,
                )
                list_beam = [beam]
                mesh = Mesher().create_mesh_beams(list_beam, elem_type=elem_type)
                simu = simulations.Beam(mesh, list_beam)
                simu.rho = rho
                _clamp(simu, 0.0)
                nodes_line = mesh.get_nodes_line(line)
                nodes_tip = mesh.get_nodes_point((length, 0))
                simu.add_line_load(nodes_line, [q], ["x"])
                simu.add_neumann(nodes_tip, [P], ["x"])
                simu.solve()

                x_n, x_e = _x_nodes_and_centers(mesh)
                assert rel_error(simu.mass, length * b * h * rho) < 1e-12
                assert rel_error(simu.get_result("ux"), exact.ux(x_n)) < TOL
                N = simu.get_result("N", at_nodes=False)
                assert rel_error(N, exact.N(x_e)) < TOL


IY = _reference.rect_iz(H, B)
STRAIN_FORCE_STIFFNESS = [
    (1, "ux'", "N", E * B * H),
    (2, "ux'", "N", E * B * H),
    (2, "rz'", "Mz", EI),
    (3, "ux'", "N", E * B * H),
    (3, "rx'", "Mx", E / (2 * (1 + v)) * (_reference.rect_iz(B, H) + IY)),
    (3, "ry'", "My", E * IY),
    (3, "rz'", "Mz", EI),
]


def test_beam__compute_epsilon_is_the_internal_force_over_the_stiffness(subtests):
    solved: dict[int, simulations.Beam] = {}
    for beam_dim in (1, 2, 3):
        simu = _beam(ElemType.SEG3, beam_dim, L_EB)
        _cantilever(simu, L_EB)
        nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))
        simu.add_neumann(
            nodes_tip, [F] * simu.get_num_dofs_per_node(), simu.get_unknowns()
        )
        simu.solve()
        solved[beam_dim] = simu
    for beam_dim, strain, force, stiffness in STRAIN_FORCE_STIFFNESS:
        with subtests.test(beam_dim=beam_dim, strain=strain):
            simu = solved[beam_dim]

            expected = simu.get_result(force, at_nodes=False) / stiffness

            assert np.abs(expected).max() > 0
            assert rel_error(simu.get_result(strain, at_nodes=False), expected) < TOL


def _weld_an_l_frame(elem_type: ElemType, formulation) -> None:
    """Solves the L-frame and checks its tip against the closed form."""
    length, b, h = 10.0, 0.5, 0.5
    E_steel, force = 210e9, 1000.0
    A, EI_frame = b * h, E_steel * _reference.rect_iz(b, h)
    kGA = _kGA(E_steel, A)
    section = _section(b, h)
    line1 = Line((0, 0), (length, 0), length / 10)
    line2 = Line((length, 0), (length, length), length / 10)
    list_beam = [
        models.beam.Isotropic(
            2,
            line,
            section,
            E_steel,
            v,
            formulation=formulation,
        )
        for line in (line1, line2)
    ]
    for beam in list_beam:
        beam.ky = KAPPA
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=elem_type)
    simu = simulations.Beam(mesh, list_beam)
    nodes_clamped = mesh.get_nodes_point((0, 0))
    nodes_corner = mesh.get_nodes_point((length, 0))
    nodes_tip = mesh.get_nodes_point((length, length))
    simu.add_dirichlet(nodes_clamped, [0, 0, 0], ["x", "y", "rz"])
    simu.add_connection_fixed(nodes_corner)
    simu.add_neumann(nodes_tip, [force], ["x"])
    simu.solve()

    shear = force * length / kGA if formulation is Timoshenko else 0.0
    ux = force * length / (E_steel * A) + 4 * force * length**3 / (3 * EI_frame)
    uy = force * length**3 / (2 * EI_frame)
    # SEG2's linear deflection converges in O(h²); SEG3+ are exact
    tol = 1e-3 if elem_type == "SEG2" else 1e-8
    assert rel_error(simu.get_result("ux")[nodes_tip], ux + shear) < tol
    assert rel_error(np.abs(simu.get_result("uy")[nodes_tip]), uy) < tol


def test_beam_add_connection_fixed_welds_an_l_frame(subtests):
    """Clamped at the origin, welded at (L, 0), pushed in +x at (L, L): the vertical leg bends on a base rotated by the horizontal one."""
    for elem_type in ElemType.get_list_elem_type(1):
        for formulation in (EulerBernoulli, Timoshenko):
            with subtests.test(elem_type=str(elem_type), formulation=formulation):
                _weld_an_l_frame(elem_type, formulation)


CHANGES = {
    "E": lambda beam, section: setattr(beam, "E", 2 * beam.E),
    "v": lambda beam, section: setattr(beam, "v", 0.4),
    "section": lambda beam, section: setattr(beam, "section", section),
    "formulation": lambda beam, section: setattr(beam, "formulation", Timoshenko),
}


def test_beam_a_beam_change_flags_reassembly(subtests, assert_change_flags_reassembly):
    section = _section(0.01, 0.01)
    rotated = section.copy()
    rotated.rotate(30, rotated.center)
    lines = [Line((0, 0), (5, 0)), Line((5, 0), (10, 0))]
    for name, change in CHANGES.items():
        for which in (0, 1):
            with subtests.test(change=name, beam=which):
                list_beam = [
                    models.beam.Isotropic(
                        2,
                        line,
                        section,
                        210e9,
                        v=0.1,
                    )
                    for line in lines
                ]
                mesh = Mesher().create_mesh_beams(list_beam)
                simu = simulations.Beam(mesh, list_beam)

                assert_change_flags_reassembly(
                    simu, lambda: change(list_beam[which], rotated)
                )


def test_beam_formulation_switch_regroups_the_beams(subtests):
    """Beams sharing a formulation share its terms: switching one splits them, switching it back merges them, as a fresh simulation would assemble."""
    for beam_dim in (2, 3):
        with subtests.test(beam_dim=beam_dim):
            simu, _ = _two_beams(beam_dim)
            K0, _, M0, _ = simu.assemble()
            beam = simu.list_beam[1]

            beam.formulation = Timoshenko
            K1, _, M1, _ = simu.assemble()
            fresh = simulations.Beam(simu.mesh, simu.list_beam)
            fresh_k, _, fresh_m, _ = fresh.assemble()

            assert (K1 != K0).nnz > 0
            assert (K1 != fresh_k).nnz == 0 and (M1 != fresh_m).nnz == 0

            beam.formulation = EulerBernoulli
            K2, _, M2, _ = simu.assemble()

            assert (K2 != K0).nnz == 0 and (M2 != M0).nnz == 0


def test_beam_accepts_a_beam_or_a_list_of_beams():
    line = Line((0, 0), (L_EB, 0), L_EB / 10)
    beam = models.beam.Isotropic(2, line, _section(), E, v)
    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(list_beam)

    for given in (beam, list_beam):
        simu = simulations.Beam(mesh, given)

        assert simu.list_beam == list_beam


def test_beam_rejects_a_non_isoparametric_space():
    line = Line((0, 0), (L_EB, 0), L_EB / 10)
    beam = models.beam.Isotropic(
        2,
        line,
        _section(),
        E,
        v,
    )
    mesh = Mesher().create_mesh_beams([beam], ElemType.SEG2)
    mesh_p2 = mesh._with_function_space(simulations.Beam.U, 2)

    with pytest.raises(ValueError, match="isoparametric"):
        simulations.Beam(mesh_p2, beam)


LINE_LOADS = [
    (1, "x", EulerBernoulli),
    (2, "y", EulerBernoulli),
    (3, "z", EulerBernoulli),
]
LINE_LOADS += [(2, "y", Timoshenko), (3, "z", Timoshenko)]  # no shear in 1D


def test_beam_add_line_load_sums_to_the_load_times_the_length(subtests):
    for beam_dim, unknown, formulation in LINE_LOADS:
        with subtests.test(beam_dim=beam_dim, formulation=formulation):
            simu = _beam(ElemType.SEG3, beam_dim, L_EB, formulation=formulation)

            simu.add_line_load(simu.mesh.nodes, [Q], [unknown])

            index = simu.get_unknowns().index(unknown)
            total = simu.get_bc_vector_neumann()[
                index :: simu.get_num_dofs_per_node()
            ].sum()
            assert rel_error(total, Q * L_EB) < 1e-12


def test_beam_add_line_load_on_an_inclined_beam_sums_to_the_load_times_the_length(
    subtests,
):
    """At 30° from x, loaded along y by a constant, a function or nodal values."""
    angle = np.radians(30)
    line = Line((0, 0), (L_EB * np.cos(angle), L_EB * np.sin(angle)), L_EB / 10)
    for formulation in (EulerBernoulli, Timoshenko):
        beam = models.beam.Isotropic(2, line, _section(), E, v, formulation=formulation)
        list_beam = [beam]
        mesh = Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG3)
        nodes_line = mesh.nodes
        loads = {
            "constant": Q,
            "function": lambda x, y, z: Q + 0 * x,
            "nodal values": np.full(nodes_line.size, Q),
        }
        for name, load in loads.items():
            with subtests.test(formulation=formulation, load=name):
                simu = simulations.Beam(mesh, list_beam)

                simu.add_line_load(nodes_line, [load], ["y"])

                force_n = simu.get_bc_vector_neumann().reshape(
                    -1, simu.get_num_dofs_per_node()
                )
                assert rel_error(force_n[:, 1].sum(), Q * L_EB) < 1e-12
                assert abs(force_n[:, 0].sum()) < 1e-12 * abs(Q * L_EB)


def test_beam_rejects_surface_and_volume_loads():
    simu = _beam(ElemType.SEG2, 2, L_EB)
    nodes = simu.mesh.nodes

    simu.add_surface_load(nodes, [1.0], ["y"])
    simu.add_volume_load(nodes, [1.0], ["y"])

    assert simu.list_bc_neumann == []


def test_beam_nodal_forces_are_the_load_and_the_reaction():
    simu = _solve(EB_CASES["cantilever tip"], ElemType.SEG3, 2, L_EB)
    nodes_clamped = simu.mesh.get_nodes_point((0, 0))
    nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))

    fy = simu.get_result("fy")

    assert rel_error(fy[nodes_tip], F) < 1e-9
    assert rel_error(fy[nodes_clamped], -F) < 1e-9
    assert rel_error(simu.get_result("cz")[nodes_clamped], -F * L_EB) < 1e-9


def test_beam_iteration_summary_reports_the_extremes(subtests):
    for beam_dim in (1, 2, 3):
        with subtests.test(beam_dim=beam_dim):
            simu = _beam(ElemType.SEG2, beam_dim, L_EB)
            _cantilever(simu, L_EB)
            nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))
            simu.add_neumann(nodes_tip, [F], ["x"])
            simu.solve()

            summary = simu.get_results_iteration_summary()

            assert f"Ux min = {F * L_EB / (E * B * H):.2e}" in summary
            assert ("Uy max" in summary) == (beam_dim > 1)
            assert ("Uz max" in summary) == (beam_dim == 3)


def test_beam_has_the_dofs_of_its_beams():
    simu = _beam(ElemType.SEG2, 2, L_EB)

    assert len(simu.list_beam) == 1
    assert simu.get_num_dofs_per_node() == simu.list_beam[0].num_dofs_per_node == 3


def test_beam_displacement_holds_every_dof_of_every_node(subtests):
    for beam_dim in (1, 2, 3):
        with subtests.test(beam_dim=beam_dim):
            simu = _beam(ElemType.SEG2, beam_dim, L_EB)
            u = np.linspace(0, 1, simu.mesh.num_nodes * simu.get_num_dofs_per_node())
            simu._set_dofs_values(simu.problem_type, u)

            displacement = simu.displacement.reshape(simu.mesh.num_nodes, -1)

            assert displacement.shape[1] == simu.get_num_dofs_per_node()
            assert np.array_equal(displacement[:, 0], simu.get_result("ux"))


A_JOINT = L_EB / 2


@pytest.mark.mpi
def test_beam_refuses_to_run_over_the_ranks():
    with pytest.raises(NotImplementedError, match="serial-only"):
        _beam(ElemType.SEG3, 2, L_EB)


def _two_beams(
    beam_dim: int, formulations=(EulerBernoulli, EulerBernoulli)
) -> tuple[simulations.Beam, np.ndarray]:
    """Two collinear beams meeting at x = a = `A_JOINT`, clamped at x=0 and x=2a, and the joint's nodes."""
    a = A_JOINT
    lines = [Line((0, 0), (a, 0), a / 10), Line((a, 0), (2 * a, 0), a / 10)]
    list_beam = [
        models.beam.Isotropic(
            beam_dim,
            line,
            _section(),
            E,
            v,
            formulation=formulation,
        )
        for line, formulation in zip(lines, formulations)
    ]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=ElemType.SEG3)
    simu = simulations.Beam(mesh, list_beam)
    _clamp(simu, 0.0)
    _clamp(simu, 2 * a)
    return simu, mesh.get_nodes_point((a, 0))


def _load_the_joint(simu: simulations.Beam, nodes_joint: np.ndarray) -> None:
    """Solves under F at the joint."""
    assert nodes_joint.size == 2
    simu.add_neumann(nodes_joint, [F], ["y"])
    simu.solve()


def test_beam_add_connection_hinged_lets_the_joint_rotate(subtests):
    """Each half is a cantilever under F/2, so the two sides turn opposite ways."""
    half = _reference.cantilever_tip(A_JOINT, F / 2, EI)
    for beam_dim, free in ((2, [""]), (3, ["rz"])):
        with subtests.test(beam_dim=beam_dim):
            simu, nodes_joint = _two_beams(beam_dim)

            simu.add_connection_hinged(nodes_joint, free)
            _load_the_joint(simu, nodes_joint)

            assert (
                rel_error(simu.get_result("uy")[nodes_joint], half.uy(A_JOINT)) < 1e-9
            )
            rz = simu.get_result("urz")[nodes_joint]
            assert rel_error(rz, half.rz(A_JOINT) * np.array([1, -1])) < 1e-9


def test_beam_add_connection_hinged_in_3d_shares_the_rotations_not_freed():
    simu, nodes_joint = _two_beams(3)

    simu.add_connection_hinged(nodes_joint)
    _load_the_joint(simu, nodes_joint)

    welded = _reference.fixed_fixed(2 * A_JOINT, A_JOINT, F, EI)
    assert rel_error(simu.get_result("uy")[nodes_joint], welded.uy(A_JOINT)) < 1e-9


def test_beam_add_connection_hinged_in_1d_adds_nothing():
    simu, nodes_joint = _two_beams(1)

    simu.add_connection_hinged(nodes_joint)

    assert simu.list_bc_lagrange == []


def test_beam_add_connection_fixed_welds_two_collinear_beams():
    simu, nodes_joint = _two_beams(2)

    simu.add_connection_fixed(nodes_joint)
    _load_the_joint(simu, nodes_joint)

    welded = _reference.fixed_fixed(2 * A_JOINT, A_JOINT, F, EI)
    assert rel_error(simu.get_result("uy")[nodes_joint], welded.uy(A_JOINT)) < 1e-9
    assert rel_error(simu.get_result("urz")[nodes_joint], 0.0, scale=1e-3) < 1e-9


def test_beam_add_connection_ties_only_the_given_unknowns():
    """Tied in y alone, the joint shares its deflection but not its rotation, as a hinge."""
    simu, nodes_joint = _two_beams(2)

    simu.add_connection(nodes_joint, ["x", "y"], "tied")
    _load_the_joint(simu, nodes_joint)

    assert len(simu.list_bc_lagrange) == 2
    assert simu.list_bc_display[-1].description == "tied"
    half = _reference.cantilever_tip(A_JOINT, F / 2, EI)
    assert rel_error(simu.get_result("uy")[nodes_joint], half.uy(A_JOINT)) < 1e-9


def test_beam_add_connection_on_one_node_holds_it():
    simu = _beam(ElemType.SEG2, 2, L_EB)
    nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))

    simu.add_connection(nodes_tip, ["y"], "held")

    assert simu.list_bc_lagrange == []
    assert np.array_equal(
        simu.get_bc_dofs_dirichlet(), simu.get_nodes_dofs(nodes_tip, ["y"])
    )


INDICES = {
    1: {"ux": 0, "fx": 0},
    2: {"ux": 0, "uy": 1, "rz": 2, "fy": 1, "cz": 2},
    3: {"ux": 0, "uy": 1, "uz": 2, "rx": 3, "ry": 4, "rz": 5},
}


def test_beam__index_result_gives_the_column_of_a_result(subtests):
    for beam_dim, indices in INDICES.items():
        with subtests.test(beam_dim=beam_dim):
            simu = _beam(ElemType.SEG2, beam_dim, L_EB)

            columns = {result: simu._get_index_result(result) for result in indices}

            assert columns == indices
            with pytest.raises(ValueError):
                simu._get_index_result("Ty")


def _tip_loaded_cantilever() -> tuple[simulations.Beam, np.ndarray]:
    """SEG2 cantilever with a tip load, and its exact moment at the element centers."""
    simu = _beam(ElemType.SEG2, 2, L_EB)
    _cantilever(simu, L_EB)
    nodes_tip = simu.mesh.get_nodes_point((L_EB, 0))
    simu.add_neumann(nodes_tip, [F], ["y"])
    simu.solve()
    _, x_e = _x_nodes_and_centers(simu.mesh)
    return simu, _reference.cantilever_tip(L_EB, F, EI).Mz(x_e)


def _element_means(simu: simulations.Beam, field, index: int) -> np.ndarray:
    assert isinstance(field, FeArray)
    nq = simu.mesh.group_elem.get_quadrature(MatrixType.BEAM).num_quadrature_points
    assert field.shape[:2] == (simu.mesh.num_elements, nq)
    return np.asarray(field[..., index]).mean(1)


def test_beam__compute_epsilon_curvature_is_the_moment_over_ei():
    simu, Mz = _tip_loaded_cantilever()

    curvature = _element_means(simu, simu._compute_epsilon(), 1)

    assert rel_error(curvature, Mz / EI) < 1e-10


def test_beam__compute_sigma_bending_stress_follows_the_moment():
    """Euler-Bernoulli: Sxx proportional to Mz, Sxy = 0."""
    simu, Mz = _tip_loaded_cantilever()
    sigma = simu._compute_sigma()

    Sxx = _element_means(simu, sigma, 0)

    assert rel_error(Sxx / Mz, (Sxx / Mz).mean()) < 1e-10
    assert np.abs(np.asarray(sigma[..., 1:])).max() == 0


def test_beam_is_serial_only(monkeypatch):
    line = Line((0, 0), (L_EB, 0), L_EB / 10)
    beam = models.beam.Isotropic(2, line, _section(), E, v)
    mesh = Mesher().create_mesh_beams([beam])

    monkeypatch.setattr("easyfea.utilities.mpi.SIZE", 2)
    with pytest.raises(NotImplementedError, match="serial-only"):
        simulations.Beam(mesh, beam)
