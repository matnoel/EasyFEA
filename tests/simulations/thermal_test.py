# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import importlib.util

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations, SolverType
from easyfea.geoms import Domain

from tests._numerics import rel_error
from . import _reference
from . import _ranks

T0, TL = 10.0, 40.0
L, H = 2.0, 1.0


def _slab_mesh() -> Mesh:
    domain = Domain((0, 0), (L, H), 0.25)
    return domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)


def _held_slab(k: float = 1.0, thickness: float = 1.0) -> simulations.Thermal:
    """Held at T0 on x=0 and TL on x=L, its steady temperature injected: never solved."""
    mesh = _slab_mesh()
    simu = simulations.Thermal(mesh, models.Thermal(k, 1.0, thickness=thickness))
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_x0, [T0], ["t"])
    simu.add_dirichlet(nodes_xl, [TL], ["t"])
    t = _reference.slab_temperature(mesh.coord[:, 0], L, T0, TL)
    simu._set_dofs_values(simu.problem_type, t, np.zeros_like(t))
    return simu


def _free(simu: simulations.Thermal) -> np.ndarray:
    return simu.get_known_and_unknown_dofs(simu.problem_type)[1]


def test_thermal_conduction_of_a_slab_stores_half_k_gradient2_v():
    k = 3.0
    simu = _held_slab(k)
    t = simu.thermal
    K = simu.assemble()[0]

    energy = t @ K @ t / 2

    assert rel_error(K @ np.ones_like(t), 0.0, scale=abs(K).max()) < 1e-12
    assert rel_error(energy, k * ((TL - T0) / L) ** 2 / 2 * L * H) < 1e-12


def test_thermal_flux_through_a_slab_does_not_depend_on_the_thickness(subtests):
    """Held at 0 on x=0, a flux q enters at x=L: t = q x / k balances K t = q, whatever the thickness."""
    k, q = 3.0, 5.0
    mesh = _slab_mesh()
    t = q * mesh.coord[:, 0] / k
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    for thickness in (1.0, 2.5):
        with subtests.test(thickness=thickness):
            simu = simulations.Thermal(mesh, models.Thermal(k, thickness=thickness))
            simu.add_dirichlet(nodes_x0, [0], ["t"])
            simu.add_surface_load(nodes_xl, [q], ["t"])
            K = simu.assemble()[0]

            residual = K @ t - simu.get_bc_vector_neumann()

            free = _free(simu)
            assert rel_error(residual[free], 0.0, scale=q * H * thickness) < 1e-12


def test_thermal_thermal_of_the_held_slab_is_its_result():
    simu = _held_slab()

    expected = _reference.slab_temperature(simu.mesh.coord[:, 0], L, T0, TL)
    assert simu.thermal.shape == (simu.mesh.num_nodes,)
    assert np.array_equal(simu.get_result("thermal"), expected)
    assert np.array_equal(simu.thermal, expected)


def test_thermal_thermal_rate_vanishes_on_a_steady_slab():
    """The steady temperature balances the parabolic system with a zero rate."""
    simu = _held_slab()
    simu.set_solver_parabolic_algorithm(dt=0.1)
    K, C, _, F = simu.assemble()

    residual = K @ simu.thermal + C @ simu.thermal_rate - F

    assert np.all(simu.thermal_rate == 0)
    assert rel_error(residual[_free(simu)], 0.0, scale=TL - T0) < 1e-12


def test_thermal_thermal_rate_of_an_insulated_heated_body_is_r_over_rho_c():
    """c·ṫ = r: a uniform rate r / (rho c) balances the source."""
    rho, c, r = 2.0, 3.0, 12.0
    mesh = _slab_mesh()
    simu = simulations.Thermal(mesh, models.Thermal(1.0, c))
    simu.rho = rho
    simu.set_solver_parabolic_algorithm(0.1, alpha=1.0)
    simu.add_volume_load(mesh.nodes, [r], ["t"])
    rate = np.full(mesh.num_nodes, r / (rho * c))
    simu._set_dofs_values(simu.problem_type, np.zeros(mesh.num_nodes), rate)
    C = simu.assemble()[1]

    assert rel_error(C @ simu.thermal_rate, simu.get_bc_vector_neumann()) < 1e-12


def test_thermal_thermal_model_is_the_given_model():
    domain = Domain((0, 0), (1, 1))
    model = models.Thermal(1, 1)

    simu = simulations.Thermal(domain.create_mesh_2d(), model)

    assert simu.thermal_model is model


def test_thermal_thermal_model_change_flags_reassembly(
    subtests, make_mesh_2d, assert_change_flags_reassembly
):
    mesh = make_mesh_2d()
    for name, factor in (("k", 2.0), ("c", 0.2)):
        with subtests.test(change=name):
            model = models.Thermal(1, 1)
            simu = simulations.Thermal(mesh, model)

            assert_change_flags_reassembly(
                simu, lambda: setattr(model, name, factor * getattr(model, name))
            )


def test_thermal_every_solver_gives_the_slab_temperature(subtests):
    """Direct solvers to round-off, iterative ones to their default tolerance. On 2 QUAD4."""
    domain = Domain((0, 0), (L, H), H)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    expected = _reference.slab_temperature(mesh.coord[:, 0], L, T0, TL)
    solvers = {
        SolverType.PETSC: (1e-4, "petsc4py"),
        SolverType.PYPARDISO: (1e-12, "pypardiso"),
        SolverType.SCIPY: (1e-12, None),
        SolverType.CG: (1e-4, None),
        SolverType.BICG: (1e-4, None),
        SolverType.GMRES: (1e-4, None),
        SolverType.LGMRES: (1e-4, None),
    }
    for solver, (tol, module) in solvers.items():
        with subtests.test(solver=str(solver)):
            if module is not None and importlib.util.find_spec(module) is None:
                pytest.skip(f"{module} not installed")
            simu = simulations.Thermal(mesh, models.Thermal(1.0, 1.0))
            simu.solver = solver
            simu.add_dirichlet(nodes_x0, [T0], ["t"])
            simu.add_dirichlet(nodes_xl, [TL], ["t"])

            simu.solve()

            assert rel_error(simu.thermal, expected) < tol


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_thermal_solve_over_the_ranks_matches_the_serial_solve():
    _ranks.check_solve("thermal")
    _ranks.check_gather("thermal")
