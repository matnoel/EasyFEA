# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Maxwell, the first behavior on the contract, against its closed forms. Skipped whole when jax is absent."""

import numpy as np
import pytest

from easyfea.models.elastic import Isotropic
from easyfea.models.inelastic import MaterialPoint, Maxwell

from .._reference import assert_point_tangent_matches_fd

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

E, nu = 210000.0, 0.3
EPS = np.array([1e-3, -2e-4, 3e-4, 1e-4, -5e-5, 2e-4])
ELASTIC = Isotropic(3, E=E, v=nu)
C = ELASTIC.C
G, TAU = [0.3, 0.2], [1.0, 10.0]


def _hold(
    behavior: Maxwell,
    eps,
    nstep: int,
    dt: float,
) -> np.ndarray:
    point, z = MaterialPoint(behavior), None
    for _ in range(nstep):
        sig, _, z = point.update(eps, z, dt)
    return sig


def test_maxwell_state_is_sized_by_the_branches():
    behavior = Maxwell(ELASTIC, G, TAU)

    assert behavior.create_virgin_internals().eps_v.shape == (2, 6)
    assert behavior.create_virgin_internals_at_quadrature_points(5, 4)[
        "eps_v"
    ].shape == (5, 4, 2, 6)
    # a (2, 6) default must not be taken for an (ne, nq) field
    assert behavior.create_virgin_internals_at_quadrature_points(2, 6)[
        "eps_v"
    ].shape == (2, 6, 2, 6)


def test_maxwell_fractions_must_leave_an_equilibrium_spring():
    with pytest.raises(AssertionError, match="sum to less than 1"):
        Maxwell(ELASTIC, [0.6, 0.4], [1.0, 2.0])


def test_maxwell_rejects_a_field_for_branches():
    with pytest.raises(AssertionError, match="one g and one tau per branch"):
        Maxwell(ELASTIC, np.full((5, 4), 0.01), np.ones((5, 4)))


def test_maxwell_glassy_response_is_the_full_stiffness():
    """dt = 0: the dashpots are rigid."""
    sig, C_alg, _ = MaterialPoint(Maxwell(ELASTIC, 0.3, 1.0)).update(EPS, dt=0.0)

    assert np.allclose(sig, C @ EPS)
    assert np.allclose(C_alg, C)


def test_maxwell_relaxation_matches_the_backward_euler_closed_form():
    """sigma_n = C:eps [(1 - sum g) + sum g (1 + dt/tau)^-n] for a held strain."""
    g, tau, dt, nstep = np.array(G), np.array(TAU), 0.25, 12
    sig = _hold(Maxwell(ELASTIC, g, tau), EPS, nstep, dt)

    factor = 1 - g.sum() + g @ (1 + dt / tau) ** -nstep
    assert np.allclose(sig, factor * C @ EPS, rtol=1e-12)


def test_maxwell_fully_relaxed_response_is_the_equilibrium_stiffness():
    assert np.allclose(_hold(Maxwell(ELASTIC, 0.3, 1.0), EPS, 200, 1.0), 0.7 * C @ EPS)


def test_maxwell_2d_tangent_matches_finite_differences(subtests):
    for plane_stress in (False, True):
        with subtests.test(plane_stress=plane_stress):
            point = MaterialPoint(
                Maxwell(Isotropic(2, E=E, v=nu, plane_stress=plane_stress), G, TAU)
            )
            eps = EPS[[0, 1, 5]]
            z = point.update(eps, dt=0.5).internals  # a history, so eps_v is not zero

            assert_point_tangent_matches_fd(point, 2 * eps, z, 0.5)


def test_maxwell_tangent_matches_finite_differences():
    assert_point_tangent_matches_fd(
        MaterialPoint(Maxwell(ELASTIC, G, TAU)), EPS, dt=5.0
    )
