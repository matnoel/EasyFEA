# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Each shipped potential is restated once in jax; its derivatives are checked against autodiff. Skipped whole when jax is absent."""

import pickle
from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, MatrixType
from easyfea.fem import FeArray, Kinematics
from easyfea.fem._kelvin_mandel import INDEX, expand_vector, reduce_vector
from easyfea.geoms import Domain, Line
from easyfea.models.hyperelastic import (
    AutoDiff,
    CiarletGeymonat,
    HolzapfelOgden,
    create_hyperelastic_potential,
    MooneyRivlin,
    NeoHookean,
    SaintVenantKirchhoff,
    _Hyperelastic,
)

from tests._numerics import mandel, rel_error

from .._reference import F_3D, affine_kinematics, at_every_point

jax = pytest.importorskip("jax")
jnp = jax.numpy
jax.config.update("jax_enable_x64", True)

# every comparison below sits between 1e-16 and 1e-14; 1e-12 leaves two orders of margin
TOL = 1e-12

LMBDA, MU = 121153.0, 80769.0
E = (F_3D.T @ F_3D - np.eye(3)) / 2
I_KELVIN = mandel(np.eye(3))
SVK = SaintVenantKirchhoff(3, LMBDA, MU)


def _kinematics(dim: int, seed: int = 0) -> Kinematics:
    """Six one-point elements under a random displacement: one (ne, nq) in every dimension, so jax compiles each potential once."""
    if dim == 1:
        line = Line((0, 0), (1, 0), 1 / 6)
        mesh = line.create_mesh_1d(ElemType.SEG2)
    elif dim == 2:
        strip = Domain((0, 0), (3, 1), 1)
        mesh = strip.create_mesh_2d([], ElemType.TRI3, is_organised=True)
    else:
        cube = Domain((0, 0), (1, 1), 1)
        mesh = cube.create_mesh_extrusion(
            [],
            [0, 0, 1],
            [1],
            ElemType.TETRA4,
            is_organised=True,
        )
    u = np.random.default_rng(seed).normal(0.0, 0.02, mesh.num_nodes * dim)
    return Kinematics(mesh.group_elem, u, MatrixType.RIGI)


@pytest.fixture(scope="module")
def kinematics() -> Kinematics:
    """The 3D `_kinematics`, for the tests that do not vary the dimension."""
    return _kinematics(3)


@pytest.fixture(scope="module")
def affine3() -> Kinematics:
    """3D affine kinematics, whose Green-Lagrange strain is `E` above."""
    return affine_kinematics(3).kinematics


def _fibers(kinematics: Kinematics, scale: float = 1.0) -> tuple[FeArray, FeArray]:
    """In-plane fibre pairs rotating from element to element, `scale` long."""
    ne, nq = kinematics.compute_jacobian().shape
    angle = np.linspace(-np.pi / 3, np.pi / 3, ne)[:, None] * np.ones((1, nq))
    zero = np.zeros_like(angle)
    T1_e_q = np.stack([np.cos(angle), np.sin(angle), zero], -1)
    T2_e_q = np.stack([-np.sin(angle), np.cos(angle), zero], -1)
    return FeArray.asfearray(scale * T1_e_q), FeArray.asfearray(scale * T2_e_q)


def test_saint_venant_kirchhoff_compute_strain_energy_is_its_closed_form(
    affine3: Kinematics,
):
    W = LMBDA / 2 * np.trace(E) ** 2 + MU * np.trace(E @ E)
    assert at_every_point(SVK.compute_strain_energy(affine3), W) < TOL


def test_saint_venant_kirchhoff_compute_dw_de_is_its_closed_form(affine3: Kinematics):
    dW = LMBDA * np.trace(E) * I_KELVIN + 2 * MU * mandel(E)
    assert at_every_point(SVK.compute_dWde(affine3), dW) < TOL


def test_saint_venant_kirchhoff_compute_d2w_de_is_its_closed_form(affine3: Kinematics):
    d2W = LMBDA * np.outer(I_KELVIN, I_KELVIN) + 2 * MU * np.eye(6)
    assert at_every_point(SVK.compute_d2Wde(affine3), d2W) < TOL


def test_hyperelastic_starts_undamped_and_passive():
    assert (SVK.eta, SVK.active_stress) == (0.0, 0.0)


def _laws_of_k() -> dict:
    """Each law that has a `K`, as a function of it."""
    return {
        "NeoHookean": lambda k_arg: NeoHookean(3, k_arg),
        "MooneyRivlin": lambda k_arg: MooneyRivlin(3, K1, K2, k_arg),
        "CiarletGeymonat": lambda k_arg: CiarletGeymonat(3, K1, K2, k_arg),
        "SaintVenantKirchhoff": lambda k_arg: SaintVenantKirchhoff(3, LMBDA, MU, k_arg),
        "HolzapfelOgden": lambda k_arg: HolzapfelOgden(
            3, **{**HO, "K": k_arg}, T1=T1, T2=T2
        ),
    }


def test_hyperelastic_k_held_as_a_field_is_each_point_own_law(
    kinematics: Kinematics, subtests
):
    # TETRA4 at mass: 4 points per element, so per element and per point differ
    at_points = Kinematics(
        kinematics.group_elem, kinematics.displacement, MatrixType.MASS
    )
    ne, nq = at_points.compute_i1().shape
    K_e = 100.0 * np.arange(1, ne + 1)
    K_e_q = K_e[:, None] + np.arange(nq)
    for name, law in _laws_of_k().items():
        for shape, k_arg in (("(Ne,)", K_e), ("(Ne, Nq)", K_e_q)):
            field = law(k_arg)
            for compute in ("compute_strain_energy", "compute_dWde", "compute_d2Wde"):
                with subtests.test(f"{name} {shape} {compute}"):
                    actual = getattr(field, compute)(at_points)
                    for e, q in ((0, 0), (0, nq - 1), (ne - 1, 0)):
                        K_point = float(K_e_q[e, q] if k_arg is K_e_q else K_e[e])
                        expected = getattr(law(K_point), compute)(at_points)
                        assert np.array_equal(actual[e, q], expected[e, q])


def test_hyperelastic_k_field_of_another_shape_raises_at_the_computation(
    kinematics: Kinematics, subtests
):
    ne = kinematics.compute_i1().shape[0]
    for name, law in _laws_of_k().items():
        with subtests.test(name):
            with pytest.raises(ValueError, match="leading axes"):
                law(np.ones(ne + 1)).compute_strain_energy(kinematics)
            with pytest.raises(ValueError, match="leading axes"):
                law(np.ones((ne, 1, 2))).compute_strain_energy(kinematics)


def test_hyperelastic_k_refuses_a_negative_entry(subtests):
    for name, law in _laws_of_k().items():
        with subtests.test(name):
            with pytest.raises(AssertionError, match=">= 0"):
                law(np.array([1.0, -1.0]))


def test_hyperelastic_is_heterogeneous_follows_k(subtests):
    for name, law in _laws_of_k().items():
        with subtests.test(name):
            assert not law(2.0).is_heterogeneous
            assert law(np.array([1.0, 2.0])).is_heterogeneous


def test_hyperelastic_available_laws_lists_every_shipped_law():
    """Every concrete law except AutoDiff, which runs a potential the user supplies."""
    assert _Hyperelastic.list_available_laws() == [
        NeoHookean,
        MooneyRivlin,
        CiarletGeymonat,
        SaintVenantKirchhoff,
        HolzapfelOgden,
    ]


# same names as ComputeHyperelasticLaws.py, the sympy source of the hand-written derivatives
def _invariants(C):
    """``I1, I2, I3`` of ``C``."""
    I1 = jnp.trace(C)
    return I1, (I1**2 - jnp.trace(C @ C)) / 2, jnp.linalg.det(C)


def _reduced(I1, I2, I3):
    """``J1 = I1 I3^(-1/3)``, ``J2 = I2 I3^(-2/3)``, ``J = sqrt(I3)``."""
    return I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), jnp.sqrt(I3)


K, K1, K2 = 200.0, 30.0, 8.0

# passive myocardium, Holzapfel & Ogden (2009), in Pa
HO = dict(
    C0=19.0 / 2 / 8.023,
    C1=8.023,
    C2=6157.0 / 2 / 16.026,
    C3=16.026,
    C4=827.0 / 2 / 11.12,
    C5=11.12,
    C6=72.0 / 2 / 11.436,
    C7=11.436,
    K=1e6,
    Mu1=0.0,
    Mu2=0.0,
    ks=100.0,
)
T1 = np.array([1.0, 0.0, 0.0])
T2 = np.array([0.0, 1.0, 0.0])


def _neo_hookean(C):
    J1, _, _ = _reduced(*_invariants(C))
    return K * (J1 - 3)


def _mooney_rivlin(C):
    J1, J2, J = _reduced(*_invariants(C))
    return K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1) ** 2


def _ciarlet_geymonat(C):
    J1, J2, J = _reduced(*_invariants(C))
    return K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1 - jnp.log(J))


def _saint_venant_kirchhoff(C):
    I1, I2, I3 = _invariants(C)
    return (
        I1**2 * (LMBDA / 8 + MU / 4)
        - I1 * (3 * LMBDA / 4 + MU / 2)
        - I2 * MU / 2
        + 0.5 * K * (I3 - 1) ** 2
        + 9 * LMBDA / 8
        + 3 * MU / 4
    )


def _holzapfel_ogden(C, T1, T2):
    """Two fibre directions, three anisotropic invariants, and a sigmoid tension/compression switch."""
    J1, J2, J = _reduced(*_invariants(C))
    I4 = T1 @ C @ T1
    I6 = T2 @ C @ T2
    I8 = T1 @ C @ T2

    def chi(Ii):
        return 1 / (1 + jnp.exp(-HO["ks"] * (Ii - 1)))

    return (
        HO["C0"] * (jnp.exp(HO["C1"] * (J1 - 3)) - 1)
        + HO["C2"] * chi(I4) * (jnp.exp(HO["C3"] * (I4 - 1) ** 2) - 1)
        + HO["C4"] * chi(I6) * (jnp.exp(HO["C5"] * (I6 - 1) ** 2) - 1)
        + HO["C6"] * (jnp.exp(HO["C7"] * I8**2) - 1)
        + HO["K"] / 4 * (J**2 - 1 - 2 * jnp.log(J))
        + HO["Mu1"] * (J1 - 3)
        + HO["Mu2"] * (J2 - 3)
    )


LAWS = {
    "HolzapfelOgden": (
        _holzapfel_ogden,
        lambda dim: HolzapfelOgden(dim, T1=T1, T2=T2, **HO),
        (T1, T2),
        (0, None, None),
    ),
    "NeoHookean": (
        _neo_hookean,
        lambda dim: NeoHookean(dim, K=K),
        (),
        0,
    ),
    "MooneyRivlin": (
        _mooney_rivlin,
        lambda dim: MooneyRivlin(dim, K1=K1, K2=K2, K=K),
        (),
        0,
    ),
    "CiarletGeymonat": (
        _ciarlet_geymonat,
        lambda dim: CiarletGeymonat(dim, K1=K1, K2=K2, K=K),
        (),
        0,
    ),
    "SaintVenantKirchhoff": (
        _saint_venant_kirchhoff,
        lambda dim: SaintVenantKirchhoff(dim, lmbda=LMBDA, mu=MU, K=K),
        (),
        0,
    ),
}


C_3D = F_3D.T @ F_3D
I1, I2, I3 = (
    np.trace(C_3D),
    (np.trace(C_3D) ** 2 - np.trace(C_3D @ C_3D)) / 2,
    np.linalg.det(C_3D),
)
J1, J2, J = I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), np.sqrt(I3)


def test_neo_hookean_compute_strain_energy_is_k_j1_minus_3(affine3: Kinematics):
    assert (
        at_every_point(NeoHookean(3, K).compute_strain_energy(affine3), K * (J1 - 3))
        < TOL
    )


def test_mooney_rivlin_compute_strain_energy_is_its_closed_form(affine3: Kinematics):
    W = K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1) ** 2

    assert (
        at_every_point(MooneyRivlin(3, K1, K2, K).compute_strain_energy(affine3), W)
        < TOL
    )


def test_ciarlet_geymonat_compute_strain_energy_is_its_closed_form(affine3: Kinematics):
    W = K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1 - np.log(J))

    assert (
        at_every_point(CiarletGeymonat(3, K1, K2, K).compute_strain_energy(affine3), W)
        < TOL
    )


METHODS = ["compute_strain_energy", "compute_dWde", "compute_d2Wde"]
DIMS = (1, 2, 3)


def _assert_matches_autodiff(subtests, method: str):
    """`method` of every law, in every dimension, is the autodiff of its jax potential."""
    kinematics = {dim: _kinematics(dim) for dim in DIMS}
    for law, (W_point, Material, aux, in_axes) in LAWS.items():
        reference = create_hyperelastic_potential(W_point, in_axes)[
            METHODS.index(method)
        ]
        for dim in DIMS:
            with subtests.test(law=law, dim=dim):
                actual = getattr(Material(dim), method)(kinematics[dim])
                assert rel_error(reference(kinematics[dim], *aux), actual) < TOL


def test_hyperelastic_compute_strain_energy_matches_autodiff_of_the_jax_potential(
    subtests,
):
    _assert_matches_autodiff(subtests, "compute_strain_energy")


def test_hyperelastic_compute_dw_de_matches_autodiff_of_the_jax_potential(subtests):
    _assert_matches_autodiff(subtests, "compute_dWde")


def test_hyperelastic_compute_d2w_de_matches_autodiff_of_the_jax_potential(subtests):
    _assert_matches_autodiff(subtests, "compute_d2Wde")


def test_hyperelastic_compute_strain_energy_is_zero_at_rest(subtests):
    kinematics = affine_kinematics(3, scale=0.0).kinematics
    for name in ("NeoHookean", "MooneyRivlin", "CiarletGeymonat"):
        with subtests.test(law=name):
            W = LAWS[name][1](3).compute_strain_energy(kinematics)
            assert at_every_point(W, 0.0) < TOL


# ----------------------------------------------
# Active stress
# ----------------------------------------------

TAU = 0.5
FIBER = np.array([1.0, 2.0, 2.0])


def _active(kinematics: Kinematics, tau=TAU) -> _Hyperelastic:
    """SVK with a fibre along `FIBER`, 3 long, under the active stress `tau`."""
    ne, nq = kinematics.compute_jacobian().shape
    material = SaintVenantKirchhoff(kinematics.dim, LMBDA, MU)
    material.set_active_stress_vec(
        FeArray.asfearray(np.broadcast_to(FIBER, (ne, nq, 3)))
    )
    material.active_stress = tau
    return material


def test_hyperelastic_set_active_stress_vec_normalizes_the_direction(kinematics):
    """|FIBER| = 3, so T^ (x) T^ = FIBER (x) FIBER / 9."""
    expected = TAU * mandel(np.outer(FIBER, FIBER) / 9)

    assert (
        at_every_point(_active(kinematics).compute_active_stress(kinematics), expected)
        < TOL
    )


def test_hyperelastic_compute_active_stress_is_tau_t_t_in_the_solution_dimension(
    subtests,
):
    for dim in (2, 3):
        with subtests.test(dim=dim):
            kinematics = _kinematics(dim)
            expected = TAU * mandel(np.outer(FIBER, FIBER) / 9)
            if dim == 2:
                expected = expected[[0, 1, 5]]

            active = _active(kinematics).compute_active_stress(kinematics)
            assert at_every_point(active, expected) < TOL


def test_hyperelastic_compute_active_stress_scales_by_a_field(kinematics, subtests):
    ne, nq = kinematics.compute_jacobian().shape
    fields = {
        "element": np.linspace(1.0, 2.0, ne),
        "point": np.linspace(1.0, 2.0, ne * nq).reshape(ne, nq),
    }
    for per, tau in fields.items():
        with subtests.test(per=per):
            material = _active(kinematics, tau)
            active = np.asarray(material.compute_active_stress(kinematics))
            tau_e_q = np.broadcast_to(tau.reshape(ne, -1), (ne, nq))
            expected = tau_e_q[..., None] * mandel(np.outer(FIBER, FIBER) / 9)
            assert rel_error(active, expected) < TOL


def test_hyperelastic_compute_active_stress_rejects_a_field_of_another_mesh(
    kinematics,
):
    ne, _ = kinematics.compute_jacobian().shape
    material = _active(kinematics, np.ones(ne + 1))

    with pytest.raises(AssertionError, match="active_stress is"):
        material.compute_active_stress(kinematics)


def test_hyperelastic_compute_active_stress_needs_a_direction(kinematics):
    material = SaintVenantKirchhoff(3, LMBDA, MU)
    material.active_stress = TAU

    with pytest.raises(AssertionError, match="set_active_stress_vec"):
        material.compute_active_stress(kinematics)


def test_hyperelastic_compute_dw_de_ignores_the_active_stress(kinematics):
    """compute_dWde stays dW/de."""
    assert np.array_equal(
        _active(kinematics).compute_dWde(kinematics),
        SaintVenantKirchhoff(3, LMBDA, MU).compute_dWde(kinematics),
    )


# ----------------------------------------------
# Fibres
# ----------------------------------------------


def test_holzapfel_ogden_accepts_fibre_fields(kinematics: Kinematics, subtests):
    """The fibre directions may vary per quadrature point, as a heart mesh supplies them; `AutoDiff` carries them to its kernel as `aux`."""
    T1_e_q, T2_e_q = _fibers(kinematics)
    material = HolzapfelOgden(3, T1=T1_e_q, T2=T2_e_q, **HO)
    autodiff = AutoDiff(3, _holzapfel_ogden, (T1_e_q, T2_e_q))
    for method in METHODS:
        with subtests.test(method=method):
            expected = getattr(autodiff, method)(kinematics)
            assert rel_error(getattr(material, method)(kinematics), expected) < TOL


def test_holzapfel_ogden_normalizes_its_fibres(kinematics: Kinematics):
    T1_e_q, T2_e_q = _fibers(kinematics)
    unit = HolzapfelOgden(3, T1=T1_e_q, T2=T2_e_q, **HO)
    long = HolzapfelOgden(3, T1=3 * T1_e_q, T2=3 * T2_e_q, **HO)

    assert rel_error(long.T1, unit.T1) < TOL and rel_error(long.T2, unit.T2) < TOL
    assert rel_error(long.compute_dWde(kinematics), unit.compute_dWde(kinematics)) < TOL


def test_holzapfel_ogden_fibre_term_switches_off_in_compression(subtests):
    """chi(I4), a steep sigmoid, keeps the fibre energy only where the fibre is stretched."""
    material = HolzapfelOgden(3, T1=T1, T2=T2, **HO)
    without = HolzapfelOgden(3, T1=T1, T2=T2, **{**HO, "C2": 0.0})
    for scale, active in [(5.0, True), (-5.0, False)]:
        with subtests.test(scale=scale):
            stretched = affine_kinematics(3, scale=scale).kinematics
            W = material.compute_strain_energy(stretched)
            W_without = without.compute_strain_energy(stretched)

            assert (rel_error(W, W_without) > 1e-3) is active
            assert active or rel_error(W, W_without) < 1e-6


# ----------------------------------------------
# AutoDiff
# ----------------------------------------------


def test_hyperelastic_potential_is_the_w_dw_de_d2w_de_of_a_point_potential(
    kinematics: Kinematics, subtests
):
    potential = create_hyperelastic_potential(_saint_venant_kirchhoff)
    material = LAWS["SaintVenantKirchhoff"][1](3)
    for reference, method in zip(potential, METHODS):
        with subtests.test(method=method):
            actual = getattr(material, method)(kinematics)
            assert rel_error(reference(kinematics), actual) < TOL


def test_auto_diff_survives_a_pickle_round_trip(kinematics: Kinematics, subtests):
    """`Simu.save` pickles the whole simulation, material included."""
    law = AutoDiff(3, _ciarlet_geymonat)
    reloaded = pickle.loads(pickle.dumps(law))
    shipped = CiarletGeymonat(3, K1=K1, K2=K2, K=K)
    for method in METHODS:
        with subtests.test(method=method):
            expected = getattr(shipped, method)(kinematics)
            assert rel_error(getattr(reloaded, method)(kinematics), expected) < TOL


# ----------------------------------------------
# 6-component Green-Lagrange and PK2
# ----------------------------------------------

PLANE_GRAD_U = np.array([[0.1, 0.05, 0.0], [0.02, -0.06, 0.0], [0.0, 0.0, 0.0]])
F_PLANE = np.eye(3) + PLANE_GRAD_U
ZZ = INDEX["zz"]


def _plane_strain(dim: int, scale: float = 1.0) -> Kinematics:
    """`affine_kinematics` of the in-plane `PLANE_GRAD_U`: F33 = 1, in 3D as in 2D."""
    return affine_kinematics(dim, scale=scale, grad_u=PLANE_GRAD_U).kinematics


def _laws_3d() -> dict[str, Callable[[int], _Hyperelastic]]:
    """Each law of `LAWS` as a function of the dimension, plus an `AutoDiff`."""
    laws = {name: law for name, (_, law, _, _) in LAWS.items()}
    laws["AutoDiff"] = lambda dim: AutoDiff(dim, _ciarlet_geymonat)
    return laws


def _von_mises(sigma: FeArray.FeArrayALike) -> np.ndarray:
    """√(3/2 s:s) of a (…, 6) Kelvin-Mandel `sigma`, s its deviator."""
    sigma = np.asarray(sigma)
    trace = sigma[..., :3].sum(-1, keepdims=True)
    deviator = sigma - trace / 3 * np.array([1, 1, 1, 0, 0, 0])
    return np.sqrt(1.5) * np.linalg.norm(deviator, axis=-1)


def test_hyperelastic_has_the_3d_fields(subtests):
    for name, law in _laws_3d().items():
        with subtests.test(name):
            assert law(2).has_sigma3d and law(2).has_epsilon3d


def test_hyperelastic_compute_sigma_3d_is_the_3d_plane_strain_pk2(subtests):
    kinematics2, kinematics3 = _plane_strain(2), _plane_strain(3)
    for name, law in _laws_3d().items():
        with subtests.test(name):
            sigma = law(2).compute_sigma_3d(kinematics2)

            assert isinstance(sigma, FeArray) and sigma.shape == (1, 4, 6)
            assert np.abs(np.asarray(sigma)[..., ZZ]).max() > 0
            expected = np.asarray(law(3).compute_dWde(kinematics3))[0, 0]
            assert at_every_point(sigma, expected) < TOL


def test_hyperelastic_compute_sigma_3d_in_plane_parts_are_compute_dw_de(subtests):
    kinematics = _kinematics(2)
    for name, law in _laws_3d().items():
        with subtests.test(name):
            material = law(2)
            sigma = material.compute_sigma_3d(kinematics)
            expected = material.compute_dWde(kinematics)
            assert rel_error(reduce_vector(sigma, 2), expected) < TOL


def test_hyperelastic_compute_epsilon_3d_is_the_3d_plane_strain_green_lagrange():
    epsilon = SaintVenantKirchhoff(2, LMBDA, MU).compute_epsilon_3d(_plane_strain(2))

    assert isinstance(epsilon, FeArray) and epsilon.shape == (1, 4, 6)
    assert not np.any(np.asarray(epsilon)[..., ZZ])
    expected = mandel((F_PLANE.T @ F_PLANE - np.eye(3)) / 2)
    assert at_every_point(epsilon, expected) < TOL


def test_hyperelastic_compute_sigma_3d_adds_the_whole_active_stress():
    """FIBER leaves the plane: τ·T̂z² lands in Szz, τ·T̂yT̂z and τ·T̂xT̂z in the shears."""
    kinematics = _plane_strain(2)
    passive = SaintVenantKirchhoff(2, LMBDA, MU).compute_sigma_3d(kinematics)

    total = _active(kinematics).compute_sigma_3d(kinematics)

    expected = passive + TAU * mandel(np.outer(FIBER, FIBER) / 9)
    assert rel_error(total, expected) < TOL


def test_hyperelastic_compute_sigma_3d_pressure_adds_minus_p_j_c_inverse():
    kinematics, p = _plane_strain(2), 3.0
    material = NeoHookean(2, K)

    pressure = material.compute_sigma_3d(kinematics, p) - material.compute_sigma_3d(
        kinematics
    )

    C = F_PLANE.T @ F_PLANE
    expected = mandel(-p * np.linalg.det(F_PLANE) * np.linalg.inv(C))
    assert at_every_point(pressure, expected) < TOL
    assert np.isclose(expected[ZZ], -p * np.linalg.det(F_PLANE))


def test_hyperelastic_pure_pressure_has_no_von_mises():
    """At rest, S = −p·I: hydrostatic once Szz is kept, though (−p, −p, 0) is not."""
    kinematics, p = _plane_strain(2, scale=0.0), 3.0
    ne, nq = kinematics.compute_jacobian().shape
    p_e_q = FeArray.asfearray(np.full((ne, nq), p))

    sigma = NeoHookean(2, K).compute_sigma_3d(kinematics, p_e_q)

    assert at_every_point(sigma, -p * np.array([1, 1, 1, 0, 0, 0])) < TOL
    assert _von_mises(sigma).max() < TOL * p
    assert _von_mises(expand_vector(reduce_vector(sigma, 2), 2)).min() > 0.9 * p
