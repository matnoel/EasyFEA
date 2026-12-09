# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Every phase-field split decomposes the elastic stiffness and energy, under an affine u."""

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.models.elastic import (
    _Elastic,
    Isotropic,
    TransverselyIsotropic,
    Anisotropic,
)
from easyfea.models import PhaseField
from easyfea.fem._kelvin_mandel import IDX, reduce_vector

from tests._numerics import rel_error
from ._reference import GRAD_U, affine_kinematics, at_every_point

TOL = 1e-12

C_COUPLED = np.array([[60, 20, 5], [20, 120, 10], [5, 10, 30]])
TI = dict(El=11580, Et=500, Gl=450, vl=0.02, vt=0.44)
DIAGONAL = 1 / np.sqrt(2)

MATERIALS = {
    "Isot-2D-stress": lambda: Isotropic(2, E=210e9, v=0.3, plane_stress=True),
    "Isot-2D-strain": lambda: Isotropic(2, E=210e9, v=0.3, plane_stress=False),
    "Isot-3D": lambda: Isotropic(3, E=210e9, v=0.3),
    "Anisot-2D-coupled": lambda: Anisotropic(2, C_COUPLED, use_voigt_notation=True),
    "TI-3D-rotated": lambda: TransverselyIsotropic(
        3,
        **TI,
        axis_l=[DIAGONAL, DIAGONAL, 0],
        axis_t=[DIAGONAL, -DIAGONAL, 0],
    ),
}

TRACE_BASED = [
    PhaseField.SplitType.AMOR,
    PhaseField.SplitType.MIEHE,
    PhaseField.SplitType.STRESS,
]
"""Isotropic-only splits, branching on the sign of a trace."""


def _cases():
    """(name, phase-field model, scale) per material × applicable split; `-u` too on trace-based splits."""
    for name, material in MATERIALS.items():
        isotropic = isinstance(material(), Isotropic)
        for split in PhaseField.get_splits():
            if split in TRACE_BASED and not isotropic:
                continue
            pfm = PhaseField(
                material(),
                split,
                PhaseField.ReguType.AT2,
                1,
                1,
            )
            for scale in (1.0, -1.0) if split in TRACE_BASED else (1.0,):
                yield f"{name}-{split}", pfm, scale


def test_phase_field__split_c_sums_to_c(subtests):
    for name, pfm, scale in _cases():
        with subtests.test(case=name, scale=scale):
            kinematics = affine_kinematics(pfm.dim, scale=scale).kinematics
            cP, cM = pfm._split_c(kinematics, verif=True)
            C = FeArray.broadcast(
                pfm.material.C, *cP.shape[:2], tensor_shape=cP.shape[2:]
            )
            assert rel_error(cP + cM, C) < TOL


def test_phase_field_compute_psi_sums_to_the_elastic_energy(subtests):
    for name, pfm, scale in _cases():
        with subtests.test(case=name, scale=scale):
            affine = affine_kinematics(pfm.dim, scale=scale)
            psip, psim = pfm.compute_psi(affine.kinematics)
            material: _Elastic = pfm.material
            psi = affine.epsilon @ material.C @ affine.epsilon / 2
            assert rel_error(psip + psim, psi) < TOL


GC, L0 = 2.0, 0.5
PSI = FeArray.asfearray(np.array([[0.0, 0.5, 3.0]]))
AT1, AT2 = PhaseField.ReguType.AT1, PhaseField.ReguType.AT2


def _isotropic(regularization=AT2, split=PhaseField.SplitType.MIEHE) -> PhaseField:
    return PhaseField(Isotropic(2, plane_stress=False), split, regularization, GC, L0)


def test_phase_field_get_regularizations_are_at1_and_at2():
    assert PhaseField.get_regularizations() == [AT1, AT2]


def test_phase_field_get_splits_lists_every_split():
    assert PhaseField.get_splits() == list(PhaseField.SplitType)
    assert len(PhaseField.get_splits()) == 14


def test_phase_field_get_solvers_lists_every_solver():
    assert [str(s) for s in PhaseField.get_solvers()] == [
        "HISTORY",
        "HISTORY_DAMAGE",
        "BOUND_CONSTRAIN",
    ]


def test_phase_field_rejects_an_isotropic_split_on_an_anisotropic_material():
    with pytest.raises(AssertionError, match="only implemented"):
        PhaseField(
            MATERIALS["Anisot-2D-coupled"](),
            PhaseField.SplitType.AMOR,
            AT2,
            GC,
            L0,
        )


def test_phase_field_material_is_the_given_one():
    material = Isotropic(2)

    assert (
        PhaseField(material, PhaseField.SplitType.BOURDIN, AT2, GC, L0).material
        is material
    )


def test_phase_field_k_is_the_diffusion_of_its_regularization():
    assert np.isclose(_isotropic(AT1).k, 3 / 4 * GC * L0)
    assert np.isclose(_isotropic(AT2).k, GC * L0)


def test_phase_field_c_w_is_the_dissipation_scale():
    assert _isotropic(AT1).c_w == 8 / 3
    assert _isotropic(AT2).c_w == 2


def test_phase_field_get_reaction_is_the_reaction():
    assert rel_error(_isotropic(AT1).get_reaction(PSI), 2 * PSI) < TOL
    assert rel_error(_isotropic(AT2).get_reaction(PSI), 2 * PSI + GC / L0) < TOL


def test_phase_field_get_source_is_the_source():
    f_AT1 = np.maximum(2 * PSI - 3 * GC / (8 * L0), 0.0)
    assert rel_error(_isotropic(AT1).get_source(PSI), f_AT1) < TOL
    assert rel_error(_isotropic(AT2).get_source(PSI), 2 * PSI) < TOL


DAMAGES = (0.0, 0.5, 1.0)


def test_phase_field_get_degradation_is_the_quadratic_degradation(subtests):
    kinematics = affine_kinematics(2).kinematics
    for d in DAMAGES:
        with subtests.test(d=d):
            d_n = np.full(kinematics.group_elem.num_nodes, d)
            g = _isotropic().get_degradation(kinematics, d_n, k_res=1e-6)
            assert rel_error(g, np.full(g.shape, (1 - d) ** 2 + 1e-6)) < TOL


def test_phase_field_compute_sigma_degrades_only_the_tensile_part(subtests):
    kinematics = affine_kinematics(2).kinematics
    pfm = _isotropic()
    sigP, sigM = pfm._split_sigma(kinematics)
    for d in DAMAGES:
        with subtests.test(d=d):
            d_n = np.full(kinematics.group_elem.num_nodes, d)
            expected = ((1 - d) ** 2 + 1e-12) * sigP + sigM
            assert rel_error(pfm.compute_sigma(kinematics, d_n), expected) < TOL


def test_phase_field_compute_c_degrades_only_the_tensile_part(subtests):
    kinematics = affine_kinematics(2).kinematics
    pfm = _isotropic()
    cP, cM = pfm._split_c(kinematics)
    for d in DAMAGES:
        with subtests.test(d=d):
            d_n = np.full(kinematics.group_elem.num_nodes, d)
            expected = ((1 - d) ** 2 + 1e-12) * cP + cM
            assert rel_error(pfm.compute_c(kinematics, d_n), expected) < TOL


def test_phase_field__split_sigma_sums_to_c_epsilon(subtests):
    for name, pfm, scale in _cases():
        with subtests.test(case=name, scale=scale):
            affine = affine_kinematics(pfm.dim, scale=scale)
            sigP, sigM = pfm._split_sigma(affine.kinematics)
            sigma = pfm.material.C @ affine.epsilon
            assert rel_error(sigP + sigM, np.broadcast_to(sigma, sigP.shape)) < TOL


def test_phase_field__eigen_values_vectors_projectors_rebuild_the_tensor(subtests):
    for dim in (2, 3):
        with subtests.test(dim=dim):
            affine = affine_kinematics(dim)
            pfm = PhaseField(
                Isotropic(dim),
                PhaseField.SplitType.MIEHE,
                AT2,
                GC,
                L0,
            )
            eps = affine.kinematics.compute_epsilon()
            eigs, list_m, _ = pfm._compute_eigen_values_vectors_projectors(
                eps, verif=True
            )
            identity = np.array([1.0] * dim + [0.0] * (eps.shape[-1] - dim))

            rebuilt = sum(eigs[..., i, None] * m for i, m in enumerate(list_m))
            assert rel_error(rebuilt, eps) < TOL
            assert rel_error(sum(list_m), np.broadcast_to(identity, eps.shape)) < TOL


TILTED = dict(axis_l=[DIAGONAL, 0, DIAGONAL], axis_t=[0, 1, 0])
"""TI axes with no z symmetry plane: in-plane ε shears the thickness."""

MATERIALS_3D = {
    **MATERIALS,
    "TI-2D-strain": lambda: TransverselyIsotropic(
        2,
        **TI,
        axis_l=[DIAGONAL, DIAGONAL, 0],
        axis_t=[DIAGONAL, -DIAGONAL, 0],
        plane_stress=False,
    ),
    "TI-2D-stress": lambda: TransverselyIsotropic(
        2,
        **TI,
        axis_l=[DIAGONAL, DIAGONAL, 0],
        axis_t=[DIAGONAL, -DIAGONAL, 0],
        plane_stress=True,
    ),
    "TI-3D-tilted": lambda: TransverselyIsotropic(3, **TI, **TILTED),
    "TI-2D-strain-tilted": lambda: TransverselyIsotropic(
        2, **TI, **TILTED, plane_stress=False
    ),
    "TI-2D-stress-tilted": lambda: TransverselyIsotropic(
        2, **TI, **TILTED, plane_stress=True
    ),
}

OUT_OF_PLANE = np.setdiff1d(IDX[3], IDX[2])
"""Kelvin indices of zz, yz, xz."""

SPLIT = PhaseField.SplitType
SIGMA_ZZ = [SPLIT.BOURDIN, SPLIT.MIEHE, SPLIT.ZHANG, SPLIT.STRESS]
"""Splits with a plane strain σzz."""
EPSILON_ZZ = [SPLIT.BOURDIN, SPLIT.ZHANG]
"""Splits with a plane stress εzz."""


def _cases_3d():
    """(name, phase-field model, scale) per `MATERIALS_3D` × applicable split, ±u."""
    for name, material in MATERIALS_3D.items():
        isotropic = isinstance(material(), Isotropic)
        for split in PhaseField.get_splits():
            if split in TRACE_BASED and not isotropic:
                continue
            pfm = PhaseField(material(), split, AT2, GC, L0)
            for scale in (1.0, -1.0):
                yield f"{name}-{split}", pfm, scale


def _damage(kinematics, d: float) -> np.ndarray:
    return np.full(kinematics.group_elem.num_nodes, d)


def _offered(name: str, pfm: PhaseField) -> tuple[bool, bool]:
    """Expected (has_sigma3d, has_epsilon3d) from the README table."""
    if pfm.dim == 3:
        return True, True
    plane_stress = pfm.material.plane_stress
    z_symmetric = "tilted" not in name
    sigma = plane_stress or (
        "Anisot-2D" not in name
        and pfm.split in SIGMA_ZZ
        and (pfm.split != SPLIT.ZHANG or z_symmetric)
    )
    epsilon = not plane_stress or (
        pfm.split in EPSILON_ZZ and (pfm.split != SPLIT.ZHANG or z_symmetric)
    )
    return sigma, epsilon


def test_phase_field_has_3d_follows_the_split_table(subtests):
    for name, pfm, _ in _cases_3d():
        with subtests.test(case=name):
            assert (pfm.has_sigma3d, pfm.has_epsilon3d) == _offered(name, pfm)


def test_phase_field_compute_3d_not_offered_raises(subtests):
    for name, pfm, _ in _cases_3d():
        kinematics = affine_kinematics(pfm.dim).kinematics
        d_n = _damage(kinematics, 0.5)
        with subtests.test(case=name):
            if not pfm.has_sigma3d:
                with pytest.raises(ValueError, match="σzz"):
                    pfm.compute_sigma_3d(kinematics, d_n)
            if not pfm.has_epsilon3d:
                with pytest.raises(ValueError, match="εzz"):
                    pfm.compute_epsilon_3d(kinematics)


def test_phase_field_compute_3d_in_plane_parts_are_the_2d_fields(subtests):
    for name, pfm, scale in _cases_3d():
        kinematics = affine_kinematics(pfm.dim, scale=scale).kinematics
        for d in DAMAGES:
            d_n = _damage(kinematics, d)
            with subtests.test(case=name, scale=scale, d=d):
                if pfm.has_sigma3d:
                    sigma = pfm.compute_sigma_3d(kinematics, d_n)
                    assert sigma.shape[-1] == 6
                    expected = pfm.compute_sigma(kinematics, d_n)
                    assert rel_error(reduce_vector(sigma, pfm.dim), expected) < TOL
                if pfm.has_epsilon3d:
                    epsilon = pfm.compute_epsilon_3d(kinematics)
                    assert epsilon.shape[-1] == 6
                    expected = kinematics.compute_epsilon()
                    assert rel_error(reduce_vector(epsilon, pfm.dim), expected) < TOL


THREE_D = {
    "Isot-2D-strain": "Isot-3D",
    "TI-2D-strain": "TI-3D-rotated",
    "TI-2D-strain-tilted": "TI-3D-tilted",
}
"""3D counterpart of each plane strain material with a σzz."""

IN_PLANE_GRAD_U = np.pad(GRAD_U[:2, :2], ((0, 1), (0, 1)))
"""`GRAD_U` with εzz = γyz = γxz = 0: the 3D state of the 2D plane strain one."""


def test_phase_field_plane_strain_compute_sigma_3d_is_the_3d_split(subtests):
    """σ6 of the 2D model = σ of the same split in 3D at εzz = 0."""
    for case, pfm, scale in _cases_3d():
        if pfm.dim != 2 or pfm.material.plane_stress or not pfm.has_sigma3d:
            continue
        name = case.removesuffix(f"-{pfm.split}")
        pfm_3d = PhaseField(MATERIALS_3D[THREE_D[name]](), pfm.split, AT2, GC, L0)
        kinematics = affine_kinematics(2, scale=scale).kinematics
        kinematics_3d = affine_kinematics(3, scale=scale, grad_u=IN_PLANE_GRAD_U)
        for d in DAMAGES:
            with subtests.test(case=case, scale=scale, d=d):
                sigma = pfm.compute_sigma_3d(kinematics, _damage(kinematics, d))
                d_3d = _damage(kinematics_3d.kinematics, d)
                expected = pfm_3d.compute_sigma(kinematics_3d.kinematics, d_3d)
                assert rel_error(np.asarray(sigma)[0, 0], expected[0, 0]) < 1e-10


def test_phase_field_miehe_plane_strain_sigma_zz_is_lambda_degraded_trace(subtests):
    pfm = _isotropic(split=SPLIT.MIEHE)
    lamb = pfm.material.get_lambda()
    for scale in (1.0, -1.0):
        affine = affine_kinematics(2, scale=scale)
        trace = affine.epsilon[0] + affine.epsilon[1]
        for d in DAMAGES:
            with subtests.test(scale=scale, d=d):
                d_n = _damage(affine.kinematics, d)
                sigma = np.asarray(pfm.compute_sigma_3d(affine.kinematics, d_n))
                g = (1 - d) ** 2 + 1e-12
                expected = lamb * (g * max(trace, 0) + min(trace, 0))
                assert at_every_point(sigma[..., 2], np.array(expected)) < TOL


def test_phase_field_plane_stress_compute_epsilon_3d_frees_sigma_zz(subtests):
    """Bourdin, Zhang: the elastic εzz gives C3 : ε6 no out-of-plane stress."""
    for name, pfm, scale in _cases_3d():
        if pfm.dim != 2 or not pfm.material.plane_stress or not pfm.has_epsilon3d:
            continue
        kinematics = affine_kinematics(2, scale=scale).kinematics
        for d in DAMAGES:
            with subtests.test(case=name, scale=scale, d=d):
                g = (1 - d) ** 2 + 1e-12
                epsilon = pfm.compute_epsilon_3d(kinematics)
                sigma = g * np.asarray(epsilon) @ pfm.material._get_stiffness_3d()
                scale_sigma = np.abs(sigma).max()
                assert np.abs(sigma[..., OUT_OF_PLANE]).max() <= TOL * scale_sigma
