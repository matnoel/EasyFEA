# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import itertools
from typing import Callable

import numpy as np
import pytest
from scipy import linalg, sparse

from easyfea import ElemType, Mesh, models, simulations
from easyfea.simulations._utils import _concatenate
from easyfea.fem import (
    GroupElemFactory,
    Kinematics,
    MatrixType,
    operators,
    _GroupElem,
)
from easyfea.geoms import Domain, Points

from tests._builders import element_mesh
from tests._numerics import rel_error, nearest_rows, node_dofs, scatter
from tests._owned import owned_nodes
from ._simus import (
    PRESSURE,
    incompressible,
    measure,
    stretch_square,
)
from . import _ranks

U = simulations.Hyperelastic.problem_type


def _square(elem_type: ElemType, layers: int = 2) -> Mesh:
    return element_mesh(2, elem_type, layers)


def _cube(elem_type: ElemType, layers: int = 1) -> Mesh:
    return element_mesh(3, elem_type, layers)


def _kuhn_cube(layers: int = 2) -> Mesh:
    """TETRA4 unit cube, each cell split in 6 tets around its main diagonal, no tet without an interior vertex."""
    n = layers + 1
    coord = np.array(list(itertools.product(range(n), repeat=3))) / layers
    connect = []
    for cell in itertools.product(range(layers), repeat=3):
        for axes in itertools.permutations(np.eye(3, dtype=int)):
            tet = np.cumsum([np.array(cell), *axes], axis=0) @ [n * n, n, 1]
            connect.append(tet if np.linalg.det(axes) > 0 else tet[[0, 1, 3, 2]])
    group_elem = GroupElemFactory.create(ElemType.TETRA4, np.array(connect), coord)
    return Mesh({ElemType.TETRA4: group_elem})


def _kuhn_cube_p2() -> Mesh:
    return _kuhn_cube()._with_function_space(U, 2)


def _kuhn_cube_tetra10() -> Mesh:
    return _kuhn_cube_p2()._get_function_space(U).get_mesh()


# ----------------------------------------------
# Construction
# ----------------------------------------------


def test_incompressible_hyperelastic_puts_p_on_the_vertices_of_u_elements(subtests):
    cases = (
        ("TRI6", _square(ElemType.TRI6), ElemType.TRI3),
        ("QUAD9", _square(ElemType.QUAD9), ElemType.QUAD4),
        ("TETRA10", _cube(ElemType.TETRA10), ElemType.TETRA4),
        ("HEXA27", _cube(ElemType.HEXA27), ElemType.HEXA8),
        ("PRISM18", _cube(ElemType.PRISM18), ElemType.PRISM6),
        (
            "P2 on TETRA4",
            _cube(ElemType.TETRA4)._with_function_space(U, 2),
            ElemType.TETRA4,
        ),
    )
    for name, mesh, pressure_elem in cases:
        with subtests.test(name):
            simu = incompressible(mesh)
            space = simu._get_function_space(PRESSURE)
            group_elem = simu.mesh.get_list_group_elem(simu.dim)[0]
            vertices = group_elem.connect[:, : group_elem.num_vertices]

            assert space.get_list_group_elem(simu.dim)[0].elem_type == pressure_elem
            assert simu.pressure.shape == (np.unique(vertices).size,)
            assert simu._get_monolithic_problems() == [(U, PRESSURE)]


def test_incompressible_hyperelastic_leaves_the_given_mesh_on_its_spaces():
    mesh = _square(ElemType.TRI6)

    simu = incompressible(mesh)

    assert simu.mesh is not mesh
    assert mesh._get_function_space(PRESSURE).num_nodes == mesh.num_nodes
    assert simu._get_function_space(PRESSURE).num_nodes < mesh.num_nodes


def test_incompressible_hyperelastic_refuses_a_u_without_a_stable_pressure_space(
    subtests,
):
    cases = (
        ("TRI3", _square(ElemType.TRI3)),
        ("QUAD4", _square(ElemType.QUAD4)),
        ("TETRA4", _cube(ElemType.TETRA4)),
        ("HEXA8", _cube(ElemType.HEXA8)),
        ("PRISM6", _cube(ElemType.PRISM6)),
        ("QUAD8", _square(ElemType.QUAD8)),
        ("HEXA20", _cube(ElemType.HEXA20)),
        ("PRISM15", _cube(ElemType.PRISM15)),
    )
    for name, mesh in cases:
        with subtests.test(name):
            with pytest.raises(ValueError, match=f"pressure space for u on {name};"):
                incompressible(mesh)


def test_incompressible_hyperelastic_refuses_a_1d_mesh():
    coord = np.array([[0.0, 0, 0], [1, 0, 0], [0.5, 0, 0]])
    group_elem = GroupElemFactory.create(ElemType.SEG3, np.array([[0, 1, 2]]), coord)
    mesh = Mesh({ElemType.SEG3: group_elem})

    with pytest.raises(ValueError, match="1D"):
        incompressible(mesh)


def test_incompressible_hyperelastic_refuses_a_mesh_carrying_another_p_space(subtests):
    mesh_p2 = _square(ElemType.TRI3)._with_function_space(U, 2)
    cases = (
        ("P2 p on TRI3", mesh_p2._with_function_space(PRESSURE, 2)),
        ("P3 p on TRI6", _square(ElemType.TRI6)._with_function_space(PRESSURE, 3)),
    )
    for name, mesh in cases:
        with subtests.test(name):
            with pytest.raises(ValueError, match="another pressure space"):
                incompressible(mesh)


def test_incompressible_hyperelastic_accepts_a_mesh_already_carrying_the_pair():
    mesh = _square(ElemType.TRI6)._with_function_space(PRESSURE, 1)

    simu = incompressible(mesh)

    assert simu.pressure.size == mesh._get_function_space(PRESSURE).num_nodes


def test_incompressible_hyperelastic_mesh_setter_derives_p_on_the_new_mesh():
    simu = incompressible(_square(ElemType.TRI6))
    mesh = _square(ElemType.TRI6, layers=4)

    simu.mesh = mesh

    assert simu.pressure.size == 25
    with pytest.raises(ValueError, match="pressure space for u on TRI3;"):
        simu.mesh = _square(ElemType.TRI3)


def _holzapfel_ogden(K: float) -> models.hyperelastic.HolzapfelOgden:
    """Both fibres along x: transversely isotropic, so a stretch along x stays uniaxial."""
    return models.hyperelastic.HolzapfelOgden(
        3,
        C0=1.0,
        C1=1.0,
        C2=1.0,
        C3=1.0,
        C4=1.0,
        C5=1.0,
        C6=1.0,
        C7=1.0,
        K=K,
        Mu1=1.0,
        Mu2=1.0,
        T1=np.array([1.0, 0, 0]),
        T2=np.array([1.0, 0, 0]),
    )


def test_incompressible_hyperelastic_refuses_a_law_with_a_bulk_term(subtests):
    mesh = _cube(ElemType.HEXA27)
    cases = (
        ("MooneyRivlin", models.hyperelastic.MooneyRivlin(3, 1.0, 1.0, K=2.0)),
        ("CiarletGeymonat", models.hyperelastic.CiarletGeymonat(3, 1.0, 1.0, K=2.0)),
        (
            "SaintVenantKirchhoff",
            models.hyperelastic.SaintVenantKirchhoff(3, 1.0, 1.0, K=2.0),
        ),
        ("HolzapfelOgden", _holzapfel_ogden(2.0)),
        (
            "one entry of an array",
            models.hyperelastic.MooneyRivlin(3, 1.0, 1.0, K=np.array([0, 0, 2.0])),
        ),
    )
    for name, material in cases:
        with subtests.test(name):
            with pytest.raises(ValueError, match="bulk term"):
                simulations.IncompressibleHyperelastic(mesh, material)


def test_incompressible_hyperelastic_leaves_auto_diff_unchecked():
    jax = pytest.importorskip("jax")

    def w_with_bulk_term(C: jax.Array) -> jax.Array:
        return 1e3 * (jax.numpy.sqrt(jax.numpy.linalg.det(C)) - 1) ** 2

    material = models.hyperelastic.AutoDiff(3, w_with_bulk_term)

    simu = simulations.IncompressibleHyperelastic(_cube(ElemType.HEXA27), material)

    assert simu.model is material


def test_incompressible_hyperelastic_assembly_of_p_alone_raises():
    simu = incompressible(_square(ElemType.TRI6))

    with pytest.raises(ValueError, match="No term fills pressure's equation"):
        simu.assemble(PRESSURE)


def test_incompressible_hyperelastic_add_dirichlet_on_p_raises(subtests):
    simu = incompressible(_square(ElemType.TRI6))
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)

    with subtests.test("by unknown"):
        with pytest.raises(ValueError, match="p is computed"):
            simu.add_dirichlet(nodes, [0.0], ["p"])
    with subtests.test("by problem type"):
        with pytest.raises(ValueError, match="p is computed"):
            simu.add_dirichlet(nodes, [0.0], ["p"], PRESSURE)
    with subtests.test("mixed with u"):
        with pytest.raises(ValueError, match="p is computed"):
            simu.add_dirichlet(nodes, [0.0, 0.0], ["x", "p"])


# ----------------------------------------------
# Solve and results
# ----------------------------------------------


def _beside(quad: ElemType, tri: ElemType) -> Mesh:
    """Quads on [0, 1]², triangles on [1, 2] × [0, 1], one group each."""
    left = Domain((0, 0), (1, 1), 0.5)
    right = Domain((1, 0), (2, 1), 0.5)
    quads = left.create_mesh_2d([], quad, is_organised=True)
    tris = right.create_mesh_2d([], tri, is_organised=True)
    return Mesh.merge([quads, tris])


def _hexa_beside_prism(hexa: ElemType, prism: ElemType) -> Mesh:
    """Unit cube: hexahedra for x < 0.5, prisms beyond, sharing quad faces."""
    left = Domain((0, 0), (0.5, 1), 0.5)
    right = Domain((0.5, 0), (1, 1), 0.5)
    hexas = left.create_mesh_extrusion(
        [],
        [0, 0, 1],
        [2],
        hexa,
        is_organised=True,
    )
    prisms = right.create_mesh_extrusion(
        [],
        [0, 0, 1],
        [2],
        prism,
        is_organised=True,
    )
    return Mesh.merge([hexas, prisms])


def _tets_under_prisms(tetra: ElemType, prism: ElemType) -> Mesh:
    """Unit cube: tetrahedra for z < 0.5, prisms above, sharing triangular faces."""
    below = Domain((0, 0, 0), (1, 1, 0), 0.5)
    above = Domain((0, 0, 0.5), (1, 1, 0.5), 0.5)
    tets = below.create_mesh_extrusion(
        [],
        (0, 0, 0.5),
        [1],
        tetra,
        is_organised=True,
    )
    prisms = above.create_mesh_extrusion(
        [],
        (0, 0, 0.5),
        [1],
        prism,
        is_organised=True,
    )
    return Mesh.merge([tets, prisms])


PAIRS = {
    "TRI6": lambda: _square(ElemType.TRI6),
    "QUAD9": lambda: _square(ElemType.QUAD9),
    "TETRA10": lambda: _cube(ElemType.TETRA10, 2),
    "HEXA27": lambda: _cube(ElemType.HEXA27, 2),
    "PRISM18": lambda: _cube(ElemType.PRISM18),
    "P2 on TETRA4": lambda: _cube(ElemType.TETRA4, 2)._with_function_space(U, 2),
    "TRI6+QUAD9": lambda: _beside(ElemType.QUAD9, ElemType.TRI6),
    "HEXA27+PRISM18": lambda: _hexa_beside_prism(ElemType.HEXA27, ElemType.PRISM18),
    "P2 on TETRA4+PRISM6": lambda: _tets_under_prisms(
        ElemType.TETRA4, ElemType.PRISM6
    )._with_function_space(U, 2),
}
"""The 5 Taylor–Hood pairs over their geometry, P2 u on a linear mesh, and the mixed groups."""


def test_incompressible_hyperelastic_mixed_pairs_hold_two_conforming_groups(subtests):
    for name in ("TRI6+QUAD9", "HEXA27+PRISM18", "P2 on TETRA4+PRISM6"):
        with subtests.test(name):
            mesh = PAIRS[name]()
            groups = mesh.get_list_group_elem(mesh.dim)
            assert len(groups) == 2
            shared = np.intersect1d(groups[0].nodes, groups[1].nodes)
            assert shared.size > 0


K_LAW = 1.0
STRETCH = 1.1


def _uniaxial_stretch(simu: simulations.IncompressibleHyperelastic) -> None:
    """Rollers on the x, y (and z) = 0 sides, the x = max side pulled to `STRETCH` times the length, the others free."""
    mesh = simu.mesh
    length = mesh.coord[:, 0].max()
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == length, problem_type=U)
    simu.add_dirichlet(nodes_pulled, [(STRETCH - 1) * length], ["x"])
    for index, unknown in enumerate(simu.get_unknowns()):
        nodes = mesh.get_nodes_where(lambda *xyz: xyz[index] == 0, problem_type=U)
        simu.add_dirichlet(nodes, [0], [unknown])


def _exact_stretch(dim: int) -> tuple[float, float, float]:
    """Transverse stretch, p and S_xx of the free uniaxial state, S_yy = 0."""
    t = 1 / STRETCH if dim == 2 else STRETCH**-0.5
    I1 = STRETCH**2 + t**2 + (1 if dim == 2 else t**2)
    p = 2 * K_LAW * (t**2 - I1 / 3)
    Sxx = 2 * K_LAW * (1 - I1 / 3 * STRETCH**-2) - p * STRETCH**-2
    return t, p, Sxx


def _exact_stretch_u(simu: simulations.IncompressibleHyperelastic) -> np.ndarray:
    """u of the free uniaxial state, whatever the law: fixed by J = 1 and the symmetry."""
    coord = simu._get_function_space(U).coord[:, : simu.dim]
    expected = (_exact_stretch(simu.dim)[0] - 1) * coord
    expected[:, 0] = (STRETCH - 1) * coord[:, 0]
    return expected.ravel()


def test_incompressible_hyperelastic_solve_recovers_a_uniaxial_stretch_exactly(
    subtests,
):
    for name, build in PAIRS.items():
        with subtests.test(name):
            simu = incompressible(build(), K_LAW)
            _uniaxial_stretch(simu)

            u = simu.solve()

            _, p, Sxx = _exact_stretch(simu.dim)
            assert np.array_equal(u, simu.displacement)
            assert np.abs(u - _exact_stretch_u(simu)).max() < 1e-10
            assert np.abs(simu.pressure - p).max() < 1e-10
            assert np.abs(simu.get_result("pressure") - p).max() < 1e-10
            assert simu.get_result("pressure").shape == (simu.mesh.num_nodes,)
            assert np.abs(simu.get_result("Sxx", at_nodes=False) - Sxx).max() < 1e-10
            assert np.abs(simu.get_result("Syy", at_nodes=False)).max() < 1e-10


def test_incompressible_hyperelastic_accepts_a_law_without_a_bulk_term(subtests):
    cases = (
        ("NeoHookean, K = μ/2", models.hyperelastic.NeoHookean(3, 2.0)),
        ("MooneyRivlin", models.hyperelastic.MooneyRivlin(3, 1.0, 1.0)),
        ("CiarletGeymonat", models.hyperelastic.CiarletGeymonat(3, 1.0, 1.0)),
        ("SaintVenantKirchhoff", models.hyperelastic.SaintVenantKirchhoff(3, 1.0, 1.0)),
        ("HolzapfelOgden", _holzapfel_ogden(0.0)),
        (
            "array of zeros",
            models.hyperelastic.MooneyRivlin(3, 1.0, 1.0, K=np.zeros(1)),
        ),
        ("NeoHookean per element", models.hyperelastic.NeoHookean(3, np.array([2.0]))),
    )
    for name, material in cases:
        with subtests.test(name):
            mesh = _cube(ElemType.HEXA27)
            simu = simulations.IncompressibleHyperelastic(mesh, material)
            _uniaxial_stretch(simu)

            u = simu.solve()

            assert np.abs(u - _exact_stretch_u(simu)).max() < 1e-10


def test_incompressible_hyperelastic_result_p_lifts_p_exactly(subtests):
    # p linear in x, y, z: P1 ⊂ P2, so the lift is the same linear field at every node
    a = np.array([0.5, -2.0, 0.25])
    for name, build in PAIRS.items():
        with subtests.test(name):
            simu = incompressible(build())
            p_coord = simu._get_function_space(PRESSURE).coord
            nodes = owned_nodes(simu._get_function_space(PRESSURE))
            simu._set_dofs_values(PRESSURE, 1 + p_coord[nodes] @ a)

            values = simu.get_result("pressure")

            assert values.shape == (simu.mesh.num_nodes,)
            assert np.abs(values - (1 + simu.mesh.coord @ a)).max() < 1e-14


def test_incompressible_hyperelastic_result_p_on_elements_is_the_vertex_mean(subtests):
    a = np.array([0.5, -2.0, 0.25])
    for name, build in PAIRS.items():
        with subtests.test(name):
            simu = incompressible(build())
            space = simu._get_function_space(PRESSURE)
            simu._set_dofs_values(PRESSURE, 1 + space.coord[owned_nodes(space)] @ a)

            values = simu.get_result("pressure", at_nodes=False)

            expected = [
                np.mean(
                    (1 + simu.mesh.coord @ a)[
                        group_elem.connect[:, : group_elem.num_vertices]
                    ],
                    axis=1,
                )
                for group_elem in simu.mesh.get_list_group_elem(simu.dim)
            ]
            assert np.abs(values - np.concatenate(expected)).max() < 1e-14


def test_incompressible_hyperelastic_results_list_pressure_as_a_node_field():
    simu = incompressible(_square(ElemType.TRI6))

    assert "pressure" in simu.get_results_available()
    assert "p" not in simu.get_results_available()
    assert "pressure" in simu.get_results_node_fields_element_fields()[0]


def test_incompressible_hyperelastic_save_iter_stores_p_by_name(subtests, tmp_path):
    for folder in ("", str(tmp_path)):
        with subtests.test(folder=folder):
            simu = incompressible(_square(ElemType.TRI6))
            simu.folder = folder
            simu._set_dofs_values(U, np.full(simu.displacement.size, 0.1))
            simu._set_dofs_values(PRESSURE, np.full(simu.pressure.size, 2.0))
            simu.save_iter()
            first_u, first_p = simu.displacement, simu.pressure

            simu._set_dofs_values(PRESSURE, first_p + 1.0)
            simu.save_iter()

            simu.set_iter(0)
            assert np.array_equal(simu.displacement, first_u)
            assert np.array_equal(simu.pressure, first_p)
            assert (
                np.abs(simu.get_result("pressure", iter=1) - (first_p[0] + 1.0)).max()
                < 1e-10
            )
            assert np.array_equal(simu.pressure, first_p)


def test_incompressible_hyperelastic_p2_on_tetra4_is_the_straight_tetra10_under_loads(
    subtests,
):
    def prism(elem_type: ElemType) -> Mesh:
        """One triangular prism, 3 tetrahedra."""
        contour = Points([(0, 0), (1, 0), (0, 1)], 2)
        return contour.create_mesh_extrusion([], [0, 0, 1], [1], elem_type)

    def solved(mesh: Mesh, load) -> simulations.IncompressibleHyperelastic:
        simu = incompressible(mesh)
        nodes_fixed = simu.mesh.get_nodes_where(lambda x, y, z: x == 0, problem_type=U)
        nodes_loaded = simu.mesh.get_nodes_where(lambda x, y, z: y == 0, problem_type=U)
        simu.add_dirichlet(nodes_fixed, [0, 0, 0], ["x", "y", "z"])
        load(simu, nodes_loaded)
        simu.solve()
        return simu

    for name, load in (
        ("surface", lambda simu, nodes: simu.add_surface_load(nodes, [0.05], ["y"])),
        ("pressure", lambda simu, nodes: simu.add_pressure_load(nodes, 0.05)),
    ):
        with subtests.test(name):
            simu = solved(prism(ElemType.TETRA4)._with_function_space(U, 2), load)
            iso = solved(prism(ElemType.TETRA10), load)
            coord = simu._get_function_space(U).get_mesh().coord
            rows = nearest_rows(coord, iso.mesh.coord)
            dofs = node_dofs(rows, 3)

            assert rel_error(simu.displacement, iso.displacement[dofs]) < 1e-10
            assert (
                rel_error(
                    simu.get_result("pressure"),
                    iso.get_result("pressure")[rows[: simu.mesh.num_nodes]],
                )
                < 1e-10
            )


# ----------------------------------------------
# Tangent
# ----------------------------------------------


def _assembled(
    simu: simulations.IncompressibleHyperelastic, x: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Tangent and right-hand side of ``[u | p]`` at `x`, standing in for Newton's current solution."""
    size = simu.displacement.size
    return simu._assemble_solver_system(
        (U, PRESSURE), {U: x[:size], PRESSURE: x[size:]}
    )


def _fd(
    simu: simulations.IncompressibleHyperelastic,
    x: np.ndarray,
    dx: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """∂(internal force)/∂x · dx by central differences: F is the negated internal force."""
    _, Fp = _assembled(simu, x + eps * dx)
    _, Fm = _assembled(simu, x - eps * dx)
    return -(Fp - Fm) / (2 * eps)


def test_incompressible_hyperelastic_tangent_matches_fd_by_block_and_whole(subtests):
    for name, build in PAIRS.items():
        simu = incompressible(build())
        nu, np_ = simu.displacement.size, simu.pressure.size
        rng = np.random.default_rng(0)
        x = np.concatenate([rng.standard_normal(nu) * 0.02, rng.standard_normal(np_)])
        du = np.concatenate([rng.standard_normal(nu), np.zeros(np_)])
        dp = np.concatenate([np.zeros(nu), rng.standard_normal(np_)])
        K, _ = _assembled(simu, x)
        fd_u, fd_p = _fd(simu, x, du), _fd(simu, x, dp)
        Kdu, Kdp = K @ du, K @ dp

        cases = (
            ("K_uu", Kdu[:nu], fd_u[:nu]),
            ("K_pu", Kdu[nu:], fd_u[nu:]),
            ("K_up", Kdp[:nu], fd_p[:nu]),
            ("whole", Kdu + Kdp, _fd(simu, x, du + dp)),
        )
        for block, tangent, expected in cases:
            with subtests.test(f"{name} {block}"):
                assert rel_error(tangent, expected) < 1e-7
        with subtests.test(f"{name} K_pp"):
            assert np.abs(fd_p[nu:]).max() < 1e-7
            assert np.abs(K[nu:, nu:]).max() == 0.0
        with subtests.test(f"{name} K_pu = K_upᵀ"):
            K_up, K_pu = K[:nu, nu:], K[nu:, :nu]
            assert abs(K_up.T - K_pu).max() <= 1e-14 * abs(K_pu).max()


# ----------------------------------------------
# Inf-sup
# ----------------------------------------------


def _beta(
    B: sparse.csr_matrix, K: sparse.csr_matrix, M: sparse.csr_matrix, free: np.ndarray
) -> tuple[float, int]:
    """β_h = √(first non-zero eigenvalue of B K⁻¹ Bᵀ against M_p) on the free u DOFs, and the number of zero eigenvalues."""
    B_free = B[:, free].toarray()
    S = B_free @ linalg.solve(K[free][:, free].toarray(), B_free.T, assume_a="sym")
    eigenvalues = linalg.eigh(S, M.toarray(), eigvals_only=True)
    zeros = int((eigenvalues < 1e-8 * eigenvalues.max()).sum())
    return float(np.sqrt(eigenvalues[zeros])), zeros


def _inf_sup(
    mesh: Mesh,
    is_clamped: Callable[[np.ndarray], np.ndarray],
    is_distorted: bool = False,
) -> tuple[float, int]:
    """`_beta` of the assembled ``K_pu`` at u = 0, against the vector H¹ seminorm and p's mass, with u = 0 where `is_clamped(coord)`."""
    simu = incompressible(mesh)
    mesh = simu.mesh
    if is_distorted:
        mesh.coord = _smooth_map(mesh.coord)
    space_u = simu._get_function_space(U)
    space_p = simu._get_function_space(PRESSURE)
    dim = simu.dim
    nu, np_ = space_u.num_nodes * dim, space_p.num_nodes

    K_pu = _assembled(simu, np.zeros(nu + np_))[0][nu:, :nu]
    H1 = sparse.csr_matrix((nu, nu))
    M = sparse.csr_matrix((np_, np_))
    for group_elem, u_group, p_group in zip(
        mesh.get_list_group_elem(dim),
        space_u.get_list_group_elem(dim),
        space_p.get_list_group_elem(dim),
    ):
        assembly_u = space_u.get_assembly(group_elem, dim)
        assembly_p = space_p.get_assembly(group_elem, 1)
        H1 = H1 + scatter(
            operators.bilinear.grad_u_grad_v(u_group, num_dofs_per_node=dim),
            assembly_u,
            assembly_u,
            (nu, nu),
        )
        M = M + scatter(
            operators.bilinear.uv(p_group), assembly_p, assembly_p, (np_, np_)
        )

    free = np.flatnonzero(~np.repeat(is_clamped(space_u.coord), dim))
    return _beta(K_pu, H1, M, free)


def _smooth_map(coord: np.ndarray) -> np.ndarray:
    """Non-affine map of the unit square or cube onto itself, its boundary fixed."""
    dim = 2 if np.allclose(coord[:, 2], 0) else 3
    x, y = coord[:, 0], coord[:, 1]
    f = np.prod(np.sin(np.pi * coord[:, :dim]), axis=1)
    mapped = coord.copy()
    mapped[:, 0] += 0.15 * f * np.cos(np.pi * y)
    mapped[:, 1] += 0.15 * f * np.cos(np.pi * x)
    return mapped


def _whole_boundary(coord: np.ndarray) -> np.ndarray:
    is_planar = np.allclose(coord[:, 2], 0)
    xyz = coord[:, :2] if is_planar else coord
    return np.any((np.abs(xyz) < 1e-9) | (np.abs(xyz - 1) < 1e-9), axis=1)


def _left_face(coord: np.ndarray) -> np.ndarray:
    return np.abs(coord[:, 0]) < 1e-9


def test_incompressible_hyperelastic_pairs_are_inf_sup_stable(subtests):
    # u = 0 on the whole boundary: only the constant p is a zero mode
    for name, build, expected in (
        ("TRI6", lambda: _square(ElemType.TRI6, 4), 0.368),
        ("QUAD9", lambda: _square(ElemType.QUAD9, 4), 0.475),
        ("HEXA27", lambda: _cube(ElemType.HEXA27, 2), 0.309),
        ("PRISM18", lambda: _cube(ElemType.PRISM18, 2), 0.208),
        ("TETRA10", _kuhn_cube_tetra10, 0.173),
        ("P2 on TETRA4", _kuhn_cube_p2, 0.173),
        (
            "HEXA27|PRISM18",
            lambda: _hexa_beside_prism(ElemType.HEXA27, ElemType.PRISM18),
            0.208,
        ),
    ):
        with subtests.test(name):
            beta, zeros = _inf_sup(build(), _whole_boundary)
            assert zeros == 1
            assert abs(beta / expected - 1) < 0.03


def test_incompressible_hyperelastic_pairs_stay_stable_on_distorted_cells(subtests):
    # β depends on which way the map shears a triangle's diagonal: looser where the mesh has them
    for name, build, expected, tol in (
        ("QUAD9", lambda: _square(ElemType.QUAD9, 4), 0.461, 0.03),
        ("HEXA27", lambda: _cube(ElemType.HEXA27, 2), 0.304, 0.03),
        ("TETRA10", _kuhn_cube_tetra10, 0.179, 0.03),
        ("TRI6", lambda: _square(ElemType.TRI6, 4), 0.354, 0.10),
        ("PRISM18", lambda: _cube(ElemType.PRISM18, 2), 0.214, 0.10),
        (
            "HEXA27|PRISM18",
            lambda: _hexa_beside_prism(ElemType.HEXA27, ElemType.PRISM18),
            0.214,
            0.10,
        ),
    ):
        with subtests.test(name):
            beta, zeros = _inf_sup(build(), _whole_boundary, is_distorted=True)
            assert zeros == 1
            assert abs(beta / expected - 1) < tol


def test_incompressible_hyperelastic_tets_beside_prisms_are_stable_under_one_clamped_face(
    subtests,
):
    # an organised cube has a tet with no interior vertex, a second zero mode when the whole boundary is clamped; one clamped face has none, on other diagonals than the expected β's
    for name, build, expected in (
        (
            "TETRA10|PRISM18",
            lambda: _tets_under_prisms(ElemType.TETRA10, ElemType.PRISM18),
            0.561,
        ),
        (
            "P2 on TETRA4|PRISM6",
            lambda: _tets_under_prisms(
                ElemType.TETRA4, ElemType.PRISM6
            )._with_function_space(U, 2),
            0.561,
        ),
    ):
        with subtests.test(name):
            beta, zeros = _inf_sup(build(), _left_face)
            assert zeros == 0
            assert abs(beta / expected - 1) < 0.06


def test_incompressible_hyperelastic_equal_order_quad4_is_the_inf_sup_negative_control():
    mesh = _square(ElemType.QUAD4, 4)
    group_elem = mesh.group_elem
    assembly_u = group_elem.get_assembly(2)
    connect = group_elem.connect
    u = np.zeros(mesh.num_nodes * 2)
    kinematics = Kinematics(group_elem, u, MatrixType.order(4))
    K_pu_e = operators.nonlinear.mixed_incompressibility(
        kinematics, group_elem, np.zeros(mesh.num_nodes)
    )[3]
    H1_e = operators.bilinear.grad_u_grad_v(group_elem, num_dofs_per_node=2)
    M_e = operators.bilinear.uv(group_elem)
    shape_u, shape_p = (
        (mesh.num_nodes * 2, mesh.num_nodes * 2),
        (mesh.num_nodes, mesh.num_nodes),
    )

    beta, zeros = _beta(
        scatter(K_pu_e, connect, assembly_u, (mesh.num_nodes, mesh.num_nodes * 2)),
        scatter(H1_e, assembly_u, assembly_u, shape_u),
        scatter(M_e, connect, connect, shape_p),
        np.flatnonzero(~np.repeat(_whole_boundary(mesh.coord), 2)),
    )

    assert zeros == 8
    assert abs(beta / 0.192 - 1) < 0.03


def test_incompressible_hyperelastic_keeps_the_constant_p_mode_on_curved_tets():
    # a clamped body keeps its volume whatever p: the coupling must integrate exactly, ∫ div v dΩ = 0
    simu = incompressible(_kuhn_cube_tetra10())
    simu.mesh.coord = _smooth_map(simu.mesh.coord)
    nu, np_ = simu.displacement.size, simu.pressure.size

    K = _assembled(simu, np.zeros(nu + np_))[0]

    is_clamped = _whole_boundary(simu._get_function_space(U).coord)
    free = np.flatnonzero(~np.repeat(is_clamped, 3))
    K_up = K[free][:, nu:]
    assert np.abs(K_up @ np.ones(np_)).max() <= 1e-13 * abs(K_up).max()


def test_incompressible_hyperelastic_stress_is_total(subtests):
    # u = 0: S = −p I
    p = 7.0
    for name, mesh in (
        ("TRI6", _square(ElemType.TRI6)),
        ("HEXA27", _cube(ElemType.HEXA27, 2)),
    ):
        with subtests.test(name):
            simu = incompressible(mesh)
            simu._set_dofs_values(PRESSURE, np.full(simu.pressure.size, p))
            Sxx = simu.get_result("Sxx", at_nodes=False)
            assert np.abs(Sxx + p).max() < 1e-12


def test_incompressible_hyperelastic_svm_of_a_pure_pressure_is_zero():
    simu = incompressible(_cube(ElemType.HEXA27, 2))
    simu._set_dofs_values(PRESSURE, np.full(simu.pressure.size, 7.0))

    assert np.abs(simu.get_result("Svm", at_nodes=False)).max() < 1e-12


# ----------------------------------------------
# Accessors and fields, on an injected state
# ----------------------------------------------


def _at_exact_stretch(
    build: Callable[[], Mesh],
) -> simulations.IncompressibleHyperelastic:
    """`incompressible` of `build()`, u and p injected at the free uniaxial state: never solved."""
    simu = incompressible(build(), K_LAW)
    p = _exact_stretch(simu.dim)[1]
    simu._set_dofs_values(U, _exact_stretch_u(simu))
    simu._set_dofs_values(PRESSURE, np.full(simu.pressure.size, p))
    return simu


def _per_group(field) -> list:
    return list(field.values()) if isinstance(field, dict) else [field]


def test_incompressible_hyperelastic_matrix_type_defaults_to_mass_and_asks_for_an_update():
    simu = incompressible(_square(ElemType.TRI6))
    assert simu.matrix_type == MatrixType.MASS

    simu.assemble()
    assert not simu.needs_update
    simu.matrix_type = MatrixType.RIGI

    assert simu.matrix_type == MatrixType.RIGI
    assert simu.needs_update


def test_incompressible_hyperelastic_material_is_the_given_law():
    material = models.hyperelastic.NeoHookean(2, K_LAW)

    simu = simulations.IncompressibleHyperelastic(_square(ElemType.TRI6), material)

    assert simu.material is material


def test_incompressible_hyperelastic_displacement_is_on_u_space():
    simu = _at_exact_stretch(PAIRS["P2 on TETRA4"])

    assert simu.displacement.size == 3 * simu._get_function_space(U).coord.shape[0]
    assert np.array_equal(simu.displacement, _exact_stretch_u(simu))


def test_incompressible_hyperelastic_pressure_is_one_per_vertex(subtests):
    for name, build, vertices in (
        ("TRI6", PAIRS["TRI6"], 9),
        ("QUAD9", PAIRS["QUAD9"], 9),
        ("HEXA27", PAIRS["HEXA27"], 27),
    ):
        with subtests.test(name):
            simu = _at_exact_stretch(build)
            assert simu.pressure.size == vertices
            assert np.all(simu.pressure == _exact_stretch(simu.dim)[1])


def test_incompressible_hyperelastic__compute_strain_energy_of_the_stretch_is_k_i1_minus_3_v(
    subtests,
):
    for name in ("QUAD9", "TRI6+QUAD9", "P2 on TETRA4"):
        with subtests.test(name):
            simu = _at_exact_stretch(PAIRS[name])
            t = _exact_stretch(simu.dim)[0]
            I1 = STRETCH**2 + t**2 + (1 if simu.dim == 2 else t**2)
            expected = K_LAW * (I1 - 3) * measure(simu.mesh)

            W_e = _concatenate(simu._compute_strain_energy())

            assert rel_error(simu.get_result("strain_energy"), expected) < 1e-10
            assert W_e.shape == (simu.mesh.num_elements,)
            assert rel_error(W_e.sum(), expected) < 1e-10


def test_incompressible_hyperelastic__compute_jacobian_of_the_stretch_is_one(subtests):
    for name in ("QUAD9", "TRI6+QUAD9", "P2 on TETRA4"):
        with subtests.test(name):
            simu = _at_exact_stretch(PAIRS[name])

            J_e = _concatenate(simu._compute_jacobian())

            assert J_e.shape == (simu.mesh.num_elements,)
            assert np.abs(J_e - 1).max() < 1e-10
            assert (
                np.abs(_concatenate(simu._compute_jacobian(MatrixType.RIGI)) - 1).max()
                < 1e-10
            )


def _assert_sampled_at_the_rule(calc: Callable, group_elem: _GroupElem) -> None:
    """`calc(matrix_type)` holds one value per quadrature point of the rule."""
    for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
        nq = group_elem.get_quadrature(matrix_type).num_quadrature_points
        assert all(v.shape[1] == nq for v in calc(matrix_type).values())


def test_incompressible_hyperelastic__compute_green_lagrange_of_the_stretch(subtests):
    t = _exact_stretch(2)[0]
    Exx, Eyy = (STRETCH**2 - 1) / 2, (t**2 - 1) / 2
    for name, num_groups in (("QUAD9", 1), ("TRI6+QUAD9", 2)):
        with subtests.test(name):
            simu = _at_exact_stretch(PAIRS[name])

            fields = _per_group(simu._compute_green_lagrange())

            assert len(fields) == num_groups
            for E_e_q in fields:
                assert np.abs(E_e_q[..., 0] - Exx).max() < 1e-10
                assert np.abs(E_e_q[..., 1] - Eyy).max() < 1e-10
                assert np.abs(E_e_q[..., 2]).max() < 1e-10
    with subtests.test("at the given rule"):
        simu = _at_exact_stretch(PAIRS["TRI6"])
        _assert_sampled_at_the_rule(simu._compute_green_lagrange, simu.mesh.group_elem)


def test_incompressible_hyperelastic__compute_second_piola_kirchhoff_of_the_stretch(
    subtests,
):
    t, p, Sxx = _exact_stretch(2)
    # plane strain, C_zz = 1
    Szz = 2 * K_LAW * (1 - (STRETCH**2 + t**2 + 1) / 3) - p
    for name, num_groups in (("QUAD9", 1), ("TRI6+QUAD9", 2)):
        with subtests.test(name):
            simu = _at_exact_stretch(PAIRS[name])

            fields = _per_group(simu._compute_second_piola_kirchhoff())

            assert len(fields) == num_groups
            for S_e_q in fields:
                assert S_e_q.shape[-1] == 6
                assert np.abs(S_e_q[..., 0] - Sxx).max() < 1e-10
                assert np.abs(S_e_q[..., 1]).max() < 1e-10
                assert np.abs(S_e_q[..., 2] - Szz).max() < 1e-10
                assert np.abs(S_e_q[..., 3:]).max() < 1e-10
    with subtests.test("at the given rule"):
        simu = _at_exact_stretch(PAIRS["TRI6"])
        _assert_sampled_at_the_rule(
            simu._compute_second_piola_kirchhoff, simu.mesh.group_elem
        )


# ----------------------------------------------
# MPI
# ----------------------------------------------


def _stretched_square() -> simulations.IncompressibleHyperelastic:
    """2 × 2 QUAD9 square pulled to `STRETCH`, not solved."""
    simu = incompressible(_square(ElemType.QUAD9), K_LAW)
    stretch_square(simu, STRETCH)
    return simu


@pytest.mark.mpi
def test_incompressible_hyperelastic_solve_under_mpi_is_the_exact_stretch():
    pytest.importorskip("petsc4py")
    simu = _stretched_square()

    simu.solve()

    t, p, _ = _exact_stretch(simu.dim)
    points = owned_nodes(simu._get_function_space(U))
    coord = simu._get_function_space(U).coord[points, :2]
    u = simu.displacement.reshape(-1, 2)[points]
    assert np.abs(u[:, 0] - (STRETCH - 1) * coord[:, 0]).max() < 1e-10
    assert np.abs(u[:, 1] - (t - 1) * coord[:, 1]).max() < 1e-10
    pressure = simu.pressure[simu.get_dofs(simu.P)]
    assert np.abs(pressure - p).max() < 1e-10


@pytest.mark.mpi
def test_incompressible_hyperelastic_gather_gives_rank_0_the_exact_stretch():
    pytest.importorskip("petsc4py")
    simu = _stretched_square()
    simu.solve()
    is_root = simu.mesh.comm.Get_rank() == 0

    simu._gather()

    if not is_root:
        return
    _, p, _ = _exact_stretch(simu.dim)
    assert np.abs(simu.displacement - _exact_stretch_u(simu)).max() < 1e-10
    assert np.abs(simu.pressure - p).max() < 1e-10


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", ["monolithic", "pinned"])
def test_incompressible_hyperelastic_solve_over_the_ranks_matches_the_serial_solve(
    case,
):
    _ranks.check_solve(case)
    _ranks.check_gather(case)
