# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Simulations shared by these tests and by IO and Viz, which save and draw them."""

import numpy as np

from EasyFEA import ElemType, Mesh, Models, Simulations
from EasyFEA.fem import BiLinearForm, Field
from EasyFEA.geoms import Domain

from _builders import element_mesh
from _numerics import nearest_rows, node_dofs

from . import _reference

LOADS = (10.0, 20.0, 30.0)
"""σxx of the saved `pulled_bar` states."""


def pulled_bar(mesh: Mesh, loads=LOADS, withBCs: bool = False) -> Simulations.Elastic:
    """Isotropic bar (E = 210000, v = 0.3, plane stress) under uniaxial σxx = `load`, its exact displacement injected and saved once per load; `withBCs` also declares the clamp and pull, never solved."""
    material = Models.Elastic.Isotropic(mesh.dim)
    simu = Simulations.Elastic(mesh, material)
    length = mesh.coord[:, 0].max()
    nodesClamped = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodesPulled = mesh.nodes_conditions(lambda x, y, z: x == length)
    for load in loads:
        if withBCs:
            simu.Bc_Init()
            simu.add_dirichlet(nodesClamped, [0] * mesh.dim, simu.Get_unknowns())
            simu.add_surfLoad(nodesPulled, [load], ["x"])
        ud = load / material.E * length
        u = _reference.bar_displacement(mesh.coord, length, ud, material.v, mesh.dim)
        simu._Set_dofsValues(simu.problemType, u.ravel())
        simu.Save_Iter()
    return simu


def laplacian_form() -> BiLinearForm:
    """∫ ∇u · ∇v."""

    @BiLinearForm
    def laplacian(u: Field, v: Field):
        return u.grad.dot(v.grad)

    return laplacian


def laplacian(mesh: Mesh, dof_n: int = 1) -> Models.WeakForms:
    """`laplacian_form` on a `dof_n` field of the mesh's main group."""
    return Models.WeakForms(Field(mesh.group_elem, dof_n), laplacian_form())


def measure(mesh: Mesh) -> float:
    """Area in 2D, volume in 3D."""
    return mesh.area if mesh.dim == 2 else mesh.volume


def he_at1_model() -> Models.PhaseField:
    """2D He split, AT1, Gc = 1, l0 = 0.01."""
    return Models.PhaseField(
        Models.Elastic.Isotropic(2),
        "He",
        "AT1",
        1,
        0.01,
    )


def coupled_phasefield(
    *damageTerms: Simulations.Term, mesh: Mesh | None = None
) -> Simulations.PhaseField:
    """PhaseField whose damage equation also integrates `damageTerms`: two fields of different dof_n, so a block between them is rectangular."""

    class Coupled(Simulations.PhaseField):
        def Get_terms(self, x, problemType=None):
            terms = super().Get_terms(x, problemType)
            if problemType == self.D:
                terms = terms + list(damageTerms)
            return terms

    if mesh is None:
        domain = Domain((0, 0), (1, 1), 0.5)
        mesh = domain.mesh_2d([], ElemType.TRI3)
    return Coupled(mesh, he_at1_model())


def coupling(groupElem, *fieldGroups) -> np.ndarray:
    """A (damage, elastic) block on an isoparametric 2D group: nPe rows, 2·nPe columns, each entry distinct."""
    Ne, nPe = groupElem.num_elements, groupElem.num_nodes_per_element
    return np.arange(Ne * nPe * 2 * nPe, dtype=float).reshape(Ne, nPe, 2 * nPe)


PRESSURE = Simulations.IncompressibleHyperElastic.P


def incompressible(
    mesh: Mesh, K: float = 1.0
) -> Simulations.IncompressibleHyperElastic:
    """NeoHookean (`K` = μ/2) u/p simulation of `mesh`."""
    material = Models.HyperElastic.NeoHookean(mesh.dim, K)
    return Simulations.IncompressibleHyperElastic(mesh, material)


def incompressible_square(
    elemType: ElemType = ElemType.QUAD9,
) -> Simulations.IncompressibleHyperElastic:
    """`incompressible` on a 2 × 2 organised unit square."""
    return incompressible(element_mesh(2, elemType, layers=2))


def stretch_square(simu: Simulations._Simu, stretch: float) -> None:
    """Rollers on the left and bottom, the right side pulled to x = `stretch`, the top free."""
    mesh = simu.mesh
    nodesLeft = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodesBottom = mesh.nodes_conditions(lambda x, y, z: y == 0)
    nodesRight = mesh.nodes_conditions(lambda x, y, z: x == 1)
    simu.add_dirichlet(nodesLeft, [0], ["x"])
    simu.add_dirichlet(nodesBottom, [0], ["y"])
    simu.add_dirichlet(nodesRight, [stretch - 1], ["x"])


def inject_uneven_stretch(simu: Simulations._Simu, amplitude: float) -> None:
    """Injects ux = `amplitude`·x(1 + yz) on the space of the 3D `simu`: a state no solve gave."""
    space = simu.mesh._get_function_space(simu.problemType)
    x, y, z = space.get_mesh().coord.T
    u = np.zeros((x.size, 3))
    u[:, 0] = amplitude * x * (1 + y * z)
    simu._Set_dofsValues(simu.problemType, u.ravel())


def dofs_of_iso(simu: Simulations._Simu, iso: Simulations._Simu) -> np.ndarray:
    """DOFs of `iso` at the points of `simu`'s space, in `simu`'s order."""
    coord = simu.mesh._get_function_space(simu.problemType).get_mesh().coord
    return node_dofs(nearest_rows(coord, iso.mesh.coord), simu.Get_dof_n())


def moved_on(simu: Simulations._Simu) -> Simulations._Simu:
    """`simu` past its last saved iteration: twice its u, v = 2u, a = 3u, unsaved."""
    u = 2 * simu._Get_u_n(simu.problemType)
    simu._Set_dofsValues(simu.problemType, u, 2 * u, 3 * u)
    return simu


def live_state(simu: Simulations._Simu) -> dict[tuple, np.ndarray]:
    """u, v, a of every problem and every result, at nodes and elements."""
    state = {
        (problemType, role): np.copy(get(problemType))
        for problemType in simu.problemTypes
        for role, get in (
            ("u", simu._Get_u_n),
            ("v", simu._Get_v_n),
            ("a", simu._Get_a_n),
        )
    }
    state.update(every_result(simu))
    return state


def every_result(simu: Simulations._Simu) -> dict[tuple[str, bool], np.ndarray]:
    """Every available result, at nodes and elements."""
    return {
        (result, nodeValues): np.asarray(simu.Result(result, nodeValues))
        for result in simu.Results_Available()
        for nodeValues in (True, False)
    }


def assert_same_state(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert np.array_equal(actual[key], value, equal_nan=True), key
