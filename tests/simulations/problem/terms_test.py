# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Each guard catches a failure that is otherwise silent: an unknown slot letter would surface deep inside the integration, a ``tag`` on an operator that takes no ``elements`` would assemble the whole group, and a slot count that does not match what the operator returns would drop an array or fabricate one."""

import functools
from dataclasses import dataclass

import numpy as np
import pytest
from scipy import sparse

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import operators
from easyfea.geoms import Circle, Domain
from easyfea.simulations import integrate_terms, ProblemType, Term, UnknownValues

from .._fields import bar_mesh
from .._simus import PRESSURE, coupled_phasefield, coupling, incompressible_square

U = simulations.PhaseField.U
D = simulations.PhaseField.D


def stand_in_operator(group_elem, elements=None):
    """Stand-in operator with the shape the integration calls."""
    return None


def operator_without_elements(group_elem):
    """Stand-in operator that cannot be restricted to a subset of its group."""
    return None


def one_array(group_elem):
    """A matrix, as a single-slot operator returns it (dpn = 1, as in Thermal)."""
    return np.zeros(
        (
            group_elem.num_elements,
            group_elem.num_nodes_per_element,
            group_elem.num_nodes_per_element,
        )
    )


def one_vector(group_elem):
    """A load vector, as an F/R slot expects it."""
    return np.zeros((group_elem.num_elements, group_elem.num_nodes_per_element))


def two_arrays(group_elem):
    """A matrix and a vector, as a two-slot operator returns them."""
    return one_array(group_elem), one_vector(group_elem)


def make_simu() -> simulations.Thermal:
    domain = Domain((0, 0), (1, 1))
    mesh = domain.create_mesh_2d()
    return simulations.Thermal(mesh, models.Thermal(1, 1))


def integrate(slots: str, fn) -> list:
    return integrate_terms(make_simu(), [Term(slots, fn)])


def contribution_array(list_contribution: list, slot: str, block=None) -> np.ndarray:
    """The one array of `list_contribution` in `slot` (and `block`)."""
    (array,) = [
        contribution.array
        for contribution in list_contribution
        if contribution.slot == slot and block in (None, contribution.block)
    ]
    return array


def _inclusion_mesh() -> Mesh:
    """Rectangle tagged S0 around a filled circle tagged S1."""
    domain = Domain((0, 0), (2, 1), 0.25)
    circle = Circle((1, 0.5), 0.4, 0.1, is_filled=True)
    return domain.create_mesh_2d([circle], ElemType.TRI3)


# ----------------------------------------------
# Term
# ----------------------------------------------


def test_term_rejects_unknown_slot_letters(subtests):
    for slots in ("KG", "k", "", "KRX"):
        with subtests.test(slots=slots):
            with pytest.raises(ValueError, match="KCMFR"):
                Term(slots, stand_in_operator)


def test_term_rejects_a_tag_the_operator_cannot_honour():
    with pytest.raises(ValueError, match="elements"):
        Term("K", operator_without_elements, tag="epi")


def test_term_rejects_a_tag_on_an_operator_integrating_its_whole_group():
    with pytest.raises(ValueError, match="elements"):
        Term("K", operators.bilinear.grad_u_a_grad_v, tag="epi")


def test_term_rejects_a_dim_contradicting_its_group():
    group_elem = _inclusion_mesh().group_elem
    with pytest.raises(ValueError, match="contradicts"):
        Term("K", stand_in_operator, dim=1, group_elem=group_elem)


def test_term_repr_names_the_operator_its_tag_and_its_group():
    group_elem = _inclusion_mesh().group_elem

    term = Term("KF", stand_in_operator, tag="S1", group_elem=group_elem)

    assert repr(term) == "Term('KF', stand_in_operator, tag='S1', group_elem=TRI3)"


def test_term_rejects_a_constant_bound_method():
    simu = make_simu()
    with pytest.raises(TypeError, match="bound method"):
        Term("K", simu.get_unknowns, constant=True)


def test_term_rejects_a_constant_operator_it_cannot_key(subtests):
    @dataclass
    class Unhashable:
        def __call__(self, group_elem):
            return None

    def nested(group_elem):
        return None

    operators = {
        "lambda": lambda group_elem: None,
        "nested": nested,
        "partial": functools.partial(stand_in_operator, elements=None),
        "unhashable": Unhashable(),
    }
    for name, operator in operators.items():
        with subtests.test(operator=name):
            with pytest.raises(TypeError, match="constant=True"):
                Term("K", operator, constant=True)


def test_term_rejects_a_constant_argument_it_cannot_compare(subtests):
    @dataclass
    class Holder:
        array: np.ndarray

    refused = (
        [1.0],
        {"k": 1.0},
        object(),
        Holder,
        Holder(np.ones(2)),
        np.array([object()]),
        sparse.eye(2),
        (object(),),
    )
    for value in refused:
        with subtests.test(value=type(value).__name__):
            with pytest.raises(TypeError, match="constant=True"):
                Term("K", stand_in_operator, constant=True, value=value)


def test_term_accepts_a_constant_argument_of_data_only(subtests):
    accepted = (
        None,
        "S1",
        1,
        1.0,
        np.float64(1.0),
        ElemType.TRI3,
        np.ones((2, 2)),
        ("a", 1, None),
    )
    for value in accepted:
        with subtests.test(value=type(value).__name__):
            Term("K", stand_in_operator, constant=True, value=value)


def test_term_slots_are_the_declared_letters():
    for slots in ("K", "C", "M", "F", "KR", "KRC", "KF"):
        assert Term(slots, stand_in_operator).slots == tuple(slots)


def test_term_constant_is_the_declared_flag():
    for constant in (False, True):
        assert Term("K", stand_in_operator, constant=constant).constant is constant


def test_term_scale_is_one_until_scaled():
    term = Term("K", stand_in_operator)

    assert term.scale == 1.0
    assert term.with_scale(2.0).with_scale(3.0).scale == 6.0


def test_term_scaled_routes_a_copy_to_other_slots():
    term = Term("K", stand_in_operator)

    damping = term.with_scale(0.5, "C")

    assert damping.slots == ("C",)
    assert term.slots == ("K",) and term.scale == 1.0


def test_term__get_problem_types_groups_restricts_to_the_term_group_and_tag():
    simu = simulations.Thermal(_inclusion_mesh(), models.Thermal(1, 1))
    mesh = simu.mesh
    group_elem = mesh.group_elem

    def groups(term: Term) -> list:
        return [group for (group,) in term._get_problem_types_groups(simu, ())]

    assert groups(Term("K", stand_in_operator)) == [group_elem]
    assert groups(Term("K", stand_in_operator, dim=1)) == mesh.get_list_group_elem(1)
    assert groups(Term("K", stand_in_operator, tag="S1")) == [group_elem]
    assert groups(Term("K", stand_in_operator, tag="missing")) == []


def test_term__get_problem_types_groups_rejects_a_group_of_another_mesh():
    group_elem = _inclusion_mesh().group_elem
    term = Term("K", stand_in_operator, group_elem=group_elem)
    simu = simulations.Thermal(_inclusion_mesh(), models.Thermal(1, 1))

    with pytest.raises(ValueError, match="not a group"):
        term._get_problem_types_groups(simu, ())


def test_term__get_problem_types_groups_follows_each_group_with_those_of_its_problem_types():
    simu = incompressible_square()
    group_elem = simu.mesh.group_elem

    [(group, p_group)] = Term("K", stand_in_operator)._get_problem_types_groups(
        simu, (PRESSURE,)
    )
    assert group is group_elem and p_group.elem_type == ElemType.QUAD4

    [(group, p_group)] = Term("K", stand_in_operator, dim=1)._get_problem_types_groups(
        simu, (PRESSURE,)
    )
    assert group.elem_type == ElemType.SEG3 and p_group.elem_type == ElemType.SEG2

    assert Term("K", stand_in_operator)._get_problem_types_groups(simu, ()) == [
        (group_elem,)
    ]
    assert (
        Term("K", stand_in_operator, tag="missing")._get_problem_types_groups(
            simu, (PRESSURE,)
        )
        == []
    )


def test_term__get_problem_type_blocks_resolves_a_free_slot_to_the_integrated_problem():
    assert Term("KR", two_arrays)._get_problem_type_blocks(U) == ((U, U), (U, U))

    term = Term("KR", two_arrays, problem_types=((U, D), None))
    assert term._get_problem_type_blocks(D) == ((U, D), (D, D))

    term = Term("R", one_vector, problem_types=(D,))
    assert term._get_problem_type_blocks(U) == ((D, D),)


def test_term__evaluate_passes_its_kwargs_and_elements_only_when_tagged():
    group_elem = _inclusion_mesh().group_elem
    u = np.arange(group_elem.num_nodes, dtype=float)

    def echo(group_elem, u=None, elements=None, coef=1.0):
        return u, elements, coef

    bare = Term("K", echo)._evaluate(group_elem, [group_elem])
    untagged = Term("K", echo, u=u, coef=2.0)._evaluate(group_elem, [group_elem])
    tagged = Term("K", echo, tag="S1", u=u)._evaluate(group_elem, [group_elem])

    assert bare == (None, None, 1.0)
    assert untagged[0] is u and untagged[1] is None and untagged[2] == 2.0
    assert tagged[0] is u
    assert np.array_equal(tagged[1], group_elem.get_elements_tag("S1"))


class Counted:
    """`operators.bilinear.uv`, counting its calls: an object, not a bound method, so a constant term accepts it."""

    def __init__(self):
        self.calls = 0

    def __call__(self, group_elem, coef=1.0, elements=None):
        self.calls += 1
        return operators.bilinear.uv(group_elem, coef=coef, elements=elements)


class Recorded:
    """An operator recording the `value` of each call: an object, so a constant term accepts it."""

    def __init__(self):
        self.calls = []

    def __call__(self, group_elem, value):
        self.calls.append(value)


class Mutating(Recorded):
    """`Recorded`, writing into its argument as it reads it."""

    def __call__(self, group_elem, value):
        super().__call__(group_elem, value)
        value[0] += 1.0


def test_term__cached_integrates_once_while_the_arguments_are_unchanged():
    simu = make_simu()
    group_elem = simu.mesh.group_elem
    operator = Counted()

    first = Term("K", operator, coef=1.0, constant=True)._get_cached(
        simu, group_elem, [group_elem]
    )
    again = Term("K", operator, coef=1.0, constant=True)._get_cached(
        simu, group_elem, [group_elem]
    )
    changed = Term("K", operator, coef=2.0, constant=True)._get_cached(
        simu, group_elem, [group_elem]
    )

    assert again is first
    assert operator.calls == 2
    assert np.allclose(changed, 2 * first)


def test_term__cached_keeps_terms_of_other_slots_apart():
    simu = make_simu()
    group_elem = simu.mesh.group_elem
    operator = Counted()
    stiffness = Term("K", operator, coef=1.0, constant=True)
    damping = Term("C", operator, coef=2.0, constant=True)

    for _ in range(2):
        stiffness._get_cached(simu, group_elem, [group_elem])
        damping._get_cached(simu, group_elem, [group_elem])

    assert operator.calls == 2


def test_term__cached_compares_arguments_by_type_and_value(subtests):
    pairs = (
        (1, True),
        (("a", 1), ("a", "1")),
        (np.ones(2), np.ones(2, dtype=int)),
    )
    for first, second in pairs:
        with subtests.test(first=first, second=second):
            simu = make_simu()
            group_elem = simu.mesh.group_elem
            operator = Recorded()

            Term("K", operator, value=first, constant=True)._get_cached(
                simu, group_elem, [group_elem]
            )
            Term("K", operator, value=second, constant=True)._get_cached(
                simu, group_elem, [group_elem]
            )

            assert len(operator.calls) == 2


def test_term__cached_hits_on_an_argument_holding_nan(subtests):
    for value in (np.array([1.0, np.nan]), float("nan"), (np.nan, 1.0)):
        with subtests.test(value=value):
            simu = make_simu()
            group_elem = simu.mesh.group_elem
            operator = Recorded()

            for _ in range(2):
                Term("K", operator, value=value, constant=True)._get_cached(
                    simu, group_elem, [group_elem]
                )

            assert len(operator.calls) == 1


def test_term__cached_saves_the_arguments_before_the_call():
    simu = make_simu()
    group_elem = simu.mesh.group_elem
    operator = Mutating()

    value = np.zeros(1)
    for _ in range(2):
        Term("K", operator, value=value, constant=True)._get_cached(
            simu, group_elem, [group_elem]
        )

    assert len(operator.calls) == 2


# ----------------------------------------------
# integrate_terms
# ----------------------------------------------


def test_integrate_terms_rejects_more_slots_than_arrays():
    with pytest.raises(ValueError, match="2 slot"):
        integrate("KC", one_array)


def test_integrate_terms_rejects_fewer_slots_than_arrays():
    with pytest.raises(ValueError, match="1 slot"):
        integrate("K", two_arrays)


def test_integrate_terms_accepts_one_slot_per_array():
    assert integrate("K", one_array)
    assert integrate("KF", two_arrays)


def test_integrate_terms_rejects_a_matrix_in_a_vector_slot():
    with pytest.raises(ValueError, match="takes a vector"):
        integrate("R", one_array)


def test_integrate_terms_rejects_a_vector_in_a_matrix_slot():
    with pytest.raises(ValueError, match="takes a matrix"):
        integrate("K", one_vector)


def test_integrate_terms_rejects_the_reversed_order():
    # "RK" instead of "KR": both letters are valid, only the order is wrong
    with pytest.raises(ValueError, match="positional"):
        integrate("RK", two_arrays)


def test_integrate_terms_sums_tagged_masses_to_the_whole_one():
    mesh = _inclusion_mesh()
    simu = simulations.Thermal(mesh, models.Thermal(1, 1))

    def mass(*tags: str) -> float:
        terms = [Term("M", operators.bilinear.uv, tag=tag) for tag in tags]
        list_contribution = integrate_terms(simu, terms)
        return sum(
            contribution.array.sum()
            for contribution in list_contribution
            if contribution.slot == "M"
        )

    assert np.isclose(mass("S0", "S1"), mass(None))
    assert np.isclose(mass(None), mesh.area)


def test_integrate_terms_keeps_each_array_unsummed_by_reference():
    simu = make_simu()
    arrays = {}

    def force(group_elem):
        arrays["K"], arrays["R"] = one_array(group_elem), one_vector(group_elem) + 1
        return arrays["K"], arrays["R"]

    pt = simu.problem_type
    list_contribution = integrate_terms(simu, [Term("KR", force)])

    assert [
        (contribution.slot, contribution.block, contribution.group)
        for contribution in list_contribution
    ] == [
        ("K", (pt, pt), simu.mesh.group_elem),
        ("R", (pt, pt), simu.mesh.group_elem),
    ]
    assert all(
        contribution.array is arrays[contribution.slot]
        for contribution in list_contribution
    )
    assert all(
        contribution.coef == simu.thickness for contribution in list_contribution
    )


def test_integrate_terms_keeps_the_cached_array_of_a_constant_term():
    simu = make_simu()
    term = Term("M", operators.bilinear.uv, constant=True)

    first, again = (
        contribution_array(integrate_terms(simu, [term]), "M") for _ in range(2)
    )

    assert again is first


def test_integrate_terms_hands_operators_the_group_of_the_field_space():
    domain = Domain((0, 0), (1, 1))
    mesh = domain.create_mesh_2d([], ElemType.TRI3)
    mesh_p2 = mesh._with_function_space(simulations.Thermal.problem_type, 2)
    simu = simulations.Thermal(mesh_p2, models.Thermal(1, 1))
    group_elem = mesh_p2.group_elem

    K_e = contribution_array(integrate_terms(simu, [Term("K", one_array)]), "K")

    assert K_e.shape == (group_elem.num_elements, 6, 6)


# ----------------------------------------------
# Blocks
# ----------------------------------------------


def test_term_rejects_problem_types_not_one_per_slot():
    with pytest.raises(ValueError, match="one per slot"):
        Term("KR", stand_in_operator, problem_types=((D, U),))


def test_term_rejects_a_pair_on_a_vector_slot():
    with pytest.raises(ValueError, match="takes a vector"):
        Term("R", stand_in_operator, problem_types=((D, U),))


def test_integrate_terms_keys_a_diagonal_contribution_by_its_problem_type():
    simu = make_simu()
    pt = simu.problem_type

    list_contribution = integrate_terms(simu, [Term("K", one_array)])

    assert [contribution.block for contribution in list_contribution] == [(pt, pt)]


def test_integrate_terms_routes_each_array_to_its_block():
    simu = coupled_phasefield()
    group_elem = simu.mesh.group_elem

    def spanning(group_elem, u_group):
        return one_array(group_elem), one_vector(group_elem) + 1, coupling(group_elem)

    term = Term("KRK", spanning, problem_types=((D, D), D, (D, U)))
    list_contribution = integrate_terms(simu, [term], D)

    assert [
        (contribution.slot, contribution.block) for contribution in list_contribution
    ] == [
        ("K", (D, D)),
        ("R", (D, D)),
        ("K", (D, U)),
    ]
    assert all(contribution.group is group_elem for contribution in list_contribution)
    assert np.all(contribution_array(list_contribution, "K", (D, D)) == 0.0)
    assert np.all(contribution_array(list_contribution, "R") == 1.0)
    assert np.array_equal(
        contribution_array(list_contribution, "K", (D, U)), coupling(group_elem)
    )


def test_integrate_terms_places_a_term_in_the_rows_it_declares():
    simu = coupled_phasefield()
    term = Term("K", coupling, problem_types=((D, U),))
    group_elem = simu.mesh.group_elem

    list_contribution = integrate_terms(simu, [term], U)

    assert np.array_equal(
        contribution_array(list_contribution, "K", (D, U)), coupling(group_elem)
    )
    assert {contribution.block[0] for contribution in list_contribution} == {D}


def test_integrate_terms_rejects_a_swapped_block():
    simu = coupled_phasefield()

    def swapped(group_elem, u_group):
        return np.swapaxes(coupling(group_elem), 1, 2)

    with pytest.raises(ValueError, match="rows"):
        integrate_terms(simu, [Term("K", swapped, problem_types=((D, U),))], D)


def test_integrate_terms_hands_a_spanning_term_one_group_per_field():
    domain = Domain((0, 0), (1, 1), 0.5)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)
    mesh_p2 = mesh._with_function_space(D, 2)
    simu = coupled_phasefield(mesh=mesh_p2)
    seen = {}

    def spy(d_group, u_group):
        seen["groups"] = d_group, u_group
        # P2 damage rows, P1 displacement columns
        return np.zeros((d_group.num_elements, 6, 6))

    integrate_terms(simu, [Term("K", spy, problem_types=((D, U),))], D)

    assert seen["groups"][0] is mesh_p2._get_function_space(D).get_list_group_elem()[0]
    assert seen["groups"][1] is mesh_p2.group_elem


def test_term_scaled_keeps_its_blocks():
    simu = coupled_phasefield()
    group_elem = simu.mesh.group_elem
    term = Term("K", coupling, problem_types=((D, U),)).with_scale(2.0)

    (c,) = integrate_terms(simu, [term], D)

    assert c.coef == 2.0 * simu.thickness
    assert np.array_equal(c.array, coupling(group_elem))


# ----------------------------------------------
# A simulation extended by its terms
# ----------------------------------------------


class Heated(simulations.Thermal):
    """Thermal extended by subclassing: a uniform heat source that changes between solves."""

    def __init__(self):
        domain = Domain((0, 0), (1, 1))
        mesh = domain.create_mesh_2d()
        super().__init__(mesh, models.Thermal(1, 1))
        self.source = 1.0

    @property
    def source(self) -> float:
        return self._source

    @source.setter
    def source(self, value: float) -> None:
        self._source = value
        self.request_update()

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return super().get_terms(x, problem_type) + [
            Term("F", operators.linear.v, f=self.source)
        ]

    def solve_held_at_zero(self) -> np.ndarray:
        """Solves with the temperature fixed to 0 on the edge x = 0."""
        self.reset_bc()
        nodes_x0 = self.mesh.get_nodes_where(lambda x, y, z: x == 0)
        self.add_dirichlet(nodes_x0, [0], ["t"])
        return self.solve().copy()


class Stiffened(Heated):
    """`Heated` plus a constant `K` term integrated by a `Counted` operator."""

    def __init__(self):
        self.operator = Counted()
        super().__init__()
        self.stiffness = 1.0

    @property
    def stiffness(self) -> float:
        return self._stiffness

    @stiffness.setter
    def stiffness(self, value: float) -> None:
        self._stiffness = value
        self.request_update()

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return super().get_terms(x, problem_type) + [
            Term("K", self.operator, coef=self.stiffness, constant=True)
        ]


class Sprung(Heated):
    """`Heated` plus one constant term scaled into `K` by `alpha` and into `C` by `beta`, as a Robin spring."""

    def __init__(self):
        self.operator = Counted()
        self.alpha = 2.0
        self.beta = 3.0
        super().__init__()

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        spring = Term("K", self.operator, constant=True)
        return super().get_terms(x, problem_type) + [
            spring.with_scale(self.alpha),
            spring.with_scale(self.beta, "C"),
        ]


def _uv() -> np.ndarray:
    """One unit of the `Counted` term, assembled: `Stiffened`'s stiffness over conduction alone."""
    return (Stiffened().assemble()[0] - Heated().assemble()[0]).toarray()


def test_term_reads_its_arguments_at_every_assembly():
    simu = Heated()
    once = simu.solve_held_at_zero()

    simu.source = 2.0
    twice = simu.solve_held_at_zero()

    # linear in the source: doubling it doubles the temperature
    assert np.abs(once).max() > 0
    np.testing.assert_allclose(twice, 2 * once, rtol=1e-12)


def test_term_constant_integrates_once_while_its_arguments_are_unchanged():
    simu = Stiffened()
    for source in (1.0, 2.0, 3.0):
        simu.source = source  # re-assembles every solve; only the cache spares K
        simu.solve_held_at_zero()

    assert simu.operator.calls == 1


def test_term_constant_integrates_again_when_an_argument_changes():
    simu = Stiffened()
    K_once = simu.assemble()[0]

    simu.stiffness = 2.0
    K_twice = simu.assemble()[0]

    assert simu.operator.calls == 2
    np.testing.assert_allclose((K_twice - K_once).toarray(), _uv(), atol=1e-14)


def test_term_scaled_copies_of_a_constant_term_share_one_integration():
    simu = Sprung()
    K, C = simu.assemble()[:2]

    assert simu.operator.calls == 1
    K_conduction, C_capacity = Heated().assemble()[:2]
    np.testing.assert_allclose((K - K_conduction).toarray(), 2.0 * _uv(), atol=1e-14)
    np.testing.assert_allclose((C - C_capacity).toarray(), 3.0 * _uv(), atol=1e-14)


def test_term_scale_reaches_the_matrix_without_integrating_again():
    simu = Sprung()
    simu.assemble()

    simu.alpha = 5.0
    simu.request_update()
    K = simu.assemble()[0]

    assert simu.operator.calls == 1
    K_conduction = Heated().assemble()[0]
    np.testing.assert_allclose((K - K_conduction).toarray(), 5.0 * _uv(), atol=1e-14)


class MixedElastic(simulations.Elastic):
    """Elastic with one model per element group, one stiffness term each."""

    def __init__(self, mesh, materials):
        super().__init__(mesh, next(iter(materials.values())))
        self.materials = materials

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return [
            Term(
                "K",
                operators.bilinear.linearized_elasticity,
                group_elem=group_elem,
                C=material.C,
                constant=True,
            )
            for group_elem, material in self.materials.items()
        ]


def _material(E: float = 210000.0) -> models.elastic.Isotropic:
    return models.elastic.Isotropic(2, E=E, v=0.3, plane_stress=True)


def _k(simu) -> np.ndarray:
    return simu.assemble()[0].toarray()


def test_term_group_elem_terms_with_one_model_equal_one_term():
    mesh = bar_mesh("QUAD4+TRI3")
    assert len(mesh.get_list_group_elem(2)) == 2
    materials = {group_elem: _material() for group_elem in mesh.get_list_group_elem(2)}

    K_groups = _k(MixedElastic(mesh, materials))
    K_whole = _k(simulations.Elastic(mesh, _material()))

    np.testing.assert_allclose(K_groups, K_whole, rtol=1e-12, atol=1e-9)


def test_term_group_elem_gives_each_group_its_own_model():
    mesh = bar_mesh("QUAD4+TRI3")
    assert len(mesh.get_list_group_elem(2)) == 2
    quad, tri = mesh.get_list_group_elem(2)
    K = _k(MixedElastic(mesh, {quad: _material(), tri: _material(2e5)}))

    # linear in E: the TRI3 part alone is what changes with its modulus
    K_tri = _k(MixedElastic(mesh, {tri: _material(1.0)}))
    K_quad = _k(MixedElastic(mesh, {quad: _material()}))
    np.testing.assert_allclose(K, K_quad + 2e5 * K_tri, rtol=1e-10, atol=1e-6)
