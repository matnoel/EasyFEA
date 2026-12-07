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

from EasyFEA import ElemType, Mesh, models, simulations
from EasyFEA.fem import operators
from EasyFEA.geoms import Circle, Domain
from EasyFEA.simulations import integrate_terms, ProblemType, Term, UnknownValues

from .._fields import bar_mesh
from .._simus import PRESSURE, coupled_phasefield, coupling, incompressible_square

U = simulations.PhaseField.U
D = simulations.PhaseField.D


def Operator(groupElem, elements=None):
    """Stand-in operator with the shape the integration calls."""
    return None


def Operator_without_elements(groupElem):
    """Stand-in operator that cannot be restricted to a subset of its group."""
    return None


def One_array(groupElem):
    """A matrix, as a single-slot operator returns it (Ndpn = 1, as in Thermal)."""
    return np.zeros(
        (
            groupElem.num_elements,
            groupElem.num_nodes_per_element,
            groupElem.num_nodes_per_element,
        )
    )


def One_vector(groupElem):
    """A load vector, as an F/R slot expects it."""
    return np.zeros((groupElem.num_elements, groupElem.num_nodes_per_element))


def Two_arrays(groupElem):
    """A matrix and a vector, as a two-slot operator returns them."""
    return One_array(groupElem), One_vector(groupElem)


def Simu() -> simulations.Thermal:
    domain = Domain((0, 0), (1, 1))
    mesh = domain.mesh_2d()
    return simulations.Thermal(mesh, models.Thermal(1, 1))


def Integrate(slots: str, fn) -> list:
    return integrate_terms(Simu(), [Term(slots, fn)])


def Array(list_contribution: list, slot: str, block=None) -> np.ndarray:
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
    return domain.mesh_2d([circle], ElemType.TRI3)


# ----------------------------------------------
# Term
# ----------------------------------------------


def test_Term_rejects_unknown_slot_letters(subtests):
    for slots in ("KG", "k", "", "KRX"):
        with subtests.test(slots=slots):
            with pytest.raises(ValueError, match="KCMFR"):
                Term(slots, Operator)


def test_Term_rejects_a_tag_the_operator_cannot_honour():
    with pytest.raises(ValueError, match="elements"):
        Term("K", Operator_without_elements, tag="epi")


def test_Term_rejects_a_tag_on_an_operator_integrating_its_whole_group():
    with pytest.raises(ValueError, match="elements"):
        Term("K", operators.bilinear.grad_u_a_grad_v, tag="epi")


def test_Term_rejects_a_dim_contradicting_its_group():
    groupElem = _inclusion_mesh().group_elem
    with pytest.raises(ValueError, match="contradicts"):
        Term("K", Operator, dim=1, group_elem=groupElem)


def test_Term_repr_names_the_operator_its_tag_and_its_group():
    groupElem = _inclusion_mesh().group_elem

    term = Term("KF", Operator, tag="S1", group_elem=groupElem)

    assert repr(term) == "Term('KF', Operator, tag='S1', group_elem=TRI3)"


def test_Term_rejects_a_constant_bound_method():
    simu = Simu()
    with pytest.raises(TypeError, match="bound method"):
        Term("K", simu.get_unknowns, constant=True)


def test_Term_rejects_a_constant_operator_it_cannot_key(subtests):
    @dataclass
    class Unhashable:
        def __call__(self, groupElem):
            return None

    def nested(groupElem):
        return None

    operators = {
        "lambda": lambda groupElem: None,
        "nested": nested,
        "partial": functools.partial(Operator, elements=None),
        "unhashable": Unhashable(),
    }
    for name, operator in operators.items():
        with subtests.test(operator=name):
            with pytest.raises(TypeError, match="constant=True"):
                Term("K", operator, constant=True)


def test_Term_rejects_a_constant_argument_it_cannot_compare(subtests):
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
                Term("K", Operator, constant=True, value=value)


def test_Term_accepts_a_constant_argument_of_data_only(subtests):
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
            Term("K", Operator, constant=True, value=value)


def test_Term_slots_are_the_declared_letters():
    for slots in ("K", "C", "M", "F", "KR", "KRC", "KF"):
        assert Term(slots, Operator).slots == tuple(slots)


def test_Term_constant_is_the_declared_flag():
    for constant in (False, True):
        assert Term("K", Operator, constant=constant).constant is constant


def test_Term_scale_is_one_until_scaled():
    term = Term("K", Operator)

    assert term.scale == 1.0
    assert term.scaled(2.0).scaled(3.0).scale == 6.0


def test_Term_scaled_routes_a_copy_to_other_slots():
    term = Term("K", Operator)

    damping = term.scaled(0.5, "C")

    assert damping.slots == ("C",)
    assert term.slots == ("K",) and term.scale == 1.0


def test_Term__get_problem_types_groups_restricts_to_the_term_group_and_tag():
    simu = simulations.Thermal(_inclusion_mesh(), models.Thermal(1, 1))
    mesh = simu.mesh
    groupElem = mesh.group_elem

    def Groups(term: Term) -> list:
        return [group for (group,) in term._get_problem_types_groups(simu, ())]

    assert Groups(Term("K", Operator)) == [groupElem]
    assert Groups(Term("K", Operator, dim=1)) == mesh.get_list_group_elem(1)
    assert Groups(Term("K", Operator, tag="S1")) == [groupElem]
    assert Groups(Term("K", Operator, tag="missing")) == []


def test_Term__get_problem_types_groups_rejects_a_group_of_another_mesh():
    groupElem = _inclusion_mesh().group_elem
    term = Term("K", Operator, group_elem=groupElem)
    simu = simulations.Thermal(_inclusion_mesh(), models.Thermal(1, 1))

    with pytest.raises(ValueError, match="not a group"):
        term._get_problem_types_groups(simu, ())


def test_Term__get_problem_types_groups_follows_each_group_with_those_of_its_problem_types():
    simu = incompressible_square()
    groupElem = simu.mesh.group_elem

    [(group, pGroup)] = Term("K", Operator)._get_problem_types_groups(simu, (PRESSURE,))
    assert group is groupElem and pGroup.elem_type == ElemType.QUAD4

    [(group, pGroup)] = Term("K", Operator, dim=1)._get_problem_types_groups(
        simu, (PRESSURE,)
    )
    assert group.elem_type == ElemType.SEG3 and pGroup.elem_type == ElemType.SEG2

    assert Term("K", Operator)._get_problem_types_groups(simu, ()) == [(groupElem,)]
    assert (
        Term("K", Operator, tag="missing")._get_problem_types_groups(simu, (PRESSURE,))
        == []
    )


def test_Term__get_problem_type_blocks_resolves_a_free_slot_to_the_integrated_problem():
    assert Term("KR", Two_arrays)._get_problem_type_blocks(U) == ((U, U), (U, U))

    term = Term("KR", Two_arrays, problem_types=((U, D), None))
    assert term._get_problem_type_blocks(D) == ((U, D), (D, D))

    term = Term("R", One_vector, problem_types=(D,))
    assert term._get_problem_type_blocks(U) == ((D, D),)


def test_Term__evaluate_passes_its_kwargs_and_elements_only_when_tagged():
    groupElem = _inclusion_mesh().group_elem
    u = np.arange(groupElem.num_nodes, dtype=float)

    def Echo(groupElem, u=None, elements=None, coef=1.0):
        return u, elements, coef

    bare = Term("K", Echo)._evaluate(groupElem, [groupElem])
    untagged = Term("K", Echo, u=u, coef=2.0)._evaluate(groupElem, [groupElem])
    tagged = Term("K", Echo, tag="S1", u=u)._evaluate(groupElem, [groupElem])

    assert bare == (None, None, 1.0)
    assert untagged[0] is u and untagged[1] is None and untagged[2] == 2.0
    assert tagged[0] is u
    assert np.array_equal(tagged[1], groupElem.get_elements_tag("S1"))


class Counted:
    """`operators.bilinear.uv`, counting its calls: an object, not a bound method, so a constant term accepts it."""

    def __init__(self):
        self.calls = 0

    def __call__(self, groupElem, coef=1.0, elements=None):
        self.calls += 1
        return operators.bilinear.uv(groupElem, coef=coef, elements=elements)


class Recorded:
    """An operator recording the `value` of each call: an object, so a constant term accepts it."""

    def __init__(self):
        self.calls = []

    def __call__(self, groupElem, value):
        self.calls.append(value)


class Mutating(Recorded):
    """`Recorded`, writing into its argument as it reads it."""

    def __call__(self, groupElem, value):
        super().__call__(groupElem, value)
        value[0] += 1.0


def test_Term__cached_integrates_once_while_the_arguments_are_unchanged():
    simu = Simu()
    groupElem = simu.mesh.group_elem
    operator = Counted()

    first = Term("K", operator, coef=1.0, constant=True)._cached(
        simu, groupElem, [groupElem]
    )
    again = Term("K", operator, coef=1.0, constant=True)._cached(
        simu, groupElem, [groupElem]
    )
    changed = Term("K", operator, coef=2.0, constant=True)._cached(
        simu, groupElem, [groupElem]
    )

    assert again is first
    assert operator.calls == 2
    assert np.allclose(changed, 2 * first)


def test_Term__cached_keeps_terms_of_other_slots_apart():
    simu = Simu()
    groupElem = simu.mesh.group_elem
    operator = Counted()
    stiffness = Term("K", operator, coef=1.0, constant=True)
    damping = Term("C", operator, coef=2.0, constant=True)

    for _ in range(2):
        stiffness._cached(simu, groupElem, [groupElem])
        damping._cached(simu, groupElem, [groupElem])

    assert operator.calls == 2


def test_Term__cached_compares_arguments_by_type_and_value(subtests):
    pairs = (
        (1, True),
        (("a", 1), ("a", "1")),
        (np.ones(2), np.ones(2, dtype=int)),
    )
    for first, second in pairs:
        with subtests.test(first=first, second=second):
            simu = Simu()
            groupElem = simu.mesh.group_elem
            operator = Recorded()

            Term("K", operator, value=first, constant=True)._cached(
                simu, groupElem, [groupElem]
            )
            Term("K", operator, value=second, constant=True)._cached(
                simu, groupElem, [groupElem]
            )

            assert len(operator.calls) == 2


def test_Term__cached_hits_on_an_argument_holding_nan(subtests):
    for value in (np.array([1.0, np.nan]), float("nan"), (np.nan, 1.0)):
        with subtests.test(value=value):
            simu = Simu()
            groupElem = simu.mesh.group_elem
            operator = Recorded()

            for _ in range(2):
                Term("K", operator, value=value, constant=True)._cached(
                    simu, groupElem, [groupElem]
                )

            assert len(operator.calls) == 1


def test_Term__cached_saves_the_arguments_before_the_call():
    simu = Simu()
    groupElem = simu.mesh.group_elem
    operator = Mutating()

    value = np.zeros(1)
    for _ in range(2):
        Term("K", operator, value=value, constant=True)._cached(
            simu, groupElem, [groupElem]
        )

    assert len(operator.calls) == 2


# ----------------------------------------------
# integrate_terms
# ----------------------------------------------


def test_integrate_terms_rejects_more_slots_than_arrays():
    with pytest.raises(ValueError, match="2 slot"):
        Integrate("KC", One_array)


def test_integrate_terms_rejects_fewer_slots_than_arrays():
    with pytest.raises(ValueError, match="1 slot"):
        Integrate("K", Two_arrays)


def test_integrate_terms_accepts_one_slot_per_array():
    assert Integrate("K", One_array)
    assert Integrate("KF", Two_arrays)


def test_integrate_terms_rejects_a_matrix_in_a_vector_slot():
    with pytest.raises(ValueError, match="takes a vector"):
        Integrate("R", One_array)


def test_integrate_terms_rejects_a_vector_in_a_matrix_slot():
    with pytest.raises(ValueError, match="takes a matrix"):
        Integrate("K", One_vector)


def test_integrate_terms_rejects_the_reversed_order():
    # "RK" instead of "KR": both letters are valid, only the order is wrong
    with pytest.raises(ValueError, match="positional"):
        Integrate("RK", Two_arrays)


def test_integrate_terms_sums_tagged_masses_to_the_whole_one():
    mesh = _inclusion_mesh()
    simu = simulations.Thermal(mesh, models.Thermal(1, 1))

    def Mass(*tags: str) -> float:
        terms = [Term("M", operators.bilinear.uv, tag=tag) for tag in tags]
        list_contribution = integrate_terms(simu, terms)
        return sum(
            contribution.array.sum()
            for contribution in list_contribution
            if contribution.slot == "M"
        )

    assert np.isclose(Mass("S0", "S1"), Mass(None))
    assert np.isclose(Mass(None), mesh.area)


def test_integrate_terms_keeps_each_array_unsummed_by_reference():
    simu = Simu()
    arrays = {}

    def Force(groupElem):
        arrays["K"], arrays["R"] = One_array(groupElem), One_vector(groupElem) + 1
        return arrays["K"], arrays["R"]

    pt = simu.problem_type
    list_contribution = integrate_terms(simu, [Term("KR", Force)])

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
    simu = Simu()
    term = Term("M", operators.bilinear.uv, constant=True)

    first, again = (Array(integrate_terms(simu, [term]), "M") for _ in range(2))

    assert again is first


def test_integrate_terms_hands_operators_the_group_of_the_field_space():
    domain = Domain((0, 0), (1, 1))
    mesh = domain.mesh_2d([], ElemType.TRI3)
    meshP2 = mesh._with_function_space(simulations.Thermal.problem_type, 2)
    simu = simulations.Thermal(meshP2, models.Thermal(1, 1))
    groupElem = meshP2.group_elem

    K_e = Array(integrate_terms(simu, [Term("K", One_array)]), "K")

    assert K_e.shape == (groupElem.num_elements, 6, 6)


# ----------------------------------------------
# Blocks
# ----------------------------------------------


def test_Term_rejects_problem_types_not_one_per_slot():
    with pytest.raises(ValueError, match="one per slot"):
        Term("KR", Operator, problem_types=((D, U),))


def test_Term_rejects_a_pair_on_a_vector_slot():
    with pytest.raises(ValueError, match="takes a vector"):
        Term("R", Operator, problem_types=((D, U),))


def test_integrate_terms_keys_a_diagonal_contribution_by_its_problem_type():
    simu = Simu()
    pt = simu.problem_type

    list_contribution = integrate_terms(simu, [Term("K", One_array)])

    assert [contribution.block for contribution in list_contribution] == [(pt, pt)]


def test_integrate_terms_routes_each_array_to_its_block():
    simu = coupled_phasefield()
    groupElem = simu.mesh.group_elem

    def Spanning(groupElem, uGroup):
        return One_array(groupElem), One_vector(groupElem) + 1, coupling(groupElem)

    term = Term("KRK", Spanning, problem_types=((D, D), D, (D, U)))
    list_contribution = integrate_terms(simu, [term], D)

    assert [
        (contribution.slot, contribution.block) for contribution in list_contribution
    ] == [
        ("K", (D, D)),
        ("R", (D, D)),
        ("K", (D, U)),
    ]
    assert all(contribution.group is groupElem for contribution in list_contribution)
    assert np.all(Array(list_contribution, "K", (D, D)) == 0.0)
    assert np.all(Array(list_contribution, "R") == 1.0)
    assert np.array_equal(Array(list_contribution, "K", (D, U)), coupling(groupElem))


def test_integrate_terms_places_a_term_in_the_rows_it_declares():
    simu = coupled_phasefield()
    term = Term("K", coupling, problem_types=((D, U),))
    groupElem = simu.mesh.group_elem

    list_contribution = integrate_terms(simu, [term], U)

    assert np.array_equal(Array(list_contribution, "K", (D, U)), coupling(groupElem))
    assert {contribution.block[0] for contribution in list_contribution} == {D}


def test_integrate_terms_rejects_a_swapped_block():
    simu = coupled_phasefield()

    def Swapped(groupElem, uGroup):
        return np.swapaxes(coupling(groupElem), 1, 2)

    with pytest.raises(ValueError, match="rows"):
        integrate_terms(simu, [Term("K", Swapped, problem_types=((D, U),))], D)


def test_integrate_terms_hands_a_spanning_term_one_group_per_field():
    domain = Domain((0, 0), (1, 1), 0.5)
    mesh = domain.mesh_2d([], ElemType.TRI3)
    meshP2 = mesh._with_function_space(D, 2)
    simu = coupled_phasefield(mesh=meshP2)
    seen = {}

    def Spy(dGroup, uGroup):
        seen["groups"] = dGroup, uGroup
        # P2 damage rows, P1 displacement columns
        return np.zeros((dGroup.num_elements, 6, 6))

    integrate_terms(simu, [Term("K", Spy, problem_types=((D, U),))], D)

    assert seen["groups"][0] is meshP2._get_function_space(D).get_list_group_elem()[0]
    assert seen["groups"][1] is meshP2.group_elem


def test_Term_scaled_keeps_its_blocks():
    simu = coupled_phasefield()
    groupElem = simu.mesh.group_elem
    term = Term("K", coupling, problem_types=((D, U),)).scaled(2.0)

    (c,) = integrate_terms(simu, [term], D)

    assert c.coef == 2.0 * simu.thickness
    assert np.array_equal(c.array, coupling(groupElem))


# ----------------------------------------------
# A simulation extended by its terms
# ----------------------------------------------


class Heated(simulations.Thermal):
    """Thermal extended by subclassing: a uniform heat source that changes between solves."""

    def __init__(self):
        domain = Domain((0, 0), (1, 1))
        mesh = domain.mesh_2d()
        super().__init__(mesh, models.Thermal(1, 1))
        self.source = 1.0

    @property
    def source(self) -> float:
        return self._source

    @source.setter
    def source(self, value: float) -> None:
        self._source = value
        self.need_update()

    def get_terms(
        self, x: UnknownValues, problemType: ProblemType | None = None
    ) -> list[Term]:
        return super().get_terms(x, problemType) + [
            Term("F", operators.linear.v, f=self.source)
        ]

    def Solve_held_at_zero(self) -> np.ndarray:
        """Solves with the temperature fixed to 0 on the edge x = 0."""
        self.bc_init()
        nodesX0 = self.mesh.nodes_conditions(lambda x, y, z: x == 0)
        self.add_dirichlet(nodesX0, [0], ["t"])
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
        self.need_update()

    def get_terms(
        self, x: UnknownValues, problemType: ProblemType | None = None
    ) -> list[Term]:
        return super().get_terms(x, problemType) + [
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
        self, x: UnknownValues, problemType: ProblemType | None = None
    ) -> list[Term]:
        spring = Term("K", self.operator, constant=True)
        return super().get_terms(x, problemType) + [
            spring.scaled(self.alpha),
            spring.scaled(self.beta, "C"),
        ]


def _UV() -> np.ndarray:
    """One unit of the `Counted` term, assembled: `Stiffened`'s stiffness over conduction alone."""
    return (Stiffened().assembly()[0] - Heated().assembly()[0]).toarray()


def test_Term_reads_its_arguments_at_every_assembly():
    simu = Heated()
    once = simu.Solve_held_at_zero()

    simu.source = 2.0
    twice = simu.Solve_held_at_zero()

    # linear in the source: doubling it doubles the temperature
    assert np.abs(once).max() > 0
    np.testing.assert_allclose(twice, 2 * once, rtol=1e-12)


def test_Term_constant_integrates_once_while_its_arguments_are_unchanged():
    simu = Stiffened()
    for source in (1.0, 2.0, 3.0):
        simu.source = source  # re-assembles every solve; only the cache spares K
        simu.Solve_held_at_zero()

    assert simu.operator.calls == 1


def test_Term_constant_integrates_again_when_an_argument_changes():
    simu = Stiffened()
    K_once = simu.assembly()[0]

    simu.stiffness = 2.0
    K_twice = simu.assembly()[0]

    assert simu.operator.calls == 2
    np.testing.assert_allclose((K_twice - K_once).toarray(), _UV(), atol=1e-14)


def test_Term_scaled_copies_of_a_constant_term_share_one_integration():
    simu = Sprung()
    K, C = simu.assembly()[:2]

    assert simu.operator.calls == 1
    K_conduction, C_capacity = Heated().assembly()[:2]
    np.testing.assert_allclose((K - K_conduction).toarray(), 2.0 * _UV(), atol=1e-14)
    np.testing.assert_allclose((C - C_capacity).toarray(), 3.0 * _UV(), atol=1e-14)


def test_Term_scale_reaches_the_matrix_without_integrating_again():
    simu = Sprung()
    simu.assembly()

    simu.alpha = 5.0
    simu.need_update()
    K = simu.assembly()[0]

    assert simu.operator.calls == 1
    K_conduction = Heated().assembly()[0]
    np.testing.assert_allclose((K - K_conduction).toarray(), 5.0 * _UV(), atol=1e-14)


class MixedElastic(simulations.Elastic):
    """Elastic with one model per element group, one stiffness term each."""

    def __init__(self, mesh, materials):
        super().__init__(mesh, next(iter(materials.values())))
        self.materials = materials

    def get_terms(
        self, x: UnknownValues, problemType: ProblemType | None = None
    ) -> list[Term]:
        return [
            Term(
                "K",
                operators.bilinear.linearized_elasticity,
                group_elem=groupElem,
                C=material.C,
                constant=True,
            )
            for groupElem, material in self.materials.items()
        ]


def _material(E: float = 210000.0) -> models.elastic.Isotropic:
    return models.elastic.Isotropic(2, E=E, v=0.3, plane_stress=True)


def _K(simu) -> np.ndarray:
    return simu.assembly()[0].toarray()


def test_Term_group_elem_terms_with_one_model_equal_one_term():
    mesh = bar_mesh("QUAD4+TRI3")
    assert len(mesh.get_list_group_elem(2)) == 2
    materials = {groupElem: _material() for groupElem in mesh.get_list_group_elem(2)}

    K_groups = _K(MixedElastic(mesh, materials))
    K_whole = _K(simulations.Elastic(mesh, _material()))

    np.testing.assert_allclose(K_groups, K_whole, rtol=1e-12, atol=1e-9)


def test_Term_group_elem_gives_each_group_its_own_model():
    mesh = bar_mesh("QUAD4+TRI3")
    assert len(mesh.get_list_group_elem(2)) == 2
    quad, tri = mesh.get_list_group_elem(2)
    K = _K(MixedElastic(mesh, {quad: _material(), tri: _material(2e5)}))

    # linear in E: the TRI3 part alone is what changes with its modulus
    K_tri = _K(MixedElastic(mesh, {tri: _material(1.0)}))
    K_quad = _K(MixedElastic(mesh, {quad: _material()}))
    np.testing.assert_allclose(K, K_quad + 2e5 * K_tri, rtol=1e-10, atol=1e-6)
