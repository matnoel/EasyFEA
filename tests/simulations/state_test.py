# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea import ElemType, Mesh, Mesher
from easyfea.fem import FeArray
from easyfea.geoms import Points
from easyfea.simulations import ProblemType
from easyfea.simulations._state import _SimuState

elastic = ProblemType("elastic")
thermal = ProblemType("thermal")
slices = {elastic: slice(0, 6), thermal: slice(6, 9)}


def initial() -> _SimuState:
    return _SimuState.create_initial(
        {elastic: 6, thermal: 3}, {"num_newton_iterations": 0}
    )


def test_initial_is_zero_and_composes_problem_types():
    state = initial()

    assert state.get_dofs_values("u", (elastic, thermal)).shape == (9,)
    assert not state.get_dofs_values("a", elastic).any()
    assert state.get_solved_load(elastic) is None
    assert state.dict_iter_record == {"num_newton_iterations": 0}


def test_with_solved_dofs_values_splits_by_slices():
    u = np.arange(9.0)
    state = initial().with_solved_dofs_values(slices, u)

    assert np.array_equal(state.get_dofs_values("u", thermal), [6, 7, 8])
    assert np.array_equal(state.get_dofs_values("u", (elastic, thermal)), u)


def test_with_solved_dofs_values_checks_the_size():
    with pytest.raises(AssertionError, match="Must be size 6"):
        initial().with_solved_dofs_values({elastic: slice(0, 5)}, np.ones(9))


def test_none_v_and_a_are_kept_and_given_ones_replaced():
    state = initial().with_solved_dofs_values(slices, np.ones(9), v=np.full(9, 2.0))
    state = state.with_solved_dofs_values(slices, np.full(9, 3.0))

    assert (state.get_dofs_values("u", elastic) == 3).all()
    assert (state.get_dofs_values("v", elastic) == 2).all()
    assert not state.get_dofs_values("a", elastic).any()


def test_load_given_is_split_and_none_is_forgotten():
    state = initial().with_solved_dofs_values(slices, np.ones(9), load=np.arange(9.0))
    assert np.array_equal(state.get_solved_load((elastic, thermal)), np.arange(9.0))

    state = state.with_solved_dofs_values({thermal: slices[thermal]}, np.ones(9))
    assert state.get_solved_load(elastic) is not None
    assert state.get_solved_load(thermal) is None
    assert state.get_solved_load((elastic, thermal)) is None


def test_get_returns_copies_and_the_caller_vector_is_not_aliased():
    u = np.ones(9)
    state = initial().with_solved_dofs_values(slices, u)
    u[:] = 5
    got = state.get_dofs_values("u", elastic)
    got[:] = 7

    assert (state.get_dofs_values("u", elastic) == 1).all()


def test_the_state_is_frozen():
    with pytest.raises(Exception):
        initial().dict_iter_record = {}  # type: ignore[misc]


def full() -> _SimuState:
    internal = {ElemType.TRI3: {"H": FeArray.asfearray(np.ones((2, 3)))}}
    state = initial().with_solved_dofs_values(
        slices, np.ones(9), v=np.full(9, 2.0), load=np.ones(9)
    )
    state = state.with_next_externals(T=np.arange(4.0)).with_iter_record(
        num_newton_iterations=3
    )
    return state.with_committed_state(internal, ("T",))


def test_externals_commit_and_missing_raise():
    state = full()
    assert np.array_equal(state.get_solved_externals(("T",))["T"], np.arange(4.0))

    with pytest.raises(AssertionError, match="set_external"):
        initial().with_committed_state({}, ("T",))
    with pytest.raises(AssertionError, match="set_external"):
        initial().get_solved_externals(("T",))


def test_solved_externals_falls_back_on_the_next_ones():
    state = initial().with_next_externals(T=np.ones(2))

    assert "T" in state.get_solved_externals(("T",))


def test_saved_keeps_the_scheme_roles_and_drops_loads_next_and_record():
    dof_fields = {elastic: ("ux", "vx"), thermal: ("t",)}
    saved = full().with_saved(dof_fields, ("u", "v", "a"), ("T",))

    assert set(saved.dict_dofs_values) == {"u", "v"}
    assert set(saved.dict_dofs_values["v"]) == {elastic}
    assert not saved.dict_solved_loads
    assert not saved.dict_next_externals
    assert not saved.dict_iter_record
    assert "T" in saved.dict_solved_externals
    assert ElemType.TRI3 in saved.dict_internals
    assert (
        saved.dict_internals[ElemType.TRI3]["H"]
        is not (full().dict_internals[ElemType.TRI3]["H"])
    )


def test_restored_zeros_a_missing_role_forgets_loads_and_sets_next():
    dof_fields = {elastic: ("ux", "vx"), thermal: ("t", "tp")}
    restored = (
        full()
        .with_saved(dof_fields, ("u",), ("T",))
        .with_restored({"num_newton_iterations": 1})
    )

    assert not restored.get_dofs_values("v", (elastic, thermal)).any()
    assert restored.get_dofs_values("a", elastic).shape == (6,)
    assert (restored.get_dofs_values("u", elastic) == 1).all()
    assert restored.get_solved_load(elastic) is None
    assert np.array_equal(restored.dict_next_externals["T"], np.arange(4.0))
    assert restored.dict_next_externals["T"] is not restored.dict_solved_externals["T"]
    assert restored.dict_iter_record == {"num_newton_iterations": 1}


def test_results_names():
    dof_fields = {elastic: ("ux", "vx"), thermal: ("t", "tp")}
    results = full().get_results(dof_fields, ("u", "v"))

    assert set(results) == {
        "ux",
        "vx",
        "t",
        "tp",
        f"internal/{ElemType.TRI3.value}/H",
        "external/T",
    }
    assert (results["vx"] == 2).all()


def _pieces(num_processes: int) -> list[Mesh]:
    """A triangle meshed with QUAD4 and TRI3, split in `num_processes` pieces, each one rank's mesh."""
    contour = Points([(0, 0), (2, 0), (0.3, 1)], 0.3)
    mesher = Mesher()
    surfaces, _, _ = mesher._create_surfaces(contour)
    mesher._organize_surfaces(surfaces, ElemType.QUAD4)
    mesher._generate_mesh(2, ElemType.QUAD4)
    return mesher._get_meshes(num_processes)


def _rank_state(mesh: Mesh) -> _SimuState:
    """u = (x, y), T = x and H = the global element id on the rows the rank owns, NaN on its ghost rows."""
    space = mesh._get_function_space()
    ghost = space._dof_owners != space.rank
    u = mesh.coord[:, :2].copy()
    u[ghost] = np.nan
    T = mesh.coord[:, 0].copy()
    T[ghost] = np.nan
    internals = {}
    for group_elem in mesh.get_list_group_elem():
        H = np.repeat(group_elem._global_elements[:, None], 3, 1).astype(float)
        H[group_elem._element_owners != group_elem.rank] = np.nan
        internals[group_elem.elem_type] = {"H": FeArray.asfearray(H)}
    return _SimuState(
        {"u": {elastic: u.ravel()}},
        dict_internals=internals,
        dict_solved_externals={"T": T},
        dict_next_externals={"T": 2 * T},
    )


def test_assembled_places_the_owned_rows_of_every_rank_at_their_global_ids():
    pieces = _pieces(3)
    whole = Mesh._get_assembled([piece._get_owned_part() for piece in pieces])
    assert len(whole.get_list_group_elem()) == 2

    state = _SimuState.with_assembled([(_rank_state(p), p) for p in pieces], whole)

    np.testing.assert_array_equal(
        state.get_dofs_values("u", elastic), whole.coord[:, :2].ravel()
    )
    np.testing.assert_array_equal(state.dict_solved_externals["T"], whole.coord[:, 0])
    np.testing.assert_array_equal(state.dict_next_externals["T"], 2 * whole.coord[:, 0])
    for group_elem in whole.get_list_group_elem():
        H = state.dict_internals[group_elem.elem_type]["H"]
        assert isinstance(H, FeArray)
        np.testing.assert_array_equal(H[:, 0], np.arange(group_elem.num_elements))


def test_assembled_of_a_whole_mesh_is_its_state():
    (mesh,) = _pieces(1)
    state = _rank_state(mesh)

    assembled = _SimuState.with_assembled([(state, mesh)], mesh)

    np.testing.assert_array_equal(
        assembled.get_dofs_values("u", elastic), state.get_dofs_values("u", elastic)
    )


def test_assembled_refuses_a_state_of_another_partition():
    pieces = _pieces(2)
    whole = Mesh._get_assembled([piece._get_owned_part() for piece in pieces])
    states = [_rank_state(p) for p in pieces]

    with pytest.raises(ValueError, match="rank 1 .* another partition"):
        _SimuState.with_assembled(
            [(states[0], pieces[0]), (states[0], pieces[1])], whole
        )
