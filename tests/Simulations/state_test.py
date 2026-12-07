# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from EasyFEA import ElemType, Mesh, Mesher
from EasyFEA.fem import FeArray
from EasyFEA.geoms import Points
from EasyFEA.Simulations import ProblemType
from EasyFEA.Simulations._state import SimuState

elastic = ProblemType("elastic")
thermal = ProblemType("thermal")
slices = {elastic: slice(0, 6), thermal: slice(6, 9)}


def initial() -> SimuState:
    return SimuState.Initial({elastic: 6, thermal: 3}, {"newtonIter": 0})


def test_Initial_is_zero_and_composes_problem_types():
    state = initial()

    assert state.Get_dofsValues("u", (elastic, thermal)).shape == (9,)
    assert not state.Get_dofsValues("a", elastic).any()
    assert state.Get_solvedLoad(elastic) is None
    assert state.dict_iterRecord == {"newtonIter": 0}


def test_With_solved_dofsValues_splits_by_slices():
    u = np.arange(9.0)
    state = initial().With_solved_dofsValues(slices, u)

    assert np.array_equal(state.Get_dofsValues("u", thermal), [6, 7, 8])
    assert np.array_equal(state.Get_dofsValues("u", (elastic, thermal)), u)


def test_With_solved_dofsValues_checks_the_size():
    with pytest.raises(AssertionError, match="Must be size 6"):
        initial().With_solved_dofsValues({elastic: slice(0, 5)}, np.ones(9))


def test_None_v_and_a_are_kept_and_given_ones_replaced():
    state = initial().With_solved_dofsValues(slices, np.ones(9), v=np.full(9, 2.0))
    state = state.With_solved_dofsValues(slices, np.full(9, 3.0))

    assert (state.Get_dofsValues("u", elastic) == 3).all()
    assert (state.Get_dofsValues("v", elastic) == 2).all()
    assert not state.Get_dofsValues("a", elastic).any()


def test_load_given_is_split_and_None_is_forgotten():
    state = initial().With_solved_dofsValues(slices, np.ones(9), load=np.arange(9.0))
    assert np.array_equal(state.Get_solvedLoad((elastic, thermal)), np.arange(9.0))

    state = state.With_solved_dofsValues({thermal: slices[thermal]}, np.ones(9))
    assert state.Get_solvedLoad(elastic) is not None
    assert state.Get_solvedLoad(thermal) is None
    assert state.Get_solvedLoad((elastic, thermal)) is None


def test_Get_returns_copies_and_the_caller_vector_is_not_aliased():
    u = np.ones(9)
    state = initial().With_solved_dofsValues(slices, u)
    u[:] = 5
    got = state.Get_dofsValues("u", elastic)
    got[:] = 7

    assert (state.Get_dofsValues("u", elastic) == 1).all()


def test_the_state_is_frozen():
    with pytest.raises(Exception):
        initial().dict_iterRecord = {}  # type: ignore[misc]


def full() -> SimuState:
    internal = {ElemType.TRI3: {"H": FeArray.asfearray(np.ones((2, 3)))}}
    state = initial().With_solved_dofsValues(
        slices, np.ones(9), v=np.full(9, 2.0), load=np.ones(9)
    )
    state = state.With_nextExternals(T=np.arange(4.0)).With_iterRecord(newtonIter=3)
    return state.With_committedState(internal, ("T",))


def test_externals_commit_and_missing_raise():
    state = full()
    assert np.array_equal(state.Solved_externals(("T",))["T"], np.arange(4.0))

    with pytest.raises(AssertionError, match="Set_external"):
        initial().With_committedState({}, ("T",))
    with pytest.raises(AssertionError, match="Set_external"):
        initial().Solved_externals(("T",))


def test_Solved_externals_falls_back_on_the_next_ones():
    state = initial().With_nextExternals(T=np.ones(2))

    assert "T" in state.Solved_externals(("T",))


def test_Saved_keeps_the_scheme_roles_and_drops_loads_next_and_record():
    dofFields = {elastic: ("ux", "vx"), thermal: ("t",)}
    saved = full().Saved(dofFields, ("u", "v", "a"), ("T",))

    assert set(saved.dict_dofsValues) == {"u", "v"}
    assert set(saved.dict_dofsValues["v"]) == {elastic}
    assert not saved.dict_solvedLoads
    assert not saved.dict_nextExternals
    assert not saved.dict_iterRecord
    assert "T" in saved.dict_solvedExternals
    assert ElemType.TRI3 in saved.dict_internals
    assert (
        saved.dict_internals[ElemType.TRI3]["H"]
        is not (full().dict_internals[ElemType.TRI3]["H"])
    )


def test_Restored_zeros_a_missing_role_forgets_loads_and_sets_next():
    dofFields = {elastic: ("ux", "vx"), thermal: ("t", "tp")}
    restored = full().Saved(dofFields, ("u",), ("T",)).Restored({"newtonIter": 1})

    assert not restored.Get_dofsValues("v", (elastic, thermal)).any()
    assert restored.Get_dofsValues("a", elastic).shape == (6,)
    assert (restored.Get_dofsValues("u", elastic) == 1).all()
    assert restored.Get_solvedLoad(elastic) is None
    assert np.array_equal(restored.dict_nextExternals["T"], np.arange(4.0))
    assert restored.dict_nextExternals["T"] is not restored.dict_solvedExternals["T"]
    assert restored.dict_iterRecord == {"newtonIter": 1}


def test_Results_names():
    dofFields = {elastic: ("ux", "vx"), thermal: ("t", "tp")}
    results = full().Results(dofFields, ("u", "v"))

    assert set(results) == {
        "ux",
        "vx",
        "t",
        "tp",
        f"internal/{ElemType.TRI3.value}/H",
        "external/T",
    }
    assert (results["vx"] == 2).all()


def _pieces(Nproc: int) -> list[Mesh]:
    """A triangle meshed with QUAD4 and TRI3, split in `Nproc` pieces, each one rank's mesh."""
    contour = Points([(0, 0), (2, 0), (0.3, 1)], 0.3)
    mesher = Mesher()
    surfaces, _, _ = mesher._surfaces(contour)
    mesher._surfaces_organize(surfaces, ElemType.QUAD4)
    mesher._mesh_generate(2, ElemType.QUAD4)
    return mesher._mesh_get_meshes(Nproc)


def _rank_state(mesh: Mesh) -> SimuState:
    """u = (x, y), T = x and H = the global element id on the rows the rank owns, NaN on its ghost rows."""
    space = mesh._get_function_space()
    ghost = space._dof_owners != space.rank
    u = mesh.coord[:, :2].copy()
    u[ghost] = np.nan
    T = mesh.coord[:, 0].copy()
    T[ghost] = np.nan
    internals = {}
    for groupElem in mesh.get_list_group_elem():
        H = np.repeat(groupElem._global_elements[:, None], 3, 1).astype(float)
        H[groupElem._element_owners != groupElem.rank] = np.nan
        internals[groupElem.elem_type] = {"H": FeArray.asfearray(H)}
    return SimuState(
        {"u": {elastic: u.ravel()}},
        dict_internals=internals,
        dict_solvedExternals={"T": T},
        dict_nextExternals={"T": 2 * T},
    )


def test_Assembled_places_the_owned_rows_of_every_rank_at_their_global_ids():
    pieces = _pieces(3)
    whole = Mesh._assembled([piece._owned_part() for piece in pieces])
    assert len(whole.get_list_group_elem()) == 2

    state = SimuState.Assembled([(_rank_state(p), p) for p in pieces], whole)

    np.testing.assert_array_equal(
        state.Get_dofsValues("u", elastic), whole.coord[:, :2].ravel()
    )
    np.testing.assert_array_equal(state.dict_solvedExternals["T"], whole.coord[:, 0])
    np.testing.assert_array_equal(state.dict_nextExternals["T"], 2 * whole.coord[:, 0])
    for groupElem in whole.get_list_group_elem():
        H = state.dict_internals[groupElem.elem_type]["H"]
        assert isinstance(H, FeArray)
        np.testing.assert_array_equal(H[:, 0], np.arange(groupElem.num_elements))


def test_Assembled_of_a_whole_mesh_is_its_state():
    (mesh,) = _pieces(1)
    state = _rank_state(mesh)

    assembled = SimuState.Assembled([(state, mesh)], mesh)

    np.testing.assert_array_equal(
        assembled.Get_dofsValues("u", elastic), state.Get_dofsValues("u", elastic)
    )


def test_Assembled_refuses_a_state_of_another_partition():
    pieces = _pieces(2)
    whole = Mesh._assembled([piece._owned_part() for piece in pieces])
    states = [_rank_state(p) for p in pieces]

    with pytest.raises(ValueError, match="rank 1 .* another partition"):
        SimuState.Assembled([(states[0], pieces[0]), (states[0], pieces[1])], whole)
