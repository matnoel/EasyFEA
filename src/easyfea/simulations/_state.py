# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A simulation's state on its mesh."""

from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from ..fem import ElemType, FeArray, Mesh, _GroupElem
from ..fem._function_space import _FunctionSpace
from ..utilities import _types
from ..utilities import mpi
from .problem._problem_type import ProblemType, _as_problem_types

Role = Literal["u", "v", "a"]
ROLES: tuple[Role, ...] = ("u", "v", "a")


@dataclass(frozen=True)
class _SimuState:
    """A simulation's state on its mesh (a rank's local mesh under MPI), rebound on any change, never written in place.

    Dof values as last solved by role, the loads they were solved under (absent = unknown), the internal variables and the external variables of the last converged solve, those set for the next solve, and the last solve's record.
    """

    dict_dofs_values: dict[Role, dict[ProblemType, _types.FloatArray]]
    dict_solved_loads: dict[ProblemType, _types.FloatArray] = field(
        default_factory=dict
    )
    dict_internals: dict[ElemType, dict[str, FeArray]] = field(default_factory=dict)
    dict_solved_externals: dict[str, _types.FloatArray] = field(default_factory=dict)
    dict_next_externals: dict[str, _types.FloatArray] = field(default_factory=dict)
    dict_iter_record: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create_initial(
        cls, dict_sizes: dict[ProblemType, int], dict_iter_record: dict[str, Any]
    ) -> "_SimuState":
        """u = v = a = 0 of size `dict_sizes[problem_type]` per problem type."""
        return cls(
            {
                role: {
                    problem_type: np.zeros(size, dtype=float)
                    for problem_type, size in dict_sizes.items()
                }
                for role in ROLES
            },
            dict_iter_record=dict(dict_iter_record),
        )

    def get_dofs_values(
        self, role: Role, problem_types: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray:
        """A copy of the `role` values of `problem_types`, end to end."""
        return self.__concatenate_stores(self.dict_dofs_values[role], problem_types)

    def get_solved_load(
        self, problem_types: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray | None:
        """A copy of the loads of `problem_types` end to end; None if any is unknown."""
        problem_types = _as_problem_types(problem_types)
        if any(
            problem_type not in self.dict_solved_loads for problem_type in problem_types
        ):
            return None
        return self.__concatenate_stores(self.dict_solved_loads, problem_types)

    def with_solved_dofs_values(
        self,
        dict_slices: dict[ProblemType, Any],
        u: _types.FloatArray,
        v: _types.FloatArray | None = None,
        a: _types.FloatArray | None = None,
        load: _types.FloatArray | None = None,
    ) -> "_SimuState":
        """With the vectors `u`, `v`, `a` split per problem type by `dict_slices` and copied; None `v` or `a` is kept, None `load` is forgotten for these problem types."""
        dict_dofs_values = {
            role: dict(dict_role_values)
            for role, dict_role_values in self.dict_dofs_values.items()
        }
        dict_solved_loads = dict(self.dict_solved_loads)
        for problem_type, dofs in dict_slices.items():
            for role, values in (("u", u), ("v", v), ("a", a)):
                if values is None:
                    continue
                new = np.array(values[dofs], dtype=float)
                size = dict_dofs_values[role][problem_type].shape[0]  # type: ignore[index]
                assert new.shape[0] == size, f"Must be size {size}"
                dict_dofs_values[role][problem_type] = new  # type: ignore[index]
            if load is None:
                dict_solved_loads.pop(problem_type, None)
            else:
                dict_solved_loads[problem_type] = np.array(load[dofs], dtype=float)
        return replace(
            self, dict_dofs_values=dict_dofs_values, dict_solved_loads=dict_solved_loads
        )

    def with_committed_state(
        self,
        dict_internals: dict[ElemType, dict[str, FeArray]],
        external_names: tuple[str, ...],
    ) -> "_SimuState":
        """With `dict_internals` and the external variables set as those of the last converged solve."""
        externals = _SimuState.__check_externals(
            self.dict_next_externals, external_names
        )
        return replace(
            self, dict_internals=dict_internals, dict_solved_externals=externals
        )

    def with_next_externals(self, **values: _types.FloatArray) -> "_SimuState":
        """With the external variables `values` set for the next solves."""
        return replace(self, dict_next_externals={**self.dict_next_externals, **values})

    def with_iter_record(self, **entries: Any) -> "_SimuState":
        """With `entries` as the last solve's record."""
        return replace(self, dict_iter_record=entries)

    def get_solved_externals(
        self, external_names: tuple[str, ...]
    ) -> dict[str, _types.FloatArray]:
        """External variables of the last converged solve, those set for the next before any; all of `external_names`, or raises."""
        return _SimuState.__check_externals(
            self.dict_solved_externals or self.dict_next_externals, external_names
        )

    def with_saved(
        self,
        dict_dof_fields: dict[ProblemType, tuple[str, ...]],
        roles: tuple[Role, ...],
        external_names: tuple[str, ...],
    ) -> "_SimuState":
        """What a saved iteration holds: copies of the dof values of `roles` each problem type names (`dict_dof_fields[problem_type]`, in role order), the solved externals and the internals; loads, next externals and record dropped."""
        dict_dofs_values: dict[Role, dict[ProblemType, _types.FloatArray]] = {}
        for problem_type, names in dict_dof_fields.items():
            for role, _ in zip(roles, names):
                values = self.dict_dofs_values[role][problem_type].copy()
                dict_dofs_values.setdefault(role, {})[problem_type] = values
        return _SimuState(
            dict_dofs_values,
            dict_internals={
                elem_type: {name: v.copy() for name, v in fields.items()}
                for elem_type, fields in self.dict_internals.items()
            },
            dict_solved_externals={
                name: v.copy()
                for name, v in self.get_solved_externals(external_names).items()
            },
        )

    def with_restored(self, dict_iter_record: dict[str, Any]) -> "_SimuState":
        """The state a simulation resumes from: copies, a role not saved zeros like u, loads unknown, next externals = externals, `dict_iter_record` the record."""
        dict_u_values = self.dict_dofs_values["u"]
        dict_dofs_values = {
            role: {
                problem_type: (
                    self.dict_dofs_values[role][problem_type].copy()
                    if problem_type in self.dict_dofs_values.get(role, {})
                    else np.zeros_like(u_values)
                )
                for problem_type, u_values in dict_u_values.items()
            }
            for role in ROLES
        }
        externals = {k: v.copy() for k, v in self.dict_solved_externals.items()}
        return _SimuState(
            dict_dofs_values,
            dict_internals={
                elem_type: {name: v.copy() for name, v in fields.items()}
                for elem_type, fields in self.dict_internals.items()
            },
            dict_solved_externals=externals,
            dict_next_externals={k: v.copy() for k, v in externals.items()},
            dict_iter_record=dict(dict_iter_record),
        )

    def get_results(
        self,
        dict_dof_fields: dict[ProblemType, tuple[str, ...]],
        roles: tuple[Role, ...],
    ) -> dict[str, Any]:
        """Flat names: the dof fields of `roles` (`dict_dof_fields[problem_type]` names them in role order), ``internal/<elem_type>/<name>``, ``external/<name>``."""
        return {
            **{
                name: self.dict_dofs_values[role][problem_type]
                for problem_type, names in dict_dof_fields.items()
                for name, role in zip(names, roles)
            },
            **{
                f"internal/{elem_type.value}/{name}": v
                for elem_type, fields in self.dict_internals.items()
                for name, v in fields.items()
            },
            **{f"external/{name}": v for name, v in self.dict_solved_externals.items()},
        }

    @classmethod
    def with_assembled(
        cls,
        list_rank_state_and_mesh: list[tuple["_SimuState", Mesh]],
        whole_mesh: Mesh,
        dict_num_dofs_per_node: dict[ProblemType, int] | None = None,
    ) -> "_SimuState":
        """The state on `whole_mesh` from every rank's state on its mesh: the rows each rank owns placed at their global ids, both read from the rank mesh's partition. Dof values, internal, external and next external variables; loads and record dropped. `dict_num_dofs_per_node` is the number of unknowns per node of each problem type, which a rank's dof values must match; without it, any multiple of the rank's nodes is accepted."""
        first = list_rank_state_and_mesh[0][0]
        labels = [f"rank {r}" for r in range(len(list_rank_state_and_mesh))]

        def dofs_values(role: Role, problem_type: ProblemType) -> _types.FloatArray:
            whole = whole_mesh._get_function_space(problem_type)
            parts = []
            for label, (state, mesh) in zip(labels, list_rank_state_and_mesh):
                space = mesh._get_function_space(problem_type)
                values = state.dict_dofs_values[role][problem_type]
                dpn = (
                    values.size // space.num_nodes
                    if dict_num_dofs_per_node is None
                    else dict_num_dofs_per_node[problem_type]
                )
                kind = f"{role} of {problem_type}"
                _SimuState.__check_rows(label, kind, values.size, space.num_nodes * dpn)
                rows = values.reshape(space.num_nodes, dpn)
                parts.append(_SimuState.__get_owned_rows(space, whole, rows))
            return _SimuState.__fill_rows(parts, whole.num_nodes).ravel()

        def nodal(name: str, attribute: str) -> _types.FloatArray:
            whole = whole_mesh._get_function_space()
            parts = []
            for label, (state, mesh) in zip(labels, list_rank_state_and_mesh):
                values = getattr(state, attribute)[name]
                _SimuState.__check_rows(
                    label, f"external variable {name}", len(values), mesh.num_nodes
                )
                parts.append(
                    _SimuState.__get_owned_rows(
                        mesh._get_function_space(), whole, values
                    )
                )
            return _SimuState.__fill_rows(parts, whole.num_nodes)

        def internal(elem_type: ElemType, name: str) -> FeArray:
            parts = []
            for label, (state, mesh) in zip(labels, list_rank_state_and_mesh):
                if elem_type not in state.dict_internals:
                    continue
                group = _SimuState.__get_group_elem(mesh, elem_type)
                values = state.dict_internals[elem_type][name]
                kind = f"internal variable {elem_type.value}/{name}"
                _SimuState.__check_rows(label, kind, len(values), group.num_elements)
                owned = mpi._get_owned(group._element_owners, group.rank)
                parts.append((group._global_elements[owned], values[owned]))
            return _SimuState.__fill_rows(
                parts, _SimuState.__get_group_elem(whole_mesh, elem_type).num_elements
            )

        elem_types = dict.fromkeys(
            elem_type
            for state, _ in list_rank_state_and_mesh
            for elem_type in state.dict_internals
        )
        names = {
            elem_type: dict.fromkeys(
                name
                for state, _ in list_rank_state_and_mesh
                for name in state.dict_internals.get(elem_type, {})
            )
            for elem_type in elem_types
        }
        return cls(
            {
                role: {
                    problem_type: dofs_values(role, problem_type)
                    for problem_type in dict_role_values
                }
                for role, dict_role_values in first.dict_dofs_values.items()
            },
            dict_internals={
                elem_type: {
                    name: internal(elem_type, name) for name in names[elem_type]
                }
                for elem_type in elem_types
            },
            dict_solved_externals={
                name: nodal(name, "dict_solved_externals")
                for name in first.dict_solved_externals
            },
            dict_next_externals={
                name: nodal(name, "dict_next_externals")
                for name in first.dict_next_externals
            },
        )

    @staticmethod
    def __concatenate_stores(
        store: dict[ProblemType, _types.FloatArray],
        problem_types: ProblemType | tuple[ProblemType, ...],
    ) -> _types.FloatArray:
        return np.concatenate(
            [store[problem_type] for problem_type in _as_problem_types(problem_types)]
        )

    @staticmethod
    def __get_owned_rows(
        space: _FunctionSpace, whole: _FunctionSpace, rows: np.ndarray
    ) -> tuple[_types.IntArray, np.ndarray]:
        """The rows of `rows`, one per node of `space`, that its rank owns, and their rows in `whole`, the same space on the whole mesh, numbered by global id."""
        nodes = space._dof_nodes[mpi._get_owned(space._dof_owners, space.rank)]
        ids = whole.get_dofs(space.global_nodes[nodes], 1)
        return ids, rows[space.get_dofs(nodes, 1)]

    @staticmethod
    def __get_group_elem(mesh: Mesh, elem_type: ElemType) -> _GroupElem:
        """The main-dimension group of `elem_type` of `mesh` or of one of its spaces."""
        return next(
            group
            for groups in mesh._get_lists_group_elem(mesh.dim)
            for group in groups
            if group.elem_type == elem_type
        )

    @staticmethod
    def __fill_rows(parts: list[tuple[_types.IntArray, np.ndarray]], size: int) -> Any:
        """`size` rows holding each part's values at its rows, ``[(ids, values), ...]``, of the type of the values: `np.zeros_like` unwraps a FeArray whose (ne, nq) changes."""
        first = parts[0][1]
        placed = np.zeros((size, *first.shape[1:]), first.dtype).view(type(first))
        for ids, values in parts:
            placed[ids] = values
        return placed

    @staticmethod
    def __check_rows(label: str, kind: str, rows: int, expected: int) -> None:
        if rows != expected:
            raise ValueError(
                f"The state of {label} holds {rows} rows of the {kind} where its mesh has {expected}: saved over another partition."
            )

    @staticmethod
    def __check_externals(
        externals: dict[str, _types.FloatArray], names: tuple[str, ...]
    ) -> dict[str, _types.FloatArray]:
        missing = set(names) - set(externals)
        assert not missing, (
            f"set {sorted(missing)} with set_external before solving or saving"
        )
        return externals
