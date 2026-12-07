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
from .Problem._problem_type import ProblemType, _As_problemTypes

Role = Literal["u", "v", "a"]
ROLES: tuple[Role, ...] = ("u", "v", "a")


@dataclass(frozen=True)
class SimuState:
    """A simulation's state on its mesh (a rank's local mesh under MPI), rebound on any change, never written in place.

    Dof values as last solved by role, the loads they were solved under (absent = unknown), the internal variables and the external variables of the last converged solve, those set for the next solve, and the last solve's record.
    """

    dict_dofsValues: dict[Role, dict[ProblemType, _types.FloatArray]]
    dict_solvedLoads: dict[ProblemType, _types.FloatArray] = field(default_factory=dict)
    dict_internals: dict[ElemType, dict[str, FeArray]] = field(default_factory=dict)
    dict_solvedExternals: dict[str, _types.FloatArray] = field(default_factory=dict)
    dict_nextExternals: dict[str, _types.FloatArray] = field(default_factory=dict)
    dict_iterRecord: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def Initial(
        cls, dict_sizes: dict[ProblemType, int], dict_iterRecord: dict[str, Any]
    ) -> "SimuState":
        """u = v = a = 0 of size `dict_sizes[problemType]` per problem type."""
        return cls(
            {
                role: {
                    problemType: np.zeros(size, dtype=float)
                    for problemType, size in dict_sizes.items()
                }
                for role in ROLES
            },
            dict_iterRecord=dict(dict_iterRecord),
        )

    def Get_dofsValues(
        self, role: Role, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray:
        """A copy of the `role` values of `problemTypes`, end to end."""
        return self.__Composed(self.dict_dofsValues[role], problemTypes)

    def Get_solvedLoad(
        self, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray | None:
        """A copy of the loads of `problemTypes` end to end; None if any is unknown."""
        problemTypes = _As_problemTypes(problemTypes)
        if any(
            problemType not in self.dict_solvedLoads for problemType in problemTypes
        ):
            return None
        return self.__Composed(self.dict_solvedLoads, problemTypes)

    def With_solved_dofsValues(
        self,
        dict_slices: dict[ProblemType, Any],
        u: _types.FloatArray,
        v: _types.FloatArray | None = None,
        a: _types.FloatArray | None = None,
        load: _types.FloatArray | None = None,
    ) -> "SimuState":
        """With the vectors `u`, `v`, `a` split per problem type by `dict_slices` and copied; None `v` or `a` is kept, None `load` is forgotten for these problem types."""
        dict_dofsValues = {
            role: dict(dict_roleValues)
            for role, dict_roleValues in self.dict_dofsValues.items()
        }
        dict_solvedLoads = dict(self.dict_solvedLoads)
        for problemType, dofs in dict_slices.items():
            for role, values in (("u", u), ("v", v), ("a", a)):
                if values is None:
                    continue
                new = np.array(values[dofs], dtype=float)
                size = dict_dofsValues[role][problemType].shape[0]  # type: ignore[index]
                assert new.shape[0] == size, f"Must be size {size}"
                dict_dofsValues[role][problemType] = new  # type: ignore[index]
            if load is None:
                dict_solvedLoads.pop(problemType, None)
            else:
                dict_solvedLoads[problemType] = np.array(load[dofs], dtype=float)
        return replace(
            self, dict_dofsValues=dict_dofsValues, dict_solvedLoads=dict_solvedLoads
        )

    def With_committedState(
        self,
        dict_internals: dict[ElemType, dict[str, FeArray]],
        externalNames: tuple[str, ...],
    ) -> "SimuState":
        """With `dict_internals` and the external variables set as those of the last converged solve."""
        externals = SimuState.__Checked(self.dict_nextExternals, externalNames)
        return replace(
            self, dict_internals=dict_internals, dict_solvedExternals=externals
        )

    def With_nextExternals(self, **values: _types.FloatArray) -> "SimuState":
        """With the external variables `values` set for the next solves."""
        return replace(self, dict_nextExternals={**self.dict_nextExternals, **values})

    def With_iterRecord(self, **entries: Any) -> "SimuState":
        """With `entries` as the last solve's record."""
        return replace(self, dict_iterRecord=entries)

    def Solved_externals(
        self, externalNames: tuple[str, ...]
    ) -> dict[str, _types.FloatArray]:
        """External variables of the last converged solve, those set for the next before any; all of `external_names`, or raises."""
        return SimuState.__Checked(
            self.dict_solvedExternals or self.dict_nextExternals, externalNames
        )

    def Saved(
        self,
        dofFields: dict[ProblemType, tuple[str, ...]],
        roles: tuple[Role, ...],
        externalNames: tuple[str, ...],
    ) -> "SimuState":
        """What a saved iteration holds: copies of the dof values of `roles` each problem type names (`dofFields[problemType]`, in role order), the solved externals and the internals; loads, next externals and record dropped."""
        dict_dofsValues: dict[Role, dict[ProblemType, _types.FloatArray]] = {}
        for problemType, names in dofFields.items():
            for role, _ in zip(roles, names):
                values = self.dict_dofsValues[role][problemType].copy()
                dict_dofsValues.setdefault(role, {})[problemType] = values
        return SimuState(
            dict_dofsValues,
            dict_internals={
                elemType: {name: v.copy() for name, v in fields.items()}
                for elemType, fields in self.dict_internals.items()
            },
            dict_solvedExternals={
                name: v.copy()
                for name, v in self.Solved_externals(externalNames).items()
            },
        )

    def Restored(self, dict_iterRecord: dict[str, Any]) -> "SimuState":
        """The state a simulation resumes from: copies, a role not saved zeros like u, loads unknown, next externals = externals, `dict_iterRecord` the record."""
        dict_uValues = self.dict_dofsValues["u"]
        dict_dofsValues = {
            role: {
                problemType: (
                    self.dict_dofsValues[role][problemType].copy()
                    if problemType in self.dict_dofsValues.get(role, {})
                    else np.zeros_like(uValues)
                )
                for problemType, uValues in dict_uValues.items()
            }
            for role in ROLES
        }
        externals = {k: v.copy() for k, v in self.dict_solvedExternals.items()}
        return SimuState(
            dict_dofsValues,
            dict_internals={
                elemType: {name: v.copy() for name, v in fields.items()}
                for elemType, fields in self.dict_internals.items()
            },
            dict_solvedExternals=externals,
            dict_nextExternals={k: v.copy() for k, v in externals.items()},
            dict_iterRecord=dict(dict_iterRecord),
        )

    def Results(
        self, dofFields: dict[ProblemType, tuple[str, ...]], roles: tuple[Role, ...]
    ) -> dict[str, Any]:
        """Flat names: the dof fields of `roles` (`dofFields[problemType]` names them in role order), ``internal/<elemType>/<name>``, ``external/<name>``."""
        return {
            **{
                name: self.dict_dofsValues[role][problemType]
                for problemType, names in dofFields.items()
                for name, role in zip(names, roles)
            },
            **{
                f"internal/{elemType.value}/{name}": v
                for elemType, fields in self.dict_internals.items()
                for name, v in fields.items()
            },
            **{f"external/{name}": v for name, v in self.dict_solvedExternals.items()},
        }

    @classmethod
    def Assembled(
        cls,
        list_rankStateAndMesh: list[tuple["SimuState", Mesh]],
        wholeMesh: Mesh,
        dict_dof_n: dict[ProblemType, int] | None = None,
    ) -> "SimuState":
        """The state on `wholeMesh` from every rank's state on its mesh: the rows each rank owns placed at their global ids, both read from the rank mesh's partition. Dof values, internal, external and next external variables; loads and record dropped. `dict_dof_n` is the number of unknowns per node of each problem type, which a rank's dof values must match; without it, any multiple of the rank's nodes is accepted."""
        first = list_rankStateAndMesh[0][0]
        labels = [f"rank {r}" for r in range(len(list_rankStateAndMesh))]

        def dofsValues(role: Role, problemType: ProblemType) -> _types.FloatArray:
            whole = wholeMesh._get_function_space(problemType)
            parts = []
            for label, (state, mesh) in zip(labels, list_rankStateAndMesh):
                space = mesh._get_function_space(problemType)
                values = state.dict_dofsValues[role][problemType]
                dof_n = (
                    values.size // space.num_nodes
                    if dict_dof_n is None
                    else dict_dof_n[problemType]
                )
                kind = f"{role} of {problemType}"
                SimuState.__Check_rows(
                    label, kind, values.size, space.num_nodes * dof_n
                )
                rows = values.reshape(space.num_nodes, dof_n)
                parts.append(SimuState.___owned_nodes(space, whole, rows))
            return SimuState.__Placed(parts, whole.num_nodes).ravel()

        def nodal(name: str, attribute: str) -> _types.FloatArray:
            whole = wholeMesh._get_function_space()
            parts = []
            for label, (state, mesh) in zip(labels, list_rankStateAndMesh):
                values = getattr(state, attribute)[name]
                SimuState.__Check_rows(
                    label, f"external variable {name}", len(values), mesh.num_nodes
                )
                parts.append(
                    SimuState.___owned_nodes(mesh._get_function_space(), whole, values)
                )
            return SimuState.__Placed(parts, whole.num_nodes)

        def internal(elemType: ElemType, name: str) -> FeArray:
            parts = []
            for label, (state, mesh) in zip(labels, list_rankStateAndMesh):
                if elemType not in state.dict_internals:
                    continue
                group = SimuState.__Group(mesh, elemType)
                values = state.dict_internals[elemType][name]
                kind = f"internal variable {elemType.value}/{name}"
                SimuState.__Check_rows(label, kind, len(values), group.num_elements)
                owned = mpi._owned(group._element_owners, group.rank)
                parts.append((group._global_elements[owned], values[owned]))
            return SimuState.__Placed(
                parts, SimuState.__Group(wholeMesh, elemType).num_elements
            )

        elemTypes = dict.fromkeys(
            elemType
            for state, _ in list_rankStateAndMesh
            for elemType in state.dict_internals
        )
        names = {
            elemType: dict.fromkeys(
                name
                for state, _ in list_rankStateAndMesh
                for name in state.dict_internals.get(elemType, {})
            )
            for elemType in elemTypes
        }
        return cls(
            {
                role: {
                    problemType: dofsValues(role, problemType)
                    for problemType in dict_roleValues
                }
                for role, dict_roleValues in first.dict_dofsValues.items()
            },
            dict_internals={
                elemType: {name: internal(elemType, name) for name in names[elemType]}
                for elemType in elemTypes
            },
            dict_solvedExternals={
                name: nodal(name, "dict_solvedExternals")
                for name in first.dict_solvedExternals
            },
            dict_nextExternals={
                name: nodal(name, "dict_nextExternals")
                for name in first.dict_nextExternals
            },
        )

    @staticmethod
    def __Composed(
        store: dict[ProblemType, _types.FloatArray],
        problemTypes: ProblemType | tuple[ProblemType, ...],
    ) -> _types.FloatArray:
        return np.concatenate(
            [store[problemType] for problemType in _As_problemTypes(problemTypes)]
        )

    @staticmethod
    def ___owned_nodes(
        space: _FunctionSpace, whole: _FunctionSpace, rows: np.ndarray
    ) -> tuple[_types.IntArray, np.ndarray]:
        """The rows of `rows`, one per node of `space`, that its rank owns, and their rows in `whole`, the same space on the whole mesh, numbered by global id."""
        nodes = space._dof_nodes[mpi._owned(space._dof_owners, space.rank)]
        ids = whole.get_dofs(space.global_nodes[nodes], 1)
        return ids, rows[space.get_dofs(nodes, 1)]

    @staticmethod
    def __Group(mesh: Mesh, elemType: ElemType) -> _GroupElem:
        """The main-dimension group of `elemType` of `mesh` or of one of its spaces."""
        return next(
            group
            for groups in mesh._get_lists_group_elem(mesh.dim)
            for group in groups
            if group.elem_type == elemType
        )

    @staticmethod
    def __Placed(parts: list[tuple[_types.IntArray, np.ndarray]], size: int) -> Any:
        """`size` rows holding each part's values at its rows, ``[(ids, values), ...]``, of the type of the values: `np.zeros_like` unwraps a FeArray whose (Ne, nPg) changes."""
        first = parts[0][1]
        placed = np.zeros((size, *first.shape[1:]), first.dtype).view(type(first))
        for ids, values in parts:
            placed[ids] = values
        return placed

    @staticmethod
    def __Check_rows(label: str, kind: str, rows: int, expected: int) -> None:
        if rows != expected:
            raise ValueError(
                f"The state of {label} holds {rows} rows of the {kind} where its mesh has {expected}: saved over another partition."
            )

    @staticmethod
    def __Checked(
        externals: dict[str, _types.FloatArray], names: tuple[str, ...]
    ) -> dict[str, _types.FloatArray]:
        missing = set(names) - set(externals)
        assert not missing, (
            f"set {sorted(missing)} with Set_external before solving or saving"
        )
        return externals
