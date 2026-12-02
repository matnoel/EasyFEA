# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A simulation's state on its mesh."""

from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from ..FEM import ElemType, FeArray
from ..Utilities import _types
from .Problem._problem_type import ProblemType, _As_problemTypes

Role = Literal["u", "v", "a"]
ROLES: tuple[Role, ...] = ("u", "v", "a")


@dataclass(frozen=True)
class SimuState:
    """A simulation's state on its mesh (a rank's local mesh under MPI), rebound on any change, never written in place.

    Dof values as last solved by role, the loads they were solved under (absent = unknown), the internal variables and the external variables of the last converged solve, those set for the next solve, and the last solve's record.
    """

    dict_dofsValues: dict[Role, dict[ProblemType, _types.FloatArray]]
    dict_loads: dict[ProblemType, _types.FloatArray] = field(default_factory=dict)
    dict_internals: dict[ElemType, dict[str, FeArray]] = field(default_factory=dict)
    dict_externals: dict[str, _types.FloatArray] = field(default_factory=dict)
    dict_nextExternals: dict[str, _types.FloatArray] = field(default_factory=dict)
    dict_record: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def Initial(
        cls, dict_sizes: dict[ProblemType, int], dict_record: dict[str, Any]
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
            dict_record=dict(dict_record),
        )

    def Get_dofsValues(
        self, role: Role, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray:
        """A copy of the `role` values of `problemTypes`, end to end."""
        return self.__Composed(self.dict_dofsValues[role], problemTypes)

    def Get_load(
        self, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray | None:
        """A copy of the loads of `problemTypes` end to end; None if any is unknown."""
        problemTypes = _As_problemTypes(problemTypes)
        if any(problemType not in self.dict_loads for problemType in problemTypes):
            return None
        return self.__Composed(self.dict_loads, problemTypes)

    def With_solved_dofsValues(
        self,
        dict_slices: dict[ProblemType, Any],
        u: _types.FloatArray,
        v: _types.FloatArray | None = None,
        a: _types.FloatArray | None = None,
        load: _types.FloatArray | None = None,
    ) -> "SimuState":
        """With the vectors `u`, `v`, `a` split per problem type by `dict_slices` and copied; None `v` or `a` is kept, None `load` is forgotten for these problem types."""
        dict_dofsValues = {role: dict(d) for role, d in self.dict_dofsValues.items()}
        dict_loads = dict(self.dict_loads)
        for problemType, dofs in dict_slices.items():
            for role, values in (("u", u), ("v", v), ("a", a)):
                if values is None:
                    continue
                new = np.array(values[dofs], dtype=float)
                size = dict_dofsValues[role][problemType].shape[0]  # type: ignore[index]
                assert new.shape[0] == size, f"Must be size {size}"
                dict_dofsValues[role][problemType] = new  # type: ignore[index]
            if load is None:
                dict_loads.pop(problemType, None)
            else:
                dict_loads[problemType] = np.array(load[dofs], dtype=float)
        return replace(self, dict_dofsValues=dict_dofsValues, dict_loads=dict_loads)

    def With_committed_variables(
        self,
        dict_internals: dict[ElemType, dict[str, FeArray]],
        externalNames: tuple[str, ...],
    ) -> "SimuState":
        """With `dict_internals` and the external variables set as those of the last converged solve."""
        externals = _Checked(self.dict_nextExternals, externalNames)
        return replace(self, dict_internals=dict_internals, dict_externals=externals)

    def With_nextExternals(self, **values: _types.FloatArray) -> "SimuState":
        """With the external variables `values` set for the next solves."""
        return replace(self, dict_nextExternals={**self.dict_nextExternals, **values})

    def With_record(self, **entries: Any) -> "SimuState":
        """With `entries` as the last solve's record."""
        return replace(self, dict_record=entries)

    def Solved_externals(
        self, externalNames: tuple[str, ...]
    ) -> dict[str, _types.FloatArray]:
        """External variables of the last converged solve, those set for the next before any; all of `externalNames`, or raises."""
        return _Checked(self.dict_externals or self.dict_nextExternals, externalNames)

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
            dict_externals={
                name: v.copy()
                for name, v in self.Solved_externals(externalNames).items()
            },
        )

    def Restored(self, dict_record: dict[str, Any]) -> "SimuState":
        """The state a simulation resumes from: copies, a role not saved zeros like u, loads unknown, next externals = externals, `dict_record` the record."""
        u = self.dict_dofsValues["u"]
        dict_dofsValues = {
            role: {
                k: (
                    self.dict_dofsValues[role][k].copy()
                    if k in self.dict_dofsValues.get(role, {})
                    else np.zeros_like(v)
                )
                for k, v in u.items()
            }
            for role in ROLES
        }
        externals = {k: v.copy() for k, v in self.dict_externals.items()}
        return SimuState(
            dict_dofsValues,
            dict_internals={
                elemType: {name: v.copy() for name, v in fields.items()}
                for elemType, fields in self.dict_internals.items()
            },
            dict_externals=externals,
            dict_nextExternals={k: v.copy() for k, v in externals.items()},
            dict_record=dict(dict_record),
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
            **{f"external/{name}": v for name, v in self.dict_externals.items()},
        }

    @staticmethod
    def __Composed(
        store: dict[ProblemType, _types.FloatArray],
        problemTypes: ProblemType | tuple[ProblemType, ...],
    ) -> _types.FloatArray:
        return np.concatenate([store[p] for p in _As_problemTypes(problemTypes)])


def _Checked(
    externals: dict[str, _types.FloatArray], names: tuple[str, ...]
) -> dict[str, _types.FloatArray]:
    missing = set(names) - set(externals)
    assert not missing, (
        f"set {sorted(missing)} with Set_external before solving or saving"
    )
    return externals
