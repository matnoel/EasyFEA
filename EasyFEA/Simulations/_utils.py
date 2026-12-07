# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
from typing import Callable, Protocol

from ..utilities import paths, _types
from ..fem._fearray import FeArray
from ..fem import _kelvin_mandel

import numpy as np
import pickle

# ----------------------------------------------
# Save obj in pickle file
# ----------------------------------------------


def Save_pickle(obj, folder: str, filename: str) -> None:
    """Saves the object in folder/filename.pickle."""

    file = paths.join(folder, f"{filename}.pickle")

    os.makedirs(folder, exist_ok=True)

    with open(file, "wb") as f:
        pickle.dump(obj, f)


def Load_pickle(folder: str, filename: str):
    """Returns folder/filename.pickle object."""

    file = paths.join(folder, f"{filename}.pickle")

    shortName = file.replace(paths.EASYFEA_DIR, "")
    error = f"{shortName} does not exist"
    assert paths.exists(file), error

    with open(file, "rb") as f:
        obj = pickle.load(f)

    return obj


# ----------------------------------------------
# Strain and stress results
# ----------------------------------------------


def _Field_per_groupElem(
    field_e_pg: Callable[..., FeArray.FeArrayALike], list_groupElem: list
) -> FeArray.FeArrayALike | dict:
    """``field_e_pg(groupElem)`` as an ``FeArray`` on one group, ``{groupElem: FeArray}`` on several."""
    if len(list_groupElem) == 1:
        return field_e_pg(list_groupElem[0])
    return {groupElem: field_e_pg(groupElem) for groupElem in list_groupElem}


def __Result_e_pg(field_e_pg: FeArray.FeArrayALike, result: str) -> _types.FloatArray:
    """(Ne, nPg, …) ``result`` of a (Ne, nPg, 6) Kelvin–Mandel strain or stress field: a component, ``vm``, or the whole field."""
    assert (
        isinstance(field_e_pg, FeArray)
        and field_e_pg._ndim == 1
        and field_e_pg.shape[-1] == 6
    ), "must be a (Ne, nPg, 6) FeArray"
    values = _kelvin_mandel.components(np.asarray(field_e_pg))
    if result in values:
        return values[result]
    if result == "vm":
        xx, yy, zz, yz, xz, xy = (values[name] for name in _kelvin_mandel.ORDER)
        return np.sqrt(
            0.5
            * (
                (xx - yy) ** 2
                + (yy - zz) ** 2
                + (zz - xx) ** 2
                + 6 * (xy**2 + yz**2 + xz**2)
            )
        )
    if result in _TENSORS:
        return np.stack(list(values.values()), -1)
    raise ValueError(
        f"result must be in [{', '.join(values)}, vm, Strain, Stress, Green-Lagrange, Piola-Kirchhoff]"
    )


_TENSORS = ("Strain", "Stress", "Green-Lagrange", "Piola-Kirchhoff")


class _HasZz(Protocol):
    """A model that says whether its out-of-plane stress and strain are defined."""

    @property
    def dim(self) -> int: ...

    @property
    def has_sigma3d(self) -> bool: ...

    @property
    def has_epsilon3d(self) -> bool: ...


def __Names(prefix: str, dim: int, tensor: str, hasZz: bool) -> list[str]:
    components = [_kelvin_mandel.ORDER[i] for i in _kelvin_mandel.IDX[dim]]
    if dim == 2:
        if not hasZz:
            return [prefix + c for c in components]
        components.insert(2, "zz")
    return [*(prefix + c for c in components), f"{prefix}vm", tensor]


def Stress_names(model: _HasZz, tensor: str = "Stress") -> list[str]:
    """Stress results of ``model``: the components ``Sxx``…, ``Svm`` and the whole 6-component ``tensor``; in 2D without ``has_sigma3d``, only ``Sxx``, ``Syy``, ``Sxy``."""
    return __Names("S", model.dim, tensor, model.has_sigma3d)


def Strain_names(model: _HasZz, tensor: str = "Strain") -> list[str]:
    """Strain results of ``model``, as `Stress_names`; ``Evm`` is the von Mises formula on ε, √(3/2 e:e), not the equivalent strain √(2/3 e:e)."""
    return __Names("E", model.dim, tensor, model.has_epsilon3d)


def Result_strain_or_stress_field_e(
    field: FeArray.FeArrayALike | dict,
    result: str,
) -> _types.FloatArray:
    """Per-element ``result`` of a strain/stress ``field`` — one ``FeArray`` or ``{groupElem: FeArray}`` concatenated in its order — Gauss points averaged; ``result`` a name of `Stress_names`/`Strain_names`."""
    key = result if result in _TENSORS else result[1:]
    fields = field.values() if isinstance(field, dict) else [field]
    return np.concatenate(
        [__Result_e_pg(field_e_pg, key).mean(1) for field_e_pg in fields]
    )
