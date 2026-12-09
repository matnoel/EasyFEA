# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Helpers shared by the IO and Viz front-ends."""

from __future__ import annotations
from functools import singledispatch
import numpy as np

from ..utilities import _types
from ..fem import Mesh, _GroupElem
from ..simulations._simu import ProblemType, _Simu


def _get_space_coord(
    simu: "_Simu",
    problem_type: "ProblemType",
    coord: _types.FloatArray,
    deform_factor: float = 0.0,
) -> _types.FloatArray:
    """Coordinates of every node of ``problem_type``'s space, deformed as ``coord``, the mesh's from `_init_obj`: the nodes the space adds move with ``problem_type`` when it is a displacement."""
    space = simu._get_function_space(problem_type)
    space_coord = space.coord.copy()
    nn = coord.shape[0]
    space_coord[:nn] = coord
    dpn = simu.get_num_dofs_per_node(problem_type)
    if deform_factor != 0 and space_coord.shape[0] > nn and dpn == simu.dim:
        u = space.get_node_values(simu._get_u(problem_type), dpn)
        space_coord[nn:, :dpn] += u.reshape(-1, dpn)[nn:] * np.abs(deform_factor)
    return space_coord


def _get_sampled_iterations(num_iterations: int, num_samples: int) -> _types.IntArray:
    """At most `num_samples` of `num_iterations` saved iterations, evenly spread, the first and last included."""
    return np.linspace(
        0, num_iterations - 1, min(num_iterations, num_samples), dtype=int
    )


def _check_gathered(simu: _Simu, name: str) -> None:
    """Raises unless ``simu`` holds the whole mesh: run by rank 0 alone, ``name`` would hang on the collectives of a partitioned simulation's results."""
    if not simu.is_gathered:
        raise ValueError(
            f"Under MPI, {name} needs the gathered simulation: call `simu._gather()` first."
        )


@singledispatch
def _init_obj(
    obj: _Simu | Mesh | _GroupElem, deform_factor: float = 0.0
) -> tuple[_Simu | None, Mesh, _types.FloatArray, int]:
    """Returns (simu, mesh, coord, inDim) from an ojbect that could be either a _Simu, a Mesh or a _GroupElem object.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        An object that contain the mesh
    deform_factor : float, optional
        the factor used to deform the mesh, by default 0.0

    Returns
    -------
    tuple[_Simu|None, Mesh, ndarray, int]
        (simu, mesh, coord, inDim)
    """
    raise NotImplementedError(
        "obj must be a simulation, a mesh or a group of elements."
    )


@_init_obj.register
def _(obj: _Simu, deform_factor: float = 0.0):
    simu = obj
    mesh = simu.mesh
    u = simu.get_results_displacement_matrix()
    coord: _types.FloatArray = mesh.coord + u * np.abs(deform_factor)
    return simu, mesh, coord, simu.in_dim


@_init_obj.register
def _(obj: Mesh, deform_factor: float = 0.0):
    simu = None
    mesh = obj
    coord = mesh.coord
    in_dim = mesh.in_dim
    return simu, mesh, coord, in_dim


@_init_obj.register
def _(obj: _GroupElem, deform_factor: float = 0.0):
    simu = None
    mesh = Mesh({obj.elem_type: obj})
    coord = mesh.coord
    in_dim = mesh.in_dim
    return simu, mesh, coord, in_dim


def _get_values(
    simu: _Simu | None,
    mesh: Mesh,
    result: str | _types.AnyArray,
    at_nodes=True,
) -> _types.AnyArray:
    """Retrieves values and ensures compatibility with the mesh.

    Parameters
    ----------
    simu : _Simu | None
        Simulation (can be set to None).
    mesh : Mesh
        Mesh used to display the result.
    result : str | _types.AnyArray
        Result you want to display.
        Must be included in simu.get_results_available() or be a numpy array of size (nn, ne).
    at_nodes : bool, optional
        Displays result on nodes; otherwise, displays it on elements. Default is True.

    Returns
    -------
    _types.AnyArray
        values
    """

    ne = mesh.num_elements
    nn = mesh.num_nodes

    if isinstance(result, str):
        if simu is None:
            raise Exception(
                "obj is a mesh, so the result must be an array of dimension nn or ne"
            )
        values = simu.get_result(result, at_nodes)  # Retrieve result from option
        if not isinstance(values, np.ndarray):
            return None  # type: ignore [return-value]

    elif isinstance(result, np.ndarray):
        values = result
        size = result.shape[0]
        if size not in [ne, nn]:
            raise Exception("Must be an array of dimension nn or ne")
        else:
            if size == mesh.num_elements and at_nodes:
                # calculate nodal values for element values
                values = mesh.get_node_values(result)
            elif size == mesh.num_nodes and not at_nodes:
                # several element groups can share the main dimension (e.g. QUAD4 + TRI3); the per-group mean over npe collapses the ragged element axis so the result concatenates in get_list_group_elem(dim) order (matching mesh.num_elements)
                values = np.concatenate(
                    [
                        np.mean(group_elem.locate_sol(result), 1)
                        for group_elem in mesh.get_list_group_elem(mesh.dim)
                    ]
                )
    elif result is None:
        return None
    else:
        raise Exception("result must be a string or an array")

    return values  # type: ignore [return-value]
