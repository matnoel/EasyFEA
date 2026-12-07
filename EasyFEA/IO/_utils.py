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


def _Get_space_coord(
    simu: "_Simu",
    problemType: "ProblemType",
    coord: _types.FloatArray,
    deformFactor: float = 0.0,
) -> _types.FloatArray:
    """Coordinates of every node of ``problemType``'s space, deformed as ``coord``, the mesh's from `_Init_obj`: the nodes the space adds move with ``problemType`` when it is a displacement."""
    space = simu._get_function_space(problemType)
    spaceCoord = space.coord.copy()
    Nn = coord.shape[0]
    spaceCoord[:Nn] = coord
    dof_n = simu.get_num_dofs_per_node(problemType)
    if deformFactor != 0 and spaceCoord.shape[0] > Nn and dof_n == simu.dim:
        u = space.get_node_values(simu._get_u(problemType), dof_n)
        spaceCoord[Nn:, :dof_n] += u.reshape(-1, dof_n)[Nn:] * np.abs(deformFactor)
    return spaceCoord


def _Sampled_iterations(Niter: int, N: int) -> _types.IntArray:
    """At most `N` of `Niter` saved iterations, evenly spread, the first and last included."""
    return np.linspace(0, Niter - 1, min(Niter, N), dtype=int)


def _Check_gathered(simu: _Simu, name: str) -> None:
    """Raises unless ``simu`` holds the whole mesh: run by rank 0 alone, ``name`` would hang on the collectives of a partitioned simulation's results."""
    if not simu.is_gathered:
        raise ValueError(
            f"Under MPI, {name} needs the gathered simulation: call `simu._gather()` first."
        )


@singledispatch
def _Init_obj(
    obj: _Simu | Mesh | _GroupElem, deformFactor: float = 0.0
) -> tuple[_Simu | None, Mesh, _types.FloatArray, int]:
    """Returns (simu, mesh, coord, inDim) from an ojbect that could be either a _Simu, a Mesh or a _GroupElem object.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        An object that contain the mesh
    deformFactor : float, optional
        the factor used to deform the mesh, by default 0.0

    Returns
    -------
    tuple[_Simu|None, Mesh, ndarray, int]
        (simu, mesh, coord, inDim)
    """
    raise NotImplementedError(
        "obj must be a simulation, a mesh or a group of elements."
    )


@_Init_obj.register
def _(obj: _Simu, deformFactor: float = 0.0):
    simu = obj
    mesh = simu.mesh
    u = simu.results_displacement_matrix()
    coord: _types.FloatArray = mesh.coord + u * np.abs(deformFactor)
    return simu, mesh, coord, simu.in_dim


@_Init_obj.register
def _(obj: Mesh, deformFactor: float = 0.0):
    simu = None
    mesh = obj
    coord = mesh.coord
    inDim = mesh.in_dim
    return simu, mesh, coord, inDim


@_Init_obj.register
def _(obj: _GroupElem, deformFactor: float = 0.0):
    simu = None
    mesh = Mesh({obj.elem_type: obj})
    coord = mesh.coord
    inDim = mesh.in_dim
    return simu, mesh, coord, inDim


def _Get_values(
    simu: _Simu | None,
    mesh: Mesh,
    result: str | _types.AnyArray,
    nodeValues=True,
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
        Must be included in simu.Get_Results() or be a numpy array of size (Nn, Ne).
    nodeValues : bool, optional
        Displays result on nodes; otherwise, displays it on elements. Default is True.

    Returns
    -------
    _types.AnyArray
        values
    """

    Ne = mesh.num_elements
    Nn = mesh.num_nodes

    if isinstance(result, str):
        if simu is None:
            raise Exception(
                "obj is a mesh, so the result must be an array of dimension Nn or Ne"
            )
        values = simu.result(result, nodeValues)  # Retrieve result from option
        if not isinstance(values, np.ndarray):
            return None  # type: ignore [return-value]

    elif isinstance(result, np.ndarray):
        values = result
        size = result.shape[0]
        if size not in [Ne, Nn]:
            raise Exception("Must be an array of dimension Nn or Ne")
        else:
            if size == mesh.num_elements and nodeValues:
                # calculate nodal values for element values
                values = mesh.get_node_values(result)
            elif size == mesh.num_nodes and not nodeValues:
                # several element groups can share the main dimension (e.g. QUAD4 + TRI3); the per-group mean over nPe collapses the ragged element axis so the result concatenates in get_list_group_elem(dim) order (matching mesh.num_elements)
                values = np.concatenate(
                    [
                        np.mean(groupElem.locates_sol_e(result), 1)
                        for groupElem in mesh.get_list_group_elem(mesh.dim)
                    ]
                )
    elif result is None:
        return None
    else:
        raise Exception("result must be a string or an array")

    return values  # type: ignore [return-value]
