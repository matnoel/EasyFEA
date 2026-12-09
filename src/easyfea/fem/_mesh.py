# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Mesh module.\n
This class allows you to manipulate different groups of elements.\n
These element groups are used to construct finite element matrices.\n
A hexahedral mesh (HEXA8) uses :\n
- POINT (dim=0)
- SEG2 (dim=1)
- QUAD4 (dim=2)
- HEXA8 (dim=3)"""

import os
import copy
import pickle
import tempfile
from typing import Any, Callable, NamedTuple, Sequence, TYPE_CHECKING

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

# utilities
from ..utilities import terminal, paths, Tic, _types
from ..utilities._observers import Observable
from ..utilities import mpi

from ..utilities._cache import cache_computed_values, cached_computed_values

# fem
from ._utils import ElemType, MatrixType
from ._function_space import _FunctionSpace

if TYPE_CHECKING:
    from ._group_elem import _GroupElem
    from ..simulations.problem._problem_type import ProblemType

# others
if TYPE_CHECKING:
    from ..geoms import Line, Domain, Circle
from ..geoms import Point, rotate, mirror, normalize, compute_angle_between


class AmbiguousGroupError(Exception):
    """Raised when a single-group accessor (group_elem, connect, ne, npe, elem_type) is used on a mesh that has several element groups of the same dimension. Iterate mesh.get_list_group_elem(dim) instead."""


class _GroupPart(NamedTuple):
    """A rank's owned share of a group, in global ids."""

    group_class: type
    """A beam's, say."""
    gmsh_id: int
    elements: _types.IntArray
    """The owned elements."""
    connect: _types.IntArray
    tags: dict[str, tuple[_types.IntArray, _types.IntArray]]
    """By tag: the nodes it holds of the tag, its owned elements of the tag."""


class _MeshPart(NamedTuple):
    """A rank's owned share of a mesh, in global ids."""

    nodes: _types.IntArray
    """Global ids of the nodes it holds, ghosts included."""
    coord: _types.FloatArray
    """Their coordinates (nn, 3)."""
    groups: dict[ElemType, _GroupPart]
    orders: dict["ProblemType", int]
    """Order of each problem type's space not isoparametric."""


class Mesh(Observable):
    """Mesh class that contains several _GroupElem instances."""

    def __init__(self, dict_group_elem: dict[ElemType, "_GroupElem"], verbosity=False):
        """Creates the mesh.

        Parameters
        ----------
        dict_group_elem : dict[ElemType, _GroupElem]
            dictionary of element group
        verbosity : bool, optional
            the mesh can write in the terminal, by default True
        """

        assert len(dict_group_elem) > 0, "dict_group_elem is empty."
        # all groups must share the same global node numbering (one common nn)
        assert (
            len({group_elem.num_nodes for group_elem in dict_group_elem.values()}) == 1
        ), "All element groups must share the same coordinates (common nn)."
        self.__dict_group_elem = dict_group_elem

        self.__dim = -1
        # Set the default element group.
        for group_elem in dict_group_elem.values():
            self.__dim = max(self.__dim, group_elem.dim)

        self.__verbosity = verbosity
        """the mesh can write in the terminal"""

        self.__has_warned_selection = False
        """`Nodes_*` already warned about the nodes the geometry misses"""

        self.__dict_function_space: dict["ProblemType", _FunctionSpace] = {}
        """space of each problem type not isoparametric, on the complete Lagrange elements set by `_with_function_space`"""

        if self.__verbosity:
            print(self)

    def _reset_matrix(self) -> None:
        """Resets matrices for each group_elem"""
        [group_elem._init_matrix() for group_elem in self.get_list_group_elem()]  # type: ignore [func-returns-value]

    def __str__(self) -> str:
        """Returns a string representation of the mesh."""
        list_group_elem = self.get_list_group_elem(self.dim)
        list_elem_type = [group_elem.elem_type for group_elem in list_group_elem]
        text = f"elem_type: {'+'.join(list_elem_type)}"

        list_ne = [str(group_elem.num_elements) for group_elem in list_group_elem]
        on_rank = (
            "" if not self.is_partitioned else f" (rank {mpi.RANK}, ghosts included)"
        )
        text += f"\nNe{on_rank}: {'+'.join(list_ne)}"
        text += f"\nNn: {self.num_nodes}"
        return text

    def get_list_group_elem(self, dim=None) -> list["_GroupElem"]:
        """Returns the list of mesh element groups.

        Parameters
        ----------
        dim : int, optional
            The dimension of elements to retrieve, by default None (uses the main mesh dimension).

        Returns
        -------
        list[_GroupElem]
            A list of _GroupElem objects with the specified dimension.
        """
        if dim is None:
            dim = self.__dim

        list_group_elem = [
            group_elem
            for group_elem in self.__dict_group_elem.values()
            if group_elem.dim == dim
        ]
        list_group_elem.reverse()  # stable order (consumers index into this list)

        return list_group_elem

    @property
    def dict_group_elem(self) -> dict[ElemType, "_GroupElem"]:
        """dictionary containing all the element groups in the mesh"""
        return self.__dict_group_elem

    @property
    def group_elem(self) -> "_GroupElem":
        """main group element"""
        list_group_elem = self.get_list_group_elem(self.dim)
        if len(list_group_elem) > 1:
            raise AmbiguousGroupError(
                f"Mesh has several groups of dimension {self.dim}; "
                "iterate mesh.get_list_group_elem(dim) instead."
            )
        return list_group_elem[0]

    @property
    def elem_type(self) -> ElemType:
        """mesh element type"""
        return self.group_elem.elem_type

    @property
    def num_elements(self) -> int:
        """number of elements in the mesh.\n
        When several element groups share the main dimension, this is the total number of elements across those groups (concatenation order = get_list_group_elem(dim)).
        """
        return int(
            sum(group_elem.num_elements for group_elem in self.get_list_group_elem())
        )

    @property
    def num_nodes(self) -> int:
        """number of nodes in the mesh"""
        # coords are shared across all groups, so nn is group-independent
        return next(iter(self.dict_group_elem.values())).num_nodes

    @property
    def dim(self):
        """mesh dimension"""
        return self.__dim

    @property
    def in_dim(self) -> int:
        """dimension in which the mesh lies, read from the current coordinates.\n
        A 2D mesh can be oriented in a 3D space."""
        return max(group_elem.in_dim for group_elem in self.dict_group_elem.values())

    def _get_realistic_vector_magnitude(self, coef=0.1) -> float:
        """Returns a realistic vector magnitude based on the mesh size.

        Parameters
        ----------
        coef : float, optional
            coef used to scale the average distance between the coordinates and the center, by default 0.1
        """

        dist = np.linalg.norm(self.coord - self.center, axis=1).max()
        magnitude = 1 if dist == 0 else dist * coef
        return magnitude

    def copy(self):
        new_mesh = copy.deepcopy(self)
        return new_mesh

    @staticmethod
    def merge(
        list_mesh: "list[Mesh]",
        construct_unique_elements: bool = True,
        merge_points: bool = True,
        merge_points_tol: float = 1e-12,
        return_mapping: bool = False,
    ) -> "Mesh | tuple[Mesh, list[_types.IntArray]]":
        """Merges EasyFEA meshes into a single mesh.

        This is a static method: call it as ``Mesh.merge([mesh1, mesh2, ...])``. Element and node tags are carried per element type; tags sharing a name across meshes are united.

        Parameters
        ----------
        list_mesh : list[Mesh]
            Meshes to merge.
        construct_unique_elements : bool, optional
            Remove duplicate elements after merging, by default True.
        merge_points : bool, optional
            Merge coincident nodes across meshes, by default True.
            Set to False to skip the KDTree search and simply concatenate
            coordinate arrays (faster when meshes are known to be disjoint).
        merge_points_tol : float, optional
            Absolute distance below which two points are considered identical
            and merged, by default 1e-12.
            Ignored when ``merge_points=False``.
        return_mapping : bool, optional
            If True, also return the node mapping as a list of integer arrays,
            one per input mesh. ``mapping[i][j]`` is the index of node ``j``
            from ``list_mesh[i]`` in the merged mesh, by default False.

        Returns
        -------
        Mesh
            The merged mesh.
        mapping : list[np.ndarray], only when ``return_mapping=True``
            ``mapping[i]`` maps each node index of ``list_mesh[i]`` to its
            index in the merged mesh.

        Raises
        ------
        ValueError
            If a mesh is partitioned: it holds one rank's nodes in local ids,
            so gather it first.
        """
        from ._group_elem import GroupElemFactory

        assert len(list_mesh) >= 1, "list_mesh must contain at least one mesh."
        if any(mesh.is_partitioned for mesh in list_mesh):
            raise ValueError(
                "Merge needs whole meshes: a partitioned mesh holds one rank's nodes in local ids, gather it first."
            )

        if len(list_mesh) == 1:
            if return_mapping:
                return list_mesh[0], [np.arange(list_mesh[0].group_elem.num_nodes)]
            return list_mesh[0]

        # Step 1: collect coords once per mesh (mesh.coord reconstructs each call)
        coords = [mesh.coord for mesh in list_mesh]
        sizes = np.fromiter((c.shape[0] for c in coords), dtype=int, count=len(coords))
        offsets = np.concatenate(([0], np.cumsum(sizes[:-1])))
        all_coords: _types.FloatArray = np.vstack(coords)
        N = all_coords.shape[0]

        # Step 2: deduplicate points — cKDTree + connected components
        # Relative tolerance (fraction of bbox diagonal) matches vtkAppendFilter semantics.
        if merge_points:
            pairs: _types.IntArray = cKDTree(all_coords).query_pairs(
                merge_points_tol, output_type="ndarray"
            )

            if len(pairs):
                rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
                cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
                graph = sp.csr_matrix(
                    (np.ones(len(rows), dtype=bool), (rows, cols)), shape=(N, N)
                )
                _, labels = connected_components(graph, directed=False)
            else:
                labels = np.arange(N)

            _, first_in_component = np.unique(labels, return_index=True)
            new_coords = all_coords[first_in_component]
            old_to_new: _types.IntArray = labels
        else:
            new_coords = all_coords
            old_to_new = np.arange(N)

        # Step 3: remap connectivity and tags per element type, same-named tags united
        dict_connects: dict[ElemType, list] = {}
        dict_nodes_tags: dict[ElemType, dict[str, list]] = {}
        dict_elements_tags: dict[ElemType, dict[str, list]] = {}
        for mesh, off in zip(list_mesh, offsets):
            for elem_type, group_elem in mesh.dict_group_elem.items():
                connects = dict_connects.setdefault(elem_type, [])
                elem_offset = sum(len(c) for c in connects)
                connects.append(old_to_new[group_elem.connect + off])
                nodes_tags = dict_nodes_tags.setdefault(elem_type, {})
                for tag, nodes in group_elem._dict_nodes_tags.items():
                    nodes_tags.setdefault(tag, []).append(old_to_new[nodes + off])
                elements_tags = dict_elements_tags.setdefault(elem_type, {})
                for tag, elements in group_elem._dict_elements_tags.items():
                    elements_tags.setdefault(tag, []).append(elements + elem_offset)

        # Step 4: optionally remove duplicate elements, then build GroupElems
        dict_group_elem: dict[ElemType, _GroupElem] = {}
        for elem_type, connects_list in dict_connects.items():
            connect: _types.IntArray = np.vstack(connects_list)
            old_to_kept = np.arange(len(connect))
            if construct_unique_elements:
                connect_sorted = np.sort(connect, axis=1)
                connect_view = np.ascontiguousarray(connect_sorted).view(
                    np.dtype((np.void, connect.dtype.itemsize * connect.shape[1]))
                )
                _, unique_idx, old_to_kept = np.unique(
                    connect_view, return_index=True, return_inverse=True
                )
                old_to_kept = old_to_kept.ravel()
                connect = connect[unique_idx]
            group_elem = GroupElemFactory.create(elem_type, connect, new_coords)
            elements_tags = dict_elements_tags[elem_type]
            for tag, nodes in dict_nodes_tags[elem_type].items():
                elements = np.concatenate(elements_tags.get(tag, [[]])).astype(int)
                group_elem.set_tag(
                    np.unique(np.concatenate(nodes)),
                    tag,
                    np.unique(old_to_kept[elements]),
                )
            dict_group_elem[elem_type] = group_elem

        merged = Mesh(dict_group_elem)

        if return_mapping:
            mapping = [old_to_new[off : off + s] for off, s in zip(offsets, sizes)]
            return merged, mapping

        return merged

    def translate(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
    ) -> None:
        """Translates the mesh coordinates in 3D space.

        Parameters
        ----------
        dx : float, optional
            translation along the x-axis, by default 0.0
        dy : float, optional
            translation along the y-axis, by default 0.0
        dz : float, optional
            translation along the z-axis, by default 0.0
        """
        old_coord = self.coord
        new_coord = old_coord + np.array([dx, dy, dz])
        self.coord = new_coord

    def rotate(
        self,
        theta: float,
        center: _types.Coords = (0, 0, 0),
        direction: _types.Coords = (0, 0, 1),
    ) -> None:
        """Rotates the mesh coordinates around an axis defined by a center and a direction.

        Parameters
        ----------
        theta : float
            rotation angle [deg]
        center : _types.Coords, optional
            point on the rotation axis, by default (0,0,0)
        direction : _types.Coords, optional
            unit vector defining the rotation axis, by default (0,0,1) (z-axis)
        """
        old_coord = self.coord
        new_coord = rotate(old_coord, theta, center, direction)
        self.coord = new_coord

    def mirror(
        self,
        point: _types.Coords = (0, 0, 0),
        n: _types.Coords = (1, 0, 0),
    ) -> None:
        """Reflects the mesh coordinates through a plane defined by a point and a normal vector.

        Parameters
        ----------
        point : _types.Coords, optional
            a point on the reflection plane, by default (0,0,0)
        n : _types.Coords, optional
            normal vector to the reflection plane, by default (1,0,0) (yz-plane)
        """
        old_coord = self.coord
        new_coord = mirror(old_coord, point, n)
        self.coord = new_coord

    @property
    def nodes(self) -> _types.IntArray:
        """mesh nodes (union of the nodes used by every main-dimension element group)"""
        return np.unique(
            np.concatenate(
                [group_elem.nodes for group_elem in self.get_list_group_elem()]
            )
        )

    @property
    def global_nodes(self) -> _types.IntArray:
        """Global id of each node (nn,), sorted, read-only; `arange(nn)` when the mesh was never partitioned. `values[mesh.global_nodes]` reads a whole-mesh nodal file (fibres, contractility) on the rank's nodes."""
        global_nodes = next(iter(self.__dict_group_elem.values()))._global_nodes
        if global_nodes is None:
            global_nodes = np.arange(self.num_nodes)
            global_nodes.flags.writeable = False
        return global_nodes

    @property
    def coord(self) -> _types.FloatArray:
        """nodes coordinates matrix (nn, 3); under MPI the rank's nodes, ghosts included."""
        coord = np.zeros((self.num_nodes, 3), dtype=float)
        for group_elem in self.dict_group_elem.values():
            coord[group_elem.nodes] = group_elem.coord
        return coord

    @coord.setter
    def coord(self, coord: _types.FloatArray) -> None:
        for group_elem in self.dict_group_elem.values():
            group_elem.coord = coord
        # the added nodes of the spaces move with the geometry, their numbering stays
        for space in self.__dict_function_space.values():
            space._update_coord()
        self._notify("The mesh has been modified")

    @property
    def connect(self) -> _types.IntArray:
        """connectivity matrix (ne, npe)"""
        return self.group_elem.connect

    def _gather(self) -> "Mesh | None":
        """The whole mesh on rank 0, assembled from every rank's owned part; None on the other ranks, `self` when this rank holds it whole. Collective on `comm`."""
        comm = self.comm
        if comm is None:
            return self
        parts = mpi.gather(self._get_owned_part(), comm)
        return None if parts is None else Mesh._get_assembled(parts, self.__verbosity)

    def _get_owned_part(self) -> "_MeshPart":
        """The elements this rank owns and the nodes it holds, in global ids, from which `_get_assembled` builds the whole mesh."""
        global_nodes = self.global_nodes
        groups = {}
        for elem_type, group_elem in self.__dict_group_elem.items():
            owned = np.zeros(group_elem.num_elements, dtype=bool)
            owned[mpi._get_owned(group_elem._element_owners, group_elem.rank)] = True
            global_elements = group_elem._global_elements
            element_tags = group_elem._dict_elements_tags
            tags = {}
            for tag, nodes in group_elem._dict_nodes_tags.items():
                elements = element_tags.get(tag, np.empty(0, dtype=int))
                elements = global_elements[elements[owned[elements]]]
                tags[tag] = (global_nodes[nodes], elements)
            groups[elem_type] = _GroupPart(
                type(group_elem),
                group_elem.gmsh_id,
                global_elements[owned],
                global_nodes[group_elem.connect[owned]],
                tags,
            )
        return _MeshPart(
            global_nodes,
            self.coord,
            groups,
            self.__get_orders(),
        )

    @staticmethod
    def _get_assembled(parts: list["_MeshPart"], verbosity: bool = False) -> "Mesh":
        """The whole mesh, numbered by global id, from the owned parts of every rank (`_get_owned_part`), those of a live run or of its saved partitions."""
        nn = 1 + max(int(part.nodes.max(initial=-1)) for part in parts)
        coordinates = mpi._place_rows([(part.nodes, part.coord) for part in parts], nn)
        dict_group_elem = {}
        # a rank's partition may miss a group or a tag (e.g. a boundary it does not touch)
        elem_types = dict.fromkeys(e for part in parts for e in part.groups)
        for elem_type in elem_types:
            list_group_part = [
                part.groups[elem_type] for part in parts if elem_type in part.groups
            ]
            first = list_group_part[0]
            rows = [(group.elements, group.connect) for group in list_group_part]
            ne = 1 + max(
                int(group.elements.max(initial=-1)) for group in list_group_part
            )
            connect = mpi._place_rows(rows, ne)
            group_elem = first.group_class(first.gmsh_id, connect, coordinates)
            for tag in dict.fromkeys(
                t for group in list_group_part for t in group.tags
            ):
                nodes, elements = (
                    np.unique(
                        np.concatenate(
                            [
                                group.tags[tag][i]
                                for group in list_group_part
                                if tag in group.tags
                            ]
                        )
                    )
                    for i in (0, 1)
                )
                group_elem.set_tag(nodes, tag, elements)
            dict_group_elem[elem_type] = group_elem
        mesh = Mesh(dict_group_elem, verbosity)
        for problem_type, order in parts[0].orders.items():
            mesh.__set_function_space(problem_type, order)
        return mesh

    @property
    def verbosity(self) -> bool:
        """the mesh can write in the terminal"""
        return self.__verbosity

    def get_connectivity_matrix(self) -> sp.csr_matrix:
        """Sparse matrix (nn, ne) of zeros and ones with ones when the node has the element such that:\n
        values_n = connect_n_e * values_e\n
        (nn,1) = (nn,ne) * (ne,1)\n
        When several element groups share the main dimension, their matrices are horizontally stacked following get_list_group_elem(dim) order.
        """
        list_group_elem = self.get_list_group_elem()
        if len(list_group_elem) == 1:
            return list_group_elem[0].get_connectivity_matrix()
        return sp.hstack(
            [group_elem.get_connectivity_matrix() for group_elem in list_group_elem],
            format="csr",
        )

    def get_assembly(self, num_dofs_per_node: int) -> _types.IntArray:
        """Returns assembly matrix for specified num_dofs_per_node (ne, npe*num_dofs_per_node)"""
        return self.group_elem.get_assembly(num_dofs_per_node)

    def _get_function_space(
        self, problem_type: "ProblemType | None" = None
    ) -> _FunctionSpace:
        """Function space of ``problem_type``: the one `_with_function_space` chose, else the isoparametric one on the mesh nodes, shared by every problem type and the fields at the mesh nodes (``None``)."""
        space = self.__dict_function_space.get(problem_type)  # type: ignore[arg-type]
        return self.__get_isoparametric_space() if space is None else space

    @cache_computed_values
    def __get_isoparametric_space(self) -> _FunctionSpace:
        groups = {
            group_elem: group_elem for group_elem in self.dict_group_elem.values()
        }
        return _FunctionSpace(np.arange(self.num_nodes), groups)

    def _get_lists_group_elem(self, dim: int) -> list[list["_GroupElem"]]:
        """The mesh's groups of dimension ``dim``, then those of each space not isoparametric, every list in the same order."""
        return [
            self.get_list_group_elem(dim),
            *(
                space.get_list_group_elem(dim)
                for space in self.__dict_function_space.values()
            ),
        ]

    def _with_function_space(self, problem_type: "ProblemType", order: int) -> "Mesh":
        """New mesh on which ``problem_type`` lives on the complete Lagrange elements of ``order`` (TETRA4 + PRISM6, 2 → TETRA10 + PRISM18; QUAD8, 2 → QUAD9); below the geometry's order, the field integrates on the chord; geometry copied, observers and caches not. Collective on a partitioned mesh."""
        # the copies start with an empty cache instead of a copy of these
        memo: dict[int, Any] = {
            id(cached_computed_values(group_elem)): {}
            for group_elem in self.__dict_group_elem.values()
        }
        mesh = Mesh(copy.deepcopy(self.__dict_group_elem, memo), self.__verbosity)
        mesh.__dict_function_space = copy.deepcopy(self.__dict_function_space, memo)
        mesh.__set_function_space(problem_type, order)
        return mesh

    def __set_function_space_from_data(
        self, problem_type: "ProblemType", data: tuple
    ) -> None:
        """Puts ``problem_type`` on the space `_FunctionSpace._get_data` saved, in place; the mesh just loaded."""
        self.__dict_function_space[problem_type] = _FunctionSpace._from_data(self, data)

    def __get_function_spaces_data(self) -> dict["ProblemType", tuple]:
        """The data `__set_function_space_from_data` restores each non-isoparametric space from."""
        return {
            problem_type: space._get_data()
            for problem_type, space in self.__dict_function_space.items()
        }

    def __set_function_space(self, problem_type: "ProblemType", order: int) -> None:
        """Puts ``problem_type`` on the complete Lagrange elements of ``order``, or back on the groups (iso) when they are those."""
        space = _FunctionSpace._create_partner_groups(self, order)
        if space is None:
            self.__dict_function_space.pop(problem_type, None)
        else:
            self.__dict_function_space[problem_type] = space

    def __get_orders(self) -> dict["ProblemType", int]:
        """Order of each problem type's space not isoparametric, from which it is rebuilt on another mesh of the same groups."""
        return {
            problem_type: space.order
            for problem_type, space in self.__dict_function_space.items()
        }

    @property
    def is_partitioned(self) -> bool:
        """Whether the ranks share this mesh; False when this rank holds it whole (serial, gathered)."""
        return next(iter(self.__dict_group_elem.values())).is_partitioned

    @is_partitioned.setter
    def is_partitioned(self, value: bool) -> None:
        list_group_elem = list(self.__dict_group_elem.values())
        for space in self.__dict_function_space.values():
            list_group_elem += [
                group_elem
                for dim in range(4)
                for group_elem in space.get_list_group_elem(dim)
            ]
        assert not value or all(
            group_elem._global_nodes is not None for group_elem in list_group_elem
        ), "Only a rank's partition is shared by the ranks."
        for group_elem in list_group_elem:
            group_elem.is_partitioned = value

    @property
    def comm(self):
        """Communicator of the ranks sharing this mesh, None when this rank holds it whole: reduce with `mpi.reduce_sum(value, mesh.comm)`."""
        return mpi.COMM if self.is_partitioned else None

    def _sum_on_owned_elements_e(
        self, list_values_e: Sequence[_types.FloatArray], dim: int | None = None
    ) -> _types.FloatArray:
        """Sum of one (ne, ...) array per group of dimension `dim`, each element counted once over the ranks; collective on `comm`."""
        local: _types.FloatArray = np.zeros(())
        for group_elem, values_e in zip(
            self.get_list_group_elem(dim), list_values_e, strict=True
        ):
            # one reduction: a rank may hold no element of a group
            owners, rank = group_elem._element_owners, group_elem.rank
            local = local + mpi.sum_owned(values_e, owners, rank, None)
        return mpi.reduce_sum(local, self.comm)

    def __get_measure(self, dim: int) -> float:
        """Length, area or volume of the groups of dimension `dim`."""
        list_measure_e = [
            group_elem.element_measures for group_elem in self.get_list_group_elem(dim)
        ]
        return float(self._sum_on_owned_elements_e(list_measure_e, dim))

    @property
    def length(self) -> float:
        """total length of the mesh. Collective on `comm`."""
        if self.dim < 1:
            return None  # type: ignore [return-value]
        return self.__get_measure(1)

    @property
    def area(self) -> float:
        """total area of the mesh. Collective on `comm`."""
        if self.dim < 2:
            return None  # type: ignore [return-value]
        return self.__get_measure(2)

    @property
    def volume(self) -> float:
        """total volume of the mesh. Collective on `comm`."""
        if self.dim != 3:
            return None  # type: ignore [return-value]
        return self.__get_measure(3)

    @property
    def center(self) -> _types.FloatArray:
        """center of mass / barycenter / inertia center. MPI: of this rank's partition, ghosts included."""
        moments = sum(
            group_elem._get_moments().sum(axis=0)
            for group_elem in self.get_list_group_elem()
        )
        return moments[1:] / moments[0]  # type: ignore [index]

    def get_normals(
        self,
        nodes: _types.IntArray | None = None,
        displacement_matrix: _types.FloatArray | None = None,
    ) -> tuple[_types.FloatArray, _types.IntArray]:
        """Returns normal vectors and nodes belonging to the edge of the mesh.\n
        returns normals, nodes."""

        if nodes is None:
            nodes = self.nodes

        assert nodes.max() < self.num_nodes

        dim = self.dim
        list_normal = []
        list_nodes: list[int] = []  # used nodes in nodes

        # for each elements on the boundary
        for group_elem in self.get_list_group_elem(dim - 1):
            elements = group_elem.get_elements_nodes(nodes, True)

            if elements.size == 0:
                continue

            elements_nodes = np.ravel(group_elem.connect[elements])
            used_nodes = np.asarray(list(set(elements_nodes)), dtype=int)

            if used_nodes.size == 0:
                continue

            # get the normal vectors for elements
            normal_e_q = group_elem.get_normals(MatrixType.MASS, displacement_matrix)
            normal_e = normal_e_q[elements].integrate()

            # here we want to get the normal vector on the nodes
            # need to get the nodes connectivity
            connect_n_e = (
                group_elem.get_connectivity_matrix()[used_nodes, :]
                .tocsc()[:, elements]
                .tocsr()
            )
            # get the number of elements per nodes
            sum = np.ravel(connect_n_e.sum(axis=1))
            # get the normal vector on normal
            normal_n = np.einsum(
                "ni,n->ni", connect_n_e @ normal_e, 1 / sum, optimize="optimal"
            )

            # normalize vector
            normal_n = normalize(normal_n)

            # append the values on each direction and add nodes
            list_normal.append(normal_n)
            list_nodes.extend(used_nodes)

        nodes = np.asarray(list_nodes, dtype=int)
        normals = np.concatenate(list_normal, 0, dtype=float)

        return normals, nodes

    # Nodes recovery

    def __get_selection_groups(
        self, problem_type: "ProblemType | None"
    ) -> list["_GroupElem"]:
        """Main-dimension groups to select on: the geometry's, or those ``problem_type``'s space puts on them, whose nodes are the space's."""
        if problem_type is None:
            self.__warn_selection()
            return self.get_list_group_elem(self.dim)
        return self._get_function_space(problem_type).get_list_group_elem(self.dim)

    def __warn_selection(self) -> None:
        """Warns once when a space has nodes a selection on the geometry misses."""
        if not self.__has_warned_selection and any(
            space.num_coords > self.num_nodes
            for space in self.__dict_function_space.values()
        ):
            self.__has_warned_selection = True
            terminal.print_error(
                "WARNING: Nodes_* selected the geometry's nodes, but a function space adds nodes to this mesh: give problem_type= to select them too, or they stay out of the selection."
            )

    def __close_selection(
        self, nodes: _types.IntArray, problem_type: "ProblemType | None"
    ) -> _types.IntArray:
        """The selection on ``problem_type``'s space, closed over the lower-dimension elements it fully selects when that space adds nodes; collective then on a partitioned mesh."""
        space = self.__dict_function_space.get(problem_type)  # type: ignore [arg-type]
        if space is None or space.num_coords <= self.num_nodes:
            return nodes
        return space._close_selection(nodes)

    def get_nodes_where(
        self, func, problem_type: "ProblemType | None" = None
    ) -> _types.IntArray:
        """Returns nodes that meet the specified conditions.

        Parameters
        ----------
        func : function
            Function using the x, y and z nodes coordinates and returning boolean values.

            examples :\n
            \t lambda x, y, z: (x < 40) & (x > 20) & (y<10) \n
            \t lambda x, y, z: (x == 40) | (x == 50) \n
            \t lambda x, y, z: x >= 0
        problem_type : ProblemType, optional
            selects the nodes of this problem type's space instead of the geometry's, with those of the edges and faces whose vertices all meet the conditions, by default None

        Returns
        -------
        _types.IntArray
            nodes (of its space, with ``problem_type``) that meet the specified conditions.
        """
        list_group_elem = self.__get_selection_groups(problem_type)
        if len(list_group_elem) == 1:
            nodes = list_group_elem[0].get_nodes_where(func)
            return self.__close_selection(nodes, problem_type)
        all_nodes: set[int] = set()
        for group_elem in list_group_elem:
            all_nodes.update(group_elem.get_nodes_where(func).tolist())
        return self.__close_selection(
            np.array(sorted(all_nodes), dtype=int), problem_type
        )

    def get_nodes_point(
        self, *points: Point.PointALike, problem_type: "ProblemType | None" = None
    ) -> _types.IntArray:
        """Returns nodes on the point(s)."""
        nodes: set[int] = set()

        points = [
            nested_point
            for point in points
            for nested_point in (point if isinstance(point, list) else [point])
        ]

        for point in points:
            for group_elem in self.__get_selection_groups(problem_type):
                nodes = nodes.union(group_elem.get_nodes_point(point))
        return np.asarray(list(nodes), dtype=int)

    def get_nodes_line(
        self, *lines: "Line", problem_type: "ProblemType | None" = None
    ) -> _types.IntArray:
        """Returns the nodes on the line(s)."""
        nodes: set[int] = set()

        lines = [
            nested_line
            for line in lines
            for nested_line in (line if isinstance(line, list) else [line])
        ]

        for line in lines:
            for group_elem in self.__get_selection_groups(problem_type):
                nodes = nodes.union(group_elem.get_nodes_line(line))
        return np.asarray(list(nodes), dtype=int)

    def get_nodes_domain(
        self, *domains: "Domain", problem_type: "ProblemType | None" = None
    ) -> _types.IntArray:
        """Returns nodes in the domain(s)."""
        nodes: set[int] = set()

        domains = [
            nested_domain
            for domain in domains
            for nested_domain in (domain if isinstance(domain, list) else [domain])
        ]

        for domain in domains:
            for group_elem in self.__get_selection_groups(problem_type):
                nodes = nodes.union(group_elem.get_nodes_domain(domain))
        return np.asarray(list(nodes), dtype=int)

    def get_nodes_circle(
        self,
        *circles: "Circle",
        only_on_edge=True,
        problem_type: "ProblemType | None" = None,
    ) -> _types.IntArray:
        """Returns the nodes in the circle(s)."""
        nodes: set[int] = set()

        circles = [
            nested_circle
            for circle in circles
            for nested_circle in (circle if isinstance(circle, list) else [circle])
        ]

        for circle in circles:
            for group_elem in self.__get_selection_groups(problem_type):
                nodes = nodes.union(group_elem.get_nodes_circle(circle, only_on_edge))
        return self.__close_selection(np.asarray(list(nodes), dtype=int), problem_type)

    def get_nodes_cylinder(
        self,
        *circles: "Circle",
        direction: _types.Coords = (0, 0, 1),
        only_on_edge=False,
        problem_type: "ProblemType | None" = None,
    ) -> _types.IntArray:
        """Returns the nodes in the cylinder."""
        nodes: set[int] = set()

        circles = [
            nested_circle
            for circle in circles
            for nested_circle in (circle if isinstance(circle, list) else [circle])
        ]

        for circle in circles:
            for group_elem in self.__get_selection_groups(problem_type):
                nodes = nodes.union(
                    group_elem.get_nodes_cylinder(circle, direction, only_on_edge)
                )
        return self.__close_selection(np.asarray(list(nodes), dtype=int), problem_type)

    def get_elements_nodes(
        self, nodes: _types.IntArray, exclusively=True, neighbor_layer: int = 1
    ) -> _types.IntArray:
        """Returns elements that exclusively or not use the specified nodes.\n
        When several element groups share the main dimension, the returned element indices are in the global concatenated numbering (get_list_group_elem(dim) order, matching mesh.num_elements).
        """
        for _ in range(neighbor_layer):
            list_elements = []
            list_nodes_used = []
            offset = 0  # running element count to build the global numbering
            for group_elem in self.get_list_group_elem(self.dim):
                # local element indices (0..group_elem.num_elements-1) within this group
                elements_g = group_elem.get_elements_nodes(
                    nodes=nodes, exclusively=exclusively
                )
                list_elements.append(elements_g + offset)
                list_nodes_used.append(np.ravel(group_elem.connect[elements_g]))
                offset += group_elem.num_elements
            elements = np.concatenate(list_elements)
            nodes = np.unique(np.concatenate(list_nodes_used))

            if neighbor_layer > 1 and elements.size == self.num_elements:
                terminal.print_color("All the neighbors have been found.")
                break

        return elements

    def get_nodes_tags(
        self, *tags: str, problem_type: "ProblemType | None" = None
    ) -> _types.IntArray:
        """Returns nodes associated with the tags, or with ``problem_type`` the nodes of its space on them."""
        list_node: list[int] = []

        tags = [
            nested_tag
            for tag in tags
            for nested_tag in (tag if isinstance(tag, list) else [tag])
        ]

        list_group_elem = list(self.dict_group_elem.values())
        if problem_type is None:
            self.__warn_selection()
        else:
            # after the geometry's, which a rank holding no node of a tag still knows
            space = self._get_function_space(problem_type)
            for dim in range(self.dim + 1):
                list_group_elem.extend(space.get_list_group_elem(dim))

        # get dictionnary linking tags to nodes
        dict_nodes = {}
        for group_elem in list_group_elem:
            for tag, nodes in group_elem._dict_nodes_tags.items():
                if tag not in dict_nodes:
                    dict_nodes[tag] = nodes
                else:
                    concat = np.concatenate((dict_nodes[tag], nodes), axis=0)
                    dict_nodes[tag] = np.unique(concat)

        if len(dict_nodes) == 0:
            terminal.print_error(
                "There is no tags available in the mesh, so don't forget to use the '_set_physical_groups()' function before meshing your geometry with '_Meshing()' in the gmsh interface 'Gmsh_Interface'."
            )
            return np.asarray([], dtype=int)

        [list_node.extend(dict_nodes[tag]) for tag in tags]  # type: ignore [func-returns-value]
        # make sure that that the list is unique
        nodes = np.asarray(list(set(list_node)), dtype=int)

        if problem_type is None:
            return nodes
        return space.get_dof_nodes(nodes)

    def get_elements_tags(self, *tags: str) -> _types.IntArray:
        """Returns elements associated with the tag."""
        list_element: list[int] = []

        tags = [
            nested_tag
            for tag in tags
            for nested_tag in (tag if isinstance(tag, list) else [tag])
        ]

        # get dictionnary linking tags to elements
        dict_elements = self.group_elem._dict_elements_tags

        if len(dict_elements) == 0:
            terminal.print_error(
                "There is no tags available in the mesh, so don't forget to use the '_set_physical_groups()' function before meshing your geometry with '_Meshing()' in the gmsh interface 'Gmsh_Interface'."
            )
            return np.asarray([], dtype=int)

        # add elements belonging to the tags
        [list_element.extend(dict_elements[tag]) for tag in tags]  # type: ignore [func-returns-value]
        # make sure that that the list is unique
        elements = np.asarray(list(set(list_element)), dtype=int)

        return elements

    def set_tag(self, nodes: _types.IntArray, tag: str):
        """Set a tag on the nodes and elements belonging to each group of elements in the mesh."""
        for group_elem in self.__dict_group_elem.values():
            if group_elem.dim == 0:
                continue
            group_elem.set_tag(nodes, tag)
        for space in self.__dict_function_space.values():
            space._update_tags()

    def locate_sol(
        self, sol: _types.FloatArray, num_dofs_per_node: int | None = None
    ) -> _types.FloatArray:
        """Locates sol on elements, ``(ne, ...)``."""
        return self.group_elem.locate_sol(sol, num_dofs_per_node)

    def get_node_values(self, result_e: _types.FloatArray) -> _types.FloatArray:
        """Get node values from element values.\n
        The value of a node is calculated by averaging the values of the surrounding elements; under MPI exact on the owned nodes only, a ghost node missing the elements of other ranks.

        Parameters
        ----------
        mesh : Mesh
            mesh
        result_e : _types.FloatArray
            element values (ne, i)

        Returns
        -------
        _types.FloatArray
            nodes values (nn, i)
        """

        assert self.num_elements == result_e.shape[0], "Must be of size (ne,i)"

        tic = Tic()

        ne = self.num_elements
        nn = self.num_nodes

        if len(result_e.shape) == 1:
            # In this case it is a 1d vector
            # we need to reshape as
            result_e = result_e.reshape(ne, 1)
            is_dim1 = True
        else:
            is_dim1 = False

        n_cols = result_e.shape[1]

        result_n = np.zeros((nn, n_cols), dtype=float)

        # connectivity of the nodes
        connect_n_e = self.get_connectivity_matrix()[self.nodes]
        # get elements per nodes
        elements_n = np.reshape(connect_n_e.sum(axis=1), (-1, 1))

        for c in range(n_cols):
            values_e = result_e[:, c].reshape(ne, 1)
            values_n = (connect_n_e @ values_e) * 1 / elements_n
            result_n[self.nodes, c] = values_n.ravel()

        tic.tac("PostProcessing", "Element to nodes values", False)

        if is_dim1:
            return result_n.ravel()
        else:
            return result_n

    def evaluate_dofs_values_at_coordinates(
        self,
        coordinates_n: _types.FloatArray,
        dofs_values: _types.FloatArray,
        problem_type: "ProblemType | None" = None,
    ) -> _types.FloatArray:
        """Values (Ncoordinates, dpn) at ``coordinates_n`` (Ncoordinates, 3) of the DOF vector ``dofs_values`` (nn*dpn,) of ``problem_type``'s space (None: isoparametric, (nn*dpn,)), located in the geometry, evaluated with the space's shape functions; zero rows outside the elements."""

        space = None if problem_type is None else self._get_function_space(problem_type)
        nn = self.num_nodes if space is None else space.num_nodes
        assert dofs_values.size % nn == 0 and dofs_values.ndim == 1, (
            "dofs_values must be a (nn * dpn, ) array."
        )
        dpn = dofs_values.size // nn
        # the values of each node (nn, dpn)
        values = dofs_values.reshape(-1, dpn)

        nn = coordinates_n.shape[0]
        interpolated_values_n = np.zeros((nn, dpn), dtype=float)
        # query coordinates not yet assigned to an element of a previous group
        remaining = np.ones(nn, dtype=bool)

        # Several element groups can share the main dimension (e.g. QUAD4 + TRI3); a query coordinate is interpolated with the first group whose element contains it.
        list_group_elem = self.get_list_group_elem(self.dim)
        partners = (
            list_group_elem if space is None else space.get_list_group_elem(self.dim)
        )
        for group_elem, partner in zip(list_group_elem, partners):
            # element and ξ of each coordinate by the geometry mapping (nn,), (nn, dim)
            elements_n, coord_in_elem_n = group_elem._get_containing_elements(
                coordinates_n
            )
            mask = remaining & (elements_n >= 0)
            if not mask.any():
                continue
            mask_idx = np.flatnonzero(mask)
            found_elements = elements_n[mask]

            # the node rows of the detected elements on the space's group (m, npe)
            rows = partner.connect[found_elements]
            if space is not None:
                rows = space.get_dofs(rows, 1).reshape(rows.shape)

            # get dofs values for each detected element as a (m, npe, dpn) array
            dofs_values_n = values[rows]

            # get the evaluated shape functions as a (m, npe) array
            evaluated_shape_functions = partner._eval_functions(
                partner._get_shape_functions(), coord_in_elem_n[mask]
            )[:, 0]

            interpolated_values_n[mask_idx] = np.einsum(
                "ni,nid->nd",
                evaluated_shape_functions,
                dofs_values_n,
                optimize=True,
            )
            remaining[mask_idx] = False

        return interpolated_values_n

    def get_paired_nodes(self, corners: _types.FloatArray) -> _types.IntArray:
        """Get the paired nodes used to construct periodic boundary conditions.

        Parameters
        ----------
        corners : _types.FloatArray
            Either nodes or nodes coordinates.

        Returns
        -------
        _types.IntArray
            Paired nodes, a 2-column matrix storing the paired nodes (n, 2).
        """

        corners = np.asarray(corners)

        if corners.ndim == 1:
            # corners are nodes
            # corners become the corners coordinates
            corners = self.coord[corners]

        n_corners = len(corners)  # number of corners
        n_edges = n_corners // 2  # number of edges

        nodes1: list[int] = []
        nodes2: list[int] = []
        list_nn: list[int] = []

        coordo = self.coord

        for c, corner in enumerate(corners):
            # here corner and next_corner are coordinates
            if c + 1 == n_corners:
                next_corner = corners[0]
            else:
                next_corner = corners[c + 1]

            line = next_corner - corner  # constructs line between 2 corners
            line_length = np.linalg.norm(line)  # length of the line
            vect = normalize(line)  # normalized vector between the edge corners
            vect_i = (
                coordo - corner
            )  # vector coordinates from the first corner of the edge
            scalar_product = np.einsum("ni,i", vect_i, vect, optimize="optimal")
            cross_product = np.cross(vect_i, vect)
            norm = np.linalg.norm(cross_product, axis=1)

            eps = 1e-12
            nodes = np.where(
                (norm < eps)
                & (scalar_product >= -eps)
                & (scalar_product <= line_length + eps)
            )[0]
            # norm<eps : must be on the line formed by corner and next corner
            # scalar_product>=-eps : points must belong to the line
            # scalar_product<=line_length+eps : points must belong to the line

            # sort the nodes along the lines and
            # remove the first and the last nodes with [1:-1]
            nodes = nodes[np.argsort(scalar_product[nodes])][1:-1]

            if c + 1 > n_edges:
                # reverses the nodes order
                nodes = nodes[::-1]
                nodes2.extend(nodes)
            else:
                nodes1.extend(nodes)
                if nodes.size > 0:
                    list_nn.append(nodes.size)

        assert len(nodes1) != 0 and len(nodes2) != 0, "No nodes detected"

        assert len(nodes1) == len(nodes2), (
            "Edges must contain the same number of nodes."
        )

        paired_nodes = np.array([nodes1, nodes2]).T

        return paired_nodes

    def __get_mesh_size_e_s(self, group_elem: "_GroupElem") -> _types.FloatArray:
        """Returns the segment lengths (ne, nSegments) of a single element group."""
        # full mesh coordinates, indexed by the group's global node ids
        coord = self.coord

        # indexes to access segments of each element
        segments_e = group_elem.connect[:, group_elem.segments]

        # for each element (e), the length of each segment (s) along its nodes, mid-edge ones included
        return np.linalg.norm(np.diff(coord[segments_e], axis=2), axis=3).sum(axis=2)

    def get_mesh_size(self, do_mean=True) -> _types.FloatArray:
        """Returns the mesh size of the mesh.\n
        returns mesh_size_e if do_mean else meshSize_e_s.\n
        When several element groups share the main dimension, do_mean=True concatenates the per-element mean size following get_list_group_elem(dim) order (matching mesh.num_elements); do_mean=False returns ragged per-element segment lengths and is therefore only defined for a single group.
        """
        list_group_elem = self.get_list_group_elem(self.dim)

        if not do_mean:
            # segment lengths have a different number of columns per element type
            if len(list_group_elem) > 1:
                raise AmbiguousGroupError(
                    "get_mesh_size(do_mean=False) returns ragged per-element segment "
                    "lengths; iterate mesh.get_list_group_elem(dim) instead."
                )
            return self.__get_mesh_size_e_s(list_group_elem[0])

        # average segment size per element, concatenated across groups
        return np.concatenate(
            [
                np.mean(self.__get_mesh_size_e_s(group_elem), axis=1)
                for group_elem in list_group_elem
            ]
        )

    def __get_quality_group_elem(
        self, group_elem: "_GroupElem", criteria: str
    ) -> _types.FloatArray:
        """Calculates the quality criterion on a single element group (ne,)."""
        coordinates = self.coord
        connect = group_elem.connect

        # length of each segment
        h_e_s = self.__get_mesh_size_e_s(group_elem)

        # perimeter
        p_e = np.sum(h_e_s, -1)

        # area
        element_areas = group_elem.element_areas

        if group_elem.dim == 2:
            # calculate the angle in each corners of 2d elements
            angle_e_s = np.zeros(
                (group_elem.num_elements, group_elem.num_vertices), float
            )

            for c in range(group_elem.num_vertices):
                next = c + 1 if c + 1 < group_elem.num_vertices else 0
                prev = -1 if c == 0 else c - 1

                p0_e = coordinates[connect[:, c]]
                p1_e = coordinates[connect[:, next]]
                p2_e = coordinates[connect[:, prev]]

                angle_e = compute_angle_between(p1_e - p0_e, p2_e - p0_e)

                angle_e_s[:, c] = np.abs(angle_e)

        if criteria == "gamma":
            # only available for triangular elements

            if group_elem.elem_type not in [
                ElemType.TRI3,
                ElemType.TRI6,
                ElemType.TRI10,
            ]:
                terminal.print_error(
                    "The gamma criterion is only available for triangular elements."
                )
                return None  # type: ignore [return-value]

            # inscribed circle
            # https://fr.wikipedia.org/wiki/Cercles_inscrit_et_exinscrits_d%27un_triangle
            rci_e = 2 * element_areas / p_e
            # circumscribed circle
            # https://fr.wikipedia.org/wiki/Cercle_circonscrit_%C3%A0_un_triangle
            rcc_e = p_e / 2 / np.sum(np.sin(angle_e_s), 1)

            values_e = rci_e / rcc_e * 2

        elif criteria == "aspect":
            # hMin / hMax
            values_e = np.min(h_e_s, 1) / np.max(h_e_s, 1)

        elif criteria == "angular":
            # only available for 2d elements
            if group_elem.dim != 2:
                terminal.print_error(
                    "The angular criterion is only available for 2D elements."
                )
                return None  # type: ignore [return-value]

            # min(angle) / max(angle)
            values_e = np.min(angle_e_s, 1) / np.max(angle_e_s, 1)

        elif criteria == "jacobian":
            # jMax / jMin
            jacobian_e_q = group_elem.get_jacobian(MatrixType.MASS)
            values_e = jacobian_e_q.max(1) / jacobian_e_q.min(1)

        else:
            terminal.print_error(f"The criterion ({criteria}) is not implemented")
            return None  # type: ignore [return-value]

        return np.asarray(values_e)

    def get_quality(
        self, criteria: str = "aspect", at_nodes=False
    ) -> _types.FloatArray:
        """Calculates mesh quality [0, 1] (bad, good).

        Parameters
        ----------
        criteria : str, optional
            criterion used, by default 'aspect'\n
            - "aspect": hMin / hMax, ratio between minimum and maximum element length\n
            - "angular": angleMin / angleMax, ratio between the minimum and maximum angle of an element\n
            - "gamma": 2 rci/rcc, ratio between the radius of the inscribed circle and the circumscribed circle multiplied by 2. Useful for triangular elements.\n
            - "jacobian": jMax / jMin, ratio between the maximum jacobian and the minimum jacobian. Useful for higher-order elements.

        at_nodes : bool, optional
            calculates values on nodes, by default False

        Returns
        -------
        _types.FloatArray
            mesh quality

        When several element groups share the main dimension, the per-element criterion is concatenated following get_list_group_elem(dim) order (matching mesh.num_elements); None is returned if the criterion is not available for one of the groups.
        """

        list_values = []
        for group_elem in self.get_list_group_elem(self.dim):
            values_e = self.__get_quality_group_elem(group_elem, criteria)
            if values_e is None:
                return None  # type: ignore [return-value]
            list_values.append(values_e)

        values_e = np.concatenate(list_values)

        if at_nodes:
            return self.get_node_values(values_e)
        else:
            return values_e

    def get_new_mesh_size(
        self, error_e: _types.FloatArray, coef: float = 1 / 2
    ) -> _types.FloatArray:
        """Returns the scalar field (at nodes) used to refine the mesh.\n

        mesh_size = (coef - 1) / error_e.max() * error_e + 1

        Parameters
        ----------
        error_e : _types.FloatArray
            error evaluated on elements
        coef : float, optional
            mesh size division ratio, by default 1/2

        Returns
        -------
        _types.FloatArray
            mesh_size_n, new mesh size at nodes (nn)
        """

        assert self.num_elements == error_e.size, "error_e must be an array of dim ne"
        if not np.max(error_e) > 0:
            raise ValueError("error_e has no positive value: no element to refine.")

        h_e = self.get_mesh_size()

        mesh_size_e = (coef - 1) / error_e.max() * error_e + 1

        mesh_size_n = self.get_node_values(mesh_size_e * h_e)

        return mesh_size_n

    def assemble_regulation_projector(self, radius: float) -> sp.csr_matrix:
        """Returns the regulation projector matrix such that:\n
        newU = proj * oldU

        Parameters
        ----------
        radius : float
            Regularization radius for the projection operation.

        Returns
        -------
        sp.csr_matrix
            Projection matrix of shape (nn, nn) that applies the regulation.
        """

        assert radius > 0.0

        nn = self.num_nodes
        nodes = np.arange(nn)
        coord_n = self.coord

        # each node averages the nodes within the radius, itself included
        rows, cols, values = [], [], []
        for i in range(nn):
            distance_n = np.linalg.norm(coord_n[i] - coord_n, axis=-1)
            detected_nodes = nodes[distance_n < radius + 1e-12]
            rows.append(np.full(detected_nodes.size, i))
            cols.append(detected_nodes)
            values.append(np.full(detected_nodes.size, 1 / detected_nodes.size))

        projector = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            (nn, nn),
        )

        return projector

    def save(
        self,
        folder: str,
        filename: str = "mesh",
        gather=False,
    ) -> str:
        """Saves the mesh as 'folder/filename.pickle'; a partitioned mesh unless `gather`, the rank's partition as 'folder/Rank{r}/filename.pickle'."""

        mesh = self
        if gather:
            mesh = mesh._gather()
            if mesh is None:
                return
        elif mesh.is_partitioned:
            rank = next(iter(mesh.__dict_group_elem.values())).rank
            folder = paths.join(folder, f"Rank{rank}")

        path_mesh = paths.join(folder, f"{filename}.pickle", mkdir=True)
        mesh._dump(path_mesh)

        if mpi.RANK == 0:
            path = folder.replace(paths.EASYFEA_DIR, "")
            terminal.print_color(f"Saved mesh data in:\n{path}\n", "green")

        return path_mesh

    def _dump(self, path: str) -> None:
        """Pickles the mesh to `path`, read back by `load_mesh`; a partitioned mesh, the rank's partition."""
        data = self._get_data()
        # replaced at once: a rank reading it never sees it half written
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as file:
            pickle.dump(data, file)
        os.replace(tmp, path)

    def _get_data(self) -> tuple:
        """What `_dump` pickles, from which `_from_data` rebuilds the mesh: each group's connect, coordinates, partition and node tags, and the non-isoparametric spaces; no observer."""
        coordinates = self.coord
        dict_group_elem_data: dict[ElemType, tuple] = {}
        for elem_type, group_elem in self.dict_group_elem.items():
            # GroupElemFactory.create data: elem_type, connect, coordinates
            create_data = (group_elem.connect, coordinates)
            # nodes tags
            dict_nodes_tags = group_elem._dict_nodes_tags
            # append data
            dict_group_elem_data[elem_type] = (
                create_data,
                _FunctionSpace._get_partition(group_elem),
                dict_nodes_tags,
            )
        return (dict_group_elem_data, self.__get_function_spaces_data())

    @staticmethod
    def _from_data(data: tuple) -> "Mesh":
        """The mesh `_get_data` gave, detached: its partition kept, shared by no rank."""
        from ._group_elem import GroupElemFactory

        dict_group_elem_data, dict_spaces_data = data
        dict_group_elem: dict[ElemType, _GroupElem] = {}

        for elem_type, group_data in dict_group_elem_data.items():
            # create the group of element
            connect, coordinates = group_data[0]
            group_elem = GroupElemFactory.create(
                elem_type=elem_type, connect=connect, coordinates=coordinates
            )
            # partition, detached
            group_elem._set_partition(**group_data[1])
            # append tags
            dict_nodes_tags = group_data[2]
            for tag, nodes in dict_nodes_tags.items():
                group_elem.set_tag(nodes, tag)

            dict_group_elem[elem_type] = group_elem

        mesh = Mesh(dict_group_elem=dict_group_elem)
        for problem_type, space_data in dict_spaces_data.items():
            mesh.__set_function_space_from_data(problem_type, space_data)

        return mesh


def load_mesh(path: str) -> Mesh:
    """Loads the EasyFEA mesh from the specified pickle file.

    Parameters
    ----------
    path : str
        path to the pickle file.

    Returns
    -------
    Mesh
        The loaded mesh.
    """

    assert paths.exists(path), f"The file {path} cannot be found."

    with open(path, "rb") as file:
        data = pickle.load(file)

    return Mesh._from_data(data)


def assemble_projector(
    old_mesh: Mesh,
    new_mesh: Mesh,
    extrapolate=True,
) -> sp.csr_matrix:
    """Get the matrix used to project the solution from the old mesh to the new mesh such that:\n
    newU = proj * oldU\n
    (newNn) = (newNn x oldNn) (oldNn)\n

    Each new node is interpolated in one old element containing it, searched in every old group of the main dimension.

    Parameters
    ----------
    old_mesh : Mesh
        old mesh
    new_mesh : Mesh
        new mesh
    extrapolate : bool, optional
        interpolate new nodes outside the old mesh in the old element of nearest center, by default True. False leaves their rows empty (value 0).

    Returns
    -------
    sp.csr_matrix
        projection matrix (new_mesh.num_nodes, old_mesh.num_nodes)
    """
    assert old_mesh.dim == new_mesh.dim, "Mesh dimensions must be the same."

    tic = Tic()

    coord = new_mesh.coord
    list_group_elem = old_mesh.get_list_group_elem()

    lines: list[_types.IntArray] = []
    columns: list[_types.IntArray] = []
    values: list[_types.FloatArray] = []

    def add(
        group_elem: "_GroupElem",
        nodes: _types.IntArray,
        elements: _types.IntArray,
        xi_n: _types.FloatArray,
    ):
        phi_n_Nnpe = group_elem._eval_functions(
            group_elem._get_shape_functions(), xi_n
        )[:, 0]
        lines.append(np.repeat(nodes, group_elem.num_nodes_per_element))
        columns.append(group_elem.connect[elements].ravel())
        values.append(phi_n_Nnpe.ravel())

    remaining = np.arange(new_mesh.num_nodes)
    for group_elem in list_group_elem:
        if remaining.size == 0:
            break
        elem_n, xi_n = group_elem._get_containing_elements(coord[remaining])
        found = elem_n >= 0
        add(group_elem, remaining[found], elem_n[found], xi_n[found])
        remaining = remaining[~found]

    tic.tac("Mesh", "Mapping between meshes", False)

    if extrapolate and remaining.size > 0:
        centers = [
            old_mesh.coord[group_elem.connect].mean(1) for group_elem in list_group_elem
        ]
        group_e = np.concatenate(
            [np.full(c.shape[0], index_group) for index_group, c in enumerate(centers)]
        )
        element_e = np.concatenate([np.arange(c.shape[0]) for c in centers])
        nearest = cKDTree(np.concatenate(centers)).query(coord[remaining])[1]
        for index_group, group_elem in enumerate(list_group_elem):
            in_group = group_e[nearest] == index_group
            nodes, elements = remaining[in_group], element_e[nearest[in_group]]
            xi_n = group_elem._get_xi(coord[nodes], elements)
            failed = ~np.isfinite(xi_n).all(1)
            if failed.any():
                raise ValueError(
                    f"Cannot extrapolate {failed.sum()} new nodes outside the old mesh: no ξ in their nearest old element (Newton did not converge). The old mesh may be too coarse or too curved there."
                )
            add(group_elem, nodes, elements, xi_n)

    proj = sp.csr_matrix(
        (np.concatenate(values), (np.concatenate(lines), np.concatenate(columns))),
        (new_mesh.num_nodes, old_mesh.num_nodes),
        dtype=float,
    )

    tic.tac("Mesh", "Projector construction", False)

    return proj.tocsr()


def optimize_mesh(
    do_mesh: Callable[[str | None], Mesh],
    criterion: Callable[[Mesh], tuple[bool, _types.FloatArray]],
    iter_max: int = 20,
    coef: float = 1 / 2,
) -> Mesh:
    """Remeshes with ``do_mesh(pos_file)`` until ``criterion(mesh) -> (converged, error_e)`` converges, at most ``iter_max + 1`` meshes; ``error_e`` sizes the next one (:meth:`Mesh.get_new_mesh_size`, ``coef``), its .pos file in a temporary folder."""

    from . import Mesher

    if not callable(criterion):
        raise TypeError(
            f"criterion must be a callable mesh -> (converged, error_e), not {criterion!r}."
        )
    pos_file: str | None = None
    with tempfile.TemporaryDirectory() as folder:
        for i in range(iter_max + 1):
            mesh = do_mesh(pos_file)
            converged, error_e = criterion(mesh)
            if converged:
                break
            mesh_size_n = mesh.get_new_mesh_size(error_e, coef)
            pos_file = Mesher().create_pos_file(
                mesh.coord, mesh_size_n, folder, f"pos{i}"
            )
    return mesh
