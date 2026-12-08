# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Group elem module.\n
A mesh uses several element groups.
For instance, a TRI3 mesh uses POINT, SEG2 and TRI3 elements."""

# Sections :
# Gauss
# Properties
# Isoparametric elements
# Finite element shape functions
# Finite element matrices
# Nodes & Elements
# Factory

import copy
import functools
import itertools
from scipy import sparse, spatial
import numpy as np
from typing import Callable

# fem
from ._gauss import Gauss
from ._fearray import FeArray
from ._function_space import _FunctionSpace
from ._mapping import _Mapping
from ._reference_element import _ReferenceElement

# utils
from ._utils import ElemType, MatrixType

# # others
from ..geoms import Point, Domain, Line, Circle
from ..geoms._utils import as_point
from ..geoms import jacobian_matrix

from ..utilities import _types, _params
from ..utilities import mpi
from ..utilities._cache import cache_computed_values, clear_cached_computed_values


class _GroupElem:
    """A group of elements of one `ElemType`, over its reference element."""

    def __init__(
        self,
        gmsh_id: int,
        connect: _types.IntArray,
        coordinates: _types.FloatArray,
    ):
        """Creates a goup of elements.

        Parameters
        ----------
        gmsh_id : int
            gmsh id
        connect : _types.IntArray
            connectivity matrix
        coordinates : _types.FloatArray
            coordinate matrix (contains all mesh coordinates)
        """

        self.__gmsh_id = gmsh_id

        elem_type = GroupElemFactory.get_elem_infos(gmsh_id)[0]
        self.__reference_element = GroupElemFactory._get_reference_element(elem_type)
        npe = self.num_nodes_per_element

        # Elements
        if connect.size != 0:  # connect can be empty
            assert connect.ndim == 2 and connect.shape[1] == npe, (
                "connect must be a (ne, npe) array."
            )
        self.__connect = connect
        self.__connect_n_e: sparse.csr_matrix = None

        # Ensure coordinates is a (num_coords, 3) array
        if coordinates.size != 0:  # coordinates can be empty
            error = "Must be a (num_coords, 3) array."
            assert coordinates.ndim == 2 and coordinates.shape[1] == 3, error

        # Nodes
        nodes = np.unique(connect.ravel()).astype(int)
        nn = coordinates.shape[0]
        if nodes.size != 0:
            error = f"Nodes {nodes[nodes > nn]} has not corresponding entry in the coordinates array."
            assert nodes.max() + 1 <= nn, error
        self.__nodes = nodes
        self.__num_nodes = nn
        self.__coord = coordinates[nodes]

        self.__nodes_idx = np.empty(nn, dtype=int)
        self.__nodes_idx[nodes] = np.arange(nodes.size, dtype=int)

        # serial until the Mesher partitions it
        self._set_partition(None, None, None, None)
        self.__is_partitioned = False

        # dictionnary associated with tags on elements or nodes
        self.__dict_nodes_tags: dict[str, _types.IntArray] = {}
        self.__dict_elements_tags: dict[str, _types.IntArray] = {}

    def _init_matrix(self) -> None:
        """Initializes matrix dictionaries for finite element construction"""
        # Dictionaries for each matrix type
        clear_cached_computed_values(self)

    @property
    @cache_computed_values
    def __mapping(self) -> _Mapping:
        """geometry map, rebuilt with the coordinates"""
        return _Mapping(self)

    @property
    @cache_computed_values
    def __spheres(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        """bounding sphere of each element, centers (ne, 3) and radii (ne,), rebuilt with the coordinates"""
        connect = self._nodes_idx[self.connect]
        coord_elem_e = self.coord[connect]  # (ne, npe, 3)
        center_e = coord_elem_e.mean(1)  # (ne, 3)
        radius_e = np.linalg.norm(coord_elem_e - center_e[:, None], axis=2).max(1)
        radius_e *= 1 + 1e-8  # (ne,)
        return center_e, radius_e

    @property
    @cache_computed_values
    def __centers(self) -> spatial.cKDTree:
        """tree on the element centers, rebuilt with the coordinates"""
        return spatial.cKDTree(self.__spheres[0])

    # --------------------------------------------------------------------------------------------
    # Properties
    # --------------------------------------------------------------------------------------------

    @property
    def gmsh_id(self) -> int:
        """gmsh Id"""
        return self.__gmsh_id

    @property
    def elem_type(self) -> ElemType:
        """element type"""
        return self.__reference_element.elem_type

    @property
    def topology(self) -> str:
        """element topology"""
        return self.__reference_element.topology

    @property
    def num_nodes_per_element(self) -> int:
        """nodes per element"""
        return self.__reference_element.num_nodes_per_element

    @property
    def dim(self) -> int:
        """element dimension"""
        return self.__reference_element.dim

    @property
    def order(self) -> int:
        """element order"""
        return self.__reference_element.order

    @property
    def in_dim(self) -> int:
        """dimension in which the elements are located"""
        if self.elem_type in ElemType.get_3d():
            return 3
        coord = self.coord
        if coord.size == 0:
            # empty group (e.g. an MPI rank owning no element of this type):
            # the embedding cannot be read from the coordinates, fall back to
            # the topological dimension (a lower bound that does not disturb the
            # mesh-wide max over groups).
            return self.dim
        # embedding dimension deduced from the coordinates: 3D if any z, else
        # 2D if any y, else 1D (elements lying on the x-axis).
        _, y, z = np.abs(coord.T)
        if np.max(z) > 0:
            return 3
        elif np.max(y) > 0:
            return 2
        else:
            return 1

    @property
    def num_elements(self) -> int:
        """number of elements"""
        return self.__connect.shape[0]

    @property
    def _nodes_idx(self) -> _types.IntArray:
        """Index of each node in the group's own `coord` (nn,), read-only; meaningless for a node the group does not use. `coord[_nodes_idx[connect]]` are the coordinates of each element's nodes."""
        return self.__nodes_idx

    @property
    def nodes(self) -> _types.IntArray:
        """nodes used by the element group. Node 'n' is on line 'n' in global coordinates"""
        return self.__nodes.copy()

    @property
    def elements(self) -> _types.IntArray:
        """elements"""
        return np.arange(self.__connect.shape[0], dtype=int)

    def _set_partition(
        self,
        global_elements: _types.IntArray | None,
        element_owners: _types.IntArray | None,
        global_nodes: _types.IntArray | None,
        node_owners: _types.IntArray | None,
        rank: int = 0,
    ) -> None:
        """Sets the global id (sorted) and owner rank of each element row, the global id and owner of each node (one read-only array of each shared by every group of the rank) and the rank; all None in serial."""
        ne = self.__connect.shape[0]
        if global_elements is not None:
            assert global_elements.shape == (ne,) and element_owners is not None
            assert element_owners.shape == (ne,)
            assert np.all(np.diff(global_elements) > 0), (
                "global_elements must be sorted."
            )
        if global_nodes is not None:
            assert node_owners is not None and node_owners.shape == global_nodes.shape
            assert np.unique(global_nodes).size == global_nodes.size, (
                "global_nodes must be unique."
            )
        self.__global_elements = global_elements
        self.__element_owners = element_owners
        self.__global_nodes = global_nodes
        self.__node_owners = node_owners
        self.__rank = rank
        self.__exchanges: dict[str, tuple[bool, mpi.Exchange | None]] = {}
        self.__lock_shared()

    def __lock_shared(self) -> None:
        """Read-only: `_nodes_idx`, and the rank-wide node arrays shared by every group."""
        for array in (self.__nodes_idx, self.__global_nodes, self.__node_owners):
            if array is not None:
                array.flags.writeable = False

    def __getstate__(self) -> dict:
        # `is_partitioned` is never written: set by the Mesher scatter or a restart, so a pickled group loads detached
        state = self.__dict__.copy()
        state["_GroupElem__is_partitioned"] = False
        # communicators do not pickle
        state["_GroupElem__exchanges"] = {}
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__lock_shared()

    def __deepcopy__(self, memo: dict) -> "_GroupElem":
        # a copy is not a file: the ranks still share it
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        state = {**self.__dict__, "_GroupElem__exchanges": {}}
        new.__dict__.update(copy.deepcopy(state, memo))
        new.__lock_shared()
        return new

    @property
    def is_partitioned(self) -> bool:
        """Whether the ranks share this group's mesh; False when this rank holds it whole (serial, gathered, loaded, `_mesh_get_meshes` pieces)."""
        return self.__is_partitioned

    @is_partitioned.setter
    def is_partitioned(self, value: bool) -> None:
        self.__is_partitioned = bool(value)

    @property
    def rank(self) -> int:
        """rank of the partition this group belongs to, 0 in serial"""
        return self.__rank

    @property
    def _global_elements(self) -> _types.IntArray:
        """Global id of each element row (ne,), sorted; `arange(ne)` in serial. Indexes a whole-mesh per-element array (fibres, contractility) with this group's rows."""
        if self.__global_elements is None:
            return np.arange(self.num_elements, dtype=int)
        return self.__global_elements

    @property
    def _element_owners(self) -> _types.IntArray | None:
        """Owner rank of each element row (ne,), None in serial."""
        return self.__element_owners

    @property
    def _global_nodes(self) -> _types.IntArray | None:
        """Global id of each node (nn,), shared by every group of the rank; sorted for a mesh group, by block for a space's (`_FunctionSpace.global_nodes`); None in serial."""
        return self.__global_nodes

    @property
    def _node_owners(self) -> _types.IntArray | None:
        """Owner rank of each node (nn,); -1 for a node no main-dimension element uses; None in serial."""
        return self.__node_owners

    def __get_exchange(
        self,
        name: str,
        global_ids: _types.IntArray | None,
        owners: _types.IntArray | None,
    ) -> mpi.Exchange | None:
        """The exchange of the rows of `global_ids`, built on the first call while partitioned, None otherwise. Collective on a partitioned mesh."""
        is_partitioned = self.__is_partitioned and global_ids is not None
        kept = self.__exchanges.get(name)
        if kept is None or kept[0] != is_partitioned:
            exchange = (
                mpi._build_exchange(global_ids, owners, mpi.COMM)  # type: ignore [arg-type]
                if is_partitioned
                else None
            )
            kept = self.__exchanges[name] = (is_partitioned, exchange)
        return kept[1]

    def _get_node_exchange(self) -> mpi.Exchange | None:
        """mpi.Exchange of the node rows (nn,), None unless partitioned. Collective on a partitioned mesh."""
        return self.__get_exchange("nodes", self.__global_nodes, self.__node_owners)

    def _get_element_exchange(self) -> mpi.Exchange | None:
        """mpi.Exchange of the element rows (ne,), None unless partitioned. Collective on a partitioned mesh."""
        return self.__get_exchange(
            "elements", self.__global_elements, self.__element_owners
        )

    @property
    def num_nodes(self) -> int:
        """number of coordinates in the mesh, the size of the node numbering; the group's own nodes are `nodes`"""
        return self.__num_nodes

    @property
    def coord(self) -> _types.FloatArray:
        """coordinates of the group's own nodes (nodes.size, 3)"""
        return self.__coord.copy()

    @coord.setter
    def coord(self, coord: _types.FloatArray) -> None:
        shape = (self.num_nodes, 3)
        assert coord.shape == shape, f"coord must be a {shape} array."
        self.__coord = coord[self.nodes]
        self._init_matrix()

    @property
    def num_vertices(self) -> int:
        """number of vertex nodes per element"""
        return self.__reference_element.num_vertices

    @property
    def num_edges(self) -> int:
        """number of edge nodes per element"""
        return self.__reference_element.num_edges

    @property
    def num_faces(self) -> int:
        """number of face nodes per element"""
        return self.__reference_element.num_faces

    @property
    def num_volumes(self) -> int:
        """number of volume nodes per element"""
        return self.__reference_element.num_volumes

    @property
    def connect(self) -> _types.IntArray:
        """connectivity matrix (ne, npe)"""
        return self.__connect.copy()

    def get_connectivity(self) -> sparse.csr_matrix:
        """Sparse matrix (nn, ne) of zeros and ones with ones when the node has the element such that:
        values_n = connect_n_e * values_e\n
        (nn,1) = (nn,ne) * (ne,1)"""

        # Here, the aim is to construct a matrix which, when multiplied by a values_e vector of size ( ne x 1 ), will give
        # values_n_e(nn,1) = connecNoeud(nn,ne) values_n_e(ne,1)
        # where connecNoeud(nn,:) is a row vector composed of 0 and 1, which will be used to sum values_e[nodes].
        # Then just divide by the number of times the node appears in the line

        if self.__connect_n_e is None:
            ne = self.num_elements
            npe = self.num_nodes_per_element
            elems = self.elements

            rows = self.connect.ravel()
            columns = np.repeat(elems, npe)

            self.__connect_n_e = sparse.csr_matrix(
                (np.ones(npe * ne), (rows, columns)), shape=(self.num_nodes, ne)
            )

        return self.__connect_n_e.copy()

    def get_assembly(self, num_dofs_per_node: int) -> _types.IntArray:
        """Get the assembly matrix for the specified num_dofs_per_node (ne, npe*num_dofs_per_node)

        Parameters
        ----------
        num_dofs_per_node : int
            degree of freedom per node
        """

        return _GroupElem._get_assembly(self.connect, num_dofs_per_node)

    @staticmethod
    def _get_assembly(connect: _types.IntArray, dpn: int) -> _types.IntArray:
        """Get the assembly matrix for the specified dpn (ne, npe*dpn)

        Parameters
        ----------
        connect : _types.IntArray
            connectivity matrix (ne, npe)
        dpn : int
            degree of freedom per node
        """

        assert connect.ndim, "connect must be an (ne, npe) array of int"

        return _FunctionSpace._get_dofs(connect, dpn)

    def get_rows(self, num_dofs_per_node: int) -> _types.IntArray:
        """Returns the row indices used to assemble local matrices into the global matrix."""
        return _FunctionSpace._get_rows(self.get_assembly(num_dofs_per_node))

    def get_columns(self, num_dofs_per_node: int) -> _types.IntArray:
        """Returns the column indices used to assemble local matrices into the global matrix."""
        return _FunctionSpace._get_columns(self.get_assembly(num_dofs_per_node))

    def _get_sys_coord(self, displacement_matrix: _types.AnyArray | None = None):
        """Get the basis transformation matrix (ne, 3, 3).\n
        [ix, jx, kx\n
        iy, jy, ky\n
        iz, jz, kz]\n

        This matrix can be used to project points with (x, y, z) coordinates into the element's (i, j, k) coordinate system.\n
        coord_e * sysCoord_e -> coordinates in element's (i, j, k) coordinate system.
        """
        return self.__mapping.get_frame(displacement_matrix)

    def get_normals(
        self,
        matrix_type: MatrixType,
        displacement_matrix: _types.FloatArray | None = None,
        normalize: bool = True,
    ) -> FeArray:
        """Returns the normals for each elements and gauss points (ne, nq, 3).

        With ``normalize=False`` the vectors are returned as computed, i.e. as the cross product of the surface tangents: their norm is then the surface jacobian, so ``weight_q * normals`` is the area-weighted normal ``wJ_e_q * normals_e_q``. On the configuration selected by ``displacement_matrix`` this is the only route to a deformed surface measure, since ``get_weighted_jacobian`` reaches the coordinates through the cached ``get_jacobian_determinant`` / ``_get_jacobian`` and only ever knows the reference configuration.
        """
        return self.__mapping.get_normals(matrix_type, displacement_matrix, normalize)

    def _get_gap_and_normal(
        self,
        x_e_q: FeArray,
        elements: _types.IntArray | None = None,
        coord=None,
        matrix_type: MatrixType = MatrixType.MASS,
    ) -> tuple[FeArray, FeArray]:
        """Outward normal and signed gap of integration points relative to this (1D or 2D) surface group.

        For each query point, projects it onto the nearest surface sample (integration point) of this group and returns the outward unit normal there and the signed gap ``(x - closest)·n`` — positive on the outward (free) side, negative under penetration. This is the geometric kernel for contact against this surface (e.g. a rigid obstacle surface). Advanced API.

        The projection is nearest-sample: the closest point is the nearest integration point of the surface, not the exact closest point on the element. Refine ``matrix_type`` for denser sampling.

        Parameters
        ----------
        x_e_q : FeArray
            query points as a ``(ne, nq, 3)`` FeArray — i.e. element-/Gauss-point-structured coordinates (typically the deformed contact-surface Gauss coordinates ``x = X + u``).
        elements : _types.IntArray, optional
            restrict this surface to these element indices (e.g. a contact patch), by default all.
        coord : Coords, optional
            interior point used to orient the normals outward (``get_normals`` is sign-ambiguous); by default the group centroid, which is correct for convex surfaces. Pass the obstacle *volume* centroid for a robust orientation.
        matrix_type : MatrixType, optional
            integration scheme giving the surface samples, by default MatrixType.MASS.

        Returns
        -------
        gap_e_q : FeArray
            signed gap, shape ``(ne, nq)``; negative under penetration.
        normal_e_q : FeArray
            outward unit normal at the nearest surface sample, shape ``(ne, nq, 3)``.
        """
        assert self.dim in [1, 2], "only defined for 1D/2D surface groups."
        assert isinstance(x_e_q, FeArray) and x_e_q.shape[-1] == 3, (
            "coordinates must be a (ne, nq, 3) FeArray."
        )

        if elements is None:
            elements = np.arange(self.num_elements)
        else:
            elements = np.asarray(elements, dtype=int).ravel()

        # surface samples and their normals
        samples_e_q = self.get_quadrature_coordinates(matrix_type)[elements]
        normals_e_q = self.get_normals(matrix_type)[elements]

        # orient the normals outward, i.e. away from the reference point
        if coord is None:
            coord = self.center
        else:
            _params._check_is_vector(coord)
        outward = samples_e_q.mean(axis=1) - coord  # (ne, 3)
        sign_e = np.sign(np.einsum("ei,ei->e", normals_e_q.mean(axis=1), outward))
        sign_e[sign_e == 0] = 1.0
        normals_e_q = normals_e_q * FeArray(sign_e[:, None])

        samples = samples_e_q.reshape(-1, 3)  # (ne*nq, 3)
        normals = normals_e_q.reshape(-1, 3)

        # nearest surface sample for each query point, then signed gap along its normal
        x_e_q = np.asarray(x_e_q)
        nearest_e_q = spatial.cKDTree(samples).query(x_e_q)[1]  # (ne, nq)
        closest_e_q = samples[nearest_e_q]  # (ne, nq, 3)
        normal_e_q = normals[nearest_e_q]  # (ne, nq, 3)
        gap_e_q = np.einsum("eqi,eqi->eq", x_e_q - closest_e_q, normal_e_q)

        # return as FeArrays sharing the same (ne, nq) element/Gauss structure
        return FeArray.asfearray(gap_e_q), FeArray.asfearray(normal_e_q)

    def integrate_e(
        self, func=lambda x, y, z: 1, matrix_type=MatrixType.MASS
    ) -> _types.FloatArray:
        """Integrates the function over elements.

        Parameters
        ----------
        func : lambda
            function that uses the x,y,z coordinates of the element's integration points\n
            Examples:\n
            lambda x,y,z: 1 -> that will just integrate the element
            lambda x,y,z: x
            lambda x,y,z: x + y\n
            lambda x,y,z: z**2
        matrix_type : MatrixType, optional
            matrix type, by default MatrixType.MASS

        Returns
        -------
        _types.FloatArray
            integrated values on elements
        """

        wJ_e_q = self.get_weighted_jacobian(matrix_type)
        coord_e_q = self.get_quadrature_coordinates(matrix_type)
        eval_e_q: FeArray.FeArrayALike = func(
            coord_e_q[:, :, 0], coord_e_q[:, :, 1], coord_e_q[:, :, 2]
        )

        eval_e_q = FeArray.broadcast(eval_e_q, *wJ_e_q.shape, tensor_shape=())

        values_e = (wJ_e_q * eval_e_q).integrate()  # type: ignore [attr-defined]

        return values_e

    @property
    def measure_e(self) -> _types.FloatArray:
        """length, area or volume covered by each element"""
        return self.integrate_e(lambda x, y, z: 1, MatrixType.RIGI)

    @property
    def length_e(self) -> _types.FloatArray:
        """length covered by each element"""
        if self.dim != 1:
            return None  # type: ignore [return-value]
        return self.measure_e

    @property
    def length(self) -> float:
        """length covered by elements"""
        if self.dim != 1:
            return None  # type: ignore [return-value]
        return float(self.length_e.sum())

    @property
    def area_e(self) -> _types.FloatArray:
        """area covered by each element"""
        if self.dim != 2:
            return None  # type: ignore [return-value]
        return self.measure_e

    @property
    def area(self) -> float:
        """area covered by elements"""
        if self.dim != 2:
            return None  # type: ignore [return-value]
        return float(self.area_e.sum())

    @property
    def volume_e(self) -> _types.FloatArray:
        """volume covered by each element"""
        if self.dim != 3:
            return None  # type: ignore [return-value]
        return self.measure_e

    @property
    def volume(self) -> float:
        """volume covered by elements"""
        if self.dim != 3:
            return None  # type: ignore [return-value]
        return float(self.volume_e.sum())

    @property
    def center(self) -> _types.FloatArray:
        """center of mass / barycenter / inertia center"""

        matrix_type = MatrixType.MASS

        coordo_e_p = self.get_quadrature_coordinates(matrix_type)

        wJ_e_q = self.get_weighted_jacobian(matrix_type)

        size = wJ_e_q.sum(axis=(0, 1))

        center = (wJ_e_q * coordo_e_p / size).sum(axis=(0, 1))

        return center

    @property
    def origin(self) -> list[int]:
        """reference element origin coordinates"""
        return self.__reference_element.origin

    @property
    def triangles(self) -> list[int]:
        """list of index used to form the triangles of an element that will be used for the 2D trisurf function"""
        return self.__reference_element.triangles

    @property
    def segments(self) -> _types.IntArray:
        """array of indices used to construct segments (for display purposes)."""
        return self.__reference_element.segments

    @property
    def edges(self) -> _types.IntArray:
        """array of indices used to form the element edges (for FEM purposes)."""
        return self.__reference_element.edges

    @property
    def surfaces(self) -> _types.IntArray:
        """array of indices used to form the contour of the surfaces that make up the element (for display purposes)."""
        return self.__reference_element.surfaces

    @property
    def faces(self) -> _types.IntArray:
        """array of indices used to form the element faces (for FEM purposes)."""
        return self.__reference_element.faces

    def get_local_coords(self) -> _types.FloatArray:
        """Get local ξ, η, ζ coordinates as a (npe, dim) numpy array"""
        return self.__reference_element.get_local_coords()

    # --------------------------------------------------------------------------------------------
    # Gauss
    # --------------------------------------------------------------------------------------------

    def get_gauss(self, matrix_type: MatrixType) -> Gauss:
        """Returns integration points according to the matrix type."""
        return self.__reference_element.get_gauss(matrix_type)

    def get_quadrature_weights(self, matrix_type: MatrixType) -> _types.FloatArray:
        """Returns integration point weights according to the matrix type."""
        return self.__reference_element.get_quadrature_weights(matrix_type)

    def get_quadrature_coordinates(
        self,
        matrix_type: MatrixType,
        elements=np.array([]),
        displacement_matrix: _types.FloatArray | None = None,
    ) -> FeArray.FeArrayALike:
        """Returns integration point coordinates for each element (ne, nq, 3) in the (x, y, z) coordinates.

        With ``displacement_matrix`` the coordinates are evaluated on the deformed configuration, as in :meth:`get_normals`. This is the supported way to reach a deformed configuration: mutating ``mesh.coord`` in place does not propagate here, because each group holds its own local copy of the coordinates (see the ``coord`` setter).
        """
        return self.__mapping.get_physical_coordinates(
            matrix_type, elements, displacement_matrix
        )

    def interpolate_e_q(
        self, sol: _types.FloatArray, matrix_type=MatrixType.RIGI
    ) -> FeArray.FeArrayALike:
        """Nodal ``sol`` at the Gauss points, ``(ne, nq)``, or ``(ne, nq, dpn)`` with ``dpn > 1`` values per node."""
        N_q = self.get_shape_functions_ref(matrix_type)[:, 0]  # (nq, npe)
        sol_e = sol.reshape(self.__num_nodes, -1)[self.connect]  # (ne, npe, dpn)
        sol_e_q = N_q @ sol_e
        return FeArray.asfearray(sol_e_q[..., 0] if sol_e.shape[-1] == 1 else sol_e_q)

    # --------------------------------------------------------------------------------------------
    # Isoparametric elements
    # --------------------------------------------------------------------------------------------

    def _get_jacobian(self, matrix_type: MatrixType) -> FeArray.FeArrayALike:
        """Jacobian matrix, one row per reference axis: ``J[k, d] = ∂x_d/∂ξ_k``, in the element frame for a line or face in space."""
        return self.__mapping.get_jacobian(matrix_type)

    def get_jacobian_determinant(
        self, matrix_type: MatrixType, absolute_values=True
    ) -> FeArray.FeArrayALike:
        """Jacobian ``det J``: actual over reference length, area or volume; √det(T Tᵀ) of the tangents T = ∂x/∂ξ for a line or face in space."""
        return self.__mapping.get_jacobian_determinant(matrix_type, absolute_values)

    def _get_moments(self, rho: float | _types.FloatArray = 1.0) -> _types.FloatArray:
        """Per element (ne, 4): the integral of rho, then of rho times x, y and z."""
        wJ_e_q = self.get_weighted_jacobian(MatrixType.MASS)
        m_e_q = FeArray.broadcast(rho, *wJ_e_q.shape, tensor_shape=()) * wJ_e_q
        coord_e_q = self.get_quadrature_coordinates(MatrixType.MASS)
        return np.column_stack([m_e_q.sum(axis=1), (m_e_q * coord_e_q).sum(axis=1)])

    def get_weighted_jacobian(self, matrix_type: MatrixType) -> FeArray.FeArrayALike:
        """Returns the jacobian_e_q * weight_q."""
        if self.dim == 0:
            return None  # type: ignore [return-value]

        jacobian_e_q = self.get_jacobian_determinant(matrix_type)
        weight_q = self.get_quadrature_weights(matrix_type)

        wJ_e_q = np.asarray(jacobian_e_q) * weight_q

        return FeArray.asfearray(wJ_e_q)

    def _get_inverse_jacobian(self, matrix_type: MatrixType) -> FeArray.FeArrayALike:
        """Inverse jacobian matrix: ``dN_e_q = invJ_e_q @ dN_q``."""
        return self.__mapping.get_inverse_jacobian(matrix_type)

    # --------------------------------------------------------------------------------------------
    # Finite element shape functions
    # --------------------------------------------------------------------------------------------

    _eval_functions = staticmethod(_ReferenceElement._eval_functions)

    def _init_functions(self, order: int) -> _types.FloatArray:
        """Initializes functions to be evaluated at Gauss points."""
        return self.__reference_element._init_functions(order)

    # N

    def _shape_functions(self) -> _types.FloatArray:
        """Shape functions in (ξ, η, ζ) reference coordinates, ``(npe, 1)``."""
        return self.__reference_element._shape_functions()

    def get_shape_functions_ref(self, matrix_type: MatrixType) -> _types.FloatArray:
        """Shape functions evaluated at Gauss points in (ξ, η, ζ).

        ```
        [ N₁  ⋯  Nₙ ]
        ```
        Shape: ``(nq, 1, npe)``.
        """
        return self.__reference_element.get_shape_functions_ref(matrix_type)

    def get_shape_functions_rep(
        self, matrix_type: MatrixType, repeat=1
    ) -> _types.FloatArray:
        """Shape functions arranged in a block-diagonal matrix of width ``repeat``.

        ``repeat=1`` — scalar fields (thermal, phase-field):
        ```
        [ N₁  ⋯  Nₙ ]
        ```

        ``repeat=2`` — 2D vector fields (elastic):
        ```
        [ N₁  0   ⋯  Nₙ  0  ]
        [ 0   N₁  ⋯  0   Nₙ ]
        ```

        ``repeat=3`` — 3D vector fields: analogous ``3 × 3·npe`` block-diagonal
        pattern.

        Shape: ``(nq, repeat, repeat·npe)``.
        """
        if self.dim == 0:
            return None  # type: ignore [return-value]

        assert isinstance(repeat, int)
        assert repeat >= 1

        N_q = self.get_shape_functions_ref(matrix_type)

        if not isinstance(N_q, np.ndarray):
            return None  # type: ignore [return-value]

        if repeat <= 1:
            return N_q
        else:
            size = N_q.shape[2] * repeat
            N_vect_q = np.zeros((N_q.shape[0], repeat, size))

            for r in range(repeat):
                N_vect_q[:, r, np.arange(r, size, repeat)] = N_q[:, 0, :]

            return N_vect_q

    # derivatives

    def _shape_derivatives(self, order: int) -> _types.FloatArray:
        """Derivatives of ``order`` (1 to 4) of the shape functions in (ξ, η, ζ), ``(npe, dim)``."""
        return self.__reference_element._shape_derivatives(order)

    def get_shape_derivatives_ref(
        self, matrix_type: MatrixType, order: int
    ) -> _types.FloatArray:
        """Derivatives of ``order`` (1 to 4) of the shape functions, evaluated at Gauss points in (ξ, η, ζ), pure ones only.

        ```
        [ N₁,ξ…ξ  ⋯  Nₙ,ξ…ξ ]
        [ N₁,η…η  ⋯  Nₙ,η…η ]
        [ N₁,ζ…ζ  ⋯  Nₙ,ζ…ζ ]
        ```
        Shape: ``(nq, dim, npe)``, None on a point.
        """
        return self.__reference_element.get_shape_derivatives_ref(matrix_type, order)

    def get_shape_derivatives(
        self, matrix_type: MatrixType, order: int
    ) -> FeArray.FeArrayALike:
        """Derivatives of ``order`` (1 or 2) of the shape functions in physical (x, y, z) coordinates, pure ones only.

        ```
        order 1          order 2
        [ N₁,x  ⋯  Nₙ,x ]  [ N₁,xx  ⋯  Nₙ,xx ]
        [ N₁,y  ⋯  Nₙ,y ]  [ N₁,yy  ⋯  Nₙ,yy ]
        [ N₁,z  ⋯  Nₙ,z ]  [ N₁,zz  ⋯  Nₙ,zz ]
        ```

        Order 1 from :meth:`get_shape_derivatives_ref` (order 1) via the inverse Jacobian; order 2 by the chain rule on the full reference Hessian, mixed derivatives and curvature ∂²x/∂ξ² included.

        Shape: ``(ne, nq, dim, npe)``.
        """
        if order not in (1, 2):
            raise ValueError(
                f"order must be 1 or 2 in physical coordinates, not {order!r}."
            )
        return self.__shape_derivatives(matrix_type, order)

    @cache_computed_values
    def __shape_derivatives(
        self, matrix_type: MatrixType, order: int
    ) -> FeArray.FeArrayALike:
        if order == 2:
            return self.__mapping.get_shape_hessians(matrix_type)

        dN_e_q = self.__mapping.get_shape_gradients_simplex(matrix_type)
        if dN_e_q is not None:
            return dN_e_q

        invJ_e_q = self._get_inverse_jacobian(matrix_type)

        dN_q = self.get_shape_derivatives_ref(matrix_type, 1)
        # Derivation of shape functions in the (x, y, z) coordinates
        dN_e_q = invJ_e_q @ FeArray.from_q(dN_q, invJ_e_q.shape[0])

        return dN_e_q

    # --------------------------------------------------------------------------------------------
    # Finite element matrices
    # --------------------------------------------------------------------------------------------

    # Linear elastic problem

    @cache_computed_values
    def get_strain_matrix(self, matrix_type: MatrixType) -> FeArray.FeArrayALike:
        """Strain-displacement operator ``ε = B · u`` in **Kelvin–Mandel** notation.

        With ``c = 1/√2`` (the Kelvin–Mandel scaling on shear terms) and DOF
        columns ordered ``(uₓ₁, u_y₁, uₓ₂, u_y₂, …, uₓₙ, u_yₙ)`` in 2D
        (extend with ``u_z`` in 3D):

        2D — 3 strain components ``(ε_xx, ε_yy, √2·ε_xy)``:
        ```
        [ N₁,x    0     N₂,x    0    ⋯  Nₙ,x    0   ]
        [  0     N₁,y    0     N₂,y  ⋯   0     Nₙ,y ]
        [ c·N₁,y c·N₁,x c·N₂,y c·N₂,x ⋯ c·Nₙ,y c·Nₙ,x ]
        ```

        3D — 6 strain components ``(ε_xx, ε_yy, ε_zz, √2·ε_yz, √2·ε_xz, √2·ε_xy)``:
        ```
        [ N₁,x    0      0     ⋯  Nₙ,x    0      0    ]
        [  0     N₁,y    0     ⋯   0     Nₙ,y    0    ]
        [  0      0     N₁,z   ⋯   0      0     Nₙ,z  ]
        [  0     c·N₁,z c·N₁,y ⋯   0     c·Nₙ,z c·Nₙ,y]
        [ c·N₁,z  0     c·N₁,x ⋯  c·Nₙ,z  0     c·Nₙ,x]
        [ c·N₁,y c·N₁,x  0     ⋯  c·Nₙ,y c·Nₙ,x  0    ]
        ```

        The ``c`` factor makes ``B`` orthonormal so ``εᵀ·σ`` equals the inner
        product ``ε:σ`` directly — no factor-of-2 correction like Voigt needs.

        Shape: ``(ne, nq, 3, npe·dim)`` in 2D, ``(ne, nq, 6, npe·dim)`` in 3D.
        """

        dN_e_q = self.get_shape_derivatives(matrix_type, 1)

        ne = self.num_elements
        nq = self.get_gauss(matrix_type).num_quadrature_points
        npe = self.num_nodes_per_element
        dim = self.dim

        cM = 1 / np.sqrt(2)

        columns_x = np.arange(0, npe * dim, dim)
        columns_y = np.arange(1, npe * dim, dim)
        columns_z = np.arange(2, npe * dim, dim)

        if self.dim == 2:
            B_e_q = np.zeros((ne, nq, 3, npe * dim))

            dNdx = dN_e_q[:, :, 0]
            dNdy = dN_e_q[:, :, 1]

            B_e_q[:, :, 0, columns_x] = dNdx
            B_e_q[:, :, 1, columns_y] = dNdy
            B_e_q[:, :, 2, columns_x] = dNdy * cM
            B_e_q[:, :, 2, columns_y] = dNdx * cM
        else:
            B_e_q = np.zeros((ne, nq, 6, npe * dim))

            dNdx = dN_e_q[:, :, 0]
            dNdy = dN_e_q[:, :, 1]
            dNdz = dN_e_q[:, :, 2]

            B_e_q[:, :, 0, columns_x] = dNdx
            B_e_q[:, :, 1, columns_y] = dNdy
            B_e_q[:, :, 2, columns_z] = dNdz
            B_e_q[:, :, 3, columns_y] = dNdz * cM
            B_e_q[:, :, 3, columns_z] = dNdy * cM
            B_e_q[:, :, 4, columns_x] = dNdz * cM
            B_e_q[:, :, 4, columns_z] = dNdx * cM
            B_e_q[:, :, 5, columns_x] = dNdy * cM
            B_e_q[:, :, 5, columns_y] = dNdx * cM

        return FeArray.asfearray(B_e_q)

    # reaction diffusion problem

    @cache_computed_values
    def get_reaction_part(
        self, matrix_type: MatrixType, num_dofs_per_node: int = 1
    ) -> FeArray.FeArrayALike:
        """Building block of the reaction/mass term — precomputed ``wJ · Nᵀ · N``.

        ``num_dofs_per_node=1`` (default) — scalar fields (thermal, phase-field).
        ``num_dofs_per_node=dim``         — vector fields (elastic dynamics); uses the
        block-diagonal shape functions from :meth:`get_shape_functions_rep`.

        ```
        reactionPart_e_q = wJ · Nᵀ · N
        M_e               = (coef · reactionPart_e_q).sum(over Gauss points)
        ```

        Shape: ``(ne, nq, npe·num_dofs_per_node, npe·num_dofs_per_node)``.
        """

        weighted_jacobian = self.get_weighted_jacobian(matrix_type)
        N_q = self.get_shape_functions_rep(matrix_type, num_dofs_per_node)
        N_e_q = FeArray.from_q(N_q, weighted_jacobian.shape[0])

        reaction_part_e_q = weighted_jacobian * N_e_q.T @ N_e_q

        return reaction_part_e_q

    @cache_computed_values
    def get_diffusion_part(self, matrix_type: MatrixType) -> FeArray.FeArrayALike:
        """Building block of the scalar diffusion term — precomputed ``wJ · dNᵀ``.

        ```
        diffuse_part_e_q = wJ · dNᵀ
        D1_e      = (diffuse_part_e_q · A · dN).sum(over Gauss points)
        D2_e      = (diffuse_part_e_q · dN).sum(over Gauss points)
        ```

        Shape: ``(ne, nq, npe, dim)``.
        """

        wJ_e_q = self.get_weighted_jacobian(matrix_type)
        dN_e_q = self.get_shape_derivatives(matrix_type, 1)

        diffuse_part_e_q = wJ_e_q * dN_e_q.T

        return diffuse_part_e_q

    @cache_computed_values
    def get_source_part(
        self, matrix_type: MatrixType, num_dofs_per_node: int = 1
    ) -> FeArray.FeArrayALike:
        """Building block of the source/body-force term — precomputed ``wJ · Nᵀ``.

        ``num_dofs_per_node=1`` (default) — scalar fields (thermal heat source, phase-field).
        ``num_dofs_per_node=dim``         — vector body forces (elastic, hyperelastic);
        uses the block-diagonal shape functions from :meth:`get_shape_functions_rep`.

        ```
        sourcePart_e_q = wJ · Nᵀ
        F_e             = (f · sourcePart_e_q).sum(over Gauss points)
        ```

        Same pattern as :meth:`get_reaction_part` but for the linear form ``∫ f · v dΩ``. Each ``num_dofs_per_node`` value is cached independently.

        Shape: ``(ne, nq, npe·num_dofs_per_node, num_dofs_per_node)``.
        """

        wJ_e_q = self.get_weighted_jacobian(matrix_type)
        N_q = self.get_shape_functions_rep(matrix_type, num_dofs_per_node)
        N_e_q = FeArray.from_q(N_q, wJ_e_q.shape[0])

        source_part_e_q = wJ_e_q * N_e_q.T

        return source_part_e_q

    def get_gradient(
        self, u: _types.FloatArray, matrix_type=MatrixType.RIGI
    ) -> FeArray.FeArrayALike:
        """Displacement gradient ``∇u`` at the Gauss points, padded to ``3×3``.

        Parameters
        ----------
        u
            Flattened nodal field ``[ux₁, uy₁, uz₁, …, uxₙ, uyₙ, uzₙ]`` of
            size ``nn · dim``. ``dim`` is inferred from ``u.size``.
        matrix_type
            Integration scheme. Defaults to :attr:`MatrixType.RIGI`.

        Returns
        -------
        FeArray
            Gradient field. Layout depends on ``dim`` (unused components are
            zeroed so the result is always ``3×3``):

            ``dim == 1``:
            ```
            [ ux,x   0    0  ]
            [  0     0    0  ]
            [  0     0    0  ]
            ```

            ``dim == 2``:
            ```
            [ ux,x  ux,y   0  ]
            [ uy,x  uy,y   0  ]
            [  0     0     0  ]
            ```

            ``dim == 3``:
            ```
            [ ux,x  ux,y  ux,z ]
            [ uy,x  uy,y  uy,z ]
            [ uz,x  uz,y  uz,z ]
            ```

            Shape: ``(ne, nq, 3, 3)``.
        """

        nn = self.__num_nodes
        assert isinstance(u, np.ndarray) and u.size % nn == 0
        dpn = u.size // nn
        assert dpn in [1, 2, 3]

        # properties
        ne = self.num_elements
        npe = self.num_nodes_per_element
        dim = self.dim

        dN_e_q = self.get_shape_derivatives(matrix_type, 1)
        nq = dN_e_q.shape[1]
        # Shape functions (ne, nq, npe)
        dxN_e_q = dN_e_q[:, :, 0, :]
        if dim > 1:
            dyN_e_q = dN_e_q[:, :, 1, :]
        if dim > 2:
            dzN_e_q = dN_e_q[:, :, 2, :]

        # u for each elements as (ne, npe*dim) array
        u_e = self.locates_sol_e(u, dpn)
        # u for each elements reshaped as (ne, npe, dpn) array
        u_e_n = np.reshape(u_e, (ne, npe, dpn))

        grad_e_q = FeArray.zeros(ne, nq, 3, 3)
        for p in range(nq):
            grad_e_q[:, p, :dim, 0] = np.einsum(
                "en,end->ed", dxN_e_q[:, p], u_e_n[..., :dim]
            )
            if dim > 1:
                grad_e_q[:, p, :dim, 1] = np.einsum(
                    "en,end->ed",
                    dyN_e_q[:, p],
                    u_e_n[..., :dim],  # type: ignore
                )
            if dim > 2:
                grad_e_q[:, p, :dim, 2] = np.einsum(
                    "en,end->ed",
                    dzN_e_q[:, p],
                    u_e_n[..., :dim],  # type: ignore
                )

        return grad_e_q

    # --------------------------------------------------------------------------------------------
    # Nodes & Elements
    # --------------------------------------------------------------------------------------------

    def get_elements_nodes(
        self, nodes: _types.IntArray, exclusively=True
    ) -> _types.IntArray:
        """Returns elements that exclusively or not use the specified nodes."""
        connect = self.__connect
        connect_n_e = self.get_connectivity()

        if isinstance(nodes, list):
            nodes = np.array(nodes)

        # Check that there are no excess nodes
        # It is possible that the nodes entered do not belong to the group
        if connect_n_e.shape[0] <= nodes.max():  # type: ignore
            # Remove all excess nodes
            nodes = nodes[nodes < connect_n_e.shape[0]]

        columns = connect_n_e[nodes].nonzero()[1]

        elements = list(set(columns))

        if exclusively:
            # Check whether elements use only nodes in the node list

            # get nodes used by elements
            nodes_elem = set(connect[elements].ravel())

            # detect nodes used by elements that are not in the nodes specified
            nodes_intru = list(nodes_elem - set(nodes))

            # We detect the list of elements associated with unused nodes
            cols = connect_n_e[nodes_intru].nonzero()[1]
            elements_intru = list(set(cols))

            if len(elements_intru) > 0:
                # Remove detected elements
                elements = list(set(elements) - set(elements_intru))

        return np.asarray(elements, dtype=int)

    def get_nodes_conditions(self, func: Callable) -> _types.IntArray:  # type: ignore
        """Returns nodes that meet the specified conditions.

        Parameters
        ----------
        func
            Function using x, y and z nodes coordinates and returning boolean values.

            examples :\n
            \t lambda x, y, z: (x < 40) & (x > 20) & (y<10) \n
            \t lambda x, y, z: (x == 40) | (x == 50) \n
            \t lambda x, y, z: x >= 0

        Returns
        -------
        _types.IntArray
            nodes that meet conditions
        """

        xn, yn, zn = self.coord.T

        try:
            array_test = np.asarray(func(xn, yn, zn))
            if array_test.dtype == bool:
                idx = np.where(array_test)[0]
                return self.__nodes[idx].copy()
            else:
                print("The function must return a Boolean.")
        except TypeError:
            print("Must provide a 3-parameter function of type lambda x,y,z: ...")

            return None  # type: ignore [return-value]

    def get_nodes_point(self, point: Point.PointALike) -> _types.IntArray:
        """Returns nodes on the point."""

        point = as_point(point)

        xn, yn, zn = self.coord.T

        idx = np.where((xn == point.x) & (yn == point.y) & (zn == point.z))[0]

        if len(idx) == 0:
            # the previous condition may be too restrictive: allow round-off relative to the group size
            extent = np.ptp(self.coord, axis=0).max()
            tolerance = 1e-6 * (extent if extent > 0 else 1.0)
            distances = np.linalg.norm(self.coord - point.coord, axis=1)
            idx = np.where(distances <= tolerance)[0]

        return self.__nodes[idx].copy()

    def get_nodes_line(self, line: "Line") -> _types.IntArray:
        """Returns nodes on the line."""

        assert isinstance(line, Line)

        idx = np.where(line.contains(self.coord, 1e-12))[0]
        return self.__nodes[idx].copy()

    def get_nodes_domain(self, domain: "Domain") -> _types.IntArray:
        """Returns nodes in the domain."""

        assert isinstance(domain, Domain)

        idx = np.where(domain.encloses(self.coord, 1e-12))[0]
        return self.__nodes[idx].copy()

    def get_nodes_circle(self, circle: "Circle", only_on_edge=False) -> _types.IntArray:
        """Returns nodes in the circle.

        Both selections are taken in the circle's own plane; use `get_nodes_cylinder` to select through a thickness.
        """

        assert isinstance(circle, Circle)

        test = circle.contains if only_on_edge else circle.encloses

        idx = np.where(test(self.coord, 1e-12))[0]
        return self.__nodes[idx].copy()

    def get_nodes_cylinder(
        self, circle: "Circle", direction=None, only_on_edge=False
    ) -> _types.IntArray:
        """Returns nodes in the cylinder."""

        if direction is None:
            direction = [0, 0, 1]
        assert isinstance(circle, Circle)

        rot_axis = np.cross(np.asarray(circle.n), direction)
        if np.linalg.norm(rot_axis) <= 1e-12:
            # n == direction
            i = (circle.pt1 - circle.center).coord
            J = jacobian_matrix(i, direction)
        else:
            # n != direction
            # (rot_axis, j, direction)
            R = circle.diam / 2
            J = jacobian_matrix(rot_axis, direction)
            coord_n = np.einsum(
                "ij,nj->ni", np.linalg.inv(J), circle.coord - circle.center.coord
            )
            # (rot_axis, j*cj, direction)
            cj = (R - coord_n[:, 1].max()) / R
            J[:, 1] *= cj

        eps = 1e-12
        coord = np.einsum(
            "ij,nj->ni", np.linalg.inv(J), self.coord - circle.center.coord
        )

        vals = np.linalg.norm(coord[:, :2], axis=1)
        if only_on_edge:
            idx = np.where(
                (vals <= circle.diam / 2 + eps) & (vals >= circle.diam / 2 - eps)
            )
        else:
            idx = np.where(vals <= circle.diam / 2 + eps)

        return self.__nodes[idx]

    # TODO Get_Nodes_Points
    # use Points.contour also give a normal
    # get all geom contour exept le last one
    # "Line" -> Plane equation
    # CircleArc -> Cylinder do something like get_nodes_cylinder

    def set_tag(
        self,
        nodes: _types.IntArray,
        tag: str,
        elements: _types.IntArray | None = None,
    ):
        """Set a tag on the nodes and elements belonging to the group of elements.

        Parameters
        ----------
        nodes : _types.IntArray
            list of nodes
        tag : str
            tag used
        elements : _types.IntArray, optional
            elements to tag, by default those using only `nodes`, which also catches neighbours whose nodes all lie on the tag's border
        """
        assert isinstance(tag, str), "tag must be a string"
        if nodes.size == 0:
            # a partition keeps a tag it holds no node of: every rank knows every tag
            if self.__global_nodes is not None:
                self.__dict_nodes_tags[tag] = nodes
            return
        self.__set_nodes_tag(nodes, tag)
        if elements is None:
            elements = self.get_elements_nodes(nodes=nodes, exclusively=True)
        self.__set_elements_tag(elements, tag)

    def __set_nodes_tag(self, nodes: _types.IntArray, tag: str):
        """Adds a tag to the nodes.

        Parameters
        ----------
        nodes : _types.IntArray
            list of nodes
        tag : str
            tag used
        """
        if nodes.size == 0:
            return
        assert isinstance(tag, str), "tag must be a string"

        if np.min(nodes) < 0 or np.max(nodes) >= self.__num_nodes:
            raise Exception(
                f"nodes must be within the range [0, {self.__num_nodes - 1}]."
            )

        self.__dict_nodes_tags[tag] = nodes

    @property
    def node_tags(self) -> list[str]:
        """Returns node tags."""
        return list(self.__dict_nodes_tags.keys())

    @property
    def _dict_nodes_tags(self) -> dict[str, _types.IntArray]:
        """Dictionary associating tags with nodes."""
        return self.__dict_nodes_tags.copy()

    def __set_elements_tag(self, elements: _types.IntArray, tag: str):
        """Adds a tag to elements.

        Parameters
        ----------
        elements : _types.IntArray
            list of elements
        tag : str
            tag used
        """

        elements = np.asarray(elements)
        if elements.size == 0:
            return
        assert isinstance(tag, str), "tag must be a string"

        if elements.ndim != 1 or not np.issubdtype(elements.dtype, np.integer):
            raise Exception("elements must be a 1D array of integers.")

        if np.min(elements) < 0 or np.max(elements) >= self.num_elements:
            raise Exception(
                f"elements must be within the range [0, {self.num_elements - 1}]."
            )

        self.__dict_elements_tags[tag] = elements

    @property
    def element_tags(self) -> list[str]:
        """returns element tags."""
        return list(self.__dict_elements_tags.keys())

    @property
    def _dict_elements_tags(self) -> dict[str, _types.IntArray]:
        """dictionary associating tags with elements."""
        return self.__dict_elements_tags.copy()

    def get_elements_tag(self, tag: str) -> _types.IntArray:
        """Returns elements associated with the tag."""
        if tag not in self.__dict_elements_tags:
            raise KeyError(f"The {tag} tag is unknown.")
        return self.__dict_elements_tags[tag]

    def get_nodes_tag(self, tag: str) -> _types.IntArray:
        """Returns node associated with the tag."""
        if tag not in self.__dict_nodes_tags:
            raise KeyError(f"The {tag} tag is unknown.")
        return self.__dict_nodes_tags[tag]

    def locates_sol_e(
        self, sol: _types.FloatArray, num_dofs_per_node: int | None = None
    ) -> _types.FloatArray:
        """Locates sol on elements, ``(ne, ...)``."""

        nn = self.__num_nodes

        if isinstance(num_dofs_per_node, (int, float)):
            sol_e = sol[self.get_assembly(num_dofs_per_node)]
        elif sol.shape[0] == nn * self.dim:
            sol_e = sol[self.get_assembly(self.dim)]
        elif sol.shape[0] == nn:
            sol_e = sol[self.connect]
        else:
            raise Exception("Wrong dimension")

        return sol_e

    def get_points_in_elem(
        self, coordinates_n: _types.NumberArray, elem: int
    ) -> _types.IntArray:
        """Indexes of the coordinates (n, 3) contained in the element."""
        coord_n: _types.FloatArray = np.asarray(coordinates_n, dtype=float).reshape(
            -1, 3
        )
        elements_n = np.full(coord_n.shape[0], elem)
        ref_distance_n = self.__get_ref_distance(coord_n, elements_n)[0]
        return np.flatnonzero(ref_distance_n >= -1e-10)

    def get_mapping(
        self,
        coordinates_n: _types.NumberArray,
        elements_e: _types.IntArray | None = None,
        need_coordinates=False,
    ) -> tuple[
        _types.IntArray,
        _types.IntArray,
        _types.IntArray,
        _types.FloatArray | None,
    ]:
        """Locates coordinates within elements.

        Returns
        -------

            - detected_nodes : The nodes that have been identified within the detected elements with shape=(nn,).
            - detected_elements_e : The elements in which the nodes have been detected with shape=(ne,).
            - connect_e_n : The connectivity matrix that includes the nodes identified in each element with shape=(ne, ?).
                The "?" indicates that the array may have varying dimensions along axis=1.
            - coord_in_elem_n : The coordinates of the identified nodes, expressed in the reference element's (ξ, η, ζ) coordinate system.
                This is applicable only if need_coordinates is set to True. A node in several elements takes its ξ in the most inside one.
        """

        _params._check_is_vector(coordinates_n)

        # (node, element) pairs, _p = per pair
        nodes_p, elements_p, xi_p, ref_distance_p = self._get_all_containing_elements(
            coordinates_n, elements_e
        )

        # group the pairs by element: each element gets its nodes
        order_p = np.lexsort((nodes_p, elements_p))
        detected_elements_e, start_e = np.unique(elements_p[order_p], return_index=True)
        connect_e_n = np.empty(detected_elements_e.size, dtype=object)  # (ne, ?)
        for e, nodes in enumerate(np.split(nodes_p[order_p], start_e[1:])):
            connect_e_n[e] = nodes

        if need_coordinates:
            # ξ in the most inside element: sort by node, then by decreasing refDistance
            order_p = np.lexsort((-ref_distance_p, nodes_p))
            best_n = order_p[np.unique(nodes_p[order_p], return_index=True)[1]]
            coord_in_elem_n = np.full((len(coordinates_n), self.dim), np.inf)
            coord_in_elem_n[nodes_p[best_n]] = xi_p[best_n]
        else:
            coord_in_elem_n = None

        return np.unique(nodes_p), detected_elements_e, connect_e_n, coord_in_elem_n

    def _get_containing_elements(
        self,
        coordinates_n: _types.NumberArray,
        elements_e: _types.IntArray | None = None,
        keep: (
            Callable[[_types.IntArray, _types.IntArray], _types.BoolArray] | None
        ) = None,
    ) -> tuple[_types.IntArray, _types.FloatArray]:
        """Element (-1 if none) and ξ (inf if none) of each node, in its most inside element; keep(nodes_p, elements_p) filters the (node, element) pairs."""

        # (node, element) pairs, _p = per pair
        nodes_p, elements_p, xi_p, ref_distance_p = self._get_all_containing_elements(
            coordinates_n, elements_e
        )
        if keep is not None:
            keep_p = keep(nodes_p, elements_p)
            nodes_p, elements_p = nodes_p[keep_p], elements_p[keep_p]
            xi_p, ref_distance_p = xi_p[keep_p], ref_distance_p[keep_p]

        # sort by node, then by decreasing refDistance: the first pair of each node is the best
        order_p = np.lexsort((-ref_distance_p, nodes_p))
        best_n = order_p[np.unique(nodes_p[order_p], return_index=True)[1]]
        nn = len(coordinates_n)
        element_n = np.full(nn, -1)  # (nn,)
        xi_n = np.full((nn, self.dim), np.inf)  # (nn, dim)
        element_n[nodes_p[best_n]] = elements_p[best_n]
        xi_n[nodes_p[best_n]] = xi_p[best_n]
        return element_n, xi_n

    def _get_all_containing_elements(
        self,
        coordinates_n: _types.NumberArray,
        elements_e: _types.IntArray | None = None,
        chunk: int = 200_000,
    ) -> tuple[_types.IntArray, _types.IntArray, _types.FloatArray, _types.FloatArray]:
        """Every (node, element, ξ, refDistance) with the node inside the element; candidates from a ball query on element bounding spheres."""

        coordinates_n = np.asarray(coordinates_n, dtype=float)  # (nn, 3)
        elements_e = self.elements if elements_e is None else np.asarray(elements_e)
        nn = coordinates_n.shape[0]
        empty = (
            np.empty(0, dtype=int),
            np.empty(0, dtype=int),
            np.empty((0, self.dim)),
            np.empty(0),
        )
        if elements_e.size == 0 or nn == 0:
            return empty

        # bounding sphere of each element
        center_e, radius_e = self.__spheres
        if 100 * nn < elements_e.size:
            # few nodes (probes): only the elements centered within the largest radius of a node, in their order
            near_n = self.__centers.query_ball_point(
                coordinates_n, radius_e[elements_e].max()
            )
            near = np.zeros(center_e.shape[0], dtype=bool)
            near[list(itertools.chain.from_iterable(near_n))] = True
            elements_e = elements_e[near[elements_e]]
            if elements_e.size == 0:
                return empty
        center_e, radius_e = center_e[elements_e], radius_e[elements_e]
        tree = spatial.cKDTree(coordinates_n)

        # elements by chunks of about `chunk` (node, element) pairs, to bound the memory
        count_e = tree.query_ball_point(
            center_e, radius_e, workers=-1, return_length=True
        )
        chunk_e = np.cumsum(count_e) // chunk
        starts = np.flatnonzero(np.diff(chunk_e)) + 1

        # _p = per (node, element) pair
        containing: list[tuple[_types.AnyArray, ...]] = [empty]
        for i_elem in np.split(np.arange(elements_e.size), starts):
            # nodes in each element's own sphere, one list per element
            near_e = tree.query_ball_point(
                center_e[i_elem], radius_e[i_elem], workers=-1
            )
            # flattened into pairs
            elements_p = np.repeat(elements_e[i_elem], count_e[i_elem])
            nodes_p = np.fromiter(
                itertools.chain.from_iterable(near_e), int, count_e[i_elem].sum()
            )
            # node inside the element
            ref_distance_p, xi_p = self.__get_ref_distance(
                coordinates_n[nodes_p], elements_p
            )
            inside_p = ref_distance_p >= -1e-10
            containing.append(
                (
                    nodes_p[inside_p],
                    elements_p[inside_p],
                    xi_p[inside_p],
                    ref_distance_p[inside_p],
                )
            )

        return tuple(np.concatenate(c) for c in zip(*containing))  # type: ignore [return-value]

    def __get_ref_distance(
        self, coordinates_n: _types.FloatArray, elements_n: _types.IntArray
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """(refDistance, ξ) of each node in its element: how far ξ is inside the reference element, > 0 inside, 0 on a side, < 0 outside; -inf off a 0D, 1D or 2D element."""

        topology = self.topology
        if topology not in ("POINT", "SEG", "QUAD", "HEXA", "TRI", "TETRA", "PRISM"):
            raise ValueError(f"refDistance not implemented for {topology}.")

        xi_n = self._get_xi(coordinates_n, elements_n)  # (nn, dim)
        ref_distance_n = self.__reference_element.get_ref_distance(xi_n)
        ref_distance_n[~np.isfinite(ref_distance_n)] = -np.inf  # (nn,)

        # a surface (line, point) in a higher dim space: ξ only gives the projection, check the distance
        if self.dim < 3 and coordinates_n.shape[0] > 0:
            connect = self._nodes_idx[self.connect]
            coord_elem_n = self.coord[connect[elements_n]]  # (nn, npe, 3)
            with np.errstate(all="ignore"):
                x_n = self.__mapping.get_physical_nodes(
                    xi_n, elements_n
                )  # x(ξ) (nn, 3)
                distance_n = np.linalg.norm(x_n - coordinates_n, axis=1)
                size_n = np.ptp(coord_elem_n, 1).max(1)
                ref_distance_n[~(distance_n <= 1e-10 * size_n)] = -np.inf

        return ref_distance_n, xi_n

    def _get_xi(
        self, coordinates_n: _types.NumberArray, elements_n: _types.IntArray
    ) -> _types.FloatArray:
        """(ξ, η, ζ) of each node in its element by inverse mapping, outside the reference element if the node is outside, inf if Newton fails; the closest point for a line or face in space."""
        return self.__mapping.get_xi(coordinates_n, elements_n)


# --------------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------------

# import must be done here to avoid circular imports
from . import elems  # noqa: E402


class GroupElemFactory:
    DICT_GMSH_DATA: dict[int, tuple[ElemType, int, int, int, int, int, int, int]] = {
        #  key: ElemType, npe, dim, order,  num_vertices, num_edges, num_faces, num_volumes
        # fmt: off
        15: (ElemType.POINT, 1, 0, 0, 0, 0, 0, 0),
        1: (ElemType.SEG2, 2, 1, 1, 2, 0, 0, 0),
        8: (ElemType.SEG3, 3, 1, 2, 2, 1, 0, 0),
        26: (ElemType.SEG4, 4, 1, 3, 2, 2, 0, 0),
        27: (ElemType.SEG5, 5, 1, 4, 2, 3, 0, 0),
        2: (ElemType.TRI3, 3, 2, 1, 3, 0, 0, 0),
        9: (ElemType.TRI6, 6, 2, 2, 3, 3, 0, 0),
        21: (ElemType.TRI10, 10, 2, 3, 3, 6, 1, 0),
        23: (ElemType.TRI15, 15, 2, 4, 3, 9, 3, 0),
        3: (ElemType.QUAD4, 4, 2, 1, 4, 0, 0, 0),
        16: (ElemType.QUAD8, 8, 2, 2, 4, 4, 0, 0),
        10: (ElemType.QUAD9, 9, 2, 2, 4, 4, 1, 0),
        4: (ElemType.TETRA4, 4, 3, 1, 4, 0, 0, 0),
        11: (ElemType.TETRA10, 10, 3, 2, 4, 6, 0, 0),
        5: (ElemType.HEXA8, 8, 3, 1, 8, 0, 0, 0),
        17: (ElemType.HEXA20, 20, 3, 2, 8, 12, 0, 0),
        12: (ElemType.HEXA27, 27, 3, 2, 8, 12, 6, 1),
        6: (ElemType.PRISM6, 6, 3, 1, 6, 0, 0, 0),
        18: (ElemType.PRISM15, 15, 3, 2, 6, 9, 0, 0),
        13: (ElemType.PRISM18, 18, 3, 2, 6, 9, 3, 0),
        # 7: (ElemType.PYRA5, 5, 3, 1,        5, 0, 0, 0),
        # 19: (ElemType.PYRA13, 13, 3, 2,     5, 8, 0, 0),
        # 14: (ElemType.PYRA14, 14, 3, 2,     5, 8, 1, 0),
        # fmt: on
    }
    """gmsh_id: (ElemType, npe, dim, order, num_vertices, num_edges, num_faces, num_volumes)"""

    DICT_ELEMTYPE: dict[ElemType, tuple[int, int, int, int, int, int, int, int]] = {
        values[0]: (key, *values[1:]) for key, values in DICT_GMSH_DATA.items()
    }
    """ElemType: (gmsh_id, npe, dim, order, num_vertices, num_edges, num_faces, num_volumes)"""

    @staticmethod
    def get_elem_infos(
        gmsh_id: int,
    ) -> tuple[ElemType, int, int, int, int, int, int, int]:
        """return elem_type, npe, dim, order, num_vertices, num_edges, num_faces, num_volumes\n
        associated with the gmsh id.
        """

        if gmsh_id not in GroupElemFactory.DICT_GMSH_DATA:
            raise KeyError(
                f"gmsh_id {gmsh_id} is not supported yet, but it can be added to DICT_GMSH_DATA."
            )

        return GroupElemFactory.DICT_GMSH_DATA[gmsh_id]

    GROUP_CLASS_MAP: dict[ElemType, type[_GroupElem]] = {
        ElemType.POINT: elems.POINT,
        ElemType.SEG2: elems.SEG2,
        ElemType.SEG3: elems.SEG3,
        ElemType.SEG4: elems.SEG4,
        ElemType.SEG5: elems.SEG5,
        ElemType.TRI3: elems.TRI3,
        ElemType.TRI6: elems.TRI6,
        ElemType.TRI10: elems.TRI10,
        ElemType.TRI15: elems.TRI15,
        ElemType.QUAD4: elems.QUAD4,
        ElemType.QUAD8: elems.QUAD8,
        ElemType.QUAD9: elems.QUAD9,
        ElemType.TETRA4: elems.TETRA4,
        ElemType.TETRA10: elems.TETRA10,
        ElemType.HEXA8: elems.HEXA8,
        ElemType.HEXA20: elems.HEXA20,
        ElemType.HEXA27: elems.HEXA27,
        ElemType.PRISM6: elems.PRISM6,
        ElemType.PRISM15: elems.PRISM15,
        ElemType.PRISM18: elems.PRISM18,
    }

    _REFERENCE_ELEMENTS: dict[ElemType, type[_ReferenceElement]] = {
        ElemType.POINT: elems._point._POINT,
        ElemType.SEG2: elems._seg._SEG2,
        ElemType.SEG3: elems._seg._SEG3,
        ElemType.SEG4: elems._seg._SEG4,
        ElemType.SEG5: elems._seg._SEG5,
        ElemType.TRI3: elems._tri._TRI3,
        ElemType.TRI6: elems._tri._TRI6,
        ElemType.TRI10: elems._tri._TRI10,
        ElemType.TRI15: elems._tri._TRI15,
        ElemType.QUAD4: elems._quad._QUAD4,
        ElemType.QUAD8: elems._quad._QUAD8,
        ElemType.QUAD9: elems._quad._QUAD9,
        ElemType.TETRA4: elems._tetra._TETRA4,
        ElemType.TETRA10: elems._tetra._TETRA10,
        ElemType.HEXA8: elems._hexa._HEXA8,
        ElemType.HEXA20: elems._hexa._HEXA20,
        ElemType.HEXA27: elems._hexa._HEXA27,
        ElemType.PRISM6: elems._prism._PRISM6,
        ElemType.PRISM15: elems._prism._PRISM15,
        ElemType.PRISM18: elems._prism._PRISM18,
    }

    @staticmethod
    @functools.cache
    def _get_reference_element(elem_type: ElemType) -> _ReferenceElement:
        """The one reference element of elem_type."""
        _, *infos = GroupElemFactory.DICT_ELEMTYPE[elem_type]
        return GroupElemFactory._REFERENCE_ELEMENTS[elem_type](elem_type, *infos)

    @staticmethod
    def _create(
        gmsh_id: int, connect: _types.IntArray, coordinates: _types.FloatArray
    ) -> _GroupElem:
        """Creates an element group.

        Parameters
        ----------
        gmsh_id : int
            id gmsh
        connect : _types.IntArray
            connection matrix storing nodes for each element (ne, npe)
        coordinates : _types.FloatArray
            coordinate matrix (contains all mesh coordinates)

        Returns
        -------
        GroupeElem
            the element group
        """

        elem_type = GroupElemFactory.get_elem_infos(gmsh_id)[0]

        try:
            group_class = GroupElemFactory.GROUP_CLASS_MAP[elem_type]
        except KeyError as err:
            raise NotImplementedError(f"Beam not implemented for {elem_type}") from err

        return group_class(gmsh_id, connect, coordinates)

    @staticmethod
    def create(
        elem_type: ElemType, connect: _types.IntArray, coordinates: _types.FloatArray
    ) -> _GroupElem:
        """Creates an element group

        Parameters
        ----------
        elem_type : ElemType
            element type
        connect : _types.IntArray
            connection matrix storing nodes for each element (ne, npe)
        coordinates : _types.FloatArray
            coordinate matrix (contains all mesh coordinates)

        Returns
        -------
        GroupeElem
            the element group
        """

        if elem_type not in GroupElemFactory.DICT_ELEMTYPE:
            raise KeyError("Element type unknown.")

        gmsh_id = GroupElemFactory.DICT_ELEMTYPE[elem_type][0]

        return GroupElemFactory._create(gmsh_id, connect, coordinates)

    @staticmethod
    def _get_2d_element_types(elem_type: ElemType) -> list[ElemType]:
        """Returns 2d element types associated with the elementType.

        Parameters
        ----------
        elem_type : ElemType
            element type

        Returns
        -------
        list[ElemType]
            the element types
        """

        assert elem_type in ElemType.get_3d(), "eleme type must be 3d element"

        if elem_type is ElemType.TETRA4:
            return [ElemType.TRI3]
        elif elem_type is ElemType.TETRA10:
            return [ElemType.TRI6]
        elif elem_type is ElemType.HEXA8:
            return [ElemType.QUAD4]
        elif elem_type is ElemType.HEXA20:
            return [ElemType.QUAD8]
        elif elem_type is ElemType.HEXA27:
            return [ElemType.QUAD9]
        elif elem_type is ElemType.PRISM6:
            return [ElemType.TRI3, ElemType.QUAD4]
        elif elem_type is ElemType.PRISM15:
            return [ElemType.TRI6, ElemType.QUAD8]
        elif elem_type is ElemType.PRISM18:
            return [ElemType.TRI6, ElemType.QUAD9]
        else:
            raise KeyError("Element type unknown.")
