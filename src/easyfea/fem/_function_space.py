# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Function space module.\n
The nodes a scalar field lives on, and their DOFs ``node * dpn + d``."""

from typing import TYPE_CHECKING, Iterable

import numpy as np

from ..utilities import _types
from ..utilities import mpi

from ._utils import ElemType, MatrixType, _Order

if TYPE_CHECKING:
    from ._group_elem import _GroupElem
    from ._mesh import Mesh


class _FunctionSpace:
    """Scalar function space over a mesh's groups: numbers its nodes and expands them to DOFs node-major, the only place ``node * dpn + d`` is computed."""

    def __init__(
        self,
        nodes: _types.IntArray,
        dict_group_elem: dict["_GroupElem", "_GroupElem"],
    ):
        """Over ``nodes``, the sorted ids carrying a DOF, on the group mapped to each mesh group (whose connect holds the node ids), the group itself when isoparametric."""
        self.__dict_group_elem = dict_group_elem
        self.__num_nodes = nodes.size
        self.__rows: _types.IntArray | None = None
        self.__exchange: mpi.Exchange | None = None
        # super-parametric: the nodes no group reaches carry no DOF
        if nodes.size > 0 and nodes[-1] >= nodes.size:
            rows = np.full(nodes[-1] + 1, -1, dtype=int)
            rows[nodes] = np.arange(nodes.size)
            rows.flags.writeable = False
            self.__rows = rows

    def __getstate__(self) -> dict:
        # communicators do not pickle: a copy rebuilds its exchange
        return {**self.__dict__, "_FunctionSpace__exchange": None}

    @property
    def num_nodes(self) -> int:
        """number of nodes carrying a DOF (the mesh nodes when isoparametric)"""
        return self.__num_nodes

    @property
    def num_coords(self) -> int:
        """number of node ids, the mesh nodes then the nodes this space adds; above ``nn`` when some carry no DOF"""
        return max(group.num_nodes for group in self.__dict_group_elem.values())

    @property
    def _dof_nodes(self) -> _types.IntArray:
        """Node id of each DOF row (nn,)."""
        return self.get_dof_nodes(np.arange(self.num_coords))

    @property
    def _dof_owners(self) -> _types.IntArray | None:
        """Owner rank of each DOF row (nn,), -1 for none, None when never partitioned: a vertex by its mesh node's owner, a cell node by its element's rank, any other (added, or a geometry mid node) by the lowest owner of its support vertices."""
        owners = self.__get_partition_group()._node_owners
        return None if owners is None else owners[self._dof_nodes]

    @property
    def rank(self) -> int:
        """rank of the partition the space belongs to, 0 in serial"""
        return self.__get_partition_group().rank

    def _get_exchange(self) -> mpi.Exchange | None:
        """mpi.Exchange of the DOF rows (nn,), None unless partitioned; the node exchange of the groups when every node carries a DOF. Collective on a partitioned mesh."""
        group = self.__get_partition_group()
        if not _FunctionSpace.__is_partitioned(self.__dict_group_elem):
            return None
        if self.__rows is None and self.num_nodes == self.num_coords:
            return group._get_node_exchange()
        if self.__exchange is None:
            nodes = self._dof_nodes
            owners = group._node_owners
            assert owners is not None
            self.__exchange = mpi._build_exchange(
                self.global_nodes[nodes], owners[nodes], mpi.COMM
            )
        return self.__exchange

    @property
    def global_nodes(self) -> _types.IntArray:
        """Global id of each node id (num_coords,), read-only, the serial ids at any rank count: the mesh nodes', then the others' (each block sorted); `arange(num_coords)` when the mesh was never partitioned."""
        global_nodes = self.__get_partition_group()._global_nodes
        if global_nodes is None:
            global_nodes = np.arange(self.num_coords)
            global_nodes.flags.writeable = False
        return global_nodes

    def __get_partition_group(self) -> "_GroupElem":
        """A group holding the space's node partition: a partner's, else the geometry's (iso)."""
        groups = self.__dict_group_elem
        return next(
            (
                partner
                for group_elem, partner in groups.items()
                if partner is not group_elem
            ),
            next(iter(groups)),
        )

    def __gather_held(self, nodes: _types.IntArray) -> _types.IntArray:
        """The node ids this rank holds among every rank's ``nodes``, sorted; exchanged in global ids. Collective."""
        global_nodes = self.global_nodes
        exchanged = mpi._concatenate_array(global_nodes[nodes])
        held = exchanged[np.isin(exchanged, global_nodes)]
        return np.sort(_FunctionSpace.__get_local(global_nodes, held))

    @staticmethod
    def __get_local(
        global_nodes: _types.IntArray, ids: _types.IntArray
    ) -> _types.IntArray:
        """Node id of each global id of ``ids``, all held: its position in ``global_nodes`` (unique, sorted by block)."""
        order = np.argsort(global_nodes, kind="stable")
        return order[np.searchsorted(global_nodes[order], ids)]

    @property
    def order(self) -> int:
        """highest order of the groups the field lives on, from which `Mesh._with_function_space` rebuilds it"""
        return max(group.order for group in self.__dict_group_elem.values())

    @property
    def coord(self) -> _types.FloatArray:
        """node coordinates (nn + added nodes, 3), indexed by node id: the mesh nodes, then the added nodes"""
        groups = self.__dict_group_elem
        coord = np.zeros((self.num_coords, 3))
        for group_elem in [*groups, *groups.values()]:
            coord[group_elem.nodes] = group_elem.coord
        return coord

    def _update_coord(self) -> None:
        """Moves the added nodes with the geometry, from each group's own mapping (curved for TRI6 → 3); the numbering stays."""
        groups = self.__dict_group_elem
        # this rank's mesh nodes (num_coords, 3), and which rows they fill (num_coords,)
        coord = np.zeros((self.num_coords, 3))
        known = np.zeros(coord.shape[0], dtype=bool)
        for group_elem in groups:
            coord[group_elem.nodes] = group_elem.coord
            known[group_elem.nodes] = True
        # every other node of a partner, at its local coordinates through the group's shape functions (ne, nOff, 3); main-dimension groups last, so that they win on shared nodes
        for group_elem, partner in sorted(groups.items(), key=lambda gp: gp[0].dim):
            if partner is group_elem:
                continue
            xi = partner.get_local_coords()[partner.num_vertices :]
            N = group_elem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0]
            ids = partner.connect[:, partner.num_vertices :]
            # a rank holding a node but not the mesh node it sits on (TRI3 beside a QUAD9 of another rank) takes it from its own element
            is_off = ~known[ids]
            coord[ids[is_off]] = (N @ coord[group_elem.connect])[is_off]
        for group_elem, partner in groups.items():
            if partner is not group_elem:
                partner.coord = coord

    def get_list_group_elem(self, dim: int | None = None) -> list["_GroupElem"]:
        """Groups this space puts on the mesh's groups of dimension ``dim`` (the main one by default), in the order of `Mesh.get_list_group_elem`: the group itself when isoparametric, whose nodes are node ids."""
        groups = self.__dict_group_elem
        if dim is None:
            dim = max(group_elem.dim for group_elem in groups)
        return [
            partner
            for group_elem, partner in reversed(groups.items())
            if group_elem.dim == dim
        ]

    @staticmethod
    def get_rule(group_elem: "_GroupElem", matrix_type: MatrixType) -> _Order:
        """Integration rule of ``matrix_type`` on ``group_elem``, a group of a space (rigi, P2 on TETRA4: TETRA10's 4 nodes, not TETRA4's 1), as an explicit order, so that data sampled on the geometry at it lands where the field's terms integrate."""
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        reference_element = GroupElemFactory._get_reference_element(
            group_elem.elem_type
        )
        return MatrixType.order(reference_element._get_order(matrix_type))

    def get_connect(self, group_elem: "_GroupElem") -> _types.IntArray:
        """Node ids of each element (ne, npe), in the layout of the group's element in this space."""
        return self.__dict_group_elem[group_elem].connect

    def get_dof_nodes(self, ids: _types.IntArray) -> _types.IntArray:
        """The ``ids`` carrying a DOF, in their order (TETRA10 mid nodes under P1 skipped)."""
        ids = np.asarray(ids).ravel()
        if self.__rows is None:
            return ids[ids < self.__num_nodes]
        has_dof = ids < self.__rows.size
        has_dof[has_dof] = self.__rows[ids[has_dof]] >= 0
        return ids[has_dof]

    def _close_selection(self, nodes: _types.IntArray) -> _types.IntArray:
        """``nodes``, then the nodes of every lower-dimension element whose vertices the selection of all ranks holds (the chord midpoint a test on a curved face misses); collective on a partitioned mesh."""
        groups = self.__dict_group_elem
        main_dim = max(group_elem.dim for group_elem in groups)
        partitioned = _FunctionSpace.__is_partitioned(groups)
        nodes = nodes.astype(np.int64)
        selected = np.zeros(self.num_coords, bool)
        selected[self.__gather_held(nodes) if partitioned else nodes] = True
        closure = [np.empty(0, np.int64)]
        for group_elem, partner in groups.items():
            if 0 < group_elem.dim < main_dim:
                closed = selected[partner.connect[:, : partner.num_vertices]].all(
                    axis=1
                )
                closure.append(partner.connect[closed, partner.num_vertices :].ravel())
        added = np.unique(np.concatenate(closure, dtype=np.int64))
        # a rank can hold a node without the face it sits on
        if partitioned:
            added = self.__gather_held(added)
            # the nodes of this rank's main-dimension elements
            held = [
                partner.nodes
                for group_elem, partner in groups.items()
                if group_elem.dim == main_dim
            ]
            added = added[np.isin(added, np.concatenate(held))]
        return np.concatenate([nodes, added[~selected[added]]])

    def _update_tags(self) -> None:
        """Tags each partner like its group: the tagged nodes and every node of the tagged elements it holds, gathered since a rank can hold a node through a cell without the face it sits on; collective on a partitioned mesh."""
        groups = {
            group_elem: partner
            for group_elem, partner in self.__dict_group_elem.items()
            if group_elem.dim > 0
        }
        # this rank's nodes of each tag
        dict_nodes: dict[str, list[_types.IntArray]] = {}
        for group_elem, partner in groups.items():
            elements = group_elem._dict_elements_tags
            for tag, nodes in group_elem._dict_nodes_tags.items():
                dict_nodes.setdefault(tag, []).append(nodes)
                if tag in elements:
                    dict_nodes[tag].append(partner.connect[elements[tag]].ravel())
        partitioned = _FunctionSpace.__is_partitioned(groups)
        tags = list(dict_nodes)
        if partitioned:
            tags = sorted(
                set().union(*mpi.allgather(tags, mpi.COMM if partitioned else None))
            )
        for tag in tags:
            nodes = np.concatenate(
                [np.empty(0, np.int64), *dict_nodes.get(tag, [])], dtype=np.int64
            )
            nodes = np.unique(self.__gather_held(nodes) if partitioned else nodes)
            for group_elem, partner in groups.items():
                if partner is not group_elem:
                    partner.set_tag(
                        nodes[np.isin(nodes, partner.nodes)],
                        tag,
                        group_elem._dict_elements_tags.get(tag, np.empty(0, int)),
                    )

    @staticmethod
    def __is_partitioned(groups: Iterable["_GroupElem"]) -> bool:
        """Whether the ranks share the mesh of these groups."""
        return all(group_elem.is_partitioned for group_elem in groups)

    def get_mesh_values(
        self, dofs_values: _types.FloatArray, dpn: int
    ) -> _types.FloatArray:
        """Values (mesh.num_nodes, dpn) at the mesh nodes of the DOF vector ``dofs_values`` (nn*dpn,): the reshape when isoparametric, else per group the values at its nodes or, super-parametric, lifted by the space's shape functions; zero rows at the nodes no main-dimension element covers."""
        groups = self.__dict_group_elem
        # the values of each node (nn, dpn)
        values = np.asarray(dofs_values).reshape(-1, dpn)
        if all(partner is group_elem for group_elem, partner in groups.items()):
            return values
        # the node values (nn, dpn), filled by the main-dimension groups
        dim = max(group_elem.dim for group_elem in groups)
        node_values = np.zeros(
            (max(group_elem.num_nodes for group_elem in groups), dpn)
        )
        for group_elem, partner in groups.items():
            if group_elem.dim != dim:
                continue
            if partner.num_nodes_per_element >= group_elem.num_nodes_per_element:
                # iso or sub-parametric: every geometry node carries a DOF (ne, npe, dpn)
                rows = self.__get_rows(group_elem.connect)
                node_values[group_elem.connect] = values[rows]
            else:
                # super-parametric: the space's functions at the geometry's local coordinates (npe, npe partner) times the element values (ne, npe partner, dpn); P1 on TETRA10 gives the edge means
                xi = group_elem.get_local_coords()
                N = partner._eval_functions(partner._get_shape_functions(), xi)[:, 0]
                rows = self.__get_rows(partner.connect)
                node_values[group_elem.connect] = N @ values[rows]
        return node_values

    def get_node_values(
        self, dofs_values: _types.FloatArray, dpn: int
    ) -> _types.FloatArray:
        """DOF vector ``dofs_values`` indexed by node id, the layout `Kinematics` reads through a partner's connect: itself when every node carries a DOF, else the nodes without one hold 0."""
        if dofs_values.size == self.num_coords * dpn:
            return dofs_values
        values = np.zeros(self.num_coords * dpn)
        nodes = (
            np.arange(self.__num_nodes)
            if self.__rows is None
            else np.flatnonzero(self.__rows >= 0)
        )
        values[_FunctionSpace._get_dofs(nodes, dpn)] = dofs_values
        return values

    def get_mesh(self) -> "Mesh":
        """Space mesh: the partner groups over the nodes, numbered as the DOF rows, so that a DOF vector reshaped (nn, dpn) is its node field (TETRA4, 2 → TETRA10 cells; TETRA10, 1 → TETRA4); built on each call, so it follows the geometry; under MPI this rank's elements, ghosts included."""
        # local: `_mesh` and `_group_elem` import this module at their top
        from ._group_elem import GroupElemFactory
        from ._mesh import Mesh

        # the node coordinates in row order (nn, 3), the nodes no group reaches left out (super-parametric)
        coord = self.coord
        if self.__rows is None:
            coord = coord[: self.__num_nodes]
        else:
            coord = coord[np.flatnonzero(self.__rows >= 0)]
        # the partner connects in rows, by element type (ne, npe)
        connects: dict[ElemType, list[_types.IntArray]] = {}
        for partner in self.__dict_group_elem.values():
            rows = self.__get_rows(partner.connect)
            connects.setdefault(partner.elem_type, []).append(rows)
        # one group per type: those of one type joined (SEG3 of a QUAD9 and SEG2 -> SEG3 of a TRI3), a cell both hold kept once, in order
        groups = {}
        for elem_type, list_connect in connects.items():
            connect = np.concatenate(list_connect)
            _, first = np.unique(np.sort(connect, axis=1), axis=0, return_index=True)
            groups[elem_type] = GroupElemFactory.create(
                elem_type, connect[np.sort(first)], coord
            )
        return Mesh(groups)

    def __get_rows(self, nodes: _types.IntArray) -> _types.IntArray:
        """Position of each node id in the node list."""
        if self.__rows is None:
            return nodes
        rows = self.__rows[nodes]
        assert (rows >= 0).all(), "Some nodes carry no DOF in this space."
        return rows

    def get_assembly(self, group_elem: "_GroupElem", dpn: int) -> _types.IntArray:
        """DOFs of each element (ne, npe*dpn), node-major."""
        return _FunctionSpace._get_dofs(
            self.__get_rows(self.get_connect(group_elem)), dpn
        )

    def get_dofs(
        self,
        nodes: _types.IntArray,
        dpn: int,
        components: list[int] | None = None,
    ) -> _types.IntArray:
        """DOFs of ``nodes`` for ``components`` (all by default), node-major and flat."""
        rows = self.__get_rows(np.asarray(nodes).ravel())
        return _FunctionSpace._get_dofs(rows, dpn, components)

    @staticmethod
    def _create_partner_groups(mesh: "Mesh", order: int) -> "_FunctionSpace | None":
        """Space on the partner group of each mesh group, the complete Lagrange element of ``order`` (TETRA4, 2 → TETRA10; QUAD8, 2 → QUAD9), None when every group is its own partner (iso); collective on a partitioned mesh."""
        # numbered in global ids, the serial ones at any rank count: mesh nodes keep theirs, the added nodes take `nn + k` (nn of the whole mesh); then in local ids, the mesh nodes' then the added nodes' this rank holds
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        # a node off the geometry nodes is keyed by its linear vertex function values per global vertex id ({1: 2/3, 2: 1/3} on edge 1-2 at P3), the same in every element holding it
        if order < 1:
            raise ValueError(f"No Lagrange element of order {order}.")
        nn = mesh.num_nodes
        # these values are multiples of 1/order per direction, so integers once multiplied by `scale`
        scale = order**3
        comm = mesh.comm
        # global id of each mesh node (nn,), and the whole mesh's node count
        global_nodes = mesh.global_nodes
        nn_global = int(mpi.reduce_max(int(global_nodes.max(initial=-1)), comm)) + 1

        # owner rank of each mesh node (nn,), from the partition
        first = next(iter(mesh.dict_group_elem.values()))
        rank = first.rank
        owner = first._node_owners
        if owner is None:
            owner = np.full(nn, rank, dtype=np.int64)
        # rows of step 4 are bucketed on their lowest vertex, below this bound
        bound = nn_global * (scale + 1)
        # mesh group -> its partner group, returned
        partners: dict["_GroupElem", "_GroupElem"] = {}
        # mesh group -> (partner elem_type, partner connect (ne, npe), filled in step 5)
        dict_connect: dict["_GroupElem", tuple[ElemType, _types.IntArray]] = {}
        # support size -> one tuple per group: (its partner connect, the partner columns of that size (nCol,), their rows (ne*nCol, size), whether this rank owns them (ne, nCol))
        by_size: dict[int, list[tuple]] = {}

        for group_elem in mesh.dict_group_elem.values():
            if group_elem.dim == 0:
                partners[group_elem] = group_elem
                continue
            # 1. the partner reference element (complete Lagrange of `order`, most nodes: QUAD9 not QUAD8) and the linear one, whose vertex functions give the keys
            topology = group_elem.elem_type.topology
            # reference elements of the group's topology, every order
            refs = [
                GroupElemFactory._get_reference_element(elem_type)
                for elem_type in ElemType
                if elem_type.topology == topology
            ]
            complete = [ref for ref in refs if ref.order == order]
            if not complete:
                raise ValueError(f"No {topology} element of order {order} in EasyFEA.")
            partner = max(complete, key=lambda ref: ref.num_nodes_per_element)
            linear = min(refs, key=lambda ref: ref.num_nodes_per_element)
            # geometry node global ids (ne, npe geometry), partner local coordinates (npe, dim) and the elements this rank owns (ne,)
            nodes = global_nodes[group_elem.connect].astype(np.int64)
            xi = partner.get_local_coords()
            element_owners = group_elem._element_owners
            if element_owners is None:
                element_owners = np.full(group_elem.num_elements, rank, dtype=np.int64)

            # 2. the partner connect (ne, npe) in global ids: the geometry node where a partner node sits on one (vertices, QUAD8 mid nodes), -1 elsewhere until step 5
            connect = np.full(
                (group_elem.num_elements, partner.num_nodes_per_element),
                -1,
                dtype=np.int64,
            )
            # (npe, npe geometry): True where partner node j sits on geometry node i
            at_node = np.abs(xi[:, None] - group_elem.get_local_coords()).max(2) < 1e-12
            j, i = np.nonzero(at_node)
            connect[:, j] = nodes[:, i]
            dict_connect[group_elem] = (partner.elem_type, connect)

            # 3. for the partner nodes off the vertices: integer weights, the same for every element
            # partner columns off the vertices (nOff,) and the linear vertex functions there (nOff, num_vertices)
            off_vertex = np.arange(partner.num_vertices, partner.num_nodes_per_element)
            N = linear._eval_functions(linear._get_shape_functions(), xi[off_vertex])[
                :, 0
            ]
            weights = np.rint(N * scale).astype(np.int64)
            assert np.allclose(N * scale, weights), "Partner nodes not equispaced."
            # 4. one row per (element, node), its (vertex, weight) pairs packed one integer each and sorted, grouped by support size (2 edge, 3 TRI face, 4 QUAD face or TETRA cell, ...) since rows must have equal length; weights counted down, so that ids grow away from the lower vertex
            # support size of each node off the vertices (nOff,)
            sizes = np.count_nonzero(weights, axis=1)
            for size in np.unique(sizes):
                # its nodes, as positions in off_vertex (nCol,), their element vertices (nCol, size) and global vertices (ne, nCol, size)
                columns = np.flatnonzero(sizes == size)
                support = np.nonzero(weights[columns])[1].reshape(columns.size, size)
                vertices = nodes[:, support]
                # vertex * (scale + 1) + scale - weight (ne, nCol, size), then one row per (element, node)
                rows = vertices * (scale + 1) + scale
                rows -= np.take_along_axis(weights[columns], support, 1)
                rows = np.sort(rows, axis=2).reshape(-1, size)
                # a cell node is owned by its element's owner, any other (added or a QUAD8 mid node) by the lowest owner of the support vertices, which holds every element containing the node, as a ghost at least (ne, nCol)
                if group_elem.dim == mesh.dim and size == partner.num_vertices:
                    owners = np.repeat(element_owners[:, None], columns.size, axis=1)
                else:
                    owners = owner[group_elem.connect[:, support]].min(axis=2)
                by_size.setdefault(size, []).append(
                    (connect, off_vertex[columns], rows, owners)
                )

        # 5. the global ids, one support size at a time over all groups and ranks: equal rows are one node, the geometry node holding it or else nn + k in the serial row order
        nn_space = nn_global
        # the support sizes of every rank, so that all run the same collectives
        sizes = sorted(set().union(*mpi.allgather(set(by_size), comm)))
        for size in sizes:
            items = by_size.get(size, [])
            table = np.vstack(
                [np.empty((0, size), np.int64)] + [rows for _, _, rows, _ in items]
            )
            # the geometry node each row's connect entry already holds, -1 if none (nRows,)
            held = np.concatenate(
                [np.empty(0, np.int64)]
                + [c[:, columns].ravel() for c, columns, _, _ in items]
            )
            ids, added = _FunctionSpace.__number_rows(
                table, held, nn_space, bound, comm
            )
            nn_space += added
            # each group's rows are the slice [start, end) of the table
            start = 0
            for connect, columns, rows, _ in items:
                end = start + rows.shape[0]
                connect[:, columns] = ids[start:end].reshape(-1, columns.size)
                start = end

        # 6. the space's nodes this rank holds in global ids: the mesh nodes, then the others sorted (a mesh node only another rank holds, beside its element, then the added nodes); the partner connects in their local ids
        connects = [connect for _, connect in dict_connect.values()]
        others = np.setdiff1d(
            np.concatenate([np.empty(0, np.int64), *map(np.ravel, connects)]),
            global_nodes,
        )
        space_nodes = np.concatenate([global_nodes, others])
        for connect in connects:
            connect[:] = _FunctionSpace.__get_local(space_nodes, connect)
        num_coords = space_nodes.size
        # the owner of each (num_coords,): the mesh nodes by their owner, then the nodes of step 4
        space_owner = np.full(num_coords, -1, dtype=np.int64)
        space_owner[:nn] = owner
        for items in by_size.values():
            for connect, columns, _, owners in items:
                space_owner[connect[:, columns]] = owners
        # 7. the partner groups, or the group itself when it already is its partner; their coordinates are set by `_update_coord`
        for group_elem, (elem_type, connect) in dict_connect.items():
            if elem_type == group_elem.elem_type:
                partners[group_elem] = group_elem
            else:
                partners[group_elem] = GroupElemFactory.create(
                    elem_type, connect, np.zeros((num_coords, 3))
                )
        if all(partner is group_elem for group_elem, partner in partners.items()):
            return None
        # the new partners share the space's node partition and take their group's elements
        if first._node_owners is not None:
            for group_elem, space_group in partners.items():
                if space_group is group_elem:
                    continue
                space_group._set_partition(
                    group_elem._global_elements,
                    group_elem._element_owners,
                    space_nodes,
                    space_owner,
                    rank,
                )
                space_group.is_partitioned = group_elem.is_partitioned
        space = _FunctionSpace(_FunctionSpace.__get_dof_nodes(partners, nn), partners)
        space._update_coord()
        space._update_tags()
        return space

    @staticmethod
    def __get_dof_nodes(
        partners: dict["_GroupElem", "_GroupElem"], nn: int
    ) -> _types.IntArray:
        """The nodes carrying a DOF: all but the mesh nodes no partner reaches (TETRA10, 1 → the mid nodes)."""
        num_coords = max(group.num_nodes for group in partners.values())
        reached = np.unique(
            np.concatenate([group_elem.nodes for group_elem in partners.values()])
        )
        return np.concatenate([reached[reached < nn], np.arange(nn, num_coords)])

    @staticmethod
    def _get_partition(group_elem: "_GroupElem") -> dict:
        """Partition of ``group_elem`` as `_set_partition` takes it, never `is_partitioned`: a loaded group is detached."""
        return {
            "global_elements": (
                None
                if group_elem._element_owners is None
                else group_elem._global_elements
            ),
            "element_owners": group_elem._element_owners,
            "global_nodes": group_elem._global_nodes,
            "node_owners": group_elem._node_owners,
            "rank": group_elem.rank,
        }

    def _get_data(self) -> tuple[int, dict[ElemType, tuple | None]]:
        """What `_from_data` needs to restore the space: ``num_coords``, and per mesh group's elem_type its partner's (elem_type, connect, partition, node tags, element tags), None when the group is its own partner."""
        return self.num_coords, {
            group_elem.elem_type: (
                None
                if partner is group_elem
                else (
                    partner.elem_type,
                    partner.connect,
                    _FunctionSpace._get_partition(partner),
                    partner._dict_nodes_tags,
                    partner._dict_elements_tags,
                )
            )
            for group_elem, partner in self.__dict_group_elem.items()
        }

    @staticmethod
    def _from_data(
        mesh: "Mesh", data: tuple[int, dict[ElemType, tuple | None]]
    ) -> "_FunctionSpace":
        """Space of ``mesh`` restored from `_get_data`, numbered as it was saved (the serial ids at any rank count); not collective, the mesh may be a rank's piece loaded detached."""
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        num_coords, dict_data = data
        partners: dict["_GroupElem", "_GroupElem"] = {}
        for elem_type, group_elem in mesh.dict_group_elem.items():
            partner_data = dict_data[elem_type]
            if partner_data is None:
                partners[group_elem] = group_elem
                continue
            partner_type, connect, partition, nodes_tags, elements_tags = partner_data
            partner = GroupElemFactory.create(
                partner_type, connect, np.zeros((num_coords, 3))
            )
            partner._set_partition(**partition)
            for tag, nodes in nodes_tags.items():
                partner.set_tag(nodes, tag, elements_tags.get(tag))
            partners[group_elem] = partner
        dof_nodes = _FunctionSpace.__get_dof_nodes(partners, mesh.num_nodes)
        space = _FunctionSpace(dof_nodes, partners)
        space._update_coord()
        return space

    @staticmethod
    def __number_rows(
        rows: _types.IntArray,
        held: _types.IntArray,
        start: int,
        bound: int,
        comm,
    ) -> tuple[_types.IntArray, int]:
        """Id of each row (nRows, size), equal rows over the ranks being one node: the geometry node holding it on any rank (`held`, -1 if none), else `start + k` in the rows' order over the ranks, the serial ids at any rank count; and how many ids were added. Rows sorted on a rank bucketed by their first column, below `bound`, so that the duplicates of a node meet."""
        unique, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        held_unique = np.full(unique.shape[0], -1, dtype=np.int64)
        np.maximum.at(held_unique, inverse, held)
        if comm is None:
            return _FunctionSpace.__number_bucket(unique, held_unique, start)[
                inverse
            ], int(np.count_nonzero(held_unique < 0))

        size = comm.Get_size()
        bucket = unique[:, 0] * size // bound
        order = np.argsort(bucket, kind="stable")
        splits = np.cumsum(np.bincount(bucket, minlength=size))[:-1]
        received = mpi.alltoall(np.split(unique[order], splits), comm)
        received_held = mpi.alltoall(np.split(held_unique[order], splits), comm)
        mine = np.vstack([np.empty((0, rows.shape[1]), np.int64), *received])
        mine_held = np.concatenate([np.empty(0, np.int64), *received_held])
        # this bucket's rows, deduplicated over the ranks; held by any rank
        bucket_rows, bucket_inverse = np.unique(mine, axis=0, return_inverse=True)
        bucket_inverse = bucket_inverse.ravel()
        bucket_held = np.full(bucket_rows.shape[0], -1, dtype=np.int64)
        np.maximum.at(bucket_held, bucket_inverse, mine_held)
        # buckets in rank order are in row order: the lower buckets' added ids first
        added = int(np.count_nonzero(bucket_held < 0))
        offset = mpi.exscan_sum(added, comm)
        ids = _FunctionSpace.__number_bucket(bucket_rows, bucket_held, start + offset)
        sent = np.cumsum([array.shape[0] for array in received])[:-1]
        back = mpi.alltoall(np.split(ids[bucket_inverse], sent), comm)
        ids_unique = np.empty(unique.shape[0], dtype=np.int64)
        ids_unique[order] = np.concatenate([np.empty(0, np.int64), *back])
        return ids_unique[inverse], mpi.reduce_sum(added, comm)

    @staticmethod
    def __number_bucket(
        rows: _types.IntArray, held: _types.IntArray, start: int
    ) -> _types.IntArray:
        """Id of each distinct sorted row: its held geometry node, else `start + k` in row order."""
        ids = held.copy()
        is_added = held < 0
        ids[is_added] = start + np.arange(np.count_nonzero(is_added))
        return ids

    @staticmethod
    def _get_dofs(
        nodes: _types.IntArray,
        dpn: int,
        components: list[int] | None = None,
    ) -> _types.IntArray:
        """DOFs ``node * dpn + d`` of each node, side by side (d = index in `get_unknowns()`, x = 0, y = 1): nodes [7, 9] at dpn = 2 give [14, 15, 18, 19]; a (ne, npe) connect gives (ne, npe*len(components))."""
        nodes = np.asarray(nodes, dtype=np.int64)
        d = np.arange(dpn) if components is None else np.asarray(components)
        dofs = nodes[..., None] * dpn + d.astype(np.int64)
        # explicit width: an empty (0, npe) connect must keep its columns
        return dofs.reshape(*nodes.shape[:-1], nodes.shape[-1] * d.size)

    @staticmethod
    def _get_rows(
        assembly_e: _types.IntArray, ncols: int | None = None
    ) -> _types.IntArray:
        """Row of each local matrix entry from the row DOFs (ne, nrows), `ncols` columns wide (square by default)."""
        ne, nrows = assembly_e.shape
        ncols = nrows if ncols is None else ncols
        return np.repeat(assembly_e, ncols).reshape((ne, nrows * ncols))

    @staticmethod
    def _get_columns(
        assembly_e: _types.IntArray, nrows: int | None = None
    ) -> _types.IntArray:
        """Column of each local matrix entry from the column DOFs (ne, ncols), `nrows` rows tall (square by default)."""
        ne, ncols = assembly_e.shape
        nrows = ncols if nrows is None else nrows
        return np.repeat(assembly_e, nrows, axis=0).reshape((ne, nrows * ncols))
