# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Function space module.\n
The nodes a scalar field lives on, and their DOFs ``node * dof_n + d``."""

from typing import TYPE_CHECKING, Iterable

import numpy as np

from ..Utilities import _types
from ..Utilities._mpi import (
    MPI_COMM,
    Allgather,
    Reduce_max,
    Concatenate_array,
    Exchange,
    Build_exchange,
)
from ._utils import ElemType, MatrixType, _Order

if TYPE_CHECKING:
    from ._group_elem import _GroupElem
    from ._mesh import Mesh


class _FunctionSpace:
    """Scalar function space over a mesh's groups: numbers its nodes and expands them to DOFs node-major, the only place ``node * dof_n + d`` is computed."""

    def __init__(
        self,
        nodes: _types.IntArray,
        dict_groupElem: dict["_GroupElem", "_GroupElem"],
    ):
        """Over ``nodes``, the sorted ids carrying a DOF, on the group mapped to each mesh group (whose connect holds the node ids), the group itself when isoparametric."""
        self.__dict_groupElem = dict_groupElem
        self.__Nn = nodes.size
        self.__rows: _types.IntArray | None = None
        self.__exchange: Exchange | None = None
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
    def Nn(self) -> int:
        """number of nodes carrying a DOF (the mesh nodes when isoparametric)"""
        return self.__Nn

    @property
    def Ncoords(self) -> int:
        """number of node ids, the mesh nodes then the nodes this space adds; above ``Nn`` when some carry no DOF"""
        return max(group.Nn for group in self.__dict_groupElem.values())

    @property
    def _dofNodes(self) -> _types.IntArray:
        """Node id of each DOF row (Nn,)."""
        return self.Get_dof_nodes(np.arange(self.Ncoords))

    @property
    def _dofOwners(self) -> _types.IntArray | None:
        """Owner rank of each DOF row (Nn,), -1 for none, None when never partitioned: a vertex by its mesh node's owner, a cell node by its element's rank, any other (added, or a geometry mid node) by the lowest owner of its support vertices."""
        owners = self.__Get_partition_group()._nodeOwners
        return None if owners is None else owners[self._dofNodes]

    @property
    def rank(self) -> int:
        """rank of the partition the space belongs to, 0 in serial"""
        return self.__Get_partition_group().rank

    def _Get_exchange(self) -> Exchange | None:
        """Exchange of the DOF rows (Nn,), None unless partitioned; the node exchange of the groups when every node carries a DOF. Collective on a partitioned mesh."""
        group = self.__Get_partition_group()
        if not _FunctionSpace.__Is_partitioned(self.__dict_groupElem):
            return None
        if self.__rows is None and self.Nn == self.Ncoords:
            return group._Get_node_exchange()
        if self.__exchange is None:
            nodes = self._dofNodes
            owners = group._nodeOwners
            assert owners is not None
            self.__exchange = Build_exchange(
                self.globalNodes[nodes], owners[nodes], MPI_COMM
            )
        return self.__exchange

    @property
    def globalNodes(self) -> _types.IntArray:
        """Global id of each node id (Ncoords,), read-only, the serial ids at any rank count: the mesh nodes', then the others' (each block sorted); `arange(Ncoords)` when the mesh was never partitioned."""
        globalNodes = self.__Get_partition_group()._globalNodes
        if globalNodes is None:
            globalNodes = np.arange(self.Ncoords)
            globalNodes.flags.writeable = False
        return globalNodes

    def __Get_partition_group(self) -> "_GroupElem":
        """A group holding the space's node partition: a partner's, else the geometry's (iso)."""
        groups = self.__dict_groupElem
        return next(
            (partner for g, partner in groups.items() if partner is not g),
            next(iter(groups)),
        )

    def __Gather_held(self, nodes: _types.IntArray) -> _types.IntArray:
        """The node ids this rank holds among every rank's ``nodes``, sorted; exchanged in global ids. Collective."""
        globalNodes = self.globalNodes
        exchanged = Concatenate_array(globalNodes[nodes])
        held = exchanged[np.isin(exchanged, globalNodes)]
        return np.sort(_FunctionSpace.__Get_local(globalNodes, held))

    @staticmethod
    def __Get_local(
        globalNodes: _types.IntArray, ids: _types.IntArray
    ) -> _types.IntArray:
        """Node id of each global id of ``ids``, all held: its position in ``globalNodes`` (unique, sorted by block)."""
        order = np.argsort(globalNodes, kind="stable")
        return order[np.searchsorted(globalNodes[order], ids)]

    @property
    def order(self) -> int:
        """highest order of the groups the field lives on, from which `Mesh._With_FunctionSpace` rebuilds it"""
        return max(group.order for group in self.__dict_groupElem.values())

    @property
    def coord(self) -> _types.FloatArray:
        """node coordinates (Nn + added nodes, 3), indexed by node id: the mesh nodes, then the added nodes"""
        groups = self.__dict_groupElem
        coord = np.zeros((self.Ncoords, 3))
        for groupElem in [*groups, *groups.values()]:
            coord[groupElem.nodes] = groupElem.coord
        return coord

    def _Update_coord(self) -> None:
        """Moves the added nodes with the geometry, from each group's own mapping (curved for TRI6 → 3); the numbering stays."""
        groups = self.__dict_groupElem
        # this rank's mesh nodes (Ncoords, 3), and which rows they fill (Ncoords,)
        coord = np.zeros((self.Ncoords, 3))
        known = np.zeros(coord.shape[0], dtype=bool)
        for groupElem in groups:
            coord[groupElem.nodes] = groupElem.coord
            known[groupElem.nodes] = True
        # every other node of a partner, at its local coordinates through the group's shape functions (Ne, nOff, 3); main-dimension groups last, so that they win on shared nodes
        for groupElem, partner in sorted(groups.items(), key=lambda gp: gp[0].dim):
            if partner is groupElem:
                continue
            xi = partner.Get_Local_Coords()[partner.Nvertex :]
            N = groupElem._Eval_Functions(groupElem._N(), xi)[:, 0]
            ids = partner.connect[:, partner.Nvertex :]
            # a rank holding a node but not the mesh node it sits on (TRI3 beside a QUAD9 of another rank) takes it from its own element
            isOff = ~known[ids]
            coord[ids[isOff]] = (N @ coord[groupElem.connect])[isOff]
        for groupElem, partner in groups.items():
            if partner is not groupElem:
                partner.coord = coord

    def Get_list_groupElem(self, dim: int | None = None) -> list["_GroupElem"]:
        """Groups this space puts on the mesh's groups of dimension ``dim`` (the main one by default), in the order of `Mesh.Get_list_groupElem`: the group itself when isoparametric, whose nodes are node ids."""
        groups = self.__dict_groupElem
        if dim is None:
            dim = max(groupElem.dim for groupElem in groups)
        return [
            partner
            for groupElem, partner in reversed(groups.items())
            if groupElem.dim == dim
        ]

    @staticmethod
    def Get_rule(groupElem: "_GroupElem", matrixType: MatrixType) -> _Order:
        """Integration rule of ``matrixType`` on ``groupElem``, a group of a space (rigi, P2 on TETRA4: TETRA10's 4 nodes, not TETRA4's 1), as an explicit order, so that data sampled on the geometry at it lands where the field's terms integrate."""
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        referenceElement = GroupElemFactory._Get_reference_element(groupElem.elemType)
        return MatrixType.Order(referenceElement._Get_order(matrixType))

    def Get_connect(self, groupElem: "_GroupElem") -> _types.IntArray:
        """Node ids of each element (Ne, nPe), in the layout of the group's element in this space."""
        return self.__dict_groupElem[groupElem].connect

    def Get_dof_nodes(self, ids: _types.IntArray) -> _types.IntArray:
        """The ``ids`` carrying a DOF, in their order (TETRA10 mid nodes under P1 skipped)."""
        ids = np.asarray(ids).ravel()
        if self.__rows is None:
            return ids[ids < self.__Nn]
        hasDof = ids < self.__rows.size
        hasDof[hasDof] = self.__rows[ids[hasDof]] >= 0
        return ids[hasDof]

    def _Close_selection(self, nodes: _types.IntArray) -> _types.IntArray:
        """``nodes``, then the nodes of every lower-dimension element whose vertices the selection of all ranks holds (the chord midpoint a test on a curved face misses); collective on a partitioned mesh."""
        groups = self.__dict_groupElem
        mainDim = max(groupElem.dim for groupElem in groups)
        partitioned = _FunctionSpace.__Is_partitioned(groups)
        nodes = nodes.astype(np.int64)
        selected = np.zeros(self.Ncoords, bool)
        selected[self.__Gather_held(nodes) if partitioned else nodes] = True
        closure = [np.empty(0, np.int64)]
        for groupElem, partner in groups.items():
            if 0 < groupElem.dim < mainDim:
                closed = selected[partner.connect[:, : partner.Nvertex]].all(axis=1)
                closure.append(partner.connect[closed, partner.Nvertex :].ravel())
        added = np.unique(np.concatenate(closure, dtype=np.int64))
        # a rank can hold a node without the face it sits on
        if partitioned:
            added = self.__Gather_held(added)
            # the nodes of this rank's main-dimension elements
            held = [p.nodes for g, p in groups.items() if g.dim == mainDim]
            added = added[np.isin(added, np.concatenate(held))]
        return np.concatenate([nodes, added[~selected[added]]])

    def _Update_tags(self) -> None:
        """Tags each partner like its group: the tagged nodes and every node of the tagged elements it holds, gathered since a rank can hold a node through a cell without the face it sits on; collective on a partitioned mesh."""
        groups = {
            groupElem: partner
            for groupElem, partner in self.__dict_groupElem.items()
            if groupElem.dim > 0
        }
        # this rank's nodes of each tag
        dict_nodes: dict[str, list[_types.IntArray]] = {}
        for groupElem, partner in groups.items():
            elements = groupElem._dict_elements_tags
            for tag, nodes in groupElem._dict_nodes_tags.items():
                dict_nodes.setdefault(tag, []).append(nodes)
                if tag in elements:
                    dict_nodes[tag].append(partner.connect[elements[tag]].ravel())
        partitioned = _FunctionSpace.__Is_partitioned(groups)
        tags = list(dict_nodes)
        if partitioned:
            tags = sorted(
                set().union(*Allgather(tags, MPI_COMM if partitioned else None))
            )
        for tag in tags:
            nodes = np.concatenate(
                [np.empty(0, np.int64), *dict_nodes.get(tag, [])], dtype=np.int64
            )
            nodes = np.unique(self.__Gather_held(nodes) if partitioned else nodes)
            for groupElem, partner in groups.items():
                if partner is not groupElem:
                    partner.Set_Tag(
                        nodes[np.isin(nodes, partner.nodes)],
                        tag,
                        groupElem._dict_elements_tags.get(tag, np.empty(0, int)),
                    )

    @staticmethod
    def __Is_partitioned(groups: Iterable["_GroupElem"]) -> bool:
        """Whether the ranks share the mesh of these groups."""
        return all(groupElem.isPartitioned for groupElem in groups)

    def Get_meshValues(
        self, dofsValues: _types.FloatArray, dof_n: int
    ) -> _types.FloatArray:
        """Values (mesh.Nn, dof_n) at the mesh nodes of the DOF vector ``dofsValues`` (Nn*dof_n,): the reshape when isoparametric, else per group the values at its nodes or, super-parametric, lifted by the space's shape functions; zero rows at the nodes no main-dimension element covers."""
        groups = self.__dict_groupElem
        # the values of each node (Nn, dof_n)
        values = np.asarray(dofsValues).reshape(-1, dof_n)
        if all(partner is groupElem for groupElem, partner in groups.items()):
            return values
        # the node values (Nn, dof_n), filled by the main-dimension groups
        dim = max(groupElem.dim for groupElem in groups)
        nodeValues = np.zeros((max(g.Nn for g in groups), dof_n))
        for groupElem, partner in groups.items():
            if groupElem.dim != dim:
                continue
            if partner.nPe >= groupElem.nPe:
                # iso or sub-parametric: every geometry node carries a DOF (Ne, nPe, dof_n)
                rows = self.__Get_rows(groupElem.connect)
                nodeValues[groupElem.connect] = values[rows]
            else:
                # super-parametric: the space's functions at the geometry's local coordinates (nPe, nPe partner) times the element values (Ne, nPe partner, dof_n); P1 on TETRA10 gives the edge means
                xi = groupElem.Get_Local_Coords()
                N = partner._Eval_Functions(partner._N(), xi)[:, 0]
                rows = self.__Get_rows(partner.connect)
                nodeValues[groupElem.connect] = N @ values[rows]
        return nodeValues

    def Get_nodeValues(
        self, dofsValues: _types.FloatArray, dof_n: int
    ) -> _types.FloatArray:
        """DOF vector ``dofsValues`` indexed by node id, the layout `Kinematics` reads through a partner's connect: itself when every node carries a DOF, else the nodes without one hold 0."""
        if dofsValues.size == self.Ncoords * dof_n:
            return dofsValues
        values = np.zeros(self.Ncoords * dof_n)
        nodes = (
            np.arange(self.__Nn)
            if self.__rows is None
            else np.flatnonzero(self.__rows >= 0)
        )
        values[_FunctionSpace._Get_dofs(nodes, dof_n)] = dofsValues
        return values

    def Get_mesh(self) -> "Mesh":
        """Space mesh: the partner groups over the nodes, numbered as the DOF rows, so that a DOF vector reshaped (Nn, dof_n) is its node field (TETRA4, 2 → TETRA10 cells; TETRA10, 1 → TETRA4); built on each call, so it follows the geometry; under MPI this rank's elements, ghosts included."""
        # local: `_mesh` and `_group_elem` import this module at their top
        from ._group_elem import GroupElemFactory
        from ._mesh import Mesh

        # the node coordinates in row order (Nn, 3), the nodes no group reaches left out (super-parametric)
        coord = self.coord
        if self.__rows is None:
            coord = coord[: self.__Nn]
        else:
            coord = coord[np.flatnonzero(self.__rows >= 0)]
        # the partner connects in rows, by element type (Ne, nPe)
        connects: dict[ElemType, list[_types.IntArray]] = {}
        for partner in self.__dict_groupElem.values():
            rows = self.__Get_rows(partner.connect)
            connects.setdefault(partner.elemType, []).append(rows)
        # one group per type: those of one type joined (SEG3 of a QUAD9 and SEG2 -> SEG3 of a TRI3), a cell both hold kept once, in order
        groups = {}
        for elemType, list_connect in connects.items():
            connect = np.concatenate(list_connect)
            _, first = np.unique(np.sort(connect, axis=1), axis=0, return_index=True)
            groups[elemType] = GroupElemFactory.Create(
                elemType, connect[np.sort(first)], coord
            )
        return Mesh(groups)

    def __Get_rows(self, nodes: _types.IntArray) -> _types.IntArray:
        """Position of each node id in the node list."""
        if self.__rows is None:
            return nodes
        rows = self.__rows[nodes]
        assert (rows >= 0).all(), "Some nodes carry no DOF in this space."
        return rows

    def Get_assembly_e(self, groupElem: "_GroupElem", dof_n: int) -> _types.IntArray:
        """DOFs of each element (Ne, nPe*dof_n), node-major."""
        return _FunctionSpace._Get_dofs(
            self.__Get_rows(self.Get_connect(groupElem)), dof_n
        )

    def Get_dofs(
        self,
        nodes: _types.IntArray,
        dof_n: int,
        components: list[int] | None = None,
    ) -> _types.IntArray:
        """DOFs of ``nodes`` for ``components`` (all by default), node-major and flat."""
        rows = self.__Get_rows(np.asarray(nodes).ravel())
        return _FunctionSpace._Get_dofs(rows, dof_n, components)

    @staticmethod
    def _Create_partner_groups(mesh: "Mesh", order: int) -> "_FunctionSpace | None":
        """Space on the partner group of each mesh group, the complete Lagrange element of ``order`` (TETRA4, 2 → TETRA10; QUAD8, 2 → QUAD9), None when every group is its own partner (iso); collective on a partitioned mesh."""
        # numbered in global ids, the serial ones at any rank count: mesh nodes keep theirs, the added nodes take `Nn + k` (Nn of the whole mesh); then in local ids, the mesh nodes' then the added nodes' this rank holds
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        # a node off the geometry nodes is keyed by its linear vertex function values per global vertex id ({1: 2/3, 2: 1/3} on edge 1-2 at P3), the same in every element holding it
        if order < 1:
            raise ValueError(f"No Lagrange element of order {order}.")
        Nn = mesh.Nn
        # these values are multiples of 1/order per direction, so integers once multiplied by `scale`
        scale = order**3
        comm = mesh.comm
        # global id of each mesh node (Nn,), and the whole mesh's node count
        globalNodes = mesh.globalNodes
        NnGlobal = int(Reduce_max(int(globalNodes.max(initial=-1)), comm)) + 1

        # owner rank of each mesh node (Nn,), from the partition
        first = next(iter(mesh.dict_groupElem.values()))
        rank = first.rank
        owner = first._nodeOwners
        if owner is None:
            owner = np.full(Nn, rank, dtype=np.int64)
        # rows of step 4 are bucketed on their lowest vertex, below this bound
        bound = NnGlobal * (scale + 1)
        # mesh group -> its partner group, returned
        partners: dict["_GroupElem", "_GroupElem"] = {}
        # mesh group -> (partner elemType, partner connect (Ne, nPe), filled in step 5)
        dict_connect: dict["_GroupElem", tuple[ElemType, _types.IntArray]] = {}
        # support size -> one tuple per group: (its partner connect, the partner columns of that size (nCol,), their rows (Ne*nCol, size), whether this rank owns them (Ne, nCol))
        bySize: dict[int, list[tuple]] = {}

        for groupElem in mesh.dict_groupElem.values():
            if groupElem.dim == 0:
                partners[groupElem] = groupElem
                continue
            # 1. the partner reference element (complete Lagrange of `order`, most nodes: QUAD9 not QUAD8) and the linear one, whose vertex functions give the keys
            topology = groupElem.elemType.topology
            # reference elements of the group's topology, every order
            refs = [
                GroupElemFactory._Get_reference_element(elemType)
                for elemType in ElemType
                if elemType.topology == topology
            ]
            complete = [ref for ref in refs if ref.order == order]
            if not complete:
                raise ValueError(f"No {topology} element of order {order} in EasyFEA.")
            partner = max(complete, key=lambda ref: ref.nPe)
            linear = min(refs, key=lambda ref: ref.nPe)
            # geometry node global ids (Ne, nPe geometry), partner local coordinates (nPe, dim) and the elements this rank owns (Ne,)
            nodes = globalNodes[groupElem.connect].astype(np.int64)
            xi = partner.Get_Local_Coords()
            elementOwners = groupElem._elementOwners
            if elementOwners is None:
                elementOwners = np.full(groupElem.Ne, rank, dtype=np.int64)

            # 2. the partner connect (Ne, nPe) in global ids: the geometry node where a partner node sits on one (vertices, QUAD8 mid nodes), -1 elsewhere until step 5
            connect = np.full((groupElem.Ne, partner.nPe), -1, dtype=np.int64)
            # (nPe, nPe geometry): True where partner node j sits on geometry node i
            atNode = np.abs(xi[:, None] - groupElem.Get_Local_Coords()).max(2) < 1e-12
            j, i = np.nonzero(atNode)
            connect[:, j] = nodes[:, i]
            dict_connect[groupElem] = (partner.elemType, connect)

            # 3. for the partner nodes off the vertices: integer weights, the same for every element
            # partner columns off the vertices (nOff,) and the linear vertex functions there (nOff, Nvertex)
            offVertex = np.arange(partner.Nvertex, partner.nPe)
            N = linear._Eval_Functions(linear._N(), xi[offVertex])[:, 0]
            weights = np.rint(N * scale).astype(np.int64)
            assert np.allclose(N * scale, weights), "Partner nodes not equispaced."
            # 4. one row per (element, node), its (vertex, weight) pairs packed one integer each and sorted, grouped by support size (2 edge, 3 TRI face, 4 QUAD face or TETRA cell, ...) since rows must have equal length; weights counted down, so that ids grow away from the lower vertex
            # support size of each node off the vertices (nOff,)
            sizes = np.count_nonzero(weights, axis=1)
            for size in np.unique(sizes):
                # its nodes, as positions in offVertex (nCol,), their element vertices (nCol, size) and global vertices (Ne, nCol, size)
                columns = np.flatnonzero(sizes == size)
                support = np.nonzero(weights[columns])[1].reshape(columns.size, size)
                vertices = nodes[:, support]
                # vertex * (scale + 1) + scale - weight (Ne, nCol, size), then one row per (element, node)
                rows = vertices * (scale + 1) + scale
                rows -= np.take_along_axis(weights[columns], support, 1)
                rows = np.sort(rows, axis=2).reshape(-1, size)
                # a cell node is owned by its element's owner, any other (added or a QUAD8 mid node) by the lowest owner of the support vertices, which holds every element containing the node, as a ghost at least (Ne, nCol)
                if groupElem.dim == mesh.dim and size == partner.Nvertex:
                    owners = np.repeat(elementOwners[:, None], columns.size, axis=1)
                else:
                    owners = owner[groupElem.connect[:, support]].min(axis=2)
                bySize.setdefault(size, []).append(
                    (connect, offVertex[columns], rows, owners)
                )

        # 5. the global ids, one support size at a time over all groups and ranks: equal rows are one node, the geometry node holding it or else Nn + k in the serial row order
        NnSpace = NnGlobal
        # the support sizes of every rank, so that all run the same collectives
        sizes = sorted(set().union(*Allgather(set(bySize), comm)))
        for size in sizes:
            items = bySize.get(size, [])
            table = np.vstack(
                [np.empty((0, size), np.int64)] + [rows for _, _, rows, _ in items]
            )
            # the geometry node each row's connect entry already holds, -1 if none (nRows,)
            held = np.concatenate(
                [np.empty(0, np.int64)]
                + [c[:, columns].ravel() for c, columns, _, _ in items]
            )
            ids, added = _FunctionSpace.__Number_rows(table, held, NnSpace, bound, comm)
            NnSpace += added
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
            globalNodes,
        )
        spaceNodes = np.concatenate([globalNodes, others])
        for connect in connects:
            connect[:] = _FunctionSpace.__Get_local(spaceNodes, connect)
        Ncoords = spaceNodes.size
        # the owner of each (Ncoords,): the mesh nodes by their owner, then the nodes of step 4
        spaceOwner = np.full(Ncoords, -1, dtype=np.int64)
        spaceOwner[:Nn] = owner
        for items in bySize.values():
            for connect, columns, _, owners in items:
                spaceOwner[connect[:, columns]] = owners
        # 7. the partner groups, or the group itself when it already is its partner; their coordinates are set by `_Update_coord`
        for groupElem, (elemType, connect) in dict_connect.items():
            if elemType == groupElem.elemType:
                partners[groupElem] = groupElem
            else:
                partners[groupElem] = GroupElemFactory.Create(
                    elemType, connect, np.zeros((Ncoords, 3))
                )
        if all(partner is groupElem for groupElem, partner in partners.items()):
            return None
        # the new partners share the space's node partition and take their group's elements
        if first._nodeOwners is not None:
            for groupElem, spaceGroup in partners.items():
                if spaceGroup is groupElem:
                    continue
                spaceGroup._Set_partition(
                    groupElem._globalElements,
                    groupElem._elementOwners,
                    spaceNodes,
                    spaceOwner,
                    rank,
                )
                spaceGroup.isPartitioned = groupElem.isPartitioned
        space = _FunctionSpace(_FunctionSpace.__Get_dofNodes(partners, Nn), partners)
        space._Update_coord()
        space._Update_tags()
        return space

    @staticmethod
    def __Get_dofNodes(
        partners: dict["_GroupElem", "_GroupElem"], Nn: int
    ) -> _types.IntArray:
        """The nodes carrying a DOF: all but the mesh nodes no partner reaches (TETRA10, 1 → the mid nodes)."""
        Ncoords = max(group.Nn for group in partners.values())
        reached = np.unique(np.concatenate([g.nodes for g in partners.values()]))
        return np.concatenate([reached[reached < Nn], np.arange(Nn, Ncoords)])

    @staticmethod
    def _Get_partition(groupElem: "_GroupElem") -> dict:
        """Partition of ``groupElem`` as `_Set_partition` takes it, never `isPartitioned`: a loaded group is detached."""
        return {
            "globalElements": (
                None if groupElem._elementOwners is None else groupElem._globalElements
            ),
            "elementOwners": groupElem._elementOwners,
            "globalNodes": groupElem._globalNodes,
            "nodeOwners": groupElem._nodeOwners,
            "rank": groupElem.rank,
        }

    def _Get_data(self) -> tuple[int, dict[ElemType, tuple | None]]:
        """What `_From_data` needs to restore the space: ``Ncoords``, and per mesh group's elemType its partner's (elemType, connect, partition, node tags, element tags), None when the group is its own partner."""
        return self.Ncoords, {
            groupElem.elemType: (
                None
                if partner is groupElem
                else (
                    partner.elemType,
                    partner.connect,
                    _FunctionSpace._Get_partition(partner),
                    partner._dict_nodes_tags,
                    partner._dict_elements_tags,
                )
            )
            for groupElem, partner in self.__dict_groupElem.items()
        }

    @staticmethod
    def _From_data(
        mesh: "Mesh", data: tuple[int, dict[ElemType, tuple | None]]
    ) -> "_FunctionSpace":
        """Space of ``mesh`` restored from `_Get_data`, numbered as it was saved (the serial ids at any rank count); not collective, the mesh may be a rank's piece loaded detached."""
        # local: `_group_elem` imports this module at its top
        from ._group_elem import GroupElemFactory

        Ncoords, dict_data = data
        partners: dict["_GroupElem", "_GroupElem"] = {}
        for elemType, groupElem in mesh.dict_groupElem.items():
            partnerData = dict_data[elemType]
            if partnerData is None:
                partners[groupElem] = groupElem
                continue
            partnerType, connect, partition, nodesTags, elementsTags = partnerData
            partner = GroupElemFactory.Create(
                partnerType, connect, np.zeros((Ncoords, 3))
            )
            partner._Set_partition(**partition)
            for tag, nodes in nodesTags.items():
                partner.Set_Tag(nodes, tag, elementsTags.get(tag))
            partners[groupElem] = partner
        dofNodes = _FunctionSpace.__Get_dofNodes(partners, mesh.Nn)
        space = _FunctionSpace(dofNodes, partners)
        space._Update_coord()
        return space

    @staticmethod
    def __Number_rows(
        rows: _types.IntArray,
        held: _types.IntArray,
        start: int,
        bound: int,
        comm,
    ) -> tuple[_types.IntArray, int]:
        """Id of each row (nRows, size), equal rows over the ranks being one node: the geometry node holding it on any rank (`held`, -1 if none), else `start + k` in the rows' order over the ranks, the serial ids at any rank count; and how many ids were added. Rows sorted on a rank bucketed by their first column, below `bound`, so that the duplicates of a node meet."""
        unique, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        heldUnique = np.full(unique.shape[0], -1, dtype=np.int64)
        np.maximum.at(heldUnique, inverse, held)
        if comm is None:
            return _FunctionSpace.__Number_bucket(unique, heldUnique, start)[
                inverse
            ], int(np.count_nonzero(heldUnique < 0))

        size = comm.Get_size()
        bucket = unique[:, 0] * size // bound
        order = np.argsort(bucket, kind="stable")
        splits = np.cumsum(np.bincount(bucket, minlength=size))[:-1]
        received = comm.alltoall(np.split(unique[order], splits))
        receivedHeld = comm.alltoall(np.split(heldUnique[order], splits))
        mine = np.vstack([np.empty((0, rows.shape[1]), np.int64), *received])
        mineHeld = np.concatenate([np.empty(0, np.int64), *receivedHeld])
        # this bucket's rows, deduplicated over the ranks; held by any rank
        bucketRows, bucketInverse = np.unique(mine, axis=0, return_inverse=True)
        bucketInverse = bucketInverse.ravel()
        bucketHeld = np.full(bucketRows.shape[0], -1, dtype=np.int64)
        np.maximum.at(bucketHeld, bucketInverse, mineHeld)
        # buckets in rank order are in row order: the lower buckets' added ids first
        added = int(np.count_nonzero(bucketHeld < 0))
        offset = comm.exscan(added) or 0
        ids = _FunctionSpace.__Number_bucket(bucketRows, bucketHeld, start + offset)
        sent = np.cumsum([array.shape[0] for array in received])[:-1]
        back = comm.alltoall(np.split(ids[bucketInverse], sent))
        idsUnique = np.empty(unique.shape[0], dtype=np.int64)
        idsUnique[order] = np.concatenate([np.empty(0, np.int64), *back])
        return idsUnique[inverse], comm.allreduce(added)

    @staticmethod
    def __Number_bucket(
        rows: _types.IntArray, held: _types.IntArray, start: int
    ) -> _types.IntArray:
        """Id of each distinct sorted row: its held geometry node, else `start + k` in row order."""
        ids = held.copy()
        isAdded = held < 0
        ids[isAdded] = start + np.arange(np.count_nonzero(isAdded))
        return ids

    @staticmethod
    def _Get_dofs(
        nodes: _types.IntArray,
        dof_n: int,
        components: list[int] | None = None,
    ) -> _types.IntArray:
        """DOFs ``node * dof_n + d`` of each node, side by side (d = index in `Get_unknowns()`, x = 0, y = 1): nodes [7, 9] at dof_n = 2 give [14, 15, 18, 19]; a (Ne, nPe) connect gives (Ne, nPe*len(components))."""
        nodes = np.asarray(nodes, dtype=np.int64)
        d = np.arange(dof_n) if components is None else np.asarray(components)
        dofs = nodes[..., None] * dof_n + d.astype(np.int64)
        # explicit width: an empty (0, nPe) connect must keep its columns
        return dofs.reshape(*nodes.shape[:-1], nodes.shape[-1] * d.size)

    @staticmethod
    def _Get_rows_e(
        assembly_e: _types.IntArray, ncols: int | None = None
    ) -> _types.IntArray:
        """Row of each local matrix entry from the row DOFs (Ne, nrows), `ncols` columns wide (square by default)."""
        Ne, nrows = assembly_e.shape
        ncols = nrows if ncols is None else ncols
        return np.repeat(assembly_e, ncols).reshape((Ne, nrows * ncols))

    @staticmethod
    def _Get_columns_e(
        assembly_e: _types.IntArray, nrows: int | None = None
    ) -> _types.IntArray:
        """Column of each local matrix entry from the column DOFs (Ne, ncols), `nrows` rows tall (square by default)."""
        Ne, ncols = assembly_e.shape
        nrows = ncols if nrows is None else nrows
        return np.repeat(assembly_e, nrows, axis=0).reshape((Ne, nrows * ncols))
