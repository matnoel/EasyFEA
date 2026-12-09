# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`DofLayout` puts the dofs of the problem types end to end and tells which rank owns each."""

import numpy as np

from easyfea import models, simulations

from .._fields import unit_square
from .._simus import he_at1_model
from easyfea.simulations.problem._dof_layout import DofLayout, _field_size

U = simulations.PhaseField.U
D = simulations.PhaseField.D


def phasefield() -> simulations.PhaseField:
    return simulations.PhaseField(unit_square(), he_at1_model())


def test_dof_layout_field_size_is_nodes_times_dofs_per_node():
    simu = phasefield()

    assert _field_size(simu, U) == 2 * simu.mesh.num_nodes
    assert _field_size(simu, D) == simu.mesh.num_nodes


def test_dof_layout_slices_follow_each_other_end_to_end():
    simu = phasefield()
    layout = DofLayout(simu, (U, D))
    Nn = simu.mesh.num_nodes

    assert layout.slices == {U: slice(0, 2 * Nn), D: slice(2 * Nn, 3 * Nn)}
    assert layout.num_dofs == 3 * Nn
    assert layout.blocks[D][2] == 2 * Nn


def test_dof_layout_get_dofs_shifts_a_field_to_its_offset():
    simu = phasefield()
    layout = DofLayout(simu, (U, D))
    group = simu.mesh.group_elem

    dofs_d = layout.get_dofs(D, group)

    alone = DofLayout(simu, (D,)).get_dofs(D, group)
    assert np.array_equal(dofs_d, alone + 2 * simu.mesh.num_nodes)
    assert np.array_equal(
        layout.get_dofs(U, group), DofLayout(simu, (U,)).get_dofs(U, group)
    )


def test_dof_layout_concatenate_puts_the_fields_end_to_end():
    simu = phasefield()
    layout = DofLayout(simu, (U, D))
    Nn = simu.mesh.num_nodes

    x = layout.concatenate(lambda pt: np.full(_field_size(simu, pt), float(pt == D)))

    assert np.array_equal(x, np.r_[np.zeros(2 * Nn), np.ones(Nn)])


def test_dof_layout_concatenate_of_one_field_is_what_get_returns():
    simu = phasefield()
    values = np.arange(float(simu.mesh.num_nodes))

    assert DofLayout(simu, (D,)).concatenate(lambda pt: values) is values


def test_dof_layout_concatenate_dofs_shifts_ids_to_the_offset():
    simu = phasefield()
    layout = DofLayout(simu, (U, D))

    dofs = layout.concatenate_dofs(lambda pt: np.array([0, 1]))

    assert dofs.tolist() == [0, 1, 2 * simu.mesh.num_nodes, 2 * simu.mesh.num_nodes + 1]


def test_dof_layout_owners_are_none_when_never_partitioned():
    owners, rank = DofLayout(phasefield(), (U, D)).get_owners()

    assert owners is None
    assert rank == 0


def test_dof_layout_owned_mask_holds_every_dof_when_never_partitioned():
    layout = DofLayout(phasefield(), (U, D))

    assert layout.get_owned_mask().all()


def test_dof_layout_global_ids_are_unique_over_the_fields():
    layout = DofLayout(phasefield(), (U, D))

    ids = layout.get_global_ids()

    assert ids.size == layout.num_dofs
    assert np.unique(ids).size == layout.num_dofs


def test_dof_layout_of_one_field_covers_its_dofs():
    simu = simulations.Elastic(unit_square(), models.elastic.Isotropic(2))
    layout = DofLayout(simu, (simu.problem_type,))

    assert layout.num_dofs == 2 * simu.mesh.num_nodes
