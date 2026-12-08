# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea import io, simulations

from tests._signatures import assert_spelled_as
from tests.simulations._simus import assert_same_state, live_state, moved_on

SAVERS = [io.gmsh, io.medit, io.ensight, io.usd, io.gltf]
LOADERS = [io.gmsh, io.medit, io.ensight]
SIMU_SAVERS = [io.gmsh, io.paraview, io.vizir, io.usd, io.gltf]


def test_mesh_saver_is_implemented_by_every_saving_format(subtests):
    for module in SAVERS:
        with subtests.test(module=module.__name__):
            assert callable(module.save_mesh)


def test_mesh_loader_is_implemented_by_every_loading_format(subtests):
    for module in LOADERS:
        with subtests.test(module=module.__name__):
            assert callable(module.load_mesh)


def test_simu_saver_is_implemented_by_every_simulation_format(subtests):
    for module in SIMU_SAVERS:
        with subtests.test(module=module.__name__):
            assert callable(module.save_simu)


def test_mesh_saver_save_mesh_is_spelled_alike_by_every_format(subtests):
    for module in SAVERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(io.MeshSaver.save_mesh, module.save_mesh)


def test_mesh_loader_load_mesh_is_spelled_alike_by_every_format(subtests):
    for module in LOADERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(io.MeshLoader.load_mesh, module.load_mesh)


def test_simu_saver_save_simu_is_spelled_alike_by_every_format(subtests):
    for module in SIMU_SAVERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(io.SimuSaver.save_simu, module.save_simu)


def test_simu_saver_save_simu_leaves_the_simulation_where_it_is(
    bar_simu: simulations.Elastic, tmp_path, subtests
):
    simu = moved_on(bar_simu)
    live = live_state(simu)
    for module in SIMU_SAVERS:
        with subtests.test(module=module.__name__):
            options = {"types": [1]} if module is io.vizir else {}
            folder = str(tmp_path / module.__name__)

            module.save_simu(simu, folder, results=["ux"], **options)

            assert_same_state(live_state(simu), live)


def test_simu_saver_rank0_only_needs_the_gathered_simulation(
    bar_simu, monkeypatch, subtests, tmp_path
):
    """Rank 0 alone reading a partitioned simulation's results would hang on their collectives."""
    monkeypatch.setattr(type(bar_simu), "is_gathered", property(lambda self: False))
    for module, kwargs in (
        (io.gltf, {}),
        (io.usd, {}),
        (io.vizir, {"results": ["ux"], "types": [1]}),
    ):
        with subtests.test(module=module.__name__):
            with pytest.raises(ValueError, match="_gather"):
                module.save_simu(bar_simu, str(tmp_path), **kwargs)
