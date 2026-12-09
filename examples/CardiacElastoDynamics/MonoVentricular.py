# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
MonoVentricular
===============

Passive + active hyperelastic simulation of an ellipsoidal left-ventricle model.

Combines a ``Holzapfel-Ogden`` orthotropic law (fiber + sheet directions), an ``active stress`` along the fiber direction, and a ``following pressure`` on the endocardial surface. Time integration uses the midpoint hyperbolic scheme.

Reproduces *Benchmark 1: monoventricular mechanics* (§3) of the cardiac elastodynamics benchmark published in Comput. Methods Appl. Mech. Engrg.: https://www.sciencedirect.com/science/article/pii/S0045782524007394

The ``mesh.msh`` / ``fiber.vtu`` / ``sheet.vtu`` files read for ``fiber_source="vtu"`` are generated beforehand with the `cardiac_benchmark_toolkit <https://github.com/Reidmen/cardiac_benchmark_toolkit>`_ — see the module docstring of ``utils.py`` for the exact procedure. (``fiber_source="analytic"`` builds the fibers/sheets directly in EasyFEA and needs no external data.)

With ``use_coarse_config=False`` this becomes a large 3D, non-linear, transient problem for which the default direct solver is slow. In that case it is recommended to run it either in parallel with MPI and PETSc (e.g. ``mpiexec -n <N> python MonoVentricular.py`` with a PETSc-backed solver), or, on a single process, with the ``pypardiso`` solver — both markedly cut the solve time. The default ``use_coarse_config=True`` is light enough to run as-is.
"""

from enum import Enum

import numpy as np

from easyfea import terminal, viz, paths, MatrixType, simulations

from utils import (
    RESULTS_DIR,
    DATA_DIR,
    get_config_ellipsoid,
    get_material,
    MonoVentricle,
    get_stresses,
    get_pressures,
)


class Config(str, Enum):
    step_0a = "step0A"  # active_stress
    step_0b = "step0B"  # pressure
    step1 = "step1"  # active_stress + pressure


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Config
    # ----------------------------------------------

    use_coarse_config = True

    mesh_name = "ellipsoid0.03" if use_coarse_config else "ellipsoid0.005"

    config = Config.step1

    fiber_source = "analytic"
    # fiber_source = "vtu"

    matrix_type = MatrixType.RIGI
    # matrix_type = MatrixType.MASS
    # matrix_type = MatrixType.order(5)  # 15 points on TETRA4

    order = 1
    # order = 2  # P2 displacement on the TETRA4 geometry

    get_results_dir = paths.join(RESULTS_DIR, config.name, mesh_name)

    do_simu = True
    plot_graph = False
    plot_particles = True
    save_particles = True
    make_movie = True

    # ----------------------------------------------
    # time-history needed for plotting in both do_simu / load_simu flows

    num_times = 80 if use_coarse_config else 1000

    times = np.linspace(0, 1, num_times + 1)
    dt = times[1] - times[0]

    stresses = get_stresses(times)
    pressures = get_pressures(times)

    get_results_dir += f"_dt{dt}_{fiber_source}_{matrix_type}_P{order}"

    if plot_graph:
        ax = viz.matplotlib.init_axes()
        ax.grid()
        ax.set_xlabel(r"$t$ [s]")
        ax.set_ylabel(r"$\tau(t)$ [Pa]")
        ax.plot(times, stresses)
        name = "active_pressure"
        viz.matplotlib.save_fig(get_results_dir, name)

        ax = viz.matplotlib.init_axes()
        ax.grid()
        ax.set_xlabel(r"$t$ [s]")
        ax.set_ylabel(r"$p(t)$ [Pa]")
        ax.plot(times, pressures)
        name = "pressure"
        viz.matplotlib.save_fig(get_results_dir, name)

    if config is Config.step_0b:
        stresses *= 0
    if config is Config.step_0a:
        pressures *= 0

    if do_simu:
        # ----------------------------------------------
        # Mesh, fibers and sheets
        # ----------------------------------------------

        mesh, fibers_e_q, sheets_e_q = get_config_ellipsoid(
            paths.join(DATA_DIR, mesh_name),
            matrix_type=matrix_type,
            fiber_source=fiber_source,
            order=order,
            plot_mesh=False,
            plot_tags=False,
            plot_fibers=False,
        )

        # ----------------------------------------------
        # Material
        # ----------------------------------------------

        # solid
        a, a_f, a_fs, a_s = 59.0, 18472.0, 216.0, 2481.0

        material = get_material(
            fibers_e_q,
            sheets_e_q,
            a,
            a_f,
            a_fs,
            a_s,
            use_jax=False,
        )

        # ----------------------------------------------
        # Simulation
        # ----------------------------------------------

        simu = MonoVentricle(
            mesh,
            material,
            dt,
            matrix_type=matrix_type,
            folder=get_results_dir,
        )

        for t in times:
            simu.reset_bc()
            simu.pressure = np.interp(t + dt / 2, times, pressures)
            material.active_stress = np.interp(t + dt / 2, times, stresses)
            simu.solve()
            simu.save_iter()

        simu.save(get_results_dir)

    else:
        simu = simulations.load_simu(get_results_dir)

    simu._gather()

    if plot_particles and simu.is_gathered:
        coords = [(0.025, 0.03, 0), (0, 0.03, 0)]
        eval_coords = np.array(coords)

        num_iterations = simu.num_iterations
        values = np.empty((num_iterations, len(coords), 3))
        for i in range(num_iterations):
            simu.set_iter(i)
            values[i] = simu.mesh.evaluate_dofs_values_at_coordinates(
                eval_coords, simu.displacement, simu.problem_type
            )

        times = times[:num_iterations]
        axs = viz.matplotlib.plt.subplots(3, 2, sharex=True)[1]

        for p, (particle, coord) in enumerate(zip(["p0", "p1"], coords)):
            for c, component in enumerate(["x", "y", "z"]):
                ax: viz.matplotlib.plt.Axes = axs[c, p]

                ax.grid()

                if c == 2:
                    ax.set_xlabel("Time [s]")
                if p == 0:
                    ax.set_ylabel(f"Displacement {component}-component [m]")
                if c == 0:
                    ax.set_title(f"Particle {particle}")

                ax.plot(times, values[:, p, c])

        width, height = ax.figure.get_size_inches()
        ax.figure.set_size_inches(width * 1.5, height * 2.5)
        viz.matplotlib.save_fig(get_results_dir, "particles")

    if save_particles and simu.is_gathered:
        # per-iteration deformed volume, on the displacement's own elements (TETRA10 cells for P2)
        deformed = simu.mesh._get_function_space(simu.problem_type).get_mesh()
        coord = deformed.coord
        volumes = np.empty(num_iterations)
        for i in range(num_iterations):
            simu.set_iter(i)
            deformed.coord = coord + simu.displacement.reshape(-1, 3)
            volumes[i] = deformed.volume

        dict_particles = {
            "time": times,
            "displacement": {
                f"p{p}": {
                    "ux": values[:, p, 0],
                    "uy": values[:, p, 1],
                    "uz": values[:, p, 2],
                    "magnitude": np.linalg.norm(values[:, p, :], axis=1),
                }
                for p in range(2)
            },
            "stress": {
                "time": None,
                "p0": {"magnitude": None},
                "p1": {"magnitude": None},
            },
            "volume": volumes,
        }
        simulations.save_pickle(dict_particles, get_results_dir, "particles")

    if make_movie:
        values = [simu.get_result("ux", iter=i) for i in range(simu.num_iterations)]
        clim = (np.min(values), np.max(values))
        viz.pyvista.create_movie_simu(
            simu,
            "ux",
            get_results_dir,
            "ux.gif",
            num_samples=20,
            deform_factor=1.0,
            clim=clim,
            plot_mesh=True,
        )

    viz.matplotlib.plt.show()
