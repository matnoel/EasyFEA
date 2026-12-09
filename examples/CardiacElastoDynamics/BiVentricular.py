# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
BiVentricular
=============

Passive + active hyperelastic simulation of an bi-ventricular model.

Combines a ``Holzapfel-Ogden`` orthotropic law (fiber + sheet directions), an ``active stress`` along the fiber direction, and a ``following pressure`` on the endocardial surface. Time integration uses the midpoint hyperbolic scheme.

Reproduces *Benchmark 2: biventricular mechanics* (§4) of the cardiac elastodynamics benchmark published in Comput. Methods Appl. Mech. Engrg.: https://www.sciencedirect.com/science/article/pii/S0045782524007394

The ``mesh.xdmf`` / ``mesh.h5`` / ``data.vtk`` are available in the `cardiac_benchmark_toolkit <https://github.com/Reidmen/cardiac_benchmark_toolkit>`_.

This script is not run in the Sphinx gallery because it takes too long to complete and would blow up the documentation build — this large 3D, non-linear, transient problem is solver-bound and slow for *both* configurations, the bottleneck being the default direct linear solver. To markedly cut the solve time it is recommended to run either in parallel with MPI and PETSc (e.g. ``mpiexec -n <N> python BiVentricular.py`` with a PETSc-backed solver), or, on a single process, with the ``pypardiso`` solver.
"""

from enum import Enum

import numpy as np


from easyfea import terminal, viz, paths, MatrixType, simulations

from utils import (
    RESULTS_DIR,
    DATA_DIR,
    get_biventricular,
    get_material,
    BiVentricle,
    get_stresses,
    get_pressures,
)


class Config(str, Enum):
    A = "A"
    B = "B"
    C = "C"


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Config
    # ----------------------------------------------

    use_coarse_config = True

    mesh_name = "biventricularCoarse" if use_coarse_config else "biventricularFine"

    config = Config.A

    matrix_type = MatrixType.RIGI
    # matrix_type = MatrixType.MASS

    get_results_dir = paths.join(RESULTS_DIR, config.name, mesh_name)

    do_simu = True
    plot_graph = False
    plot_particles = False
    save_particles = True
    make_movie = True

    # ----------------------------------------------
    # time-history needed for plotting in both do_simu / load_simu flows

    num_times = 80 if use_coarse_config else 1000

    times = np.linspace(0, 1, num_times + 1)
    dt = times[1] - times[0]

    sig_0 = {
        Config.A: 2 * 1e5,
        Config.B: 1 * 1e5,
        Config.C: 2 * 1e5,
    }[config]

    stresses = get_stresses(times, sig_0=sig_0, t_sys=0.163, t_dias=0.5)
    pressures_lv = get_pressures(times, alpha_mid=15, sig_pre=12000)
    pressures_rv = get_pressures(
        times, alpha_pre=1, alpha_mid=10, sig_pre=3000, sig_mid=4000
    )

    get_results_dir += f"_dt{dt}_{matrix_type}"

    if plot_graph:
        ax = viz.matplotlib.init_axes()
        ax.grid()
        ax.set_xlabel(r"$t$ [s]")
        ax.set_ylabel(r"$\tau(t)$ [Pa]")
        ax.plot(times, stresses)
        name = "active_pressure"
        viz.matplotlib.save_fig(get_results_dir, name)

        ax = viz.matplotlib.init_axes()
        ax.set_xlabel(r"$t$ [s]")
        ax.grid()
        ax2 = ax.twinx()
        ax2.grid()

        ax.plot(times, pressures_lv, color="blue")
        ax.tick_params(axis="y", labelcolor="blue")
        ax.set_ylabel(r"Left ventricle $p(t)$ [Pa]", color="blue")
        ax2.plot(times, pressures_rv, color="red")
        ax2.tick_params(axis="y", labelcolor="red")
        ax2.set_ylabel(r"Right ventricle $p(t)$ [Pa]", color="red")
        name = "pressure"
        viz.matplotlib.save_fig(get_results_dir, name)

    if do_simu:
        # ----------------------------------------------
        # Mesh, fibers and sheets
        # ----------------------------------------------

        mesh, fibers_e_q, sheets_e_q = get_biventricular(
            paths.join(DATA_DIR, mesh_name),
            matrix_type=matrix_type,
            plot_mesh=False,
            plot_tags=False,
            plot_fibers=False,
        )

        # ----------------------------------------------
        # Material
        # ----------------------------------------------

        # solid
        a, a_f, a_fs, a_s = {
            Config.A: (177, 55416, 648, 7443),
            Config.B: (295, 92360, 1080, 12405),
            Config.C: (19, 6157, 72, 827),
        }[config]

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

        simu = BiVentricle(
            mesh,
            material,
            dt,
            matrix_type=matrix_type,
            folder=get_results_dir,
        )

        for t in times:
            simu.reset_bc()
            simu.pressure_lv = np.interp(t + dt / 2, times, pressures_lv)
            simu.pressure_rv = np.interp(t + dt / 2, times, pressures_rv)
            material.active_stress = np.interp(t + dt / 2, times, stresses)
            simu.solve()
            simu.save_iter()

        simu.save(get_results_dir)

    else:
        simu = simulations.load_simu(get_results_dir)

    simu._gather()

    num_iterations = simu.num_iterations
    if plot_particles or save_particles and simu.is_gathered:
        coords = [
            (0.025, 0.03, 0),
            (0, 0.03, 0),
            (0.025, 0, 0.072),
        ]
        eval_coords = np.array(coords)

        values = np.empty((num_iterations, len(coords), 3))
        for i in range(num_iterations):
            simu.set_iter(i)
            values[i] = simu.mesh.evaluate_dofs_values_at_coordinates(
                eval_coords, simu.displacement
            )

        times = times[:num_iterations]
        axs = viz.matplotlib.plt.subplots(3, 3, sharex=True)[1]

        for p, (particle, coord) in enumerate(zip(["p0", "p1", "p2"], coords)):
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
        # per-iteration deformed volume
        volumes = np.empty(num_iterations)
        for i in range(num_iterations):
            simu.set_iter(i)
            deformed = simu.mesh.copy()
            deformed.coord += simu.displacement.reshape(-1, 3)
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
                for p in range(3)
            },
            "stress": {
                "time": None,
                "p0": {"magnitude": None},
                "p1": {"magnitude": None},
                "p2": {"magnitude": None},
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
