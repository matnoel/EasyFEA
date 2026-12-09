(howto-postprocess)=

# Post-process simulation results

**Post-processing** tools visualize and export simulation results. The viewers live in
{py:mod}`easyfea.viz`: {py:mod}`~easyfea.viz.matplotlib` for static matplotlib figures
and {py:mod}`~easyfea.viz.pyvista` for interactive 3D views. Exports live in
{py:mod}`easyfea.io`: {py:mod}`~easyfea.io.paraview` / {py:mod}`~easyfea.io.vizir` /
{py:mod}`~easyfea.io.gltf` / {py:mod}`~easyfea.io.usd` / {py:mod}`~easyfea.io.gmsh`.

```{eval-rst}
.. autosummary::
    ~easyfea.viz.matplotlib
    ~easyfea.viz.pyvista
    ~easyfea.io.paraview
    ~easyfea.io.vizir
    ~easyfea.io.usd
    ~easyfea.io.gltf
    ~easyfea.io.gmsh
```

______________________________________________________________________

## Query available results

Each simulation exposes the list of computable result fields via
{py:meth}`~easyfea.simulations._Simu.get_results_available`:

```python
print(simu.get_results_available())
# e.g. ['ux', 'uy', 'uz', 'displacement_norm', 'Exx', 'Eyy', 'Sxx', 'Syy', 'Svm', ...]
```

In 2D, strains and stresses are 6-component states: `Szz`, `Ezz`, `Svm`, `Evm` and the
whole tensors (`xx, yy, zz, yz, xz, xy`) include the out-of-plane part. Where the model
leaves zz undefined (a 2D-only stiffness under plane strain, some phase-field splits),
zz, vm and the whole tensor are not offered.

A scalar or vector field can then be retrieved as a NumPy array via
{py:meth}`~easyfea.simulations._Simu.result`:

```python
uy  = simu.get_result("uy")                        # nodal values, shape (nn,)
svm = simu.get_result("Svm", at_nodes=False)     # element values, shape (ne,)
uy0 = simu.get_result("uy", iter=0)                # saved iteration 0, simu left as it is
```

______________________________________________________________________

## Plot with matplotlib (`viz.matplotlib`)

{py:mod}`~easyfea.viz.matplotlib` uses matplotlib and is the primary tool for 2D and 3D
result visualization.

### Plot a scalar field

{py:func}`~easyfea.viz.matplotlib.plot` plots any result field on the mesh:

```python
from easyfea import viz

viz.matplotlib.plot(simu, "uy")
viz.matplotlib.plot(simu, "Svm", plot_mesh=True, num_colors=11)
```

`viz.matplotlib` and `viz.pyvista` share their function names and options, so a call
switches viewer by changing the module. The shared options:

| Group      | Options                                                                                         |
| ---------- | ----------------------------------------------------------------------------------------------- |
| Object     | `deform_factor` (`0` = undeformed)                                                              |
| Field      | `result`, `coef` (e.g. unit conversion), `at_nodes` (`False` for element-constant)              |
| Colorbar   | `cmap`, `num_colors`, `clim=(min, max)`, `colorbar_title`, `plot_colorbar`, `vertical_colorbar` |
| Style      | `color`, `edgecolor`, `linewidth`, `alpha`, `plot_mesh`, `plot_nodes`, `node_size`              |
| Annotation | `title`, `label`, `show_id`, `show_grid`, `plot_legend`, `bounds=(xmin, xmax, ..., zmax)`       |

The view covers everything drawn in the figure; `bounds` fixes it instead. Draw into an
existing figure with `ax=` (`viz.matplotlib`) or `plotter=` (`viz.pyvista`). Other
keywords go to the backend's draw call, except its own spelling of a shared option
(`lw`, `line_width`, ...), which raises `ValueError`. `viz.matplotlib.plot` also saves
the figure with `folder` / `filename`.

### Plot the mesh

{py:func}`~easyfea.viz.matplotlib.plot_mesh` plots the mesh:

```python
viz.matplotlib.plot_mesh(simu)                   # current state
viz.matplotlib.plot_mesh(simu, deform_factor=10)  # amplified deformation
viz.matplotlib.plot_mesh(mesh)                   # mesh object directly
```

### Plot boundary conditions

{py:func}`~easyfea.viz.matplotlib.plot_boundary_conditions` visualizes the applied loads
and constraints:

```python
viz.matplotlib.plot_boundary_conditions(simu)
```

### Plot tags

{py:func}`~easyfea.viz.matplotlib.plot_tags` shows the physical groups and tags defined
on the mesh:

```python
viz.matplotlib.plot_tags(mesh)
```

### Plot energy and iteration history

```python
viz.matplotlib.plot_energy(simu, folder=folder_save)
viz.matplotlib.plot_iter_summary(simu, folder=folder_save)
```

### Save a figure

{py:func}`~easyfea.viz.matplotlib.save_fig` saves the current matplotlib figure to disk:

```python
viz.matplotlib.save_fig(folder_save, "my_figure")
```

### Create an animation

{py:func}`~easyfea.viz.matplotlib.create_movie_simu` generates an animation directly
from a named result field:

```python
viz.matplotlib.create_movie_simu(simu, "uy", folder=folder_save, filename="animation.gif")
```

For custom frame content, use {py:func}`~easyfea.viz.matplotlib.create_movie_func` with
a user-defined function. The function receives the matplotlib figure and the frame index
`i`:

```python
import numpy as np

iterations = np.arange(0, simu.num_iterations, max(1, simu.num_iterations // 20))

def func(fig, i):
    fig.clear()
    ax = fig.add_subplot(111)
    simu.set_iter(iterations[i])
    viz.matplotlib.plot(simu, "uy", ax=ax)

viz.matplotlib.create_movie_func(func, iterations.size, folder_save, "animation.gif")
```

______________________________________________________________________

## Interactive 3D visualization (PyVista)

{py:mod}`~easyfea.viz.pyvista` provides interactive 3D rendering powered by
[PyVista](https://pyvista.org).

{py:func}`~easyfea.viz.pyvista.plot` renders a result field in an interactive window:

```python
from easyfea import viz

viz.pyvista.plot(simu, "uy")
viz.pyvista.plot(simu, "Svm", plot_mesh=True, clim=(0, 500))
viz.pyvista.plot_mesh(simu)
viz.pyvista.plot_boundary_conditions(simu)
viz.pyvista.plot_tags(simu)
```

### Create an animation

{py:func}`~easyfea.viz.pyvista.create_movie_simu` generates an animation directly from a
named result field:

```python
viz.pyvista.create_movie_simu(simu, "uy", folder=folder_save, filename="animation.gif")
```

For custom frame content, use {py:func}`~easyfea.viz.pyvista.create_movie_func` with a
user-defined function. The function receives the PyVista plotter and the frame index
`i`:

```python
import numpy as np

iterations = np.arange(0, simu.num_iterations, max(1, simu.num_iterations // 20))

def func(plotter, i):
    simu.set_iter(iterations[i])
    viz.pyvista.plot(simu, "damage", plotter=plotter, clim=(0, 1))

viz.pyvista.create_movie_func(func, iterations.size, folder_save, "damage.gif")
```

______________________________________________________________________

## Export to ParaView

{py:func}`~easyfea.io.paraview.save_simu` generates a `.pvd` timeline and `.vtu` files
that ParaView reads directly:

```python
from easyfea import io

io.paraview.save_simu(simu, folder_save, num_samples=200)
```

`num_samples` is the maximum number of iterations exported: EasyFEA selects up to
`num_samples` equally-spaced snapshots from the full iteration history. Open the
resulting `Paraview/simulation.pvd` file in ParaView to browse the timeline.

See {ref}`howto-mpi` for parallel ParaView export across MPI ranks.

______________________________________________________________________

## Export to Vizir

{py:func}`~easyfea.io.vizir.save_simu` exports results to the
[Vizir](https://pyamg.saclay.inria.fr/vizir4.html) format, a high-order FEM
visualization tool developed by INRIA:

```python
from easyfea import io

command = io.vizir.save_simu(simu, folder_save, results=["uy", "Svm"], types=[1, 1])
print(command)  # prints the vizir command to run for visualization
```

______________________________________________________________________

## Export to glTF (web / interactive gallery)

{py:func}`~easyfea.io.gltf.save_simu` exports results as a
[glTF](https://www.khronos.org/gltf/) file for use in web-based 3D viewers. This is the
format used to generate the interactive {doc}`../gallery/index` — each model displayed
there was exported with this function.

```python
from easyfea import io

io.gltf.save_simu(simu, folder_save, results=["uy", "Svm"])
```

To export a mesh without simulation results, use {py:func}`~easyfea.io.gltf.save_mesh`.
It also accepts optional displacement matrices and nodal value arrays for custom
animations:

```python
io.gltf.save_mesh(mesh, folder_save)
```

______________________________________________________________________

## Export to USD (Pixar Universal Scene Description)

{py:func}`~easyfea.io.usd.save_simu` exports to the [USD](https://openusd.org) format,
compatible with Omniverse, USD Composer, and other DCC tools:

```python
from easyfea import io

io.usd.save_simu(simu, folder_save, results=["uy", "Svm"])
```

______________________________________________________________________

## Save and reload a simulation

A completed simulation (including all iteration history) can be saved to disk and
reloaded later without re-running via {py:meth}`~easyfea.simulations._Simu.save` and
{py:func}`~easyfea.simulations.load_simu`:

```python
from easyfea import simulations

# Save
simu.save(folder_save)

# Reload
simu = simulations.load_simu(folder_save)
```

Iteration results are stored in `Results/results{N}.pickle` files when `simu.folder` is
set, each with the mesh it was solved on in `Meshes/`. Only primary unknowns are stored
(e.g. displacement, damage); derived quantities are recomputed on demand.
