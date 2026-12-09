(begin)=

# Beginner's Guide

You can follow this guide along with this
[video](https://www.youtube.com/watch?v=Jv3PwPDlz90).

______________________________________________________________________

Like any Python script, you should start by importing the core modules from the EasyFEA
package:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType, models, simulations
    from easyfea.geoms import Domain
```

______________________________________________________________________

The most commonly used modules in EasyFEA are:

```{eval-rst}
.. autosummary::
    ~easyfea.viz.matplotlib
    ~easyfea.fem.ElemType
    ~easyfea.models
    ~easyfea.simulations
    ~easyfea.geoms
```

Let's now create a 2D {py:class}`~easyfea.fem._mesh.Mesh` using a simple rectangular
domain:

```{eval-rst}
.. jupyter-execute::

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    L = 120  # mm
    h = 13

    domain = Domain((0, 0), (L, h), h / 3)
    mesh = domain.mesh_2d([], ElemType.QUAD9, is_organised=True)
    viz.matplotlib.plot_mesh(mesh)
```

______________________________________________________________________

Next, define a linear {py:class}`~easyfea.models.elastic.Isotropic` material and set up
the {py:class}`~easyfea.simulations.Elastic` simulation:

```{eval-rst}
.. jupyter-execute::

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    E = 210000  # MPa
    v = 0.3
    F = -800  # N

    mat = models.elastic.Isotropic(2, E, v, plane_stress=True, thickness=h)

    simu = simulations.Elastic(mesh, mat)
```

______________________________________________________________________

Once the simulation has been set up, defining boundary conditions, solving the problem,
and visualizing the results is straightforward.

```{eval-rst}
.. jupyter-execute::
    
    nodes_x0 = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_conditions(lambda x, y, z: x == L)

    simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
    simu.add_surface_load(nodes_xl, [F / h / h], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    viz.matplotlib.plot_mesh(simu, deform_factor=10)
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "uy", plot_mesh=True)
    viz.matplotlib.plot(simu, "Svm", plot_mesh=True, num_colors=11)
```

______________________________________________________________________

This script is available in the {doc}`HelloWorld example <examples/HelloWorld>`.

______________________________________________________________________

## Next steps

| I want to …                              | Guide                            |
| ---------------------------------------- | -------------------------------- |
| Describe a geometry                      | {ref}`howto-geom`                |
| Create a mesh from scratch               | {ref}`howto-mesh`                |
| Choose a material model                  | {ref}`howto-models`              |
| Apply loads and constraints              | {ref}`howto-boundary-conditions` |
| Import an external mesh file             | {ref}`howto-import-mesh`         |
| Visualize and export results             | {ref}`howto-postprocess`         |
| Understand what happens inside `Solve()` | {ref}`howto-pipeline`            |

For the full list of available simulations and API details, see the
{doc}`examples <examples/index>` and {doc}`API reference <api/index>`.
