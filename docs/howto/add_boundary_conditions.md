(howto-boundary-conditions)=

# Apply boundary conditions

**Boundary conditions** prescribe loads and constraints on the degrees of freedom of a
{py:class}`~easyfea.simulations._Simu`. They are applied to **node sets** via `add_*`
methods on the simulation object and are accessible in the {py:mod}`easyfea.simulations`
namespace. Node sets come from coordinate conditions or from mesh tags — see
{ref}`howto-import-mesh-tags` for the tag-based approach.

______________________________________________________________________

## Query available unknowns

Each simulation exposes the DOF names it solves for via
{py:meth}`~easyfea.simulations._Simu.get_unknowns`:

| Simulation      | Unknowns                                                 |
| --------------- | -------------------------------------------------------- |
| Elastic 2D      | `['x', 'y']`                                             |
| Elastic 3D      | `['x', 'y', 'z']`                                        |
| Hyperelastic 2D | `['x', 'y']`                                             |
| Thermal         | `['t']`                                                  |
| Beam (planar)   | `['x', 'y', 'rz']`                                       |
| PhaseField      | `['x', 'y']` for elastic sub-problem, `['d']` for damage |

Pass these strings as the `unknowns` argument to every `add_*` method. You can also pass
a **subset** — for example, fix only `["x"]` to constrain horizontal motion while
leaving the vertical DOF free.

______________________________________________________________________

## Summary of BC methods

| Method                                                  | Physical meaning                | Integration             |
| ------------------------------------------------------- | ------------------------------- | ----------------------- |
| {py:meth}`~easyfea.simulations._Simu.add_dirichlet`     | Prescribed DOF value            | —                       |
| {py:meth}`~easyfea.simulations._Simu.add_neumann`       | Concentrated nodal force / flux | Point                   |
| {py:meth}`~easyfea.simulations._Simu.add_line_load`     | Force per unit length           | Along a line            |
| {py:meth}`~easyfea.simulations._Simu.add_surface_load`  | Force per unit area             | Over a surface          |
| {py:meth}`~easyfea.simulations._Simu.add_volume_load`   | Body force per unit volume      | Over a volume           |
| {py:meth}`~easyfea.simulations._Simu.add_pressure_load` | Normal pressure                 | Along a line or surface |

______________________________________________________________________

## Dirichlet conditions with {py:meth}`~easyfea.simulations._Simu.add_dirichlet`

Prescribes the value of one or more DOFs on a set of nodes.

On a non-isoparametric space (P2 on TETRA4: a quadratic field on a linear mesh), select
with `problem_type=`: `mesh.get_nodes_conditions(func, problem_type=U)`. Without it the
selection holds the geometry's nodes only, and the nodes the space adds stay free. See
{ref}`howto-function-spaces`.

On a plate, the left side clamped and the right side moved along y. The figures of this
page draw the conditions with
{py:func}`~easyfea.viz.matplotlib.plot_boundary_conditions`: a non-zero value is an
arrow scaled by the largest value, outside the material: it starts on its node when it
points out of the material, and ends there otherwise. A zero value is a marker:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType, models, simulations
    from easyfea.geoms import Circle, Domain, Point

    L, H = 2.0, 1.0
    domain = Domain((0, 0), (L, H), mesh_size=0.25)
    mesh = domain.mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.elastic.Isotropic(2)
    simu = simulations.Elastic(mesh, material)

    nodes_left = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    nodes_right = mesh.get_nodes_conditions(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_right, [0.1], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_dirichlet")
```

A scalar unknown has no direction, so it stays a marker whatever its value, here 100 °C
on the top of a thermal simulation:

```{eval-rst}
.. jupyter-execute::

    nodes_top = mesh.get_nodes_conditions(lambda x, y, z: y == H)
    simu_thermal = simulations.Thermal(mesh, models.Thermal(k=1.0, c=1.0))
    simu_thermal.add_dirichlet(nodes_top, [100.0], ["t"])
    viz.matplotlib.plot_boundary_conditions(simu_thermal, title="temperature")
```

______________________________________________________________________

## Concentrated force with {py:meth}`~easyfea.simulations._Simu.add_neumann`

Applies a concentrated force (or flux) directly on the selected nodes. No integration is
performed — the value is added as-is to the right-hand side. Useful for point loads on
beams or reactions at a single node.

On the plate's top right corner:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    nodes_corner = mesh.get_nodes_point((L, H))
    simu.add_neumann(nodes_corner, [-500], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_neumann")
```

______________________________________________________________________

## Distributed loads

On a non-isoparametric space, these integrate on the field's elements, with or without
`problem_type=` on the selection. The selection must hold whole edges or faces: one with
no complete element raises.

### Line load with {py:meth}`~easyfea.simulations._Simu.add_line_load`

Force per unit **length** integrated along the selected boundary edges. Used in 2D for
loads applied along a line, or in 3D for edge loads. Here −1000 N/m downward along the
top edge:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    simu.add_line_load(nodes_top, [-1000], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_line_load")
```

### Surface load with {py:meth}`~easyfea.simulations._Simu.add_surface_load`

Force per unit **area** integrated over the selected boundary faces. Typical for
pressure loads in 3D, or traction/pressure in 2D (force per unit area × thickness). Here
−800 Pa along x on the right side:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    simu.add_surface_load(nodes_right, [-800], ["x"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_surface_load")
```

### Volume load with {py:meth}`~easyfea.simulations._Simu.add_volume_load`

Body force per unit **volume** integrated over the selected elements. Typical use is
gravity, here in −y with ρ = 7800 kg/m³. A condition on every node is drawn once, at the
center of the mesh:

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    simu.add_volume_load(mesh.nodes, [-7800 * 9.81], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="add_volume_load")
```

### Pressure load with {py:meth}`~easyfea.simulations._Simu.add_pressure_load`

Applies a **normal** pressure of given magnitude on a boundary surface. Its sign follows
the orientation of the boundary, not the material: a positive magnitude pushes into the
material on some boundaries and pulls on others, and it can differ between 2D and 3D.
Check the direction with `plot_boundary_conditions`, and flip the sign if needed.

On a hole in the plate, where a negative magnitude pushes into the material:

```{eval-rst}
.. jupyter-execute::

    hole = Circle(Point(L / 2, H / 2), H / 2, mesh_size=0.1)
    mesh_hole = domain.mesh_2d([hole], ElemType.TRI3)
    simu_hole = simulations.Elastic(mesh_hole, material)
    nodes_hole = mesh_hole.get_nodes_circle(hole)
    simu_hole.add_pressure_load(nodes_hole, magnitude=-1e6)
    viz.matplotlib.plot_boundary_conditions(simu_hole, title="add_pressure_load")
```

______________________________________________________________________

## Spatially varying values

All `values` arguments accept:

- a **float** — uniform value applied to all selected nodes,
- a **NumPy array** of length `nn` — one value per node,
- a **lambda function** `lambda x, y, z: ...` — evaluated at node (or integration-point)
  coordinates.

Functions always receive three arguments `x, y, z` regardless of the problem dimension.

An array needs one value per selected node, or it raises. A function has no such
constraint, whichever nodes the selection holds.

```{eval-rst}
.. jupyter-execute::

    simu.reset_bc()
    simu.add_line_load(nodes_top, [lambda x, y, z: -500 * (1 + x / L)], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="a function")

    simu.reset_bc()
    simu.add_dirichlet(nodes_top, [0.1 * mesh.coord[nodes_top, 0]], ["y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="an array")
```

______________________________________________________________________

(howto-check-selection)=

## Visualize applied conditions

{py:func}`~easyfea.viz.matplotlib.plot_boundary_conditions`, or
{py:func}`~easyfea.viz.pyvista.plot_boundary_conditions` for an interactive 3D view,
draw every selected node, those a space adds included, so they show a node picked by
mistake. Only a condition on every node is drawn once, at the center. On a strip one
element thick with P2 on TRI3, selecting the top and the bottom in one call also takes
the mid-edge nodes of the end sides, whose two vertices are selected (see
{ref}`howto-function-spaces`). One call per face does not:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType, models, simulations
    from easyfea.geoms import Domain

    U = simulations.Elastic.U
    domain = Domain((0, 0), (3, 1), mesh_size=1.0)
    mesh = domain.mesh_2d([], ElemType.TRI3)._with_function_space(U, 2)
    material = models.elastic.Isotropic(2)

    simu = simulations.Elastic(mesh, material)
    nodes = mesh.get_nodes_conditions(lambda x, y, z: (y == 0) | (y == 1), problem_type=U)
    simu.add_dirichlet(nodes, [0, 0], ["x", "y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="one call", plot_legend=False)

    simu = simulations.Elastic(mesh, material)
    nodes_bottom = mesh.get_nodes_conditions(lambda x, y, z: y == 0, problem_type=U)
    nodes_top = mesh.get_nodes_conditions(lambda x, y, z: y == 1, problem_type=U)
    simu.add_dirichlet(nodes_bottom, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_top, [0, 0], ["x", "y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="two calls", plot_legend=False)
```

______________________________________________________________________

## Reset boundary conditions

Call {py:meth}`~easyfea.simulations._Simu.reset_bc` to clear all previously defined
conditions (e.g., between load steps), as the figures above do.

(howto-import-mesh-tags)=

## Use tags to apply boundary conditions

Tags are named node and element sets attached to the mesh — they correspond to physical
groups defined in the meshing tool (Gmsh, Medit, …). Once a mesh is imported with its
physical groups, tags are the most reliable way to identify boundaries without
hard-coding coordinates.

### Show the available tags

{py:func}`~easyfea.viz.matplotlib.plot_tags` draws the tags of a mesh with their names,
as does {py:func}`~easyfea.viz.pyvista.plot_tags`. A mesh built from a geometry names
its points, lines, surfaces and volumes `P0`, `L0`, `S0`, `V0`, and so on; an imported
mesh keeps the names of its physical groups. By default it names the mesh's two highest
dimensions: surfaces and lines in 2D, volumes and surfaces in 3D. `dim_elems` picks
others, and the lines are always drawn. In 3D everything is see-through.

```{eval-rst}
.. jupyter-execute::

    circle = Circle(Point(L / 2, H / 2), 0.3, mesh_size=0.1, is_filled=True)
    domain = Domain((0, 0), (L, H), mesh_size=0.1)
    mesh = domain.mesh_2d([circle], ElemType.TRI3)

    viz.matplotlib.plot_tags(mesh, title="by default")
    viz.matplotlib.plot_tags(mesh, use_color_cycler=True, title="use_color_cycler=True")
    viz.matplotlib.plot_tags(mesh, dim_elems=[1, 0], title="dim_elems=[1, 0]")
    viz.matplotlib.plot_tags(mesh, show_id=False, title="show_id=False")
```

Both viewers take the same options:

| Option               | Effect                                                                                     |
| -------------------- | ------------------------------------------------------------------------------------------ |
| `dim_elems`          | the dimensions to draw and name, by default the mesh's two highest; lines are always drawn |
| `use_color_cycler`   | one colour per tag and its name on the highest surfaces or volumes drawn                   |
| `show_id`            | writes the names, on by default                                                            |
| `alpha`              | opacity of the surfaces and volumes                                                        |
| `linewidth`          | width of the tagged lines                                                                  |
| `deform_factor`      | draws a simulation's mesh deformed                                                         |
| `bounds`             | fixed view box `(xmin, xmax, ymin, ymax, zmin, zmax)`                                      |
| `title`, `show_grid` | title and grid                                                                             |

`viz.matplotlib` also takes `ax` and `folder`, `viz.pyvista` `plotter`.

Each element group holds the tags of its own dimension:

```{eval-rst}
.. jupyter-execute::

    print(mesh.group_elem.node_tags)
    print(mesh.get_list_group_elem(mesh.dim - 1)[0].node_tags)
```

### Apply boundary conditions from tags

{py:meth}`~easyfea.fem.Mesh.get_nodes_tags` returns the nodes of one or several tags,
which go to any `add_*` method like nodes from a coordinate condition. On a
non-isoparametric space, `problem_type=` returns the field's nodes on them.
{py:meth}`~easyfea.fem.Mesh.get_elements_tags` returns the elements of a tag.

```{eval-rst}
.. jupyter-execute::

    simu = simulations.Elastic(mesh, material)
    nodes_left = mesh.get_nodes_tags("L3")
    nodes_rollers = mesh.get_nodes_tags("L0", "L2")
    nodes_right = mesh.get_nodes_tags("L1")
    simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_rollers, [0], ["y"])
    simu.add_line_load(nodes_right, [1000], ["x"])
    viz.matplotlib.plot_boundary_conditions(simu, title="from tags")
```

### Assign a custom tag

{py:meth}`~easyfea.fem.Mesh.set_tag` names the elements a selection holds, here the
upper half of the left side, and {py:func}`~easyfea.viz.matplotlib.plot_tags` then draws
it:

```{eval-rst}
.. jupyter-execute::

    nodes = mesh.get_nodes_conditions(lambda x, y, z: (x == 0) & (y >= H / 2))
    mesh.set_tag(nodes, "clamped")
    viz.matplotlib.plot_tags(mesh, title="Set_Tag")

    simu.reset_bc()
    nodes_clamped = mesh.get_nodes_tags("clamped")
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
    viz.matplotlib.plot_boundary_conditions(simu, title="clamped")
```
