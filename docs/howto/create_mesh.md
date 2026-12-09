(howto-mesh)=

# Create a mesh

A **mesh** is a discrete representation of the continuous simulation domain / geometry.
Meshes are produced by {py:class}`~easyfea.fem.Mesher` (which wraps
[Gmsh](https://gmsh.info/)) and are accessible in the {py:mod}`easyfea.fem` module.

```{note}
To import an existing mesh file instead of creating one from scratch, see
{ref}`howto-import-mesh`.
```

```{seealso}
- {ref}`FEM` API
```

______________________________________________________________________

## Geometry objects

Mesh generation relies on manipulating the geometric objects listed below, which are
available in the {py:class}`easyfea.geoms` namespace:

| Class                                | Description                                                     |
| ------------------------------------ | --------------------------------------------------------------- |
| {py:class}`~easyfea.geoms.Point`     | Single point; optional fillet radius `r`                        |
| {py:class}`~easyfea.geoms.Line`      | Straight segment between two points                             |
| {py:class}`~easyfea.geoms.Circle`    | Full circle defined by center and diameter                      |
| {py:class}`~easyfea.geoms.CircleArc` | Circular arc (from radius, center, or on-circle point)          |
| {py:class}`~easyfea.geoms.Points`    | Closed polygon / spline from a list of points                   |
| {py:class}`~easyfea.geoms.Contour`   | Closed loop assembled from `Line`, `CircleArc`, and/or `Points` |
| {py:class}`~easyfea.geoms.Domain`    | Axis-aligned rectangle or box defined by two corners            |

`mesh_size` on any geometry object sets the local target element size.

______________________________________________________________________

```{tip}
All examples below use `viz.matplotlib` for inline output.
For interactive 3D visualization, replace `viz.matplotlib.plot_mesh(mesh)` with
`viz.pyvista.plot_mesh(mesh)` — see {ref}`howto-postprocess`.
```

## 2D mesh

{py:meth}`~easyfea.geoms._Geom.create_mesh_2d` meshes the surface of the geometry, with
optional inclusions (holes, filled regions), cracks, and local refinement.

### Simple rectangle

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Domain

    domain = Domain((0, 0), (100, 20), mesh_size=5.0)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)
    viz.matplotlib.plot_mesh(mesh)
    viz.matplotlib.plot_tags(mesh, use_color_cycler=True)
```

{py:func}`~easyfea.viz.matplotlib.plot_tags` names the surface and lines of the mesh,
which can then {ref}`select nodes <howto-import-mesh-tags>`.

### Rectangle with a circular hole

When the geometry is not used as a contour in `Mesh_*` functions `is_filled=False` (the
default) means the geometry defines a hole or boundary only; `is_filled=True` means it
defines a filled region.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Domain, Circle

    domain = Domain((0, 0), (100, 50), mesh_size=5.0)
    hole   = Circle(center=(50, 25), diam=20, mesh_size=1.0)

    mesh = domain.create_mesh_2d([hole], ElemType.TRI6)
    viz.matplotlib.plot_mesh(mesh, title="hole.is_filled=False by default")

    hole.is_filled=True
    mesh = domain.create_mesh_2d([hole], ElemType.TRI6)
    viz.matplotlib.plot_mesh(mesh, title="hole.is_filled=True")
```

### Structured quad mesh

By setting `is_organised=True`, you obtain a structured mesh that requires a
structurable polygon consisting of four or three segments:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Domain

    domain = Domain((0, 0), (100, 20), mesh_size=5.0)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    viz.matplotlib.plot_mesh(mesh)
```

______________________________________________________________________

## 3D mesh by extrusion

{py:meth}`~easyfea.geoms._Geom.create_mesh_extrusion` creates a 3D volume by extruding a
2D surface along a direction vector.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Domain

    domain = Domain((0, 0), (100, 20), mesh_size=5.0)
    mesh = domain.create_mesh_extrusion(
        extrude=(0, 0, 10),   # extrusion direction and length
        layers=[3],            # number of layers along the extrusion
        elem_type=ElemType.HEXA8,
        is_organised=True,
    )
    viz.matplotlib.plot_mesh(mesh)
```

______________________________________________________________________

## 3D mesh by revolution

{py:meth}`~easyfea.geoms._Geom.create_mesh_revolution` sweeps a 2D cross-section around
an axis to create an axisymmetric volume.

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType
    from easyfea.geoms import Domain, Line, Point

    cross_section = Domain((5, 0), (8, 8), mesh_size=2.0)

    mesh = cross_section.create_mesh_revolution(
        [],
        (0, 0),
        (0, 1),
        angle=270,
        layers=[30],    # number of angular divisions
        elem_type=ElemType.PRISM6,
    )
    viz.matplotlib.plot_mesh(mesh)
```

______________________________________________________________________

## Element types

The types of isoparametric geometric elements that can be used to discretize the domain
are available in the {py:class}`~easyfea.fem.ElemType` class.

(howto-function-spaces)=

## Non-isoparametric fields

By default a field uses the mesh's elements: it is isoparametric.
`Mesh._with_function_space` returns a new mesh on which one field uses the complete
Lagrange elements of another order, on the same geometry. "P2 on TRI3" below means a
quadratic field on a linear mesh, "P1 on TRI6" the opposite.

```python
from easyfea import ElemType, models, simulations
from easyfea.geoms import Domain

contour = Domain((0, 0), (1, 1), 0.1)
mesh = contour.create_mesh_2d([], ElemType.TRI3)
# u on TRI6, the geometry on TRI3
mesh_p2 = mesh._with_function_space(simulations.Elastic.U, 2)

material = models.elastic.Isotropic(2, E=210000, v=0.3)
simu = simulations.Elastic(mesh_p2, material)
```

The space belongs to one field. The displacement is one problem type in every
simulation: `simulations.Inelastic.U` is `simulations.Elastic.U`. Other fields have
their own, such as `simulations.Thermal.T`: a space set for `T` leaves the displacement
isoparametric, without an error.

### Select the nodes of a field

On a non-isoparametric space, pass `problem_type=` to the `nodes_*` functions:

```python
U = simulations.Elastic.U
nodes_clamped = mesh_p2.get_nodes_where(lambda x, y, z: x == 0, problem_type=U)
simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
```

Without it they select the geometry's nodes. Under P2 on TRI3 the nodes the space adds
are then left out and, in a Dirichlet condition, stay free. The first such selection
prints a warning. The figures select `x <= 0.5` both ways:

```{eval-rst}
.. jupyter-execute::

    from easyfea import viz, ElemType, simulations
    from easyfea.geoms import Domain

    U = simulations.Elastic.U
    domain = Domain((0, 0), (1, 1), mesh_size=0.25)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)._with_function_space(U, 2)
    mesh_u = mesh._get_function_space(U).get_mesh()

    nodes = mesh.get_nodes_where(lambda x, y, z: x <= 0.5)
    ax = viz.matplotlib.plot_mesh(mesh, alpha=0)
    viz.matplotlib.plot_nodes(mesh_u, nodes, title="without problem_type", ax=ax)

    nodes = mesh.get_nodes_where(lambda x, y, z: x <= 0.5, problem_type=U)
    ax = viz.matplotlib.plot_mesh(mesh, alpha=0)
    viz.matplotlib.plot_nodes(mesh_u, nodes, title="with problem_type", ax=ax)
```

Two things to know about a selection made with `problem_type=`:

- Its ids can go past `mesh.num_nodes`, so `mesh.coord[nodes]` raises `IndexError`. Read
  the coordinates with `mesh._get_function_space(U).coord[nodes]`.
- It can serve another field: a condition skips the nodes that carry none of that
  field's DOFs.

### Curved boundaries

With P2 on TRI3 an edge stays straight, so its mid-edge node lies on the chord, not on
the circle, and a test on the radius misses it. So when a space adds nodes,
`get_nodes_where`, `get_nodes_circle` and `get_nodes_cylinder` with `problem_type=` also
take every node of a boundary edge or face whose vertices are all selected. On a
partitioned mesh these calls are then collective under MPI: make them on every rank.

The figure selects the outer radius of a thick cylinder, mid-edge nodes included:

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    from easyfea import viz, ElemType, simulations
    from easyfea.geoms import Point, Points

    a, b = 100.0, 200.0  # inner and outer radius
    mesh_size = (b - a) / 3
    # r > 0 rounds the corner (b, b), r < 0 cuts an arc centred on the origin
    contour = Points(
        [
            Point(0, 0, r=-a),
            (b, 0),
            Point(b, b, r=b),
            (0, b),
        ],
        mesh_size,
    ).get_contour()

    U = simulations.Elastic.U
    mesh = contour.create_mesh_2d([], ElemType.TRI3)._with_function_space(U, 2)

    mesh_u = mesh._get_function_space(U).get_mesh()
    nodes = mesh.get_nodes_where(
        lambda x, y, z: np.isclose(np.hypot(x, y), b), problem_type=U
    )
    ax = viz.matplotlib.plot_mesh(mesh, alpha=0)
    viz.matplotlib.plot_geoms(
        contour,
        ax=ax,
        plot_points=False,
        plot_legend=False,
        show_grid=False,
    )
    viz.matplotlib.plot_nodes(mesh_u, nodes, title="the rim", ax=ax)
```

This rule only looks at vertices, so one call spanning two faces can take an edge
between them: selecting the top and bottom of a strip one element thick also takes its
end sides' mid-edge nodes ({ref}`see the figure <howto-check-selection>`). To avoid
this, select one face per call, or by tag: here
`mesh.get_nodes_tags("L2", problem_type=U)` takes exactly the nodes of the outer arc.
{py:func}`~easyfea.viz.matplotlib.plot_tags` shows that name:

```{eval-rst}
.. jupyter-execute::

    viz.matplotlib.plot_tags(mesh, use_color_cycler=True)
```

Check what was picked with {py:func}`~easyfea.viz.matplotlib.plot_boundary_conditions`,
which draws every selected node.

The geometry does not change, which sets the limits on a curved boundary:

- Above the geometry's order (P2 on TRI3), edges stay straight. To follow the curve,
  mesh with quadratic elements instead (TRI6).
- Below it (P1 on TRI6), the field integrates on the chord, loads included.

### Limits

These do not support another order:

| Feature                                                          | With a non-isoparametric displacement    |
| ---------------------------------------------------------------- | ---------------------------------------- |
| {py:class}`~easyfea.simulations.Beam`                            | raises at construction                   |
| External variables of {py:class}`~easyfea.simulations.Inelastic` | raises: they are set on the mesh's nodes |

{py:class}`~easyfea.simulations.PhaseField` needs one order for both fields: give
`simulations.PhaseField.U` and `simulations.PhaseField.D` the same, or
{py:func}`~easyfea.simulations.PhaseField.solve` raises.
