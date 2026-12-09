(howto-import-mesh)=

# Import a mesh

A **mesh** can be loaded from an external file instead of being generated from geometry.
All import paths return a {py:class}`~easyfea.fem.Mesh` that can be used directly in any
simulation ({py:class}`~easyfea.simulations._Simu`). Import utilities are available in
the {py:class}`~easyfea.fem.Mesher` class and in {py:mod}`easyfea.io`, one module per
format.

When a mesh file contains **physical groups** (named regions, boundaries), EasyFEA
preserves them as **tags**. Tags are the primary way to identify node and element sets
to apply boundary conditions — see {ref}`howto-import-mesh-tags`.

```{note}
A mesh currently supports **only one element group of dimension `mesh.dim`**
— the dominant volumetric (or surface) elements. Mixing element types at the
same dimension (e.g. `TETRA4` and `HEXA8` in the same 3D mesh) is not
supported. Lower-dimension groups (boundary faces, edges) can coexist and are
used for tags and Neumann conditions. Lifting this restriction would require
non-trivial changes to the simulation assembly layer.
```

______________________________________________________________________

## From a Gmsh `.msh` file

Use {py:meth}`~easyfea.fem.Mesher.create_mesh_from_file` to load an existing Gmsh mesh
file:

```python
from easyfea import viz, ElemType
from easyfea.fem import Mesher
from easyfea.geoms import Domain

mesher = Mesher()
mesh = mesher.create_mesh_from_file("path/to/mesh.msh")
```

The `coef` argument scales node coordinates — useful to convert units (e.g. `m` to
`mm`):

```python
mesh = mesher.create_mesh_from_file("path/to/mesh.msh", coef=1000.0)
```

Set `set_physical_groups_from_entities=True` to automatically create physical groups
from the Gmsh entities, which lets you retrieve node sets by tag afterwards:

```python
mesh = mesher.create_mesh_from_file("path/to/mesh.msh", set_physical_groups_from_entities=True)
```

After importing, use {py:func}`easyfea.viz.matplotlib.plot_tags` or
{py:func}`easyfea.viz.pyvista.plot_tags` to visualize the available tags on the mesh:

```python
viz.matplotlib.plot_tags(mesh)
```

______________________________________________________________________

## From a CAD file (`.stp` / `.igs`)

Use {py:meth}`~easyfea.fem.Mesher.create_mesh_from_part` to mesh a STEP or IGES file
directly:

```python
mesh = mesher.create_mesh_from_part("part.stp", dim=3, mesh_size=5.0)
```

Only triangular (`TRI*`) or tetrahedral (`TETRA*`) elements are supported for CAD
import. Use `refine_geoms` to locally refine the mesh around specific geometric regions:

```python
refine = Domain((0, 0, 0), (10, 10, 10), mesh_size=1.0)
mesh = mesher.create_mesh_from_part("part.stp", dim=3, mesh_size=5.0, refine_geoms=[refine])
```

______________________________________________________________________

## From a meshio-compatible format

```{note}
The meshio-based formats (`io.gmsh`, `io.medit`) require the `io` optional dependency:

~~~bash
pip install EasyFEA[io]
~~~
```

Each format module has a `load_mesh` function:

```python
from easyfea import io

# From a Medit .mesh file
mesh = io.medit.load_mesh("path/to/mesh.mesh")

# From a Gmsh .msh file (alternative to Mesher.create_mesh_from_file)
mesh = io.gmsh.load_mesh("path/to/mesh.msh")
```

______________________________________________________________________

## From PyVista

Use {py:func}`~easyfea.io.pyvista.pyvista_to_easyfea` to convert a PyVista
`UnstructuredGrid` or `MultiBlock`:

```python
import pyvista as pv
from easyfea import io

pv_mesh = pv.read("path/to/mesh.vtk")
mesh = io.pyvista.pyvista_to_easyfea(pv_mesh)
```

______________________________________________________________________

## From an Ensight file

```python
from easyfea import io

mesh = io.ensight.load_mesh("path/to/mesh.geo")
```

______________________________________________________________________

## Export a mesh

EasyFEA meshes can also be exported to external formats for use in other tools:

```python
from easyfea import io

# To Gmsh .msh
io.gmsh.save_mesh(mesh, folder="output/", name="mesh")

# To Medit .mesh
io.medit.save_mesh(mesh, folder="output/", name="mesh")

# To Ensight .geo
io.ensight.save_mesh(mesh, folder="output/", name="mesh")

# To PyVista UnstructuredGrid
pv_mesh = io.pyvista.easyfea_to_pyvista(mesh)
```

______________________________________________________________________

## Geometric operations

EasyFEA meshes support in-place geometric transformations directly on the
{py:class}`~easyfea.fem.Mesh` object:

```python
# Translate by (dx, dy, dz)
mesh.translate(dx=10.0, dy=0.0, dz=0.0)

# Rotate by theta degrees around an axis
mesh.rotate(theta=90, center=(0, 0, 0), direction=(0, 0, 1))  # 90° around z-axis

# Symmetry with respect to a plane defined by a point and its normal
mesh.mirror(point=(0, 0, 0), n=(1, 0, 0))  # mirror across the y-z plane
```

All three operations modify the mesh **in place** and update every element group
consistently. They are useful when composing assemblies: transform individual parts
before merging them.

______________________________________________________________________

## Merge meshes

To combine several meshes into one (e.g. assemblies with multiple parts):

```python
merged = Mesh.merge([mesh1, mesh2, mesh3])
```

Set `construct_unique_elements=False` to skip deduplication of shared elements if the
meshes are already conforming.
