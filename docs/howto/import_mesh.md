(howto-import-mesh)=

# Import a mesh

A **mesh** can be loaded from an external file instead of being generated from geometry.
All import paths return a {py:class}`~EasyFEA.fem.Mesh` that can be used directly in any
simulation ({py:class}`~EasyFEA.simulations._Simu`). Import utilities are available in
the {py:class}`~EasyFEA.fem.Mesher` class and in {py:mod}`EasyFEA.IO`, one module per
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

Use {py:meth}`~EasyFEA.fem.Mesher.mesh_import_mesh` to load an existing Gmsh mesh file:

```python
from EasyFEA import Matplotlib, ElemType
from EasyFEA.fem import Mesher
from EasyFEA.geoms import Domain

mesher = Mesher()
mesh = mesher.mesh_import_mesh("path/to/mesh.msh")
```

The `coef` argument scales node coordinates — useful to convert units (e.g. `m` to
`mm`):

```python
mesh = mesher.mesh_import_mesh("path/to/mesh.msh", coef=1000.0)
```

Set `set_physical_groups_from_entities=True` to automatically create physical groups
from the Gmsh entities, which lets you retrieve node sets by tag afterwards:

```python
mesh = mesher.mesh_import_mesh("path/to/mesh.msh", set_physical_groups_from_entities=True)
```

After importing, use {py:func}`EasyFEA.Viz.Matplotlib.Plot_Tags` or
{py:func}`EasyFEA.Viz.PyVista.Plot_Tags` to visualize the available tags on the mesh:

```python
Matplotlib.Plot_Tags(mesh)
```

______________________________________________________________________

## From a CAD file (`.stp` / `.igs`)

Use {py:meth}`~EasyFEA.fem.Mesher.mesh_import_part` to mesh a STEP or IGES file
directly:

```python
mesh = mesher.mesh_import_part("part.stp", dim=3, mesh_size=5.0)
```

Only triangular (`TRI*`) or tetrahedral (`TETRA*`) elements are supported for CAD
import. Use `refineGeoms` to locally refine the mesh around specific geometric regions:

```python
refine = Domain((0, 0, 0), (10, 10, 10), mesh_size=1.0)
mesh = mesher.mesh_import_part("part.stp", dim=3, mesh_size=5.0, refine_geoms=[refine])
```

______________________________________________________________________

## From a meshio-compatible format

```{note}
The meshio-based formats (`IO.Gmsh`, `IO.Medit`) require the `io` optional dependency:

~~~bash
pip install EasyFEA[io]
~~~
```

Each format module has a `Load_mesh` function:

```python
from EasyFEA import IO

# From a Medit .mesh file
mesh = IO.Medit.Load_mesh("path/to/mesh.mesh")

# From a Gmsh .msh file (alternative to Mesher.mesh_import_mesh)
mesh = IO.Gmsh.Load_mesh("path/to/mesh.msh")
```

______________________________________________________________________

## From PyVista

Use {py:func}`~EasyFEA.IO.PyVista.PyVista_to_EasyFEA` to convert a PyVista
`UnstructuredGrid` or `MultiBlock`:

```python
import pyvista as pv
from EasyFEA import IO

pv_mesh = pv.read("path/to/mesh.vtk")
mesh = IO.PyVista.PyVista_to_EasyFEA(pv_mesh)
```

______________________________________________________________________

## From an Ensight file

```python
from EasyFEA import IO

mesh = IO.Ensight.Load_mesh("path/to/mesh.geo")
```

______________________________________________________________________

## Export a mesh

EasyFEA meshes can also be exported to external formats for use in other tools:

```python
from EasyFEA import IO

# To Gmsh .msh
IO.Gmsh.Save_mesh(mesh, folder="output/", name="mesh")

# To Medit .mesh
IO.Medit.Save_mesh(mesh, folder="output/", name="mesh")

# To Ensight .geo
IO.Ensight.Save_mesh(mesh, folder="output/", name="mesh")

# To PyVista UnstructuredGrid
pv_mesh = IO.PyVista.EasyFEA_to_PyVista(mesh)
```

______________________________________________________________________

## Geometric operations

EasyFEA meshes support in-place geometric transformations directly on the
{py:class}`~EasyFEA.fem.Mesh` object:

```python
# Translate by (dx, dy, dz)
mesh.translate(dx=10.0, dy=0.0, dz=0.0)

# Rotate by theta degrees around an axis
mesh.rotate(theta=90, center=(0, 0, 0), direction=(0, 0, 1))  # 90° around z-axis

# Symmetry with respect to a plane defined by a point and its normal
mesh.symmetry(point=(0, 0, 0), n=(1, 0, 0))  # mirror across the y-z plane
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

Set `constructUniqueElements=False` to skip deduplication of shared elements if the
meshes are already conforming.
