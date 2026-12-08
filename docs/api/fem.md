(fem)=

# FEM

The {py:mod}`EasyFEA.fem` module provides essential tools for creating and managing
finite element meshes, which are crucial for numerical simulations using the
[Finite Element Method](https://en.wikipedia.org/wiki/Finite_element_method) (FEM).

In the simulation workflow, `FEM` is the **second step**: geometry objects from
{py:mod}`~EasyFEA.geoms` are passed to {py:class}`~EasyFEA.fem.Mesher` to produce the
{py:class}`~EasyFEA.fem.Mesh`.

```{seealso}
- {ref}`howto-mesh`
- {ref}`howto-import-mesh`
- {ref}`easyfea-examples-meshes` examples
```

______________________________________________________________________

## What is a mesh in EasyFEA?

A {py:class}`~EasyFEA.fem.Mesh` object in EasyFEA represents a collection of elements
used to define the geometry and structure for finite element analysis. It contains
multiple {py:class}`~EasyFEA.fem._GroupElem` instances, which are groups of
{py:class}`~EasyFEA.fem.ElemType` that collectively define the spatial discretization of
the domain for numerical simulations.

For example, a {py:class}`~EasyFEA.fem.elems.HEXA8` mesh includes the following element
types:

- {py:class}`~EasyFEA.fem.elems.POINT` (0D element)
- {py:class}`~EasyFEA.fem.elems.SEG2` (1D element)
- {py:class}`~EasyFEA.fem.elems.QUAD4` (2D element)
- {py:class}`~EasyFEA.fem.elems.HEXA8` (3D element)

All implemented element types, along with their corresponding shape functions and
derivatives, are defined in the {py:mod}`EasyFEA.fem.elems` module and were defined in
{ref}`examples-meshes-shape-functions`. The Gauss point quadratures are implemented in
the {py:class}`~EasyFEA.fem.Gauss` class.

______________________________________________________________________

## Creating or importing a Mesh

To construct a {py:class}`~EasyFEA.fem.Mesh` using the {py:class}`~EasyFEA.fem.Mesher`,
you must first create {py:class}`~EasyFEA.geoms._Geom` objects (see {ref}`geoms` for
some examples). The {py:class}`~EasyFEA.fem.Mesher` class serves as an interface to
[Gmsh](https://gmsh.info/), a powerful meshing tool, and includes the following primary
functions for mesh generation:

- {py:meth}`~EasyFEA.fem.Mesher.mesh_2d`: Generates a 2D mesh.
- {py:meth}`~EasyFEA.fem.Mesher.mesh_extrude`: Creates a mesh by extruding a 2D shape.
- {py:meth}`~EasyFEA.fem.Mesher.mesh_revolve`: Generates a mesh by revolving a 2D shape
  around an axis.
- {py:meth}`~EasyFEA.fem.Mesher.mesh_import_part`: Imports a CAD part (e.g., .stp) to
  create a mesh.
- {py:meth}`~EasyFEA.fem.Mesher.mesh_import_mesh`: Imports an existing Gmsh mesh. Other
  formats are read by {py:mod}`EasyFEA.io`:
- {py:func}`~EasyFEA.io.medit.load_mesh`: Imports a Medit mesh.
- {py:func}`~EasyFEA.io.gmsh.load_mesh`: Imports a Gmsh mesh.
- {py:func}`~EasyFEA.io.pyvista.pyvista_to_easyfea`: Imports a PyVista mesh
  (UnstructuredGrid or MultiBlock).
- {py:func}`~EasyFEA.io.ensight.load_mesh`: Imports an EnSight mesh.

```{seealso}
- {ref}`howto-geom`
- {ref}`howto-mesh`
- {ref}`howto-import-mesh`
- {ref}`easyfea-examples-meshes` examples
```

______________________________________________________________________

(fem-operators)=

## Operators

The {py:mod}`EasyFEA.fem.operators` module provides the element-level operators that
integrate a form over the Gauss points and produce the element matrices/vectors
assembled into the global system (see {ref}`howto-pipeline`). Below, $c$ is a
scalar/field coefficient, $\Brm$ the strain-displacement operator and $\Nrm$ the shape
functions.

### {py:mod}`~EasyFEA.fem.operators.bilinear` — element matrices

- {py:func}`~EasyFEA.fem.operators.bilinear.uv` — $\int_\Omega c \, u \, v \, \dO$
  (mass).
- {py:func}`~EasyFEA.fem.operators.bilinear.grad_u_grad_v` —
  $\int_\Omega c \, \grad u \cdot \grad v \, \dO$ (diffusion / Laplacian; `Ndpn` for a
  vector field).
- {py:func}`~EasyFEA.fem.operators.bilinear.grad_u_a_grad_v` —
  $\int_\Omega c \, \grad u \cdot \Abf \cdot \grad v \, \dO$ (anisotropic diffusion).
- {py:func}`~EasyFEA.fem.operators.bilinear.linearized_elasticity` —
  $\int_\Omega \Eps(u) : \Cbf : \Eps(v) \, \dO$ (small-strain stiffness).
- {py:func}`~EasyFEA.fem.operators.bilinear.mass_along_normal` —
  $\int_\Gamma c \, (u \cdot \nbf)(v \cdot \nbf) \, \dS$ (surface mass projected on the
  normal; Robin terms).

### {py:mod}`~EasyFEA.fem.operators.linear` — element load vectors

- {py:func}`~EasyFEA.fem.operators.linear.v` — $\int_\Omega \fbf \cdot v \, \dO$ (body /
  surface load).
- {py:func}`~EasyFEA.fem.operators.linear.internal_force` —
  $\int_\Omega \Brm^\top \boldsymbol{\sigma} \, \dO$ (internal force from a known stress
  field).

### {py:mod}`~EasyFEA.fem.operators.nonlinear` — tangent + residual

Each of these returns a tangent together with an **internal** force, which the assembly
subtracts — so a {py:class}`~EasyFEA.simulations.Term` declares them `"KR"`, or `"KRC"`
when a damping matrix comes too. The derivation of each is in its docstring, below.

- {py:func}`~EasyFEA.fem.operators.nonlinear.second_piola_kirchhoff_stress_tensor` —
  $\int \Brm^\top \boldsymbol{\Sigma} \, \dO$ with its consistent tangent (material +
  geometric).
- {py:func}`~EasyFEA.fem.operators.nonlinear.active_stress_tensor` — active fiber stress
  $\tau \, \hat{\Tb} \otimes \hat{\Tb}$; strain-independent, so it carries a geometric
  tangent only.
- {py:func}`~EasyFEA.fem.operators.nonlinear.kelvin_voigt_damping` — large-strain
  Kelvin–Voigt: damping $\Crm_e = c \, \eta \int \Brm^\top \Brm \, \dO$ plus the
  configuration tangent $\dpartial{(\Crm \vrm)}{\urm}$.
- {py:func}`~EasyFEA.fem.operators.nonlinear.following_pressure` — pressure
  $\int_\Gamma p \, v \cdot \nbf(u) \, \dS$ following the deformed normal; non-symmetric
  tangent.
- {py:func}`~EasyFEA.fem.operators.nonlinear.penalty_contact` — normal penalty
  $\varepsilon_n$ over the active zone where the signed gap $g_n < 0$; cf.
  {py:func}`~EasyFEA.fem.operators.bilinear.mass_along_normal`.

## FEM API

```{eval-rst}
.. automodule:: EasyFEA.fem
    :imported-members:
.. automodule:: EasyFEA.fem.elems
    :imported-members:
.. automodule:: EasyFEA.fem.operators.bilinear
.. automodule:: EasyFEA.fem.operators.linear
.. automodule:: EasyFEA.fem.operators.nonlinear
```
