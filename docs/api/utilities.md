(utilities)=

# Utilities, Viz and IO

Once `simu.solve()` has run, {py:mod}`EasyFEA.viz` draws the results,
{py:mod}`EasyFEA.io` reads and writes meshes and simulations, and
{py:mod}`EasyFEA.utilities` holds the helpers every layer uses (console, folders,
timing).

- {py:mod}`~EasyFEA.viz.matplotlib` and {py:mod}`~EasyFEA.viz.pyvista` are the two
  viewers: `from EasyFEA import Matplotlib, PyVista`.
- {py:mod}`EasyFEA.io` has one module per format family, read as
  `io.gmsh.load_mesh(...)`: {py:mod}`~EasyFEA.io.gmsh`, {py:mod}`~EasyFEA.io.medit`,
  {py:mod}`~EasyFEA.io.ensight`, {py:mod}`~EasyFEA.io.pyvista`,
  {py:mod}`~EasyFEA.io.paraview`, {py:mod}`~EasyFEA.io.vizir`, {py:mod}`~EasyFEA.io.usd`
  and {py:mod}`~EasyFEA.io.gltf`.

```{eval-rst}
.. autosummary::
    ~EasyFEA.viz.matplotlib
    ~EasyFEA.viz.pyvista
    ~EasyFEA.io.gmsh
    ~EasyFEA.io.medit
    ~EasyFEA.io.ensight
    ~EasyFEA.io.pyvista
    ~EasyFEA.io.paraview
    ~EasyFEA.io.vizir
    ~EasyFEA.io.usd
    ~EasyFEA.io.gltf
    ~EasyFEA.utilities.terminal
    ~EasyFEA.utilities.paths
```

```{seealso}
- {ref}`howto-postprocess`
- {ref}`howto-import-mesh`
```

## Viz API

```{eval-rst}
.. automodule:: EasyFEA.viz.matplotlib
.. automodule:: EasyFEA.viz.pyvista
```

## IO API

```{eval-rst}
.. automodule:: EasyFEA.io.gmsh
.. automodule:: EasyFEA.io.medit
.. automodule:: EasyFEA.io.ensight
.. automodule:: EasyFEA.io.pyvista
.. automodule:: EasyFEA.io.paraview
.. automodule:: EasyFEA.io.vizir
.. automodule:: EasyFEA.io.usd
.. automodule:: EasyFEA.io.gltf
```

## Utilities API

```{eval-rst}
.. automodule:: EasyFEA.utilities
    :imported-members:
.. automodule:: EasyFEA.utilities.terminal
.. automodule:: EasyFEA.utilities.paths
```
