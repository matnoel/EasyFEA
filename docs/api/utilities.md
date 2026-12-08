(utilities)=

# Utilities, Viz and IO

Once `simu.solve()` has run, {py:mod}`easyfea.viz` draws the results,
{py:mod}`easyfea.io` reads and writes meshes and simulations, and
{py:mod}`easyfea.utilities` holds the helpers every layer uses (console, folders,
timing).

- {py:mod}`~easyfea.viz.matplotlib` and {py:mod}`~easyfea.viz.pyvista` are the two
  viewers: `from easyfea import viz`, then `viz.matplotlib.plot(...)`.
- {py:mod}`easyfea.io` has one module per format family, read as
  `io.gmsh.load_mesh(...)`: {py:mod}`~easyfea.io.gmsh`, {py:mod}`~easyfea.io.medit`,
  {py:mod}`~easyfea.io.ensight`, {py:mod}`~easyfea.io.pyvista`,
  {py:mod}`~easyfea.io.paraview`, {py:mod}`~easyfea.io.vizir`, {py:mod}`~easyfea.io.usd`
  and {py:mod}`~easyfea.io.gltf`.

```{eval-rst}
.. autosummary::
    ~easyfea.viz.matplotlib
    ~easyfea.viz.pyvista
    ~easyfea.io.gmsh
    ~easyfea.io.medit
    ~easyfea.io.ensight
    ~easyfea.io.pyvista
    ~easyfea.io.paraview
    ~easyfea.io.vizir
    ~easyfea.io.usd
    ~easyfea.io.gltf
    ~easyfea.utilities.terminal
    ~easyfea.utilities.paths
```

```{seealso}
- {ref}`howto-postprocess`
- {ref}`howto-import-mesh`
```

## Viz API

```{eval-rst}
.. automodule:: easyfea.viz.matplotlib
.. automodule:: easyfea.viz.pyvista
```

## IO API

```{eval-rst}
.. automodule:: easyfea.io.gmsh
.. automodule:: easyfea.io.medit
.. automodule:: easyfea.io.ensight
.. automodule:: easyfea.io.pyvista
.. automodule:: easyfea.io.paraview
.. automodule:: easyfea.io.vizir
.. automodule:: easyfea.io.usd
.. automodule:: easyfea.io.gltf
```

## Utilities API

```{eval-rst}
.. automodule:: easyfea.utilities
    :imported-members:
.. automodule:: easyfea.utilities.terminal
.. automodule:: easyfea.utilities.paths
```
