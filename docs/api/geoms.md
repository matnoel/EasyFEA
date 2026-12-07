(geoms)=

# Geoms

The {py:mod}`EasyFEA.geoms` module provides essential tools for creating and managing
{py:class}`~EasyFEA.geoms._geom._Geom` objects. These geometric objects are used to
construct {py:class}`~EasyFEA.fem.Mesh` using the {py:class}`~EasyFEA.fem.Mesher`.

In the simulation workflow, `Geoms` is the **first step**: you describe the domain shape
here before passing it to the mesher.

```{seealso}
- {ref}`howto-geom`
```

With this module, you can construct:

```{eval-rst}
.. autosummary::
    ~EasyFEA.geoms.Point
    ~EasyFEA.geoms.Points
    ~EasyFEA.geoms.Domain
    ~EasyFEA.geoms.Line
    ~EasyFEA.geoms.Circle
    ~EasyFEA.geoms.CircleArc
    ~EasyFEA.geoms.Contour
```

Once the geometric objects are created, you can manipulate them using
{py:meth}`~EasyFEA.geoms._Geom.copy`, {py:meth}`~EasyFEA.geoms.translate`,
{py:meth}`~EasyFEA.geoms.rotate`, or {py:meth}`~EasyFEA.geoms.symmetry` (see the
{ref}`examples <manipulate-example-section>` for details).

## Geoms API

```{eval-rst}
.. automodule:: EasyFEA.geoms
    :imported-members:
```
