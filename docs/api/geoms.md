(geoms)=

# Geoms

The {py:mod}`easyfea.geoms` module provides essential tools for creating and managing
{py:class}`~easyfea.geoms._geom._Geom` objects. These geometric objects are used to
construct {py:class}`~easyfea.fem.Mesh` using the {py:class}`~easyfea.fem.Mesher`.

In the simulation workflow, `Geoms` is the **first step**: you describe the domain shape
here before passing it to the mesher.

```{seealso}
- {ref}`howto-geom`
```

With this module, you can construct:

```{eval-rst}
.. autosummary::
    ~easyfea.geoms.Point
    ~easyfea.geoms.Points
    ~easyfea.geoms.Domain
    ~easyfea.geoms.Line
    ~easyfea.geoms.Circle
    ~easyfea.geoms.CircleArc
    ~easyfea.geoms.Contour
```

Once the geometric objects are created, you can manipulate them using
{py:meth}`~easyfea.geoms._Geom.copy`, {py:meth}`~easyfea.geoms.translate`,
{py:meth}`~easyfea.geoms.rotate`, or {py:meth}`~easyfea.geoms.symmetry` (see the
{ref}`examples <manipulate-example-section>` for details).

## Geoms API

```{eval-rst}
.. automodule:: easyfea.geoms
    :imported-members:
```
