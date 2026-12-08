(howto-geom)=

# Create a geometric object

A **geometric object** (accessible in the {py:mod}`EasyFEA.geoms` namespace) describes
the shape of the domain before its discretization using the meshing methods
{py:meth}`~EasyFEA.geoms._Geom.mesh_2d`, {py:meth}`~EasyFEA.geoms._Geom.mesh_extrude`,
and {py:meth}`~EasyFEA.geoms._Geom.mesh_revolve`.

```{seealso}
- {ref}`howto-mesh`
- {ref}`geoms` API
```

______________________________________________________________________

## Basic shapes

### Line

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Line

    line = Line((0, 0), (1, 1))
    Matplotlib.plot_geoms(line)
```

### Rectangle / box (`Domain`)

`Domain` is defined by two opposite corners and is always axis-aligned, so it can only
be rotated by a multiple of 90 deg. Use `Points` with four corners to place a
quadrilateral at an angle.

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Domain

    domain = Domain((0, 0), (2, 1))
    Matplotlib.plot_geoms(domain)
```

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Domain

    box = Domain((0, 0, 0), (2, 1, 0.5))
    Matplotlib.plot_geoms(box)
```

### Circle

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Circle

    circle = Circle(center=(0, 0), diam=1.0)
    Matplotlib.plot_geoms(circle)
```

`is_filled=False` (default) defines the circle as a boundary (hole or outer contour).
`is_filled=True` defines it as a filled inclusion.

A circle can also be oriented in 3D by specifying a normal vector `n`:

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Circle

    circle = Circle((0, 0), diam=1.0, n=(0.5, 0.5, 0.5))
    Matplotlib.plot_geoms(circle)
```

### Circular arc (`CircleArc`)

Three construction modes are available:

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import CircleArc

    # from two end points and a center
    arc = CircleArc((1, 0), (0, 1), center=(0, 0))
    Matplotlib.plot_geoms(arc)
```

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import CircleArc

    # from two end points and a radius
    arc = CircleArc((1, 0), (0, 1), R=1)
    Matplotlib.plot_geoms(arc)
```

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import CircleArc

    # from two end points and a point on the arc
    arc = CircleArc((1, 0), (0, 1), P=(0.8, 0.8))
    Matplotlib.plot_geoms(arc)
```

______________________________________________________________________

## Polygons and contours

### Polygon from a list of points (`Points`)

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Points

    contour = Points([(0, 0), (1, 0), (1, 1), (0, 1)]).get_contour()
    Matplotlib.plot_geoms(contour)
```

### Add fillets at corners

Assign a fillet radius `r` on individual `Point` objects. Positive `r` rounds the corner
outward; negative `r` rounds it inward:

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Point, Points

    contour = Points([Point(0, 0, r=0.2), (1, 0), (1, 1), (0, 1)]).get_contour()
    Matplotlib.plot_geoms(contour)
```

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Point, Points

    contour = Points([Point(0, 0, r=-0.2), (1, 0), (1, 1), (0, 1)]).get_contour()
    Matplotlib.plot_geoms(contour)
```

### Composite contour (`Contour`)

Assemble a closed loop from any mix of `Line`, `CircleArc`, and `Points`:

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Line, CircleArc, Points, Contour

    line       = Line((0, 0), (1, 0))
    points     = Points([(1, 0), (1.5, 0.5), (1, 1)])
    circle_arc = CircleArc((1, 1), (0, 0), center=(1, 0))
    contour    = Contour([line, points, circle_arc])
    Matplotlib.plot_geoms(contour)
```

______________________________________________________________________

(manipulate-example-section)=

## Geometric transformations

All geometry objects support {py:meth}`~EasyFEA.geoms._Geom.copy`,
{py:meth}`~EasyFEA.geoms._Geom.translate`, {py:meth}`~EasyFEA.geoms._Geom.rotate`, and
{py:meth}`~EasyFEA.geoms._Geom.symmetry`. These operations modify the object **in
place**; use `copy=True` to preserve the original.

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Matplotlib
    from EasyFEA.geoms import Points

    contour1 = Points([(0, 0), (1, 0), (1, 1), (0, 1)]).get_contour()
    contour2 = contour1.translate(dx=2, copy=True)
    contour3 = contour2.rotate(90, center=(0, 0), direction=(0, 0, 1), copy=True)
    contour4 = contour3.symmetry(point=(0, 0), n=(0, 1, 0), copy=True)

    ax = Matplotlib.plot_geoms(
        contour1,
        contour2,
        contour3,
        contour4,
        plot_points=False,
    )
    ax.legend(["original", "translated", "rotated", "symmetry"])
```
