<div class="page-path">Python API <span>/</span> tactics2d.interpolator</div>

# Curve interpolation

Use `tactics2d.interpolator` to sample a curve from control points. If you know
the start and end poses of a vehicle, you can also compare paths for a given
minimum turning radius.

## Compare a Bezier curve and a cubic spline {#control-points}

Use the same three controls for both curves and compare the y-coordinates
at `x = 2` metres.

```python
import numpy as np

from tactics2d.interpolator import Bezier, CubicSpline

controls = np.array([[0, 0], [2, 2], [4, 0]])
bezier = Bezier.get_curve(controls, n_interpolation=5)
spline = CubicSpline.get_curve(
    controls, boundary_type=CubicSpline.BoundaryType.Natural, n_interpolation=3
)

print("Bezier", bezier[2, 1])
print("CubicSpline", spline[2, 1])
```

<div class="output-caption">Output</div>

```text
Bezier 1.0
CubicSpline 2.0
```

The middle control point pulls the Bezier curve towards it. The curve
passes through `(2, 1)`. The natural cubic spline passes through every input
point, including `(2, 2)`. `CubicSpline` requires at least three controls
with strictly increasing x-coordinates.

`Bezier` samples the whole curve in one pass, so the example returns five
points. `CubicSpline` samples each interval separately and appends the final
control point. With three samples per interval, the spline returns seven
points at x-coordinates `[0, 1, 2, 2, 3, 4, 4]`.

## Choose a curve by its inputs {#curve-inputs}

| Available inputs | How to sample the curve |
| --- | --- |
| Slopes at both endpoints | Pass `first_derivatives=(start_slope, end_slope)` and `boundary_type=CubicSpline.BoundaryType.Clamped` to `CubicSpline.get_curve()` |
| B-spline degree and knots | Set `degree` and `knot_vectors` in `BSpline.get_curve()` |
| Local polynomial coefficients from OpenDRIVE | Use `ParamPoly3.get_curve()` to evaluate the curve in world coordinates |
| Initial curvature and rate of change | Use `Spiral.get_curve()` with `gamma` in 1/m² |

## Connect two vehicle poses {#vehicle-poses}

The goal is 4 metres behind the vehicle. Both headings point along the
positive x-axis at 0 radians. Compare the shortest paths with a minimum
turning radius of 3 metres.

```python
import numpy as np

from tactics2d.interpolator import Dubins, ReedsShepp

start = np.array([0.0, 0.0])
goal = np.array([-4.0, 0.0])
for planner in (Dubins(radius=3), ReedsShepp(radius=3)):
    path = planner.get_path(start, 0.0, goal, 0.0)
    print(f"{type(planner).__name__} {path.length:.2f} m")
```

<div class="output-caption">Output</div>

```text
Dubins 22.85 m
ReedsShepp 4.00 m
```

`Dubins` allows only forward motion, so the vehicle has to turn around
and then recover its original heading. `ReedsShepp` allows it to reverse
4 metres in a straight line. See the [interpolation tutorial](../tutorial/interpolator_visualization.ipynb)
for plots of Dubins and Reeds-Shepp paths.

`get_path()` returns an unsampled path or `None` if no path exists. For
sampled positions and headings, call
`get_curve(start, 0.0, goal, 0.0, step_size=0.1)` and read `curve` and `yaw`
on the returned path. `step_size` is in metres and `yaw` is in radians.
For collision checks during planning, see [path search](search.md#choose-planner).

::: tactics2d.interpolator
    options:
        heading_level: 2
        toc_label: Interpolator API
        members_order: [__all__, source]
        separate_signature: true
