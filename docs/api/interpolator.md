<div class="page-path">Python API <span>/</span> tactics2d.interpolator</div>

# Curve interpolation

Sample curves from control points or connect two vehicle poses with a Dubins or Reeds-Shepp path.

Use `n_interpolation` for the total sample count per curve, including both endpoints (at least two points).
For a batch of Bézier curves of the same degree, call [`Bezier.get_curves()`](#tactics2d.interpolator.Bezier.get_curves).
Dubins and Reeds-Shepp paths use `step_size` in metres.

[Compare Dubins and Reeds-Shepp paths](../tutorial/interpolator_visualization.ipynb) · [Plan a parking maneuver with Reeds-Shepp](../tutorial/train_parking_demo.ipynb)

::: tactics2d.interpolator
    options: {toc_label: Interpolator API}
