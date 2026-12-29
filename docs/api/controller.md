<div class="page-path">Python API <span>/</span> tactics2d.controller</div>

# Vehicle controllers

Each controller's `step()` returns [`VehicleControl(steering, acceleration)`](physics.md#tactics2d.physics.VehicleControl).
Pass it directly to a single-track model's `step(state, control)`. Use `leading_state` for car following.

[Follow a racing line with pure pursuit](../tutorial/racing_pure_pursuit_demo.ipynb)

::: tactics2d.controller
    options: {toc_label: Controller API}
