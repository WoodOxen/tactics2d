<div class="page-path">Python API <span>/</span> tactics2d.controller</div>

# Vehicle controllers

Each controller's `step()` returns [`VehicleControl(steering, acceleration)`](physics.md#tactics2d.physics.VehicleControl).
Pass it to `step(state, control)` on the kinematic or dynamic single-track model. The drift model also requires the wheel speeds `omega_wf` and `omega_wr`.
Use `leading_state` for car following.

Cruise control uses signed longitudinal acceleration. A scalar brake command retains
its negative sign. For a measured acceleration vector, the controller projects it
onto the vehicle heading. If acceleration is unavailable it assumes zero.
IDM uses the closing speed, ego speed minus lead speed, to estimate the braking gap.

`PurePursuitController` accepts the whole centerline in the direction of travel.
It projects the vehicle onto the path, then measures the look-ahead distance along it.
The target wraps around a closed track and stops at the last point of an open path.
Set the target speed separately if the vehicle should stop there.

[Follow a racing line with pure pursuit](../tutorial/racing_pure_pursuit_demo.ipynb)

::: tactics2d.controller
    options: {toc_label: Controller API}
