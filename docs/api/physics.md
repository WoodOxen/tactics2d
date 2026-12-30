<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# Motion models

Advance a [participant's state](participant.md#tactics2d.participant.trajectory.State) with a point-mass or single-track model.

[Vehicle dynamics in the parking environment](../tutorial/train_parking_demo.ipynb)

The default `verify_states()` checks each consecutive pair of observations using their
actual timestamp difference in milliseconds. This covers missing frames and uneven grid spacing.

Use `PhysicsModelBase` for the general motion and trajectory checks. `PointMass` derives
directly from it. `SingleTrackModelBase` shares steering, speed and acceleration limits,
integration timing and reachability checks across the kinematic, dynamic and drift models.
Both point-mass integrators limit the magnitude of the acceleration vector while
preserving its direction. A zero command means coasting. Single-track models check
the speed limit even when other bounds are absent.
The kinematic check uses the same center-of-vehicle curvature as the integrator.
In reverse, the same steering angle produces the opposite change of heading.
With tire slip, the checks are approximate. The dynamic model estimates the heading
change at both steering limits using the previous yaw rate and slip angle. In reverse
the lateral tire forces still oppose sideways motion.
In the drift model the acceleration command sets wheel torque, so the bounds
on speed and heading changes also depend on tire forces.

## Inspect a drive

Run the [diagnostic example](../tutorial/physics_diagnostics.py) from the Tactics2D
repository root. The plot marks rejected transitions and compares requested and
applied controls. At 20 s the car requests 0.600 rad of steering and the front wheels
show the template limit of 0.524 rad. The wheel positions across each axle are schematic.

```bash
python -m docs.tutorial.physics_diagnostics --frame-ms 20000 --out physics.png
```

## Step inputs and results

Single-track models accept a controller's `VehicleControl(steering, acceleration)` in radians and m/s².
Use the optional `interval` keyword to set the step duration in milliseconds. Read `result.next_state`
for the updated state and `result.control` for the control applied after clipping.

| Model | Call | Result |
|---|---|---|
| `PointMass` | `step(state, accel=(ax, ay))` | `State` |
| `SingleTrackKinematics`, `SingleTrackDynamics` | `step(state, control)` | `SingleTrackStep` |
| `SingleTrackDrift` | `step(state, control, omega_wf=front, omega_wr=rear)` | `DriftStep` |

For drift, use `result.next_omega_wf` and `result.next_omega_wr` as the front and rear wheel
angular velocities (rad/s) for the next step.

::: tactics2d.physics
    options: {toc_label: Physics API}
