<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# Motion models

Advance a [participant's state](participant.md#tactics2d.participant.trajectory.State) with a point-mass or single-track model.

[Vehicle dynamics in the parking environment](../tutorial/train_parking_demo.ipynb)

The default `verify_states()` checks each consecutive pair of observations using their
actual timestamp difference in milliseconds. This covers missing frames and uneven grid spacing.

Use `PhysicsModelBase` for the general motion and trajectory checks. `PointMass` derives
directly from it. `SingleTrackModelBase` shares steering, speed and acceleration limits,
integration timing and reachability checks across the kinematic, dynamic and drift models.
The kinematic model also limits heading changes when tire grip is specified.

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
