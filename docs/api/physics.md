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

Pass `state` first and the optional `interval` in milliseconds last. Accelerations
are in m/s², steering angles in radians and wheel angular velocities in rad/s.
The single-track results are named tuples. The controls in a result are the
values actually applied after clipping.

| Model | Controls and wheel inputs in order | Result |
|---|---|---|
| `PointMass` | `accel=(ax, ay)` | `State` |
| `SingleTrackKinematics`, `SingleTrackDynamics` | `accel, delta` | `SingleTrackStep(next_state, accel, delta)` |
| `SingleTrackDrift` | `omega_wf, omega_wr, accel, delta` | `DriftStep(next_state, next_omega_wf, next_omega_wr, accel, delta)` |

For example, read `result.next_state` or unpack `next_state, accel, delta = result`
after a kinematic step. For drift, use `result.next_omega_wf` and
`result.next_omega_wr` as the front and rear wheel inputs to the following step.

::: tactics2d.physics
    options: {toc_label: Physics API}
