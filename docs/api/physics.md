<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# Motion models

Use `step()` to advance a [state](participant.md#record-states) by a time
interval in milliseconds. Choose a single-track model for a vehicle with
steering or a point mass for a pedestrian.

## Advance a vehicle {#vehicle-step}

A car travelling at 5 m/s accelerates on a straight road. The command requests
3 m/s², but the model limits acceleration to 2 m/s².

```python
from tactics2d.participant.trajectory import State
from tactics2d.physics import SingleTrackKinematics

state = State(frame=0, x=0, y=0, heading=0, speed=5.0)
model = SingleTrackKinematics(lf=1.2, lr=1.4, accel_range=(-4.0, 2.0))
next_state, accel, delta = model.step(state, accel=3.0, delta=0.0, interval=100)

print(next_state.frame, "ms")
print(f"accel {accel:.1f} m/s²")
print(f"x {next_state.x:.2f} m, speed {next_state.speed:.1f} m/s")
```

<div class="output-caption">Output</div>

```text
100 ms
accel 2.0 m/s²
x 0.51 m, speed 5.2 m/s
```

Over 100 ms the car travels 0.51 m and gains 0.2 m/s. The last two return
values are the applied acceleration and steering angle. A
[controller](controller.md#follow-a-path) returns steering first, so pass its
outputs by name as `model.step(state, accel=accel, delta=steer)`.

- `lf` and `lr` are distances to the front and rear axles in metres. Their
  sum is the wheelbase. To derive them from a [vehicle template](participant.md#vehicle-pose),
  call `car.build_physics_model()` after loading the template.
- `interval` advances the timestamp by one simulation step. `delta_t` sets
  the internal integration step. Both use milliseconds. The steering angle
  `delta` uses radians.

## Move a pedestrian {#point-mass}

Give `PointMass` the acceleration components along the map axes in m/s².
The pedestrian starts at 1 m/s along x and accelerates along y for half a second.

```python
from tactics2d.participant.trajectory import State
from tactics2d.physics import PointMass

walker = State(frame=0, x=0, y=0, vx=1.0, vy=0.0)
moved = PointMass().step(walker, accel=(0.0, 0.4), interval=500)

print(f"x {moved.x:.2f} m, y {moved.y:.2f} m")
print(f"vy {moved.vy:.2f} m/s")
```

<div class="output-caption">Output</div>

```text
x 0.50 m, y 0.05 m
vy 0.20 m/s
```

`PointMass.step()` returns a single `State`. The point mass can change
direction freely, so use a single-track model when the turning radius matters.

## Choose a vehicle model {#vehicle-models}

| Model | Use it to | Carry into the next step |
| --- | --- | --- |
| `SingleTrackKinematics` | Follow a path using wheelbase and steering geometry | The returned state |
| `SingleTrackDynamics` | Simulate tire forces and lateral motion | The state including yaw rate and slip angle |
| `SingleTrackDrift` | Simulate wheel rotation and combined tire slip | The state and both wheel angular velocities in rad/s |

The drift model takes `omega_wf` and `omega_wr` before `accel` and `delta`.
It returns the next state, both updated wheel speeds, then the applied
acceleration and steering angle.

::: tactics2d.physics
    options:
        heading_level: 2
        toc_label: Physics API
        members_order: [__all__, source]
        separate_signature: true
