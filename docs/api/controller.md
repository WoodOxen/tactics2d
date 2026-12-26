<div class="page-path">Python API <span>/</span> tactics2d.controller</div>

# Vehicle controllers

A controller reads the current [vehicle state](participant.md#record-states) and
returns a steering angle in radians and a longitudinal acceleration in m/s².
Pass these commands to a [vehicle model](physics.md#vehicle-step) to advance time.

## Follow a path {#follow-a-path}

The car starts along the positive x-axis at 5 m/s. The path turns left after
8 metres. Use pure pursuit to steer into the bend while approaching 6 m/s.

```python
from shapely.geometry import LineString

from tactics2d.controller import PurePursuitController
from tactics2d.participant.trajectory import State

ego = State(frame=0, x=0, y=0, heading=0, speed=5.0, accel=0.0)
path = LineString([(0, 0), (8, 0), (8, 6)])
controller = PurePursuitController(min_pre_aiming_distance=10, target_speed=6)
steer, accel = controller.step(ego, path, wheel_base=2.637)

print(f"steer {steer:.3f} rad")
print(f"accel {accel:.2f} m/s²")
```

<div class="output-caption">Output</div>

```text
steer 0.154 rad
accel 0.15 m/s²
```

The controller measures the look-ahead distance from the **start of the line**.
Here the target lies 10 metres along the path at `(8, 2)`. On each subsequent
step, supply the remaining path starting at the car's current projection.
Use the vehicle's wheelbase in metres.

## Follow a lead vehicle {#car-following}

Reuse `ego` on a straight road. Compare the Intelligent Driver Model (IDM)
on an open road and with another car travelling at the same speed 8 metres ahead.

```python
from tactics2d.controller import IDMController

idm = IDMController(desired_speed=10)
lead = State(frame=0, x=8, y=0, heading=0, speed=5.0)
_, free = idm.step(ego)
_, following = idm.step(ego, leading_state=lead)

print(f"free {free:.2f} m/s²")
print(f"following {following:.2f} m/s²")
```

<div class="output-caption">Output</div>

```text
free 0.94 m/s²
following -0.47 m/s²
```

At 5 m/s the default time headway of 1.5 s and minimum spacing of 2 m give
a desired distance of 9.5 m for equal speeds. The controller brakes to open
the gap. Both calls return zero steering.

## Choose a controller {#choose-a-controller}

| Task | Controller | Input to `step()` after the ego state |
| --- | --- | --- |
| Track speed | `AccelerationController` | Optionally pass `front_state` for adaptive cruise control |
| Model car following | `IDMController` | Pass `leading_state` or omit it for free flow |
| Track a path and speed | `PurePursuitController` | Pass a Shapely `LineString`, optionally `wheel_base` and `front_state` |
| Tune feedback gains | `PIDController` | Use `target_speed` for longitudinal control and `target_heading` or `cross_track_error` for lateral control |

Call `PIDController.reset()` between episodes to clear the accumulated errors.
For a complete driving loop, see the [pure pursuit racing tutorial](../tutorial/racing_pure_pursuit_demo.ipynb).

::: tactics2d.controller
    options:
        heading_level: 2
        toc_label: Controller API
        members_order: [__all__, source]
        separate_signature: true
