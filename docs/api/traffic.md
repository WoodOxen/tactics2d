<div class="page-path">Python API <span>/</span> tactics2d.traffic</div>

# Traffic scenarios {#traffic-scenarios}

Use `ScenarioStatus` to report how a scenario ended and `TrafficStatus` to
describe what happened to the ego vehicle. In a [Gymnasium environment](envs.md),
read both values from `info` after each step.

## Detect a collision {#detect-collision}

Represent each vehicle as `(x, y, yaw, length, width)`. The center coordinates
and dimensions are in metres and the heading is in radians. Here the two cars
are 4 metres long and their centers are only 3 metres apart.

```python
from tactics2d.traffic import ScenarioStatus, TrafficStatus
from tactics2d.traffic.event_detection import DynamicCollision

ego = (0.0, 0.0, 0.0, 4.0, 2.0)
other = (3.0, 0.0, 0.0, 4.0, 2.0)
collision = DynamicCollision().update(ego, [other])

scenario, traffic = ScenarioStatus.NORMAL, TrafficStatus.NORMAL
if collision:
    scenario, traffic = ScenarioStatus.FAILED, TrafficStatus.COLLISION_DYNAMIC

print(scenario.name, traffic.name)
```

<div class="output-caption">Output</div>

```text
FAILED COLLISION_DYNAMIC
```

`DynamicCollision.update()` returns a boolean. The example treats a collision
as a failed scenario and records the cause separately. For fixed obstacles,
pass objects with a `geometry` attribute to `StaticCollision` and check the
ego vehicle's Shapely polygon with `update()`.

## Limit the episode length {#step-limit}

Call `TimeExceed.update()` once per simulation step. With a budget of two
steps, the third call exceeds the limit.

```python
from tactics2d.traffic.event_detection import TimeExceed

limit = TimeExceed(max_step=2)
print([limit.update() for _ in range(3)])
limit.reset()
print(limit.update())
```

<div class="output-caption">Output</div>

```text
[False, False, True]
False
```

The detector counts calls. For a simulation that advances by 100 ms per step,
a 10-second budget corresponds to `max_step=100`.

## Detect a lane departure {#lane-departure}

Call `detector = OffLane()` and `detector.reset(map_.lanes)` when loading a
map or changing lane geometry. Each step, `detector.update(car.get_pose())`
returns `True` if any part of the footprint extends beyond the combined lane
surface. Crossing a seam between tiles or touching the outer edge is allowed.

Lanes without an outline contribute no area. With no lane surface, detection
is inactive. To measure how far the vehicle has strayed, calculate the
[fraction of its footprint outside the road](geometry.md#surface-coverage).

## Manage a scenario {#scenario-manager}

To define a scenario, implement the four methods of `ScenarioManager`.

- In `reset()`, prepare the map and [participants](participant.md) and reset
  the detectors for the new episode.
- In `update()`, apply the action and advance the participants by `step_size`
  milliseconds.
- In `check_status()`, evaluate events and return the scenario and traffic
  statuses. Keep the two enum types separate when comparing values.
- In `render()`, display the current state using the chosen
  [display backend](display.md#display-backends).

::: tactics2d.traffic
    options:
        heading_level: 2
        toc_label: Traffic API
        members_order: [__all__, source]
        separate_signature: true

::: tactics2d.traffic.event_detection
    options:
        heading_level: 2
        toc_label: Event detection API
        members_order: [__all__, source]
        separate_signature: true
