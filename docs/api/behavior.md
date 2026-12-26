<div class="page-path">Python API <span>/</span> tactics2d.behavior</div>

# Behavior models {#behavior-models}

Use `predict()` for a forecast at one timestamp. Use `rollout()` to execute
predictions, update the scene and plan again. Both take a dictionary of
[participants](participant.md) keyed by ID and a map. All frame timestamps
are in milliseconds.

## Predict a trajectory {#predict-trajectory}

Try LimSim on a single car travelling at 5 m/s. This example needs no map,
dataset or model weights. At 100 ms, predict three steps spaced 0.1 seconds apart.

```python
from tactics2d.behavior import LimSimBehaviorModel, LimSimConfig
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory

track = Trajectory(id_=7, fps=10)
for t in range(0, 501, 100):
    track.add_state(State(frame=t, x=5 * t / 1000, y=0, heading=0, speed=5))

participants = {7: Vehicle(7, "car", trajectory=track, length=4.5, width=1.8)}
model = LimSimBehaviorModel(LimSimConfig(horizon_steps=3, dt=0.1))
prediction = model.predict(participants, map_=None, frame=100, agent_ids=[7])
print(prediction[7].frames)
```

<div class="output-caption">Output</div>

```text
[200, 300, 400]
```

The result maps each modeled ID to its future trajectory. The first predicted
frame is 200 ms. Omit `agent_ids` to let the model select participants.
For multiple observation times, `predict_batch()` groups forecasts by frame.

## Run a closed-loop simulation {#closed-loop}

Keep the car from the previous example under model control for 400 ms.
The rollout replans as it advances, so it can execute more than the three
steps in the first prediction.

```python
result = model.rollout(
    participants, map_=None, ego_id=7, start_frame=100, controlled_ids=[7], horizon_ms=400
)
print(result.committed_ids)
print(result.committed_from_ms, result.committed_until_ms)
print(result.completed_steps, result.termination_reason)
```

<div class="output-caption">Output</div>

```text
[7]
200 500
4 completed
```

The car took four simulated steps, ending at 500 ms. Include the ego ID
when passing an explicit `controlled_ids` list. Each model accepts additional
keyword options for its rollout.

## Read the result {#reading-a-rollout}

Every model returns a `BehaviorRolloutResult` or a subclass with extra diagnostics.
Use `ego_id` and `frames` to identify the ego and the interval to replay.

| Question | Fields to read |
| --- | --- |
| Who was requested? | `requested_ids` holds the explicit selection, or `None` for automatic selection. |
| Who actually moved under model control? | `committed_ids` lists agents with at least one executed prediction. `controlled_ids` follows each model's convention. |
| When did predictions take effect? | `committed_from_ms` and `committed_until_ms` exclude warmup and unused plan steps. Both are `None` if nothing was executed. |
| How much ran? | `completed_steps` counts distinct steps with an executed prediction. `cycles` counts planning cycles. An agent may be absent from some steps. |
| Why did it stop? | `termination_reason` reports `completed`, `ego_collision` or a model-specific reason. `metrics=None` means that mode did not compute metrics. |

### Replay from takeover

[LimSim](../tutorial/behavior_limsim_demo.ipynb) and
[BITS](../tutorial/behavior_bits_demo.ipynb) take over at `start_frame`.
Read executed trajectories from `trajectories`. Both retain predicted headings
in radians when interpolating and raise `ValueError` on a missing controlled prediction.

LimSim uses uncontrolled vehicles as recorded obstacles during a rollout.
Conflicts between two background vehicles do not affect a candidate's score.
For a single `predict()` or `plan()` call, supply `background_agent_ids` explicitly.

### Replay on the scenario clock

[InterSim](../tutorial/behavior_intersim_demo.ipynb) and
[SMART](../tutorial/behavior_smart_demo.ipynb) use `start_frame` as the origin of
the scenario clock. Limit playback to `frames`, since `poses` can extend past the stop.

- InterSim's `controlled_ids` and `relevant_ids` exclude ego and can include
  neighbors on recorded playback. Their paths appear in `trajectories`.
  For ego, read `result.poses[result.ego_id][:len(result.frames)]` for world
  positions (x, y, z) in metres and yaw in radians.
- SMART reports `controlled_prediction_unavailable` if a requested agent is
  ineligible or lacks a complete prediction for the next interval.

## Give LimSim a route {#vehicle-lane-access}

The car from the first example starts on lane A at x = 0.5 m. Lane B
starts at x = 1.5 m. Use the [router](routing.md#lane-access) to select a
route open to cars, then pass the lane sequence to LimSim by vehicle ID.

```python
from shapely.geometry import LineString

from tactics2d.map.element import Lane, Map
from tactics2d.map.element.lane import link_lanes
from tactics2d.routing import Router

map_ = Map()
approach = Lane("A", subtype="driving", centerline=LineString([(-20, 0), (1.5, 0)]))
exit_lane = Lane("B", subtype="driving", centerline=LineString([(1.5, 0), (50, 0)]))
link_lanes(approach, exit_lane)
map_.add_lane(approach)
map_.add_lane(exit_lane)

start = participants[7].get_state(100).location
route = Router(participant="car").plan(map_, start, (40, 0))
print(route.lane_ids)
if not route.is_empty:
    future = model.predict(
        participants, map_, frame=100, agent_ids=[7], route_map={7: tuple(route.lane_ids)}
    )
    print(future[7].last_state.location)
```

<div class="output-caption">Output</div>

```text
['A', 'B']
(2.0, 0.0)
```

By 400 ms the car has entered lane B. Try changing B's subtype to
`"bicycle_lane"` and rerunning the example. The router returns an empty
lane list because the goal is too far from the only lane open to cars.
The `is_empty` check skips prediction in that case.

The router checks permissions when it builds the route. LimSim uses
`route_map` as a hint for lane matching and planning. It does not enforce
access rules on every predicted maneuver.

::: tactics2d.behavior
    options:
        heading_level: 2
        toc_label: Behavior API
        members_order: [__all__, source]
        separate_signature: true

::: tactics2d.behavior.limsim.config.LimSimConfig
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.behavior.limsim.model.LimSimBehaviorModel
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.behavior.bits.config.BitsConfig
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.behavior.bits.model.BitsBehaviorModel
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.behavior.intersim.config.InterSimConfig
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.behavior.intersim.model.InterSimBehaviorModel
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.behavior.smart.config.SmartConfig
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.behavior.smart.model.SmartBehaviorModel
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true
