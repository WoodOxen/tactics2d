# Behavior models

All integrated behavior models implement the same two entry points:

```python
trajectories = model.predict(participants, map_, frame, agent_ids=None)
result = model.rollout(
    participants,
    map_,
    ego_id,
    start_frame=None,
    controlled_ids=None,
)
```

`frame` and `start_frame` are timestamps in milliseconds. `predict` returns a
trajectory for each modeled agent. `rollout` returns a `BehaviorRolloutResult`
with the common fields `ego_id`, `frames`, `controlled_ids`, `trajectories`,
`cycles`, and `metrics`. A concrete model may return a result subclass with
additional diagnostics and expose additional keyword-only rollout options.
`metrics` is `None` when a rollout mode does not calculate closed-loop metrics;
an absent metric must not be interpreted as a zero-valued measurement.

## Reading a rollout

- `start_frame` is the takeover timestamp for BITS and LimSim, and the origin
  of the scenario clock for SMART and InterSim. All timestamps use milliseconds.
- `requested_ids` contains the explicit request, or `None` for automatic selection.
  `committed_ids` lists participants with at least one executed prediction. This
  differs from InterSim's native `controlled_ids` / `relevant_ids`, which exclude
  ego and can include participants left on playback. InterSim exports
  `trajectories` for those neighbors. Read `poses[ego_id][:len(frames)]`
  for the ego path in world coordinates (x, y, z in meters and yaw in radians).
- `committed_from_ms` and `committed_until_ms` bound the executed predictions,
  excluding warmup and unexecuted plan suffixes. Both are `None` if no prediction
  was executed. `completed_steps` counts distinct simulation steps with at least
  one executed prediction, while `cycles` counts planning cycles. These values do
  not guarantee that every agent was predicted on every step.
- `termination_reason` is `completed` or `ego_collision` for normal completion
  or collision stops. SMART also reports `controlled_prediction_unavailable`
  when any explicitly requested agent is ineligible or lacks a full next interval. Use `frames`
  to bound joint playback: `poses` may contain recorded or planned states after
  the actual stop.

BITS and LimSim raise `ValueError` for missing controlled predictions rather
than repeating a pose to fill the remaining horizon. Both retain the predicted
heading (radians) during interpolation. LimSim automatically treats uncontrolled
vehicles as recorded background obstacles during rollout. Conflicts between
two background vehicles do not affect the score of a candidate plan. For one-shot
`predict` or `plan`, pass their IDs as `background_agent_ids` explicitly.

::: tactics2d.behavior
