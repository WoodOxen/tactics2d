<div class="page-path">Python API <span>/</span> tactics2d.behavior</div>

# Behavior models {#behavior-models}

Use `predict()` to forecast trajectories from one frame and [`rollout()`](#tactics2d.behavior.BehaviorModelBase.rollout){#reading-a-rollout} to simulate several steps.

[LimSim](../tutorial/behavior_limsim_demo.ipynb) · [BITS](../tutorial/behavior_bits_demo.ipynb) · [InterSim](../tutorial/behavior_intersim_demo.ipynb) · [SMART](../tutorial/behavior_smart_demo.ipynb)

## Lane access {#vehicle-lane-access}

With a map, set `respect_lane_access=True` in [`InterSimConfig`](#tactics2d.behavior.intersim.config.InterSimConfig) or [`LimSimConfig`](#tactics2d.behavior.limsim.config.LimSimConfig) to apply [lane permissions](routing.md#lane-access) during prediction and rollout. This option is off by default.
The models use the vehicle’s `bus` or `emergency` access class when specified and `car` otherwise.

A vehicle stays in place if every lane at its starting position is closed to it. It stops before an exit if no successor is permitted.
LimSim also checks the target lane and the marking at the crossing before a lane change.

## Predict or roll out a scenario

```python
predictions = model.predict_scenario(scene, frame=2000)
result = model.rollout_scenario(scene, start_frame=2000)
```

Use absolute milliseconds. Prediction requires a grid point. Explicit `agent_ids` override
the sample targets, with the model's selection as fallback. Rollout uses the annotated
ego or a supplied `ego_id`. Choose `controlled_ids` separately. The model still determines
warmup, step length and horizon. See [scenario export](../tutorial/scenario_export.md).

For multi-frame prediction, `predict_batch` reads `agent_ids` once and uses the same IDs
for every frame, including when you pass a generator.

When constructing a rollout result, pass replay metadata such as `start_frame`
and `completed_steps` by keyword. LimSim's `trajectory` and `plans` still follow
`metrics` as positional arguments. The same convention applies when running
LimSim from a Python 3.9 source checkout with compatible dependencies.

::: tactics2d.behavior
    options: {toc_label: Behavior API}

::: tactics2d.behavior.limsim.config.LimSimConfig
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.behavior.limsim.model.LimSimBehaviorModel
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.behavior.bits.config.BitsConfig
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.behavior.bits.model.BitsBehaviorModel
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.behavior.intersim.config.InterSimConfig
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.behavior.intersim.model.InterSimBehaviorModel
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.behavior.smart.config.SmartConfig
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.behavior.smart.model.SmartBehaviorModel
    options: {heading_level: 3, show_root_full_path: false}
