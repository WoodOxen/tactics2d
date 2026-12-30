<div class="page-path">Python API <span>/</span> tactics2d.envs</div>

# Simulation environments {#simulation-environments}

Use Gymnasium to control a vehicle in a parking space or on a racing track.

In both environments, read `info["scenario_status"]` for `ScenarioStatus.NO_ACTION`,
`OUT_BOUND` or `TIME_EXCEEDED`. All three truncate the episode and leave
`info["traffic_status"]` at `TrafficStatus.NORMAL`. A collision or lane departure
has its own traffic status. Compare each field with its own enum because the
two enums share integer values. Reset clears the previous episode's motion history.

[Train a parking agent](../tutorial/train_parking_demo.ipynb) · [Drive a racing car](../tutorial/racing_pure_pursuit_demo.ipynb)

## Track a recorded vehicle

<!-- --8<-- [start:tracking] -->
```python
import numpy as np
from tactics2d.envs import ScenarioEnv

env = ScenarioEnv(scene, render_mode="rgb_array")
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
env.close()
```
<!-- --8<-- [end:tracking] -->

Annotate a vehicle with known dimensions, heading, speed and at least one later grid point.
The episode runs from its first state to the last grid point. Actions are steering in radians
and acceleration in m/s². Background traffic follows the recording. Read `ego` as
`[x, y, heading, speed]` in metres, radians and m/s. Match `positions` rows to
`info["participant_ids"]` and use `active` to ignore missing rows.

Reward is the negative ego position error in metres. A missing reference gives zero reward
and `info["position_error_m"] = None`. This tracking task has no collision or lane penalties.

::: tactics2d.envs
    options: {toc_label: Environment API}
