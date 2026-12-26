<div class="page-path">Python API <span>/</span> tactics2d.envs</div>

# Simulation environments {#simulation-environments}

Use `RacingEnv` to follow a generated track or `ParkingEnv` to drive into a
target space. Both follow the Gymnasium episode loop and provide a bird's-eye
view of the ego vehicle.

## Take one step on a track {#racing-step}

Seed NumPy for track generation and Gymnasium for the episode. Discrete
action `104` keeps the wheels straight and applies 0.5 m/s² of acceleration.

```python
import numpy as np

from tactics2d.envs import RacingEnv

np.random.seed(7)
env = RacingEnv(render_mode="none", continuous=False)
try:
    initial_image, info = env.reset(seed=7)
    observations, reward, terminated, truncated, info = env.step(104)
    print(observations[0].shape, observations[0].dtype)
    print(info["state"].frame, info["scenario_status"].name)
    print(terminated, truncated)
finally:
    env.close()
```

<div class="output-caption">Output</div>

```text
(200, 200, 3) uint8
100 NORMAL
False False
```

The first step advances the car by 100 ms. `reset()` returns the initial
image directly as its first value. The current `RacingEnv.step()` returns a
list of sensor readings in that position, so read the image from
`observations[0]`. Each image has three channels and 200 × 200 pixels.

## Choose a control input {#control-input}

Both environments default to continuous control. Pass a `float32` array
such as `np.array([0.0, 0.5], dtype=np.float32)`. The first value is the
steering angle in radians and the second is acceleration in m/s². Use
`env.action_space.contains(action)` to check a command before applying it.

| Environment | Steering angle (rad) | Acceleration (m/s²) |
| --- | --- | --- |
| `RacingEnv` | −0.5 to 0.5 | −4 to 2 |
| `ParkingEnv` | −0.524 to 0.524 | −2 to 2 |

For racing with `continuous=False`, the 143 actions combine 11 steering
angles with 13 acceleration values. The steering angle changes fastest as
the index increases.

`ParkingEnv(continuous=False)` accepts actions **0 to 4**. For example,
`env.step(3)` accelerates with the wheels straight.

| Action | Steering angle (rad) | Acceleration (m/s²) |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| 1 | −0.5 | 0 |
| 2 | 0.5 | 0 |
| 3 | 0 | 1 |
| 4 | 0 | −1 |

## Read the parking target {#parking-target}

Set `type_proportion=1.0` for bay parking or `0.0` for parallel parking.
`ParkingEnv.step()` returns the image directly. Use `info["lidar"]` for the
360 range readings, `info["diff_position"]` for the distance to the target
center in metres and `info["diff_heading"]` for the target heading minus the
current heading in radians.

## End an episode {#episode-end}

Stop stepping when either `terminated` or `truncated` is true. Completion
sets `terminated`. For a truncated episode, inspect `info["scenario_status"]`
and `info["traffic_status"]` to find the [reason](traffic.md).
In `RacingEnv`, [leaving the track](traffic.md#lane-departure) sets
`FAILED` and `OFF_LANE` respectively and gives a reward of −5.
Call `reset()` for a new episode and `close()` when finished.

To watch a run, select a [display mode](display.md#display-backends) and
call `env.render()` after each step.

::: tactics2d.envs
    options:
        heading_level: 2
        toc_label: Environment API
        members_order: [__all__, source]
        separate_signature: true
