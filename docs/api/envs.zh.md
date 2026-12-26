<div class="page-path">Python API <span>/</span> tactics2d.envs</div>

# 仿真环境 {#simulation-environments}

用 `RacingEnv` 在生成的赛道上行驶，或用 `ParkingEnv` 将车辆驶入目标车位。
两个环境都采用 Gymnasium 的回合流程，提供自车及其周围环境的鸟瞰图。

## 在赛道上前进一步 {#racing-step}

分别为生成赛道的 NumPy 和管理回合的 Gymnasium 设置随机种子。离散动作 `104` 保持转向角为零，施加 0.5 m/s² 的加速度。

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

<div class="output-caption">运行结果</div>

```text
(200, 200, 3) uint8
100 NORMAL
False False
```

第一步将仿真时间推进了 100 毫秒。`reset()` 的第一个返回值是初始图像。
当前 `RacingEnv.step()` 的第一个返回值是传感器观测列表，从 `observations[0]` 读取图像。
每张图像为 200 × 200 像素，包含三个通道。

## 选择控制输入 {#control-input}

两个环境默认采用连续控制。传入 `float32` 数组，例如 `np.array([0.0, 0.5], dtype=np.float32)`。
第一个值是转向角，单位为弧度，第二个值是加速度，单位为 m/s²。执行前可用 `env.action_space.contains(action)` 检查动作。

| 环境 | 转向角（弧度） | 加速度（m/s²） |
| --- | --- | --- |
| `RacingEnv` | −0.5 到 0.5 | −4 到 2 |
| `ParkingEnv` | −0.524 到 0.524 | −2 到 2 |

在赛车环境中设置 `continuous=False` 后，11 个转向角和 13 个加速度组合成 143 个离散动作。
动作索引递增时，先依次遍历同一加速度下的转向角。

`ParkingEnv(continuous=False)` 的动作编号为 **0 到 4**。例如，`env.step(3)` 让车辆直线加速。

| 动作编号 | 转向角（弧度） | 加速度（m/s²） |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| 1 | −0.5 | 0 |
| 2 | 0.5 | 0 |
| 3 | 0 | 1 |
| 4 | 0 | −1 |

## 读取泊车目标 {#parking-target}

设置 `type_proportion=1.0` 只生成垂直车位，设置为 `0.0` 只生成平行车位。
`ParkingEnv.step()` 的第一个返回值直接给出图像。用 `info["lidar"]` 读取 360 个测距值，
用 `info["diff_position"]` 读取自车到车位中心的距离（米），用 `info["diff_heading"]` 读取目标航向角减去当前航向角的差值（弧度）。

## 结束回合 {#episode-end}

当 `terminated` 或 `truncated` 为真时，停止执行动作。任务完成时 `terminated` 为真。
如果回合被截断，可从 `info["scenario_status"]` 和 `info["traffic_status"]` 查看[具体原因](traffic.zh.md)。
在 `RacingEnv` 中，[驶出赛道](traffic.zh.md#lane-departure)时这两项分别为 `FAILED` 和 `OFF_LANE`，奖励为 −5。
调用 `reset()` 开始新回合，全部结束后调用 `close()`。

如需查看仿真过程，选择[显示模式](display.zh.md#display-backends)，并在每一步后调用 `env.render()`。

::: tactics2d.envs
    options:
        heading_level: 2
        toc_label: 仿真环境 API
        members_order: [__all__, source]
        separate_signature: true
