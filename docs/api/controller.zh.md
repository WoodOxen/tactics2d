<div class="page-path">Python API <span>/</span> tactics2d.controller</div>

# 车辆控制器 {#vehicle-controllers}

控制器读取当前[车辆状态](participant.zh.md#record-states)，依次返回转向角（弧度）和纵向加速度（m/s²）。
将这两条指令传给[车辆模型](physics.zh.md#vehicle-step)，即可计算下一时刻的状态。

## 跟踪路径 {#follow-a-path}

车辆以 5 m/s 沿 x 轴正方向行驶，前方 8 米处的路径向左转弯。用纯追踪控制器计算入弯转角，并将目标速度设为 6 m/s。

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

<div class="output-caption">运行结果</div>

```text
steer 0.154 rad
accel 0.15 m/s²
```

控制器从**折线起点**沿路径量取前视距离。这里的前视点位于路径上 10 米处，坐标为 `(8, 2)`。
后续每一步都应从车辆在路径上的当前投影点开始，传入剩余路径。轴距 `wheel_base` 的单位为米。

## 跟随前车 {#car-following}

沿用上例的 `ego`，比较智能驾驶员模型（IDM）在直路上的两种情况。第一次前方无车，第二次有一辆车在前方 8 米处同速行驶。

```python
from tactics2d.controller import IDMController

idm = IDMController(desired_speed=10)
lead = State(frame=0, x=8, y=0, heading=0, speed=5.0)
_, free = idm.step(ego)
_, following = idm.step(ego, leading_state=lead)

print(f"free {free:.2f} m/s²")
print(f"following {following:.2f} m/s²")
```

<div class="output-caption">运行结果</div>

```text
free 0.94 m/s²
following -0.47 m/s²
```

两车同速时，按 5 m/s 的车速、默认 1.5 秒的期望车头时距和 2 米的最小间距计算，期望车距为 9.5 米。
当前车距不足，控制器给出减速指令。两次调用返回的转向角均为零。

## 选择控制器 {#choose-a-controller}

| 任务 | 控制器 | 除自车状态外，传给 `step()` 的参数 |
| --- | --- | --- |
| 跟踪车速 | `AccelerationController` | 传入 `front_state` 启用自适应巡航 |
| 模拟跟车 | `IDMController` | 用 `leading_state` 指定前车，省略时按自由流行驶 |
| 同时跟踪路径和车速 | `PurePursuitController` | 传入 Shapely `LineString`，可另指定 `wheel_base` 和 `front_state` |
| 调节反馈增益 | `PIDController` | 纵向控制用 `target_speed`，横向控制用 `target_heading` 或 `cross_track_error` |

每轮仿真结束后可调用 `PIDController.reset()` 清空累积误差。
完整的控制循环见[纯追踪赛车教程](../tutorial/racing_pure_pursuit_demo.ipynb)。

::: tactics2d.controller
    options:
        heading_level: 2
        toc_label: 控制器 API
        members_order: [__all__, source]
        separate_signature: true
