<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# 运动模型 {#motion-models}

用 `step()` 从当前[状态](participant.zh.md#record-states)推算若干毫秒后的状态。
模拟车辆转向时可选用单轨模型，模拟行人运动时可选用质点模型。

## 推算车辆状态 {#vehicle-step}

一辆汽车以 5 m/s 在直路上加速。指令要求的加速度为 3 m/s²，模型将其限制在 2 m/s² 以内。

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

<div class="output-caption">运行结果</div>

```text
100 ms
accel 2.0 m/s²
x 0.51 m, speed 5.2 m/s
```

经过 100 毫秒，车辆前进 0.51 米，车速增加 0.2 m/s。后两个返回值依次是实际施加的加速度和转向角。
[控制器](controller.zh.md#follow-a-path)先返回转向角，建议按参数名传入指令，如 `model.step(state, accel=accel, delta=steer)`。

- `lf` 和 `lr` 分别是车辆参考点到前轴和后轴的距离，单位为米，两者之和为轴距。
  也可加载[车辆模板](participant.zh.md#vehicle-pose)，调用 `car.build_physics_model()` 自动计算这两个参数。
- `interval` 是一次仿真推进的时长，`delta_t` 是模型内部的积分步长，二者的单位均为毫秒。转向角 `delta` 的单位为弧度。

## 推算行人位置 {#point-mass}

向 `PointMass` 传入沿地图坐标轴的加速度分量，单位为 m/s²。行人的初速度沿 x 轴正方向，大小为 1 m/s，随后沿 y 轴正方向加速半秒。

```python
from tactics2d.participant.trajectory import State
from tactics2d.physics import PointMass

walker = State(frame=0, x=0, y=0, vx=1.0, vy=0.0)
moved = PointMass().step(walker, accel=(0.0, 0.4), interval=500)

print(f"x {moved.x:.2f} m, y {moved.y:.2f} m")
print(f"vy {moved.vy:.2f} m/s")
```

<div class="output-caption">运行结果</div>

```text
x 0.50 m, y 0.05 m
vy 0.20 m/s
```

`PointMass.step()` 只返回一个 `State`。质点可以自由改变运动方向，需要考虑转弯半径时应使用单轨模型。

## 选择车辆模型 {#vehicle-models}

| 模型 | 用途 | 下一步需要保留的量 |
| --- | --- | --- |
| `SingleTrackKinematics` | 根据轴距和转向角跟踪路径 | 返回的状态 |
| `SingleTrackDynamics` | 模拟轮胎力和车辆横向运动 | 含横摆角速度和质心侧偏角的状态 |
| `SingleTrackDrift` | 模拟车轮转动及轮胎纵横向联合滑移 | 状态以及前、后轮角速度（rad/s） |

漂移模型在 `accel` 和 `delta` 前还需要传入 `omega_wf` 和 `omega_wr`。
它依次返回新状态、更新后的前轮角速度和后轮角速度、实际施加的加速度和转向角。

::: tactics2d.physics
    options:
        heading_level: 2
        toc_label: 动力学 API
        members_order: [__all__, source]
        separate_signature: true
