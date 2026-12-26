<div class="page-path">Python API <span>/</span> tactics2d.traffic</div>

# 交通场景 {#traffic-scenarios}

用 `ScenarioStatus` 表示场景的运行或结束状态，用 `TrafficStatus` 说明自车遇到了什么情况。
在 [Gymnasium 仿真环境](envs.zh.md)中，每一步都可以从 `info` 读取这两项状态。

## 检测车辆碰撞 {#detect-collision}

用 `(x, y, yaw, length, width)` 表示车辆的有向包围盒。中心坐标和长宽的单位为米，航向角的单位为弧度。
下例中两辆车的车长都是 4 米，车身中心仅相距 3 米。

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

<div class="output-caption">运行结果</div>

```text
FAILED COLLISION_DYNAMIC
```

`DynamicCollision.update()` 返回布尔值。示例将碰撞判为场景失败，并单独记录失败原因。
检测静态障碍物时，将带有 `geometry` 属性的对象列表传给 `StaticCollision`，再把自车轮廓的 Shapely 多边形传给 `update()`。

## 限制回合步数 {#step-limit}

每个仿真步调用一次 `TimeExceed.update()`。当步数上限为 2 时，第 3 次调用才会触发超时。

```python
from tactics2d.traffic.event_detection import TimeExceed

limit = TimeExceed(max_step=2)
print([limit.update() for _ in range(3)])
limit.reset()
print(limit.update())
```

<div class="output-caption">运行结果</div>

```text
[False, False, True]
False
```

检测器按调用次数计数。例如，每步推进 100 毫秒时，10 秒的时限对应 `max_step=100`。

## 检测车身越界 {#lane-departure}

用 `detector = OffLane()` 创建检测器。加载地图或修改车道几何后，调用 `detector.reset(map_.lanes)` 合并车道覆盖区域。
每步调用 `detector.update(car.get_pose())`，只要车身有一部分超出合并区域就返回 `True`。
跨过相邻赛道块的接缝或刚好贴着外沿都算在路内。

没有轮廓的车道不参与合并。如果没有可用的车道区域，检测器保持停用。
要计算超出路面的面积占比，参见[车身越界比例](geometry.zh.md#surface-coverage)。

## 管理场景 {#scenario-manager}

自定义场景时，实现 `ScenarioManager` 的四个方法。

- `reset()` 准备地图和[交通参与者](participant.zh.md)，并为新回合重置事件检测器。
- `update()` 执行动作，将交通参与者的状态向前推进 `step_size` 毫秒。
- `check_status()` 检测事件，返回场景状态和交通状态。比较状态值时，分别使用对应的枚举类型。
- `render()` 用选定的[渲染后端](display.zh.md#display-backends)显示当前场景。

::: tactics2d.traffic
    options:
        heading_level: 2
        toc_label: 交通场景 API
        members_order: [__all__, source]
        separate_signature: true

::: tactics2d.traffic.event_detection
    options:
        heading_level: 2
        toc_label: 事件检测 API
        members_order: [__all__, source]
        separate_signature: true
