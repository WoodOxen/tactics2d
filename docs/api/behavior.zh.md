<div class="page-path">Python API <span>/</span> tactics2d.behavior</div>

# 行为模型 {#behavior-models}

用 `predict()` 从某个时刻预测未来轨迹。用 `rollout()` 执行预测、更新场景并再次规划。
两者都接收按 ID 索引的[交通参与者](participant.zh.md)字典和地图。帧时间戳的单位为毫秒。

## 预测车辆轨迹 {#predict-trajectory}

用 LimSim 预测一辆以 5 米/秒行驶的小汽车。这个例子无需地图、数据集或模型权重。从 100 毫秒开始预测未来三步，步长为 0.1 秒。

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

<div class="output-caption">运行结果</div>

```text
[200, 300, 400]
```

返回的字典按参与者 ID 保存预测轨迹，第一帧预测对应 200 毫秒。省略 `agent_ids` 时，由模型选择参与者。
如需从多个时刻分别预测，`predict_batch()` 会按起始帧组织结果。

## 运行闭环仿真 {#closed-loop}

沿用上例，让模型接管车辆 400 毫秒。仿真过程中会重新规划，因此实际执行步数可以超过首次预测的三步。

```python
result = model.rollout(
    participants, map_=None, ego_id=7, start_frame=100, controlled_ids=[7], horizon_ms=400
)
print(result.committed_ids)
print(result.committed_from_ms, result.committed_until_ms)
print(result.completed_steps, result.termination_reason)
```

<div class="output-caption">运行结果</div>

```text
[7]
200 500
4 completed
```

车辆执行了四步，最后一帧为 500 毫秒。显式传入 `controlled_ids` 时，列表中要包含自车 ID。
各模型还可以通过关键字参数配置闭环仿真。

## 解读仿真结果 {#reading-a-rollout}

各模型返回 `BehaviorRolloutResult` 或带有额外诊断信息的子类。用 `ego_id` 确认自车，用 `frames` 确定回放范围。

| 想了解的内容 | 对应字段 |
| --- | --- |
| 请求控制了谁 | `requested_ids` 保存指定的参与者，自动选择时为 `None`。 |
| 实际控制了谁 | `committed_ids` 列出至少执行过一次预测的参与者。`controlled_ids` 的含义因模型而异。 |
| 预测何时生效 | `committed_from_ms` 和 `committed_until_ms` 排除预热和未执行的规划片段。未执行预测时两者均为 `None`。 |
| 仿真推进了多少步 | `completed_steps` 统计至少执行了一次预测的时间步，`cycles` 统计规划轮次。不同参与者可能只执行了其中一部分。 |
| 仿真为何结束 | `termination_reason` 记录正常完成 `completed`、自车碰撞 `ego_collision` 或模型特有的结束原因。`metrics=None` 表示该模式未计算指标。 |

### 从接管时刻回放

[LimSim](../tutorial/behavior_limsim_demo.ipynb) 和 [BITS](../tutorial/behavior_bits_demo.ipynb) 从 `start_frame` 开始接管。
用 `trajectories` 读取实际执行的轨迹。两者在插值时保留预测航向角（弧度），缺少受控车辆的预测时会抛出 `ValueError`。

LimSim 闭环仿真时让未接管的车辆沿记录轨迹行驶，并将其视为背景障碍物。两辆背景车之间的冲突不影响候选方案的评分。
单独调用 `predict()` 或 `plan()` 时，用 `background_agent_ids` 指定背景车辆。

### 按场景时间回放

[InterSim](../tutorial/behavior_intersim_demo.ipynb) 和 [SMART](../tutorial/behavior_smart_demo.ipynb) 将 `start_frame` 作为场景计时起点。
`poses` 可能保留结束时刻之后的位姿，回放时应以 `frames` 为准。

- InterSim 的 `controlled_ids` 和 `relevant_ids` 不含自车，可能包含沿记录轨迹回放的邻车。`trajectories` 保存这些邻车的轨迹。
  要读取自车的世界坐标（x、y、z，单位为米）和航向角（弧度），取 `result.poses[result.ego_id][:len(result.frames)]`。
- SMART 中，如果指定的参与者不满足预测条件，或缺少下一时段的完整预测，结束原因为 `controlled_prediction_unavailable`。

## 为 LimSim 指定路线 {#vehicle-lane-access}

第一个例子中的小汽车从车道 A 上 x = 0.5 米处出发，车道 B 从 x = 1.5 米处开始。
先用[路由规划器](routing.zh.md#lane-access)选出小汽车可以通行的路线，再按车辆 ID 将车道序列传给 LimSim。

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

<div class="output-caption">运行结果</div>

```text
['A', 'B']
(2.0, 0.0)
```

到 400 毫秒时，车辆已经进入车道 B。试着把 B 的 `subtype` 改为 `"bicycle_lane"` 后重新运行。
此时只有车道 A 允许小汽车通行，但它离终点太远，因此路由规划器返回空的车道列表。
示例通过 `is_empty` 判断是否跳过预测。

路由规划器在选取路线时检查通行权限。LimSim 在匹配车道和规划轨迹时会参考 `route_map`，
但不会逐一检查预测动作是否符合通行规则。

::: tactics2d.behavior
    options:
        heading_level: 2
        toc_label: 行为模型 API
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
