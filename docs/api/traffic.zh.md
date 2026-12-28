<div class="page-path">Python API <span>/</span> tactics2d.traffic</div>

# 交通场景 {#traffic-scenarios}

检测碰撞、驶出车道等事件。在[仿真环境](envs.zh.md)中，通过场景状态和交通状态判断回合结束的原因。

[判断泊车是否成功](../tutorial/train_parking_demo.ipynb)

## 回放录制数据

```python
from tactics2d.traffic import ScenarioReplay, ScenarioStatus

replay = ScenarioReplay(scene)
states = replay.get_observation()
while replay.scenario_status != ScenarioStatus.COMPLETED:
    states = replay.update()
```

观测按 ID 返回 `replay.frame` 时刻的独立状态副本，时间单位为绝对毫秒。移动参与者缺帧时不出现在当帧观测中。
静态障碍物在声明的有效期内持续可见，重置后也遵循这一规则。
向 `update` 传入下一帧的 `State` 可覆盖已标注主车的一步状态。用 `reset(start_time_ms=...)` 从网格点重新开始并清空历史。
地图与原场景共享，请按只读方式使用。回放期间交通状态为 `UNKNOWN`，事件检测需另行执行。

::: tactics2d.traffic
    options: {toc_label: 交通场景 API}

::: tactics2d.traffic.event_detection
    options: {toc_label: 事件检测 API}
