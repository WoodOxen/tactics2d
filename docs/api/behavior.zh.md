<div class="page-path">Python API <span>/</span> tactics2d.behavior</div>

# 行为模型 {#behavior-models}

用 `predict()` 从当前帧预测轨迹，用 [`rollout()`](#tactics2d.behavior.BehaviorModelBase.rollout){#reading-a-rollout} 连续推进多步仿真。

[LimSim](../tutorial/behavior_limsim_demo.ipynb) · [BITS](../tutorial/behavior_bits_demo.ipynb) · [InterSim](../tutorial/behavior_intersim_demo.ipynb) · [SMART](../tutorial/behavior_smart_demo.ipynb)

## 车道通行权限 {#vehicle-lane-access}

有地图时，在 [`InterSimConfig`](#tactics2d.behavior.intersim.config.InterSimConfig) 或 [`LimSimConfig`](#tactics2d.behavior.limsim.config.LimSimConfig) 中设置 `respect_lane_access=True`，让预测和闭环仿真遵守[车道通行权限](routing.zh.md#lane-access)。此选项默认关闭。
类型为 `bus` 或 `emergency` 的车辆使用对应权限，其余车辆使用 `car` 权限。

如果起点所在的车道都禁止该车通行，车辆会停在原地。没有可通行的后继车道时，车辆会在出口前停车。
LimSim 换道前还会检查目标车道和换道位置的标线。

## 场景预测与闭环仿真

```python
predictions = model.predict_scenario(scene, frame=2000)
result = model.rollout_scenario(scene, start_frame=2000)
```

时间使用绝对毫秒。预测时刻必须位于场景网格，优先使用显式 `agent_ids`，其次使用场景目标，两者均未指定时由模型选择。
闭环仿真默认使用已标注的主车，可通过 `ego_id` 覆盖。受控参与者由 `controlled_ids` 单独指定，预热、步长和时域沿用模型设置。
样本构建见[场景导出教程](../tutorial/scenario_export.zh.md)。

批量预测时，`predict_batch` 仅读取一次 `agent_ids`。即使传入生成器，每帧也会使用同一组 ID。

构造回放结果时，`start_frame`、`completed_steps` 等回放信息须用关键字传入。
LimSim 的 `trajectory` 和 `plans` 仍可作为位置参数依次放在 `metrics` 后面。
在已安装兼容依赖的 Python 3.9 环境中从源码运行 LimSim 时，调用方式相同。

::: tactics2d.behavior
    options: {toc_label: 行为模型 API}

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
