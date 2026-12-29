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

--8<-- "docs/api/behavior.md:scenario"

时间使用[场景网格](../tutorial/scenario_export.zh.md)上的绝对毫秒。
预测默认使用样本目标。闭环仿真使用标注的主车或指定的 `ego_id`，受控参与者由 `controlled_ids` 单独指定。

::: tactics2d.behavior
    options: {toc_label: 行为模型 API}

--8<-- "docs/api/behavior.md:members"
