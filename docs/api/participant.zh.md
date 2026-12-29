<div class="page-path">Python API <span>/</span> tactics2d.participant</div>

# 交通参与者 {#tactics2d.participant}

用状态和轨迹记录车辆、骑行者和行人在各个时刻的位置与运动。

[为 LimSim 构建轨迹](../tutorial/behavior_limsim_demo.ipynb)

## 交通参与者模板 <span id="_1"></span> {#templates-for-traffic-participants}

调用相应函数可查看[车辆](#tactics2d.participant.element.list_vehicle_templates){#_2}、[骑行者](#tactics2d.participant.element.list_cyclist_templates){#_3}和[行人](#tactics2d.participant.element.list_pedestrian_templates){#_4}的默认参数。

骑行者和行人构造时只用模板填补缺失的尺寸和运动限制。解析数据集时，各项尺寸（米）
优先使用实测值，其次使用数据集默认值，最后由参与者模板补齐。骑行者的轮廓由长宽决定，
行人的半径为宽度的一半。

启用 `verify=True` 时，若未提供物理模型且无法根据参与者参数创建模型，构造时会抛出 `ValueError`。
`add_state()` 和 `bind_trajectory()` 遇到不可行的状态转移都抛出 `RuntimeError`，并保留原轨迹。

## 重采样单条轨迹

- [Trajectory.resample](#tactics2d.participant.trajectory.Trajectory.resample) 使用左闭右开的毫秒时间窗。用 `track.frames` 检查缺帧。
- 静态障碍物的有效期包含两端。调用 [get_states](#tactics2d.participant.element.Obstacle.get_states) 时，用 `frames` 采样指定位姿，用 `frame_range` 筛选实际观测。

::: tactics2d.participant.trajectory
    options: {toc_label: 状态与轨迹 API}

::: tactics2d.participant.element
    options: {toc_label: 交通参与者 API}
