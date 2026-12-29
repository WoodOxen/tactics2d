<div class="page-path">Python API <span>/</span> tactics2d.participant</div>

# 交通参与者 {#tactics2d.participant}

用状态和轨迹记录车辆、骑行者和行人在各个时刻的位置与运动。

[为 LimSim 构建轨迹](../tutorial/behavior_limsim_demo.ipynb)

## 交通参与者模板 <span id="_1"></span> {#templates-for-traffic-participants}

调用相应函数可查看[车辆](#tactics2d.participant.element.list_vehicle_templates){#_2}、[骑行者](#tactics2d.participant.element.list_cyclist_templates){#_3}和[行人](#tactics2d.participant.element.list_pedestrian_templates){#_4}的默认参数。

骑行者和行人构造时只用模板填补缺失的尺寸和运动限制。解析数据集时，各项尺寸（米）
优先使用实测值，其次使用数据集默认值，最后由参与者模板补齐。骑行者的轮廓由长宽决定，
行人的半径为宽度的一半。

有可用物理模型且启用校验时，`Vehicle.add_state` 先记录初始状态，再逐次校验状态转移。
物理模型拒绝转移时抛出 `RuntimeError`，已有轨迹和当前位姿保持不变。

## 重采样单条轨迹

- [Trajectory.resample](#tactics2d.participant.trajectory.Trajectory.resample) 使用左闭右开的毫秒时间窗。用 `track.frames` 检查缺帧。
- 静态障碍物的有效期包含两端。调用 [get_states](#tactics2d.participant.element.Obstacle.get_states) 时，用 `frames` 采样指定位姿，用 `frame_range` 筛选实际观测。

::: tactics2d.participant.trajectory
    options: {toc_label: 状态与轨迹 API}

::: tactics2d.participant.element
    options: {toc_label: 交通参与者 API}
