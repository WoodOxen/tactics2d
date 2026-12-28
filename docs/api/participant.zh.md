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

```python
track = trajectory.resample(time_range=(0, 4000), fps=10, max_gap_ms=100)
```

返回的轨迹与输入相互独立。时间网格由 `frame_grid(0, 4000, 10)` 生成，单位为绝对毫秒，右端点不包含在内。
插值只使用窗内两条观测，航向取最短转角。`max_gap_ms=0` 时只保留精确命中的观测。
可用 `track.frames` 检查缺帧。静态障碍物可通过 `Obstacle(static_time_range=(first, last), ...)`
声明位姿恒定的有效期，单位为毫秒，两端都包含。用 `get_states(frames=...)` 查询有效期内指定时刻的位姿。
传入 `frame_range` 时只返回实际记录的观测。

::: tactics2d.participant.trajectory
    options: {toc_label: 状态与轨迹 API}

::: tactics2d.participant.element
    options: {toc_label: 交通参与者 API}
