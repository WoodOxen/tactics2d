<div class="page-path">Python API <span>/</span> tactics2d.scenario</div>

# 独立场景制样 {#standalone-scenarios}

用原有数据集解析器读一次录制，离线生成互不重叠的样本。每个文件包含选定的参与者、轨迹、角色和可选地图。读取单个样本无需打开原始录制、索引或外部地图。

## 构建和读取一个窗口

将[解析器](dataset_parser.zh.md)返回的 `people, times` 传给 [ScenarioBuilder](#tactics2d.scenario.ScenarioBuilder)。
缺少地图时传 `None`。只有地图时直接构造 [Scenario](#tactics2d.scenario.Scenario)。

--8<-- "docs/api/scenario.md:window"

批量转换、标注和回放见[场景导出教程](../tutorial/scenario_export.zh.md)。

## 时间与批次

以 10 Hz 采样时，输入区间 `(0, 3900)` 包含 3900 毫秒的观测。4 秒输出窗为 `(0, 4000)`，不含 4000 毫秒。
需要在缺帧时保留原网格，重建时传 `(scene.frames[0], scene.frames[-1])`。省略区间则按实际观测推算。

对照 `scene.frames` 与 `actor.trajectory.frames` 检查缺帧，用 `interpolated_frames` 查看插值帧。
[重采样](participant.zh.md#tactics2d.participant.trajectory.Trajectory.resample)只在原始观测上保留逐帧尺寸与置信度。

同一录制跨批次沿用相同的 `recording_id` 和时间原点，便于 [validate_manifests](#tactics2d.scenario.validate_manifests) 检查重叠。
[导出](#tactics2d.scenario.ScenarioBuilder.export)失败可能留下部分文件，只有全部成功后才生成 `manifest.csv`。

## 参与者与地图

- ID 保留原类型。主车、目标、分组成员与 `include_ids` 在各窗都必须存在。逐窗选目标用 `target_selector`。
- [ParticipantFilter](#tactics2d.scenario.ParticipantFilter) 匹配解析器标签或小写类名，时长为可用状态数（含插值）除以 `fps`。
- 构造器提供独立的窗口副本。直接调用 [select](#tactics2d.scenario.ParticipantFilter.select) 会共享参与者。回调应只读且线程安全。
- [MapFilter](#tactics2d.scenario.MapFilter) 沿用[局部地图提取](map.zh.md)规则。被移除的关系见 `external_links`。用 [validate](#tactics2d.scenario.Scenario.validate) 检查缺帧、越界和拓扑。

## 文件格式

两种格式共用 `tactics2d.scenario/1`。可选字段 `map_boundary` 按 `(min_x, max_x, min_y, max_y)` 保存米制边界，旧文件缺少时由几何推算。`.tactics` 使用 gzip JSON 和 WKB 几何。`.pt` 以 `weights_only=True` 在 CPU 读取。任意 Python 对象、自定义地图扩展和模型运行状态需要另行适配。

元数据支持布尔、整数、Unicode 和 16、32、64 位浮点 NumPy 数组，保留空轴及完整形状。两种格式均拒绝对象数组、超出支持精度的浮点数和非有限数值，并报告字段名。

::: tactics2d.scenario
    options: {toc_label: 场景制样 API}
