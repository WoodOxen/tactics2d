<div class="page-path">Python API <span>/</span> tactics2d.scenario</div>

# 独立场景制样 {#standalone-scenarios}

用原有数据集解析器读一次录制，离线生成互不重叠的样本。每个文件包含选定的参与者、轨迹、角色和可选地图。读取单个样本无需打开原始录制、索引或外部地图。

## 构建和读取一个窗口

将[解析器](dataset_parser.zh.md)返回的参与者字典和时间区间作为 `people, times`。没有地图时传 `map_=None`。
下面使用主车 ID 为 `"AV"` 的 Argoverse 2 录制。

```python
from tactics2d.scenario import Scenario, ScenarioBuilder, validate_manifests

builder = ScenarioBuilder(people, map_, times, recording_id="av2/recording-01")
scene = builder.build(start_time_ms=times[0], duration_s=4, fps=10, ego_id="AV")
scene.save("example.tactics")
sample = Scenario.load("example.tactics")
```

[场景导出教程](../tutorial/scenario_export.zh.md)介绍批量转换、`export_config` 和标注。

## 时间与批次

- 输入范围包含首尾观测，单位为毫秒。场景采用左闭右开区间。4 秒、10 Hz 的首窗从 0 采至 3900 毫秒，下一窗从 4000 毫秒开始。时长须包含整数个周期，各采样偏移独立向下取整。
- `windows` 和 `export` 默认步长等于时长，拒绝更短步长。当最后一个网格点会超出输入范围时停止。`scene.frames` 是完整网格，单车实际观测见 `actor.trajectory.frames`。
- [轨迹重采样](participant.zh.md)只在窗内插值，默认最大间隔为源周期向上取整的毫秒数。源频率未知时默认只取精确观测。`max_gap_ms=0` 关闭插值。逐帧尺寸和置信度仅保留在原始观测上。未记录速率时，由插值后的速度分量计算。插值时刻见 `interpolated_frames`。
- 每份录制使用唯一且稳定的 `recording_id` 和时间原点。单次 `build` 无状态。用 `validate_manifests(path_a, path_b)` 按录制检查跨批次时间重叠。导出目录应为空或尚未创建。空窗口、缺失必选对象和不支持的裁剪均会中止导出。可能留下部分文件，只有全部成功后才生成按时间排序的 `manifest.csv`。

## 参与者与地图

- 整数 `0`、字符串 `"0"` 和 `"001"` 是不同 ID。主车、目标、分组成员和 `include_ids` 在各窗都必须存在且不能排除。固定目标和分组可用一次性迭代器，在批次开始时读取一次。逐窗选择可用 `target_selector(actors)`，它接收筛选前的窗内副本。
- `ParticipantFilter.matches_type(actor)` 仅检查解析器给出的类型标签或小写类名是否在 `types` 中。未设置 `types` 时返回 `True`。
- `ParticipantFilter.select` 依据参与者中心点匹配任一观测、全部观测或指定毫秒时刻，入选后保留整窗可用轨迹。位置使用米，航向使用弧度。并行导出时回调应线程安全，批次内请勿修改源对象。
- `MapFilter` 沿用[局部地图提取](map.zh.md)规则。默认 `select` 保留完整要素，`clip` 仅裁剪可恢复的连续几何。各窗口共用源地图索引。信号状态同时受场景窗口和录制结束时刻限制。被移除的车道关系见 `external_links`。用 `validate()` 查看缺帧、越界和地图诊断。

## 文件格式

两种格式共用 `tactics2d.scenario/1`。可选字段 `map_boundary` 按 `(min_x, max_x, min_y, max_y)` 保存米制边界，旧文件缺少时由几何推算。`.tactics` 使用 gzip JSON 和 WKB 几何。`.pt` 以 `weights_only=True` 在 CPU 读取。任意 Python 对象、自定义地图扩展和模型运行状态需要另行适配。

元数据支持布尔、整数、Unicode 和 16、32、64 位浮点 NumPy 数组，保留空轴及完整形状。两种格式均拒绝对象数组、超出支持精度的浮点数和非有限数值，并报告字段名。

::: tactics2d.scenario
    options: {toc_label: 场景制样 API}
