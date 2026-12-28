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

[场景导出教程](../tutorial/scenario_export.zh.md)介绍批量转换、`export_config`、标注与回放。

## 时间与批次

两处 `time_range` 均使用绝对毫秒。以 10 Hz 采样的 4 秒窗口为例。

- `ScenarioBuilder(..., time_range=(0, 3900))` 的输入包含首尾观测。
- `scene.time_range` 为 `(0, 4000)`，不含右端点。最后一帧为 3900 毫秒，下一窗从 4000 毫秒开始。

用 `scene.participants` 重新构建时，可省略 `time_range`，由轨迹推断实际观测范围。
若首尾缺帧但仍需保留原网格范围，请传入 `time_range=(scene.frames[0], scene.frames[-1])`。
直接传入 `scene.time_range` 会让构建器把下一窗的起点也算作可采样时刻。

- 时长须包含整数个周期，各采样偏移独立向下取整。
- `windows` 和 `export` 默认步长等于时长，拒绝更短步长。当最后一个网格点会超出输入范围时停止。`scene.frames` 是完整网格，单车可用帧见 `actor.trajectory.frames`。
- [轨迹重采样](participant.zh.md)只在窗内插值，默认最大间隔为源周期向上取整的毫秒数。源频率未知时默认只取精确观测。`max_gap_ms=0` 关闭插值。逐帧尺寸和置信度仅保留在原始观测上。未记录速率时，由插值后的速度分量计算。插值时刻见 `interpolated_frames`。
- 每份录制使用唯一且稳定的 `recording_id` 和时间原点。单次 `build` 无状态。用 `validate_manifests(path_a, path_b)` 按录制检查跨批次时间重叠。导出目录应为空或尚未创建。空窗口、缺失必选对象和不支持的裁剪均会中止导出。可能留下部分文件，只有全部成功后才生成按时间排序的 `manifest.csv`。

## 参与者与地图

- 整数 `0`、字符串 `"0"` 和 `"001"` 是不同 ID。主车、目标、分组成员和 `include_ids` 在各窗都必须存在且不能排除。固定目标和分组可用一次性迭代器，在批次开始时读取一次。逐窗选择可用 `target_selector(actors)`，它接收筛选前的窗内副本。
- `ParticipantFilter.types` 匹配解析器给出的类型标签或小写类名。空间筛选按参与者中心点匹配任一可用帧、全部可用帧或指定的绝对时刻 `reference_time_ms`，入选后保留整窗可用轨迹。`min_duration_s` 按可用状态数（含插值状态）除以 `fps` 计算。

将筛选器传给 `ScenarioBuilder` 可获得独立的窗口副本。对已采样的窗口，也可以直接调用 `ParticipantFilter.select` 筛选参与者。

```python
from tactics2d.scenario import ParticipantFilter

policy = ParticipantFilter(types=("vehicle",))
selected = policy.select(scene.participants, region=None, required=set(), fps=scene.fps)
```

`region` 接受多边形或多重多边形，传 `None` 跳过空间筛选。`required` 是必选 ID 集合，无必选对象时传 `set()`。
`fps` 是窗口采样频率（Hz），须大于零。返回的新字典和 `custom_filter` 回调都引用传入的参与者，请只读使用。
位置使用米，航向使用弧度。并行导出时回调应线程安全。

`MapFilter` 沿用[局部地图提取](map.zh.md)规则。默认 `select` 保留完整要素，`clip` 仅裁剪可恢复的连续几何。各窗口共用源地图索引。信号状态同时受场景窗口和录制结束时刻限制。被移除的车道关系见 `external_links`。用 `validate()` 查看缺帧、越界和地图诊断。

## 文件格式

两种格式共用 `tactics2d.scenario/1`。可选字段 `map_boundary` 按 `(min_x, max_x, min_y, max_y)` 保存米制边界，旧文件缺少时由几何推算。`.tactics` 使用 gzip JSON 和 WKB 几何。`.pt` 以 `weights_only=True` 在 CPU 读取。任意 Python 对象、自定义地图扩展和模型运行状态需要另行适配。

元数据支持布尔、整数、Unicode 和 16、32、64 位浮点 NumPy 数组，保留空轴及完整形状。两种格式均拒绝对象数组、超出支持精度的浮点数和非有限数值，并报告字段名。

## 离线检查

```python
scene = Scenario.load("scene_0.tactics")
quality = scene.quality()
print(quality.coverage, quality.observed_coverage, quality.interpolation_fraction)
scene.inspect_html("inspection.html")
```

浏览器打开生成的 HTML 即可逐帧播放、缩放、拖动、点击参与者或时间条。没有状态的时刻会留空，轨迹线在缺口处断开。文件内嵌轨迹、角色、地图轮廓和警告，分享时应视同场景数据。

- `coverage` 按网格时刻计数，有任一参与者状态就计入。`observed_coverage` 要求至少一个状态没有被当前制样器标为插值。上游已做过的插值无法追溯。
- `interpolation_fraction` 以全部参与者状态为分母。`complete_tracks` 统计覆盖所有网格时刻的参与者，包含插值。
- 无地图时车道数为 `None`。越界统计使用地图外包矩形，不能据此判断车辆是否在车道内。

## 按参与者筛选窗口

默认保留所有成功构建的窗口。下面的阈值仅示范用法。对单个场景可先调用
`evaluate`，批量导出时再传入同一组规则。

```python
from tactics2d.scenario import QualityRules

rules = QualityRules(
    scope="ego", min_coverage=0.9, min_observed_coverage=0.4,
    min_continuous_frames=20, max_speed_mps=60, max_accel_mps2=12,
    min_lane_fraction=0.8, proximity_m=15, min_proximity_frames=5,
)
result = rules.evaluate(scene)
print(result.accepted, result.missing_role, result.tracks)
manifest = builder.export(
    "screened", ego_id="AV", duration_s=4, fps=10, quality_rules=rules,
)
```

- `scope` 可选主车 `ego`、所有目标 `targets`（默认）或全部参与者 `all`。每条选中轨迹都须通过。缺少指定角色或无法计算所需指标时判为未通过。构建时显式指定的必选 ID 不存在仍会报错。
- 轨迹覆盖率以整个窗口的帧数为分母。仅 `min_observed_coverage` 排除本次制样产生的插值。连续帧、运动和近邻统计都包含插值，遇到缺帧即断开。
- 峰值速度（m/s）由相邻位置差分得到。峰值加速度（m/s²）取连续两段速度矢量之差的模除以两段中点的实际时间差，至少需要三帧。车道覆盖率按已有位置中心落在有效车道多边形内或边界上的比例计算，自交轮廓不参与匹配。
- 近邻计数要求与同一参与者连续保持指定距离（米）以内，仅作为潜在交互的线索。近邻和车道匹配仅在配置相应条件后计算。
- `limit` 限制候选窗口数。每个窗口的时间、规则、测量值和失败项按顺序写入 `screening.jsonl`。只有通过的窗口写入样本和清单，时间轴保持不变。若全部被拒绝，则保留审计记录并抛出 `ValueError`。

## 批量制样与性能测试

`builder.export(..., limit=100)` 最多生成前 100 个完整窗口，省略上限时处理整份录制。新清单在原有列之后附加质量计数和 `sample_bytes`，不改变样本文件格式。以下示例在临时目录制样，按清单逐个读回，核对场景标识、时间范围、帧数和人数，结束或异常时清理自己的临时文件。

```python
from tactics2d.scenario import benchmark_export

result = benchmark_export(builder, duration_s=4, fps=10, workers=1, limit=100)
print(result.samples_per_second, result.load_p95_ms, result.sample_bytes)
```

导出计时包含构建、校验、保存和清单写入，不含原始解析。读回为顺序加载，可能命中系统缓存。P95 取排序后第 ⌈0.95 × N⌉ 项。字节数不含清单。线程数应在目标设备上实测。
[highD 基准脚本](../tutorial/benchmark_scenario.py) 接受含 `map` 与 `trajectory_sample` 的父目录。

```bash
python docs/tutorial/benchmark_scenario.py "$SAMPLE_ROOT" --workers 1 2 4 --repeat 3
```

### 并行与批量读取

`export` 默认在当前进程内使用一个工作单元。多个工作单元默认使用线程。CPU 密集的离线制样可试用
`backend="process", workers=4`。所有模式均按原始窗口顺序写清单。进程模式使用系统默认的进程启动方式，
建议在独立脚本的 `if __name__ == "__main__":` 入口运行。使用 spawn 时，每个进程都要接收一份录制，
请评估内存开销，并将回调定义为模块顶层函数。交互式环境和匿名函数建议使用默认模式。

`Scenario.save` 与 `builder.export` 都支持用 `compression_level` 调整 `.tactics` 的 gzip 级别
（0 到 9，默认 9），不适用于 `.pt`。以下命令先逐个读回，再按每批 16 个样本复读。
`batch_samples_per_second` 计入分批加载与样本校验，不含目录构建，可能命中缓存。
`bytes_per_sample` 只统计样本文件。请在实际录制与存储设备上比较速度和占用空间。

```bash
python docs/tutorial/benchmark_scenario.py "$SAMPLE_ROOT" --backend process --workers 1 2 4 --batch-size 16 --repeat 3
```

`iter_batches` 复用检索条件，按清单顺序返回场景列表，保留末尾不足一批的样本。
`workers` 控制读取线程数，默认 1。只预取有限数量的文件。清单索引仍驻留在内存中。

```python
from tactics2d.scenario import ScenarioCatalog

catalog = ScenarioCatalog("samples/manifest.csv")
for batch in catalog.iter_batches(16, workers=2, require_lanes=True):
    print([scene.id_ for scene in batch])
```

## 本地检索和分发

`ScenarioCatalog` 先按录制 ID 审计跨清单重叠，再在内存中索引清单行。查询不会解码场景。可按录制 ID、主车 ID、参与者数、原始观测覆盖率和是否有车道筛选。缺少质量字段的旧清单支持基础查询，使用质量条件时会明确报错。

单条加载、批量读取和 ZIP 打包都会核对清单中的角色、时间、帧数、参与者数、观测覆盖率和车道数。检索只读清单，无法发现被旧指标排除的文件。重新标注或覆盖文件后，请先更新清单再检索。这些检查不逐个比较坐标，也不提供文件校验和。

下面的阈值只是调用示例，项目不预设训练准入条件。打包会逐个加载并核对场景，按顺序重命名以避免不同录制文件同名，附上新的清单。解压后可直接用新清单检索。目标须为新文件。

```python
from tactics2d.scenario import ScenarioCatalog

catalog = ScenarioCatalog("samples/manifest.csv")
filters = dict(ego_id="AV", min_observed_coverage=0.9, require_lanes=True)
matches = list(catalog.search(**filters))
if matches:
    first = matches[0].load()
    catalog.pack("selected.zip", **filters)
```

## 可选的 SUMO 回放示例

[TraCI 示例](../tutorial/replay_scenario.py) 仅用于本地、独立的 SUMO 仿真进程，需安装 SUMO 和 Python 的 traci 包。每个 `--vehicle` 传入一个 JSON 数组，依次为原始 ID、SUMO 边 ID 和车道索引。要求车辆全程在同一车道、轨迹完整且帧间隔为整数毫秒。车辆中心按车身半长移到前保险杠，航向从数学弧度转换为从北顺时针的角度。

下面的参数仅示范 highD 01 第一窗与一份特定的双向直线路网，Y 偏移是为这两辆车的接口验证选取的近似值。使用前须独立确认坐标轴、平移量和路网映射。示例强制设置位置和速度，逐帧核对回读值。通过只能证明指令执行一致，无法证明真实地图配准或交通行为有效。

```bash
python docs/tutorial/replay_scenario.py scene_40.tactics highD_2.net.xml \
  --vehicle '[2,"1_main_0",0]' --vehicle '[3,"2_main_0",1]' --offset 0 41.4
```

::: tactics2d.scenario
    options: {toc_label: 场景制样 API}
