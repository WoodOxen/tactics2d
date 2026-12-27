<div class="page-path">Python API <span>/</span> tactics2d.scenario</div>

# 独立场景制样 {#standalone-scenarios}

用原有数据集解析器读一次录制，离线生成互不重叠的样本。每个文件包含选定的参与者、轨迹、角色和可选地图。读取单个样本无需打开原始录制、索引或外部地图。

## 从解析器导出

下面的 `people, times` 来自 `parse_trajectory()`，`map_` 来自 `parse_map()`，没有地图时传 `None`。每份原始录制使用唯一且稳定的字符串 `recording_id`，同一录制分批处理时沿用同一个 ID 和时间原点。

```python
from tactics2d.scenario import (
    MapFilter, ParticipantFilter, Region, Scenario, ScenarioBuilder, validate_manifests,
)

builder = ScenarioBuilder(people, map_, times, recording_id="av2/recording-01")
manifest = builder.export(
    "samples", duration_s=4, fps=10, format="tactics", workers=2,
    ego_id="AV",
    region=lambda actors: Region.from_trajectory(actors["AV"].trajectory, buffer_m=15),
    participant_filter=ParticipantFilter(buffer_m=5),
    map_filter=MapFilter(buffer_m=10, topology_depth=1),
)
print(validate_manifests(manifest))
```

[可运行的 Argoverse 2 转换脚本](../tutorial/export_scenario.py) 接受一个包含单个 Parquet 和地图 JSON 的场景目录。安装项目后，在仓库根目录执行以下命令。导出目标必须为空目录或新目录。

```bash
python docs/tutorial/export_scenario.py "$AV2_SCENE" samples --workers 2
```

可选参数 `--format pt` 需要 PyTorch。`--config` 支持 TacticsNet 的 YAML 转换配置（需要 PyYAML）和研究用 JSON 配置。也可直接将配置字典传给 `builder.export_config(output_dir, config)`。

- YAML 读取 `data_processing.target_FPS`（Hz）、`scenario_time_length`（毫秒）、可选的 `target_frame_length` 和 `stride_ms`（毫秒）。帧周期须与帧率一致。
- JSON 使用 `sample_rate_hz` 和 `history_steps + future_steps` 计算总时长。10 Hz 下 10 + 30 步生成 4 秒，30 + 50 步生成 8 秒。忽略原配置中的数据路径、输出目录和模型参数。具体的历史、未来、训练集与测试集划分由使用者决定。

## 时间边界与核查

- 输入的 `times` 为首末观测的绝对毫秒时间戳（含末帧）。输出的 `time_range` 左闭右开。4 秒、10 Hz 的窗口 `[0, 4000)` 采样 0 至 3900 毫秒，下一窗从 4000 毫秒开始。非整数毫秒周期按相对起点的累计偏移向下取整。总时长需包含整数个采样周期。
- `windows()` 和 `export()` 默认步长等于时长，拒绝更小的 `stride_s`。当剩余时间无法容纳最后一个网格点时停止。参与者允许中途进出，`scene.frames` 是时间网格，单车实际观测见 `actor.trajectory.frames`。
- 插值仅取同一窗口内的两个观测点，默认间隔至多为一个源采样周期向上取整的毫秒数。未知源频率时只取精确匹配点。`max_gap_ms=0` 关闭插值。原始观测附带的逐帧长、宽、高（米）和置信度会随样本保存，插值帧不推断这些附加字段。无外推，插值时刻见 `interpolated_frames`。动态交通灯同时受窗口和原始录制截止时间约束。读取速度不会将派生值变成原始测量值。没有单独记录标量速度时，先对速度分量（m/s）插值，再计算速率。
- 单次 `build(start_time_ms=..., duration_s=..., fps=...)` 无状态。合并多批导出前调用 `validate_manifests(path_a, path_b)`，按录制 ID 检查区间，重叠时报告冲突行。它无法识别换名重复的录制、原始解析前的跨窗处理或用户自定义的任务划分。示例的 ROI 依据当前整窗轨迹，若有观测截止时间，可给 `Region.from_trajectory` 指定 `time_range`，同时限制参与者筛选依据。
- 空窗口、缺失必选 ID 或不安全的裁剪会中止导出。失败时可能留有部分样本，只有成功结束才发布 `manifest.csv`。清单按时间排序，包含录制、区间、帧数、人数、JSON 编码的角色和检查警告。

## 读取、标注与地图

```python
import csv

with manifest.open(encoding="utf-8", newline="") as f:
    first = next(csv.DictReader(f))
scene = Scenario.load(manifest.parent / first["file"])
scene.set_ego("AV")
scene.set_targets(["AV"])
scene.add_group("focus", ["AV"])
print(scene.ego.get_state(scene.ego.trajectory.first_frame).location)
print(scene.validate())
scene.visualize(labels=True)
scene.save("annotated.pt")  # 可改用 annotated.tactics
```

- `Scenario.participants` 保留原生参与者、`Trajectory` 和 `State`。位置单位为米，航向为弧度。整数 `1`、字符串 `"1"`、`"001"` 和 `"AV"` 分别保留，整数 `0` 也可作主车 ID。标注引用现有参与者，允许分组交叉。
- 制样时传入 `ego_id`、`target_ids`、`groups` 可保护必选对象。也可用 `target_selector(actors)` 返回目标 ID。参与者按中心点筛选，可选任一观测、全部已有观测或指定绝对毫秒时刻。保留入选者在该窗口内的完整可用轨迹。自定义回调应只读取输入，并发时须线程安全。
- 核心区支持矩形、多边形、圆形或轨迹缓冲区。默认 `select` 保留相交的完整地图要素，可按前驱、后继、左右邻接扩展。局部地图保持原始坐标，移除的车道关系记在 `external_links`。路口连接和交通规则随所选要素过滤。
- `MapFilter(mode="clip")` 仅支持可可靠恢复的单段几何，要求拓扑扩展深度为零。裁剪后，横向相邻车道必须仍有一段公共边界。同一 SUMO 道路上原本相邻的车道，若两侧边界独立生成，允许纵向重叠段内存在不超过 0.05 米的偏差。仅在端点接触或已分离的邻接关系移入 `external_links`。断裂、边界缺失、分段通行规则或无法匹配的轮廓会报错。存在有效显式中心线的原始自交车道可原样保留并报告警告，禁止精裁。使用 `validate()` 查看缺帧、越界和地图警告。
- 同一批次的局部地图提取复用空间索引和关联表。迭代期间请勿修改输入。按路口轮廓、交通灯位置和要素引用选取信号灯与路口。独立选中的标志或停止线也会带入通过 `ways` 引用它们的交通规则。`select` 保留规则引用的完整标线，`clip` 仅保留对已选标线的引用，并排除仅接触区域边缘的独立标线。OpenDRIVE 按实际行驶方向和分段车道连接判断通行关系。SUMO 局部地图仅保留沿后继关系通过指定途经车道及后续内部车道、最终到达出口的转向连接。路径中断时移除该连接。保留的路口可能没有完整转向连接。
- 元数据中的 NumPy 数组会保留空轴和完整形状。支持布尔、整数、浮点和 Unicode 数组，写入前会拒绝对象数组。
- 两种格式均通过可选字段 `map_boundary` 保存样本地图的实际边界，顺序为 `(min_x, max_x, min_y, max_y)`，单位为米。读取缺少该字段的旧样本时，仍依据地图几何计算边界。
- `.tactics` 使用 gzip 压缩的 JSON，几何用 WKB 表示。可选 `.pt` 使用相同的版本化数据记录，以 `weights_only=True` 在 CPU 读取。两者都使用 `tactics2d.scenario/1`，不直接加载旧版任意 Python 对象。自定义参与者、地图扩展和模型运行状态需要另行适配。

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
