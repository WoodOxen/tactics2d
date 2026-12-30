<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# 数据解析 {#dataset-parsers}

读取数据集中的轨迹和地图，[将交通参与者的轨迹与车道匹配](routing.zh.md#recorded-routes)。

[支持的数据集](../dataset_support/index.zh.md) · [可视化轨迹与地图](../tutorial/dataset_visualization.ipynb)

## 将解析结果交给场景构造器

`parse_trajectory()` 返回 [`TrajectoryParseResult`](#tactics2d.dataset_parser.TrajectoryParseResult)。可以直接读取 `result.participants` 和
`result.time_range`，也可以用 `people, times = result` 解包，再调用
[`ScenarioBuilder(people, map_, times)`](scenario.zh.md)。字典键与参与者 ID 一致。
时间区间使用毫秒，包含首尾时间戳。空窗口返回 `({}, (inf, -inf))`，构建场景前应先检查筛选结果。

支持时间筛选的解析器统一使用 `time_range=(start_ms, end_ms)`，包含两个端点。
Argoverse 2 和 WOMD 整段读取场景。WOMD 可通过 `scenario_id` 选取场景，
并接受 `dataset` 迭代器或 `file` 和 `folder` 参数。

- DLP 统一使用源 token 作为字典键、参与者 ID 和轨迹 ID。静态障碍物带有录制有效期，后续窗口仍能选中。
  解析后的 `parser.frame_ids` 列出选中帧的毫秒时间戳，包含没有移动参与者的帧。
  连续读取多个时间窗时，可复用同一个 `DLPParser`。首次读取非空时间窗会为整段录制建立索引，
  即使只读短窗也有时间和内存开销。切换录制或改动帧文件、实例文件后，索引会失效。
  每次返回的参与者和状态相互独立。
- NGSIM 使用整数 ID。筛选区间和返回区间统一采用 `Frame_ID * 100` 对应的毫秒时间，下游无需再次换算。
  `ids` 接受整数或对应的十进制字符串，传入带小数部分的 ID 会报错。
- WOMD 和 nuPlan 恢复车道轮廓后，缺失的源边线引用保留在 `custom_tags["missing_line_ids"]`。nuPlan 缺失限速为 `None`。
- 参与者筛选可匹配 `type_` 或小写类名。例如，Argoverse 2 的车辆和骑行者分别可保留 `bus` 和 `motorcycle`。
  若解析器只提供大类，则无法据此恢复细分类。
- 每个数据集分别定义参与者类、类型标签和默认尺寸（米）。Argoverse 2 和 nuPlan 对未知类别
  使用 `Other` 并保留原始标签。DriveInsightD 将未知车辆类别按小汽车处理。LevelX 和 DLP 要求类别已登记。
- DriveInsightD 从车辆和行人的 `Dimensions` 元素读取已提供的长、宽、高。
  WOMD 对骑行者和行人的每项尺寸独立求平均，只计入有效观测中大于零的有限值。
  缺失尺寸按[参与者默认规则](participant.zh.md#templates-for-traffic-participants)补齐。

## nuScenes

读取实测位姿用 [parse_trajectory](#tactics2d.dataset_parser.NuScenesParser.parse_trajectory)。
离线回放用 [parse_scenes](#tactics2d.dataset_parser.NuScenesParser.parse_scenes) 批量读取，每张表只读一次。
按时间筛选时保留窗口后的下一关键帧，[to_scenario](#tactics2d.dataset_parser.NuScenesRecording.to_scenario)
可能用它为最后一帧插值和估算速度。

--8<-- "docs/api/dataset_parser.md:nuscenes"

## LevelX 地图

[LevelX 录制元数据](#tactics2d.dataset_parser.LevelXParser.parse_recording)中的 `map_config`
可直接交给 [OSMParser](map.zh.md#tactics2d.map.parser.OSMParser) 读取 Lanelet2 地图。

::: tactics2d.dataset_parser
    options: {toc_label: 数据解析 API}
