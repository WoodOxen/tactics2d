<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# 数据解析 {#dataset-parsers}

读取数据集中的轨迹和地图，[将交通参与者的轨迹与车道匹配](routing.zh.md#recorded-routes)。

[支持的数据集](../dataset_support/index.zh.md) · [可视化轨迹与地图](../tutorial/dataset_visualization.ipynb)

## 将解析结果交给场景构造器

将[解析结果](#tactics2d.dataset_parser.TrajectoryParseResult)解包为 `people, times`，
确认 `people` 非空再调用 [ScenarioBuilder](scenario.zh.md)。输入与输出时间均为毫秒，包含两端。
Argoverse 2 和 WOMD 整段读取场景。

- 多个时间窗可复用同一个 [DLP 解析器](#tactics2d.dataset_parser.DLPParser)。首次非空请求为整段录制建立索引，每次返回独立状态。没有移动参与者的帧也在 `frame_ids` 中。
- [NGSIM](#tactics2d.dataset_parser.NGSIMParser.parse_trajectory) 使用整数 ID 和 `Frame_ID * 100` 对应的毫秒时间。
- WOMD 和 nuPlan 将缺失的源边线引用保留在 `custom_tags["missing_line_ids"]`。nuPlan 缺失限速为 `None`。
- 筛选可匹配解析器标签或小写类名。Argoverse 2 和 nuPlan 将未知标签保留在 `Other` 上。DriveInsightD 将未知车辆按小汽车处理。LevelX 和 DLP 要求已登记的标签。
- DriveInsightD 读取 `Dimensions`。WOMD 对骑行者和行人各维度的有效正值分别求平均。缺失值见[参与者默认规则](participant.zh.md#templates-for-traffic-participants)。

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
