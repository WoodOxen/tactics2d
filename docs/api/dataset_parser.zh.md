<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# 数据解析 {#dataset-parsers}

读取数据集中的轨迹和地图，将交通参与者的轨迹与车道匹配。

[支持的数据集](../dataset_support/index.zh.md) · [可视化轨迹与地图](../tutorial/dataset_visualization.ipynb)

## 将解析结果交给场景构造器

`parse_trajectory()` 返回 `TrajectoryParseResult`。可以直接读取 `result.participants` 和
`result.time_range`，也可以用 `people, times = result` 解包，再调用
[`ScenarioBuilder(people, map_, times)`](scenario.zh.md)。字典键与参与者 ID 一致。
时间区间使用毫秒，包含首尾时间戳。空窗口返回 `({}, (inf, -inf))`，构建场景前应先检查筛选结果。

支持时间筛选的解析器统一使用 `time_range=(start_ms, end_ms)`，包含两个端点。
DriveInsightD 调用中的旧关键字 `stamp_range` 请改为 `time_range`。
Argoverse 2 和 WOMD 整段读取场景。WOMD 可通过 `scenario_id` 选取场景，
并接受 `dataset` 迭代器或 `file` 和 `folder` 参数。

- DLP 统一使用源 token 作为字典键、参与者 ID 和轨迹 ID。静态障碍物带有录制有效期，后续窗口仍能选中。
  解析后的 `parser.frame_ids` 列出选中帧的毫秒时间戳，包含没有移动参与者的帧。
- NGSIM 使用整数 ID。筛选区间和返回区间统一采用 `Frame_ID * 100` 对应的毫秒时间，下游无需再次换算。
  `ids` 接受整数或对应的十进制字符串，传入带小数部分的 ID 会报错。
- WOMD 和 nuPlan 恢复车道轮廓后，缺失的源边线引用保留在 `custom_tags["missing_line_ids"]`。nuPlan 缺失限速为 `None`。
- 参与者筛选可匹配 `type_` 或小写类名。例如，Argoverse 2 的车辆和骑行者分别可保留 `bus` 和 `motorcycle`。
  若解析器只提供大类，则无法据此恢复细分类。

::: tactics2d.dataset_parser
    options: {toc_label: 数据解析 API}
