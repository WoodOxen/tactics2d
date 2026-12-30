# 导出独立场景 {#_1}

## 构建并回放一个窗口 {#build-a-window}

将环境变量 `AV2_SCENE` 设为一段 Argoverse 2（AV2）录制的目录，其中应有一个轨迹 Parquet 文件。
安装 Tactics2D 后，在空目录里运行下面整段代码。它会把第一个窗口保存为 `window.tactics`，
再从文件读回场景，逐帧打印时间戳和当前参与者 ID。这个例子无需地图。

如果录制从 0 毫秒开始，应看到 40 行输出，从 0 到 3900 毫秒。
[构造器](../api/scenario.zh.md#tactics2d.scenario.ScenarioBuilder)的输入包含首尾观测，
保存的窗口则是左闭右开的 `[0, 4000)` 毫秒，下一窗从 4000 毫秒开始。

## 批量导出录制 {#export-a-recording}

<span id="_2"></span>
要批量导出带地图的场景，请把对应的地图 JSON 和轨迹 Parquet 文件放在同一目录下。
在仓库根目录执行以下命令，输出目录 `samples` 应为空或尚未创建。

--8<-- "docs/tutorial/scenario_export.md:cli"

[导出脚本](scenario_export.py)会打印窗口数量和首个样本的时间范围。
[回放脚本](scenario_replay.py)读取 `samples/manifest.csv`，回放第一个窗口。
下面介绍如何用两个脚本中的函数调整各个步骤。

## 解析录制 {#parse-a-recording}

将两个文件路径交给 [AV2 解析器](../api/dataset_parser.zh.md#tactics2d.dataset_parser.Argoverse2Parser)。
同一录制跨批次沿用相同的 ID 和时间原点，方便[校验清单](../api/scenario.zh.md#tactics2d.scenario.validate_manifests)时发现时间重叠。

换用[其他解析器](../api/dataset_parser.zh.md)时，先确认筛选结果非空。
数据集未提供尺寸时，可查阅[参与者默认值](../api/participant.zh.md#templates-for-traffic-participants)。
使用 LevelX 时，将[录制元数据](../api/dataset_parser.zh.md#tactics2d.dataset_parser.LevelXParser.parse_recording)中的
`map_config` 交给 [Lanelet2 地图解析器](../api/map.zh.md#tactics2d.map.parser.OSMParser)。

## 选择参与者和地图 {#choose-participants-and-map-coverage}

<span id="_3"></span>
要查看已加载样本中的车辆，可直接调用 [ParticipantFilter.select](../api/scenario.zh.md#tactics2d.scenario.ParticipantFilter.select)。
筛选结果引用原有参与者，请只读使用。

## 调整批量导出设置 {#export-windows}

示例要求每个窗口都包含 AV2 主车（`AV`）。先沿主车轨迹划定缓冲区，
再为中心点进入扩展区域的参与者保留整窗轨迹，并用 [MapFilter](../api/map.zh.md#tactics2d.map.extraction.MapFilter) 补齐邻近车道。

预测任务中，使用主车整窗轨迹可能泄漏未来信息。请将
[Region.from_trajectory](../api/scenario.zh.md#tactics2d.scenario.Region.from_trajectory)
限制在观测区间内，参与者和目标的筛选也只使用已观测的历史。

使用 `--format pt` 导出 PyTorch 文件。可通过 `--config` 传入 TacticsNet YAML 文件（需要 PyYAML）或研究用 JSON 文件，
[配置采样频率和时长](../api/scenario.zh.md#tactics2d.scenario.ScenarioBuilder.export_config)。
只有整批成功才会生成 `manifest.csv`。导出失败时请先检查残留文件，再用空目录重试。

## 筛选窗口并分批读取 {#screen-windows}

将 AV2 场景构建器和新的输出目录传给 `screen_windows`，单独导出一批样本。
示例要求主车在至少 90% 的采样时刻有原始观测，并且轨迹至少连续 20 帧。
请按任务调整[筛选条件](../api/scenario.zh.md#tactics2d.scenario.QualityRules)，
在 `screening.jsonl` 中查看各窗口被拒绝的原因。
[场景目录](../api/scenario.zh.md#tactics2d.scenario.ScenarioCatalog)按时间顺序读取通过筛选的窗口，
还可以用 `pack()` 将选中的样本打包。

## 读取单个样本 {#read-one-file}

<span id="_4"></span>
从清单中读取第一条记录，即使并行导出也能按源时间顺序找到首个样本。

## 标注样本 {#annotate}

要将 AV2 主车标为预测目标，把读出的场景和新文件名传给 `annotate`。
该函数会修改内存中的场景，另存标注后的副本。

## 回放第一段 {#replay-the-first-window}

<span id="_5"></span>
[ScenarioReplay](../api/traffic.zh.md#tactics2d.traffic.ScenarioReplay) 初始化时已到达首帧。
先读取当前观测，再逐帧推进。只有一帧的样本此时已完成回放。
回放脚本用下面的迭代器依次返回每一帧的时间戳和状态。

## nuScenes {#nuscenes}

读取实测位姿用 [parse_trajectory](../api/dataset_parser.zh.md#tactics2d.dataset_parser.NuScenesParser.parse_trajectory)。
离线回放时，将数据集根目录和新的 `.tactics` 路径传给 `nuscenes_window`，示例默认读取 trainval 数据。
按时间筛选时保留窗口后的下一关键帧，[to_scenario](../api/dataset_parser.zh.md#tactics2d.dataset_parser.NuScenesRecording.to_scenario)
可能用它为最后一帧插值和估算速度。将生成的场景交给 `replay`，即可离线回放。

## 后续操作 {#next-steps}

用 [inspect_html](../api/scenario.zh.md#tactics2d.scenario.Scenario.inspect_html) 离线查看样本。
生成的报告含有轨迹数据。[highD 性能测试脚本](benchmark_scenario.py)读取 `trajectory_sample`
和 `map` 的共同上级目录。[SUMO 示例](replay_scenario.py)需要另行安装 TraCI，并明确指定车辆与匹配路网的对应关系。
请使用采样间隔固定、以整数毫秒计时的完整单车道轨迹。

接下来可以[在浏览器中回放](browser_frontend.zh.md#replay-a-native-scenario)、
[使用 ScenarioEnv 跟踪主车](../api/envs.zh.md#tactics2d.envs.ScenarioEnv)，或了解[行为模型](../api/behavior.zh.md)。
