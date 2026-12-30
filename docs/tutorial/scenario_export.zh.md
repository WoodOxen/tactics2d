# 导出独立场景

## 从解析器导出

示例使用 Argoverse 2，自车 ID 为 `"AV"`。[解析器](../api/dataset_parser.zh.md#tactics2d.dataset_parser.Argoverse2Parser)提供 `people, times` 和 `map_`。同一录制跨批次沿用相同的 ID 和时间原点。导出到新目录或空目录。

--8<-- "docs/tutorial/scenario_export.md:export"

[可运行的 Argoverse 2 转换脚本](export_scenario.py) 接受一个包含单个 Parquet 和地图 JSON 的场景目录。安装项目后，在仓库根目录执行以下命令。

--8<-- "docs/tutorial/scenario_export.md:cli"

使用 `--format pt` 导出 PyTorch 文件。`--config` 接受 TacticsNet 的 YAML 文件（需要 PyYAML）或研究用 JSON 配置。也可直接将配置字典传给 [`builder.export_config(output_dir, config)`](../api/scenario.zh.md#tactics2d.scenario.ScenarioBuilder.export_config)。
10 Hz 下 10 + 30 步生成 4 秒，30 + 50 步生成 8 秒。

## 选择参与者和地图

示例先给主车整窗轨迹增加 15 米缓冲区。参与者中心点在任一观测帧进入核心区外扩 5 米的范围，即可保留整窗可用轨迹。地图在核心区外扩 10 米，再补一跳相邻车道。主车作为必选对象保留。

如果预测任务禁止使用未来信息，应给 `Region.from_trajectory` 设置观测区间 `time_range`，并把参与者筛选和目标选择也限制在已观测时段。清单只能按录制 ID 和时间查重，无法识别更名的重复录制或上游泄漏。

## 读取并标注样本

--8<-- "docs/tutorial/scenario_export.md:read"

## 回放第一段

--8<-- "docs/tutorial/scenario_export.md:replay"

可继续使用[行为模型](../api/behavior.zh.md)、[回放管理器](../api/traffic.zh.md)或[主车跟踪环境](../api/envs.zh.md)。接口限制见[场景制样](../api/scenario.zh.md)。
