# 导出独立场景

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

[可运行的 Argoverse 2 转换脚本](export_scenario.py) 接受一个包含单个 Parquet 和地图 JSON 的场景目录。安装项目后，在仓库根目录执行以下命令。导出目标必须为空目录或新目录。

```bash
python docs/tutorial/export_scenario.py "$AV2_SCENE" samples --workers 2
```

可选参数 `--format pt` 需要 PyTorch。`--config` 支持 TacticsNet 的 YAML 转换配置（需要 PyYAML）和研究用 JSON 配置。也可直接将配置字典传给 `builder.export_config(output_dir, config)`。

- YAML 读取 `data_processing.target_FPS`（Hz）、`scenario_time_length`（毫秒）、可选的 `target_frame_length` 和 `stride_ms`（毫秒）。帧周期须与帧率一致。
- JSON 使用 `sample_rate_hz` 和 `history_steps + future_steps` 计算总时长。10 Hz 下 10 + 30 步生成 4 秒，30 + 50 步生成 8 秒。忽略原配置中的数据路径、输出目录和模型参数。具体的历史、未来、训练集与测试集划分由使用者决定。

## 选择参与者和地图

示例先给主车整窗轨迹增加 15 米缓冲区。参与者中心点在任一观测帧进入核心区外扩 5 米的范围，即可保留整窗可用轨迹。地图在核心区外扩 10 米，再补一跳相邻车道。主车作为必选对象保留。

如果预测任务禁止使用未来信息，应给 `Region.from_trajectory` 设置观测区间 `time_range`，并把参与者筛选和目标选择也限制在已观测时段。清单只能按录制 ID 和时间查重，无法识别更名的重复录制或上游泄漏。

## 读取并标注样本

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

## 回放第一段

```python
from tactics2d.traffic import ScenarioReplay

replay = ScenarioReplay(scene)
print(replay.frame, list(replay.get_observation()))
states = replay.update()
print(replay.frame, list(states))
```

可继续使用[行为模型](../api/behavior.zh.md)、[回放管理器](../api/traffic.zh.md)或[主车跟踪环境](../api/envs.zh.md)。接口限制见[场景制样](../api/scenario.zh.md)。
