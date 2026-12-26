<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# 数据解析 {#dataset-parsers}

用数据集解析器读取轨迹，按轨迹 ID 查找[交通参与者](participant.zh.md)。配合同一坐标系下的地图，还能从车辆的历史轨迹提取经过的车道。

## 读取 Argoverse 2 轨迹 {#read-track}

下面用临时 Parquet 文件模拟两次观测。车辆以 5 米/秒的速度向北行驶。请在仓库根目录运行，方便下一步读取示例地图。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tactics2d.dataset_parser import Argoverse2Parser

tracks = pd.DataFrame(
    {
        "track_id": "7",
        "object_type": "vehicle",
        "timestep": [0, 1],
        "position_x": 98.4,
        "position_y": [45.0, 45.5],
        "heading": 1.5708,
        "velocity_x": 0.0,
        "velocity_y": 5.0,
    }
)
with TemporaryDirectory() as folder:
    tracks.to_parquet(Path(folder, "tracks.parquet"), engine="fastparquet", index=False)
    participants, span = Argoverse2Parser().parse_trajectory("tracks.parquet", folder)

car = participants["7"]
print(span)
print(car.trajectory.get_state(100).location)
```

<div class="output-caption">运行结果</div>

```text
(0, 100)
(98.4, 45.5)
```

数据采样频率为 10 Hz，解析器把时间步 0 和 1 转为 0 和 100 毫秒。两次观测之间，车辆沿 y 轴移动了 0.5 米。
查找车辆时要保留文件中的 ID 类型，这里用字符串 `"7"`。读取真实场景时，直接把 Parquet 文件名和所在目录传给 `parse_trajectory()`。

## 从观测轨迹提取车道序列 {#lane-sequence}

上例的模拟坐标取自 [SUMO 示例路网](map.zh.md#sumo)的局部坐标系。处理真实的 Argoverse 2 记录时，用 `Argoverse2Parser.parse_map(file, folder)` 加载同一场景的地图 JSON。

```python
from tactics2d.dataset_parser import extract_lane_sequence
from tactics2d.map.parser import NetXMLParser

map_ = NetXMLParser().parse("tests/cases/NetXMLSamples/lefthand.net.xml")
sequence = extract_lane_sequence(car, map_, min_dwell_frames=2)
print([map_.lanes[i].custom_tags["sumo_id"] for i in sequence])
```

<div class="output-caption">运行结果</div>

```text
['SC_1']
```

两次观测都匹配到同一条车道。`extract_lane_sequence()` 跳过未匹配的观测，合并连续重复的匹配，并丢弃采样数少于 `min_dwell_frames` 的片段。
默认阈值为 5，这条只有两个采样点的轨迹会被过滤，因此示例将阈值设为 2。输出的是车道在 SUMO 中的原始 ID。

单个位姿可用 `match_lane_for_state()` 匹配。批量处理时，`extract_all_lane_sequences()` 选择在 `reference_frame` 有记录的车辆，再从完整轨迹提取路线提示。
提示可能包含未来观测。评估仅依赖历史信息的预测时，应排除这些提示。

## 选择解析器 {#choose-parser}

| 数据集 | 解析器 | 输入 |
| --- | --- | --- |
| Argoverse 2 | `Argoverse2Parser` | 同一场景的轨迹 Parquet 和地图 JSON |
| [WOMD](../dataset_support/womd.ipynb) | `WOMDParser` | TFRecord 分片和场景序号或 ID |
| [NuPlan](../dataset_support/nuplan.ipynb) | `NuPlanParser` | 日志数据库和对应地点的地图 |
| highD、inD、rounD、exiD、uniD | `LevelXParser("highD")` | 数据集名称、记录编号和目录 |
| [CitySim](../dataset_support/citysim.ipynb)、INTERACTION、NGSIM | `CitySimParser`、`InteractionParser`、`NGSIMParser` | 对应数据集格式的轨迹 CSV |
| [DLP](../dataset_support/dlp.ipynb)、[DriveInsight](../dataset_support/driveinsightd.ipynb) | `DLPParser`、`DriveInsightDParser` | 各自格式的场景文件 |

读取 WOMD 时，调用同一个解析器的 `parse_trajectory()` 和 `parse_map()`，并指定同一分片和场景。这样可以复用最近解码的场景。
完整流程见 [WOMD 路由规划教程](../tutorial/routing.ipynb)。

::: tactics2d.dataset_parser
    options:
        heading_level: 2
        toc_label: 数据解析 API
        members_order: [__all__, source]
        separate_signature: true
