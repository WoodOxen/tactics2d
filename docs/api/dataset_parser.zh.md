<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# 数据解析 {#dataset-parsers}

读取数据集中的轨迹和地图，将交通参与者的轨迹与车道匹配。

[支持的数据集](../dataset_support/index.zh.md) · [可视化轨迹与地图](../tutorial/dataset_visualization.ipynb)

WOMD 和 nuPlan 恢复车道轮廓后，缺失的源边线 ID 分侧保留在
`lane.custom_tags["missing_line_ids"]` 中。nuPlan 缺失限速为 `None`。

## CitySim 时间轴和地图

`CitySimParser()` 按原始 30 Hz 帧号读取。对已经按 10 Hz 重新编号的文件用
`CitySimParser(fps=10)`。对原始文件用 `CitySimParser(target_fps=10)` 保留
帧号为 3 的整数倍的观测。时间窗两端都包含，按原始帧号换算为毫秒，不补帧。
同一车辆在同一时间有多条记录时会报错。局部模式用英尺坐标换算成米，
航向为原始 `course` 换算的弧度，速度单位为米每秒。

地图模式需要车心经纬度、以米为单位的 OpenDRIVE 水平投影和该地点的航向标定。
将下面的示例配置存为 CSV 旁的 `citysim.json`。参数仅为示例，请按实测值设置。

```json
{"fps": 30, "target_fps": 10, "xodr_file": "site.xodr", "course_axis_deg": 90, "offset_m": [0, 0]}
```

```python
from tactics2d.dataset_parser import CitySimParser
from tactics2d.map.parser import XODRParser

parser = CitySimParser.from_config("site/citysim.json")
road_map = XODRParser().parse(str(parser.xodr_file))
agents, interval = parser.parse_trajectory("recording.csv", "site", time_range=(0, 3900))
```

地图航向以 X 正方向为零、逆时针为正，计算为 `course_axis_deg - course` 后转成弧度。
`offset_m` 是投影后沿 X、Y 轴的固定平移。不同地点需分别标定。默认拒绝
`(-1, -1)` 缺失坐标，显式设置 `"skip_missing_gps": true` 可告警并跳过。
没有经纬度时请省略所有地图参数。

## CitySim 质量筛选

解压可信的 CitySim 4.0 或 5.0 资源包，使用包内工具绑定原始 CSV。
目录会核对文件校验值，默认只读取目标车和邻车均未触发异常规则的窗口。
5.0 的局部车道图使用以米为单位的影像坐标，Y 轴向下。
参见[运行示例](../dataset_support/citysim_catalog.ipynb)。

```python
from tactics2d.dataset_parser import CitySimCatalog

catalog = CitySimCatalog("CitySim-5.0")
starts = catalog.windows("RoundaboutB-03.csv")
agents, targets, road = catalog.load_window("RoundaboutB-03.csv", starts[0])
```

使用自己的 CSV 和标定文件时，运行
`python tools/citysim/build_catalog.py site/recording.csv site/citysim.json out`，
加载窗口时传入 `source="site/recording.csv"`。筛选范围和特定版本的修图方法见
`tools/citysim/README.md`。

::: tactics2d.dataset_parser
    options: {toc_label: 数据解析 API}
