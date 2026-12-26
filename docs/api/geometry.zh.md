<div class="page-path">Python API <span>/</span> tactics2d.geometry</div>

# 几何计算 {#geometry}

用 `tactics2d.geometry` 测量道路的长度和曲率，跟踪车辆沿路线行驶的距离，或计算车身超出路面的面积占比。
以下示例使用局部平面坐标，单位为米。

## 测量道路的长度和曲率 {#road-curvature}

这条折线先沿 x 轴正向延伸 3 米，再向左转 90°，沿 y 轴正向延伸 8 米。
用 `arc_lengths()` 计算各顶点距起点的里程，再用 `curvature_stats()` 估算最大绝对曲率。

```python
import numpy as np

from tactics2d.geometry import polyline

road = np.array([[0, 0], [3, 0], [3, 4], [3, 8]])
stations = polyline.arc_lengths(road)
stats = polyline.curvature_stats(road)

print("stations", stations.tolist())
print("peak curvature", round(stats["max_abs_curvature"], 3))
```

<div class="output-caption">运行结果</div>

```text
stations [0.0, 3.0, 7.0, 11.0]
peak curvature 0.449
```

最后一个里程值是道路总长。用 `polyline.point_at_arc_length(road, 5)` 可得到行驶 5 米后的位置 `(3, 2)`。

在距起点 3 米的转弯处，航向变化为 π/2 弧度，相邻两段的平均长度为 3.5 米，因此曲率约为 0.449 弧度/米。
如果非零长度的线段少于 3 段，`curvature_stats()` 返回的曲率和曲率变化率均为零。

## 确认行驶方向 {#travel-direction}

`polyline.offset(road, 1.5)` 将各顶点沿局部法向向左偏移 1.5 米。反转顶点顺序后，左右两侧也会对调。
如果只知道车辆的当前位置和航向，可以先用 `align_path_with_heading()` 调整顶点顺序。

## 沿路线定位车辆 {#route-progress}

车辆位于 `(5, 0.9)`，航向沿 x 轴正向。先调整中心线的方向，再用 `ReferencePath` 将车辆位置转换为纵向里程 `s` 和横向偏移 `d`。

```python
import numpy as np
from shapely.geometry import LineString

from tactics2d.geometry.frenet import ReferencePath, align_path_with_heading

centerline = np.array([[10, 0], [0, 0]])
route = align_path_with_heading(centerline, x=5, y=0.9, heading=0)
reference = ReferencePath(LineString(route))
point = reference.cartesian_to_frenet(5, 0.9)

print(point.s, point.d)
print(reference.frenet_to_cartesian(point.s, point.d))
```

<div class="output-caption">运行结果</div>

```text
5.0 0.9
(5.0, 0.9, 0.0)
```

`d` 为正表示车辆位于路线左侧。反向转换返回 `(x, y, heading)`，其中 `heading` 是投影点处的路线航向角，单位为弧度。
当去程和回程紧邻时，可先截取车辆所在的路段，再构建 `ReferencePath`，避免投影到另一段路上。

## 计算车身越界比例 {#surface-coverage}

先用 Shapely 合并相邻车道，再用 `oriented_box()` 根据车辆中心位置、航向和尺寸构建车身轮廓。示例中车身长 4 米，其中 1 米超出路面。

```python
from shapely import union_all
from shapely.geometry import box

from tactics2d.geometry.spatial import oriented_box

surface = union_all([box(0, 0, 8, 4), box(8, 0, 10, 4)])
footprint = oriented_box(x=9, y=2, heading=0, length=4, width=2)
outside = footprint.difference(surface)
print(f"{outside.area / footprint.area:.0%}")
```

<div class="output-caption">运行结果</div>

```text
25%
```

只需判断是否越界时，可使用 [`OffLane` 检测器](traffic.zh.md#lane-departure)。

::: tactics2d.geometry
    options:
        heading_level: 2
        toc_label: 几何计算 API
        separate_signature: true

::: tactics2d.geometry.polyline
    options:
        heading_level: 3
        show_root_full_path: false
        members: [arc_lengths, point_at_arc_length, curvature_stats, offset]
        separate_signature: true

::: tactics2d.geometry.frenet
    options:
        members: [ReferencePath, align_path_with_heading]
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.geometry.spatial.oriented_box
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true
