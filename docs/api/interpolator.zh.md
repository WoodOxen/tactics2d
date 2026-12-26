<div class="page-path">Python API <span>/</span> tactics2d.interpolator</div>

# 曲线插值与车辆路径 {#curve-interpolation}

已知控制点时，用 `tactics2d.interpolator` 计算曲线上的采样点。已知车辆起终点的位置和航向时，可以指定最小转弯半径，比较不同的行驶路径。

## 比较贝塞尔曲线和三次样条 {#control-points}

用同一组 3 个控制点生成两条曲线，比较它们在 `x = 2` 米处的 y 坐标。

```python
import numpy as np

from tactics2d.interpolator import Bezier, CubicSpline

controls = np.array([[0, 0], [2, 2], [4, 0]])
bezier = Bezier.get_curve(controls, n_interpolation=5)
spline = CubicSpline.get_curve(
    controls, boundary_type=CubicSpline.BoundaryType.Natural, n_interpolation=3
)

print("Bezier", bezier[2, 1])
print("CubicSpline", spline[2, 1])
```

<div class="output-caption">运行结果</div>

```text
Bezier 1.0
CubicSpline 2.0
```

贝塞尔曲线的中间控制点决定弯曲程度，曲线在这里经过 `(2, 1)`。自然三次样条穿过全部输入点，因此经过 `(2, 2)`。
`CubicSpline` 至少需要 3 个控制点，且 x 坐标必须严格递增。

`Bezier` 对整条曲线采样，示例中返回 5 个点。`CubicSpline` 在每个区间分别采样，最后再追加末尾控制点。
示例中每个区间采样 3 个点，共返回 7 个点，x 坐标依次为 `[0, 1, 2, 2, 3, 4, 4]`。

## 按输入选择曲线 {#curve-inputs}

| 已知条件 | 调用方式 |
| --- | --- |
| 两端的斜率 | 向 `CubicSpline.get_curve()` 传入 `first_derivatives=(start_slope, end_slope)` 和 `boundary_type=CubicSpline.BoundaryType.Clamped` |
| B 样条的次数和节点向量 | 在 `BSpline.get_curve()` 中指定 `degree` 和 `knot_vectors` |
| OpenDRIVE 的局部多项式系数 | 用 `ParamPoly3.get_curve()` 计算世界坐标下的曲线 |
| 起始曲率和曲率变化率 | 用 `Spiral.get_curve()` 计算缓和曲线，`gamma` 的单位是 1/m² |

## 连接两个车辆位姿 {#vehicle-poses}

目标在车后 4 米，起点和终点的航向都沿 x 轴正向，航向角为 0 弧度。设最小转弯半径为 3 米，比较只能前进和允许倒车时的最短路径。

```python
import numpy as np

from tactics2d.interpolator import Dubins, ReedsShepp

start = np.array([0.0, 0.0])
goal = np.array([-4.0, 0.0])
for planner in (Dubins(radius=3), ReedsShepp(radius=3)):
    path = planner.get_path(start, 0.0, goal, 0.0)
    print(f"{type(planner).__name__} {path.length:.2f} m")
```

<div class="output-caption">运行结果</div>

```text
Dubins 22.85 m
ReedsShepp 4.00 m
```

`Dubins` 只能向前行驶，需要绕行才能抵达目标。`ReedsShepp` 允许倒车，可以沿直线后退 4 米。
[插值曲线教程](../tutorial/interpolator_visualization.ipynb) 展示了这两种路径的形状。

`get_path()` 返回尚未采样的路径，无解时返回 `None`。需要坐标和航向时，调用 `get_curve(start, 0.0, goal, 0.0, step_size=0.1)`，再读取返回路径的 `curve` 和 `yaw`。
`step_size` 的单位为米，`yaw` 的单位为弧度。若需要在搜索时检查障碍物，参见[路径搜索](search.zh.md#choose-planner)。

::: tactics2d.interpolator
    options:
        heading_level: 2
        toc_label: 插值器 API
        members_order: [__all__, source]
        separate_signature: true
