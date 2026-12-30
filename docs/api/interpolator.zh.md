<div class="page-path">Python API <span>/</span> tactics2d.interpolator</div>

# 曲线插值与车辆路径 {#curve-interpolation}

根据控制点采样曲线，或用 Dubins 和 Reeds-Shepp 路径连接车辆的起止位姿。

`n_interpolation` 指定每条曲线的采样点总数，包含两个端点，最少为 2。
用 [`Bezier.get_curves()`](#tactics2d.interpolator.Bezier.get_curves) 批量采样同阶贝塞尔曲线。
Dubins 和 Reeds-Shepp 路径沿每段弧长采样，`step_size` 是相邻采样点的最大间距（米）。
采样包含起终点，相邻两段共用一个连接点。倒车时 `yaw` 仍表示车头朝向。

`Spiral.get_curve` 沿弧长 `s`（米）使用有符号曲率 `start_curvature + gamma * s`。
`gamma` 为负时曲率递减。初始航向单位为弧度，初始曲率为 m⁻¹，曲率变化率为 m⁻²。

[对比 Dubins 和 Reeds-Shepp 路径](../tutorial/interpolator_visualization.ipynb) · [用 Reeds-Shepp 规划泊车路径](../tutorial/train_parking_demo.ipynb)

::: tactics2d.interpolator
    options: {toc_label: 插值器 API}
