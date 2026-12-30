<div class="page-path">Python API <span>/</span> tactics2d.controller</div>

# 车辆控制器 {#vehicle-controllers}

控制器的 `step()` 返回 [`VehicleControl(steering, acceleration)`](physics.zh.md#tactics2d.physics.VehicleControl)，
可直接传给单轨运动学和动力学模型的 `step(state, control)`。漂移模型还需传入前后轮角速度 `omega_wf` 和 `omega_wr`。
跟车时用 `leading_state` 指定前车状态。

[用纯追踪控制器沿赛道行驶](../tutorial/racing_pure_pursuit_demo.ipynb)

::: tactics2d.controller
    options: {toc_label: 控制器 API}
