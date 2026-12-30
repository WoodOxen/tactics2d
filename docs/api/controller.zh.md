<div class="page-path">Python API <span>/</span> tactics2d.controller</div>

# 车辆控制器 {#vehicle-controllers}

控制器的 `step()` 返回 [`VehicleControl(steering, acceleration)`](physics.zh.md#tactics2d.physics.VehicleControl)，
可直接传给单轨运动学和动力学模型的 `step(state, control)`。漂移模型还需传入前后轮角速度 `omega_wf` 和 `omega_wr`。
跟车时用 `leading_state` 指定前车状态。

巡航控制使用有符号的纵向加速度，制动为负。给定地图坐标系中的加速度向量时，
控制器取沿车头方向的分量。缺少加速度观测时按零处理。
IDM 用自车速度减去前车速度计算接近速度，接近得越快，需要的制动距离越长。

`PurePursuitController` 可直接接收按行驶方向排列的完整中心线。
控制器从车辆在路径上的投影点沿线量取预瞄距离。闭合赛道的预瞄点可以跨过起终点线，
开放路径的预瞄点最远到达终点。若需停车，另行设置目标速度。

[用纯追踪控制器沿赛道行驶](../tutorial/racing_pure_pursuit_demo.ipynb)

::: tactics2d.controller
    options: {toc_label: 控制器 API}
