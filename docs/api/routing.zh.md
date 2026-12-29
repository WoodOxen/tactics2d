<div class="page-path">Python API <span>/</span> tactics2d.routing</div>

# 路由规划 {#route-planning}

使用 [`Router`](#tactics2d.routing.Router){#_1} 在[地图](map.zh.md)上规划连接起终点的车道序列。指定交通参与者类型后，路由会检查[通行权限](map.zh.md#tactics2d.map.query.SemanticMapQuery.can_pass){#lane-access}。

[在 WOMD 地图上规划路线](../tutorial/routing.ipynb) · [InterSim 和 LimSim 的通行权限](behavior.zh.md#vehicle-lane-access)

## 从录制轨迹恢复路线 {#recorded-routes}

--8<-- "docs/api/routing.md:recorded"

[路线提取](#tactics2d.routing.extract_all_lane_sequences) 按 `reference_frame` 指定的接管时刻（毫秒）定位当次经过的车道区间。
若路线为 A → B → A → C，第二次经过 A 时接管会得到 A → C。驻留帧数包含当次经过中接管前的观测。

## 在同一张地图上批量规划路线 {#batch-routing}

[Router.plan_many](#tactics2d.routing.Router.plan_many) 在批次内共用路由图，坐标单位为米。
修改地图、通行权限或路由成本后请重新分批。

--8<-- "docs/api/routing.md:batch"

::: tactics2d.routing
    options: {toc_label: 路由 API}
