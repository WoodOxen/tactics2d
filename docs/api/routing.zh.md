<div class="page-path">Python API <span>/</span> tactics2d.routing</div>

# 路由规划 {#route-planning}

使用 [`Router`](#tactics2d.routing.Router){#_1} 在[地图](map.zh.md)上规划连接起终点的车道序列。指定交通参与者类型后，路由会检查[通行权限](map.zh.md#tactics2d.map.query.SemanticMapQuery.can_pass){#lane-access}。

[在 WOMD 地图上规划路线](../tutorial/routing.ipynb) · [InterSim 和 LimSim 的通行权限](behavior.zh.md#vehicle-lane-access)

## 从录制轨迹恢复路线 {#recorded-routes}

```python
from tactics2d.routing import extract_all_lane_sequences

routes = extract_all_lane_sequences(participants, map_, reference_frame)
```

函数按接管时刻（毫秒）
定位车辆当次经过的车道区间。若路线为 A → B → A → C，第二次经过 A 时接管会得到 A → C。
最短驻留帧数按整次经过的观测计算，包含接管前的帧。接管位置无法匹配车道或该次驻留未达门槛时，保留完整的过滤后序列。

原有的 `tactics2d.dataset_parser` 和 `tactics2d.dataset_parser.route_extractor`
仍可导入路线提取函数。

## 在同一张地图上批量规划路线 {#batch-routing}

向 `Router.plan_many` 传入由 `(start, goal)` 坐标对组成的可迭代对象，坐标单位为米。
返回的路线与输入顺序一一对应。端点无法匹配或终点不可达时，对应位置保留空的 `Route`。
输入为空时直接返回 `[]`，无需构建路由图。

```python
from tactics2d.routing import Router

router = Router(participant="car")
requests = [((0.5, 1.0), (1.0, 49.0)), ((1.0, 49.0), (0.5, 1.0))]
routes = router.plan_many(map_, requests)
for route in routes:
    if not route.is_empty:
        print(route.lane_ids, route.total_cost)
```

每个非空批次构建一次路由图。A* 在首对端点匹配成功后构建启发函数，并在该批次内复用。
批次内应保持地图、通行权限、路由参数和自定义成本或启发函数依赖的数据不变。
如有变化，请分批调用。`plan` 和 `plan_many` 均不会跨调用保留路由图。

::: tactics2d.routing
    options: {toc_label: 路由 API}
