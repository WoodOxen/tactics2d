<div class="page-path">Python API <span>/</span> tactics2d.routing</div>

# 路由规划 {#route-planning}

用 `Router.plan()` 查找地图上两点之间的车道序列。指定交通参与者类型后，路由器会检查沿途车道、转向和换道的通行权限。

## 按交通参与者规划路线 <span id="_1"></span> {#route-by-road-user}

在仓库根目录运行以下示例，比较小汽车和行人通过同一路口的路线。起终点为局部坐标，单位为米。

```python
from tactics2d.map.parser import NetXMLParser
from tactics2d.routing import Router

map_ = NetXMLParser().parse("tests/cases/NetXMLSamples/lefthand.net.xml")
start, goal = (98.4, 45), (150, 101.6)
route = Router(participant="car").plan(map_, start, goal)
walk = Router(participant="pedestrian").plan(map_, start, goal)

print("car", len(route.lane_ids))
print("pedestrian", len(walk.lane_ids))
```

<div class="output-caption">运行结果</div>

```text
car 4
pedestrian 0
```

小汽车沿四条车道通过路口。这个路网没有允许行人通行的车道，因此行人路线为空。
要查看路线对应的原始车道或道路编号，参见 [SUMO](map.zh.md#sumo) 和 [OpenDRIVE](map.zh.md#opendrive) 示例。

`participant` 可选普通汽车 `car`、公交车 `bus`、应急车辆 `emergency`、自行车 `bicycle` 和行人 `pedestrian`。
起终点匹配和路径搜索均使用该类型可通行的车道。默认值 `participant=None` 保留所有车道，换道仍需检查标线。

## 读取规划结果 {#route-result}

先用 `route.is_empty` 判断路线是否为空。指定交通参与者后，如果任一端点 20 米内没有可通行的车道，或匹配到的车道间没有可通行的路径，路由器会返回空路线。

- `route.lane_ids` 按行驶顺序列出车道。对应的 `route.segments` 记录进入每条车道的方式和代价。
- `route.path` 由车道中心线拼接而成，可能延伸到输入的起终点之外。
- `route.total_cost` 是各次车道转换的代价之和。默认的 `cost_mode="distance"` 从第二条车道起累加进入的车道长度。
  用 `cost_mode="time"` 比较通行时间，或用 `include_neighbors=False` 排除换道。

## 查询车道通行权限 {#lane-access}

沿用上例的小汽车路线。距离 `s` 从当前车道的起点沿行驶方向量取，单位为米。

```python
from tactics2d.map.query import SemanticMapQuery

query = SemanticMapQuery(map_)
lane_id = route.start_lane_id
successors = query.get_passable_successors(lane_id, "car")
left = query.get_passable_neighbors(lane_id, "left", "car", s=15.0)

print("access", query.can_pass(lane_id, "car", s=15.0))
print("successors", len(successors))
print("left", len(left))
```

<div class="output-caption">运行结果</div>

```text
access True
successors 2
left 1
```

小汽车可进入两条后继车道中的任一条，在 15 米处还可以向左换入一条相邻车道。
要检查指定邻道，可向 `query.get_lane_change_permission()` 传入 `participant` 和 `target_lane_id`。

- **查询指定位置**时，`can_pass(..., s=15.0)` 检查 15 米处的通行权限。换道还要检查目标车道和跨越处的标线。
- **查询整条车道**时，省略 `s`。路由规划要求整条车道可通行，换道时还会检查该侧所有已知的标线段。

`can_pass()` 依次检查 Lanelet2 的 `participant:*` 标签、OSM 通行标签、OpenDRIVE 分段准入规则、`Lane.inferred_participants` 和车道子类型。
如果需要根据子类型判断，缺少子类型时默认放行，未识别的子类型需要明确授权。

## 沿后继车道生成参考线 {#reference-path}

`query.get_reference_path(lane_id, route.lane_ids, participant="car")` 沿后继车道拼接中心线，遇到禁行或不连通的路段就提前结束。
换道需要单独规划。若起始车道已禁行，该方法返回 `None`。

要将规划好的路线用于预测，可按车辆 ID 将车道序列传给 [LimSim 的 `route_map` 参数](behavior.zh.md#vehicle-lane-access)。

::: tactics2d.routing
    options:
        heading_level: 2
        toc_label: 路由 API
        members_order: [__all__, source]
        separate_signature: true
