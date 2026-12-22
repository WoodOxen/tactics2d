## 按交通参与者规划路线

```python
from tactics2d.routing import Router

route = Router(participant="car").plan(map_, start, goal)
```

可选类型包括普通汽车 `car`、公交车 `bus`、应急车辆 `emergency`、自行车 `bicycle` 和行人 `pedestrian`。
起终点匹配和路径搜索均使用该类型可通行的车道。任一端点 20 米内没有可通行车道，或两端之间没有可行路径时，返回空路线。
默认值 `participant=None` 不按参与者过滤车道，换道仍需检查标线。

`SemanticMapQuery.can_pass(lane_id, participant)` 依次检查 Lanelet2 的 `participant:*` 标签、
OSM 通行标签、OpenDRIVE 分段准入规则、`Lane.inferred_participants` 和车道子类型。缺少子类型时默认放行，未识别的子类型需要明确授权。
将 `participant` 和 `target_lane_id` 传给 `get_lane_change_permission` 可以检查指定相邻车道。
用 `can_pass(lane_id, "car", s=15.0)` 查询沿行驶方向前进 15 米处的准入权限。省略 `s` 时检查整条车道。
路由会检查整侧所有已知标线段，局部换道查询会检查换道位置的标线和两侧车道的准入权限。

规划器可通过 `query = SemanticMapQuery(map_)` 查询可通行的后继车道
`query.get_passable_successors(lane_id, "car")` 和相邻车道
`query.get_passable_neighbors(lane_id, "left", "car", s=15.0)`。
`s` 为沿当前车道中心线量取的距离，单位为米。向 `query.get_reference_path()` 传入
`participant="car"` 后，参考线会在首个禁行或不连通的路段前结束。

::: tactics2d.routing
