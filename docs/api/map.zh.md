<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# 地图与车道 {#maps-and-lanes}

导入 [OSM](#tactics2d.map.parser.OSMParser){#_2}、[SUMO](#tactics2d.map.parser.NetXMLParser){#sumo} 或 [OpenDRIVE](#tactics2d.map.parser.XODRParser){#opendrive} 地图，或生成路网。
利用[车道中心线](#tactics2d.map.element.Lane.centerline){#_1}和连接关系[规划路线](routing.zh.md)。

`Map.match_lane()` 先应用候选限制和路线偏好，最终得分完全相同时选择最先加入地图的车道。
读取 Lanelet2 时，车道上的显式限速优先，其次取文档顺序中首条有效关联限速规则。
解析器支持车道和规则两个方向的引用，车道限速以米每秒存储。

停车标志的位置可用以米为单位的 `(x, y)` 坐标对或 Shapely `Point` 表示。
`SemanticMapQuery.get_stop_targets()` 返回用于路线投影的 `Point`，保留地图中的原始位置。

`Lane.get_width()` 返回[两侧边界配对距离](geometry.zh.md)的平均值（米）。任一侧缺失或长度为零时，返回调用方给定的默认值。
OpenDRIVE 导出时，每条道路在参考线右侧放置一条车道，因此 `XodrWriter.reference_line_points(lane)`
沿左边界采样。宽度多项式使用 20 对采样点拟合，缺少右边界时采用 3.5 米的固定宽度。
`XodrWriter.build()` 要求提供左边界，仅有中心线无法确定导出所需的参考线。
已提供的每一侧边界长度都必须有限且至少为 1 微米，否则抛出包含车道 ID 的 `ValueError`。

用 [`DraftMap.copy()`](#tactics2d.map.DraftMap.copy) 创建可独立编辑的路网副本。副本保留元素 ID、命名接口及其别名，首次空间查询时再建立索引。

[道路接口](#tactics2d.map.generator.road_segment.interface) · [路口车道配对](#tactics2d.map.generator.road_segment.intersection.movement.pair_movement_lanes) · [可视化地图与轨迹](../tutorial/dataset_visualization.ipynb)

增减车道时，`RoadTransition.build_on_reference()` 可同时指定窄端的边界坐标和朝向（弧度）。
若尖端两侧边界重叠且常规拟合均失败，生成器保留直行车道的朝向，只在紧邻尖端的采样点恢复渐变车道的宽度。
修复后的边界仍须通过原有横断面检查。

## 提取局部地图

```python
from shapely.geometry import box
from tactics2d.map.extraction import validate_map

local, external = map_.extract(region=box(0, -5, 80, 5), mode="select", topology_depth=1)
warnings = validate_map(local)
```

两个返回值分别是独立的地图副本和被移除的车道关系。坐标沿用原图，单位为米。
默认的 `select` 保留完整要素，支持仅有中心线的车道。移除端点后，连接车道仍沿用源图推断出的通行权限。
OSM 转向限制需要保留全部成员。SUMO 转向必须沿后继关系从入口经过指定途经车道和后续内部车道到达出口。

使用 `mode="clip"` 时，拓扑扩展深度必须为零，裁剪结果需连续。切开车道需要成对的左右边界，只有中心线时请使用 `select`。
停车点在原车道上的投影落入保留段时才继续生效。
若切过非空分段规则、停车点在窗口内跨越裁剪边界或几何存在歧义，会抛出 `ValueError`。
横向邻接需共享一段边界，仅在端点接触不足以保留邻接。同一 SUMO 道路上编号连续的车道若纵向重叠，允许最多 1 厘米的横向偏差。

若保留的 Lanelet2 规则依赖裁剪范围外的标线，请用 `select` 保留完整规则。
仅裁到一条标线时，不会引入其他道路上缺少必要成员的规则。

反复查询同一份未修改的地图时，先创建 `index = MapIndex(map_)`，再向 `MapFilter.extract` 传入 `index=index`。
编辑地图后需重新创建该索引。对于没有轮廓的车道，`Map` 自身的空间查询会跟随 `Lane.set_centerline()` 更新。
两者均可从 `tactics2d.map.extraction` 导入。可用毫秒半开区间 `time_range=(start, stop)` 筛选信号历史。
OpenDRIVE 中未能解析的车道对可通过 `Junction.custom_tags["unresolved_lane_links"]` 追溯。

::: tactics2d.map.extraction
    options: {toc_label: 地图提取 API}

::: tactics2d.map
    options: {toc_label: 地图对象 API}

::: tactics2d.map.element
    options: {toc_label: 地图元素}

::: tactics2d.map.query
    options: {toc_label: 地图查询}

::: tactics2d.map.parser
    options: {toc_label: 地图解析}

::: tactics2d.map.converter
    options: {toc_label: 格式转换}

::: tactics2d.map.generator
    options: {toc_label: 道路生成}

## 道路截面与路口 {#road-sections-and-intersections}

沿从路口向外的道路参考线量取弧长，单位为米。航向角以逆时针为正，单位为弧度。
`road_station(line, width, distance, cache)` 的 `width` 表示道路**半宽**。
函数依次返回截面以内的道路面、从右向左的横截线和截面以外的保留道路面。同一次布局搜索可共用一个可写缓存。

::: tactics2d.map.generator.road_surface
    options: {heading_level: 3, show_root_full_path: false, members: [sample_interface_frame, road_cross_section, road_station, plan_region_surface, bridge_region_turns]}

::: tactics2d.map.generator.road_segment.interface
    options: {heading_level: 3, show_root_full_path: false, members: [fit_road_approach, iter_approach_segments, build_region_interfaces]}

::: tactics2d.map.generator.road_segment.lane_geometry
    options: {heading_level: 3, show_root_full_path: false, members: [pin_lane_centerline, pinned_lane_boundaries, lane_polygons]}

匝道和环岛连接线使用 `build_lane_with_markings`，按左标线、右标线、车道的顺序分配 ID。
各生成器分别决定标线样式和连接几何。环道弧段仍先分配外边界 ID。

::: tactics2d.map.generator.road_segment.elements
    options: {heading_level: 3, show_root_full_path: false, members: [build_lane_with_markings]}

::: tactics2d.map.generator.road_segment.boundary
    options: {heading_level: 3, show_root_full_path: false, members: [build_road_boundaries, build_road_boundaries_with_controls]}

### 选择路口布局 {#choosing-an-intersection-layout}

`Intersection.classified_movements(arms)` 按有向路臂对返回转向类型 `turn` 和车道配对 `pairs`。
车道沿行驶方向从左到右编号。只需配对时调用 `Intersection.plan(arms)`，
将配对传给 `Intersection.build(center, arms, movements=...)` 即可得到 `DraftMap`。

`Intersection.build_on_references` 允许各路臂分别选择截面位置。
如果每条路臂的进出车道数相等且没有转向口袋，可调用 `try_build_intersection_on_references`，
让所有路臂按各自可用区间的 0%、25%、50%、75%、100% 同步试探。
返回值为 `(draft, attempts)`，未找到可行布局时 `draft` 为 `None`。
只有截面位置预算发生变化时才可复用 `previous_attempts`，跳过所有位置完全相同的已失败布局。

::: tactics2d.map.generator.road_segment.intersection.layout
    options: {heading_level: 3, show_root_full_path: false, members: [try_build_intersection_on_references]}

::: tactics2d.map.generator.road_segment.intersection.movement
    options: {heading_level: 3, show_root_full_path: false, members: [pair_movement_lanes]}

`connector` 负责候选曲线的尝试顺序和停止条件，`connector_validation` 检查车道边界、曲率和铺装覆盖。
原有的 `ConnectorSurface` 和车道面检查函数仍可从 `connector` 导入。

`iter_connector_templates` 依次尝试圆弧倒角和 Bezier 曲线，逐个返回车道面有效的 `ConnectorSurface`。
选用前仍需检查曲率超限量 `curvature_excess` 和铺装覆盖。两种模板都不可用时，迭代结果为空。

连续优化阶段，`search_connector_geometry` 可使用 `surface_error` 为一条形状为 `(N, 2)`
的中心线返回标量，也可使用 `batch_surface_error` 为形状为 `(B, N, 2)` 的一批中心线
按输入顺序返回形状为 `(B,)` 的误差向量。两者互斥，坐标单位为米。
优化器仅计算当前转向中未评分的候选。选中的曲线还须通过原采样间距和细采样间距下的复核。

::: tactics2d.map.generator.road_segment.intersection.connector
    options: {heading_level: 3, show_root_full_path: false, members: [ConnectorSurface, iter_connector_templates, search_connector_geometry]}

### 在共享铺装上连接车道路径 {#joining-lane-paths-on-shared-pavement}

向转向求解器传入原始铺装多边形。求解器通过 `movement_pavement` 将边界外扩 2 厘米，
每条车道超出外扩边界的面积不得超过 0.01 平方米。

1. 向 `plan_region_movements` 传入按 `(from_arm, to_arm)` 分组的方案，每组指定车道配对 `pairs`、
   最小转弯半径 `min_radius_m` 和可选的 `guide_groups`。函数优先尝试直接连接，
   按 `(from_arm, to_arm, incoming_slot, outgoing_slot)` 返回已校验片段 `(车道, (左标线, 右标线))`。
   若输入为逐条转向记录，可调用 `build_region_movement_geometries` 获取几何数组，
   或调用 `build_intersection_in_region` 直接构造草图。
2. 每个导向组包含按行驶方向排列的截面和车道编号序列。若有 **k** 个中间导向截面，
   每条序列须提供恰好 **k + 2** 个编号，包含起点和终点。
   `guided_movement_geometries` 按起终车道编号对返回中心线、左边界和右边界数组。
   编号数量不符或拼接无效时抛出 `ValueError`。
3. `assemble_lane_paths` 接受形如 `(prefix, states, pieces)` 的路径，每对相邻状态对应一个片段。
   在共享状态上，每对前后继的中心线端点沿 **x、y 两轴的误差均不得超过 1 毫米**。
   片段数量或接缝不合格时，函数在改写 ID 和连接关系前抛出 `ValueError`。
   草图接管传入的车道和标线，原地添加 ID 前缀，只暴露外侧接口。每个片段只能交给一条路径。

::: tactics2d.map.generator.road_segment.intersection.surface
    options: {heading_level: 3, show_root_full_path: false, members: [movement_pavement, plan_region_movements, guided_movement_geometries, build_movement_lane, assemble_lane_paths, build_region_movement_geometries, build_intersection_in_region, IntersectionMovementError]}

::: tactics2d.map.generator.road_segment.elements
    options: {heading_level: 3, show_root_full_path: false, members: [build_lane_with_virtual_boundaries, build_parallel_lanes]}
