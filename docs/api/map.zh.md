<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# 地图与车道 {#maps-and-lanes}

调用 [OSM](#tactics2d.map.parser.OSMParser){#_2}、[SUMO](#tactics2d.map.parser.NetXMLParser){#sumo} 或 [OpenDRIVE](#tactics2d.map.parser.XODRParser){#opendrive} 解析器的 `parse()` 方法读取地图。
自行构建路网时，从 [tactics2d.map.generator](#tactics2d.map.generator) 导入道路生成器。
利用[车道中心线](#tactics2d.map.element.Lane.centerline){#_1}和连接关系[规划路线](routing.zh.md)。

- Lanelet2 限速以米每秒存储。车道显式限速优先，其次取文档顺序中首条有效关联规则。
- 停车位置可用米制坐标对或 Shapely 点。[get_stop_targets](#tactics2d.map.query.SemanticMapQuery.get_stop_targets) 返回用于路线投影的点。
- [导出 OpenDRIVE](#tactics2d.map.writer.XodrWriter.build) 时，即使车道已有中心线也需要左边界。
- 要独立编辑路网并保留命名接口，使用 [DraftMap.copy](#tactics2d.map.DraftMap.copy)。

[道路接口](#tactics2d.map.generator.road_segment.interface) · [路口车道配对](#tactics2d.map.generator.road_segment.intersection.movement.pair_movement_lanes) · [可视化地图与轨迹](../tutorial/dataset_visualization.ipynb)

## Lanelet2 修复 {#lanelet2-repairs}

车道轮廓自交时，先检查 [repair_lanelet_map](#tactics2d.map.repair_lanelet_map) 返回的修复记录，再导出地图。
拆出的区域保留 `source_lane_id`。

## 提取局部地图

--8<-- "docs/api/map.md:extract"

仅有中心线的车道，或依赖区域外标线的 Lanelet2 规则，宜用 [select](#tactics2d.map.Map.extract) 保留完整要素。
OSM 转向限制须保留全部成员，SUMO 转向须保留经过指定途经车道的完整内部路径。
被移除的连接见 `external`，未解析的 OpenDRIVE 车道对见 `Junction.custom_tags["unresolved_lane_links"]`。

连续裁剪使用 `clip` 和 `topology_depth=0`。切开车道需要左右边界，停车点的投影落入保留段时才继续生效。
横向邻接需共享一段边界。同一 SUMO 道路上编号连续的车道若纵向重叠，允许最多 1 厘米的横向偏差。

多次调用 [MapFilter.extract](#tactics2d.map.extraction.MapFilter.extract) 可复用同一 `MapIndex`，源图修改后须重建。
信号历史使用绝对毫秒的左闭右开区间。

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

::: tactics2d.map.writer.XodrWriter
    options: {show_root_full_path: false, members: [build, reference_line_points]}

::: tactics2d.map.converter
    options: {toc_label: 格式转换}

::: tactics2d.map.generator
    options: {toc_label: 道路生成}

## 道路截面与路口 {#road-sections-and-intersections}

沿从路口向外的参考线量取弧长（米），航向角以逆时针为正（弧度）。
`road_station` 使用道路**半宽**，横截线从右指向左。
增减车道时，可用 `RoadTransition.build_on_reference` 固定窄端的边界点和航向。

--8<-- "docs/api/map.md:members"

### 选择路口布局 {#choosing-an-intersection-layout}

`Intersection.plan` 给出车道配对，`classified_movements` 同时给出转向类型，`build` 构造路网草图。
车道沿行驶方向从左到右编号。

各路臂独立选择截面位置时用 `Intersection.build_on_references`。
下方的同步搜索要求每条路臂的进出车道数相等且没有转向口袋。

::: tactics2d.map.generator.road_segment.intersection.layout
    options: {heading_level: 3, show_root_full_path: false, members: [try_build_intersection_on_references]}

::: tactics2d.map.generator.road_segment.intersection.movement
    options: {heading_level: 3, show_root_full_path: false, members: [pair_movement_lanes]}

选用连接线模板前请检查曲率超限量 `curvature_excess` 和铺装覆盖。
连续搜索时可用 `surface_error` 评价一条中心线，或用 `batch_surface_error` 按输入顺序返回各候选的分数。

::: tactics2d.map.generator.road_segment.intersection.connector
    options: {heading_level: 3, show_root_full_path: false, members: [ConnectorSurface, iter_connector_templates, search_connector_geometry]}

### 在共享铺装上连接车道路径 {#joining-lane-paths-on-shared-pavement}

向转向求解器传入原始铺装多边形。求解器通过 `movement_pavement` 将边界外扩 2 厘米，
每条车道超出外扩边界的面积不得超过 0.01 平方米。

1. 需要车道片段时用 `plan_region_movements`，需要几何数组时用 `build_region_movement_geometries`，直接构造草图用 `build_intersection_in_region`。
2. 有 **k** 个中间导向截面时，每条序列连同起终点须提供 **k + 2** 个车道编号。
3. 共享状态上各中心线端点沿 **x、y 两轴的误差均不得超过 1 毫米**。`assemble_lane_paths` 接管车道和标线，原地添加 ID 前缀。每个片段只能使用一次。

::: tactics2d.map.generator.road_segment.intersection.surface
    options: {heading_level: 3, show_root_full_path: false, members: [movement_pavement, plan_region_movements, guided_movement_geometries, build_movement_lane, assemble_lane_paths, build_region_movement_geometries, build_intersection_in_region, IntersectionMovementError]}
