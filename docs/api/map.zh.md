<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# 地图与车道 {#maps-and-lanes}

导入 [OSM](#tactics2d.map.parser.OSMParser){#_2}、[SUMO](#tactics2d.map.parser.NetXMLParser){#sumo} 或 [OpenDRIVE](#tactics2d.map.parser.XODRParser){#opendrive} 地图，或生成路网。
利用[车道中心线](#tactics2d.map.element.Lane.centerline){#_1}和连接关系[规划路线](routing.zh.md)。

[可视化地图与轨迹](../tutorial/dataset_visualization.ipynb)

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
