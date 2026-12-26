<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# 地图与车道 {#maps-and-lanes}

用 `tactics2d.map` 读取路网、查看车道几何，再用 `Router` 规划路线。以下示例可在仓库根目录运行。

## SUMO 路线规划 {#sumo}

读取一个左行路网，为小汽车规划通过路口的路线。起终点使用局部坐标，单位为米。

```python
from tactics2d.map.parser import NetXMLParser
from tactics2d.routing import Router

map_ = NetXMLParser().parse("tests/cases/NetXMLSamples/lefthand.net.xml")
route = Router(participant="car").plan(map_, (98.4, 45), (150, 101.6))
print([map_.lanes[i].custom_tags["sumo_id"] for i in route.lane_ids])
```

<div class="output-caption">运行结果</div>

```text
['SC_1', ':C_3_0', ':C_20_0', 'CE_1']
```

两个以 `:` 开头的 ID 表示路口内部车道。
`NetXMLParser` 根据 `connection` 建立前后继，依次经过 `via` 指定的路口内部车道。
如果内部车道缺失或被解析器跳过（例如 `dir="T"` 指定的掉头车道），该转向保持断开。

路网提供显式连接表时，几何补链会保留原有转向和断头路。普通路段按相邻车道编号建立左右邻道，
左行和右行路网的左右方向均相对于行驶方向。路口内部车道只沿指定连接通行，不自动推断换道关系。

SUMO 的 `passenger` 对应 `car`，另支持 `bus`、`emergency`、`bicycle` 和 `pedestrian`。
车道上的 `allow`、`disallow` 优先于车道子类型，连接上的限制只影响该次转向。
`changeLeft` 和 `changeRight` 按驶出的源车道判断。不指定 `participant` 时保留完整拓扑。

## OpenDRIVE 路线规划 {#opendrive}

在十字路口规划路线，再检查小汽车能否通过起始车道上距入口 5 米的位置。坐标单位为米。

```python
from tactics2d.map.parser import XODRParser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing import Router

map_ = XODRParser().parse("tests/cases/XodrSamples/FourWayStop.xodr")
route = Router(participant="car").plan(map_, (-35.56, -4.97), (41.78, -5.02))
print([map_.lanes[i].custom_tags["xodr_road_id"] for i in route.lane_ids])
query = SemanticMapQuery(map_)
print(query.can_pass(route.start_lane_id, "car", s=5.0))
```

<div class="output-caption">运行结果</div>

```text
['0', '24', '1']
True
```

这条路线依次经过道路 `0`、`24`、`1`。解析器根据道路的左右行规则和车道的 `direction`
确定行驶方向，并据此排列中心线和左右边界。双向车道会生成两条有向车道，路由匹配起终点时
会考虑两个方向。车道前后继由车道链接、道路接触点和路口 `laneLink` 决定，几何补链不会增加额外转向。

解析器同时支持旧版 `access` 的 `restriction` 属性和 OpenDRIVE 1.8 的 `restriction` 子元素。
`passengerCar` 对应 `car`，另支持 `bus`、`emergency`、`bicycle` 和 `pedestrian`。
新的 `sOffset` 处重新定义准入规则。标线的 `increase` 和 `decrease` 按带正负号的车道编号判断，
`none` 禁止双向跨越，即使标线是虚线。局部查询的距离从当前车道行驶方向的起点量起。
[路由规划](routing.zh.md) 要求整条车道可通行，换道时还要求沿途所有标线段都允许跨越。

## 读取车道中心线 <span id="_1"></span> {#lane-centerlines}

路由、投影和绘图统一使用 `lane.centerline()`，返回沿行驶方向排列的 Shapely `LineString`。
若没有显式中心线且无法从两侧边界推导，则返回 `None`。
只想查看直接提供的中心线时，读取 `lane.explicit_centerline`。

```python
from shapely.geometry import LineString
from tactics2d.map.element import Lane

lane = Lane(
    "A",
    left_side=LineString([(0, 2), (10, 2)]),
    right_side=LineString([(0, 0), (10, 0)]),
    centerline=LineString([(0, 1), (4, 1.2), (10, 1)]),
)
print(lane.centerline().coords[1])
lane.set_centerline(None)
inferred = lane.centerline(sample_spacing_m=0.5)
print(len(inferred.coords))
```

<div class="output-caption">运行结果</div>

```text
(4.0, 1.2)
21
```

显式中心线使用与边界同一坐标系的非空二维折线，单位为米。传入不同采样间距时仍保留原始采样点。
从边界推导时，默认最大采样间距为 10 米，至少取 10 个点。间距传 `None` 时固定取 10 个点。
替换边界或调用 `set_centerline()` 后，相关缓存会失效。对车道做坐标变换时，显式中心线也需同步变换。

构造车道时仍兼容旧的 `custom_tags["centerline"]` 坐标。后续修改请调用 `set_centerline(line)`。
解析器直接将显式中心线存入车道。若车道没有显式中心线，SUMO 导出会沿用原有的采样规则。

## 导入地图几何 <span id="_2"></span> {#imported-geometry}

- `OSMParser` 批量投影节点。地图边界和节点使用同一投影和原点。未同时配置投影规则和 GPS 原点时，以第一个未删除的节点为局部坐标原点。
  Lanelet2 边界按车道行驶方向排列，可能与原始 way 的点序相反。
- `XODRParser` 按道路参考线顺序保留采样点和对应曲率。清理边界时保留各段端点，包括短连接段。
- `NetXMLParser` 保留文件提供的路口轮廓，仅在缺失时使用车道边界端点估算。
- `GISParser` 按文件、要素和子线段的顺序读取折线，沿用 NGSIM 的英尺坐标约定，
  将 XY 转为米并舍弃 Z。

::: tactics2d.map
    options:
        heading_level: 2
        toc_label: 地图对象 API

### 批量更新地图 {#batch-updates}

在 `with map_.batch_load():` 中连续调用 `add_*` 方法，可以批量创建节点几何并更新地图边界。
添加后即可按 ID 查找元素。空间查询和读取边界时会计入刚加入的元素。
退出最外层代码块时会完成剩余更新，发生异常前已加入的元素也会保留。

::: tactics2d.map.element
    options:
        heading_level: 2
        toc_label: 地图元素
        members: [Node, RoadLine, Lane, Area, Regulatory, Map]

::: tactics2d.map.parser
    options:
        heading_level: 2
        toc_label: 地图解析

::: tactics2d.map.converter
    options:
        heading_level: 2
        toc_label: 格式转换

::: tactics2d.map.generator
    options:
        heading_level: 2
        toc_label: 道路生成
