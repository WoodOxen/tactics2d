<div class="page-path">Python API <span>/</span> tactics2d.search</div>

# 路径搜索 {#path-search}

在图或栅格上搜索路径，或在连续空间中通过采样规划无碰撞路径。

[图搜索](../tutorial/graph_search_demo.ipynb) · [采样规划](../tutorial/sampling_search_demo.ipynb)

## 读取搜索结果

使用路径前先检查 [SearchResult.success](#tactics2d.search.SearchResult.success)。
RRT 或 RRT* 搜索失败后，`partial_path` 中可能只有起点。

--8<-- "docs/api/search.md:result"

| 调用 | `path` 数组内容和形状 | `structure` |
| --- | --- | --- |
| Dijkstra 或 A* 的 `plan_graph` | 节点索引，`(n,)` | `None` |
| Dijkstra、A* 或 D* 的 `plan` | 世界坐标 XY，`(n, 2)` | `None` |
| Hybrid A* | XY 和弧度制航向角，`(n, 3)` | `None` |
| RRT 或 RRT* | XY，`(n, 2)` | 一棵 `SearchTree` |
| RRT-Connect | XY，`(n, 2)` | 按起点、终点顺序排列的两棵树 |
| PRM | XY，`(n, 2)` | 包含 `nodes` 和带权 `edges` 的 `Roadmap` |

图和栅格搜索的代价是边权之和，连续空间规划的代价是行驶距离（米）。
即使搜索失败，最后一个 [SearchEvent](#tactics2d.search.SearchEvent) 也包含返回结果。

RRT* 返回路径的长度以 `result.total_cost` 为准。树节点的代价记录该节点上次连边时的估计值。
祖先节点重连后，子孙节点的存储值可能尚未更新。

::: tactics2d.search
    options: {toc_label: 路径搜索 API}
