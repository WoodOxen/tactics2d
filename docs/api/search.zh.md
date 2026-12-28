<div class="page-path">Python API <span>/</span> tactics2d.search</div>

# 路径搜索 {#path-search}

在图或栅格上搜索路径，或在连续空间中通过采样规划无碰撞路径。

[图搜索](../tutorial/graph_search_demo.ipynb) · [采样规划](../tutorial/sampling_search_demo.ipynb)

## 迁移空间搜索接口

Dijkstra、A*、D*、Hybrid A*、RRT、RRT*、RRT-Connect 和 PRM 都返回
`SearchResult`。先检查 `result.success`，再使用 `result.path`。
当状态为 `no_path` 或 `iteration_limit` 时，主路径为空，`total_cost` 为正无穷。
RRT 和 RRT* 未到达目标时，`partial_path` 提供已探索的路径，可能只有起点。

```python
import numpy as np
from tactics2d.search import Dijkstra, grid_to_csr

graph = grid_to_csr(np.ones((2, 3)))
events = []
result = Dijkstra.plan_graph(0, 5, graph, callback=events.append)
if result.success:
    print(result.path.tolist(), result.total_cost)
assert events[-1].result is result
```

| 调用 | `path` 数组内容和形状 | `structure` |
| --- | --- | --- |
| Dijkstra 或 A* 的 `plan_graph` | 节点索引，`(n,)` | `None` |
| Dijkstra、A* 或 D* 的 `plan` | 世界坐标 XY，`(n, 2)` | `None` |
| Hybrid A* | XY 和弧度制航向角，`(n, 3)` | `None` |
| RRT 或 RRT* | XY，`(n, 2)` | 一棵 `SearchTree` |
| RRT-Connect | XY，`(n, 2)` | 按起点、终点顺序排列的两棵树 |
| PRM | XY，`(n, 2)` | 包含 `nodes` 和带权 `edges` 的 `Roadmap` |

图和栅格搜索的代价是边权之和，连续空间规划的代价是以米为单位的行驶距离。
栅格路径保留世界坐标中的小数。输入沿用算法含义，`grid_resolution` 表示栅格大小，
`step_size` 表示 Hybrid A* 运动步长，`extension_step` 表示树的扩展步长，
`radius` 表示 RRT* 重连半径，`connection_radius` 表示 PRM 连边半径。
PRM 的 `n_samples` 控制采样数，`max_iter` 限制建图后的搜索次数。

原先接收位置参数或字典的进度回调改为 `callback(event)`。
通过 `SearchEvent` 的 `phase`、`iteration` 和 `snapshot` 获取当前阶段、
阶段内迭代序号和算法特有的状态。成功和失败都会收到一次 `complete` 事件，
其 `result` 与函数返回的对象相同。碰撞检测和启发函数的签名保持不变。
`Router.plan` 仍返回 `Route`，MCTS 保留原决策接口。

RRT* 返回路径的长度以 `result.total_cost` 为准。树节点的代价记录该节点上次连边时的估计值。
祖先节点重连后，子孙节点的存储值可能尚未更新。

::: tactics2d.search
    options: {toc_label: 路径搜索 API}
