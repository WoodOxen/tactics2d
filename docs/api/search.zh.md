<div class="page-path">Python API <span>/</span> tactics2d.search</div>

# 路径搜索 {#path-search}

用 `tactics2d.search` 在栅格上绕开障碍物，或在加权图中查找代价最小的路径。要按车道连接和通行权限规划路线，参见[路由规划](routing.zh.md)。

## 在栅格上绕开障碍物 {#grid-search}

每个栅格边长为 1 米。将中间一列的前两个格子设为障碍物，从 `(0, 0)` 出发前往 `(2, 0)`。

```python
import numpy as np

from tactics2d.search import Dijkstra, grid_to_csr

grid = np.ones((3, 3))
grid[:2, 1] = np.inf
graph = grid_to_csr(grid, connectivity=4)
path = Dijkstra.plan(
    start=(0, 0), target=(2, 0), boundary=(0, 3, 0, 3), graph=graph, grid_resolution=1
)
print(path.tolist())
```

<div class="output-caption">运行结果</div>

```text
[[0, 0], [0, 1], [0, 2], [1, 2], [2, 2], [2, 1], [2, 0]]
```

数组按 `grid[y, x]` 读写，起终点和返回的路径点都按 `(x, y)` 排列。
四邻域只允许水平或竖直移动，路径必须经过 `(1, 2)` 的缺口。若没有找到路径，`Dijkstra.plan()` 返回 `None`。

`boundary` 依次指定 `(xmin, xmax, ymin, ymax)`。每个轴向的跨度除以 `grid_resolution`，应分别得到栅格的列数和行数。
用 `connectivity=8` 可增加对角方向的连接。

## 比较有向图中的路径代价 {#weighted-graph}

如果已有稀疏邻接矩阵，可用 `plan_graph()` 直接传入节点编号。矩阵的第 `i` 行、第 `j` 列表示从 `i` 到 `j` 的边权，零表示没有边。

```python
from scipy.sparse import csr_matrix

from tactics2d.search import Dijkstra

graph = csr_matrix([[0, 2, 8], [0, 0, 3], [0, 0, 0]])
for start, target in [(0, 2), (2, 0)]:
    nodes, cost = Dijkstra.plan_graph(start, target, graph)
    print([int(i) for i in nodes], cost)
```

<div class="output-caption">运行结果</div>

```text
[0, 1, 2] 5.0
[] inf
```

从节点 0 直达节点 2 的代价为 8，经过节点 1 只需 5。反向没有可用路径，因此返回空节点列表和无穷大代价。

## 选择搜索算法 {#choose-planner}

| 任务 | 算法与输入 |
| --- | --- |
| 在正权图上查找最短路径 | `Dijkstra` 只需要边权。`AStar` 还需要估计剩余代价的启发函数 |
| 在栅格上从目标反向搜索 | `DStar` 接受稀疏邻接矩阵和启发函数 |
| 考虑车辆转向和碰撞 | `HybridAStar` 使用 `(x, y, heading)` 位姿和碰撞检测函数，航向单位为弧度 |
| 在连续空间采样 | `PRM` 构建路线图，`RRT`、`RRTStar` 和 `RRTConnect` 扩展搜索树 |
| 比较不同行动的回报 | `MCTS` 需要状态扩展、模拟、终止判断和奖励函数 |

[图搜索教程](../tutorial/graph_search_demo.ipynb) 展示了搜索过程中节点的扩展顺序。
[采样规划教程](../tutorial/sampling_search_demo.ipynb) 展示了搜索树和路线图的构建过程。

::: tactics2d.search
    options:
        heading_level: 2
        toc_label: 路径搜索 API
        members_order: [__all__, source]
        separate_signature: true
