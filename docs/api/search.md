<div class="page-path">Python API <span>/</span> tactics2d.search</div>

# Path search

Use `tactics2d.search` to navigate around obstacles on a grid or find the
least expensive path on a weighted graph. For lane connections and access
rules, see [route planning](routing.md).

## Navigate around a grid obstacle {#grid-search}

Each cell is one metre across. Block the first two cells in the middle
column and find a path from `(0, 0)` to `(2, 0)`.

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

<div class="output-caption">Output</div>

```text
[[0, 0], [0, 1], [0, 2], [1, 2], [2, 2], [2, 1], [2, 0]]
```

Index the array as `grid[y, x]`. Both endpoints and the returned path use
`(x, y)` coordinates. With four neighbors, each move is horizontal or
vertical, so the path passes through the gap at `(1, 2)`. If the search
fails, `Dijkstra.plan()` returns `None`.

Pass `boundary` as `(xmin, xmax, ymin, ymax)`. Dividing the x and y spans by
`grid_resolution` should give the number of columns and rows respectively.
Use `connectivity=8` to include diagonal edges.

## Compare costs on a directed graph {#weighted-graph}

If you have a sparse adjacency matrix, pass node indices directly to
`plan_graph()`. Entry `(i, j)` holds the cost of the edge from `i` to `j`.
A zero indicates that the edge is absent.

```python
from scipy.sparse import csr_matrix

from tactics2d.search import Dijkstra

graph = csr_matrix([[0, 2, 8], [0, 0, 3], [0, 0, 0]])
for start, target in [(0, 2), (2, 0)]:
    nodes, cost = Dijkstra.plan_graph(start, target, graph)
    print([int(i) for i in nodes], cost)
```

<div class="output-caption">Output</div>

```text
[0, 1, 2] 5.0
[] inf
```

Going straight from node 0 to node 2 costs 8. Going through node 1 costs
only 5. The reverse trip has no path, so the result contains an empty list
of nodes and an infinite cost.

## Choose a search algorithm {#choose-planner}

| Task | Algorithm and inputs |
| --- | --- |
| Find a shortest path with positive edge costs | `Dijkstra` uses edge costs alone. `AStar` also takes a heuristic for the remaining cost |
| Search a grid backwards from the goal | `DStar` takes a sparse graph and a heuristic |
| Account for steering and collisions | `HybridAStar` takes `(x, y, heading)` poses with headings in radians and a collision check |
| Sample continuous space | `PRM` builds a roadmap. `RRT`, `RRTStar` and `RRTConnect` grow search trees |
| Compare rewards for possible actions | `MCTS` takes functions for expansion, simulation, termination and reward |

Watch the order of node expansion in the [graph search tutorial](../tutorial/graph_search_demo.ipynb).
The [sampling tutorial](../tutorial/sampling_search_demo.ipynb) shows how
trees and roadmaps grow.

::: tactics2d.search
    options:
        heading_level: 2
        toc_label: Search API
        members_order: [__all__, source]
        separate_signature: true
