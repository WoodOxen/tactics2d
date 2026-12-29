<div class="page-path">Python API <span>/</span> tactics2d.search</div>

# Path search

Find paths on a graph or grid, or sample collision-free paths in continuous space.

[Graph search](../tutorial/graph_search_demo.ipynb) · [Sampling-based planning](../tutorial/sampling_search_demo.ipynb)

## Read a search result {#migrating-spatial-searches}

Check [SearchResult.success](#tactics2d.search.SearchResult.success) before following the path.
After a failed RRT or RRT* search, `partial_path` may contain only the start.

<!-- --8<-- [start:result] -->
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
<!-- --8<-- [end:result] -->

| Call | `path` as a NumPy array | `structure` |
| --- | --- | --- |
| Dijkstra or A* `plan_graph` | Node indices, shape `(n,)` | `None` |
| Dijkstra, A* or D* `plan` | World XY, shape `(n, 2)` | `None` |
| Hybrid A* | XY and heading in radians, shape `(n, 3)` | `None` |
| RRT or RRT* | XY, shape `(n, 2)` | One `SearchTree` |
| RRT-Connect | XY, shape `(n, 2)` | Start and goal trees, in that order |
| PRM | XY, shape `(n, 2)` | `Roadmap` with `nodes` and weighted `edges` |

Graph and grid costs sum edge weights. Continuous paths use metres.
The final [SearchEvent](#tactics2d.search.SearchEvent) carries the result even on failure.

Use `result.total_cost` for the length of the returned RRT* path. A tree node's
stored cost is the planner's estimate when it was last connected. Rewiring
an ancestor can leave its descendants' stored costs out of date.

::: tactics2d.search
    options: {toc_label: Search API}
