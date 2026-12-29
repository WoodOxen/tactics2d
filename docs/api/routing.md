<div class="page-path">Python API <span>/</span> tactics2d.routing</div>

# Route planning

Use [`Router`](#tactics2d.routing.Router){#route-by-road-user} to find a lane sequence between two positions on a [map](map.md). Specify a road user to check [lane access](map.md#tactics2d.map.query.SemanticMapQuery.can_pass){#lane-access}.

[Plan a route on a WOMD map](../tutorial/routing.ipynb) · [Lane access in InterSim and LimSim](behavior.md#vehicle-lane-access)

## Recover a route from a recording {#recorded-routes}

<!-- --8<-- [start:recorded] -->
```python
from tactics2d.routing import extract_all_lane_sequences

routes = extract_all_lane_sequences(participants, map_, reference_frame)
```
<!-- --8<-- [end:recorded] -->

[Route extraction](#tactics2d.routing.extract_all_lane_sequences) uses the lane visit at `reference_frame` in milliseconds.
On A → B → A → C, taking over during the second visit to A returns A → C.
The dwell threshold includes observations before takeover within that visit.

## Plan several routes on one map {#batch-routing}

[Router.plan_many](#tactics2d.routing.Router.plan_many) shares a graph across requests in metres.
Start a new batch after changing the map, permissions or routing costs.

<!-- --8<-- [start:batch] -->
```python
from tactics2d.routing import Router

router = Router(participant="car")
requests = [((0.5, 1.0), (1.0, 49.0)), ((1.0, 49.0), (0.5, 1.0))]
routes = router.plan_many(map_, requests)
for route in routes:
    if not route.is_empty:
        print(route.lane_ids, route.total_cost)
```
<!-- --8<-- [end:batch] -->

::: tactics2d.routing
    options: {toc_label: Routing API}
