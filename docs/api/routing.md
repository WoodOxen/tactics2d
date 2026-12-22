## Route by road user

```python
from tactics2d.routing import Router

route = Router(participant="car").plan(map_, start, goal)
```

Choose `car`, `bus`, `emergency`, `bicycle` or `pedestrian` to restrict both endpoints
and the route. The router returns an empty route if either endpoint is more than
20 metres from an eligible lane or the eligible lanes are disconnected.
The default `participant=None` keeps all lanes available and still checks lane markings.

`SemanticMapQuery.can_pass(lane_id, participant)` checks explicit Lanelet2
`participant:*` tags, then OSM access tags, OpenDRIVE access segments, `Lane.inferred_participants`,
then the lane subtype. A missing subtype leaves the lane open. An unrecognized
subtype requires explicit permission. Use `get_lane_change_permission` with
`participant` and `target_lane_id` to check a specific neighbor. Routing checks
every known boundary segment. Use `can_pass(lane_id, "car", s=15.0)` for access
15 metres along the directed centerline. Omitting `s` checks the entire lane.
Local lane-change queries check the marking and both lanes at the crossing.

For a planner, `query = SemanticMapQuery(map_)` exposes the same choices through
`query.get_passable_successors(lane_id, "car")` and
`query.get_passable_neighbors(lane_id, "left", "car", s=15.0)`. The distance
`s` is in metres along the current lane. With `participant="car"`,
`query.get_reference_path()` stops before a forbidden or disconnected route
segment.

::: tactics2d.routing
