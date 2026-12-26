<div class="page-path">Python API <span>/</span> tactics2d.geometry</div>

# Geometry

Use `tactics2d.geometry` to measure a road, track a vehicle along a route
or check how much of its footprint lies outside a road surface. The examples
use local `(x, y)` coordinates in metres.

## Measure road length and curvature {#road-curvature}

This road runs 3 metres along the positive x-axis and turns left by 90°
before continuing for 8 metres. Use `arc_lengths()` to find the distance
to each vertex and `curvature_stats()` to estimate the sharpest turn.

```python
import numpy as np

from tactics2d.geometry import polyline

road = np.array([[0, 0], [3, 0], [3, 4], [3, 8]])
stations = polyline.arc_lengths(road)
stats = polyline.curvature_stats(road)

print("stations", stations.tolist())
print("peak curvature", round(stats["max_abs_curvature"], 3))
```

<div class="output-caption">Output</div>

```text
stations [0.0, 3.0, 7.0, 11.0]
peak curvature 0.449
```

The last distance is the total road length. To locate a point 5 metres
along the road, use `polyline.point_at_arc_length(road, 5)`. This gives `(3, 2)`.

At the turn 3 metres from the start, the heading changes by π/2 radians over
a mean segment length of 3.5 metres, giving 0.449 rad/m. With fewer than
three nonzero segments, `curvature_stats()` returns zero for both curvature
and its rate of change.

## Check the travel direction {#travel-direction}

`polyline.offset(road, 1.5)` moves each vertex 1.5 metres to the left along
its local normal. Reversing the vertex order swaps left and right. If you
know the vehicle's position and heading, use `align_path_with_heading()`
to put the vertices in travel order first.

## Locate a vehicle along a route {#route-progress}

The vehicle is at `(5, 0.9)` and faces the positive x-axis. Orient the
centerline, then use `ReferencePath` to express the vehicle's position as
a distance along the route `s` and a lateral offset `d`.

```python
import numpy as np
from shapely.geometry import LineString

from tactics2d.geometry.frenet import ReferencePath, align_path_with_heading

centerline = np.array([[10, 0], [0, 0]])
route = align_path_with_heading(centerline, x=5, y=0.9, heading=0)
reference = ReferencePath(LineString(route))
point = reference.cartesian_to_frenet(5, 0.9)

print(point.s, point.d)
print(reference.frenet_to_cartesian(point.s, point.d))
```

<div class="output-caption">Output</div>

```text
5.0 0.9
(5.0, 0.9, 0.0)
```

A positive `d` places the vehicle to the left of the route. The inverse
conversion returns `(x, y, heading)`, where `heading` is the route tangent
angle in radians at the projection. When outbound and return legs run
close together, build the reference path from the current leg to avoid
projecting the vehicle onto the other leg.

## Measure the fraction outside the road {#surface-coverage}

Merge adjacent lanes with Shapely and use `oriented_box()` to build a
footprint from the vehicle's center, heading and dimensions. Here 1 metre
of a 4-metre vehicle extends beyond the road.

```python
from shapely import union_all
from shapely.geometry import box

from tactics2d.geometry.spatial import oriented_box

surface = union_all([box(0, 0, 8, 4), box(8, 0, 10, 4)])
footprint = oriented_box(x=9, y=2, heading=0, length=4, width=2)
outside = footprint.difference(surface)
print(f"{outside.area / footprint.area:.0%}")
```

<div class="output-caption">Output</div>

```text
25%
```

Use the [`OffLane` detector](traffic.md#lane-departure) if you only need
to know whether the vehicle has crossed the boundary.

::: tactics2d.geometry
    options:
        heading_level: 2
        toc_label: Geometry API
        separate_signature: true

::: tactics2d.geometry.polyline
    options:
        heading_level: 3
        show_root_full_path: false
        members: [arc_lengths, point_at_arc_length, curvature_stats, offset]
        separate_signature: true

::: tactics2d.geometry.frenet
    options:
        members: [ReferencePath, align_path_with_heading]
        heading_level: 3
        show_root_full_path: false
        separate_signature: true

::: tactics2d.geometry.spatial.oriented_box
    options:
        heading_level: 3
        show_root_full_path: false
        separate_signature: true
