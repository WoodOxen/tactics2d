<div class="page-path">Python API <span>/</span> tactics2d.geometry</div>

# Geometry

Measure distances and curvature along a polyline, project a position onto a reference path or construct a vehicle footprint.

Before computing curvature, [remove consecutive duplicate vertices](#tactics2d.geometry.polyline.remove_repeated_vertices).
Use the segment lengths from [`segment_lengths_and_curvatures()`](#tactics2d.geometry.polyline.segment_lengths_and_curvatures) to locate each curvature value along the road. The distances from the start in metres are `lengths.cumsum()[:-1]`.

Use [`left_normals_batch()`](#tactics2d.geometry.polyline.left_normals_batch) for polylines with the same number of samples. Each `(N, 2)` sequence in the input gets its own left normals, oriented along the point order.

Use `segment_lengths_and_turns(points)` to measure signed changes in heading in radians.
For unsigned curvature on one path or a batch of shape `(..., N, 2)`, use
`segment_lengths_and_abs_curvatures(points, min_spacing=...)`. The positive minimum
spacing in metres bounds the denominator at each interior vertex. The function retains
repeated vertices. For a Shapely line, `line_heading(line, s)` measures the direction
between stations half a metre either side of `s`, clipped to the line endpoints.

For two oriented Shapely lines, `interpolate_centerline(left, right, sample_count)`
returns the line through their XY midpoints. `sample_line_distances(left, right, sample_count)`
returns the distance between each pair in coordinate units. Both operations pair equal
fractions of each line's own length and preserve point order. On a bend, the distance
between a pair can differ from the shortest distance to the opposite line.

[`SurfaceIndex.outside_fraction()`](#tactics2d.geometry.spatial.SurfaceIndex.outside_fraction) gives the fraction of the vehicle footprint outside the road surface.

[Lane geometry](map.md#tactics2d.map.element.Lane) · [Lane-level routing on WOMD](../tutorial/routing.ipynb)

::: tactics2d.geometry
    options: {toc_label: Geometry API}

<!-- --8<-- [start:members] -->
::: tactics2d.geometry.polyline
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.geometry.frenet
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.geometry.spatial
    options: {heading_level: 3, show_root_full_path: false}
<!-- --8<-- [end:members] -->
