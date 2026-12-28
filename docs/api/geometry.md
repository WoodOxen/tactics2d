<div class="page-path">Python API <span>/</span> tactics2d.geometry</div>

# Geometry

Measure distances and curvature along a polyline, project a position onto a reference path or construct a vehicle footprint.

Before computing curvature, [remove consecutive duplicate vertices](#tactics2d.geometry.polyline.remove_repeated_vertices).
Use the segment lengths from [`segment_lengths_and_curvatures()`](#tactics2d.geometry.polyline.segment_lengths_and_curvatures) to locate each curvature value along the road. The distances from the start in metres are `lengths.cumsum()[:-1]`.

Use [`left_normals_batch()`](#tactics2d.geometry.polyline.left_normals_batch) for polylines with the same number of samples. Each `(N, 2)` sequence in the input gets its own left normals, oriented along the point order.

[`SurfaceIndex.outside_fraction()`](#tactics2d.geometry.spatial.SurfaceIndex.outside_fraction) gives the fraction of the vehicle footprint outside the road surface.

[Lane geometry](map.md#tactics2d.map.element.Lane) · [Lane-level routing on WOMD](../tutorial/routing.ipynb)

::: tactics2d.geometry
    options: {toc_label: Geometry API}

::: tactics2d.geometry.polyline
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.geometry.frenet
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.geometry.spatial
    options: {heading_level: 3, show_root_full_path: false}
