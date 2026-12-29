<div class="page-path">Python API <span>/</span> tactics2d.geometry</div>

# Geometry

Measure distances and curvature along a polyline, project a position onto a reference path or construct a vehicle footprint.

- [Remove duplicate vertices](#tactics2d.geometry.polyline.remove_repeated_vertices) if they have no geometric meaning. The curvature functions retain them.
- Use `lengths.cumsum()[:-1]` to locate [signed curvatures](#tactics2d.geometry.polyline.segment_lengths_and_curvatures) along a road in metres. For batches, [unsigned curvature](#tactics2d.geometry.polyline.segment_lengths_and_abs_curvatures) accepts `(..., N, 2)` arrays.
- Orient both boundaries in the same direction. [Centerline interpolation](#tactics2d.geometry.polyline.interpolate_centerline) and [boundary distances](#tactics2d.geometry.polyline.sample_line_distances) pair equal fractions of each line's length. On a bend, these pairs can differ from nearest points.
- Use [SurfaceIndex.outside_fraction](#tactics2d.geometry.spatial.SurfaceIndex.outside_fraction) for the share of a vehicle footprint outside the road.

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
