<div class="page-path">Python API <span>/</span> tactics2d.geometry</div>

# 几何计算 {#geometry}

计算折线的长度和曲率，将位置投影到参考路径，或构建车身轮廓。

- 曲率函数保留重复顶点。若相邻重合点没有几何意义，可先[去除连续重复顶点](#tactics2d.geometry.polyline.remove_repeated_vertices)。
- 用 `lengths.cumsum()[:-1]` 获取[有符号曲率](#tactics2d.geometry.polyline.segment_lengths_and_curvatures)对应的里程（米）。[无符号曲率](#tactics2d.geometry.polyline.segment_lengths_and_abs_curvatures)支持形状为 `(..., N, 2)` 的批量输入。
- 先统一两侧边界的方向。[中心线插值](#tactics2d.geometry.polyline.interpolate_centerline)和[边界间距](#tactics2d.geometry.polyline.sample_line_distances)按各自长度的相同比例配对。弯道上的配对点可能与最近点不同。
- 用 [SurfaceIndex.outside_fraction](#tactics2d.geometry.spatial.SurfaceIndex.outside_fraction) 计算车身投影落在路面外的面积占比。

[车道几何](map.zh.md#tactics2d.map.element.Lane) · [WOMD 车道级路由](../tutorial/routing.ipynb)

::: tactics2d.geometry
    options: {toc_label: 几何计算 API}

--8<-- "docs/api/geometry.md:members"
