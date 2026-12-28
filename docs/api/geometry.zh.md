<div class="page-path">Python API <span>/</span> tactics2d.geometry</div>

# 几何计算 {#geometry}

计算折线的长度和曲率，将位置投影到参考路径，或构建车身轮廓。

计算道路曲率前，先[去除连续重复的顶点](#tactics2d.geometry.polyline.remove_repeated_vertices)。
对 [`segment_lengths_and_curvatures()`](#tactics2d.geometry.polyline.segment_lengths_and_curvatures) 返回的各段长度计算 `lengths.cumsum()[:-1]`，即可得到每个曲率值对应的里程（米）。

各条折线采样点数相同时，使用 [`left_normals_batch()`](#tactics2d.geometry.polyline.left_normals_batch) 批量计算左法向量。每条 `(N, 2)` 折线按自身的点序独立确定方向。

用 `segment_lengths_and_turns(points)` 计算有符号转角（弧度）。对单条折线或形状为
`(..., N, 2)` 的一批折线，使用 `segment_lengths_and_abs_curvatures(points, min_spacing=...)`
计算各内点的曲率绝对值。函数保留重复顶点，正数 `min_spacing` 限制分母的最小间距（米）。
对 Shapely 线段，`line_heading(line, s)` 取里程 `s` 前后各半米处的点求航向，超出线段时取相应端点。

对两条有方向的 Shapely 折线，`interpolate_centerline(left, right, sample_count)` 连接各对采样点的
XY 中点，`sample_line_distances(left, right, sample_count)` 返回每对点的距离，单位与坐标相同。
两者都按每条线自身长度的相同比例配对，保留输入点序。弯道上的配对距离可能与到另一条线的最短距离不同。

[`SurfaceIndex.outside_fraction()`](#tactics2d.geometry.spatial.SurfaceIndex.outside_fraction) 返回车身投影落在路面外的面积占比。

[车道几何](map.zh.md#tactics2d.map.element.Lane) · [WOMD 车道级路由](../tutorial/routing.ipynb)

::: tactics2d.geometry
    options: {toc_label: 几何计算 API}

::: tactics2d.geometry.polyline
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.geometry.frenet
    options: {heading_level: 3, show_root_full_path: false}

::: tactics2d.geometry.spatial
    options: {heading_level: 3, show_root_full_path: false}
