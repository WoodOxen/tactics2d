<div class="page-path">Python API <span>/</span> tactics2d.display</div>

# 场景可视化 {#scene-visualization}

在窗口或浏览器中查看仿真场景，也可以将画面导出为图片或动图。

无窗口运行时，可从 `tactics2d.display` 导入 `NullBackend` 或 `create_display_backend`。
调用 `create_display_backend("none")` 无需加载图形后端、Web 预览或数据集解析器。

`RenderManager.remove_sensor(id_)` 会解除传感器与参与者的绑定。
`RenderManager.reset()` 对全部传感器执行相同的清理。复用相机时请重新绑定。

Matplotlib 按地图坐标（米）绘制 LiDAR 点云，导出 PNG 时也使用相同的坐标变换。
标记大小使用显示单位，绘制过程不修改原始点坐标。

[在浏览器中预览场景](../tutorial/browser_frontend.zh.md)

::: tactics2d.display
    options: {toc_label: 可视化 API}

::: tactics2d.display.renderers
    options: {toc_label: 渲染器}

::: tactics2d.display.renderers.web
    options: {toc_label: 浏览器 API}
