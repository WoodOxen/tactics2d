<div class="page-path">Python API <span>/</span> tactics2d.display</div>

# Scene visualization {#scene-visualization}

Render a scene in a window or browser, or export frames as images and animations.

Import `NullBackend` or `create_display_backend` from `tactics2d.display` for
headless runs. Using `create_display_backend("none")` leaves the graphical
backends, Web preview and dataset parsers unloaded.

`RenderManager.remove_sensor(id_)` releases the sensor's participant binding.
`RenderManager.reset()` does this for all sensors. Bind a reused camera again.

Matplotlib plots LiDAR returns in map coordinates (metres), including in PNG
exports. Marker sizes use display units. Rendering leaves the input points unchanged.

[Preview a scene in the browser](../tutorial/browser_frontend.md)

::: tactics2d.display
    options: {toc_label: Display API}

::: tactics2d.display.renderers
    options: {toc_label: Renderers}

::: tactics2d.display.renderers.web
    options: {toc_label: Browser API}
