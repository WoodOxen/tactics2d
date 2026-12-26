<div class="page-path">Python API <span>/</span> tactics2d.display</div>

# Scene visualization {#scene-visualization}

A `SceneSnapshot` describes a single frame. Send it to a display backend to
draw the scene in a window, stream it to a browser or capture an RGB image.

## Render a lane to an RGB image {#render-snapshot}

Draw a 20 m × 4 m lane with Matplotlib. The vertices are world coordinates
in metres. This example runs without a display window.

```python
from tactics2d.display import RoadElement, SceneSnapshot, create_display_backend

lane = RoadElement(
    id_="A",
    shape="polygon",
    type_="lane",
    geometry=[(0, 0), (20, 0), (20, 4), (0, 4)],
)
snapshot = SceneSnapshot(frame=0, road_elements={lane.id_: lane})
backend = create_display_backend("matplotlib")
try:
    backend.reset()
    rgb = backend.render(snapshot)
    print("channels", rgb.shape[-1])
    print("dtype", rgb.dtype)
finally:
    backend.close()
```

<div class="output-caption">Output</div>

```text
channels 3
dtype uint8
```

Call `reset()` before the first frame and reuse the backend for subsequent
frames. The result is a NumPy array in `(height, width, channels)` order.
To save the image, call `backend.save_frame("lane.png")` after rendering
and before `close()`.

## Choose a display backend {#display-backends}

Pass the mode to `create_display_backend()` or set `render_mode` on a
[simulation environment](envs.md).

| Mode | Output |
| --- | --- |
| `"human"` | Interactive Pygame window |
| `"rgb_array"` | Off-screen Pygame camera image |
| `"matplotlib"` | RGB array and optional still image |
| `"browser"` | Live frames in the [browser viewer](../tutorial/browser_frontend.md) |
| `"none"` | No display output |

## Update the scene {#update-scene}

With a [map](map.md) and [participants](participant.md), use
`SceneSnapshotConverter.convert_from_simulator()` to build each snapshot.
Update the participants to the desired time first. The converter reads their
current poses and uses `frame` as a label. Set `snapshot.timestamp_ms` to
keep the recording time in milliseconds.

Reuse one converter per scene so it can track participants entering and
leaving the frame. Call `converter.reset()` when switching scenes.

## Record frames {#record-frames}

Wrap a backend that returns RGB arrays in `GifRecorder` for a GIF or
`FrameExporter` for numbered PNGs. Call `reset()` on the recorder, then
`render(snapshot)` for each frame and `close()` to save and release the
backend. Both recorders keep the frames in memory. GIF export uses
`imageio` and PNG export uses Pillow.

::: tactics2d.display
    options:
        heading_level: 2
        toc_label: Display API
        members_order: [__all__, source]
        separate_signature: true
