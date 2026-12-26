<div class="page-path">Python API <span>/</span> tactics2d.display</div>

# 场景可视化 {#scene-visualization}

用 `SceneSnapshot` 描述一帧场景，再交给渲染后端在窗口中显示、推送到浏览器或生成 RGB 图像。

## 将车道渲染为 RGB 图像 {#render-snapshot}

用 Matplotlib 绘制一条长 20 米、宽 4 米的车道。顶点采用世界坐标，单位为米。此示例无需打开显示窗口。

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

<div class="output-caption">运行结果</div>

```text
channels 3
dtype uint8
```

渲染第一帧前先调用 `reset()`，后续帧可复用同一后端。返回的 NumPy 数组按高度、宽度、通道数排列。
如需保存图像，在渲染完成后、调用 `close()` 前执行 `backend.save_frame("lane.png")`。

## 选择渲染后端 {#display-backends}

将模式传给 `create_display_backend()`，或在[仿真环境](envs.zh.md)中设置 `render_mode`。

| 模式 | 输出 |
| --- | --- |
| `"human"` | Pygame 交互窗口 |
| `"rgb_array"` | Pygame 离屏相机图像 |
| `"matplotlib"` | RGB 数组，可选保存单帧图像 |
| `"browser"` | 在[浏览器前端](../tutorial/browser_frontend.zh.md)中实时显示 |
| `"none"` | 关闭显示输出 |

## 更新场景 {#update-scene}

已有[地图](map.zh.md)和[交通参与者](participant.zh.md)时，可用 `SceneSnapshotConverter.convert_from_simulator()` 生成每帧快照。
先将交通参与者更新到目标时刻。转换器读取当前位姿，用 `frame` 标记帧号。
如需保留数据集的时间戳，将毫秒值写入 `snapshot.timestamp_ms`。

同一场景复用一个转换器，便于追踪进入和离开画面的参与者。切换场景时调用 `converter.reset()`。

## 录制帧序列 {#record-frames}

将能返回 RGB 数组的后端传给 `GifRecorder` 生成 GIF，或传给 `FrameExporter` 导出带编号的 PNG 序列。
先调用录制器的 `reset()`，然后逐帧调用 `render(snapshot)`，最后用 `close()` 保存并释放后端。
两种录制器都会将帧保存在内存中。导出 GIF 需要 `imageio`，导出 PNG 需要 Pillow。

::: tactics2d.display
    options:
        heading_level: 2
        toc_label: 可视化 API
        members_order: [__all__, source]
        separate_signature: true
