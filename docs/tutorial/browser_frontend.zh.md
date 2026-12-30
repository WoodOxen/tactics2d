# 浏览器前端

## 启动前端

运行 `tactics2d start` 打开 `http://127.0.0.1:8765` 的实时视图。
后台运行且不打开浏览器时用 `tactics2d start --background --no-open`。
用 `tactics2d status` 检查服务，用 `tactics2d stop` 停止后台服务。

### 远程模式

服务没有身份验证。仿真机保持默认的本机监听，在工作站运行
`ssh -L 8765:127.0.0.1:8765 user@server` 后打开上面的本地地址。
在可信网络中，`start` 和 `preview` 都可指定 `--host` 和 `--port`。
Python 端用 `FrontendRenderer(host=..., port=...)` 连接。

## 预览示例、地图或数据集

`tactics2d preview demo` 会按需启动服务。预览 Lanelet2 地图用
`tactics2d preview map path/to/map.osm`，普通 OSM 地图加 `--plain-osm`。

跟随 LevelX 车辆时指定整数 ID。找不到匹配的地图时，传入 `--osm path/to/map.osm`。

--8<-- "docs/tutorial/browser_frontend.md:levelx"

预览 NuPlan 日志时，程序会在本地 `maps/` 目录中查找对应的城市地图。

--8<-- "docs/tutorial/browser_frontend.md:nuplan"

## 数据集自动发现

用 `tactics2d start --data-root /mnt/datasets` 指定搜索根目录，或将环境变量
`TACTICS2D_DATA_ROOT` 设为用 `os.pathsep` 分隔的多个路径。服务还会检查 `./data`。
从下拉框选择录制，或在**更多**中手动输入路径。
可用的预览数据源和参数见 `tactics2d preview dataset --help`。

| 数据集 | 根目录下的示例路径 | 地图 |
|---|---|---|
| LevelX | `highD/data/11_tracks.csv` | 已登记的 OSM 配置 |
| NuPlan | `nuPlan/data/cache/<split>/*.db` | GeoPackage 城市地图 |
| NGSIM | `NGSIM/<location>/trajectories*.csv` | 与 CSV 同级的 `gis-files/*.shp` |
| INTERACTION | `INTERACTION/recorded_trackfiles/<scenario>/vehicle_tracks_000.csv` | `INTERACTION/maps/<scenario>.osm` |
| DLP | `DLP/data/DJI_0001_frames.json` | 数据目录或其上级的 `DLP.osm` |
| CitySim | `CitySim/<location>/*.csv` | 可选，按同目录的 `citysim.json` 加载 OpenDRIVE 地图 |
| Argoverse 2 | `Argoverse2/<split>/<scenario>/*.parquet` | 同目录的 `log_map_archive_*.json` |
| DriveInsightD | `DriveInsightD/<id>_scenario.xosc` | 同目录可选的 `.xodr` |
| WOMD | `WOMD/<split>/*.tfrecord*` | 分片内的场景地图 |

不超过 32 MiB 的 WOMD 分片在下拉框中最多列出 50 个场景。
较大分片默认打开首个场景。用 `--file "<分片>/<场景ID>"` 可直接选取指定场景。

## CitySim 配置 {#citysim}

预览从首个有效时间戳开始。每个目录只放同一地点、同一源帧率的录制。
如果 CSV 同目录下没有 `citysim.json`，预览默认按 30 Hz 读取。
使用配置文件时，必须用 `fps` 指定源帧率。将原始 30 Hz 录制降采样到 10 Hz 时，
使用 `{"fps": 30, "target_fps": 10}`，只保留帧号为 3 的整数倍的观测。
已按 10 Hz 重新编号的文件使用 `{"fps": 10}`。

地图模式需要车心经纬度、以米为单位的 OpenDRIVE 水平投影和该地点的航向标定。
将下面的示例配置存为 CSV 旁的 `citysim.json`。参数仅为示例，请按实测值设置。

--8<-- "docs/tutorial/browser_frontend.md:citysim-map"

地图航向以 X 正方向为零、逆时针为正，计算为 `course_axis_deg - course` 后转成弧度。
`offset_m` 是投影后沿 X、Y 轴的固定平移。不同地点需分别标定。默认拒绝
`(-1, -1)` 缺失坐标，显式设置 `"skip_missing_gps": true` 可告警并跳过。
没有经纬度时请省略所有地图参数。

### CitySim 质量筛选

解压可信的 CitySim 4.0 或 5.0 资源包，使用包内工具绑定原始 CSV。
目录会核对文件校验值，默认只读取目标车和邻车均未触发异常规则的窗口。
5.0 的局部车道图使用以米为单位的影像坐标，Y 轴向下。
参见[运行示例](../dataset_support/citysim_catalog.ipynb)。

--8<-- "docs/tutorial/browser_frontend.md:citysim-catalog"

使用自己的 CSV 和标定文件时，运行
`python tools/citysim/build_catalog.py site/recording.csv site/citysim.json out`，
加载窗口时传入 `source="site/recording.csv"`。筛选范围和特定版本的修图方法见
`tools/citysim/README.md`。

## 从 Python 实时发送帧

执行 `tactics2d start` 后，用 [FrontendRenderer](../api/display.zh.md#tactics2d.display.renderers.web.FrontendRenderer)
推送传感器数据。自定义仿真可直接使用 `BEVCamera.update` 返回的地图和参与者数据。

--8<-- "docs/tutorial/browser_frontend.md:live"

脚本自行启停服务时，可用 [FrontendServer](../api/display.zh.md#tactics2d.display.renderers.web.FrontendServer)
复用上面的 `stream` 函数。为该服务单独指定端口和 PID 文件。

--8<-- "docs/tutorial/browser_frontend.md:renderer"

### 回放原生场景 <span id="replay-a-native-scenario"></span>

用 [FrontendRenderer.iter_scenario_frames](../api/display.zh.md#tactics2d.display.renderers.web.FrontendRenderer.iter_scenario_frames)
向已有服务同步推送俯视和跟车画面。文件需包含地图和带航向的自车轨迹。

--8<-- "docs/tutorial/browser_frontend.md:replay"

将每条记录写成一行 JSON 即可保存为服务端录像。

### 多环境共用一个服务器

单独启动服务。每个发布端使用独立的传感器 ID，并在 `send_frame` 中设置
`remove_missing_sensors=False`。使用快照接口时，可用
`BrowserBackend(sensor_id="env-a", exclusive=False)`，关闭该视图时其他视图仍保留。

## 录像

### 浏览器录屏

**录屏**按浏览器实际渲染速度采集当前可见的所有视图。
**兼容模式**将录制上传至服务器，通过 FFmpeg 转为 H.264 MP4。
关闭兼容模式或无法转码时，直接下载原始录制。

### 帧数据录制与回放（服务端）

**帧录制**将当前快照和后续帧逐行写入 JSONL。写入发生在浏览器繁忙检查之前。
选择已保存的录制即可回放。录像回放与数据集预览共用暂停、继续和停止控件。

进度条按本轮已处理的帧数更新，包含浏览器繁忙时丢弃的帧。发送数只统计未丢弃的帧，跨轮累计。

两种来源的 `max_fps` 默认值均为 30，取值限制在每秒 1 至 100 帧。
每帧的时间预算包含传感器数据生成和等待浏览器确认的时间。
生成数据时暂停，继续后会先发送这一帧。空数据集即使启用循环也会立即结束预览。

用 `TACTICS2D_RECORD_DIR` 指定录制目录。默认使用 `XDG_CACHE_HOME`
或 `~/.cache` 下的 `tactics2d/recordings`。

| HTTP 请求 | 请求体 |
|---|---|
| `POST /api/record/start` | 可选 `{"name": "drive"}` |
| `POST /api/record/stop` | — |
| `GET /api/recordings` | — |
| `POST /api/preview/replay` | `{"name": "drive", "max_fps": 30, "loop": false}` |

### Python 端离线渲染

需要 PNG 或 GIF 时，将同一份快照传给能返回像素数组的后端，例如 Matplotlib。见[录制输出](#recording-output)。

## 使用提示

- 刷新实时视图会恢复最新快照。需要回放时选择录像。
- 只有车辆而没有道路时，检查源地图是否包含几何数据。仅凭车道 ID 无法绘制轮廓。
- 指定 `--follow-id` 后，目标首次出现前相机采用其首帧位姿，缺帧和离场后保持最近观测位姿。目标只在有观测的时刻显示。

### 100 Hz 帧率

`max_fps` 将发布频率限制在 1 至 100 Hz。`FrontendRenderer` 默认等待浏览器确认或超时，繁忙时可能丢帧。
`wait_ack=False` 可跳过等待，`drop_if_busy=False` 可关闭服务端繁忙检查。浏览器按顺序应用每次更新，可以合并多次更新后再绘制。
服务端跳过发送时仍会合并变化，在收到上一帧的确认或下次发送时补发完整快照。即使丢掉的是最后一帧，浏览器也能收到最终状态。
用 `send_frame(**row["payload"])` 回放录制文件时，标记为 `replace_state=True` 的快照会替换所有传感器及其地图对象。

## 统一显示后端

Tactics2D 提供统一的 `DisplayBackend` 接口，把所有渲染方式（pygame、浏览器、
matplotlib、null）封装在同一套 API 后面。新代码推荐使用这种方式渲染场景。

### 使用工厂函数

使用 [SceneSnapshot](../api/display.zh.md#tactics2d.display.SceneSnapshot) 时，先调用 `reset` 连接或启动服务。
向 `reset` 传入首帧快照即可直接显示，后续帧用 `render`。

--8<-- "docs/tutorial/browser_frontend.md:backend"

### 与环境集成

使用 `ParkingEnv(render_mode="browser")` 或 `RacingEnv(render_mode="browser")`。
先调用 `env.reset()`，每一步之后调用 `env.render()`，结束时调用 `env.close()`。
单独启动的服务会继续运行。

### 录制输出 <span id="_15"></span> {#recording-output}

用 [FrameExporter](../api/display.zh.md#tactics2d.display.FrameExporter) 和 Pillow 将上面的快照保存为 PNG。
关闭录制器时会自动写入待保存的帧。

--8<-- "docs/tutorial/browser_frontend.md:export"

导出 GIF 时，安装 `imageio`，改用 [GifRecorder](../api/display.zh.md#tactics2d.display.GifRecorder)
并指定文件名和 `fps`。
