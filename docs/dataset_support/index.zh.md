# 数据集支持

点击数据集名称前往数据提供方申请文件。可按[可视化教程](../tutorial/dataset_visualization.ipynb)查看自己的录制，也可打开 GIF 预览样例。

--8<-- "docs/dataset_support/index.md:catalog"

## 选择文件

- **nuPlan** 使用 SQLite 日志和 GeoPackage 地图。
- **nuScenes** 使用 JSON 元数据和 `maps/expansion` 中的 v1.3 矢量地图，无需下载图像和点云。
- **SWIFTraj** 使用 CSV 或 Parquet 文件及同名 JSON 元数据，也可直接读取单条录制的 ZIP 文件。分卷文件需要先合并。默认保留实测位置，可用 `SWIFTrajParser(smooth=True)` 开启因果滤波。参考地图的构建命令见 [SWIFTrajParser](../api/dataset_parser.zh.md#tactics2d.dataset_parser.SWIFTrajParser)。
- **WOMD** 使用存放场景协议数据的 TFRecord 分片，可保留官方文件名。[路由教程](../tutorial/routing.ipynb)展示了如何使用场景中的车道图。
