<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# 数据解析 {#dataset-parsers}

读取数据集中的轨迹和地图，将交通参与者的轨迹与车道匹配。

[支持的数据集](../dataset_support/index.zh.md) · [可视化轨迹与地图](../tutorial/dataset_visualization.ipynb)

WOMD 和 nuPlan 恢复车道轮廓后，缺失的源边线 ID 分侧保留在
`lane.custom_tags["missing_line_ids"]` 中。nuPlan 缺失限速为 `None`。

::: tactics2d.dataset_parser
    options: {toc_label: 数据解析 API}
