<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# Dataset parsers {#dataset-parsers}

Read recorded trajectories and maps, then match participants to lanes.

[Supported datasets](../dataset_support/index.md) · [Visualize a recording](../tutorial/dataset_visualization.ipynb)

For WOMD and nuPlan, a reconstructed lane can lack a source road line. Inspect
`lane.custom_tags["missing_line_ids"]` for unresolved boundary IDs by side. Missing
nuPlan speed limits are `None`.

::: tactics2d.dataset_parser
    options: {toc_label: Dataset parser API}
