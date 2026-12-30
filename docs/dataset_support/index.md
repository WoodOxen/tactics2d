# Dataset support

Follow a dataset link to request the files from the provider. The [visualization tutorial](../tutorial/dataset_visualization.ipynb) shows how to inspect a recording. Open a GIF to preview a scene without downloading the dataset.

<!-- --8<-- [start:catalog] -->
| Dataset | Parser | Notebook | GIF |
| --- | --- | --- | --- |
| <span id="highd"></span>[highD](https://levelxdata.com/highd-dataset/) | [LevelXParser](../api/dataset_parser.md#tactics2d.dataset_parser.LevelXParser) | [highD](highd.ipynb) | [highD 3](../assets/replay_dataset/highD_loc_3.gif) |
| <span id="ind"></span>[inD](https://levelxdata.com/ind-dataset/) | [LevelXParser](../api/dataset_parser.md#tactics2d.dataset_parser.LevelXParser) | [inD](ind.ipynb) | [inD 4](../assets/replay_dataset/inD_loc_4.gif) |
| <span id="round"></span>[rounD](https://levelxdata.com/round-dataset/) | [LevelXParser](../api/dataset_parser.md#tactics2d.dataset_parser.LevelXParser) | [rounD](round.ipynb) | [rounD 0](../assets/replay_dataset/rounD_loc_0.gif) |
| <span id="exid"></span>[exiD](https://levelxdata.com/exid-dataset/) | [LevelXParser](../api/dataset_parser.md#tactics2d.dataset_parser.LevelXParser) | [exiD](exid.ipynb) | [exiD 6](../assets/replay_dataset/exiD_loc_6.gif) |
| [uniD](https://levelxdata.com/unid-dataset/) | [LevelXParser](../api/dataset_parser.md#tactics2d.dataset_parser.LevelXParser) | [uniD](unid.ipynb) | — |
| <span id="argoverse-2"></span>[Argoverse 2](https://www.argoverse.org/av2.html) | [Argoverse2Parser](../api/dataset_parser.md#tactics2d.dataset_parser.Argoverse2Parser) | — | [AV2](../assets/replay_dataset/argoverse_sample.gif) |
| [CitySim](https://github.com/ozheng1993/UCF-SST-CitySim-Dataset/blob/main/asset/MainPage/Data_Request_Form.pdf) | [CitySimParser](../api/dataset_parser.md#tactics2d.dataset_parser.CitySimParser) · [CitySimCatalog](../api/dataset_parser.md#tactics2d.dataset_parser.CitySimCatalog) | [CitySim](citysim.ipynb) · [Catalog](citysim_catalog.ipynb) | — |
| <span id="dragon-lake-parking-dlp"></span>[Dragon Lake Parking](https://sites.google.com/berkeley.edu/dlp-dataset) | [DLPParser](../api/dataset_parser.md#tactics2d.dataset_parser.DLPParser) | [DLP](dlp.ipynb) | [DLP](../assets/replay_dataset/dlp_sample.gif) |
| [DriveInsightD](https://driveinsight.io) | [DriveInsightDParser](../api/dataset_parser.md#tactics2d.dataset_parser.DriveInsightDParser) | [DriveInsightD](driveinsightd.ipynb) | — |
| <span id="interaction"></span>[INTERACTION](https://interaction-dataset.com/) | [InteractionParser](../api/dataset_parser.md#tactics2d.dataset_parser.InteractionParser) | — | [USA GL](../assets/replay_dataset/DR_USA_Intersection_GL.gif) · [DEU OF](../assets/replay_dataset/DR_DEU_Roundabout_OF.gif) |
| NGSIM | [NGSIMParser](../api/dataset_parser.md#tactics2d.dataset_parser.NGSIMParser) | — | — |
| <span id="nuplan"></span>[nuPlan](https://www.nuscenes.org/nuplan#download) | [NuPlanParser](../api/dataset_parser.md#tactics2d.dataset_parser.NuPlanParser) | [nuPlan](nuplan.ipynb) | — |
| <span id="nuscenes"></span>[nuScenes](https://www.nuscenes.org/nuscenes) | [NuScenesParser](../api/dataset_parser.md#tactics2d.dataset_parser.NuScenesParser) | — | — |
| [SWIFTraj](https://doi.org/10.5281/zenodo.18804177) | [SWIFTrajParser](../api/dataset_parser.md#tactics2d.dataset_parser.SWIFTrajParser) | — | — |
| <span id="waymo-open-dataset-v12-womd"></span>[Waymo Open Motion Dataset](https://waymo.com/open/download/) | [WOMDParser](../api/dataset_parser.md#tactics2d.dataset_parser.WOMDParser) | [WOMD](womd.ipynb) | [WOMD](../assets/replay_dataset/womd_sample.gif) |
<!-- --8<-- [end:catalog] -->

## Choosing files

- **nuPlan** uses SQLite logs and GeoPackage maps.
- **nuScenes** uses JSON metadata and v1.3 vector maps in `maps/expansion`. Camera images and point clouds are optional.
- **SWIFTraj** uses a CSV or Parquet file with matching JSON metadata, or a single-recording ZIP. Assemble split volumes first. The parser keeps measured positions by default. Use `SWIFTrajParser(smooth=True)` for causal filtering. See [SWIFTrajParser](../api/dataset_parser.md#tactics2d.dataset_parser.SWIFTrajParser) for the reference map command.
- **WOMD** uses scenario protos. Keep the official TFRecord shard names. The [routing tutorial](../tutorial/routing.ipynb) uses the lane graph from a scenario.
