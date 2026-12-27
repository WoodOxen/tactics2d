# Dataset Support

This page visualizes sample traffic scenarios of every dataset that `Tactics2D` supports. If you want to propose new datasets to be supported by `Tactics2D`, please raise an [issue](https://github.com/WoodOxen/tactics2d/issues).

## SWIFTraj

Read a single recording from CSV or nested Parquet with the matching JSON, or
supply a ZIP containing one Parquet member and its JSON. Use an assembled
recording for split volumes. The reader loads the selected columns in memory.
Obtain recordings separately, for example the [public highway sample](https://doi.org/10.5281/zenodo.18804177).
Run the map command from the repository root with a new output path.

```python
from tactics2d.dataset_parser import SWIFTrajParser

parser = SWIFTrajParser()
bounds = parser.get_time_range("recording.zip")
vehicles, actual = parser.parse_trajectory("recording.zip", time_range=(0, 10000))
```

```bash
python -m tools.swiftraj.build_map recording.zip reference.json
```

```python
reference = parser.parse_map("reference.json")
```

Keep the source ground axes in metres for both layers. Times are inclusive
milliseconds rounded from frame index times the configured interval in seconds.
Drop imputed points and skip null coordinates with a warning. At each segment
start the velocity and heading are unknown and represented by zero. Use the
first displacement for velocity, then apply a causal alpha-beta filter (0.65,
0.25). Heading follows velocity above 0.5 m/s and otherwise holds its last value.
Use `SWIFTrajParser(smooth=False)` to check measured positions near sudden events.

For ZIPs with road annotations the builder checks the affine pixel-to-ground
transform against all observed pairs (5 cm maximum error). Invalid geometry
stops the build unless explicitly excluded with `--allow-partial`. Inspect
`excluded` before use. Without annotations, the builder shows observed 2 m cells
and a continuous example trace per eligible lane ID (at least five samples
and 5 m displacement). These are reference layers only. No routing topology,
drivable extent or lane boundaries are inferred from vehicle motion.

## HighD

HighD is a dataset collected by Aachen University, German. This dataset "includes post-processed trajectories of 110 000 vehicles including cars and trucks extracted from drone video recordings at German highways around Cologne during 2017 and 2018. At six different locations, 60 recordings were made with an average length of 17 minutes (16.5 h in total) covering a road segment of about 420 m length. Each vehicle is visible for a median duration of 13.6 s."

An insight of HighD can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/highD.ipynb). For those interested in accessing the complete dataset, please follow this [link](https://www.highd-dataset.com/).

1. Location 1

    ![highD_loc_1](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/highD_loc_1.gif)

2. Location 2

    ![highD_loc_2](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/highD_loc_2.gif)

3. Location 3

    ![highD_loc_3](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/highD_loc_3.gif)

4. Location 4

    ![highD_loc_4](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/highD_loc_4.gif)

5. Location 5

    ![highD_loc_5](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/highD_loc_5.gif)

6. Location 6

    ![highD_loc_6](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/highD_loc_6.gif)

## InD

InD is a dataset collected by Aachen University, German. This dataset "contains more than 11500 road users including vehicles, bicyclists and pedestrians at intersections in Germany. The dataset consists of 10 hours of measurement data from four intersections".

An insight of InD can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/inD.ipynb). For those interested in accessing the complete dataset, please follow this [link](https://www.ind-dataset.com/).

1. Location 1

    ![inD_loc_1](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/inD_loc_1.gif)

2. Location 2

    ![inD_loc_2](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/inD_loc_2.gif)

3. [TODO] Location 3: The annotation of location 3 will be improved later.

4. Location 4

    ![inD_loc_4](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/inD_loc_4.gif)

## RounD

RounD is a dataset collected by Aachen University, German. This dataset "contains a total of six hours of recordings with more than 13,746 road users including cars, vans, trucks, buses, pedestrians, bicycles and motorcycles" from three roundabouts.

An insight of RounD can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/rounD.ipynb). For those interested in accessing the complete dataset, please follow this [link](https://www.round-dataset.com/).

1. Location 0

    ![rounD_loc_0](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/rounD_loc_0.gif)

2. Location 1

    ![rounD_loc_1](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/rounD_loc_1.gif)

3. Location 2

    ![rounD_loc_1](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/rounD_loc_2.gif)

## ExiD

ExiD is a dataset collected by Aachen University, German. This dataset contains "92 separate recordings (more than 16 hours of video) with traffic at seven different measurement locations at entries and exits of the German Autobahn...The data also contains variations in form of different speed limits on the highways: four locations have no speed limit, two locations have a speed limit of 100 km/h and one location has a speed limit of 120 km/h."

An insight of ExiD can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/exiD.ipynb). For those interested in accessing the complete dataset, please follow this [link](https://www.exid-dataset.com/).

1. Location 0

    ![exiD_loc_0](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/exiD_loc_0.gif)

2. Location 1

    ![exiD_loc_1](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/exiD_loc_1.gif)

3. Location 2

    ![exiD_loc_2](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/exiD_loc_2.gif)

4. Location 3

    ![exiD_loc_3](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/exiD_loc_3.gif)

5. Location 4

    ![exiD_loc_4](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/exiD_loc_4.gif)

6. Location 5

    ![exiD_loc_5](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/exiD_loc_5.gif)

7. Location 6

    ![exiD_loc_6](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/exiD_loc_6.gif)

## Argoverse 2

Argoverse 2, curated by Argo AI, is sourced from six prominent U.S. cities, namely Austin, Detroit, Miami, Pittsburgh, Palo Alto, and Washington, D.C. The motion forecasting dataset "encompasses 250,000 scenarios featuring trajectory data" spanning across 10 distinct object types. "Each scenario, lasting 11 seconds, incorporates the 2D, birds-eye-view centroid, and heading information of each tracked object, sampled at 10 Hz." In its entirety, the dataset spans 763 hours and covers a distance of 2110 km.

An insight of Argoverse 2 can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/Argoverse.ipynb). For those interested in accessing the complete dataset, please follow this [link](https://www.argoverse.org/av2.html).

![Argoverse_sample](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/argoverse_sample.gif)

## Dragon Lake Parking (DLP)

DLP dataset is collected  by University of California, Berkeley, CA, USA. "The entire DLP dataset contains 30 scenes, 317, 873 frames, 5, 188 agents, and 15, 383, 737 instances".

An insight of DLP can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/DLP.ipynb). For those interested in accessing the complete dataset, please follow this [link](https://sites.google.com/berkeley.edu/dlp-dataset).

![dlp_sample](https://github.com/MotacillaAlba/image-storage/blob/main/img/dlp_sample.gif?raw=true)

## INTERACTION

INTERACTION dataset is collected by University of California, Berkeley. "In the roundabout scenarios, 10479 trajectories of vehicles from five different locations were recorded for around 365 minutes. Similarly, in the unsignalized intersection scenarios, three locations were included and 14867 trajectories were collected for around 433 minutes. In the merging and lane change scenarios, 10933 trajectories were recorded at two locations for around 133 minutes. Finally, one location was selected for the signalized intersection, which provided 3775 trajectories for around 60 minutes."

An insight of INTERACTION can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/Interaction.ipynb). For those interested in accessing the complete dataset, please follow this [link](https://interaction-dataset.com/).

1. DR_BGR_Intersection_VA

    ![DR_BGR_Intersection_VA](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_BGR_Intersection_VA.gif)

2. DR_CHN_Merging_ZS

    ![DR_CHN_Merging_ZS](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_CHN_Merging_ZS.gif)

3. DR_CHN_Roundabout_LN

    ![DR_CHN_Roundabout_LN](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_CHN_Roundabout_LN.gif)

4. DR_DEU_Merging_MT

    ![DR_DEU_Merging_MT](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_DEU_Merging_MT.gif)

5. DR_DEU_Roundabout_OF

    ![DR_DEU_Roundabout_OF](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_DEU_Roundabout_OF.gif)

6. DR_USA_Intersection_EP0

    ![DR_USA_Intersection_EP0](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_USA_Intersection_EP0.gif)

7. DR_USA_Intersection_EP1

    ![DR_USA_Intersection_EP1](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_USA_Intersection_EP1.gif)

8. DR_USA_Intersection_GL

    ![DR_USA_Intersection_GL](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_USA_Intersection_GL.gif)

9. DR_USA_Intersection_MA

    ![DR_USA_Intersection_MA](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_USA_Intersection_MA.gif)

10. DR_USA_Roundabout_EP

    ![DR_USA_Roundabout_EP](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_USA_Roundabout_EP.gif)

11. DR_USA_Roundabout_FT

    ![DR_USA_Roundabout_FT](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/DR_USA_Roundabout_FT.gif)

## NuPlan

NuPlan is the world's first large-scale planning benchmark for autonomous driving. The data is recorded over 4 cities - Boston, Pittsburgh, Singapore and Las Vegas. The nuPlan v1.0 dataset consists of over 15,000 logs and 1300+ hours of driving data. The nuPlan v1.1 dataset brings multiple improvements over the v1.0 dataset. Meanwhile, some log files are removed to guarantee the accuracy and reliability of the dataset.

An insight of NuPlan can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/NuPlan.ipynb). For those interested in the complete dataset, please follow this [link](https://www.nuscenes.org/nuplan#download).

NuPlan also has its own visualizing toolkit package at [nuplan-devkit](https://github.com/motional/nuplan-devkit/tree/master). The documentation of the devkit is [here](https://nuplan-devkit.readthedocs.io/_/downloads/en/latest/pdf/).

The current `NuPlanParser` converts sqlite log trajectories and geopackage maps into Tactics2D's common structures. It parses tracked participants with 2D position, heading, velocity, dimensions, and type; map lanes and lane connectors with centerlines, boundaries, speed limits, successors, predecessors, and lateral neighbors; plus drivable areas, parking areas, crosswalks, walkways, road segments, junctions, stop polygons, and traffic lights.

## Waymo Open Dataset v1.2 (WOMD)

Waymo Open Motion Dataset is collected by Waymo from six locations: San Francisco, Phoenix, Mountain View, Los Angeles, Detroit, and Seattle. This dataset has "103,354, 20s 10Hz segments (over 20 million frames)" in v1.2 version, equivalent to approximately 574 hours of rich driving scenarios. Each segment has its own 3D map data.

An insight of WOMD can be found in [SCP-CN-001/trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support/blob/main/trajectory_data_analysis/WOMD.ipynb). For those interested in the complete dataset, please follow this [link](https://waymo.com/open/download/).

The current parser expects the Motion Dataset in scenario-proto format. You can either keep the official shard names from `Motion Dataset v1.3.1 -> uncompressed/scenario/{training,validation,validation_interactive}/` or rename one shard to `motion_data_one_scenario.tfrecord` for a compact local sample.

The parser extracts tracked participants, lane boundaries, lane relations, road edges, stop signs, crosswalks, speed bumps, driveway polygons, and dynamic lane signal states. In `Tactics2D`, driveway polygons are stored as `drivable_area`, while dynamic lane signal states are exposed as `traffic_light` regulations with time-indexed state sequences in `custom_tags["states"]`.

For a complete walkthrough, please refer to [docs/dataset_support/womd.ipynb](./womd.ipynb), which includes a dataset overview, a sample-based pattern analysis, a `Tactics2D` integration example, and a GIF demo.

![WOMD_sample](https://cdn.jsdelivr.net/gh/MotacillaAlba/image-storage@main/img/womd_sample.gif)
