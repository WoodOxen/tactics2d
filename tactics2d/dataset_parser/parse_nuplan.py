# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""NuPlan dataset parser implementation."""

import datetime
import sqlite3
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import LineString, Polygon

from tactics2d.map.element import Area, Junction, Lane, LaneRelationship, Map, Regulatory, RoadLine
from tactics2d.map.element.lane import link_lanes
from tactics2d.participant.element import Cyclist, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

from .boundary_references import resolve_boundary_ids


class NuPlanParser:
    """Parser for the NuPlan dataset.

    The parser converts NuPlan database logs and geopackage maps into Tactics2D
    participants and map elements. It keeps dataset-specific details in
    ``custom_tags`` while exposing common map semantics such as lane
    centerlines, boundaries, successors, neighbors, drivable areas, stop
    polygons, and traffic lights.

    !!! quote "Reference"
        Caesar, Holger, et al. "nuplan: A closed-loop ml-based planning benchmark for autonomous vehicles." arXiv preprint arXiv:2106.11810 (2021).
    """

    _CLASS_MAPPING = {
        "vehicle": Vehicle,
        "bicycle": Cyclist,
        "pedestrian": Pedestrian,
        "traffic_cone": Other,
        "barrier": Other,
        "czone_sign": Other,
        "generic_object": Other,
    }

    _TYPE_MAPPING = {
        "vehicle": "vehicle",
        "bicycle": "bicycle",
        "pedestrian": "pedestrian",
        "traffic_cone": "traffic_cone",
        "barrier": "barrier",
        "czone_sign": "czone_sign",
        "generic_object": "generic_object",
    }

    _ROADLINE_MAPPING = {
        0: ("line_thin", "dashed"),
        1: ("virtual", None),
        2: ("line_thin", "solid"),
        3: ("virtual", None),
    }

    _LANE_TYPE_MAPPING = {0: "road", 1: "bicycle_lane"}

    _STOP_POLYGON_MAPPING = {
        0: "crosswalk_stop_line",
        1: "stop_sign",
        2: "traffic_light",
        3: "turn_stop",
        4: "yield",
    }

    # Millisecond-level timestamp at 2021-01-01 00:00:00.
    _DATETIME = datetime.datetime(2021, 1, 1, 0, 0, 0).timestamp() * 1000

    def get_location(self, file: str, folder: str) -> str:
        """Get the NuPlan location of a single trajectory database."""

        file_path = self._resolve_path(file, folder)
        with sqlite3.connect(file_path) as connection:
            cursor = connection.cursor()
            cursor.execute("SELECT location FROM log;")
            location = cursor.fetchone()[0]

        return location

    def parse_trajectory(
        self, file: str, folder: str, time_range: Tuple[int, int] = None
    ) -> Tuple[dict, Tuple[int, int]]:
        """Parse trajectories from a single NuPlan database file.

        Args:
            file: The name or path of the NuPlan sqlite database file.
            folder: The folder containing ``file``.
            time_range: Optional millisecond range relative to 2021-01-01
                00:00:00. When omitted, the whole database is parsed.

        Returns:
            ``(participants, actual_time_range)`` where participants are
            Tactics2D participant objects and the range is in milliseconds.
        """

        track_infos = {}
        states = {}
        time_stamps = set()
        file_path = self._resolve_path(file, folder)

        if time_range is None:
            time_range = (-float("inf"), float("inf"))

        # Bound the lidar_box scan to the requested time window when it is finite
        # (raw lidar_pc.timestamp is in microseconds since 2021-01-01; the
        # ``time_range`` is in milliseconds relative to ``_DATETIME``).
        if np.isfinite(time_range[0]) and np.isfinite(time_range[1]):
            where = " WHERE lidar_pc.timestamp BETWEEN ? AND ?"
            bound_args = (
                (int(time_range[0]) + self._DATETIME) * 1000,
                (int(time_range[1]) + self._DATETIME) * 1000,
            )
        else:
            where = ""
            bound_args = ()

        with sqlite3.connect(file_path) as connection:
            connection.row_factory = sqlite3.Row
            cursor = connection.cursor()

            cursor.execute(
                """
                SELECT
                    track.token AS track_token,
                    category.name AS category_name,
                    track.width AS width,
                    track.length AS length,
                    track.height AS height
                FROM track
                INNER JOIN category ON category.token = track.category_token
                ORDER BY track.token
                """
            )
            for id_, row in enumerate(cursor.fetchall()):
                category_name = row["category_name"]
                track_infos[row["track_token"]] = {
                    "id_": id_,
                    "participant_cls": self._CLASS_MAPPING.get(category_name, Other),
                    "type_": self._TYPE_MAPPING.get(category_name, category_name),
                    "length": row["length"],
                    "width": row["width"],
                    "height": row["height"],
                }

            cursor.execute(
                f"""
                SELECT
                    lidar_box.track_token AS track_token,
                    lidar_box.x AS x,
                    lidar_box.y AS y,
                    lidar_box.z AS z,
                    lidar_box.width AS width,
                    lidar_box.length AS length,
                    lidar_box.height AS height,
                    lidar_box.yaw AS yaw,
                    lidar_box.vx AS vx,
                    lidar_box.vy AS vy,
                    lidar_box.vz AS vz,
                    lidar_box.confidence AS confidence,
                    lidar_pc.timestamp AS timestamp
                FROM lidar_box
                INNER JOIN lidar_pc ON lidar_pc.token = lidar_box.lidar_pc_token{where}
                ORDER BY lidar_pc.timestamp
                """,
                bound_args,
            )
            for row in cursor:
                time_stamp = int(row["timestamp"] / 1000 - self._DATETIME)
                if time_stamp < time_range[0] or time_stamp > time_range[1]:
                    continue

                track_token = row["track_token"]
                if track_token not in track_infos:
                    continue

                time_stamps.add(time_stamp)
                state = State(
                    frame=time_stamp,
                    x=row["x"],
                    y=row["y"],
                    heading=row["yaw"],
                    vx=row["vx"],
                    vy=row["vy"],
                )
                state.length = row["length"]
                state.width = row["width"]
                state.height = row["height"]
                state.confidence = row["confidence"]
                states.setdefault(track_token, []).append(state)

        participants = {}
        for track_token, track_info in track_infos.items():
            if track_token not in states:
                continue

            id_ = track_info["id_"]
            participant = track_info["participant_cls"](
                id_=id_,
                type_=track_info["type_"],
                trajectory=Trajectory(id_=id_, fps=20, stable_freq=False),
                length=track_info["length"],
                width=track_info["width"],
                height=track_info["height"],
            )
            participant.type_ = track_info["type_"]
            participant.source_id = track_token.hex()
            for state in states[track_token]:
                participant.trajectory.add_state(state)
            participants[participant.id_] = participant

        actual_time_range = (
            (min(time_stamps), max(time_stamps)) if time_stamps else (np.inf, -np.inf)
        )
        return participants, actual_time_range

    def parse_map(self, file: str, folder: Optional[str] = None) -> Map:
        """Parse a NuPlan geopackage map into a Tactics2D ``Map``.

        Coordinates use the projected CRS specified by the map. Lanes and connectors
        reuse their boundary lines when both are available. Only polygons needed
        to supply missing boundaries are read and projected. Unresolved boundary IDs
        remain in ``lane.custom_tags["missing_line_ids"]`` by side. A missing speed
        limit is represented by ``None``.

        Args:
            file: The path or name of a NuPlan ``map.gpkg`` file.
            folder: Optional folder containing ``file``.

        Returns:
            A Tactics2D map populated with common lane-level semantics.

        Raises:
            ValueError: A speed limit is negative or infinite, or a required lane
                outline is missing.
        """

        file_path = self._resolve_path(file, folder)
        projection_system, lanes, connectors, polygons = self._load_lane_attributes(file_path)
        map_ = Map(name="nuplan_" + Path(file_path).parent.parent.name)

        with map_.batch_load():
            boundary_ids = self._load_roadlines(file_path, projection_system, map_)
            baselines = self._load_layer(
                file_path, "baseline_paths", projection_system, ["lane_fid", "lane_connector_fid"]
            )
            self._load_lane_outlines(
                file_path, "lanes_polygons", projection_system, lanes, boundary_ids
            )
            self._load_lanes(map_, baselines, lanes)
            self._load_lane_outlines(
                file_path,
                "gen_lane_connectors_scaled_width_polygons",
                projection_system,
                polygons,
                boundary_ids,
                connector_ids=connectors.index,
            )
            self._load_lane_connectors(map_, baselines, connectors, polygons)
            self._load_areas(file_path, projection_system, map_)
            self._load_junctions(file_path, projection_system, map_)
            self._load_stop_polygons(file_path, projection_system, map_)
            self._load_traffic_lights(file_path, projection_system, map_)

        return map_

    @staticmethod
    def _resolve_path(file: str, folder: Optional[str] = None) -> str:
        path = Path(file)
        if folder is not None:
            path = Path(folder) / path
        return str(path)

    @staticmethod
    def _split_ids(value) -> list:
        if value is None or pd.isna(value):
            return []
        return [item.strip() for item in str(value).split(",") if item.strip()]

    @staticmethod
    def _as_int_str(value) -> str:
        return str(int(value))

    @staticmethod
    def _load_lane_attributes(file_path: str):
        """Read metadata and lane attributes in one read-only GeoPackage connection."""

        def attributes(layer, columns):
            # GeoPackage FIDs are integer primary keys. Their names can vary across layers.
            schema = db.execute(f'PRAGMA table_info("{layer}")').fetchall()
            available = {row[1] for row in schema}
            primary_key = next((row[1] for row in schema if row[5] == 1), None)
            if primary_key is None:
                raise ValueError(f"Missing GeoPackage table or primary key for {layer}.")
            key = primary_key.replace('"', '""')
            fields = [f'"{key}" AS fid', *(column for column in columns if column in available)]
            return pd.read_sql_query(
                f'SELECT {", ".join(fields)} FROM "{layer}" ORDER BY 1', db, index_col="fid"
            )

        uri = Path(file_path).absolute().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            metadata = db.execute(
                "SELECT value FROM meta WHERE key = 'projectedCoordSystem'"
            ).fetchone()
            if metadata is None:
                raise ValueError("NuPlan map metadata is missing projectedCoordSystem.")
            edges = ["left_boundary_fid", "right_boundary_fid", "from_edge_fid", "to_edge_fid"]
            lanes = attributes(
                "lanes_polygons",
                [
                    "lane_fid",
                    "lane_group_fid",
                    "lane_index",
                    "lane_type_fid",
                    "speed_limit_mps",
                    *edges,
                ],
            )
            connectors = attributes(
                "lane_connectors",
                [
                    "entry_lane_fid",
                    "exit_lane_fid",
                    "intersection_fid",
                    "turn_type_fid",
                    "traffic_light_stop_line_fids",
                    "speed_limit_mps",
                ],
            )
            polygons = attributes(
                "gen_lane_connectors_scaled_width_polygons", ["lane_connector_fid", *edges]
            )
        return metadata[0], lanes, connectors, polygons

    @staticmethod
    def _load_layer(file_path, layer_name, projection_system, columns, *, fids=None):
        """Read and project a layer or a subset selected by original feature IDs."""
        layer = pyogrio.read_dataframe(
            file_path, layer=layer_name, columns=columns, fid_as_index=True, fids=fids
        )
        return layer if layer.empty else layer.to_crs(projection_system)

    def _load_roadlines(self, file_path: str, projection_system: str, map_: Map) -> pd.Index:
        boundaries = self._load_layer(
            file_path,
            "boundaries",
            projection_system,
            ["boundary_type_fid", "boundary_segment_fids", "has_reflectors"],
        )
        for row in boundaries.itertuples():
            type_, subtype = self._ROADLINE_MAPPING.get(
                int(row.boundary_type_fid), ("virtual", None)
            )
            map_.add_roadline(
                RoadLine(
                    id_=self._as_int_str(row.Index),
                    type_=type_,
                    subtype=subtype,
                    geometry=LineString(row.geometry),
                    custom_tags={
                        "nuplan_layer": "boundaries",
                        "boundary_segment_fids": self._split_ids(
                            getattr(row, "boundary_segment_fids", None)
                        ),
                        "has_reflectors": bool(getattr(row, "has_reflectors", False)),
                    },
                )
            )
        return boundaries.index

    def _load_lane_outlines(
        self, file_path, layer_name, projection_system, polygons, boundary_ids, connector_ids=None
    ) -> None:
        """Attach projected outlines only to lane records with missing boundaries."""
        if polygons.empty:
            return
        rows = polygons
        if connector_ids is not None:
            # The connector lookup uses the last polygon for each referenced connector.
            keys = polygons["lane_connector_fid"].astype(np.int64)
            rows = polygons.loc[keys.isin(connector_ids) & ~keys.duplicated(keep="last")]

        left = rows["left_boundary_fid"].astype("Int64")
        right = rows["right_boundary_fid"].astype("Int64")
        missing = rows.index[~(left.isin(boundary_ids) & right.isin(boundary_ids))]
        if missing.empty:
            return
        # Use a sequential scan when every polygon is needed. GDAL can return a
        # subset in any order, so align by polygon FID, not lane or connector ID.
        fids = None if len(missing) == len(polygons) else missing.to_numpy()
        shapes = self._load_layer(file_path, layer_name, projection_system, [], fids=fids)
        rings = shapely.get_exterior_ring(shapes["geometry"].to_numpy())
        outlines = pd.Series(rings, index=shapes.index).reindex(missing)
        invalid = missing[outlines.isna()]
        if not invalid.empty:
            raise ValueError(f"Missing polygon exterior in {layer_name} for FID {invalid[0]}.")
        polygons["outline"] = outlines

    @staticmethod
    def _centerlines_by_id(baseline_paths, id_column: str) -> Dict[str, LineString]:
        """Index the first projected XY baseline for each lane or connector."""
        if baseline_paths.empty:
            return {}
        paths = baseline_paths.dropna(subset=[id_column]).drop_duplicates(id_column)
        lines = paths["geometry"].to_numpy()
        if shapely.has_z(lines).any():
            lines = shapely.force_2d(lines)
        return dict(zip(paths[id_column].astype(int).astype(str), lines))

    def _add_lane(
        self, map_: Map, polygon, lane_id: str, subtype: str, centerline, speed_limit, tags: dict
    ) -> Lane:
        """Reuse the boundary lines, falling back to the projected exterior if either is absent."""
        line_ids = {
            side: [] if pd.isna(fid) else [self._as_int_str(fid)]
            for side, fid in (
                ("left", polygon.left_boundary_fid),
                ("right", polygon.right_boundary_fid),
            )
        }
        resolve_boundary_ids(line_ids, map_.roadlines, tags)
        left = map_.roadlines[line_ids["left"][0]] if line_ids["left"] else None
        right = map_.roadlines[line_ids["right"][0]] if line_ids["right"] else None
        if pd.isna(speed_limit):
            speed_limit = None
        elif not np.isfinite(speed_limit) or speed_limit < 0:
            raise ValueError(f"Invalid speed limit on lane {lane_id!r}: {speed_limit!r} m/s")
        tags["from_edge_fid"] = self._as_int_str(polygon.from_edge_fid)
        tags["to_edge_fid"] = self._as_int_str(polygon.to_edge_fid)
        lane = Lane(
            id_=lane_id,
            centerline=centerline,
            left_side=left.geometry if left is not None else None,
            right_side=right.geometry if right is not None else None,
            geometry=polygon.outline if left is None or right is None else None,
            line_ids=line_ids,
            subtype=subtype,
            location="urban",
            speed_limit=speed_limit,
            speed_limit_unit="m/s",
            custom_tags=tags,
        )
        map_.add_lane(lane)
        return lane

    def _load_lanes(self, map_: Map, baselines, lanes) -> None:
        centerlines = self._centerlines_by_id(baselines, "lane_fid")
        lanes_by_group = {}
        for row in lanes.itertuples():
            lane_id = self._as_int_str(getattr(row, "lane_fid", row.Index))
            group_id = self._as_int_str(row.lane_group_fid)
            lane = self._add_lane(
                map_,
                row,
                lane_id,
                subtype=self._LANE_TYPE_MAPPING.get(int(getattr(row, "lane_type_fid", 0)), "road"),
                centerline=centerlines.get(lane_id),
                speed_limit=getattr(row, "speed_limit_mps", None),
                tags={
                    "nuplan_layer": "lanes_polygons",
                    "lane_group_fid": group_id,
                    "lane_index": int(row.lane_index),
                },
            )
            lanes_by_group.setdefault(group_id, []).append(lane)

        for group in lanes_by_group.values():
            group.sort(key=lambda lane: lane.custom_tags["lane_index"])
            for left, right in pairwise(group):
                left.add_related_lane(right.id_, LaneRelationship.RIGHT_NEIGHBOR)
                right.add_related_lane(left.id_, LaneRelationship.LEFT_NEIGHBOR)

    def _load_lane_connectors(self, map_: Map, baselines, connectors, polygons) -> None:
        centerlines = self._centerlines_by_id(baselines, "lane_connector_fid")
        polygons_by_id = {
            self._as_int_str(row.lane_connector_fid): row for row in polygons.itertuples()
        }
        connector_lanes = []
        for row in connectors.itertuples():
            connector_id = self._as_int_str(row.Index)
            polygon = polygons_by_id.get(connector_id)
            if polygon is None:
                continue
            lane = self._add_lane(
                map_,
                polygon,
                connector_id,
                subtype="lane_connector",
                centerline=centerlines.get(connector_id),
                speed_limit=getattr(row, "speed_limit_mps", None),
                tags={
                    "nuplan_layer": "lane_connectors",
                    "entry_lane_fid": self._as_int_str(row.entry_lane_fid),
                    "exit_lane_fid": self._as_int_str(row.exit_lane_fid),
                    "intersection_fid": self._as_int_str(row.intersection_fid),
                    "turn_type_fid": int(row.turn_type_fid),
                    "traffic_light_stop_line_fids": self._split_ids(
                        getattr(row, "traffic_light_stop_line_fids", None)
                    ),
                },
            )
            connector_lanes.append(lane)

        # NuPlan names the upstream lane for the exit and the downstream lane for the entry.
        for lane in connector_lanes:
            upstream = map_.lanes.get(lane.custom_tags["exit_lane_fid"])
            downstream = map_.lanes.get(lane.custom_tags["entry_lane_fid"])
            if upstream is not None:
                link_lanes(upstream, lane)
            if downstream is not None:
                link_lanes(lane, downstream)

    def _load_areas(self, file_path: str, projection_system: str, map_: Map) -> None:
        layer_specs = {
            "generic_drivable_areas": ("drivable_area", []),
            "carpark_areas": ("parking", ["heading"]),
            "crosswalks": ("crosswalk", ["lane_fids", "intersection_fids", "is_marked"]),
            "walkways": ("walkway", []),
            "road_segments": ("road_segment", ["lane_group_fids"]),
        }
        for layer_name, (subtype, columns) in layer_specs.items():
            areas = self._load_layer(file_path, layer_name, projection_system, columns)
            for row in areas.itertuples():
                custom_tags = {"nuplan_layer": layer_name}
                if layer_name == "carpark_areas":
                    custom_tags["heading"] = getattr(row, "heading", None)
                elif layer_name == "crosswalks":
                    custom_tags["lane_ids"] = self._split_ids(getattr(row, "lane_fids", None))
                    custom_tags["intersection_ids"] = self._split_ids(
                        getattr(row, "intersection_fids", None)
                    )
                    custom_tags["is_marked"] = bool(getattr(row, "is_marked", False))
                elif layer_name == "road_segments":
                    custom_tags["lane_group_fids"] = self._split_ids(
                        getattr(row, "lane_group_fids", None)
                    )
                map_.add_area(
                    Area(
                        id_=self._as_int_str(row.Index),
                        geometry=Polygon(row.geometry.exterior),
                        subtype=subtype,
                        custom_tags=custom_tags,
                    )
                )

    def _load_junctions(self, file_path: str, projection_system: str, map_: Map) -> None:
        intersections = self._load_layer(
            file_path, "intersections", projection_system, ["intersection_type_fid", "is_mini"]
        )
        for row in intersections.itertuples():
            map_.add_junction(
                Junction(
                    id_=self._as_int_str(row.Index),
                    custom_tags={
                        "nuplan_layer": "intersections",
                        "shape": list(row.geometry.exterior.coords),
                        "intersection_type_fid": int(getattr(row, "intersection_type_fid", -1)),
                        "is_mini": bool(getattr(row, "is_mini", False)),
                    },
                )
            )

    def _load_stop_polygons(self, file_path: str, projection_system: str, map_: Map) -> None:
        stop_polygons = self._load_layer(
            file_path,
            "stop_polygons",
            projection_system,
            [
                "stop_polygon_type_fid",
                "lane_fids",
                "lane_connector_fids",
                "traffic_light_fids",
                "crosswalk_fids",
            ],
        )
        if stop_polygons.empty:
            return
        centers = shapely.centroid(stop_polygons.geometry.to_numpy())
        for row, centroid in zip(stop_polygons.itertuples(), centers):
            subtype = self._STOP_POLYGON_MAPPING.get(
                int(getattr(row, "stop_polygon_type_fid", -1)), "stop_line"
            )
            lane_ids = self._split_ids(getattr(row, "lane_fids", None))
            lane_connector_ids = self._split_ids(getattr(row, "lane_connector_fids", None))
            applies_to = {lane_id: "refers" for lane_id in lane_ids + lane_connector_ids}
            map_.add_regulatory(
                Regulatory(
                    id_=self._as_int_str(row.Index),
                    ways=applies_to,
                    subtype=subtype,
                    position=centroid,
                    custom_tags={
                        "nuplan_layer": "stop_polygons",
                        "lane_ids": lane_ids,
                        "lane_connector_ids": lane_connector_ids,
                        "traffic_light_ids": self._split_ids(
                            getattr(row, "traffic_light_fids", None)
                        ),
                        "crosswalk_ids": self._split_ids(getattr(row, "crosswalk_fids", None)),
                        "geometry": row.geometry,
                    },
                )
            )

    def _load_traffic_lights(self, file_path: str, projection_system: str, map_: Map) -> None:
        traffic_lights = self._load_layer(
            file_path, "traffic_lights", projection_system, ["ori_mean_yaw", "light_face_type_fid"]
        )
        if traffic_lights.empty:
            return
        positions = shapely.force_2d(traffic_lights.geometry.to_numpy())
        for row, position in zip(traffic_lights.itertuples(), positions):
            map_.add_regulatory(
                Regulatory(
                    id_=self._as_int_str(row.Index),
                    subtype="traffic_light",
                    dynamic=True,
                    position=position,
                    custom_tags={
                        "nuplan_layer": "traffic_lights",
                        "heading": getattr(row, "ori_mean_yaw", None),
                        "light_face_type_fid": int(getattr(row, "light_face_type_fid", -1)),
                    },
                )
            )
