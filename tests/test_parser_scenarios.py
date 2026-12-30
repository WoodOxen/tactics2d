# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for building scenarios from parser outputs."""

import json
import logging
from itertools import islice
from math import atan2, inf, pi
from pathlib import Path

import pandas as pd
import pytest
from pyproj import Proj

from tactics2d.dataset_parser import (
    Argoverse2Parser,
    CitySimParser,
    DLPParser,
    DriveInsightDParser,
    InteractionParser,
    LevelXParser,
    NGSIMParser,
    TrajectoryParseResult,
)
from tactics2d.map.map_config import IND_MAP_CONFIG
from tactics2d.participant.element import Cyclist, Obstacle, Other, Pedestrian, Vehicle
from tactics2d.scenario import ParticipantFilter, Scenario, ScenarioBuilder

pytestmark = pytest.mark.dataset_parser


@pytest.mark.parametrize("file", ["tracks.csv", "v2_07_tracks.csv", True])
def test_recording_id_must_be_unambiguous(tmp_path, file):
    with pytest.raises(ValueError, match="recording"):
        LevelXParser("highD").get_location(file, tmp_path)
    with pytest.raises(ValueError, match="recording"):
        InteractionParser().get_time_range(file, tmp_path)
    with pytest.raises(ValueError, match="recording"):
        DLPParser().parse_trajectory(file, tmp_path)


@pytest.mark.smoke
def test_dlp_tokens_grid_and_static_obstacles(tmp_path):
    frames, instances = {}, {}
    # 32.12 s is represented just below 32120 ms after multiplication.
    for index, timestamp in enumerate([32.16, 32.12, 32.08, 32.04]):
        token = f"instance{index}"
        frames[f"frame{index}"] = {"timestamp": timestamp, "instances": [token]}
        instances[token] = {
            "instance_token": token,
            "agent_token": "001",
            "coords": [10.0 - index, 2.0],
            "heading": 0.0,
            "speed": 25.0,
            "acceleration": [0.0, 0.0],
        }
    agents = {"001": {"agent_token": "001", "type": "Car", "size": [4.5, 2.0]}}
    obstacles = {
        "1": {
            "obstacle_token": "1",
            "type": "Undefined",
            "coords": [7.0, 8.0],
            "size": [2.0, 1.0],
            "heading": 0.0,
        }
    }
    for name, entries in {
        "frames": frames,
        "instances": instances,
        "agents": agents,
        "obstacles": obstacles,
    }.items():
        (tmp_path / f"DJI_0001_{name}.json").write_text(json.dumps(entries))

    parser = DLPParser()
    result = parser.parse_trajectory(1, tmp_path, (32041, 32160))
    assert isinstance(result, TrajectoryParseResult)
    participants, time_range = result
    assert result.participants is participants
    assert result.time_range == time_range
    assert time_range == (32080, 32160)
    assert parser.frame_ids == [32080, 32120, 32160]
    assert set(participants) == {"001", "1"}
    assert all(pid == p.id_ == p.trajectory.id_ for pid, p in participants.items())
    car = participants["001"]
    assert isinstance(car, Vehicle)
    assert (car.type_, car.length, car.width) == ("car", 4.5, 2.0)
    assert car.trajectory.frames == [32080, 32120, 32160]
    obstacle = participants["1"]
    assert isinstance(obstacle, Obstacle)
    assert (obstacle.type_, obstacle.length, obstacle.width) == ("other", 2.0, 1.0)
    assert obstacle.static_time_range == time_range
    assert obstacle.is_active(32120) and not obstacle.is_active(32161)

    scene = ScenarioBuilder(participants, time_range=time_range).build(
        start_time_ms=32120, duration_s=0.08, fps=25, ego_id="001"
    )
    path = tmp_path / "dlp.tactics"
    scene.save(path)
    restored = Scenario.load(path)
    assert restored.ego_id == "001"
    static = restored.participants["1"]
    assert static.trajectory.frames == [32120, 32160]
    assert static.get_state(32160).location == (7.0, 8.0)
    assert obstacle.trajectory.frames == [32080]
    assert parser.parse_trajectory("1", tmp_path, (32161, 32199)) == ({}, (inf, -inf))
    assert parser.frame_ids == []

    # A new window must use fresh states and the recording's original coordinates.
    car.get_state(32120).x = 0
    replay, interval = parser.parse_trajectory("DJI_0001_frames.json", tmp_path, (32040, 32120))
    assert replay["001"].trajectory.frames == [32040, 32080, 32120]
    assert replay["001"].get_state(32120).x == 9
    assert replay["1"].static_time_range == interval == (32040, 32120)

    # A replaced instance file invalidates the index. Only selected tokens are required.
    instances["instance1"]["coords"][0] = "8"
    del instances["instance0"]
    (tmp_path / "DJI_0001_instances.json").write_text(json.dumps(instances))
    replay, _ = parser.parse_trajectory(1, tmp_path, (32120, 32120))
    assert replay["001"].get_state(32120).x == 8
    with pytest.raises(KeyError, match="instance0"):
        parser.parse_trajectory(1, tmp_path, (32160, 32160))


@pytest.mark.parametrize("first_frame", [1, 2**53, 2**60])
def test_ngsim_inclusive_bounds_between_frames(tmp_path, first_frame):
    path = tmp_path / "tracks.csv"
    path.write_text(
        "Vehicle_ID,Frame_ID,Global_X,Global_Y,v_Vel,v_Acc,v_Length,v_Width\n"
        + "".join(f"1,{first_frame + i},0,0,1,0,14.7,6.2\n" for i in range(3))
    )
    parser = NGSIMParser()
    start = first_frame * 100
    participants, time_range = parser.parse_trajectory(
        path.name, tmp_path, (start + 1, start + 199)
    )
    assert time_range == (start + 100, start + 100)
    assert participants[1].trajectory.frames == [start + 100]
    assert parser.parse_trajectory(path.name, tmp_path, (start + 1, start + 99))[0] == {}
    assert parser.parse_trajectory(path.name, tmp_path, (start + 100, inf))[1] == (
        start + 100,
        start + 200,
    )


def test_ngsim_precise_ids_and_filtered_millisecond_range(tmp_path):
    id_ = 2**53 + 1
    path = tmp_path / "tracks.csv"
    rows = [(1, 1, 1), (id_ - 1, 1, 1), (id_, 2, 2), (id_ - 1, 3, 1), (id_, 3, 3), (id_, 4, 3)]
    path.write_text(
        "Vehicle_ID,Frame_ID,Global_X,Global_Y,v_Vel,v_Acc,v_Length,v_Width,v_Class,Lane_ID\n"
        + "".join(
            f"{vehicle},{frame},5.5,10,2,1,14.7,6.2,2,{lane}\n" for vehicle, frame, lane in rows
        )
    )
    parser = NGSIMParser()
    result = parser.parse_trajectory(path.name, tmp_path, (100, 399), ids=[id_])
    assert isinstance(result, TrajectoryParseResult)
    participants, time_range = result
    assert time_range == (200, 300)
    assert list(participants) == [id_]
    actor = participants[id_]
    assert actor.id_ == actor.trajectory.id_ == id_
    assert type(actor.id_) is int
    assert actor.trajectory.frames == [200, 300]
    assert actor.get_state(200).x == pytest.approx(5.5 * 0.3048)

    scene = ScenarioBuilder(participants, time_range=time_range).build(
        start_time_ms=200, duration_s=0.2, fps=10, ego_id=id_
    )
    scene.save(tmp_path / "ngsim.tactics")
    assert Scenario.load(tmp_path / "ngsim.tactics").ego_id == id_
    assert parser.parse_trajectory(path.name, tmp_path, ids=[]) == ({}, (inf, -inf))
    # Keep numeric strings compatible without rounding large IDs through float64.
    filtered, _ = parser.parse_trajectory(path.name, tmp_path, ids=[str(id_), 1.0])
    assert list(filtered) == [1, id_]
    for invalid in [True, 1.9]:
        with pytest.raises(ValueError, match="integer vehicle ID"):
            parser.parse_trajectory(path.name, tmp_path, ids=[id_, invalid])

    parser.extract_meta_data(path.name, tmp_path)
    stats = pd.read_csv(tmp_path / "tracks-meta.csv", index_col="Vehicle_ID")
    assert stats.loc[id_, "Start_Frame"] == 2
    assert stats.loc[id_, "num_Lane_Change"] == 1
    assert stats.loc[id_ - 1, "num_Lane_Change"] == 0


def test_av2_string_track_ids_and_vehicle_types(tmp_path):
    pytest.importorskip("fastparquet")
    path = tmp_path / "tracks.parquet"
    pd.DataFrame(
        {
            "track_id": ["001", "1", "object"],
            "object_type": ["bus", "motorcyclist", "new_category"],
            "timestep": [1, 1, 1],
            "position_x": [1.0, 2.0, 3.0],
            "position_y": [0.0, 2.0, 3.0],
            "heading": [0.0, 0.0, 0.0],
            "velocity_x": [1.0, 2.0, 0.0],
            "velocity_y": [0.0, 0.0, 0.0],
        }
    ).to_parquet(path, engine="fastparquet")
    result = Argoverse2Parser().parse_trajectory(path.name, tmp_path)
    assert isinstance(result, TrajectoryParseResult)
    participants, time_range = result
    assert time_range == (100, 100)
    assert {pid: p.type_ for pid, p in participants.items()} == {
        "001": "bus",
        "1": "motorcycle",
        "object": "new_category",
    }
    assert isinstance(participants["001"], Vehicle)
    assert (participants["001"].length, participants["001"].width) == (4.0, 2.0)
    assert isinstance(participants["1"], Cyclist)
    assert (participants["1"].length, participants["1"].width) == (2.0, 0.7)
    unknown = participants["object"]
    assert isinstance(unknown, Other)
    assert (unknown.length, unknown.width) == (None, None)
    scene = ScenarioBuilder(participants, time_range=time_range).build(
        start_time_ms=100,
        duration_s=0.1,
        fps=10,
        participant_filter=ParticipantFilter(types=("bus", "motorcycle")),
    )
    scene.save(tmp_path / "av2.tactics")
    restored = Scenario.load(tmp_path / "av2.tactics").participants
    assert {pid: p.type_ for pid, p in restored.items()} == {"001": "bus", "1": "motorcycle"}
    assert restored["001"].geometry.equals(participants["001"].geometry)
    assert restored["1"].geometry.equals(participants["1"].geometry)


def test_levelx_dimension_defaults_apply_per_axis(tmp_path):
    (tmp_path / "00_tracksMeta.csv").write_text(
        "trackId,initialFrame,finalFrame,class,length,width\n"
        "1,1,1,pedestrian,0,NaN\n2,1,1,bicycle,2.1,0\n3,1,1,truck_bus,9.12,2.5\n"
    )
    (tmp_path / "00_tracks.csv").write_text(
        "trackId,frame,xCenter,yCenter,heading,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
        "1,1,1,0,0,1,0,0,0\n2,1,2,0,0,1,0,0,0\n3,1,3,0,0,1,0,0,0\n"
    )
    participants = LevelXParser("inD").parse_trajectory(0, tmp_path).participants
    assert (participants[1].length, participants[1].geometry) == (0.24, 0.2)
    assert (participants[2].length, participants[2].width) == (2.1, 0.65)
    assert participants[2].geometry.is_valid
    assert participants[1].source_dimensions == (None, None)
    assert participants[2].source_dimensions == (2.1, None)
    assert (participants[3].category, participants[3].type_) == ("truck_bus", "bus")
    assert participants[3].source_dimensions == (9.12, 2.5)


def test_levelx_windows_keep_only_observed_participants(tmp_path):
    (tmp_path / "00_tracksMeta.csv").write_text(
        "trackId,initialFrame,finalFrame,class,length,width\n"
        "1,1,3,unlisted,4.5,2.0\n2,1,3,car,4.5,2.0\n"
    )
    (tmp_path / "00_tracks.csv").write_text(
        "trackId,frame,xCenter,yCenter,heading,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
        "1.0,1,1,0,0,1,0,0,0\n1.0,3,3,0,0,1,0,0,0\n2.0,2,2,0,0,1,0,0,0\n"
    )
    parser = LevelXParser("inD")
    result = parser.parse_trajectory(0, tmp_path, (41, 90))
    assert isinstance(result, TrajectoryParseResult)
    participants, time_range = result
    assert list(participants) == [2]
    # The metadata and observation files can infer different numeric ID types.
    assert isinstance(participants[2].id_, int)
    assert isinstance(participants[2].trajectory.id_, float)
    assert time_range == (80, 80)
    assert parser.parse_trajectory(0, tmp_path, (41, 79)) == ({}, (inf, -inf))
    assert parser.parse_trajectory(0, tmp_path, ids=[]) == ({}, (inf, -inf))
    for invalid in (True, 2.5):
        with pytest.raises(ValueError, match="ID"):
            parser.parse_trajectory(0, tmp_path, ids=[invalid])
    with pytest.raises(KeyError, match="unlisted"):
        parser.parse_trajectory(0, tmp_path)


def test_levelx_preserves_source_order_motion_columns_and_gaps(tmp_path):
    (tmp_path / "01_tracksMeta.csv").write_text(
        "trackId,initialFrame,finalFrame,class,length,width\n"
        "3,1,1,car,4.5,2\n2,1,3,cycle,1.8,0.6\n"
    )
    path = tmp_path / "01_tracks.csv"
    header = (
        "trackId,frame,xCenter,yCenter,heading,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
    )
    rows = [
        "2,1,0.0,0.0,90,3.0,4.0,5.0,6.0\n",
        "3,1,2.0,3.0,0,0.0,0.0,0.0,0.0\n",
        "2,3,1.0,1.0,90,3.0,4.0,,6.0\n",
    ]
    path.write_text(header + "".join(rows))
    parser = LevelXParser("exiD")
    participants, time_range = parser.parse_trajectory(1, tmp_path)
    assert list(participants) == [3, 2]
    assert isinstance(participants[2], Cyclist) and participants[2].type_ == "bicycle"
    assert (participants[3].length, participants[3].width) == (4.5, 2.0)
    assert time_range == (40, 120)
    track = participants[2].trajectory
    assert track.frames == [40, 120] and not track.stable_freq
    assert track.initial_state.heading == pytest.approx(pi / 2)
    assert track.initial_state.velocity == (3, 4)
    assert track.initial_state.acceleration == (5, 6)
    assert track.last_state.acceleration is None
    assert track.initial_state.speed == pytest.approx(5)
    track.initial_state.set_velocity(0, 0)
    assert track.initial_state.speed == 0 and track.last_state.speed == pytest.approx(5)
    path.write_text(header + "".join(reversed(rows)))
    with pytest.raises(KeyError, match="early time stamp"):
        parser.parse_trajectory(1, tmp_path)


def test_levelx_utm_origin_without_track_files(tmp_path):
    (tmp_path / "01_recordingMeta.csv").write_text(
        "locationId,frameRate,xUtmOrigin,yUtmOrigin\n2,25,295620.9575,5628102.04258\n"
    )
    parser = LevelXParser("inD")
    meta = parser.parse_recording("01_tracks.csv", tmp_path)
    assert meta["location"] == parser.get_location(1, tmp_path) == 2
    assert parser.get_location("batch_4/01_tracks.csv", tmp_path) == 2
    assert meta["fps"] == 25
    config = meta["map_config"]
    assert config["osm_file"] == "inD_2.osm"
    projection = Proj(**config["project_rule"])
    assert projection(*config["gps_origin"]) == pytest.approx(
        (295620.9575, 5628102.04258), abs=1e-6
    )
    assert config["gps_origin"] != IND_MAP_CONFIG["inD_2"]["gps_origin"]
    config["project_rule"]["zone"] = 31
    assert IND_MAP_CONFIG["inD_2"]["project_rule"]["zone"] == 32

    (tmp_path / "01_recordingMeta.csv").write_text("locationId,frameRate,xUtmOrigin\n2,25,295620\n")
    with pytest.raises(ValueError, match="UTM origin"):
        parser.parse_recording(1, tmp_path)


def test_levelx_rejects_conflicting_frame_rate_without_a_prior_metadata_call(tmp_path):
    (tmp_path / "01_recordingMeta.csv").write_text("locationId,frameRate\n2,30\n")
    (tmp_path / "01_tracksMeta.csv").write_text(
        "trackId,initialFrame,finalFrame,class,length,width\n1,3,3,car,4.5,2\n"
    )
    (tmp_path / "01_tracks.csv").write_text(
        "trackId,frame,xCenter,yCenter,heading,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
        "1,3,0,0,90,3,4,0,0\n"
    )
    parser = LevelXParser("inD")
    for read in (parser.get_time_range, parser.parse_trajectory, parser.parse_recording):
        with pytest.raises(ValueError, match="30"):
            read(1, tmp_path)


def test_highd_box_center_is_independent_of_travel_direction(tmp_path):
    (tmp_path / "02_recordingMeta.csv").write_text(
        "locationId,frameRate,upperLaneMarkings,lowerLaneMarkings\n2,25,5;12,18;25\n"
    )
    (tmp_path / "02_tracksMeta.csv").write_text(
        "id,initialFrame,finalFrame,class,width,height\n"
        "1,1,1,Car,4.5,2\n2,1,1,Car,4.5,2\n3,1,1,Car,4.5,2\n"
    )
    (tmp_path / "02_tracks.csv").write_text(
        "id,frame,x,y,width,height,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
        "1,1,1,2.6,4.5,2,3,4,0,0\n"
        "2,1,1,2.6,4.5,2,-3,-4,0,0\n"
        "3,1,1,4,4.5,2,0,0,0,0\n"
    )
    participants = LevelXParser("highD").parse_trajectory(2, tmp_path).participants
    forward, reverse, stopped = (participants[i].get_state(40) for i in (1, 2, 3))

    # Along (3/5, 4/5), the box's half-edge vectors are (1.35, 1.8) and (-0.8, 0.6).
    # All centers lie on the upper marking at y=5, which maps to y=0 at location 2.
    # Rounding the tilt to five decimal places can shift the center by up to 0.00002 m.
    assert forward.location == pytest.approx((1.55, 0), abs=2e-5)
    assert reverse.location == pytest.approx((1.55, 0), abs=2e-5)
    assert -pi / 2 < forward.heading < 0
    assert reverse.heading == pytest.approx(forward.heading + pi)
    assert stopped.location == pytest.approx((3.25, 0))


def test_highd_position_and_velocity_use_the_same_scale(tmp_path):
    (tmp_path / "02_recordingMeta.csv").write_text(
        "locationId,frameRate,upperLaneMarkings,lowerLaneMarkings\n2,25,5;12,18;25\n"
    )
    (tmp_path / "02_tracksMeta.csv").write_text(
        "id,initialFrame,finalFrame,class,width,height\n7,1,2,Car,4.5,2\n"
    )
    (tmp_path / "02_tracks.csv").write_text(
        "id,frame,x,y,width,height,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
        "7,1,1,2,4.5,2,3,4,0,2\n7,2,1,3,4.5,2,3,4,0,\n"
    )
    parser = LevelXParser("highD")
    participants, time_range = parser.parse_trajectory(2, tmp_path, ids=["7"])
    actor = participants[7]
    assert (actor.category, actor.source_dimensions) == ("Car", (4.5, 2.0))
    state, last = actor.get_states()
    scale = last.y - state.y
    assert scale < 0
    assert state.velocity == pytest.approx((3, 4 * scale))
    assert state.acceleration == pytest.approx((0, 2 * scale))
    assert state.heading == pytest.approx(atan2(4 * scale, 3))
    assert last.ay is None and last.source_ay is None
    scene = ScenarioBuilder(participants, time_range=time_range).build(
        start_time_ms=40, duration_s=0.08, fps=25, ego_id=7
    )
    path = tmp_path / "highd.tactics"
    scene.save(path)
    restored = Scenario.load(path).ego.get_state(40)
    assert (restored.source_vy, restored.source_ay) == (4, 2)
    assert restored.velocity == state.velocity

    (tmp_path / "02_recordingMeta.csv").write_text(
        "locationId,frameRate,upperLaneMarkings,lowerLaneMarkings\n2,25,5;12,18;5\n"
    )
    with pytest.raises(ValueError, match="outer markings"):
        parser.parse_trajectory(2, tmp_path)


def test_citysim_filters_before_measuring_first_box(tmp_path):
    path = tmp_path / "vehicles.csv"
    path.write_text(
        "carId,frameNum,carCenterXft,carCenterYft,heading,course,speed,"
        "boundingBox1Xft,boundingBox1Yft,boundingBox2Xft,boundingBox2Yft,"
        "boundingBox3Xft,boundingBox3Yft,boundingBox4Xft,boundingBox4Yft\n"
        "7,0,0,0,270,0,0,0,0,20,0,20,8,0,8\n"
        "7,1,10,5,180,90,20,0,0,12,0,12,6,0,6\n"
        "8,1,10,5,180,90,20,0,0,12,0,12,6,0,6\n"
        "7,2,10,6,180,90,20,0,0,20,0,20,8,0,8\n"
    )
    parser = CitySimParser()
    result = parser.parse_trajectory(path.name, tmp_path, time_range=(33, 66), ids=["7"])
    assert isinstance(result, TrajectoryParseResult)
    assert result.time_range == (33, 66)
    assert list(result.participants) == [7]
    actor = result.participants[7]
    assert (actor.length, actor.width) == pytest.approx((12 * 0.3048, 6 * 0.3048))
    assert not actor.trajectory.stable_freq
    state = actor.trajectory.initial_state
    assert state.location == pytest.approx((3.048, 1.524))
    assert state.heading == pytest.approx(pi / 2)
    # 20 miles per hour, expressed using the international mile in meters.
    assert state.speed == pytest.approx(20 * 1609.344 / 3600)
    assert state.velocity == pytest.approx((0, 8.9408))
    for invalid in (True, 7.9):
        with pytest.raises(ValueError, match="ID"):
            parser.parse_trajectory(path.name, tmp_path, ids=[invalid])
    assert parser.get_time_range(path.name, tmp_path) == (0, 66)
    assert parser.parse_trajectory(path.name, tmp_path, (34, 65)) == ({}, (inf, -inf))


@pytest.mark.parametrize(
    "entity, cls, expected",
    [
        ('<Vehicle vehicleCategory="unlisted"/>', Vehicle, ("car", 4.5, 2.0)),
        ('<Vehicle vehicleCategory="BUS"/>', Vehicle, ("bus", 12.0, 2.5)),
        (
            '<Vehicle vehicleCategory="bicycle"><Dimensions width="NaN" length="2.1"/></Vehicle>',
            Cyclist,
            ("bicycle", 2.1, 0.6),
        ),
        ("<Pedestrian/>", Pedestrian, ("pedestrian", 0.5, 0.5)),
        (
            '<Vehicle vehicleCategory="truck"><Dimensions width="2.3"/></Vehicle>',
            Vehicle,
            ("truck", 8.0, 2.3),
        ),
        ("<MiscObject/>", Other, ("other", 2.0, 1.0)),
    ],
)
def test_driveinsightd_entity_dimensions(tmp_path, entity, cls, expected):
    (tmp_path / "1_scenario.xosc").write_text(
        f'<OpenSCENARIO><ScenarioObject name="ego">{entity}</ScenarioObject>'
        '<ManeuverGroup><EntityRef entityRef="ego"/><Vertex time="0"><WorldPosition/></Vertex>'
        "</ManeuverGroup></OpenSCENARIO>"
    )
    ego = DriveInsightDParser().parse_trajectory(1, tmp_path).participants["ego"]
    assert isinstance(ego, cls)
    assert (ego.type_, ego.length, ego.width) == expected


def test_driveinsightd_pedestrian_measured_box(tmp_path):
    (tmp_path / "1_scenario.xosc").write_text(
        '<OpenSCENARIO><ScenarioObject name="person"><Pedestrian><BoundingBox>'
        '<Dimensions height="1.91" width="0.62"/></BoundingBox></Pedestrian></ScenarioObject>'
        '<ManeuverGroup><EntityRef entityRef="person"/><Vertex time="0"><WorldPosition/></Vertex>'
        "</ManeuverGroup></OpenSCENARIO>"
    )
    person = DriveInsightDParser().parse_trajectory(1, tmp_path).participants["person"]
    assert (person.length, person.width, person.height) == (0.5, 0.62, 1.91)
    assert person.geometry == 0.31
    scene = ScenarioBuilder({"person": person}, time_range=(0, 0)).build(
        start_time_ms=0, duration_s=0.1, fps=10
    )
    scene.save(tmp_path / "pedestrian.tactics")
    restored = Scenario.load(tmp_path / "pedestrian.tactics").participants["person"]
    assert restored.get_pose(0) == person.get_pose(0)


def test_driveinsightd_time_range_counts_only_world_positions(tmp_path):
    (tmp_path / "1_scenario.xosc").write_text(
        '<OpenSCENARIO><ScenarioObject name="ego"><Vehicle/></ScenarioObject>'
        '<ManeuverGroup><EntityRef entityRef="ego"/><Vertex time="0.1"/>'
        '<Vertex time="0.2"><WorldPosition x="2" y="1"/></Vertex>'
        "</ManeuverGroup></OpenSCENARIO>"
    )
    parser = DriveInsightDParser()
    result = parser.parse_trajectory("1", tmp_path, time_range=(100, 200))
    assert isinstance(result, TrajectoryParseResult)
    assert result.time_range == (200, 200)
    assert result.participants["ego"].trajectory.frames == [200]
    assert parser.parse_trajectory(1, tmp_path, (0, 100)) == ({}, (inf, -inf))


def test_driveinsightd_adjacent_milliseconds_keep_distinct_poses(tmp_path):
    (tmp_path / "1_scenario.xosc").write_text(
        '<OpenSCENARIO><ScenarioObject name="ego"><Vehicle/></ScenarioObject>'
        '<ManeuverGroup><EntityRef entityRef="ego"/>'
        '<Vertex time="1.000"><WorldPosition x="1" y="2"/></Vertex>'
        '<Vertex time="1.001"><WorldPosition x="1.01" y="2"/></Vertex>'
        "</ManeuverGroup></OpenSCENARIO>"
    )
    parser = DriveInsightDParser()
    result = parser.parse_trajectory("1", tmp_path)
    assert result.time_range == (1000, 1001)
    assert result.participants["ego"].get_state(1000).location == (1, 2)
    window = parser.parse_trajectory("1", tmp_path, time_range=(1001, 1001))
    state = window.participants["ego"].get_state(1001)
    assert state.location == (1.01, 2)
    assert state.velocity is None and state.acceleration is None
    path = tmp_path / "1_scenario.xosc"
    path.write_text(path.read_text().replace("1.001", "invalid"))
    with pytest.raises(ValueError, match="ego"):
        parser.parse_trajectory("1", tmp_path)


def test_interaction_pedestrian_ids_follow_source_order(tmp_path):
    parser = InteractionParser()
    path = tmp_path / "pedestrian_tracks_000.csv"
    path.write_text("track_id,timestamp_ms,x,y,vx,vy\nP8,100,1,1,1,0\nP4,100,2,3,0,1\n")
    participants, time_range = parser.parse_trajectory(path.name, tmp_path)
    assert time_range == parser.get_time_range(0, tmp_path) == (100, 100)
    assert [(pid, p.source_id) for pid, p in participants.items()] == [(0, "P8"), (1, "P4")]
    scene = ScenarioBuilder(participants, time_range=time_range).build(
        start_time_ms=100, duration_s=0.1, fps=10, ego_id=0
    )
    scene.save(tmp_path / "interaction.tactics")
    assert Scenario.load(tmp_path / "interaction.tactics").ego.source_id == "P8"


def test_interaction_merges_ranges_and_replaces_duplicates(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    (tmp_path / "vehicle_tracks_000.csv").write_text(
        "track_id,timestamp_ms,x,y,vx,vy,psi_rad,agent_type,length,width\n"
        "19,0,0,0,1,0,0,car,4,2\n"
        "7,100,1,2,1,0,0,car,4,2\n"
        "7,100,5,3,1,0,0.3,car,5,3\n"
    )
    (tmp_path / "pedestrian_tracks_000.csv").write_text(
        "track_id,timestamp_ms,x,y,vx,vy\nP4,0,2,3,0,1\nP8,200,1,1,1,0\nP4,200,2,3,0,1\n"
    )
    parser = InteractionParser()
    result = parser.parse_trajectory(0, tmp_path, time_range=(100, 200))
    assert isinstance(result, TrajectoryParseResult)
    assert result.time_range == (100, 200)
    participants = result.participants
    assert participants[7].length == 4 and participants[7].trajectory.frames == [100]
    assert participants[7].get_state(100).location == (5, 3)
    assert participants[7].get_state(100).heading == 0.3
    assert any(record.levelno == logging.WARNING for record in caplog.records)
    assert [participants[i].source_id for i in (8, 9)] == ["P8", "P4"]
    assert all(i == actor.id_ == actor.trajectory.id_ for i, actor in participants.items())
    assert parser.get_time_range(0, tmp_path) == (0, 200)
    assert parser.parse_trajectory(0, tmp_path, (101, 199)) == ({}, (inf, -inf))


@pytest.mark.integration
@pytest.mark.private_data
@pytest.mark.parametrize(
    "dataset,file",
    [
        pytest.param("DLP", "DJI_0012_frames.json", marks=pytest.mark.slow),
        ("NGSIM", "trajectories-0750am-0805am.csv"),
    ],
)
def test_recording_windows(tmp_path, dataset, file, trajectory_root, request):
    if dataset == "DLP":
        request.getfixturevalue("bulk_recording")
        parser, folder = request.getfixturevalue("dlp_recording")
    else:
        folder = trajectory_root / dataset
        parser = NGSIMParser()
    if not (folder / file).is_file():
        pytest.skip(f"Missing local {dataset} sample {folder / file}")
    participants, time_range = parser.parse_trajectory(file, folder, time_range=(0, 10000))
    assert 0 <= time_range[0] < time_range[1] <= 10000
    if dataset == "DLP":
        assert len(participants) == 252
    assert all(pid == actor.id_ == actor.trajectory.id_ for pid, actor in participants.items())
    recording_id = f"{dataset}/{Path(file).stem}"
    builder = ScenarioBuilder(participants, time_range=time_range, recording_id=recording_id)
    first, second = islice(builder.windows(duration_s=4, fps=10), 2)
    assert first.time_range[1] == second.time_range[0]
    for scene in (first, second):
        path = tmp_path / f"{scene.time_range[0]}.tactics"
        scene.save(path)
        restored = Scenario.load(path)
        assert restored.metadata["recording_id"] == recording_id
        assert restored.participants.keys() == scene.participants.keys()
        assert restored.frames == scene.frames
        if dataset == "DLP":
            static = [pid for pid, actor in participants.items() if isinstance(actor, Obstacle)]
            assert static
            for pid in static:
                assert restored.participants[pid].trajectory.frames == list(scene.frames)
                assert participants[pid].trajectory.frames == [time_range[0]]
