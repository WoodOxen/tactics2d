# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for building scenarios from parser outputs."""

import json
import logging
from itertools import islice
from math import inf, pi
from pathlib import Path

import pandas as pd
import pytest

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
from tactics2d.participant.element import Obstacle
from tactics2d.scenario import ParticipantFilter, Scenario, ScenarioBuilder

pytestmark = pytest.mark.dataset_parser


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
    participants, times = result
    assert result.participants is participants
    assert result.time_range == times
    assert times == (32080, 32160)
    assert parser.frame_ids == [32080, 32120, 32160]
    assert set(participants) == {"001", "1"}
    assert all(pid == p.id_ == p.trajectory.id_ for pid, p in participants.items())
    assert participants["001"].trajectory.frames == [32080, 32120, 32160]
    obstacle = participants["1"]
    assert obstacle.static_time_range == times
    assert obstacle.is_active(32120) and not obstacle.is_active(32161)

    scene = ScenarioBuilder(participants, time_range=times).build(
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


@pytest.mark.parametrize("first_frame", [1, 2**53, 2**60])
def test_ngsim_inclusive_bounds_between_frames(tmp_path, first_frame):
    path = tmp_path / "tracks.csv"
    path.write_text(
        "Vehicle_ID,Frame_ID,Global_X,Global_Y,v_Vel,v_Acc,v_Length,v_Width\n"
        + "".join(f"1,{first_frame + i},0,0,1,0,14.7,6.2\n" for i in range(3))
    )
    parser = NGSIMParser()
    start = first_frame * 100
    actors, times = parser.parse_trajectory(path.name, tmp_path, (start + 1, start + 199))
    assert times == (start + 100, start + 100)
    assert actors[1].trajectory.frames == [start + 100]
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
    actors, times = result
    assert times == (200, 300)
    assert list(actors) == [id_]
    actor = actors[id_]
    assert actor.id_ == actor.trajectory.id_ == id_
    assert type(actor.id_) is int
    assert actor.trajectory.frames == [200, 300]
    assert actor.get_state(200).x == pytest.approx(5.5 * 0.3048)

    scene = ScenarioBuilder(actors, time_range=times).build(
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


@pytest.mark.parametrize("track_id,kind", [("001", "bus"), ("1", "motorcycle")])
def test_av2_string_track_ids_and_vehicle_types(tmp_path, track_id, kind):
    pytest.importorskip("fastparquet")
    path = tmp_path / "tracks.parquet"
    pd.DataFrame(
        {
            "track_id": ["001", "1"],
            "object_type": ["bus", "motorcyclist"],
            "timestep": [1, 1],
            "position_x": [1.0, 2.0],
            "position_y": [0.0, 2.0],
            "heading": [0.0, 0.0],
            "velocity_x": [1.0, 2.0],
            "velocity_y": [0.0, 0.0],
        }
    ).to_parquet(path, engine="fastparquet")
    result = Argoverse2Parser().parse_trajectory(path.name, tmp_path)
    assert isinstance(result, TrajectoryParseResult)
    actors, times = result
    assert {pid: p.type_ for pid, p in actors.items()} == {"001": "bus", "1": "motorcycle"}
    scene = ScenarioBuilder(actors, time_range=times).build(
        start_time_ms=100,
        duration_s=0.1,
        fps=10,
        participant_filter=ParticipantFilter(types=(kind,)),
    )
    scene.save(tmp_path / "av2.tactics")
    restored = Scenario.load(tmp_path / "av2.tactics")
    assert list(restored.participants) == [track_id]
    assert restored.participants[track_id].type_ == kind


def test_levelx_windows_keep_only_observed_participants(tmp_path):
    (tmp_path / "00_recordingMeta.csv").write_text("locationId\n0\n")
    (tmp_path / "00_tracksMeta.csv").write_text(
        "trackId,initialFrame,finalFrame,class,length,width\n"
        "1,1,3,car,4.5,2.0\n2,1,3,car,4.5,2.0\n"
    )
    (tmp_path / "00_tracks.csv").write_text(
        "trackId,frame,xCenter,yCenter,heading,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
        "1,1,1,0,0,1,0,0,0\n1,3,3,0,0,1,0,0,0\n2,2,2,0,0,1,0,0,0\n"
    )
    parser = LevelXParser("inD")
    result = parser.parse_trajectory(0, tmp_path, (41, 90))
    assert isinstance(result, TrajectoryParseResult)
    actors, times = result
    assert list(actors) == [2]
    assert times == (80, 80)
    assert parser.parse_trajectory(0, tmp_path, (41, 79)) == ({}, (inf, -inf))
    assert parser.parse_trajectory(0, tmp_path, ids=[]) == ({}, (inf, -inf))


def test_levelx_preserves_source_order_motion_columns_and_gaps(tmp_path):
    (tmp_path / "01_tracksMeta.csv").write_text(
        "trackId,initialFrame,finalFrame,class,length,width\n"
        "3,1,1,car,4.5,2\n2,1,3,cycle,1.8,0.6\n"
    )
    path = tmp_path / "01_tracks.csv"
    header = (
        "trackId,frame,xCenter,yCenter,heading,xVelocity,yVelocity,xAcceleration,yAcceleration\n"
    )
    rows = ["2,1,0,0,90,3,4,5,6\n", "3,1,2,3,0,0,0,0,0\n", "2,3,1,1,90,3,4,5,6\n"]
    path.write_text(header + "".join(rows))
    parser = LevelXParser("exiD")
    people, times = parser.parse_trajectory(1, tmp_path)
    assert list(people) == [3, 2]
    assert times == (40, 120)
    track = people[2].trajectory
    assert track.frames == [40, 120] and not track.stable_freq
    assert track.initial_state.heading == pytest.approx(pi / 2)
    assert track.initial_state.velocity == (3, 4)
    assert track.initial_state.acceleration == (5, 6)
    path.write_text(header + "".join(reversed(rows)))
    with pytest.raises(KeyError, match="early time stamp"):
        parser.parse_trajectory(1, tmp_path)


def test_citysim_filters_before_measuring_first_box(tmp_path):
    path = tmp_path / "vehicles.csv"
    path.write_text(
        "carId,frameNum,carCenterXft,carCenterYft,course,speed,"
        "boundingBox1Xft,boundingBox1Yft,boundingBox2Xft,boundingBox2Yft,"
        "boundingBox3Xft,boundingBox3Yft,boundingBox4Xft,boundingBox4Yft\n"
        "7,0,0,0,0,0,0,0,20,0,20,8,0,8\n"
        "7,1,10,5,90,20,0,0,12,0,12,6,0,6\n"
        "8,1,10,5,90,20,0,0,12,0,12,6,0,6\n"
        "7,2,11,5,90,20,0,0,20,0,20,8,0,8\n"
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
    assert state.speed == pytest.approx(8.9408)  # 20 mph in m/s
    assert parser.get_time_range(path.name, tmp_path) == (0, 66)
    assert parser.parse_trajectory(path.name, tmp_path, (34, 65)) == ({}, (inf, -inf))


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


def test_interaction_pedestrian_ids_follow_source_order(tmp_path):
    parser = InteractionParser()
    path = tmp_path / "pedestrian_tracks_000.csv"
    path.write_text("track_id,timestamp_ms,x,y,vx,vy\nP8,100,1,1,1,0\nP4,100,2,3,0,1\n")
    actors, times = parser.parse_pedestrians({}, path)
    assert [(pid, p.source_id) for pid, p in actors.items()] == [(0, "P8"), (1, "P4")]
    scene = ScenarioBuilder(actors, time_range=times).build(
        start_time_ms=100, duration_s=0.1, fps=10, ego_id=0
    )
    scene.save(tmp_path / "interaction.tactics")
    assert Scenario.load(tmp_path / "interaction.tactics").ego.source_id == "P8"


def test_interaction_merges_filtered_ranges_and_overwrites_duplicate_frames(tmp_path, caplog):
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
    people = result.participants
    assert people[7].length == 4 and people[7].trajectory.frames == [100]
    assert people[7].get_state(100).location == (5, 3)
    assert people[7].get_state(100).heading == 0.3
    assert "overwritten" in caplog.text
    assert [people[i].source_id for i in (8, 9)] == ["P8", "P4"]
    assert all(i == actor.id_ == actor.trajectory.id_ for i, actor in people.items())
    assert parser.get_time_range(0, tmp_path) == (0, 200)
    assert parser.parse_trajectory(0, tmp_path, (101, 199)) == ({}, (inf, -inf))


@pytest.mark.integration
@pytest.mark.private_data
@pytest.mark.parametrize(
    "dataset,file,parser",
    [
        ("DLP", "DJI_0012_frames.json", DLPParser),
        ("NGSIM", "trajectories-0750am-0805am.csv", NGSIMParser),
    ],
)
def test_recording_windows(tmp_path, dataset, file, parser, trajectory_root, request):
    folder = (
        request.getfixturevalue("dlp_folder") if dataset == "DLP" else trajectory_root / dataset
    )
    if not (folder / file).is_file():
        pytest.skip(f"Missing local {dataset} sample {folder / file}")
    actors, times = parser().parse_trajectory(file, folder, time_range=(0, 10000))
    assert all(pid == actor.id_ == actor.trajectory.id_ for pid, actor in actors.items())
    recording_id = f"{dataset}/{Path(file).stem}"
    builder = ScenarioBuilder(actors, time_range=times, recording_id=recording_id)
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
            static = [pid for pid, actor in actors.items() if isinstance(actor, Obstacle)]
            assert static
            for pid in static:
                assert restored.participants[pid].trajectory.frames == list(scene.frames)
                assert actors[pid].trajectory.frames == [times[0]]
