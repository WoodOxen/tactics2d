# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect, annotate and replay standalone traffic scenarios."""


def select_vehicles(scene):
    from tactics2d.scenario import ParticipantFilter

    policy = ParticipantFilter(types=("vehicle",))
    return policy.select(scene.participants, region=None, required=set(), fps=scene.fps)


def annotate(scene, path):
    scene.set_ego("AV")
    scene.set_targets(["AV"])
    scene.add_group("focus", ["AV"])
    return scene.save(path)


def replay(scene):
    from tactics2d.traffic import ScenarioReplay, ScenarioStatus

    player = ScenarioReplay(scene)
    yield player.frame, player.get_observation()
    while player.scenario_status != ScenarioStatus.COMPLETED:
        states = player.update()
        yield player.frame, states


def nuscenes_window(root, path, *, name="scene-0685", start_sample=7, frame_count=126):
    from tactics2d.dataset_parser import NuScenesParser
    from tactics2d.map.parser import NuScenesMapParser

    record = NuScenesParser().parse_scenes([name], root)[name]
    scene = record.to_scenario(
        start_sample,
        fps=25,
        frame_count=frame_count,
        max_ego_gap_us=125_000,
        max_annotation_gap_us=750_000,
    )
    scene.map_ = NuScenesMapParser().parse(record.location, root)
    scene.save(path)
    return scene


if __name__ == "__main__":
    from pathlib import Path

    from scenario_export import read_first

    count, scene = read_first(Path("samples/manifest.csv"))
    print(f"Window 1 of {count}, vehicle IDs {list(select_vehicles(scene))}")
    for frame, states in replay(scene):
        print(frame, list(states))
