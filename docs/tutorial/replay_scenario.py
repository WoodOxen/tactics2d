# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Force complete, single-lane vehicle tracks into an isolated SUMO replay via TraCI."""

import argparse
import json
import math

from tactics2d.participant.element import Vehicle
from tactics2d.scenario import Scenario


def commands(scene, bindings, offset):
    """Prepare per-frame front-bumper poses in metres and clockwise headings in degrees.

    Each binding is a JSON array [participant ID, SUMO edge ID, lane index].
    Networks must share the scenario's axis directions. Only translation is supported.
    """
    if not bindings or not all(math.isfinite(v) for v in offset):
        raise ValueError("Provide vehicle bindings and a finite XY translation")
    dx, dy = offset
    frames = scene.frames
    tracks = {}
    for key, edge, lane in bindings:
        if type(key) not in (int, str) or key in tracks or key not in scene.participants:
            raise ValueError(f"Invalid or duplicate participant ID {key!r}")
        if (
            isinstance(lane, bool)
            or not isinstance(lane, int)
            or lane < 0
            or not isinstance(edge, str)
            or not edge
        ):
            raise ValueError(f"Invalid edge or lane for {key!r}")
        actor = scene.participants[key]
        if not isinstance(actor, Vehicle) or actor.trajectory.frames != frames:
            raise ValueError(f"Expected a complete vehicle track for {key!r}")
        for dimension in (actor.length, actor.width):
            if dimension is None or not math.isfinite(dimension) or dimension <= 0:
                raise ValueError(f"Missing vehicle dimensions for {key!r}")
        poses = []
        for t in frames:
            s = actor.trajectory.get_state(t)
            if s.heading is None or s.speed is None or not math.isfinite(s.speed) or s.speed < 0:
                raise ValueError(f"Missing heading or speed for {key!r} at {t} ms")
            x = s.x + dx + actor.length * 0.5 * math.cos(s.heading)
            y = s.y + dy + actor.length * 0.5 * math.sin(s.heading)
            poses.append((x, y, (90 - math.degrees(s.heading)) % 360, s.speed))
        tracks[key] = (edge, lane, poses)
    return tracks


def replay(scene, network, bindings, offset, binary="sumo"):
    """Run one SUMO step per sample and verify placement, road and speed readbacks."""
    tracks = commands(scene, bindings, offset)
    if not (1000 / scene.fps).is_integer():
        raise ValueError("SUMO example requires a constant integer millisecond step")
    import traci

    traci.start(
        [
            binary,
            "-n",
            str(network),
            "--step-length",
            str(1 / scene.fps),
            "--lateral-resolution",
            "0.1",
            "--no-step-log",
            "--xml-validation",
            "never",
        ]
    )
    try:
        vehicles = traci.vehicle
        errors = dict(position_m=0.0, angle_deg=0.0, speed_mps=0.0)
        for i, (key, (edge, lane, poses)) in enumerate(tracks.items()):
            vid = f"actor_{i}"
            traci.route.add(vid, [edge])
            vehicles.add(vid, vid, departLane=str(lane), departSpeed=str(poses[0][3]))
            vehicles.setLength(vid, scene.participants[key].length)
            vehicles.setWidth(vid, scene.participants[key].width)
            vehicles.setSpeedMode(vid, 0)
            vehicles.setLaneChangeMode(vid, 0)
        for index, t in enumerate(scene.frames):
            for i, (edge, lane, poses) in enumerate(tracks.values()):
                vid = f"actor_{i}"
                x, y, angle, speed = poses[index]
                vehicles.setSpeed(vid, speed)
                vehicles.moveToXY(vid, edge, lane, x, y, angle, keepRoute=1)
            traci.simulationStep()
            for i, (edge, lane, poses) in enumerate(tracks.values()):
                vid = f"actor_{i}"
                if vehicles.getRoadID(vid) != edge or vehicles.getLaneIndex(vid) != lane:
                    raise ValueError(f"Wrong road or lane for {vid} at {t} ms")
                x, y, angle, speed = poses[index]
                observed = {
                    "position_m": math.dist((x, y), vehicles.getPosition(vid)),
                    "angle_deg": abs((vehicles.getAngle(vid) - angle + 180) % 360 - 180),
                    "speed_mps": abs(vehicles.getSpeed(vid) - speed),
                }
                for field, error in observed.items():
                    if not math.isfinite(error) or error > 0.01:
                        raise ValueError(f"Readback error for {vid} at {t} ms: {field}={error}")
                    errors[field] = max(errors[field], error)
        return dict(
            version=traci.getVersion()[1],
            frames=scene.num_frames,
            vehicles=len(tracks),
            step_s=traci.simulation.getDeltaT(),
            max_error=errors,
        )
    finally:
        traci.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample")
    parser.add_argument("network")
    parser.add_argument(
        "--vehicle",
        action="append",
        required=True,
        type=json.loads,
        help='JSON array [participant ID, "edge", lane index]',
    )
    parser.add_argument("--offset", nargs=2, type=float, required=True, metavar=("DX_M", "DY_M"))
    parser.add_argument("--sumo", default="sumo")
    args = parser.parse_args()
    print(
        json.dumps(
            replay(Scenario.load(args.sample), args.network, args.vehicle, args.offset, args.sumo)
        )
    )


if __name__ == "__main__":
    main()
