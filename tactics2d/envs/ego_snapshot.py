# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build ego snapshots for parking and racing."""

from tactics2d.display.snapshot import CameraMetadata, ParticipantElement, SceneSnapshot


def build_ego_snapshot(manager, *, perception_range: float) -> SceneSnapshot:
    """Capture a single-vehicle environment with a camera range in metres."""
    agent = manager.agent
    state = agent.current_state
    pose = agent.get_pose()
    position = (state.x, state.y)
    participants = {
        pid: ParticipantElement(
            id_=pid,
            shape="polygon",
            geometry=list(pose.coords) if pid == 0 else [],
            position=position,
            rotation=state.heading,
            type_="vehicle",
            velocity=(state.vx, state.vy),
            length=p.length,
            width=p.width,
        )
        for pid, p in manager.participants.items()
    }
    camera = CameraMetadata(
        id_="ego-camera", position=position, yaw=state.heading, perception_range=perception_range
    )
    return SceneSnapshot(
        frame=manager.cnt_step, participants=participants, cameras=[camera], ego_participant_id=0
    )
