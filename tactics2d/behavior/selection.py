# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Model-independent region selection for behavior scenes."""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from tactics2d.geometry import spatial


def validate_controlled_ids(ego_id, controlled_ids):
    """Materialize explicit control requests once, preserving automatic selection."""

    if controlled_ids is None:
        return None
    ids = list(dict.fromkeys(controlled_ids))
    if ego_id not in ids:
        raise ValueError(f"controlled_ids must contain ego_id {ego_id!r}; got {ids!r}")
    return ids


@dataclass(frozen=True)
class RegionSelection:
    """Vehicles selected for local interaction and background prediction."""

    agent_ids: List[object] = field(default_factory=list)
    background_agent_ids: List[object] = field(default_factory=list)
    center: Optional[Tuple[float, float]] = None
    radius: Optional[float] = None
    outer_radius: Optional[float] = None


class RegionSelector:
    """Select local Region of Interest agents from participants.

    Vehicles inside the radius are controlled; vehicles out to roughly twice the
    radius are kept as background obstacles.
    """

    @staticmethod
    def select_by_radius(
        participants: Dict[object, object],
        frame: int,
        center: Sequence[float],
        radius: float,
        outer_radius: Optional[float] = None,
        candidate_ids: Optional[Iterable[object]] = None,
    ) -> RegionSelection:
        """Select agents by distance to a fixed physical center."""

        if radius < 0:
            raise ValueError("radius must be non-negative.")
        outer = 2.0 * radius if outer_radius is None else outer_radius
        if outer < radius:
            raise ValueError("outer_radius must be greater than or equal to radius.")

        center_xy = (float(center[0]), float(center[1]))
        agent_ids = []
        background_agent_ids = []
        selected_ids = list(participants.keys()) if candidate_ids is None else list(candidate_ids)
        for agent_id in selected_ids:
            participant = participants.get(agent_id)
            if participant is None or not participant.trajectory.has_state(frame):
                continue
            state = participant.trajectory.get_state(frame)
            distance = spatial.euclidean_distance(state.location, center_xy)
            if distance <= radius:
                agent_ids.append(agent_id)
            elif distance <= outer:
                background_agent_ids.append(agent_id)

        return RegionSelection(
            agent_ids=agent_ids,
            background_agent_ids=background_agent_ids,
            center=center_xy,
            radius=float(radius),
            outer_radius=float(outer),
        )

    @staticmethod
    def select_around_agent(
        participants: Dict[object, object],
        frame: int,
        ego_id: object,
        radius: float,
        outer_radius: Optional[float] = None,
        include_ego: bool = True,
        candidate_ids: Optional[Iterable[object]] = None,
    ) -> RegionSelection:
        """Select agents around an ego participant."""

        ego = participants.get(ego_id)
        if ego is None or not ego.trajectory.has_state(frame):
            raise KeyError(f"ego_id {ego_id!r} is not active at frame {frame}.")

        ego_state = ego.trajectory.get_state(frame)
        selection = RegionSelector.select_by_radius(
            participants=participants,
            frame=frame,
            center=ego_state.location,
            radius=radius,
            outer_radius=outer_radius,
            candidate_ids=candidate_ids,
        )
        if not include_ego and ego_id in selection.agent_ids:
            agent_ids = [agent_id for agent_id in selection.agent_ids if agent_id != ego_id]
            return RegionSelection(
                agent_ids=agent_ids,
                background_agent_ids=selection.background_agent_ids,
                center=selection.center,
                radius=selection.radius,
                outer_radius=selection.outer_radius,
            )
        return selection

    @staticmethod
    def select_dense_region(
        participants: Dict[object, object],
        frame: int,
        max_agents: int,
        neighbor_count: int = 6,
        candidate_ids: Optional[Iterable[object]] = None,
    ) -> RegionSelection:
        """Select a compact local region around the densest active participant."""

        if max_agents <= 0:
            return RegionSelection()

        active = []
        selected_ids = list(participants.keys()) if candidate_ids is None else list(candidate_ids)
        for agent_id in selected_ids:
            participant = participants.get(agent_id)
            if participant is None or not participant.trajectory.has_state(frame):
                continue
            active.append((agent_id, participant.trajectory.get_state(frame)))

        if len(active) <= max_agents:
            return RegionSelection(
                agent_ids=[agent_id for agent_id, _ in active],
                center=active[0][1].location if active else None,
            )

        scored = []
        for agent_id, state in active:
            distances = sorted(
                spatial.euclidean_distance(state.location, other_state.location)
                for other_id, other_state in active
                if other_id != agent_id
            )
            k = min(neighbor_count, len(distances))
            mean_distance = sum(distances[:k]) / max(k, 1)
            scored.append((mean_distance, agent_id, state))

        _, _, anchor_state = min(scored, key=lambda item: item[0])
        ordered = sorted(
            active,
            key=lambda item: spatial.euclidean_distance(item[1].location, anchor_state.location),
        )
        agent_ids = [agent_id for agent_id, _ in ordered[:max_agents]]
        return RegionSelection(agent_ids=agent_ids, center=anchor_state.location)


select_by_radius = RegionSelector.select_by_radius
select_around_agent = RegionSelector.select_around_agent
select_dense_region = RegionSelector.select_dense_region
