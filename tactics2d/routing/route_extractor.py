# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extract lane sequences from recorded vehicle trajectories."""

from typing import Dict, Iterable, List, Optional, Tuple, Union

from tactics2d.map.element import Map
from tactics2d.participant.element import Vehicle


def match_lane_for_state(
    map_: Map,
    x: float,
    y: float,
    heading: float,
    lane_match_radius: float = 4.0,
    heading_weight: float = 2.0,
) -> Optional[Union[str, int]]:
    """Find the lane ID that best matches a single (x, y, heading) state.

    Delegates distance and heading scoring to `Map.match_lane()`.

    Args:
        map_: Tactics2D Map with lanes.
        x: Map x coordinate in metres.
        y: Map y coordinate in metres.
        heading: Yaw angle in radians.
        lane_match_radius: Maximum lateral distance to a lane candidate (m).
        heading_weight: Weight of heading error relative to distance.

    Returns:
        Matching lane ID, or ``None`` if no lane is within range.
    """
    if map_ is None:
        return None
    return map_.match_lane(x, y, heading, radius=lane_match_radius, heading_weight=heading_weight)


def extract_lane_sequence(
    participant: Vehicle,
    map_: Map,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    lane_match_radius: float = 4.0,
    heading_weight: float = 2.0,
    min_dwell_frames: int = 5,
) -> List[Union[str, int]]:
    """Extract the ordered lane sequence a vehicle follows.

    Projects each frame in the vehicle's trajectory onto the map's lane
    graph using `match_lane_for_state()`. Consecutive duplicates are
    collapsed so the returned list records only lane *transitions*.

    Args:
        participant: Vehicle with recorded trajectory states.
        map_: Tactics2D Map with lanes.
        start_frame: First timestamp in milliseconds (inclusive).
            Defaults to the earliest frame in the trajectory.
        end_frame: Last timestamp in milliseconds (inclusive).
            Defaults to the latest frame in the trajectory.
        lane_match_radius: Search radius in metres.
        heading_weight: Weight of heading error relative to distance.
        min_dwell_frames: Minimum number of matched samples per lane run.
            Defaults to five samples (half a second at 10 Hz).

    Returns:
        Ordered list of lane IDs (no consecutive duplicates).
    """
    return _lane_sequence(
        participant,
        map_,
        reference_frame=None,
        start_frame=start_frame,
        end_frame=end_frame,
        min_dwell_frames=min_dwell_frames,
        lane_match_radius=lane_match_radius,
        heading_weight=heading_weight,
    )


def _lane_sequence(
    participant,
    map_,
    reference_frame,
    *,
    start_frame=None,
    end_frame=None,
    min_dwell_frames=5,
    **matching,
):
    """Keep the suffix beginning with the matched visit containing the reference frame."""
    sequence = []
    current_lane, dwell, at_reference = None, 0, False
    for frame, state in participant.trajectory.history_states.items():
        if start_frame is not None and frame < start_frame:
            continue
        if end_frame is not None and frame > end_frame:
            break
        lane_id = match_lane_for_state(map_, state.x, state.y, state.heading, **matching)
        if lane_id is None:
            continue
        if lane_id != current_lane:
            current_lane, dwell, at_reference = lane_id, 0, False
        dwell += 1
        if frame == reference_frame:
            at_reference = True
        if dwell < min_dwell_frames:
            continue

        # A visit can reach the dwell threshold before or after the reference frame.
        if at_reference:
            sequence.clear()
            at_reference = False
        if not sequence or sequence[-1] != lane_id:
            sequence.append(lane_id)
    return sequence


def extract_all_lane_sequences(
    participants: Dict[object, object],
    map_: Map,
    reference_frame: int,
    agent_ids: Optional[Iterable[object]] = None,
    **kwargs: Optional[Union[int, float]],
) -> Dict[object, Tuple[Union[str, int], ...]]:
    """Extract lane sequences for the selected vehicles.

    Count matched samples across the selected trajectory window before trimming
    to the visit containing ``reference_frame``. An unmatched reference or a visit
    below the dwell threshold leaves the full filtered sequence intact.

    Args:
        participants: Traffic participants keyed by ID.
        map_: Tactics2D map.
        reference_frame: Observation timestamp in milliseconds. Skip vehicles
            without a recorded state at this timestamp.
        agent_ids: Optional subset of participant IDs to process.
        **kwargs: Optional ``start_frame``, ``end_frame``, ``lane_match_radius``,
            ``heading_weight`` and ``min_dwell_frames`` as in `extract_lane_sequence`.

    Returns:
        Non-empty tuples of lane IDs keyed by vehicle ID.
    """
    route_map = {}
    ids = participants if agent_ids is None else agent_ids
    for pid in ids:
        participant = participants.get(pid)
        if not isinstance(participant, Vehicle) or not participant.trajectory.has_state(
            reference_frame
        ):
            continue
        sequence = _lane_sequence(participant, map_, reference_frame, **kwargs)
        if sequence:
            route_map[pid] = tuple(sequence)
    return route_map
