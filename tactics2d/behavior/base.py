# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared behavior model interfaces."""

import logging
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional

from .results import BehaviorRolloutResult

if TYPE_CHECKING:
    from tactics2d.scenario import Scenario

LOGGER = logging.getLogger(__name__)


class BehaviorModelBase(ABC):
    """Base interface for Tactics2D behavior models.

    Attributes:
        parallel_workers (int): Default thread count for `predict_batch()`.
            0 disables parallelism. Subclasses may override this in ``__init__``.
    """

    parallel_workers: int = 0

    @abstractmethod
    def predict(
        self,
        participants: Dict[object, object],
        map_: Optional[object],
        frame: int,
        agent_ids: Optional[Iterable[object]] = None,
    ) -> Dict[object, object]:
        """Plan future trajectories for the specified traffic participants."""

    @abstractmethod
    def rollout(
        self,
        participants: Dict[object, object],
        map_: Optional[object],
        ego_id: object,
        start_frame: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
        **model_options,
    ) -> BehaviorRolloutResult:
        """Run a closed-loop rollout from a millisecond timestamp.

        Model implementations expose their supported ``model_options`` as
        explicit keyword-only parameters.
        """

    def predict_scenario(
        self,
        scenario: "Scenario",
        frame: int,
        agent_ids: Optional[Iterable[object]] = None,
        **model_options,
    ) -> Dict[object, object]:
        """Predict trajectories at a scenario grid point.

        Args:
            scenario: Sample providing the participants and map.
            frame: Absolute timestamp in milliseconds.
            agent_ids: IDs to predict. Defaults to the scenario targets, then the
                model's usual selection if the scenario has no targets.
            **model_options (dict): Additional arguments passed to `predict()`.

        Returns:
            Predicted trajectories keyed by participant ID.

        Raises:
            ValueError: If the timestamp is outside the scenario grid.
        """
        if frame not in scenario.frames:
            raise ValueError(f"Prediction frame {frame} ms is outside the scenario grid")
        if agent_ids is None:
            agent_ids = scenario.target_ids or None
        return self.predict(
            scenario.participants, scenario.map_, frame, agent_ids=agent_ids, **model_options
        )

    def rollout_scenario(
        self,
        scenario: "Scenario",
        *,
        ego_id: object = None,
        start_frame: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
        **model_options,
    ) -> BehaviorRolloutResult:
        """Run closed-loop simulation on a scenario.

        Args:
            scenario: Sample providing the participants and map.
            ego_id: Ego participant ID. Defaults to the annotated ego.
            start_frame: Absolute timestamp in milliseconds. By default the model
                chooses the start after warmup.
            controlled_ids: Participants to control, independent of prediction targets.
            **model_options (dict): Additional arguments passed to `rollout()`.

        Returns:
            The model's rollout result, including timing and termination details.

        Raises:
            ValueError: If the ego is missing or the start lies outside the window.
        """
        ego_id = scenario.ego_id if ego_id is None else ego_id
        if ego_id is None or ego_id not in scenario.participants:
            raise ValueError("A rollout requires an ego ID present in the scenario")
        if (
            start_frame is not None
            and not scenario.time_range[0] <= start_frame < scenario.time_range[1]
        ):
            raise ValueError(f"Start frame {start_frame} ms is outside the scenario window")
        return self.rollout(
            scenario.participants,
            scenario.map_,
            ego_id,
            start_frame=start_frame,
            controlled_ids=controlled_ids,
            **model_options,
        )

    def predict_batch(
        self,
        participants: Dict[object, object],
        map_: Optional[object],
        frames: List[int],
        agent_ids: Optional[Iterable[object]] = None,
        max_workers: Optional[int] = None,
    ) -> Dict[int, Dict[object, object]]:
        """Predict trajectories for multiple frames, optionally in parallel.

        When *max_workers* > 1, frames are dispatched across a
        ``ThreadPoolExecutor``.  Subclasses whose `predict()` mutates
        shared instance state should override this method or ensure
        thread-safety.

        This method forwards the four shared inputs to `predict()`. To use model-specific
        options such as LimSim’s `route_map` or InterSim’s `decider`, call `predict()` directly.

        A frame that raises maps to an empty dict so the rest of the batch
        survives, and the failure is logged.

        Args:
            participants: Traffic participants keyed by agent id.
            map_: Semantic map, or ``None``.
            frames: Frame timestamps to predict for, in any order.
            agent_ids: Optional explicit ids to control. Read once and reused
                for every frame.
            max_workers: Maximum thread count. Defaults to
                `parallel_workers`.  0 or 1 runs sequentially.

        Returns:
            ``{frame: {agent_id: Trajectory}}`` — the same structure the
            notebook ``compute_predictions`` helper used to produce.
        """
        if agent_ids is not None:
            agent_ids = tuple(agent_ids)
        workers = max_workers if max_workers is not None else self.parallel_workers
        if workers <= 1:
            result = {}
            for f in frames:
                try:
                    result[f] = self.predict(participants, map_, f, agent_ids=agent_ids)
                except Exception:
                    LOGGER.warning("predict() failed for frame %s.", f, exc_info=True)
                    result[f] = {}
            return result

        result = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_frame = {
                executor.submit(self.predict, participants, map_, f, agent_ids=agent_ids): f
                for f in frames
            }
            for future in as_completed(future_to_frame):
                f = future_to_frame[future]
                try:
                    result[f] = future.result()
                except Exception:
                    LOGGER.warning("predict() failed for frame %s.", f, exc_info=True)
                    result[f] = {}
        return result
