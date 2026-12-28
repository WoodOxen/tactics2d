# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Decision-search adapter for LimSim-style joint behavior decisions."""

import math
import random
from functools import cache
from typing import Dict, List, Optional, Sequence, Tuple

from tactics2d.map.element import Map
from tactics2d.search import MCTS

from .action import LimSimAction
from .config import LimSimConfig
from .decision_state import AgentDecisionState, JointDecisionState
from .lane_follower import LaneFollower, is_action_valid
from .reward import LimSimReward


class LimSimDecisionSearch:
    """Joint high-level behavior search using the existing Tactics2D MCTS."""

    def __init__(self, config: LimSimConfig):
        self.config = config
        self.follower = LaneFollower(config)
        self.reward = LimSimReward(config)
        self._decision_steps = max(1, int(round(config.decision_resolution / config.dt)))

    def plan(
        self,
        agents: Sequence[AgentDecisionState],
        map_: Optional[Map],
        obstacle_trajectories: Sequence[Sequence[AgentDecisionState]] = (),
    ) -> Tuple[Dict[object, LimSimAction], Dict[object, List[AgentDecisionState]], object]:
        """Plan one joint action for a group of interacting agents.

        Runs one chained MCTS per decision step with budget
        ``base_budget / (depth/2 + 1)``, each step rooted at the previous best child.
        """

        agents = [agent.with_lane_access(self.config.respect_lane_access) for agent in agents]
        start_state = JointDecisionState(
            agents=tuple(agents), depth=0, trajectories=tuple(tuple() for _ in agents)
        )
        decision_obstacles = self._coarsen_obstacles(obstacle_trajectories)
        obstacle_safety = self.reward.prepare_obstacles(decision_obstacles)

        # Lane permissions and transitions are stable only within this planning call.
        @cache
        def actions_for(agent):
            actions = [
                action
                for action in self.config.candidate_actions
                if is_action_valid(agent, action, map_)
            ]
            return self._prune_actions(agent, actions) or [LimSimAction.KS]

        @cache
        def advance(agent, action):
            return self.follower.advance_endpoint(agent, action, map_, steps=self._decision_steps)

        def terminal_fn(state: JointDecisionState) -> bool:
            return state.depth >= self.config.terminal_depth

        def expand_fn(state: JointDecisionState):
            choices = [
                [advance(agent, action) for action in actions_for(agent)] for agent in state.agents
            ]
            return self._expand(state, choices)

        @cache
        def reward_fn(state: JointDecisionState) -> float:
            trajectories = dict(zip(state.agent_ids, state.trajectories))
            if not any(trajectories.values()):
                trajectories = {a.agent_id: [advance(a, a.action)] for a in state.agents}
            return self.reward.evaluate(
                agents, trajectories, decision_obstacles, obstacle_safety=obstacle_safety
            )

        def simulate_fn(state: JointDecisionState) -> JointDecisionState:
            while not terminal_fn(state):
                next_agents = tuple(
                    advance(agent, random.choice(actions_for(agent))) for agent in state.agents
                )
                state = self._successor(state, next_agents)
            return state

        # --- chained MCTS: one search per decision step with decaying budget ---
        base_budget = max(1, self.config.mcts_iterations)
        current_state = start_state
        best_intermediate = start_state
        last_root = None

        for depth in range(self.config.terminal_depth):
            budget = max(2, int(base_budget / (depth / 2.0 + 1.0)))
            mcts = MCTS(
                terminal_fn=terminal_fn,
                expand_fn=expand_fn,
                reward_fn=reward_fn,
                simulate_fn=simulate_fn,
                exploration_weight=self.config.exploration_weight,
            )
            _, last_root = mcts.plan(start=current_state, max_try=budget)

            selected = self._best_state_from_root(last_root)
            if selected is None:
                break
            best_intermediate = selected

            # early termination: good-enough terminal state
            if terminal_fn(selected) and reward_fn(selected) > 0.8:
                break

            # follow best child as the root for the next decision step
            current_state = selected

        # --- one-step fallback: did MCTS beat the greedy immediate choice? ---
        selected = best_intermediate
        # Keep the greedy pass's original pairwise summation order for exact tie-breaking.
        root_fallback = max(
            expand_fn(start_state),
            key=lambda candidate: self.reward.evaluate(
                agents, dict(zip(candidate.agent_ids, candidate.trajectories)), decision_obstacles
            ),
            default=None,
        )
        if root_fallback is not None and reward_fn(root_fallback) > reward_fn(selected):
            selected = root_fallback

        coarse_trajectories = selected.trajectory_dict()
        actions = {
            agent.agent_id: (
                coarse_trajectories[agent.agent_id][0].action
                if coarse_trajectories.get(agent.agent_id)
                else agent.action
            )
            for agent in agents
        }
        trajectories = self._densify_trajectories(agents, coarse_trajectories, map_)
        return actions, trajectories, last_root

    @staticmethod
    def _successor(state, next_agents):
        """Extend immutable histories without copying them through temporary lists."""
        return JointDecisionState(
            agents=next_agents,
            depth=state.depth + 1,
            trajectories=tuple(
                history + (agent,) for history, agent in zip(state.trajectories, next_agents)
            ),
        )

    def _expand(self, state, choices):
        """Visit the Cartesian product lazily, preserving the shuffled mixed-radix order."""
        order = list(range(math.prod(map(len, choices))))
        random.shuffle(order)
        for offset in order:
            agents = []
            for options in reversed(choices):
                offset, index = divmod(offset, len(options))
                agents.append(options[index])
            yield self._successor(state, tuple(reversed(agents)))

    def _coarsen_obstacles(
        self, trajectories: Sequence[Sequence[AgentDecisionState]]
    ) -> list[list[AgentDecisionState]]:
        """Sample dense obstacle predictions at decision-resolution endpoints."""

        steps = self._decision_steps
        result = []
        for trajectory in trajectories:
            if not trajectory:
                continue
            result.append(
                [
                    trajectory[min((depth + 1) * steps - 1, len(trajectory) - 1)]
                    for depth in range(self.config.terminal_depth)
                ]
            )
        return result

    def _densify_trajectories(
        self,
        initial_agents: Sequence[AgentDecisionState],
        coarse_trajectories: Dict[object, List[AgentDecisionState]],
        map_: Optional[Map],
    ) -> Dict[object, List[AgentDecisionState]]:
        """Generate dense trajectories only for the selected decision branch."""

        steps_per_decision = self._decision_steps
        dense = {}
        for initial_agent in initial_agents:
            current = initial_agent
            states = []
            decisions = coarse_trajectories.get(initial_agent.agent_id, [])
            actions = [state.action for state in decisions] or [initial_agent.action]
            for action in actions:
                remaining = self.config.horizon_steps - len(states)
                if remaining <= 0:
                    break
                segment = self.follower.rollout(
                    current, action, map_, steps=min(steps_per_decision, remaining)
                )
                states.extend(segment)
                if segment:
                    current = segment[-1]
            if len(states) < self.config.horizon_steps:
                fill_action = actions[-1]
                states.extend(
                    self.follower.rollout(
                        current, fill_action, map_, steps=self.config.horizon_steps - len(states)
                    )
                )
            dense[initial_agent.agent_id] = states
        return dense

    def _prune_actions(
        self, agent: AgentDecisionState, actions: List[LimSimAction]
    ) -> List[LimSimAction]:
        """Drop context-irrelevant actions to reduce the MCTS branching factor.

        Drops AC at near-max speed and DC at near-min speed; keeps KS as a fallback.
        """
        if len(actions) <= 2:
            return actions  # already minimal

        keep = set(actions)
        speed_ratio = agent.speed / max(self.config.max_speed, 1.0)

        if speed_ratio >= 0.95:
            keep.discard(LimSimAction.AC)
        if speed_ratio <= 0.02:
            keep.discard(LimSimAction.DC)

        result = [a for a in actions if a in keep]
        # ensure KS is always available as the safe option
        if LimSimAction.KS not in result:
            result.append(LimSimAction.KS)
        return result

    def _best_state_from_root(self, root) -> Optional[JointDecisionState]:
        if root is None or not root.children:
            return None
        node = root
        while node.children:
            visited = [child for child in node.children if child.visits > 0]
            candidates = visited or node.children
            node = max(candidates, key=lambda child: child.total_reward / max(child.visits, 1))
        return node.state
