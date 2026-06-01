from __future__ import annotations

import copy

import numpy as np

from src.agents.base import Agent
from src.agents.scripted_agents import clamp_from_state
from src.algorithms.group_relative import select_best_candidate


class GRPOStyleAgentX(Agent):
    def __init__(
        self,
        env_ref,
        peer_agents: list[Agent],
        rollout_horizon: int = 5,
        num_candidates: int = 8,
        candidate_std: float = 3.0,
        seed: int | None = None,
    ):
        self.env_ref = env_ref
        self.peer_agents = peer_agents
        self.rollout_horizon = rollout_horizon
        self.num_candidates = max(1, num_candidates)
        self.candidate_std = candidate_std
        self.rng = np.random.default_rng(seed)
        self.last_debug: dict = {}

    def act(self, state: dict, agent_id: int) -> float:
        candidates = self._generate_candidates(state)
        rewards = [self._evaluate_candidate(candidate, agent_id) for candidate in candidates]
        best_candidate, debug_info = select_best_candidate(candidates, rewards)
        self.last_debug = {
            **debug_info,
            "candidate_prices": candidates,
            "candidates": candidates,
            "chosen_candidate": best_candidate,
        }
        return clamp_from_state(best_candidate, state)

    def _generate_candidates(self, state: dict) -> list[float]:
        center = float(state.get("competitor_avg_price", 25.0))
        base_candidates = [center, center - self.candidate_std, center + self.candidate_std]

        while len(base_candidates) < self.num_candidates:
            base_candidates.append(float(self.rng.normal(center, self.candidate_std)))

        candidates: list[float] = []
        for price in base_candidates[: self.num_candidates]:
            clamped = clamp_from_state(price, state)
            candidates.append(clamped)
        return candidates

    def _evaluate_candidate(self, candidate: float, agent_id: int) -> float:
        rollout_env = self.env_ref.clone()
        rollout_peers = copy.deepcopy(self.peer_agents)
        state = rollout_env._get_state()
        cumulative_reward = 0.0

        for step_idx in range(self.rollout_horizon):
            actions: list[float] = []
            for idx in range(rollout_env.num_agents):
                if idx == agent_id:
                    action = candidate if step_idx == 0 else candidate
                else:
                    peer_agent = self._peer_for_agent(rollout_peers, idx, agent_id)
                    action = peer_agent.act(state, idx)
                actions.append(action)

            state, rewards, _, _ = rollout_env.step(actions)
            cumulative_reward += float(rewards[agent_id])

        return cumulative_reward

    @staticmethod
    def _peer_for_agent(peer_agents: list[Agent], idx: int, agent_x_id: int) -> Agent:
        if len(peer_agents) > idx:
            return peer_agents[idx]
        peer_idx = idx if idx < agent_x_id else idx - 1
        return peer_agents[peer_idx]
