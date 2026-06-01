from __future__ import annotations

import numpy as np

from src.agents.base import Agent


def clamp_from_state(price: float, state: dict) -> float:
    min_price = float(state.get("min_price", 5.0))
    max_price = float(state.get("max_price", 50.0))
    return float(min(max(price, min_price), max_price))


def competitor_average(state: dict, agent_id: int, default: float = 25.0) -> float:
    prices = state.get("last_prices") or []
    if len(prices) <= 1:
        return float(state.get("competitor_avg_price", default))
    competitor_prices = [price for idx, price in enumerate(prices) if idx != agent_id]
    if not competitor_prices:
        return float(state.get("competitor_avg_price", default))
    return float(sum(competitor_prices) / len(competitor_prices))


class AggressiveDiscountAgent(Agent):
    def __init__(self, discount: float = 2.0):
        self.discount = discount

    def act(self, state: dict, agent_id: int) -> float:
        return clamp_from_state(competitor_average(state, agent_id) - self.discount, state)


class PremiumAgent(Agent):
    def __init__(self, premium: float = 3.0):
        self.premium = premium

    def act(self, state: dict, agent_id: int) -> float:
        return clamp_from_state(competitor_average(state, agent_id) + self.premium, state)


class CopycatAgent(Agent):
    def act(self, state: dict, agent_id: int) -> float:
        prices = state.get("last_prices") or []
        profits = state.get("last_profits") or []
        if not prices or not profits or max(profits) <= 0.0:
            return clamp_from_state(competitor_average(state, agent_id), state)

        best_idx = int(max(range(len(profits)), key=lambda idx: profits[idx]))
        if best_idx < len(prices):
            return clamp_from_state(float(prices[best_idx]), state)
        return clamp_from_state(competitor_average(state, agent_id), state)


class RandomAgent(Agent):
    def __init__(self, std: float = 4.0, seed: int | None = None):
        self.std = std
        self.rng = np.random.default_rng(seed)

    def act(self, state: dict, agent_id: int) -> float:
        center = competitor_average(state, agent_id, default=25.0)
        return clamp_from_state(float(self.rng.normal(center, self.std)), state)
