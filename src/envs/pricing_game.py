from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np


class PricingGameEnv:
    def __init__(
        self,
        num_agents: int = 5,
        agent_x_id: int = 0,
        base_demand: float = 100.0,
        unit_cost: float = 10.0,
        min_price: float = 5.0,
        max_price: float = 50.0,
        price_sensitivity: float = 0.25,
        seed: int | None = None,
    ):
        if num_agents < 2:
            raise ValueError("num_agents must be at least 2")
        if not 0 <= agent_x_id < num_agents:
            raise ValueError("agent_x_id must be a valid agent index")
        if min_price >= max_price:
            raise ValueError("min_price must be less than max_price")

        self.num_agents = num_agents
        self.agent_x_id = agent_x_id
        self.base_demand = base_demand
        self.unit_cost = unit_cost
        self.min_price = min_price
        self.max_price = max_price
        self.price_sensitivity = price_sensitivity
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.round = 0
        self.last_prices: list[float] = []
        self.last_profits: list[float] = []
        self.last_market_shares: list[float] = []
        self.market_demand = base_demand
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)

        self.round = 0
        initial_price = (self.min_price + self.max_price) / 2.0
        self.last_prices = [initial_price for _ in range(self.num_agents)]
        self.last_profits = [0.0 for _ in range(self.num_agents)]
        self.last_market_shares = [1.0 / self.num_agents for _ in range(self.num_agents)]
        self.market_demand = self.base_demand
        return self._get_state()

    def step(self, actions: list[float]) -> tuple[dict[str, Any], list[float], bool, dict[str, Any]]:
        if len(actions) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(actions)}")

        prices = [self._clamp_price(price) for price in actions]
        market_shares = self._compute_market_shares(prices)
        units_sold = [share * self.market_demand for share in market_shares]
        profits = [units * (price - self.unit_cost) for units, price in zip(units_sold, prices)]
        winner_id = int(max(range(self.num_agents), key=lambda idx: profits[idx]))

        self.round += 1
        self.last_prices = prices
        self.last_profits = profits
        self.last_market_shares = market_shares

        state = self._get_state()
        info = {
            "prices": prices,
            "profits": profits,
            "market_shares": market_shares,
            "units_sold": units_sold,
            "winner_id": winner_id,
        }
        done = False
        return state, profits, done, info

    def clone(self) -> "PricingGameEnv":
        return copy.deepcopy(self)

    def _get_state(self) -> dict[str, Any]:
        competitor_prices = [
            price for idx, price in enumerate(self.last_prices) if idx != self.agent_x_id
        ]
        competitor_avg_price = (
            float(sum(competitor_prices) / len(competitor_prices))
            if competitor_prices
            else float(self.last_prices[self.agent_x_id])
        )
        return {
            "round": self.round,
            "last_prices": list(self.last_prices),
            "last_profits": list(self.last_profits),
            "last_market_shares": list(self.last_market_shares),
            "market_demand": self.market_demand,
            "competitor_avg_price": competitor_avg_price,
            "agent_x_id": self.agent_x_id,
            "num_agents": self.num_agents,
            "min_price": self.min_price,
            "max_price": self.max_price,
            "unit_cost": self.unit_cost,
        }

    def _compute_market_shares(self, prices: list[float]) -> list[float]:
        min_price = min(prices)
        shifted = [price - min_price for price in prices]
        attractiveness = [math.exp(-self.price_sensitivity * price) for price in shifted]
        total = sum(attractiveness)
        if total <= 0.0:
            return [1.0 / self.num_agents for _ in prices]
        return [value / total for value in attractiveness]

    def _clamp_price(self, price: float) -> float:
        return float(min(max(float(price), self.min_price), self.max_price))
