from __future__ import annotations

from src.agents.base import Agent
from src.agents.scripted_agents import clamp_from_state


class RuleBasedAgentX(Agent):
    def __init__(self, step_size: float = 1.0):
        self.step_size = step_size
        self.previous_profit: float | None = None
        self.current_price: float | None = None

    def act(self, state: dict, agent_id: int) -> float:
        competitor_avg = float(state.get("competitor_avg_price", 25.0))
        last_prices = state.get("last_prices") or []
        last_profits = state.get("last_profits") or []

        if self.current_price is None:
            if agent_id < len(last_prices):
                self.current_price = float(last_prices[agent_id])
            else:
                self.current_price = competitor_avg

        if agent_id < len(last_profits):
            current_profit = float(last_profits[agent_id])
            if self.previous_profit is None:
                self.current_price = competitor_avg
            elif current_profit > self.previous_profit:
                self.current_price += self.step_size
            elif current_profit < self.previous_profit:
                self.current_price -= self.step_size
            self.previous_profit = current_profit

        return clamp_from_state(self.current_price, state)
