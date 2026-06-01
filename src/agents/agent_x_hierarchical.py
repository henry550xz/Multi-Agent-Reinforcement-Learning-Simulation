from __future__ import annotations

from src.agents.base import Agent
from src.agents.scripted_agents import clamp_from_state


class HierarchicalAgentX(Agent):
    def __init__(self, delta: float = 3.0, strong_win_margin: float = 0.15):
        self.delta = delta
        self.strong_win_margin = strong_win_margin
        self.last_intent = "balanced"

    def act(self, state: dict, agent_id: int) -> float:
        competitor_avg = float(state.get("competitor_avg_price", 25.0))
        profits = state.get("last_profits") or []

        if agent_id >= len(profits) or max(profits, default=0.0) <= 0.0:
            self.last_intent = "balanced"
        else:
            own_profit = float(profits[agent_id])
            best_profit = float(max(profits))
            avg_peer_profit = (
                sum(profit for idx, profit in enumerate(profits) if idx != agent_id)
                / max(1, len(profits) - 1)
            )
            if own_profit < best_profit:
                self.last_intent = "aggressive"
            elif own_profit > avg_peer_profit * (1.0 + self.strong_win_margin):
                self.last_intent = "premium"
            else:
                self.last_intent = "balanced"

        if self.last_intent == "aggressive":
            price = competitor_avg - self.delta
        elif self.last_intent == "premium":
            price = competitor_avg + self.delta
        else:
            price = competitor_avg
        return clamp_from_state(price, state)
