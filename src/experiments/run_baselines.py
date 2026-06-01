from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Callable

import numpy as np

from src.agents.agent_x_grpo import GRPOStyleAgentX
from src.agents.agent_x_hierarchical import HierarchicalAgentX
from src.agents.agent_x_rule import RuleBasedAgentX
from src.agents.base import Agent
from src.agents.scripted_agents import (
    AggressiveDiscountAgent,
    CopycatAgent,
    PremiumAgent,
    RandomAgent,
)
from src.envs.pricing_game import PricingGameEnv
from src.utils.plotting import plot_baseline_comparison


def create_peer_agents(
    num_agents: int,
    seed: int,
    population: str = "mixed",
    agent_x_id: int = 0,
) -> list[Agent]:
    peers: list[Agent] = []
    random_counter = 0

    for idx in range(num_agents):
        if idx == agent_x_id:
            peers.append(RandomAgent(seed=seed * 1000 + idx))
            continue

        if population == "mixed":
            templates: list[Callable[[], Agent]] = [
                lambda: AggressiveDiscountAgent(),
                lambda: PremiumAgent(),
                lambda: CopycatAgent(),
                lambda: RandomAgent(seed=seed * 1000 + random_counter),
            ]
            agent = templates[(idx - 1) % len(templates)]()
            if isinstance(agent, RandomAgent):
                random_counter += 1
            peers.append(agent)
        elif population == "all_aggressive":
            peers.append(AggressiveDiscountAgent())
        elif population == "all_random":
            peers.append(RandomAgent(seed=seed * 1000 + idx))
        elif population == "copycat_heavy":
            peers.append(CopycatAgent() if idx % 3 != 0 else AggressiveDiscountAgent())
        elif population == "premium_heavy":
            peers.append(PremiumAgent() if idx % 3 != 0 else CopycatAgent())
        else:
            raise ValueError(f"Unknown peer population: {population}")

    return peers


def run_episode(
    env: PricingGameEnv,
    agent_x: Agent,
    peer_agents: list[Agent],
    num_rounds: int,
) -> dict[str, float]:
    state = env.reset(seed=env.seed)
    agent_x_id = env.agent_x_id

    profits: list[float] = []
    prices: list[float] = []
    shares: list[float] = []
    wins = 0

    start_time = time.perf_counter()
    for _ in range(num_rounds):
        actions: list[float] = []
        for idx in range(env.num_agents):
            if idx == agent_x_id:
                action = agent_x.act(state, idx)
            else:
                action = peer_agents[idx].act(state, idx)
            actions.append(action)

        state, rewards, _, info = env.step(actions)
        profits.append(float(rewards[agent_x_id]))
        prices.append(float(info["prices"][agent_x_id]))
        shares.append(float(info["market_shares"][agent_x_id]))
        if int(info["winner_id"]) == agent_x_id:
            wins += 1

    runtime_seconds = time.perf_counter() - start_time
    total_profit = float(sum(profits))
    avg_profit = total_profit / max(1, num_rounds)

    return {
        "total_profit": total_profit,
        "avg_profit": avg_profit,
        "win_rate": wins / max(1, num_rounds),
        "avg_price": float(np.mean(prices)) if prices else 0.0,
        "price_volatility": float(np.std(prices)) if prices else 0.0,
        "market_share": float(np.mean(shares)) if shares else 0.0,
        "runtime_seconds": runtime_seconds,
    }


def make_agent_x(policy: str, env: PricingGameEnv, peers: list[Agent], seed: int) -> Agent:
    if policy == "RuleBasedAgentX":
        return RuleBasedAgentX()
    if policy == "HierarchicalAgentX":
        return HierarchicalAgentX()
    if policy == "GRPOStyleAgentX":
        return GRPOStyleAgentX(env_ref=env, peer_agents=peers, seed=seed + 10_000)
    raise ValueError(f"Unknown policy: {policy}")


def write_rows(output: str, fieldnames: list[str], rows: list[dict]) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_baselines(
    num_rounds: int,
    num_seeds: int,
    num_agents: int,
    output: str,
    plot: bool,
) -> None:
    rows: list[dict] = []
    policies = ["RuleBasedAgentX", "HierarchicalAgentX", "GRPOStyleAgentX"]

    for seed in range(num_seeds):
        for policy in policies:
            env = PricingGameEnv(num_agents=num_agents, seed=seed)
            peers = create_peer_agents(num_agents=num_agents, seed=seed)
            agent_x = make_agent_x(policy, env, peers, seed)
            metrics = run_episode(env, agent_x, peers, num_rounds)
            rows.append({"seed": seed, "policy": policy, **metrics})

    fieldnames = [
        "seed",
        "policy",
        "total_profit",
        "avg_profit",
        "win_rate",
        "avg_price",
        "price_volatility",
        "market_share",
        "runtime_seconds",
    ]
    write_rows(output, fieldnames, rows)

    if plot:
        plot_baseline_comparison(output, "results/plots/baseline_comparison.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Agent X baseline pricing-game experiments.")
    parser.add_argument("--num_rounds", type=int, default=200)
    parser.add_argument("--num_seeds", type=int, default=20)
    parser.add_argument("--output", type=str, default="results/baselines.csv")
    parser.add_argument("--num_agents", type=int, default=5)
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_baselines(
        num_rounds=args.num_rounds,
        num_seeds=args.num_seeds,
        num_agents=args.num_agents,
        output=args.output,
        plot=args.plot,
    )


if __name__ == "__main__":
    main()
