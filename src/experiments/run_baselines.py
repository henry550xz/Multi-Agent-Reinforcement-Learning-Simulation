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
    trajectory_output: str | None = None,
) -> dict[str, float]:
    state = env.reset(seed=env.seed)
    agent_x_id = env.agent_x_id

    profits: list[float] = []
    prices: list[float] = []
    shares: list[float] = []
    profit_ranks: list[float] = []
    peer_regrets: list[float] = []
    trajectory_rows: list[dict] = []
    wins = 0

    start_time = time.perf_counter()
    for round_idx in range(num_rounds):
        competitor_avg_price = float(state.get("competitor_avg_price", 0.0))
        actions: list[float] = []
        for idx in range(env.num_agents):
            if idx == agent_x_id:
                action = agent_x.act(state, idx)
            else:
                action = peer_agents[idx].act(state, idx)
            actions.append(action)

        state, rewards, _, info = env.step(actions)
        agent_x_profit = float(rewards[agent_x_id])
        agent_x_price = float(info["prices"][agent_x_id])
        agent_x_share = float(info["market_shares"][agent_x_id])
        agent_x_rank = 1 + sum(1 for reward in rewards if reward > agent_x_profit)
        peer_profits = [float(reward) for idx, reward in enumerate(rewards) if idx != agent_x_id]
        best_peer_profit = max(peer_profits) if peer_profits else agent_x_profit

        profits.append(agent_x_profit)
        prices.append(agent_x_price)
        shares.append(agent_x_share)
        profit_ranks.append(float(agent_x_rank))
        peer_regrets.append(float(best_peer_profit - agent_x_profit))
        if int(info["winner_id"]) == agent_x_id:
            wins += 1

        if trajectory_output is not None:
            debug = getattr(agent_x, "last_debug", {}) or {}
            trajectory_rows.append(
                {
                    "round": round_idx + 1,
                    "agent_x_price": agent_x_price,
                    "agent_x_profit": agent_x_profit,
                    "agent_x_market_share": agent_x_share,
                    "competitor_avg_price": competitor_avg_price,
                    "winner_id": int(info["winner_id"]),
                    "agent_x_profit_rank": agent_x_rank,
                    "chosen_candidate": debug.get("chosen_candidate", ""),
                    "best_advantage": debug.get("best_advantage", ""),
                }
            )

    runtime_seconds = time.perf_counter() - start_time
    total_profit = float(sum(profits))
    avg_profit = total_profit / max(1, num_rounds)
    avg_market_share = float(np.mean(shares)) if shares else 0.0

    if trajectory_output is not None:
        write_rows(
            trajectory_output,
            [
                "round",
                "agent_x_price",
                "agent_x_profit",
                "agent_x_market_share",
                "competitor_avg_price",
                "winner_id",
                "agent_x_profit_rank",
                "chosen_candidate",
                "best_advantage",
            ],
            trajectory_rows,
        )

    return {
        "total_profit": total_profit,
        "avg_profit": avg_profit,
        "win_rate": wins / max(1, num_rounds),
        "avg_price": float(np.mean(prices)) if prices else 0.0,
        "price_volatility": float(np.std(prices)) if prices else 0.0,
        "market_share": avg_market_share,
        "profit_margin_avg": float(np.mean([price - env.unit_cost for price in prices]))
        if prices
        else 0.0,
        "demand_capture_efficiency": avg_profit / max(avg_market_share, 1e-8),
        "relative_profit_rank": float(np.mean(profit_ranks)) if profit_ranks else 0.0,
        "regret_to_best_peer": float(np.mean(peer_regrets)) if peer_regrets else 0.0,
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
    save_trajectories: bool,
) -> None:
    rows: list[dict] = []
    policies = ["RuleBasedAgentX", "HierarchicalAgentX", "GRPOStyleAgentX"]

    for seed in range(num_seeds):
        for policy in policies:
            env = PricingGameEnv(num_agents=num_agents, seed=seed)
            peers = create_peer_agents(num_agents=num_agents, seed=seed)
            agent_x = make_agent_x(policy, env, peers, seed)
            trajectory_output = (
                f"results/trajectories/{policy}_seed{seed}.csv" if save_trajectories else None
            )
            metrics = run_episode(env, agent_x, peers, num_rounds, trajectory_output)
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
        "profit_margin_avg",
        "demand_capture_efficiency",
        "relative_profit_rank",
        "regret_to_best_peer",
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
    parser.add_argument("--save-trajectories", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_baselines(
        num_rounds=args.num_rounds,
        num_seeds=args.num_seeds,
        num_agents=args.num_agents,
        output=args.output,
        plot=args.plot,
        save_trajectories=args.save_trajectories,
    )


if __name__ == "__main__":
    main()
