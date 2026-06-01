from __future__ import annotations

import argparse

from src.agents.agent_x_grpo import GRPOStyleAgentX
from src.envs.pricing_game import PricingGameEnv
from src.experiments.run_baselines import create_peer_agents, run_episode, write_rows
from src.utils.plotting import plot_peer_population


def run_peer_population_sweep(
    num_rounds: int,
    num_seeds: int,
    num_agents: int,
    output: str,
    plot: bool,
) -> None:
    populations = ["mixed", "all_aggressive", "all_random", "copycat_heavy", "premium_heavy"]
    rows: list[dict] = []

    for seed in range(num_seeds):
        for population in populations:
            env = PricingGameEnv(num_agents=num_agents, seed=seed)
            peers = create_peer_agents(
                num_agents=num_agents,
                seed=seed,
                population=population,
            )
            agent_x = GRPOStyleAgentX(env_ref=env, peer_agents=peers, seed=seed + 10_000)
            metrics = run_episode(env, agent_x, peers, num_rounds)
            rows.append({"seed": seed, "population": population, **metrics})

    fieldnames = [
        "seed",
        "population",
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
        plot_peer_population(output, "results/plots/peer_population_sensitivity.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep frozen peer-agent population mixes.")
    parser.add_argument("--num_rounds", type=int, default=200)
    parser.add_argument("--num_seeds", type=int, default=10)
    parser.add_argument("--num_agents", type=int, default=5)
    parser.add_argument("--output", type=str, default="results/sweep_population.csv")
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_peer_population_sweep(
        num_rounds=args.num_rounds,
        num_seeds=args.num_seeds,
        num_agents=args.num_agents,
        output=args.output,
        plot=args.plot,
    )


if __name__ == "__main__":
    main()
