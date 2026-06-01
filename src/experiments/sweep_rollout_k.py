from __future__ import annotations

import argparse

from src.agents.agent_x_grpo import GRPOStyleAgentX
from src.envs.pricing_game import PricingGameEnv
from src.experiments.run_baselines import create_peer_agents, run_episode, write_rows
from src.utils.plotting import plot_k_sweep


def run_k_sweep(
    ks: list[int],
    num_rounds: int,
    num_seeds: int,
    num_agents: int,
    output: str,
    plot: bool,
) -> None:
    rows: list[dict] = []

    for seed in range(num_seeds):
        for k in ks:
            env = PricingGameEnv(num_agents=num_agents, seed=seed)
            peers = create_peer_agents(num_agents=num_agents, seed=seed)
            agent_x = GRPOStyleAgentX(
                env_ref=env,
                peer_agents=peers,
                num_candidates=k,
                seed=seed + 10_000 + k,
            )
            metrics = run_episode(env, agent_x, peers, num_rounds)
            profit_per_second = metrics["total_profit"] / max(metrics["runtime_seconds"], 1e-8)
            rows.append(
                {
                    "seed": seed,
                    "k": k,
                    **metrics,
                    "profit_per_second": profit_per_second,
                }
            )

    fieldnames = [
        "seed",
        "k",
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
        "profit_per_second",
    ]
    write_rows(output, fieldnames, rows)

    if plot:
        plot_k_sweep(output, "results/plots/k_sweep_profit_vs_compute.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep GRPO-style rollout candidate count K.")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--num_rounds", type=int, default=200)
    parser.add_argument("--num_seeds", type=int, default=10)
    parser.add_argument("--num_agents", type=int, default=5)
    parser.add_argument("--output", type=str, default="results/sweep_k.csv")
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_k_sweep(
        ks=args.ks,
        num_rounds=args.num_rounds,
        num_seeds=args.num_seeds,
        num_agents=args.num_agents,
        output=args.output,
        plot=args.plot,
    )


if __name__ == "__main__":
    main()
