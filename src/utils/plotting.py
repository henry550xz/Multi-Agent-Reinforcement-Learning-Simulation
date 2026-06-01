from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "marl_sim_matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def _save(fig: plt.Figure, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_baseline_comparison(csv_path: str, output_path: str) -> None:
    df = pd.read_csv(csv_path)
    summary = df.groupby("policy", as_index=False).agg(
        avg_profit=("avg_profit", "mean"),
        win_rate=("win_rate", "mean"),
        runtime_seconds=("runtime_seconds", "mean"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].bar(summary["policy"], summary["avg_profit"], color="#4C78A8")
    axes[0].set_ylabel("Average Agent X profit")
    axes[0].set_title("Reward")

    axes[1].bar(summary["policy"], summary["win_rate"], color="#59A14F")
    axes[1].set_ylabel("Win rate")
    axes[1].set_title("Wins")

    axes[2].bar(summary["policy"], summary["runtime_seconds"], color="#F28E2B")
    axes[2].set_ylabel("Runtime seconds")
    axes[2].set_title("Compute")

    for ax in axes:
        ax.set_xlabel("Policy")
        ax.tick_params(axis="x", rotation=25)

    _save(fig, output_path)


def plot_k_sweep(csv_path: str, output_path: str) -> None:
    df = pd.read_csv(csv_path)
    summary = df.groupby("k", as_index=False).agg(
        avg_profit=("avg_profit", "mean"),
        runtime_seconds=("runtime_seconds", "mean"),
        profit_per_second=("profit_per_second", "mean"),
    )

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(summary["k"], summary["avg_profit"], marker="o", color="#4C78A8", label="Avg profit")
    ax1.set_xlabel("Candidate count K")
    ax1.set_ylabel("Average Agent X profit", color="#4C78A8")
    ax1.tick_params(axis="y", labelcolor="#4C78A8")

    ax2 = ax1.twinx()
    ax2.plot(
        summary["k"],
        summary["runtime_seconds"],
        marker="s",
        color="#F28E2B",
        label="Runtime seconds",
    )
    ax2.set_ylabel("Runtime seconds", color="#F28E2B")
    ax2.tick_params(axis="y", labelcolor="#F28E2B")

    ax1.set_title("GRPO-style K sweep: reward vs compute")
    ax1.grid(True, alpha=0.25)
    _save(fig, output_path)


def plot_peer_population(csv_path: str, output_path: str) -> None:
    df = pd.read_csv(csv_path)
    summary = df.groupby("population", as_index=False).agg(
        avg_profit=("avg_profit", "mean"),
        win_rate=("win_rate", "mean"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(summary["population"], summary["avg_profit"], color="#4C78A8")
    axes[0].set_ylabel("Average Agent X profit")
    axes[0].set_xlabel("Peer population")
    axes[0].set_title("Reward sensitivity")

    axes[1].bar(summary["population"], summary["win_rate"], color="#59A14F")
    axes[1].set_ylabel("Win rate")
    axes[1].set_xlabel("Peer population")
    axes[1].set_title("Win-rate sensitivity")

    for ax in axes:
        ax.tick_params(axis="x", rotation=25)

    _save(fig, output_path)
