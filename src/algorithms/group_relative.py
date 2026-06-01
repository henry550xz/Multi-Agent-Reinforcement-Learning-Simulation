from __future__ import annotations

import math


def compute_group_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    """
    Compute group-relative normalized advantages:
    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
    """
    if not rewards:
        return []

    mean_reward = sum(rewards) / len(rewards)
    variance = sum((reward - mean_reward) ** 2 for reward in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std < eps:
        return [0.0 for _ in rewards]
    return [(reward - mean_reward) / (std + eps) for reward in rewards]


def select_best_candidate(candidates: list[float], rewards: list[float]) -> tuple[float, dict]:
    """
    Return the candidate with highest group-relative advantage plus debug info.
    """
    if not candidates:
        raise ValueError("candidates must not be empty")
    if len(candidates) != len(rewards):
        raise ValueError("candidates and rewards must have the same length")

    advantages = compute_group_advantages(rewards)
    best_index = int(max(range(len(candidates)), key=lambda idx: (advantages[idx], rewards[idx])))
    debug_info = {
        "rewards": list(rewards),
        "advantages": advantages,
        "best_index": best_index,
        "best_reward": rewards[best_index],
        "best_advantage": advantages[best_index],
    }
    return candidates[best_index], debug_info
