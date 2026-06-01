# Multi-Agent Agent-X Optimization Toy Sandbox

## Motivation

This prototype studies a simple version of the Agent-X optimization problem: several peer agents are fixed, while one target agent is optimized for strategic reward.

## Toy Setup

The current environment is a pricing game where multiple sellers compete for market share.

## Implemented Baselines

1. Rule-based Agent X
2. Hierarchical intent-to-action Agent X
3. GRPO-style group-relative rollout Agent X

## What This Tests

Whether group-relative rollout selection helps one strategic agent adapt inside a fixed multi-agent population.

## Current Limitations

- No neural policy training yet.
- No actual Qwen/LoRA/GRPO fine-tuning yet.
- Peer agents are scripted, not learned.
- Environment is simplified.

## Next Directions

1. Replace rule-based action generation with a small local LLM.
2. Move from pricing game to negotiation/C2C-style hidden-information games.
3. Add persona-fidelity metrics for peer agents.
4. Implement actual LoRA-GRPO training once the toy scaffold is validated.
