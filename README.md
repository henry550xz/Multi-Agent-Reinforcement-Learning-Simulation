# Multi-Agent Reinforcement-Learning Simulation

This repository is a lightweight research prototype for studying Agent X optimization inside a fixed multi-agent population. The current sandbox is a toy pricing game where several sellers compete for market share, most sellers are frozen scripted peer agents, and one target seller, Agent X, is optimized or evaluated under different policies.

The prototype compares three early baselines:

1. Rule-based Agent X
2. Hierarchical intent-to-action Agent X
3. GRPO-style group-relative rollout-selection Agent X

This is not full GRPO fine-tuning. There is no LLM training, no LoRA, no MAPPO/QMIX, no vLLM, no GPU dependency, and no external API usage. The goal is to test whether the core Agent X optimization idea is useful in a small, controlled setting before moving to heavier local model training.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Experiments

Run the baseline comparison:

```bash
python -m src.experiments.run_baselines --num_rounds 200 --num_seeds 20 --output results/baselines.csv
```

Save per-round baseline trajectories while running the comparison:

```bash
python -m src.experiments.run_baselines --num_rounds 200 --num_seeds 20 --output results/baselines.csv --save-trajectories
```

Trajectory CSVs are written to `results/trajectories/` with one file per policy and seed. For GRPO-style runs, the trajectory includes the chosen candidate and best group-relative advantage for each decision.

Run the rollout-candidate K sweep:

```bash
python -m src.experiments.sweep_rollout_k --ks 1 2 4 8 16 --num_rounds 200 --num_seeds 10 --output results/sweep_k.csv
```

Run the peer-population sensitivity sweep:

```bash
python -m src.experiments.sweep_peer_population --num_rounds 200 --num_seeds 10 --output results/sweep_population.csv
```

Summarize completed experiment CSVs:

```bash
python -m src.experiments.summarize_results
```

Plots are enabled by default and are written to `results/plots/`. Pass `--no-plot` to skip plot generation.

Experiment CSVs include core performance metrics plus diagnostic columns for Agent X profit margin, demand-capture efficiency, average profit rank, and regret to the best peer.

## Repository Structure

```text
src/envs/pricing_game.py              Toy multi-agent pricing environment
src/agents/base.py                    Agent interface
src/agents/scripted_agents.py         Frozen peer agents
src/agents/agent_x_rule.py            Rule-based Agent X baseline
src/agents/agent_x_hierarchical.py    Hierarchical intent baseline
src/agents/agent_x_grpo.py            GRPO-style rollout-selection shell
src/algorithms/group_relative.py      Group-relative advantage utilities
src/experiments/run_baselines.py      Baseline experiment CLI
src/experiments/sweep_rollout_k.py    Candidate-count sweep CLI
src/experiments/sweep_peer_population.py Peer-population sweep CLI
src/experiments/summarize_results.py  Printed mean/std result summaries
src/utils/plotting.py                 Matplotlib plotting helpers
notes/decision_memo.md                Short research memo
```

## Model Scope

The GRPO-style agent is a rollout-selection scaffold, not neural policy optimization. At each decision point it samples candidate prices, clones the live environment, evaluates short rollouts against frozen scripted peers, computes group-relative advantages, and chooses the best candidate. This keeps the experiment fast, deterministic under seed, and easy to inspect.

## Smoke Commands

For a quick local check:

```bash
python -m src.experiments.run_baselines --num_rounds 50 --num_seeds 3 --output results/baselines.csv
python -m src.experiments.sweep_rollout_k --ks 1 2 4 --num_rounds 50 --num_seeds 3 --output results/sweep_k.csv
python -m src.experiments.sweep_peer_population --num_rounds 50 --num_seeds 3 --output results/sweep_population.csv
```
