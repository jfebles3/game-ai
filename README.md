# game-ai

Reinforcement learning agents that learn to beat video games, from CartPole up to Mario, Donkey Kong, a Souls boss and Getting Over It.

## Setup

Needs Python 3.13, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU.

```powershell
uv sync
```

## Phase 0: CartPole on the GPU

```powershell
uv run train_cartpole.py
uv run tensorboard --logdir runs
```

The script fails unless PyTorch sees the GPU and the agent averages at least 475 of 500.
