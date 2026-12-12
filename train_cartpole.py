"""Phase 0 gate: train PPO on CartPole on the GPU and check it solves the game.

Run:   uv run train_cartpole.py
Watch: uv run tensorboard --logdir runs
"""
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

assert torch.cuda.is_available(), "PyTorch can't see the GPU: check the CUDA build of torch"
print(f"GPU: {torch.cuda.get_device_name(0)}")

env = gym.make("CartPole-v1")
# Note: small MLP policies often train faster on CPU; GPU here proves the CUDA setup works.
model = PPO("MlpPolicy", env, device="cuda", verbose=1, tensorboard_log="runs/", seed=0)
model.learn(total_timesteps=100_000, tb_log_name="cartpole_ppo")
model.save("models/cartpole_ppo")

mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=20, deterministic=True)
print(f"Mean reward over 20 episodes: {mean_reward:.1f} +/- {std_reward:.1f} (max 500)")
# CartPole-v1 counts as solved at an average of 475.
assert mean_reward >= 475, "Not solved yet: try more timesteps"
print("GATE PASSED: CartPole solved on the GPU")
