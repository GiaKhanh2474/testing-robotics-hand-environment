"""Measure the success rate of a trained model (or of a random policy as a baseline).

    uv run python scripts/evaluate.py models/sac_her_seed0.zip --episodes 50
    uv run python scripts/evaluate.py models/sac_her_seed0.zip --render
    uv run python scripts/evaluate.py random --episodes 50

SECURITY: Stable-Baselines3 .zip files contain Python pickles, which can run code when loaded.
This script therefore only loads files inside this project's models/ folder - files you trained.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

from handsim.env import register_envs

MODELS = (Path(__file__).resolve().parents[1] / "models").resolve()


def safe_model_path(raw: str) -> Path:
    path = Path(raw).resolve()
    if not path.is_relative_to(MODELS):
        raise SystemExit(f"refusing to load {path}: only files inside {MODELS} are allowed")
    if path.suffix != ".zip" or not path.is_file():
        raise SystemExit(f"{path} is not an existing .zip model file")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="path to a model in models/, or 'random'")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 10_000:
        parser.error("--episodes must be between 1 and 10,000")

    register_envs()
    model, path = None, None
    env_id = "HandPickPlace-v0"
    if args.model != "random":
        path = safe_model_path(args.model)
        if path.name.startswith("ppo"):
            env_id = "HandPickPlaceDense-v0"

    env = gym.make(env_id, render_mode="human" if args.render else None)
    if path is not None:
        from stable_baselines3 import PPO, SAC
        cls = PPO if path.name.startswith("ppo") else SAC
        model = cls.load(path, env=env)  # HER models need the env to rebuild their replay buffer
    successes = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            action = env.action_space.sample() if model is None else model.predict(obs, deterministic=True)[0]
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        successes.append(info["is_success"])
    env.close()
    print(f"success rate: {np.mean(successes):.1%} over {args.episodes} episodes")


if __name__ == "__main__":
    main()
