"""Train an RL agent on HandPickPlace (requires: uv sync --extra train).

    uv run python scripts/train.py --algo sac_her --steps 50000      # smoke test (~10-20 min CPU)
    uv run python scripts/train.py --algo sac_her --steps 1000000    # real run (hours)
    uv run python scripts/train.py --algo ppo --steps 1000000        # simpler baseline, dense reward

Why SAC + HER: the task is goal-conditioned with a sparse reward (success or not). HER re-labels
failed episodes with the goal the agent actually reached, so even failures teach something.
SAC is off-policy (reuses every stored step) and handles continuous actions well.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym

from handsim.env import register_envs

ROOT = Path(__file__).resolve().parents[1]
MODELS, LOGS = ROOT / "models", ROOT / "logs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=("sac_her", "ppo"), default="sac_her")
    parser.add_argument("--steps", type=int, default=50_000, help="total environment steps (1k - 50M)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 1_000 <= args.steps <= 50_000_000:
        parser.error("--steps must be between 1,000 and 50,000,000")

    from stable_baselines3 import PPO, SAC, HerReplayBuffer
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env

    register_envs()
    MODELS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    name = f"{args.algo}_seed{args.seed}"

    if args.algo == "sac_her":
        env = gym.make("HandPickPlace-v0")
        model = SAC(
            "MultiInputPolicy", env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "future"},
            learning_rate=1e-3, buffer_size=1_000_000, batch_size=512, gamma=0.95, tau=0.05,
            learning_starts=1_000, policy_kwargs={"net_arch": [256, 256, 256]},
            seed=args.seed, verbose=1,
        )
    else:
        env = make_vec_env("HandPickPlaceDense-v0", n_envs=4, seed=args.seed)
        model = PPO("MultiInputPolicy", env, n_steps=1024, batch_size=256, learning_rate=3e-4,
                    gamma=0.98, seed=args.seed, verbose=1)

    checkpoints = CheckpointCallback(save_freq=max(args.steps // 10, 1_000), save_path=str(MODELS / "checkpoints"),
                                     name_prefix=name)
    model.learn(total_timesteps=args.steps, callback=checkpoints, progress_bar=False)
    out = MODELS / f"{name}.zip"
    model.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
