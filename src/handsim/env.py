"""Goal-conditioned Gymnasium environment for learning pick-and-place with RL.

Same structure as the well-known robotics benchmarks (Fetch / Shadow Hand), so SAC + HER works:
    observation  = Dict(observation, achieved_goal, desired_goal)
    action       = Box(-1, 1, (4,)): wrist dx, dy, dz (scaled) + grip
    reward       = compute_reward(achieved_goal, desired_goal, info), vectorized for HER
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import SIM
from .sim import HandSim

WORKSPACE_LO = np.array([-0.25, -0.25, 0.10])
WORKSPACE_HI = np.array([0.25, 0.25, 0.40])
CAN_HALF = 0.025
MAX_EPISODE_STEPS = 150   # 3 s of simulated time at 50 Hz: enough to reach, grasp, lift and carry


class HandPickPlaceEnv(gym.Env):
    """Never terminates on its own (like the Fetch benchmarks): create it with
    gym.make("HandPickPlace-v0") so the TimeLimit wrapper ends episodes after MAX_EPISODE_STEPS."""

    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, reward_type: str = "sparse", distance_threshold: float = 0.05,
                 max_step: float = 0.02, render_mode: str | None = None):
        if reward_type not in ("sparse", "dense"):
            raise ValueError("reward_type must be 'sparse' or 'dense'")
        self.reward_type = reward_type
        self.distance_threshold = distance_threshold
        self.max_step = max_step                # m the wrist may move per step (= 1 m/s at 50 Hz)
        self.render_mode = render_mode
        self.sim = HandSim(render=(render_mode == "human"))

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        obs = self._get_obs_dict(goal=np.zeros(3))
        self.observation_space = spaces.Dict({
            k: spaces.Box(-np.inf, np.inf, shape=v.shape, dtype=np.float32) for k, v in obs.items()
        })
        self.goal = np.zeros(3)

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        hand = np.array(SIM.hand_start) + rng.uniform(-0.03, 0.03, 3)
        self.sim.reset(hand_pos=hand)
        self.sim.set_object("ball", [0.6, 0.6, 0.025])          # park the ball out of the way
        can_xy = rng.uniform(-0.10, 0.10, 2)
        self.sim.set_object("can", [*can_xy, CAN_HALF])

        # Goal: half on the floor, half in the air (forces the agent to learn to lift)
        while True:
            goal_xy = rng.uniform(-0.15, 0.15, 2)
            if np.linalg.norm(goal_xy - can_xy) > 0.05:
                break
        lift = rng.uniform(0.0, 0.20) if rng.random() < 0.5 else 0.0
        self.goal = np.array([*goal_xy, CAN_HALF + lift])
        self.sim.set_goal_marker(self.goal)
        return self._get_obs_dict(self.goal), {"is_success": False}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        target = np.clip(self.sim.wrist_target() + a[:3] * self.max_step, WORKSPACE_LO, WORKSPACE_HI)
        self.sim.set_wrist_target(target)
        self.sim.set_grip((a[3] + 1.0) / 2.0)
        self.sim.step()

        obs = self._get_obs_dict(self.goal)
        success = self._is_success(obs["achieved_goal"], self.goal)
        info = {"is_success": bool(success)}
        reward = float(self.compute_reward(obs["achieved_goal"], self.goal, info))
        # Like the Fetch benchmarks: never terminate early, the TimeLimit wrapper truncates.
        return obs, reward, False, False, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Works on single goals AND batches (HER relabels thousands of goals at once)."""
        d = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        if self.reward_type == "sparse":
            return np.where(d > self.distance_threshold, -1.0, 0.0).astype(np.float32)
        return -d.astype(np.float32)

    def close(self):
        self.sim.close()

    # -------------------------------------------------------------- helpers
    def _is_success(self, achieved, desired) -> bool:
        return float(np.linalg.norm(achieved - desired)) < self.distance_threshold

    def _get_obs_dict(self, goal):
        s = self.sim
        palm, can = s.palm_pos(), s.obj_pos("can")
        observation = np.concatenate([
            palm,                 # 3  hand position
            s.palm_vel(),         # 3  hand velocity
            s.finger_qpos(),      # 6  finger joint angles
            can,                  # 3  object position
            s.obj_quat("can"),    # 4  object orientation
            s.obj_vel("can"),     # 3  object velocity
            can - palm,           # 3  object relative to hand (makes learning much easier)
            s.wrist_target() - palm,  # 3  commanded target vs real hand (shows when it pushes into something)
            s.palm_quat(),        # 4  hand orientation (contacts can tilt the softly welded hand)
        ]).astype(np.float32)
        return {
            "observation": observation,
            "achieved_goal": can.astype(np.float32),
            "desired_goal": np.asarray(goal, dtype=np.float32),
        }


def register_envs() -> None:
    """Register `HandPickPlace-v0` (sparse) and `HandPickPlaceDense-v0` with Gymnasium."""
    if "HandPickPlace-v0" not in gym.registry:
        gym.register("HandPickPlace-v0", entry_point=HandPickPlaceEnv, max_episode_steps=MAX_EPISODE_STEPS,
                     kwargs={"reward_type": "sparse"})
        gym.register("HandPickPlaceDense-v0", entry_point=HandPickPlaceEnv, max_episode_steps=MAX_EPISODE_STEPS,
                     kwargs={"reward_type": "dense"})
