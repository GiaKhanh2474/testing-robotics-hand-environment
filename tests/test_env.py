import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from handsim.env import MAX_EPISODE_STEPS, HandPickPlaceEnv, register_envs
from handsim.kinematics import clamped_step, predict_crossing, release_speed


def test_gymnasium_api():
    env = HandPickPlaceEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_registered_env_truncates_at_episode_limit():
    register_envs()
    env = gym.make("HandPickPlace-v0")
    env.reset(seed=0)
    steps, truncated = 0, False
    while not truncated:
        _, _, _, truncated, _ = env.step(env.action_space.sample())
        steps += 1
    assert steps == MAX_EPISODE_STEPS
    env.close()


def test_compute_reward_is_vectorized_for_her():
    env = HandPickPlaceEnv()
    achieved = np.zeros((5, 3))
    desired = np.array([[0, 0, 0], [0.01, 0, 0], [0.1, 0, 0], [0, 0.2, 0], [0, 0, 0.049]])
    r = env.compute_reward(achieved, desired, {})
    assert r.shape == (5,)
    assert list(r) == [0, 0, -1, -1, 0]
    assert not np.signbit(r[0])  # a success is +0.0, not -0.0
    env.close()


def test_clamped_step_respects_speed_limit_and_never_overshoots():
    pos, goal = np.zeros(3), np.array([1.0, 0, 0])
    nxt = clamped_step(pos, goal, gain=6, vmax=0.5, dt=0.02)
    assert np.isclose(np.linalg.norm(nxt - pos), 0.01)
    near = np.array([0.999, 0, 0])
    assert np.allclose(clamped_step(near, goal, gain=100, vmax=5, dt=0.02), goal)


def test_projectile_formulas_agree():
    # Launch with the computed speed, then check the predicted crossing lands on target.
    d, h, theta = 0.8, -0.3, np.radians(60)
    v = release_speed(d, h, theta)
    p0 = np.array([0.0, 0.0, 0.3])
    v0 = np.array([v * np.cos(theta), 0.0, v * np.sin(theta)])
    point, _ = predict_crossing(p0, v0, z=0.0)
    assert abs(point[0] - d) < 1e-6
    assert release_speed(0.5, 10.0, np.radians(30)) is None  # unreachable target
