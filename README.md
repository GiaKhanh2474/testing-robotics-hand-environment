# Testing Robotics Hand Environment

A small **study project**: a simulated 3-finger robot hand in [MuJoCo](https://mujoco.org) that can
**move its fingers, pick up, place, throw and catch** objects — no real robot needed.
It also exposes a [Gymnasium](https://gymnasium.farama.org) environment so you can **train an RL model later**
(SAC + HER recommended).

## Setup (Windows / Linux; macOS needs `mjpython` for the viewer)

Requires [uv](https://docs.astral.sh/uv/). uv installs its own Python 3.12, so your system Python is untouched.

```bash
uv sync --extra train      # simulation + training libraries (CPU PyTorch) - recommended
# or: uv sync              # simulation only (smaller). Note: this REMOVES the training libraries
#                          # if you installed them before, because uv syncs the env exactly.
```

## Run

```bash
uv run python scripts/demo.py --skill all          # watch every skill in the 3D viewer
uv run python scripts/demo.py --skill throw        # fingers | pick | place | throw | catch | all
uv run python scripts/demo.py --skill pick --headless   # no window, prints result

uv run pytest                                      # tests
uv run pip-audit                                   # check dependencies for known vulnerabilities
```

## Train a model (future work)

```bash
uv run python scripts/train.py --algo sac_her --steps 50000     # quick smoke test
uv run python scripts/train.py --algo sac_her --steps 1000000   # real training (hours on CPU)
uv run python scripts/evaluate.py models/sac_her_seed0.zip --episodes 50
uv run python scripts/evaluate.py models/sac_her_seed0.zip --render
```

## Project layout

| Path | What it is |
|---|---|
| `assets/hand_scene.xml` | MuJoCo scene: floor, can (cylinder), ball, 3-finger hand on a mocap-driven wrist |
| `src/handsim/config.py` | All tunable constants in one place |
| `src/handsim/sim.py` | Thin wrapper around MuJoCo (step, wrist target, finger command, contacts) |
| `src/handsim/kinematics.py` | Math helpers: clamped P-control step, projectile release speed, landing prediction |
| `src/handsim/controller.py` | Scripted skills as finite state machines |
| `src/handsim/env.py` | `HandPickPlaceEnv` — goal-conditioned Gymnasium env for RL |
| `scripts/` | `demo.py`, `train.py`, `evaluate.py` |
| `tests/` | Env API checks and scripted-skill success tests |

## Concepts you will learn here

**1. Proportional control with a speed limit.** Every control step the wrist moves toward its goal by
`Δ = k·(goal − pos)·dt`, and if the step is longer than `v_max·dt` it is shortened to exactly that length
(the whole vector is scaled, so the direction stays the same). Far away → full speed; close → slows down;
never overshoots.

**2. Finite state machines (FSM).** Each skill is a list of phases, e.g. pick =
`APPROACH → DESCEND → GRASP → LIFT → DONE`. A phase ends when a condition is true
(`distance < ε`, fingers touching the object, or a timeout). If the can slips while lifting, the FSM retries.

**3. Projectile physics (throw).** To land at horizontal distance `d` and height difference `h` with launch angle θ:
`v = sqrt(g·d² / (2·cos²θ·(d·tanθ − h)))`. The hand accelerates the ball and opens its fingers when the
ball reaches that speed.

**4. Trajectory prediction (catch).** A flying ball follows `z(t) = z0 + vz·t − ½gt²`. Solving for the time it
reaches the hand's height gives the catch point; the hand moves there before the ball arrives.

**5. Reinforcement learning (future).** The env gives the agent an observation, it outputs an action
(`dx, dy, dz, grip`), and it gets a reward. The env is registered as `HandPickPlace-v0` (sparse reward) and `HandPickPlaceDense-v0`. We recommend:
- **SAC** (Soft Actor-Critic): off-policy, sample-efficient, stable for continuous actions.
- **HER** (Hindsight Experience Replay): when the agent fails to reach goal G but moved the can to X, HER
  also stores the episode as if X had been the goal → the agent learns from failures. Essential for sparse rewards.
- **PPO** is included as a simpler baseline (`--algo ppo`, dense reward).

## Licenses & safety

All dependencies are open source with permissive licenses: MuJoCo (Apache-2.0), Gymnasium (MIT),
Stable-Baselines3 (MIT), PyTorch (BSD-3), NumPy (BSD-3). This project is MIT licensed.

- Dependencies come only from PyPI / the official PyTorch index and are pinned in `uv.lock` with hashes.
- **Only load model files you trained yourself.** SB3 `.zip` files contain Python pickles, which can run code.
  `evaluate.py` refuses paths outside `models/` (symlinks are resolved first). Everything inside `models/`
  (including `models/checkpoints/`) is trusted, so never copy a downloaded `.zip` there.
- `models/`, `logs/`, `.venv/` are git-ignored.

## Design notes (why it is built this way)

- **Can instead of cube:** a square cube held by 3 fingers spaced 120° apart slides out through the gap between two fingers; a cylinder is stable in a 3-finger grip.
- **Finger torque limits** (`forcerange` in the XML) make all fingers squeeze with equal force, so no single finger pushes the object away.
- **`cone="elliptic"` + `impratio="10"`** is MuJoCo's recommended setting for grasping; without it, held objects slowly creep out of the hand.
- **Palm-up for catch and throw:** the ball rests in the palm; the finger gap faces the target and the thumb stays straight behind the ball so it can fly out freely.
- **Catch cushion:** the hand moves down with the ball on impact (like a human hand "giving"), which stops it from bouncing out.
- **Release one step early:** the ball keeps speeding up for about one control step while the hand brakes, so the throw releases one step before the formula's speed is reached.

## Measured results (scripted controller, headless)

| Skill | Success | Notes |
|---|---|---|
| Pick + place | 50 / 50 | worst placement error 0.01 mm (the test suite requires ≥ 9 / 10) |
| Catch | 50 / 50 | landing point predicted exactly from the ballistic formula (test requires ≥ 9 / 10) |
| Throw (random targets 0.6–1.0 m) | 46 / 50 | mean landing error 9 cm, worst 49 cm; a hit is < 20 cm (test requires ≥ 7 / 10). A good target for RL to improve |

Measured over seeds 0-49 with the scripted controller, headless. `demo.py` exits with code 1 when a skill fails.
