# CLAUDE.md

This file guides Claude Code when it works in this repository.

## Project overview
Study project: a simulated 3-finger robot hand in MuJoCo that moves its fingers, picks, places, catches and throws, plus a goal-conditioned Gymnasium env for future RL training (SAC + HER). There's no real robot; everything runs in simulation on CPU.

## Commands
`uv` manages Python 3.12 and dependencies. Don't use the system Python (3.15 is unsupported by mujoco/torch).
- Install: `uv sync --extra train` (or `uv sync` for simulation only)
- Demo: `uv run python scripts/demo.py --skill all` (`--headless` for no window; skills: fingers, pick, place, catch, throw)
- Test: `uv run pytest` (single test: `uv run pytest tests/test_skills.py::test_catch_and_throw`)
- Train: `uv run python scripts/train.py --algo sac_her --steps 50000`
- Evaluate: `uv run python scripts/evaluate.py models/sac_her_seed0.zip --episodes 50`
- Security: `uv run pip-audit`

## Architecture
- `assets/hand_scene.xml`: the scene. The palm has a free joint welded to a mocap body (`wrist_target`), so skills move the hand by moving the mocap. Fingers f0 (60°), f1 thumb (180°), f2 (300°); the gap faces local +x.
- `src/handsim/sim.py` `HandSim`: the only file that talks to MuJoCo directly (step, wrist target/quat, grip, contacts, object state).
- `src/handsim/kinematics.py`: pure math (clamped P-control step, projectile release speed, landing prediction, quaternions).
- `src/handsim/controller.py`: skills as finite state machines (`Skill.step` returns RUNNING/SUCCESS/FAILED): FingerWave, Orient, Pick, Place, Catch, Throw.
- `src/handsim/env.py` `HandPickPlaceEnv`: Dict obs (32-D observation incl. wrist-target offset and palm quaternion, achieved_goal, desired_goal), 4-D action, vectorized `compute_reward` for HER. Registered as `HandPickPlace-v0` / `HandPickPlaceDense-v0` with 150-step episodes. The raw class never truncates; always create it with `gym.make`.
- `src/handsim/config.py`: all tunable constants.

## Conventions
- Keep tunable numbers in `config.py`, not inline.
- Keep MuJoCo access inside `sim.py`, keep math free of MuJoCo in `kinematics.py`.
- Every skill change must keep `uv run pytest` green (it checks success rates headless).

## Notes
- Only load SB3 models from `models/` (they are pickles). `evaluate.py` enforces this.
- `models/`, `logs/`, `.venv/` and `.claude/settings.local.json` are git-ignored.

## Tooling
- **graphify** skill: run `/graphify .` to build or query a knowledge graph of the codebase.
- **ECC** plugin (`ecc@ecc`): agents, skills and commands for the agent harness.
