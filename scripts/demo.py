"""Watch the scripted skills in the MuJoCo viewer (or run them headless).

    uv run python scripts/demo.py --skill all
    uv run python scripts/demo.py --skill throw --seed 3
    uv run python scripts/demo.py --skill pick --headless
"""

from __future__ import annotations

import argparse

import numpy as np

from handsim.config import CATCH, PICK
from handsim.controller import (Catch, FingerWave, Orient, Pick, Place, Status, Throw,
                                launch_ball_at, move)
from handsim.sim import HandSim

SKILLS = ("fingers", "pick", "place", "throw", "catch", "all")


def wait(sim: HandSim, seconds: float) -> None:
    sim.step(int(seconds / sim.dt))


def go_to(sim: HandSim, pos, timeout: float = 3.0) -> None:
    end = sim.time + timeout
    while sim.time < end and not move(sim, np.asarray(pos, float)):
        sim.step()


def report(name: str, status: Status, info: dict) -> bool:
    print(f"  {name:<8} {status.name:<8} {info}")
    return status is Status.SUCCESS


def demo_fingers(sim, rng):
    return report("fingers", FingerWave(3.0).run(sim), {})


def demo_pick(sim, rng):
    sim.set_object("can", [*rng.uniform(-0.1, 0.1, 2), 0.025])
    skill = Pick("can")
    return report("pick", skill.run(sim), skill.info)


def demo_place(sim, rng):
    goal = [*rng.uniform(-0.15, 0.15, 2), 0.025]
    sim.set_goal_marker(goal)
    if not demo_pick(sim, rng):
        return False
    skill = Place(goal[:2], "can")
    return report("place", skill.run(sim), skill.info)


def prepare_palm_up(sim):
    """Lift the hand clear, then turn it palm-up at catching height."""
    go_to(sim, sim.wrist_target() + [0, 0, PICK.hover])
    go_to(sim, [0.0, 0.0, CATCH.catch_height + 0.1])
    Orient(palm_up=True).run(sim)
    go_to(sim, [0.0, 0.0, CATCH.catch_height])


def demo_catch(sim, rng):
    prepare_palm_up(sim)
    launch_ball_at(sim, rng.uniform(-0.1, 0.1, 2), rng)
    skill = Catch()
    return report("catch", skill.run(sim, timeout=5), skill.info)


def demo_throw(sim, rng):
    target = [rng.uniform(0.6, 0.95), rng.uniform(-0.2, 0.2), 0.0]
    sim.set_throw_target(target)
    # Catch first so the ball is in the hand, then throw it at the target.
    if not demo_catch(sim, rng):
        return False
    skill = Throw(target[:2])
    return report("throw", skill.run(sim, timeout=8), skill.info)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skill", choices=SKILLS, default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="no viewer window")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    ok = False
    sim = HandSim(render=not args.headless)
    try:
        wait(sim, 0.5)
        if args.skill == "all":
            ok = all([demo_fingers(sim, rng), demo_place(sim, rng), demo_throw(sim, rng)])  # throw includes catch
        else:
            ok = {"fingers": demo_fingers, "pick": demo_pick, "place": demo_place,
                  "catch": demo_catch, "throw": demo_throw}[args.skill](sim, rng)
        if sim.viewer is not None:
            print("Done - close the viewer window to exit.")
            while sim.viewer.is_running():
                sim.step()
    except SystemExit:
        pass  # viewer closed by the user
    finally:
        sim.close()
    raise SystemExit(0 if ok else 1)  # non-zero exit when a skill failed (useful in scripts/CI)


if __name__ == "__main__":
    main()
