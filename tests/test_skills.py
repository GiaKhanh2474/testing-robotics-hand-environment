"""Headless checks that the scripted skills actually work in the physics simulation."""

import numpy as np
import pytest

from handsim.config import CATCH
from handsim.controller import Catch, FingerWave, Orient, Pick, Place, Status, Throw, launch_ball_at
from handsim.sim import HandSim

SEEDS = range(10)


def fresh_sim(seed):
    rng = np.random.default_rng(seed)
    sim = HandSim()
    sim.set_object("ball", [0.6, 0.6, 0.025])
    sim.set_object("can", [*rng.uniform(-0.1, 0.1, 2), 0.025])
    return sim, rng


def test_finger_wave_runs():
    sim, _ = fresh_sim(0)
    assert FingerWave(1.0).run(sim) is Status.SUCCESS


def test_pick_and_place_success_rate():
    ok = 0
    for seed in SEEDS:
        sim, rng = fresh_sim(seed)
        goal = rng.uniform(-0.15, 0.15, 2)
        if Pick("can").run(sim) is Status.SUCCESS and Place(goal, "can").run(sim) is Status.SUCCESS:
            ok += 1
    assert ok >= 9, f"pick+place succeeded {ok}/10"


@pytest.fixture
def palm_up_sim():
    def make(seed):
        sim, rng = fresh_sim(seed)
        sim.set_object("can", [-0.3, -0.3, 0.025])
        Orient(palm_up=True).run(sim)
        sim.set_wrist_target([0, 0, CATCH.catch_height])
        sim.step(40)
        return sim, rng
    return make


def test_catch_and_throw(palm_up_sim):
    caught = thrown = 0
    for seed in SEEDS:
        sim, rng = palm_up_sim(seed)
        launch_ball_at(sim, rng.uniform(-0.12, 0.12, 2), rng)
        if Catch().run(sim, timeout=5) is not Status.SUCCESS:
            continue
        caught += 1
        if Throw([rng.uniform(0.6, 1.0), rng.uniform(-0.2, 0.2)]).run(sim, timeout=8) is Status.SUCCESS:
            thrown += 1
    assert caught >= 9, f"caught {caught}/10"
    assert thrown >= 7, f"throws on target {thrown}/10"
