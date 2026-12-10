"""Scripted skills written as finite state machines (FSM).

Each skill has a `phase` and a `step(sim)` method called once per control step.
`step` sets the wrist target / finger commands and returns RUNNING, SUCCESS or FAILED.
Phases end on simple conditions: "arrived", "fingers touching", or a timer.
"""

from __future__ import annotations

import math
from enum import Enum, auto

import numpy as np

from .config import CATCH, FINGERS, MOTION, PICK, THROW
from .kinematics import clamped_step, hand_quat, launch_velocity, predict_crossing, release_speed, slerp
from .sim import HandSim

OBJ_HALF = {"can": 0.025, "ball": 0.025}   # half-height of each object
PALM_HALF = 0.008                           # palm half-thickness
UP = np.array([0.0, 0.0, 1.0])


class Status(Enum):
    RUNNING = auto()
    SUCCESS = auto()
    FAILED = auto()


def move(sim: HandSim, goal: np.ndarray, vmax: float = MOTION.vmax) -> bool:
    """Advance the wrist target one clamped P-control step toward `goal`. Returns True when arrived."""
    target = clamped_step(sim.wrist_target(), goal, MOTION.gain, vmax, sim.dt)
    sim.set_wrist_target(target)
    target_done = np.linalg.norm(target - goal) < 1e-4
    return target_done and np.linalg.norm(sim.palm_pos() - goal) < MOTION.reach_tol * 2


class Skill:
    """Base class: run() loops step() + physics until the skill finishes or times out."""

    name = "skill"

    def __init__(self):
        self.phase = None
        self.t0 = 0.0            # time the current phase started
        self.info: dict = {}

    def goto(self, sim: HandSim, phase) -> None:
        self.phase, self.t0 = phase, sim.time

    def elapsed(self, sim: HandSim) -> float:
        return sim.time - self.t0

    def step(self, sim: HandSim) -> Status:  # pragma: no cover - overridden
        raise NotImplementedError

    def run(self, sim: HandSim, timeout: float = 15.0) -> Status:
        end = sim.time + timeout
        while sim.time < end:
            status = self.step(sim)
            if status is not Status.RUNNING:
                return status
            sim.step()
        self.info["reason"] = "timeout"
        return Status.FAILED


# --------------------------------------------------------------------------- fingers
class FingerWave(Skill):
    """Move each finger in a phase-shifted sine wave, then open/close twice."""

    name = "fingers"

    def __init__(self, duration: float = 3.0):
        super().__init__()
        self.duration = duration

    def step(self, sim):
        if self.phase is None:
            self.goto(sim, "wave")
        t = self.elapsed(sim)
        if t < self.duration:
            targets = []
            for i in range(3):
                s = math.sin(2 * math.pi * 1.0 * t + i * 2 * math.pi / 3)  # 1 Hz, 120 deg apart
                targets += [0.45 + 0.75 * s, 0.6 + 0.5 * s]
            sim.set_fingers(targets)
            return Status.RUNNING
        if t < self.duration + 2.0:
            sim.set_grip(1.0 if int((t - self.duration) / 0.5) % 2 == 0 else 0.0)
            return Status.RUNNING
        sim.set_grip(0.0)
        return Status.SUCCESS


# --------------------------------------------------------------------------- orient
class Orient(Skill):
    """Rotate the hand smoothly (spherical interpolation of the wrist quaternion)."""

    name = "orient"

    def __init__(self, palm_up: bool, yaw: float = 0.0, duration: float = 0.8, grip: float | None = None):
        super().__init__()
        self.q_goal = hand_quat(palm_up, yaw)
        self.duration, self.grip = duration, grip

    def step(self, sim):
        if self.phase is None:
            self.q_start = sim.data.mocap_quat[sim._mocap].copy()
            self.goto(sim, "turn")
        if self.grip is not None:
            sim.set_grip(self.grip)
        a = min(1.0, self.elapsed(sim) / self.duration)
        sim.set_wrist_quat(slerp(self.q_start, self.q_goal, a))
        if a >= 1.0 and self.elapsed(sim) > self.duration + 0.3:  # 0.3 s to settle
            return Status.SUCCESS
        return Status.RUNNING


# --------------------------------------------------------------------------- pick
class Pick(Skill):
    """Palm-down grasp: APPROACH -> DESCEND -> GRASP -> LIFT, with retries if it slips."""

    name = "pick"

    def __init__(self, obj: str = "can"):
        super().__init__()
        self.obj = obj
        self.retries = 0
        self.offset = PICK.grasp_offset + (OBJ_HALF[obj] - 0.025)

    def _retry(self, sim):
        self.retries += 1
        self.info["retries"] = self.retries
        if self.retries > PICK.max_retries:
            self.info["reason"] = "too many retries"
            return Status.FAILED
        sim.set_grip(0.0)
        self.goto(sim, "APPROACH")
        return Status.RUNNING

    def step(self, sim):
        if self.phase is None:
            self.goto(sim, "APPROACH")
        p = sim.obj_pos(self.obj)

        if self.phase == "APPROACH":
            sim.set_grip(0.0)
            if move(sim, p + UP * (PICK.hover + self.offset)):
                self.goto(sim, "DESCEND")
        elif self.phase == "DESCEND":
            if move(sim, p + UP * self.offset, vmax=0.3):
                self.goto(sim, "GRASP")
        elif self.phase == "GRASP":
            sim.set_grip(1.0)
            if self.elapsed(sim) > PICK.grip_time:
                if sim.fingers_touching(self.obj) >= PICK.min_contacts:
                    self.lift_goal = sim.wrist_target() + UP * PICK.lift
                    self.z0 = p[2]
                    self.goto(sim, "LIFT")
                else:
                    return self._retry(sim)
        elif self.phase == "LIFT":
            if move(sim, self.lift_goal, vmax=0.3):
                if p[2] > self.z0 + 0.5 * PICK.lift:
                    return Status.SUCCESS
                return self._retry(sim)  # object slipped out
        return Status.RUNNING


# --------------------------------------------------------------------------- place
class Place(Skill):
    """Carry a held object: MOVE above target -> LOWER -> OPEN -> RETREAT."""

    name = "place"

    def __init__(self, target, obj: str = "can"):
        super().__init__()
        self.obj = obj
        self.target = np.array([target[0], target[1], OBJ_HALF[obj]])
        self.offset = PICK.grasp_offset + (OBJ_HALF[obj] - 0.025)

    def step(self, sim):
        if self.phase is None:
            self.goto(sim, "MOVE")
        if self.phase == "MOVE":
            sim.set_grip(1.0)
            if move(sim, self.target + UP * (PICK.hover + self.offset)):
                self.goto(sim, "LOWER")
        elif self.phase == "LOWER":
            if move(sim, self.target + UP * (self.offset + 0.003), vmax=0.2):
                self.goto(sim, "OPEN")
        elif self.phase == "OPEN":
            sim.set_grip(0.0)
            if self.elapsed(sim) > 0.3:
                self.goto(sim, "RETREAT")
        elif self.phase == "RETREAT":
            if move(sim, self.target + UP * (PICK.hover + self.offset)):
                pos = sim.obj_pos(self.obj)
                err = float(np.linalg.norm(pos[:2] - self.target[:2]))
                self.info["error_m"] = round(err, 6)
                released = sim.fingers_touching(self.obj) == 0
                on_floor = pos[2] < OBJ_HALF[self.obj] + 0.01
                if not (released and on_floor):
                    self.info["reason"] = "object still in the hand"
                    return Status.FAILED
                return Status.SUCCESS if err < 0.03 else Status.FAILED
        return Status.RUNNING


# --------------------------------------------------------------------------- catch
def launch_ball_at(sim: HandSim, land_xy, rng: np.random.Generator, start=None) -> None:
    """Throw the ball (by setting its velocity) so it falls through `land_xy` at catch height."""
    start = np.array(start if start is not None else [0.9, rng.uniform(-0.2, 0.2), 0.35])
    land = np.array([land_xy[0], land_xy[1], CATCH.catch_height + PALM_HALF + OBJ_HALF["ball"]])
    sim.set_object("ball", start, vel=launch_velocity(start, land, CATCH.flight_time))


class Catch(Skill):
    """Palm-up catch: TRACK (predict landing point, move under it) -> CUSHION (move down with the
    ball to soften the impact, like a human "giving" with the hand) -> HOLD (close fingers)."""

    name = "catch"

    def __init__(self):
        super().__init__()
        self.ball_z = CATCH.catch_height + PALM_HALF + OBJ_HALF["ball"]  # ball centre when resting on palm

    def step(self, sim):
        if self.phase is None:
            self.goto(sim, "TRACK")
        p, v = sim.obj_pos("ball"), sim.obj_vel("ball")
        cup = sim.palm_pos() + UP * (PALM_HALF + OBJ_HALF["ball"])

        if self.phase == "TRACK":
            sim.set_grip(0.0, prox_open=FINGERS.wide_prox)
            pred = predict_crossing(p, v, self.ball_z)
            if pred is not None:
                self.info["predicted"] = np.round(pred[0], 3).tolist()
                self.catch_xy = pred[0][:2]
                move(sim, np.array([*self.catch_xy, CATCH.catch_height]), vmax=MOTION.vmax_fast)
            if v[2] < 0 and p[2] - cup[2] < CATCH.close_dist:
                xy = getattr(self, "catch_xy", sim.palm_pos()[:2])
                self.cushion_goal = np.array([*xy, CATCH.catch_height - CATCH.cushion])
                self.goto(sim, "CUSHION")
            elif p[2] < 0.06:
                self.info["reason"] = "ball hit the floor"
                return Status.FAILED
        elif self.phase == "CUSHION":
            move(sim, self.cushion_goal, vmax=CATCH.cushion_speed)
            # Keep the fingers wide until the ball lands in the palm (or 0.2 s have passed: by then
            # the ball has arrived and closing is what keeps it from bouncing out), then wrap them.
            closing = sim.palm_touching("ball") or self.elapsed(sim) > 0.2
            sim.set_grip(0.8 if closing else 0.0, prox_open=FINGERS.wide_prox)
            if closing and self.elapsed(sim) > 0.25:
                if np.linalg.norm(p - cup) > 0.07:  # fail fast with a clear reason
                    self.info["reason"] = "ball bounced away during the cushion"
                    return Status.FAILED
                self.goto(sim, "HOLD")
        elif self.phase == "HOLD":
            sim.set_grip(0.8)
            if self.elapsed(sim) > CATCH.hold_time:
                held = np.linalg.norm(p - cup) < 0.07
                if not held:
                    self.info["reason"] = "ball fell out"
                return Status.SUCCESS if held else Status.FAILED
        return Status.RUNNING


# --------------------------------------------------------------------------- throw
class Throw(Skill):
    """Underhand toss from a palm-up hand holding the ball.

    AIM (turn the finger gap toward the target) -> WINDUP (step back) -> ACCEL (speed up along
    the launch direction) -> RELEASE when the ball reaches the speed from the projectile formula
    -> FLIGHT (wait for landing and measure the error).
    """

    name = "throw"

    def __init__(self, target):
        super().__init__()
        self.target = np.array([target[0], target[1], OBJ_HALF["ball"]])
        self.theta = math.radians(THROW.launch_angle_deg)

    def step(self, sim):
        if self.phase is None:
            to = self.target[:2] - sim.palm_pos()[:2]
            if np.linalg.norm(to) < 0.05:
                self.info["reason"] = "target is too close to the hand to throw"
                return Status.FAILED
            self.u_h = np.array([*(to / np.linalg.norm(to)), 0.0])          # horizontal direction
            self.u = math.cos(self.theta) * self.u_h + math.sin(self.theta) * UP  # launch direction
            self.orient = Orient(palm_up=True, yaw=math.atan2(to[1], to[0]), duration=0.6, grip=0.8)
            self.goto(sim, "AIM")
        p, v = sim.obj_pos("ball"), sim.obj_vel("ball")

        if self.phase == "AIM":
            if self.orient.step(sim) is Status.SUCCESS:
                self.windup = sim.wrist_target() - self.u_h * 0.12 + UP * (CATCH.catch_height - sim.wrist_target()[2])
                self.goto(sim, "WINDUP")
        elif self.phase == "WINDUP":
            sim.set_grip(0.8)
            if move(sim, self.windup, vmax=0.4):
                self.speed = 0.0
                self.goto(sim, "ACCEL")
        elif self.phase == "ACCEL":
            # Side fingers spread wide (open the gap). The thumb stays straight behind the ball:
            # the forward acceleration presses the ball against it, and a straight thumb does
            # not hang over the ball, so the ball can fly out freely at release.
            w = FINGERS.wide_prox
            sim.set_fingers([w, 0.0, -0.1, 0.0, w, 0.0])
            self.speed += THROW.accel * sim.dt
            sim.set_wrist_target(sim.wrist_target() + self.u * self.speed * sim.dt)
            d = float(np.linalg.norm(self.target[:2] - p[:2]))
            need = release_speed(d, self.target[2] - p[2], self.theta)
            # Release one control step early: the ball keeps speeding up for ~1 step while the hand brakes.
            lead = THROW.accel * sim.dt * THROW.lead_steps
            if need is not None and float(v @ self.u) >= need - lead:
                self.info["release_speed"] = round(need, 3)
                sim.set_wrist_target(sim.palm_pos())  # hand stops, ball keeps flying
                sim.set_grip(0.0, prox_open=FINGERS.wide_prox)
                self.goto(sim, "FLIGHT")
            elif self.elapsed(sim) > THROW.max_accel_time:
                self.info["reason"] = "release speed never reached"
                return Status.FAILED
        elif self.phase == "FLIGHT":
            sim.set_grip(0.0, prox_open=FINGERS.wide_prox)
            if p[2] < OBJ_HALF["ball"] + 0.01 or self.elapsed(sim) > 3.0:
                err = float(np.linalg.norm(p[:2] - self.target[:2]))
                self.info["landing_error_m"] = round(err, 3)
                return Status.SUCCESS if err < THROW.land_tol else Status.FAILED
        return Status.RUNNING
