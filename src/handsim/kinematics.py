"""Pure math helpers (no MuJoCo here, so they are easy to unit-test and reason about)."""

from __future__ import annotations

import math

import numpy as np

GRAVITY = 9.81


def clamped_step(pos: np.ndarray, goal: np.ndarray, gain: float, vmax: float, dt: float) -> np.ndarray:
    """Proportional control with a speed limit.

    step = k * (goal - pos) * dt, then the step length is capped at vmax * dt.
    Far from the goal -> full speed; near the goal -> slows down smoothly; never overshoots.
    """
    delta = gain * (goal - pos) * dt
    max_len = vmax * dt
    length = float(np.linalg.norm(delta))
    if length > max_len:
        delta *= max_len / length
    # Never step past the goal (matters when gain * dt > 1).
    if np.linalg.norm(delta) > np.linalg.norm(goal - pos):
        return goal.copy()
    return pos + delta


def release_speed(d: float, h: float, theta: float, g: float = GRAVITY) -> float | None:
    """Launch speed needed to travel horizontal distance d and height change h at launch angle theta.

    From projectile motion:  v = sqrt( g d^2 / (2 cos^2(theta) (d tan(theta) - h)) ).
    Returns None if the target is unreachable at this angle (denominator <= 0).
    """
    denom = 2.0 * math.cos(theta) ** 2 * (d * math.tan(theta) - h)
    if d <= 0 or denom <= 0:
        return None
    return math.sqrt(g * d * d / denom)


def predict_crossing(p0: np.ndarray, v0: np.ndarray, z: float, g: float = GRAVITY):
    """Where and when a ballistic point (pos p0, vel v0) comes DOWN through height z.

    Solves z0 + vz t - g t^2 / 2 = z and takes the later root (the falling branch).
    Returns (point, t) or None if it never reaches that height.
    """
    a, b, c = -0.5 * g, v0[2], p0[2] - z
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    t = (-b - math.sqrt(disc)) / (2 * a)  # a < 0, so this is the larger root
    if t < 0:
        return None
    point = np.array([p0[0] + v0[0] * t, p0[1] + v0[1] * t, z])
    return point, t


def launch_velocity(p0: np.ndarray, p1: np.ndarray, t: float, g: float = GRAVITY) -> np.ndarray:
    """Initial velocity that takes a ballistic point from p0 to p1 in exactly t seconds."""
    v = (p1 - p0) / t
    v[2] += 0.5 * g * t
    return v


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product, MuJoCo order (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle / 2)
    return np.array([math.cos(angle / 2), *(axis * s)])


def hand_quat(palm_up: bool, yaw: float = 0.0) -> np.ndarray:
    """Hand orientation: yaw about world z, optionally flipped palm-up (180 deg about x).

    Flipping about x keeps local +x (the finger gap) pointing along +x, so after the yaw
    the gap faces the direction `yaw`.
    """
    q = quat_axis_angle([0, 0, 1], yaw)
    if palm_up:
        q = quat_mul(q, quat_axis_angle([1, 0, 0], math.pi))
    return q


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation between unit quaternions (t in [0, 1])."""
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(dot)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)
