"""Thin wrapper around MuJoCo: load the scene, step it, read/write the things skills need."""

from __future__ import annotations

import time

import mujoco
import numpy as np

from .config import FINGERS, SCENE_XML, SIM

FINGER_NAMES = ("f0", "f1", "f2")
OBJECTS = ("can", "ball")


class HandSim:
    def __init__(self, render: bool = False, xml_path=SCENE_XML):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * SIM.n_substeps  # control period (s)

        m = self.model
        self._mocap = m.body("wrist_target").mocapid[0]
        self._palm = m.body("palm").id
        self._palm_qadr = m.jnt_qposadr[m.joint("palm_free").id]
        self._palm_vadr = m.jnt_dofadr[m.joint("palm_free").id]
        self._obj_qadr = {o: m.jnt_qposadr[m.joint(f"{o}_free").id] for o in OBJECTS}
        self._obj_vadr = {o: m.jnt_dofadr[m.joint(f"{o}_free").id] for o in OBJECTS}
        self._obj_geom = {o: m.geom(o).id for o in OBJECTS}
        self._finger_geoms = {
            i: {m.geom(f"{f}_prox").id, m.geom(f"{f}_dist").id} for i, f in enumerate(FINGER_NAMES)
        }
        self._palm_geom = m.geom("palm").id
        self._act = [m.actuator(f"{f}_{p}").id for f in FINGER_NAMES for p in ("prox", "dist")]
        self._goal_site = m.site("goal").id
        self._target_site = m.site("throw_target").id

        self.viewer = None
        if render:
            # imported lazily: headless runs (tests, training) never open a window
            from mujoco import viewer as mj_viewer

            self.viewer = mj_viewer.launch_passive(self.model, self.data)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, hand_pos=SIM.hand_start, hand_quat=(1, 0, 0, 0)) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.teleport_hand(np.asarray(hand_pos, float), np.asarray(hand_quat, float))
        self.set_grip(0.0)
        mujoco.mj_forward(self.model, self.data)

    def teleport_hand(self, pos: np.ndarray, quat: np.ndarray) -> None:
        """Place hand and mocap target together (no violent jump from the weld)."""
        self.data.mocap_pos[self._mocap] = pos
        self.data.mocap_quat[self._mocap] = quat
        a = self._palm_qadr
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = quat
        self.data.qvel[self._palm_vadr:self._palm_vadr + 6] = 0

    def set_object(self, name: str, pos, vel=(0, 0, 0), quat=(1, 0, 0, 0)) -> None:
        a, v = self._obj_qadr[name], self._obj_vadr[name]
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = quat
        self.data.qvel[v:v + 3] = vel
        self.data.qvel[v + 3:v + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def set_goal_marker(self, pos) -> None:
        self.model.site_pos[self._goal_site] = pos

    def set_throw_target(self, pos) -> None:
        self.model.site_pos[self._target_site] = pos

    # --------------------------------------------------------------- commands
    def set_wrist_target(self, pos) -> None:
        self.data.mocap_pos[self._mocap] = pos

    def set_wrist_quat(self, quat) -> None:
        self.data.mocap_quat[self._mocap] = quat

    def set_grip(self, grip: float, prox_open: float = FINGERS.open_prox) -> None:
        """grip 0 = open, 1 = closed; same command on all three fingers."""
        g = float(np.clip(grip, 0.0, 1.0))
        prox = prox_open + g * (FINGERS.closed_prox - prox_open)
        dist = FINGERS.open_dist + g * (FINGERS.closed_dist - FINGERS.open_dist)
        self.set_fingers([prox, dist] * 3)

    def set_fingers(self, targets) -> None:
        """Raw joint targets: [f0_prox, f0_dist, f1_prox, f1_dist, f2_prox, f2_dist]."""
        for act_id, q in zip(self._act, targets):
            lo, hi = self.model.actuator_ctrlrange[act_id]
            self.data.ctrl[act_id] = float(np.clip(q, lo, hi))

    def step(self, n: int = 1) -> None:
        """Advance n control steps (each = SIM.n_substeps physics steps)."""
        for _ in range(n):
            start = time.perf_counter()
            mujoco.mj_step(self.model, self.data, nstep=SIM.n_substeps)
            if self.viewer is not None:
                if not self.viewer.is_running():
                    raise SystemExit("viewer closed")
                self.viewer.sync()
                # Sleep so the viewer plays in real time.
                remaining = self.dt - (time.perf_counter() - start)
                if remaining > 0:
                    time.sleep(remaining)

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    # ---------------------------------------------------------------- queries
    @property
    def time(self) -> float:
        return float(self.data.time)

    def wrist_target(self) -> np.ndarray:
        return self.data.mocap_pos[self._mocap].copy()

    def palm_pos(self) -> np.ndarray:
        return self.data.xpos[self._palm].copy()

    def palm_quat(self) -> np.ndarray:
        return self.data.xquat[self._palm].copy()

    def palm_vel(self) -> np.ndarray:
        v = self._palm_vadr
        return self.data.qvel[v:v + 3].copy()

    def palm_normal(self) -> np.ndarray:
        """Unit vector from the palm toward the fingers (local -z in world frame)."""
        return -self.data.xmat[self._palm].reshape(3, 3)[:, 2].copy()

    def finger_qpos(self) -> np.ndarray:
        m = self.model
        return np.array([self.data.qpos[m.jnt_qposadr[m.joint(f"{f}_{p}").id]]
                         for f in FINGER_NAMES for p in ("prox", "dist")])

    def obj_pos(self, name: str) -> np.ndarray:
        a = self._obj_qadr[name]
        return self.data.qpos[a:a + 3].copy()

    def obj_quat(self, name: str) -> np.ndarray:
        a = self._obj_qadr[name]
        return self.data.qpos[a + 3:a + 7].copy()

    def obj_vel(self, name: str) -> np.ndarray:
        v = self._obj_vadr[name]
        return self.data.qvel[v:v + 3].copy()

    def fingers_touching(self, name: str) -> int:
        """How many distinct fingers are in contact with the object."""
        obj = self._obj_geom[name]
        touching = set()
        for c in self.data.contact[: self.data.ncon]:
            other = c.geom2 if c.geom1 == obj else c.geom1 if c.geom2 == obj else None
            if other is None:
                continue
            for i, geoms in self._finger_geoms.items():
                if other in geoms:
                    touching.add(i)
        return len(touching)

    def palm_touching(self, name: str) -> bool:
        obj = self._obj_geom[name]
        return any({c.geom1, c.geom2} == {obj, self._palm_geom} for c in self.data.contact[: self.data.ncon])
