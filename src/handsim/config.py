"""All tunable constants in one place, so experiments only touch this file."""

from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "assets"
SCENE_XML = ASSETS / "hand_scene.xml"


@dataclass(frozen=True)
class SimConfig:
    n_substeps: int = 10            # physics steps per control step (0.002 s * 10 = 50 Hz control)
    hand_start: tuple = (0.0, 0.0, 0.30)


@dataclass(frozen=True)
class FingerConfig:
    # Joint targets for (proximal, distal) at grip = 0 (open) and grip = 1 (closed)
    open_prox: float = -0.30
    open_dist: float = 0.0
    closed_prox: float = 1.20
    closed_dist: float = 0.40
    wide_prox: float = -0.80        # extra-wide spread used for catching / releasing a throw


@dataclass(frozen=True)
class MotionConfig:
    gain: float = 6.0               # proportional gain k in  step = k * (goal - pos) * dt
    vmax: float = 0.6               # m/s, normal wrist speed limit
    vmax_fast: float = 2.0          # m/s, used when racing to catch a ball
    reach_tol: float = 0.008        # m, "arrived" threshold


@dataclass(frozen=True)
class PickConfig:
    hover: float = 0.10             # m above the object before descending
    grasp_offset: float = 0.095     # palm height above object centre when grasping (palm-down)
    lift: float = 0.15              # m to lift
    grip_time: float = 0.40         # s to let the fingers close
    max_retries: int = 3
    min_contacts: int = 2           # fingers touching the object to call it a grasp


@dataclass(frozen=True)
class ThrowConfig:
    launch_angle_deg: float = 60.0  # steep underhand toss, the ball leaves through the finger gap
    accel: float = 9.0              # m/s^2 ramp of the wrist speed
    max_accel_time: float = 0.8     # s, abort if the release speed is never reached
    lead_steps: float = 1.0         # release this many control steps early to cancel the braking lag
    land_tol: float = 0.20          # m, success radius around the target


@dataclass(frozen=True)
class CatchConfig:
    catch_height: float = 0.25      # palm height when catching (palm-up)
    flight_time: float = 0.75       # s, flight time used to generate the ball launch
    close_dist: float = 0.10        # m above the palm where the cushion move starts
    cushion: float = 0.08           # m the hand moves down while absorbing the ball
    cushion_speed: float = 1.5      # m/s of that downward move
    hold_time: float = 1.0          # s the ball must stay in the hand to count as a catch


SIM = SimConfig()
FINGERS = FingerConfig()
MOTION = MotionConfig()
PICK = PickConfig()
THROW = ThrowConfig()
CATCH = CatchConfig()
