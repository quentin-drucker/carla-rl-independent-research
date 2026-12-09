"""
control/merge_back.py

Return to the original lane after avoiding a hazard ("merge-back", Option A,
Quentin 2026-10-22). The learned policy decides only the avoidance (brake and
where to aim); once the hazard is confirmed clear BEHIND the car, the
classical controller takes over again:
  - hazard mode ends, so lane_follow_step releases the brake and resumes
    cruise (its HAZARD_BRAKE/STOP_HOLD -> RECOVER -> CRUISE path);
  - the lateral target returns from wherever the avoidance left it to the
    route center (0) along a smoothstep, no faster than return_rate_mps.
Same idea as test5's HazardClearRecoveryController (confirm clear, then a
smooth return), which instead also schedules its own fixed swerve.

Drive on (Quentin, 2026-10-22): a car that has STOPPED beside or before the
hazard drives on along its current swerve path once that path is clear of the
hazard by a margin (now and over the next couple of seconds, so a hazard
walking toward the path still blocks it). Hazard mode ends and the swerve
offset is held until the hazard is behind the car; then the return above. If
the path becomes blocked again while driving on, hazard mode comes back
(brake, policy in control): the hook for a second hazard on the swerve path,
which later may branch into a new swerve. While the car is still moving the
policy keeps control, so the rule never overrides an avoidance in progress.

Direct return (2026-10-22): a stopped car whose swerve path is blocked but
whose ORIGINAL lane path (from where it is back to the lane center) is clear
returns to the lane directly, from its actual position, instead of waiting.
The first, simplest case of choosing a new path when the current one is
blocked; the swerve path is preferred when both are clear.

After a contact (2026-10-23, Quentin's demo note): the car stops and holds;
no drive-on and no return. note_contact() freezes the lateral target and
keeps hazard mode on; the caller forces full braking.

Hazard-generic: "behind" means past the ego's rear bumper by the hazard's own
half-length plus a margin, and the path check uses the hazard's lateral
extent, so a parked car (half-length ~2.4 m) works the same way as a
pedestrian (radius 0.3 m).

Pure (no CARLA); offline-tested in tests/test_merge_back.py.
"""

from typing import Optional, Tuple

from carla_rl.geometry.oriented_clearance import yaw_deg_to_forward_xy
from carla_rl.geometry.pedestrian_contact import EGO_HALF_LENGTH_M, EGO_HALF_WIDTH_M

DEFAULT_CLEAR_MARGIN_M = 1.0
DRIVE_ON_SPEED_MPS = 0.5  # "stopped" for driving on (same threshold as protocol v4's stopped car)


def hazard_behind_ego(*, ego_x_m: float, ego_y_m: float, ego_yaw_deg: float, hazard_x_m: float, hazard_y_m: float,
                      hazard_half_length_m: float, margin_m: float = DEFAULT_CLEAR_MARGIN_M) -> bool:
    """True once the hazard's nearest point is more than margin_m behind the
    ego's rear bumper, measured along the ego's heading."""
    return _along_m(ego_x_m, ego_y_m, ego_yaw_deg, hazard_x_m, hazard_y_m) < -(
        EGO_HALF_LENGTH_M + hazard_half_length_m + margin_m)


def hazard_ahead_of_ego(*, ego_x_m: float, ego_y_m: float, ego_yaw_deg: float, hazard_x_m: float, hazard_y_m: float,
                        hazard_half_length_m: float) -> bool:
    """True while the hazard is (partly) in front of the ego's front bumper;
    False once it is beside or behind the car."""
    return _along_m(ego_x_m, ego_y_m, ego_yaw_deg, hazard_x_m, hazard_y_m) > EGO_HALF_LENGTH_M + hazard_half_length_m


def _along_m(ego_x_m, ego_y_m, ego_yaw_deg, hazard_x_m, hazard_y_m) -> float:
    fx, fy = yaw_deg_to_forward_xy(ego_yaw_deg)
    return (hazard_x_m - ego_x_m) * fx + (hazard_y_m - ego_y_m) * fy


NO_CONTACT_GAP_M = 0.3  # body edge to hazard edge: "not touching" when moving away or passing alongside


def path_clear_of_hazard(*, path_lo_m: float, path_hi_m: float, hazard_lateral_m: float,
                         hazard_lateral_speed_mps: float, hazard_radius_m: float, hazard_ahead: bool = True,
                         margin_m: float = DEFAULT_CLEAR_MARGIN_M, horizon_s: float = 2.0, step_s: float = 0.25) -> bool:
    """True if a hazard stays clear of the path from the ego's current lateral
    position (path_lo_m) to its aim (path_hi_m) (route-relative, +right), now and
    at constant lateral speed for horizon_s. Clear means more than margin_m (body
    edge to hazard edge) from the strip the ego's center sweeps, except where the
    car's motion cannot close the gap, which only needs NO_CONTACT_GAP_M
    (2026-10-26: a person standing beside the stopped car blocked every path and
    the car waited until the encounter timed out):
      - the hazard is on the side the car moves AWAY from;
      - the car holds its lateral position and the hazard is beside or behind it
        (hazard_ahead False): driving straight on keeps the side gap."""
    ego, aim = path_lo_m, path_hi_m
    direction = 0 if abs(aim - ego) < 0.3 else (1 if aim > ego else -1)
    lo, hi = min(ego, aim), max(ego, aim)
    reach = EGO_HALF_WIDTH_M + hazard_radius_m + margin_m
    touch = EGO_HALF_WIDTH_M + hazard_radius_m + NO_CONTACT_GAP_M
    for k in range(int(round(horizon_s / step_s)) + 1):
        lateral = hazard_lateral_m + hazard_lateral_speed_mps * k * step_s
        receding = (direction != 0 and (lateral - ego) * direction < 0) or (direction == 0 and not hazard_ahead)
        if receding:
            if abs(lateral - ego) <= touch:
                return False
        elif lo - reach < lateral < hi + reach:
            return False
    return True


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class MergeBack:
    """One episode. update() each tick after onset with the policy's lateral
    target; returns (lateral target to use, hazard mode still on)."""

    def __init__(self, *, clear_confirm_s: float = 0.5, return_rate_mps: float = 1.5, min_return_s: float = 2.0):
        if clear_confirm_s < 0.0 or return_rate_mps <= 0.0 or min_return_s <= 0.0:
            raise ValueError("bad merge-back timing")
        self.clear_confirm_s, self.return_rate_mps, self.min_return_s = clear_confirm_s, return_rate_mps, min_return_s
        self.clear_since_s: Optional[float] = None       # hazard behind the car since
        self._path_clear_since_s: Optional[float] = None
        self._drive_on_target_m: Optional[float] = None
        self.drive_on_start_s: Optional[float] = None    # latest start of driving on
        self.drive_on_count = 0
        self._lane_clear_since_s: Optional[float] = None
        self.direct_return = False                       # returned from a stop, hazard not yet behind
        self._last_target_m = 0.0
        self._contact_hold_m: Optional[float] = None
        self.return_start_s: Optional[float] = None
        self.return_duration_s: Optional[float] = None
        self.return_from_m = 0.0

    @property
    def state(self) -> str:
        if self._contact_hold_m is not None:
            return "holding_after_contact"
        if self.return_start_s is not None:
            return "returning" if self._fraction < 1.0 else "returned"
        return "avoiding" if self._drive_on_target_m is None else "driving_on"

    def aim_m(self, target_m: float) -> float:
        """The lateral target the car is following: the held swerve while driving on."""
        return target_m if self._drive_on_target_m is None else self._drive_on_target_m

    def summary(self) -> dict:
        return {"state": self.state, "drive_on_start_s": self.drive_on_start_s, "drive_on_count": self.drive_on_count,
                "return_start_s": self.return_start_s, "return_duration_s": self.return_duration_s,
                "direct_return": self.direct_return, "contact_hold": self._contact_hold_m is not None}

    def _confirmed(self, since: Optional[float], t_s: float) -> bool:
        return since is not None and t_s - since >= self.clear_confirm_s - 1e-9

    def note_contact(self) -> None:
        """The car touched the hazard: stop where it is, never resume or return."""
        if self._contact_hold_m is None:
            self._contact_hold_m = self._last_target_m

    def update(self, t_s: float, **kwargs) -> Tuple[float, bool]:
        """(lateral target, hazard mode on); see _update for the arguments."""
        if self._contact_hold_m is not None:
            return self._contact_hold_m, True
        target_m, hazard_on = self._update(t_s, **kwargs)
        self._last_target_m = target_m
        return target_m, hazard_on

    def _start_return(self, t_s: float, from_m: float) -> None:
        self.return_start_s, self.return_from_m = t_s, from_m
        self.return_duration_s = max(self.min_return_s, abs(from_m) / self.return_rate_mps)

    def _since(self, since: Optional[float], t_s: float, condition: bool) -> Optional[float]:
        return (t_s if since is None else since) if condition else None

    def _update(self, t_s: float, *, hazard_behind: bool, target_m: float, path_clear: bool = False,
               ego_stopped: bool = False, lane_clear: bool = False,
               ego_lateral_m: Optional[float] = None) -> Tuple[float, bool]:
        if self.return_start_s is None:
            held = target_m if self._drive_on_target_m is None else self._drive_on_target_m
            self.clear_since_s = self._since(self.clear_since_s, t_s, hazard_behind)
            if self._confirmed(self.clear_since_s, t_s):
                # ponytail: once returning it keeps returning; a hazard behind a moving car cannot get back
                # in front of it. Check the return path too (as driving on does) when a second hazard is added.
                self._start_return(t_s, held)
            elif self._drive_on_target_m is not None:
                if path_clear:
                    return held, False
                self._drive_on_target_m = self._path_clear_since_s = None  # blocked again: hazard mode
                return target_m, True
            else:
                self._path_clear_since_s = self._since(self._path_clear_since_s, t_s, ego_stopped and path_clear)
                self._lane_clear_since_s = self._since(self._lane_clear_since_s, t_s,
                                                       ego_stopped and lane_clear and not path_clear)
                if self._confirmed(self._path_clear_since_s, t_s):
                    # hold the swerve the car is on (per_tick re-aims to the lane once stopped)
                    held_m = target_m if ego_lateral_m is None else ego_lateral_m
                    self._drive_on_target_m, self.drive_on_start_s = held_m, t_s
                    self.drive_on_count += 1
                    return held_m, False
                if not self._confirmed(self._lane_clear_since_s, t_s):
                    return target_m, True
                self.direct_return = True
                self._start_return(t_s, target_m if ego_lateral_m is None else ego_lateral_m)
        self._fraction = (t_s - self.return_start_s) / self.return_duration_s
        return self.return_from_m * (1.0 - _smoothstep(self._fraction)), False
